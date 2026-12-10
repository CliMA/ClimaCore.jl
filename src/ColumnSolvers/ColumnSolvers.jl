"""
    ColumnSolvers

Column-wise implicit solvers for vertical PDE operators built on ClimaCore's
fusion interface (`DataLayouts.foreach_column`, `Operators`, and
`MatrixFields.single_field_solve!`) for CPUs and GPUs.

  - [`implicit_vertical_diffusion!`](@ref): conservative backward-Euler vertical
    diffusion of one or more cell-center `Field`s.
  - [`implicit_vertical_transport!`](@ref): implicit donor-cell vertical
    transport with optional third-order antidiffusive flux and Zalesak FCT
    limiting of one or more cell-center `Field`s.
  - [`project_column_flux_divergence!`](@ref) and
    [`integrate_column_mass_flux!`](@ref): mass-weighted column projection and
    top-down integration of a vertical flux divergence into extensive or
    `Contravariant3Vector` face mass fluxes.
"""
module ColumnSolvers

import StaticArrays
using UnrolledUtilities

import ..DataLayouts
import ..Fields
import ..Geometry
import ..Grids
import ..Spaces
import ..Operators
import ..MatrixFields

"""
    extensive_face_flux(flux, lg)

Return the upward-positive extensive flux `JF` through a face with
[`Geometry.LocalGeometry`](@ref) `lg`: a `Real` `flux` as it is, a rank-1
`Geometry.AbstractTensor{1}` (such as `Geometry.Covariant3Vector` or
`Geometry.Contravariant3Vector`) as `Geometry.Jcontravariant3(flux, lg)`, and `nothing`
as zero.
"""
@inline extensive_face_flux(flux::Real, _) = flux
@inline extensive_face_flux(flux::Geometry.AbstractTensor{1}, lg) =
    Geometry.Jcontravariant3(flux, lg)
@inline extensive_face_flux(::Nothing, lg) = zero(typeof(lg.J))

# ----------------------------------------------------------------------------
# Internal helpers and single-read F2C / C2F operators
# ----------------------------------------------------------------------------

# Named pointwise functors for the broadcasts inside `foreach_column` bodies,
# shared by the diffusion and transport solves.

# Convert a scalar argument to `FT`.
struct _ToFT{FT} end
@inline (::_ToFT{FT})(x) where {FT} = convert(FT, x)

# Convert a face flux (scalar, rank-1 tensor, or `nothing`) to an extensive `FT` flux.
struct _ToExtensiveFlux{FT} end
@inline (::_ToExtensiveFlux{FT})(flux, lg) where {FT} =
    convert(FT, extensive_face_flux(flux, lg))

# Pack scalar tracer values at one level into an `SVector{N, FT}` for batched solves.
struct _PackSVector{FT} end
@inline (::_PackSVector{FT})(xs...) where {FT} =
    StaticArrays.SVector(unrolled_map(_ToFT{FT}(), xs))

# Extract component `i` of an `SVector` without capturing a closure variable.
struct _GetComp
    i::Int
end
@inline (g::_GetComp)(v) = @inbounds v[g.i]

# Convert a `Real` scalar argument (such as `Δt` or a scalar boundary flux) to `FT`,
# leaving non-`Real` values (such as rank-1 `Geometry` vectors) unchanged.
struct _ConvertScalarToSpace{FT} end
@inline (::_ConvertScalarToSpace{FT})(x::Real) where {FT} = convert(FT, x)
@inline (::_ConvertScalarToSpace{FT})(x) where {FT} = x

# Batch size for SVector-batched `MatrixFields.single_field_solve!` so that PCR
# row exchanges stay within `:medium` shared memory on GPUs (66 B/thread on A100):
#   Float32: (3 + 8) * 4 = 44 B/level <= 66 B
#   Float64: (3 + 4) * 8 = 56 B/level <= 66 B
@inline _batch_chunk_size(::Type{FT}) where {FT} = sizeof(FT) <= 4 ? Val(8) : Val(4)

@inline _per_tracer_tuple(arg::Tuple{Vararg{Any, N}}, ::Val{N}, _) where {N} = arg
@inline _per_tracer_tuple(arg::Tuple, ::Val{N}, name) where {N} = throw(
    ArgumentError("$name tuple length ($(length(arg))) must match ρχs ($N)"),
)
@inline _per_tracer_tuple(arg, ::Val{N}, _) where {N} = ntuple(Returns(arg), Val(N))

# Validate center/face spaces of a column solve.
function _column_solve_spaces(ρχs, ρ, ᶠx, ρ_name, ᶠx_name)
    cspace = axes(ρ)
    Spaces.staggering(cspace) isa Grids.CellCenter ||
        throw(ArgumentError("$ρ_name must live on a cell-center space"))
    fspace = Spaces.face_space(cspace)
    axes(ᶠx) == fspace || throw(
        ArgumentError("$ᶠx_name must live on Spaces.face_space(axes($ρ_name))"),
    )
    unrolled_all(ρχ -> axes(ρχ) == cspace, ρχs) ||
        throw(ArgumentError("Every tracer in ρχs must live on axes($ρ_name)"))
    return cspace, fspace
end

"""
    FaceDifferenceF2C()

Finite-difference operator returning, at each cell center, the difference
`ᶠx[k + 1/2] - ᶠx[k - 1/2]` of the scalar or `SVector`-valued face `Fields.Field`
`ᶠx` across the cell, without metric factors or boundary conditions. Applied to
an extensive face flux `JF`, it gives the flux divergence times the cell
Jacobian. It reads `ᶠx` once per level in fused `DataLayouts.foreach_column`
kernels.
"""
struct FaceDifferenceF2C <: Operators.FiniteDifferenceOperator end

Operators.return_space(::FaceDifferenceF2C, ᶠx) = Operators.f2c_space(ᶠx)
Operators.return_eltype(::FaceDifferenceF2C, ᶠx) = eltype(ᶠx)
Operators.stencil_interior_width(::FaceDifferenceF2C, ᶠx) =
    ((-Operators.half, Operators.half),)
Operators.reads_without_branching(::FaceDifferenceF2C) = true
Base.@propagate_inbounds Operators.stencil_value(
    op::FaceDifferenceF2C,
    space,
    idx,
    ᶠx,
) = Operators.stencil_interior(op, space, idx, ᶠx)
Base.@propagate_inbounds Operators.stencil_interior(
    ::FaceDifferenceF2C,
    space,
    idx,
    ᶠx,
) =
    Operators.column_value(ᶠx, space, idx + Operators.half) -
    Operators.column_value(ᶠx, space, idx - Operators.half)

# Center-to-face difference `ᶜx[f + 1/2] - ᶜx[f - 1/2]` on interior faces, `0`
# on boundary faces, reading `ᶜx` once. Works for scalar and `SVector` Fields.
struct _CenterDifferenceC2F <: Operators.FiniteDifferenceOperator end

Operators.return_space(::_CenterDifferenceC2F, ᶜx) = Operators.c2f_space(ᶜx)
Operators.return_eltype(::_CenterDifferenceC2F, ᶜx) = eltype(ᶜx)
Operators.stencil_interior_width(::_CenterDifferenceC2F, ᶜx) =
    ((-Operators.half, Operators.half),)
Operators.reads_without_branching(::_CenterDifferenceC2F) = true
Base.@propagate_inbounds Operators.stencil_value(
    op::_CenterDifferenceC2F,
    space,
    idx,
    ᶜx,
) = Operators.stencil_interior(op, space, idx, ᶜx)
Base.@propagate_inbounds function Operators.stencil_interior(
    ::_CenterDifferenceC2F,
    space,
    idx,
    ᶜx,
)
    is_boundary =
        (idx == Operators.left_face_boundary_idx(space)) |
        (idx == Operators.right_face_boundary_idx(space))
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    x_lo = Operators.column_value(ᶜx, space, clamp(idx - Operators.half, c_lo, c_hi))
    x_hi = Operators.column_value(ᶜx, space, clamp(idx + Operators.half, c_lo, c_hi))
    return ifelse(is_boundary, zero(x_lo), x_hi - x_lo)
end

# ----------------------------------------------------------------------------
# Implicit vertical diffusion
# ----------------------------------------------------------------------------

# Extensive face conductance `G = J g³³ w` of the face weight `w`, equal to
# `Geometry.Jcontravariant3(Geometry.Covariant3Vector(w), lg)`.
struct _FaceConductance{FT} end
@inline (::_FaceConductance{FT})(lg, w) where {FT} =
    convert(FT, lg.J) * convert(FT, parent(lg.gⁱʲ)[end]) * convert(FT, w)

# Symmetric backward-Euler diffusion tridiagonal row from interior face
# conductances `ᶠG` (0 on boundary faces), reading `ᶠG` once in shared memory.
struct _DiffusionMatrixF2C{FT} <: Operators.FiniteDifferenceOperator
    Δt::FT
end

Operators.return_space(::_DiffusionMatrixF2C, ᶠG, ᶜρ, ᶜJ) = Fields.shared_space(ᶜρ)
Operators.return_eltype(::_DiffusionMatrixF2C{FT}, ᶠG, ᶜρ, ᶜJ) where {FT} =
    MatrixFields.TridiagonalMatrixRow{FT}
Operators.stencil_interior_width(::_DiffusionMatrixF2C, ᶠG, ᶜρ, ᶜJ) =
    ((-Operators.half, Operators.half), (0, 0), (0, 0))
Operators.reads_without_branching(::_DiffusionMatrixF2C) = true
Operators.reads_neighbors(::_DiffusionMatrixF2C, ᶠG, ᶜρ, ᶜJ) =
    (Val(true), Val(false), Val(false))
Base.@propagate_inbounds Operators.stencil_value(
    op::_DiffusionMatrixF2C,
    space,
    idx,
    ᶠG,
    ᶜρ,
    ᶜJ,
) = Operators.stencil_interior(op, space, idx, ᶠG, ᶜρ, ᶜJ)
Base.@propagate_inbounds function Operators.stencil_interior(
    op::_DiffusionMatrixF2C{FT},
    space,
    idx,
    ᶠG,
    ᶜρ,
    ᶜJ,
) where {FT}
    Δt = op.Δt
    G_bot = convert(FT, Operators.column_value(ᶠG, space, idx - Operators.half))
    G_top = convert(FT, Operators.column_value(ᶠG, space, idx + Operators.half))
    ρ_k = convert(FT, Operators.column_value(ᶜρ, space, idx))
    J_k = convert(FT, Operators.column_value(ᶜJ, space, idx))
    sub = -Δt * G_bot
    diag = muladd(J_k, ρ_k, Δt * (G_top + G_bot))
    sup = -Δt * G_top
    return MatrixFields.TridiagonalMatrixRow(sub, diag, sup)
end

# Split one per-tracer boundary-flux specification into `(field_arg, const_arg)`
# so `foreach_column` slices 1-level `Fields.Field` arguments while scalar or
# `nothing` constants travel in the callable struct.
struct _SplitFluxArg{FT} end
@inline function (::_SplitFluxArg{FT})(f::Fields.Field) where {FT}
    DataLayouts.nlevels(Fields.field_values(f)) == 1 || throw(
        ArgumentError(
            "Boundary flux Field must have 1 vertical level, got \
             $(DataLayouts.nlevels(Fields.field_values(f)))",
        ),
    )
    return (f, nothing)
end
@inline (::_SplitFluxArg{FT})(::Nothing) where {FT} = ((), zero(FT))
@inline (::_SplitFluxArg{FT})(x) where {FT} = ((), _ConvertScalarToSpace{FT}()(x))

# Kernel argument of one `face_flux` entry: the accumulator `Fields.Field`, or
# `()` for `nothing`.
struct _FaceFluxArg{S}
    fspace::S
end
@inline (::_FaceFluxArg)(::Nothing) = ()
@inline function (arg::_FaceFluxArg)(ᶠacc::Fields.Field)
    axes(ᶠacc) == arg.fspace || throw(
        ArgumentError("face_flux Fields must live on Spaces.face_space(axes(ρ))"),
    )
    return ᶠacc
end

@inline _read_flux_scalar(field::Fields.Field, _) = @inbounds Fields.field_values(field)[]
@inline _read_flux_scalar(::Tuple{}, val) = val

# Add the realized extensive face flux `ᶠJF` to the accumulator of one tracer
# (`()` for a tracer without one).
@inline _add_face_flux!(::Tuple{}, ᶠJF) = nothing
@inline function _add_face_flux!(ᶠacc, ᶠJF)
    @. ᶠacc += ᶠJF
    return nothing
end

@inline function _diffusion_solve_single!(
    ρχ,
    ᶜA,
    ᶠG,
    ρ,
    ᶜJ,
    ᶠlg_bot,
    ᶠlg_top,
    bot_field,
    bot_const,
    top_field,
    top_const,
    ᶠacc,
    Δt::FT,
) where {FT}
    to_ft = _ToFT{FT}()
    ᶜdiff = FaceDifferenceF2C()
    ᶠdiff = _CenterDifferenceC2F()

    lg_bot = @inbounds Fields.field_values(ᶠlg_bot)[]
    lg_top = @inbounds Fields.field_values(ᶠlg_top)[]
    jf_bot =
        convert(FT, extensive_face_flux(_read_flux_scalar(bot_field, bot_const), lg_bot))
    jf_top =
        convert(FT, extensive_face_flux(_read_flux_scalar(top_field, top_const), lg_top))
    ᶠset_bcs = Operators.SetBoundaryOperator(;
        bottom = Operators.SetValue(jf_bot),
        top = Operators.SetValue(jf_top),
    )

    ᶜχ = @. to_ft(ρχ) / to_ft(ρ)
    ᶠJF0 = @. ᶠset_bcs(-(ᶠG) * ᶠdiff(ᶜχ))
    ᶜrhs = @. -Δt * ᶜdiff(ᶠJF0)
    ᶜδχ = @. zero(ᶜrhs)
    MatrixFields.single_field_solve!(ᶜδχ, ᶜA, ᶜrhs)
    ᶠJF = @. ᶠJF0 - ᶠG * ᶠdiff(ᶜδχ)
    @. ρχ -= (Δt / to_ft(ᶜJ)) * ᶜdiff(ᶠJF)
    _add_face_flux!(ᶠacc, ᶠJF)
    return nothing
end

@inline function _diffusion_solve_chunk!(
    ρχs::Tuple{Vararg{Any, K}},
    ᶜA,
    ᶠG,
    ρ,
    ᶜJ,
    ᶠlg_bot,
    ᶠlg_top,
    bot_fields::Tuple{Vararg{Any, K}},
    bot_consts::Tuple{Vararg{Any, K}},
    top_fields::Tuple{Vararg{Any, K}},
    top_consts::Tuple{Vararg{Any, K}},
    ᶠaccs::Tuple{Vararg{Any, K}},
    Δt::FT,
) where {K, FT}
    if K == 1
        return _diffusion_solve_single!(
            ρχs[1],
            ᶜA,
            ᶠG,
            ρ,
            ᶜJ,
            ᶠlg_bot,
            ᶠlg_top,
            bot_fields[1],
            bot_consts[1],
            top_fields[1],
            top_consts[1],
            ᶠaccs[1],
            Δt,
        )
    end
    to_ft = _ToFT{FT}()
    ᶜdiff = FaceDifferenceF2C()
    ᶠdiff = _CenterDifferenceC2F()

    lg_bot = @inbounds Fields.field_values(ᶠlg_bot)[]
    lg_top = @inbounds Fields.field_values(ᶠlg_top)[]
    jf_bot = StaticArrays.SVector(
        ntuple(
            j -> convert(
                FT,
                extensive_face_flux(
                    _read_flux_scalar(bot_fields[j], bot_consts[j]),
                    lg_bot,
                ),
            ),
            Val(K),
        ),
    )
    jf_top = StaticArrays.SVector(
        ntuple(
            j -> convert(
                FT,
                extensive_face_flux(
                    _read_flux_scalar(top_fields[j], top_consts[j]),
                    lg_top,
                ),
            ),
            Val(K),
        ),
    )
    ᶠset_bcs = Operators.SetBoundaryOperator(;
        bottom = Operators.SetValue(jf_bot),
        top = Operators.SetValue(jf_top),
    )

    ᶜρχ_vec = Base.Broadcast.materialize(
        Base.Broadcast.broadcasted(_PackSVector{FT}(), ρχs...),
    )
    ᶜχ_vec = @. ᶜρχ_vec / to_ft(ρ)
    ᶠJF0_vec = @. ᶠset_bcs(-(ᶠG) * ᶠdiff(ᶜχ_vec))
    ᶜrhs_vec = @. -Δt * ᶜdiff(ᶠJF0_vec)
    ᶜδχ_vec = @. zero(ᶜrhs_vec)
    MatrixFields.single_field_solve!(ᶜδχ_vec, ᶜA, ᶜrhs_vec)
    ᶠJF_vec = @. ᶠJF0_vec - ᶠG * ᶠdiff(ᶜδχ_vec)
    ᶜΔρχ_vec = @. (Δt / to_ft(ᶜJ)) * ᶜdiff(ᶠJF_vec)
    unrolled_foreach(StaticOneTo(K)) do i
        @inline
        @inbounds begin
            ρχ = ρχs[i]
            get_i = _GetComp(i)
            @. ρχ -= get_i(ᶜΔρχ_vec)
            _add_face_flux!(ᶠaccs[i], Base.Broadcast.broadcasted(get_i, ᶠJF_vec))
        end
    end
    return nothing
end

# Non-recursive split into at most two chunks (outer launches cap `N <= 8` and
# `ChunkMax >= 4`), avoiding Julia's inference cycle limit on recursive `Broadcast`.
@inline function _diffusion_solve_chunks!(
    ρχs::Tuple{Vararg{Any, N}},
    ᶜA,
    ᶠG,
    ρ,
    ᶜJ,
    ᶠlg_bot,
    ᶠlg_top,
    bot_fields,
    bot_consts,
    top_fields,
    top_consts,
    ᶠaccs,
    Δt,
    ::Val{ChunkMax},
) where {N, ChunkMax}
    if N <= ChunkMax
        _diffusion_solve_chunk!(
            ρχs,
            ᶜA,
            ᶠG,
            ρ,
            ᶜJ,
            ᶠlg_bot,
            ᶠlg_top,
            bot_fields,
            bot_consts,
            top_fields,
            top_consts,
            ᶠaccs,
            Δt,
        )
    else
        _diffusion_solve_chunk!(
            ntuple(j -> ρχs[j], Val(ChunkMax)),
            ᶜA,
            ᶠG,
            ρ,
            ᶜJ,
            ᶠlg_bot,
            ᶠlg_top,
            ntuple(j -> bot_fields[j], Val(ChunkMax)),
            ntuple(j -> bot_consts[j], Val(ChunkMax)),
            ntuple(j -> top_fields[j], Val(ChunkMax)),
            ntuple(j -> top_consts[j], Val(ChunkMax)),
            ntuple(j -> ᶠaccs[j], Val(ChunkMax)),
            Δt,
        )
        R = N - ChunkMax
        _diffusion_solve_chunk!(
            ntuple(j -> ρχs[ChunkMax + j], Val(R)),
            ᶜA,
            ᶠG,
            ρ,
            ᶜJ,
            ᶠlg_bot,
            ᶠlg_top,
            ntuple(j -> bot_fields[ChunkMax + j], Val(R)),
            ntuple(j -> bot_consts[ChunkMax + j], Val(R)),
            ntuple(j -> top_fields[ChunkMax + j], Val(R)),
            ntuple(j -> top_consts[ChunkMax + j], Val(R)),
            ntuple(j -> ᶠaccs[ChunkMax + j], Val(R)),
            Δt,
        )
    end
    return nothing
end

# Per-column `foreach_column` functor assembling `ᶠG` and `ᶜA` once and solving
# up to 8 tracers in chunks.
struct _DiffusionColumnOp{FT, BF, TF}
    Δt::FT
    bottom_const::BF
    top_const::TF
end

@inline function (op::_DiffusionColumnOp{FT})(
    ρχs,
    ρ,
    ᶜJ,
    ᶠlg,
    ᶠlg_bot,
    ᶠlg_top,
    ᶠw,
    bot_fields,
    top_fields,
    ᶠaccs,
) where {FT}
    Δt = op.Δt
    z = zero(FT)
    ᶠset_zero = Operators.SetBoundaryOperator(;
        bottom = Operators.SetValue(z),
        top = Operators.SetValue(z),
    )
    face_cond = _FaceConductance{FT}()
    diff_mat = _DiffusionMatrixF2C(Δt)

    ᶠG = @. ᶠset_zero(face_cond(ᶠlg, ᶠw))
    ᶜA = @. diff_mat(ᶠG, ρ, ᶜJ)

    _diffusion_solve_chunks!(
        ρχs,
        ᶜA,
        ᶠG,
        ρ,
        ᶜJ,
        ᶠlg_bot,
        ᶠlg_top,
        bot_fields,
        op.bottom_const,
        top_fields,
        op.top_const,
        ᶠaccs,
        Δt,
        _batch_chunk_size(FT),
    )
    return nothing
end

function _launch_diffusion_batch!(
    ρχs::Tuple{Vararg{Fields.Field, N}},
    ρ::Fields.Field,
    ᶜJ::Fields.Field,
    ᶠlg::Fields.Field,
    ᶠlg_bot::Fields.Field,
    ᶠlg_top::Fields.Field,
    ᶠw::Fields.Field,
    bot_fields,
    bot_consts,
    top_fields,
    top_consts,
    ᶠaccs,
    Δt_ft::FT,
    mask,
) where {N, FT}
    # At most 8 tracers per `foreach_column` launch, so that
    # `_diffusion_solve_chunks!` splits them into at most two `SVector` chunks
    # (of 4 for `Float64`, one of 8 for `Float32`) without recursion.
    if N <= 8
        DataLayouts.foreach_column(
            _DiffusionColumnOp(Δt_ft, bot_consts, top_consts),
            ρχs,
            ρ,
            ᶜJ,
            ᶠlg,
            ᶠlg_bot,
            ᶠlg_top,
            ᶠw,
            bot_fields,
            top_fields,
            ᶠaccs;
            mask = mask,
        )
    else
        _launch_diffusion_batch!(
            ntuple(i -> ρχs[i], Val(8)),
            ρ,
            ᶜJ,
            ᶠlg,
            ᶠlg_bot,
            ᶠlg_top,
            ᶠw,
            ntuple(i -> bot_fields[i], Val(8)),
            ntuple(i -> bot_consts[i], Val(8)),
            ntuple(i -> top_fields[i], Val(8)),
            ntuple(i -> top_consts[i], Val(8)),
            ntuple(i -> ᶠaccs[i], Val(8)),
            Δt_ft,
            mask,
        )
        R = N - 8
        _launch_diffusion_batch!(
            ntuple(i -> ρχs[8 + i], Val(R)),
            ρ,
            ᶜJ,
            ᶠlg,
            ᶠlg_bot,
            ᶠlg_top,
            ᶠw,
            ntuple(i -> bot_fields[8 + i], Val(R)),
            ntuple(i -> bot_consts[8 + i], Val(R)),
            ntuple(i -> top_fields[8 + i], Val(R)),
            ntuple(i -> top_consts[8 + i], Val(R)),
            ntuple(i -> ᶠaccs[8 + i], Val(R)),
            Δt_ft,
            mask,
        )
    end
    return nothing
end

"""
    implicit_vertical_diffusion!(
        ρχs, ρ, ᶠw, Δt;
        bottom_flux = nothing, top_flux = nothing, face_flux = nothing,
    )

Advance one cell-center conserved scalar `Fields.Field` or a `Tuple` of `Fields.Field`s
`ρχs` in place over step `Δt` by conservative backward-Euler vertical diffusion. Returns
`nothing`.

# Arguments

  - `ρχs`: a cell-center `Fields.Field` or `Tuple` of cell-center `Fields.Field`s on the
    same space as `ρ`.
  - `ρ`: cell-center density `Fields.Field` on a finite-difference or extruded space
    (`ρ > 0`).
  - `ᶠw`: cell-face diffusivity weight `Fields.Field` on `Spaces.face_space(axes(ρ))`
    (for example, `ᶠinterp(ρ) * K_h`).
  - `Δt`: time step size.

# Keyword Arguments

  - `bottom_flux`, `top_flux`: prescribed upward-positive Neumann boundary fluxes at the
    bottom and top boundaries. Each may be `nothing` (zero flux), a scalar `Real` extensive
    flux `JF`, a rank-1 `Geometry.AbstractTensor{1}` (such as `Geometry.Covariant3Vector`
    or `Geometry.Contravariant3Vector`, converted via `Geometry.Jcontravariant3`), a
    horizontal boundary `Fields.Field` (one vertical level matching the horizontal layout of
    `ρ`), or—when `ρχs` is a `Tuple`—a matching-length `Tuple` mixing any of these per
    tracer.
  - `face_flux`: accumulators of the realized face fluxes. Each may be `nothing` (no
    output) or a scalar `Fields.Field` on `Spaces.face_space(axes(ρ))`, to which the solve
    adds the upward-positive extensive flux `JF` of the tracer on every face, including
    the prescribed boundary fluxes. When `ρχs` is a `Tuple`, a single `Fields.Field`
    receives the sum of the fluxes of all tracers, and a matching-length `Tuple` assigns
    one entry per tracer; entries may repeat a `Fields.Field`, which then receives the
    sum of the fluxes of its tracers. The caller zeroes an accumulator to obtain the
    flux of one solve.

# Extended help

Executes inside `DataLayouts.foreach_column` with `mask = Spaces.get_mask(axes(ρ))` and
batched `MatrixFields.single_field_solve!` (parallel cyclic reduction across levels on GPUs,
Thomas elimination on CPUs) with zero heap allocations on CPUs.

The solve is formulated in increment form `δχ = χ^{n + 1} - χ^n` of `χ^n = ρχ / ρ` and
commits the state in exact flux-divergence form
`ρχ[k] -= (Δt / J_k) * (JF_{k + 1} - JF_k)` with realized interior face fluxes
`JF_f = -G_f (χ_f^{n + 1} - χ_{f - 1}^{n + 1})`, `G_f = J_f g^{33}_f w_f`, conserving the
column integral `∑_k J_k (ρχ)_k` up to `Δt (JF_bot - JF_top)` and preserving constant
specific scalars `χ` at arbitrary diffusion numbers.
"""
function implicit_vertical_diffusion!(
    ρχ::Fields.Field,
    ρ::Fields.Field,
    ᶠw::Fields.Field,
    Δt;
    bottom_flux = nothing,
    top_flux = nothing,
    face_flux = nothing,
)
    return implicit_vertical_diffusion!(
        (ρχ,),
        ρ,
        ᶠw,
        Δt;
        bottom_flux = (bottom_flux,),
        top_flux = (top_flux,),
        face_flux = (face_flux,),
    )
end

function implicit_vertical_diffusion!(
    ρχs::Tuple{Vararg{Fields.Field, N}},
    ρ::Fields.Field,
    ᶠw::Fields.Field,
    Δt;
    bottom_flux = nothing,
    top_flux = nothing,
    face_flux = nothing,
) where {N}
    N == 0 && return nothing
    cspace, fspace = _column_solve_spaces(ρχs, ρ, ᶠw, "ρ", "ᶠw")
    Δt_ft = _ConvertScalarToSpace{Spaces.undertype(cspace)}()(Δt)
    FT_work = typeof(Δt_ft)

    bot_tuple = _per_tracer_tuple(bottom_flux, Val(N), "bottom_flux")
    top_tuple = _per_tracer_tuple(top_flux, Val(N), "top_flux")
    split_flux = _SplitFluxArg{FT_work}()
    bot_split = unrolled_map(split_flux, bot_tuple)
    top_split = unrolled_map(split_flux, top_tuple)
    bot_fields = unrolled_map(first, bot_split)
    bot_consts = unrolled_map(last, bot_split)
    top_fields = unrolled_map(first, top_split)
    top_consts = unrolled_map(last, top_split)
    ᶠaccs = unrolled_map(
        _FaceFluxArg(fspace),
        _per_tracer_tuple(face_flux, Val(N), "face_flux"),
    )

    ᶜJ = Fields.local_geometry_field(cspace).J
    ᶠlg = Fields.local_geometry_field(fspace)
    ᶠlg_bot = Fields.level(ᶠlg, Operators.left_face_boundary_idx(fspace))
    ᶠlg_top = Fields.level(ᶠlg, Operators.right_face_boundary_idx(fspace))

    _launch_diffusion_batch!(
        ρχs,
        ρ,
        ᶜJ,
        ᶠlg,
        ᶠlg_bot,
        ᶠlg_top,
        ᶠw,
        bot_fields,
        bot_consts,
        top_fields,
        top_consts,
        ᶠaccs,
        Δt_ft,
        Spaces.get_mask(cspace),
    )
    return nothing
end

include("column_transport.jl")

end # module
