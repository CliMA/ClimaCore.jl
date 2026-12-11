# Implicit donor-cell vertical transport with Zalesak FCT limiting, and
# mass-weighted column flux projection/integration, built on ClimaCore's fusion
# interface (`DataLayouts.foreach_column`, `Operators`, and
# `MatrixFields.single_field_solve!`).

# ----------------------------------------------------------------------------
# Mass-weighted column projection and top-down flux integration
# ----------------------------------------------------------------------------

# Zero `SVector{2, FT}` seed for paired column reductions `(∑ J D, ∑ J ρ)`.
struct ZeroPair{FT} end
@inline (::ZeroPair{FT})(_) where {FT} = StaticArrays.SVector(zero(FT), zero(FT))

# Cell-weighted `(J D, J ρ)` as an `SVector{2, FT}` for one-pass reduction.
struct WeightedPair{FT} end
@inline (::WeightedPair{FT})(J_k, D_k, ρ_k) where {FT} =
    StaticArrays.SVector(
        convert(FT, J_k) * convert(FT, D_k),
        convert(FT, J_k) * convert(FT, ρ_k),
    )

# Projection coefficient `α = (∑ J D) / (∑ J ρ)` (zero when `∑ J ρ ≤ 0`).
struct PairRatio{FT} end
@inline function (::PairRatio{FT})(pair) where {FT}
    z = zero(FT)
    sum_JD, sum_Jρ = pair[1], pair[2]
    is_empty = sum_Jρ <= z
    return ifelse(is_empty, z, sum_JD / ifelse(is_empty, one(FT), sum_Jρ))
end

# Extensive projected cell tendency `J (D - α ρ)`.
struct ProjectedTendency{FT} end
@inline function (::ProjectedTendency{FT})(J_k, D_k, ρ_k, α) where {FT}
    return convert(FT, J_k) * muladd(-α, convert(FT, ρ_k), convert(FT, D_k))
end

# Column sums `(∑ J D, ∑ J ρ)` from one reduction, on the first level.
@inline function _column_pair_sums(::Type{FT}, ᶜD, ᶜρ, ᶜJ) where {FT}
    z = zero(FT)
    zero_pair = ZeroPair{FT}()
    ᶜJ1 = Fields.level(ᶜJ, 1)
    s_pair = @. zero_pair(ᶜJ1)
    Operators.column_reduce!(
        +,
        s_pair,
        Base.Broadcast.broadcasted(WeightedPair{FT}(), ᶜJ, ᶜD, ᶜρ);
        init = StaticArrays.SVector(z, z),
        reverse = true,
    )
    return s_pair
end

# Per-column `foreach_column` functor computing `α = (∑ J D) / (∑ J ρ)`.
struct ProjectFluxDivOp{FT} end

@inline function (::ProjectFluxDivOp{FT})(α_pt, ᶜD, ᶜρ, ᶜJ) where {FT}
    s_pair = _column_pair_sums(FT, ᶜD, ᶜρ, ᶜJ)
    pair_ratio = PairRatio{FT}()
    @. α_pt = pair_ratio(s_pair)
    return nothing
end

# Per-column `foreach_column` functor integrating `J (D - α ρ)` top-down into
# face fluxes.
struct IntegrateMassFluxOp{FT, IsCT3} end

@inline function (::IntegrateMassFluxOp{FT, IsCT3})(
    ᶠmass_flux,
    ᶜD,
    ᶜρ,
    ᶜJ,
    ᶠJ,
) where {FT, IsCT3}
    z = zero(FT)
    s_pair = _column_pair_sums(FT, ᶜD, ᶜρ, ᶜJ)
    pair_ratio = PairRatio{FT}()
    proj_tend = ProjectedTendency{FT}()
    α = @. pair_ratio(s_pair)
    ᶜterm = @. proj_tend(ᶜJ, ᶜD, ᶜρ, α)
    ᶠJF = @. zero(ᶠJ)
    Operators.column_accumulate!(+, ᶠJF, ᶜterm; init = z, reverse = true)
    ᶠset_zero = Operators.SetBoundaryOperator(;
        bottom = Operators.SetValue(z),
        top = Operators.SetValue(z),
    )
    if IsCT3
        to_ft = ToFT{FT}()
        @. ᶠmass_flux = Geometry.Contravariant3Vector(ᶠset_zero(ᶠJF) / to_ft(ᶠJ))
    else
        @. ᶠmass_flux = ᶠset_zero(ᶠJF)
    end
    return nothing
end

"""
    project_column_flux_divergence!(α, ᶜD, ᶜρ)

Compute the mass-weighted column projection coefficient

```math
\\alpha = \\frac{\\sum_{k = 1}^{n_z} J_k D_k}{\\sum_{k = 1}^{n_z} J_k \\rho_k}
```

into the single-level horizontal (or point) `Fields.Field` `α`, or `0` where
`∑ J_k ρ_k ≤ 0`. Executes in parallel via `Operators.column_reduce!` inside
`DataLayouts.foreach_column` with zero heap allocations on CPUs. Returns `nothing`.
"""
function project_column_flux_divergence!(
    α::Fields.Field,
    ᶜD::Fields.Field,
    ᶜρ::Fields.Field,
)
    cspace = axes(ᶜρ)
    Spaces.staggering(cspace) isa Grids.CellCenter ||
        throw(ArgumentError("ᶜρ must live on a cell-center space"))
    axes(ᶜD) == cspace ||
        throw(ArgumentError("ᶜD must live on the same space as ᶜρ"))
    DataLayouts.nlevels(Fields.field_values(α)) == 1 ||
        throw(ArgumentError("α must have 1 vertical level"))
    FT = Spaces.undertype(cspace)
    ᶜJ = Fields.local_geometry_field(cspace).J
    DataLayouts.foreach_column(
        ProjectFluxDivOp{FT}(),
        α,
        ᶜD,
        ᶜρ,
        ᶜJ;
        mask = Spaces.get_mask(cspace),
    )
    return nothing
end

"""
    integrate_column_mass_flux!(ᶠmass_flux, ᶜD, ᶜρ)

Project the cell-center density tendency `ᶜD` against density `ᶜρ` (removing the
mass-weighted column mean `α = (∑ J_k D_k) / (∑ J_k ρ_k)`) and integrate
`∂₃(JF) = -(D - α ρ)` top-down into the cell-face `Fields.Field` `ᶠmass_flux` with zero
bottom and top boundary fluxes (`JF_1 = JF_{n_z + 1} = 0`).

If `eltype(ᶠmass_flux) <: Geometry.Contravariant3Vector`, writes
`Contravariant3Vector(JF / ᶠJ)` so that `Geometry.Jcontravariant3(ᶠmass_flux, ᶠlg) == JF`;
otherwise writes the scalar extensive flux `JF` directly. Executes in parallel via
`Operators.column_reduce!` and `Operators.column_accumulate!` (`reverse = true`) inside
`DataLayouts.foreach_column` with zero heap allocations on CPUs. Returns `nothing`.
"""
function integrate_column_mass_flux!(
    ᶠmass_flux::Fields.Field,
    ᶜD::Fields.Field,
    ᶜρ::Fields.Field,
)
    cspace = axes(ᶜρ)
    Spaces.staggering(cspace) isa Grids.CellCenter ||
        throw(ArgumentError("ᶜρ must live on a cell-center space"))
    axes(ᶜD) == cspace ||
        throw(ArgumentError("ᶜD must live on the same space as ᶜρ"))
    fspace = Spaces.face_space(cspace)
    axes(ᶠmass_flux) == fspace ||
        throw(ArgumentError("ᶠmass_flux must live on Spaces.face_space(axes(ᶜρ))"))
    FT = Spaces.undertype(cspace)
    ᶜJ = Fields.local_geometry_field(cspace).J
    ᶠJ = Fields.local_geometry_field(fspace).J
    is_ct3 = eltype(ᶠmass_flux) <: Geometry.Contravariant3Vector
    DataLayouts.foreach_column(
        IntegrateMassFluxOp{FT, is_ct3}(),
        ᶠmass_flux,
        ᶜD,
        ᶜρ,
        ᶜJ,
        ᶠJ;
        mask = Spaces.get_mask(cspace),
    )
    return nothing
end

# ----------------------------------------------------------------------------
# Implicit donor-cell + Zalesak FCT vertical transport
# ----------------------------------------------------------------------------

# Implicit donor-cell M-matrix row from face extensive fluxes `ᶠJF` (0 on
# boundary faces), reading `ᶠJF` once in shared memory.
struct DonorMatrixF2C{FT} <: Operators.FiniteDifferenceOperator
    Δt::FT
end

Operators.return_space(::DonorMatrixF2C, ᶠJF, ᶜρ_new, ᶜJ) =
    Operators.check_faces(ᶠJF) &&
    Operators.check_centers(ᶜρ_new, ᶜJ) &&
    Fields.shared_space(ᶜJ)
Operators.return_eltype(::DonorMatrixF2C{FT}, ᶠJF, ᶜρ_new, ᶜJ) where {FT} =
    MatrixFields.TridiagonalMatrixRow{FT}
Operators.stencil_interior_width(::DonorMatrixF2C, ᶠJF, ᶜρ_new, ᶜJ) =
    ((-Operators.half, Operators.half), (0, 0), (0, 0))
Operators.reads_without_branching(::DonorMatrixF2C) = true
Operators.reads_neighbors(::DonorMatrixF2C, ᶠJF, ᶜρ_new, ᶜJ) =
    (Val(true), Val(false), Val(false))
Base.@propagate_inbounds Operators.stencil_value(
    op::DonorMatrixF2C,
    space,
    idx,
    ᶠJF,
    ᶜρ_new,
    ᶜJ,
) = Operators.stencil_interior(op, space, idx, ᶠJF, ᶜρ_new, ᶜJ)
Base.@propagate_inbounds function Operators.stencil_interior(
    op::DonorMatrixF2C{FT},
    space,
    idx,
    ᶠJF,
    ᶜρ_new,
    ᶜJ,
) where {FT}
    z = zero(FT)
    JF_bot = convert(FT, Operators.column_value(ᶠJF, space, idx - Operators.half))
    JF_top = convert(FT, Operators.column_value(ᶠJF, space, idx + Operators.half))
    ρ_new_k = convert(FT, Operators.column_value(ᶜρ_new, space, idx))
    J_k = convert(FT, Operators.column_value(ᶜJ, space, idx))
    s = op.Δt / J_k
    sub = -s * max(JF_bot, z)
    diag = muladd(s, max(JF_top, z) + max(-JF_bot, z), ρ_new_k)
    sup = -s * max(-JF_top, z)
    return MatrixFields.TridiagonalMatrixRow(sub, diag, sup)
end

@inline _check_transport_mode(::Val{:none}) = nothing
@inline _check_transport_mode(::Val{:first_order}) = nothing
@inline _check_transport_mode(::Val{:third_order}) = nothing
@inline _check_transport_mode(::Val{:fct}) = nothing
@inline _check_transport_mode(::Val) = throw(
    ArgumentError(
        "order must be Val(:none), Val(:first_order), Val(:third_order), or Val(:fct)",
    ),
)

@inline function _validate_nonneg_flag(v::Val{B}) where {B}
    B isa Bool || throw(
        ArgumentError("nonneg entries must be Val(::Bool), got Val($B)"),
    )
    return v
end
@inline _validate_nonneg_flag(x) = throw(
    ArgumentError("nonneg entries must be Val(::Bool), got $(typeof(x))"),
)

# Solve a single tracer (`K == 1`) or an `SVector{K}` chunk (`K > 1`) for `χL`
# and apply the `:first_order` / `:third_order` / `:fct` update. Keeping the
# `K == 1` path in separate helpers prevents Julia from boxing local variables
# whose names also appear inside the `unrolled_foreach` closure below.
@inline function _transport_single_first_order!(ρχ, ᶜM, ρ_new)
    ᶜχL = Operators.register_similar(ρχ, eltype(ρχ))
    MatrixFields.single_field_solve!(ᶜχL, ᶜM, ρχ)
    @. ρχ = ρ_new * ᶜχL
    return nothing
end

@inline function _transport_chunk_first_order!(
    ρχs::Tuple{Vararg{Any, K}},
    ᶜM,
    ρ_new,
    ::Val{FT},
) where {K, FT}
    if K == 1
        return _transport_single_first_order!(ρχs[1], ᶜM, ρ_new)
    end
    ᶜρχ_vec = PackSVector{FT}().(ρχs...)
    ᶜχL_vec = Operators.register_similar(ᶜρχ_vec, eltype(ᶜρχ_vec))
    MatrixFields.single_field_solve!(ᶜχL_vec, ᶜM, ᶜρχ_vec)
    unrolled_foreach(StaticOneTo(K)) do i
        @inline
        @inbounds begin
            ρχ = ρχs[i]
            get_i = GetComp(i)
            @. ρχ = ρ_new * get_i(ᶜχL_vec)
        end
    end
    return nothing
end

@inline function _transport_single_third_order!(
    ρχ,
    ᶜM,
    ρ_new,
    ᶜJ,
    ᶠJF,
    ᶠdt_JF_wC,
)
    ᶠupw3 = Operators.Upwind3rdOrderFaceIncrementC2F()
    ᶜdiff = Operators.FaceDifferenceF2C()
    ᶜχL = Operators.register_similar(ρχ, eltype(ρχ))
    MatrixFields.single_field_solve!(ᶜχL, ᶜM, ρχ)
    ᶠA = @. ᶠdt_JF_wC * ᶠupw3(ᶠJF, ᶜχL, ᶜJ)
    @. ρχ = muladd(ρ_new, ᶜχL, -(ᶜdiff(ᶠA)) / ᶜJ)
    return nothing
end

@inline function _transport_chunk_third_order!(
    ρχs::Tuple{Vararg{Any, K}},
    ᶜM,
    ρ_new,
    ᶜJ,
    ᶠJF,
    ᶠdt_JF_wC,
    ::Val{FT},
) where {K, FT}
    if K == 1
        return _transport_single_third_order!(
            ρχs[1],
            ᶜM,
            ρ_new,
            ᶜJ,
            ᶠJF,
            ᶠdt_JF_wC,
        )
    end
    ᶠupw3 = Operators.Upwind3rdOrderFaceIncrementC2F()
    ᶜdiff = Operators.FaceDifferenceF2C()
    ᶜρχ_vec = PackSVector{FT}().(ρχs...)
    ᶜχL_vec = Operators.register_similar(ᶜρχ_vec, eltype(ᶜρχ_vec))
    MatrixFields.single_field_solve!(ᶜχL_vec, ᶜM, ᶜρχ_vec)
    unrolled_foreach(StaticOneTo(K)) do i
        @inline
        @inbounds begin
            ρχ = ρχs[i]
            get_i = GetComp(i)
            ᶜχL = @. get_i(ᶜχL_vec)
            ᶠA = @. ᶠdt_JF_wC * ᶠupw3(ᶠJF, ᶜχL, ᶜJ)
            @. ρχ = muladd(ρ_new, ᶜχL, -(ᶜdiff(ᶠA)) / ᶜJ)
        end
    end
    return nothing
end

@inline function _transport_single_fct!(
    ρχ,
    nonneg,
    ᶜM,
    ρ_new,
    ᶜJ,
    ᶜmass,
    ᶜρ0,
    ᶠJF,
    ᶠdt_JF_wC,
    ᶠc_face,
)
    ᶠupw3 = Operators.Upwind3rdOrderFaceIncrementC2F()
    ᶜfct_update = Operators.FCTAntidiffusiveUpdate()
    ᶜfct_ratios = Operators.FCTCellRatios(nonneg)
    ᶜχL = Operators.register_similar(ρχ, eltype(ρχ))
    MatrixFields.single_field_solve!(ᶜχL, ᶜM, ρχ)
    ᶠA = @. ᶠdt_JF_wC * ᶠupw3(ᶠJF, ᶜχL, ᶜJ)
    fmin = floatmin(eltype(ᶜρ0))
    ᶜχ0 = @. ifelse(ᶜρ0 > fmin, ρχ / max(ᶜρ0, fmin), ᶜχL)
    ᶜR = @. ᶜfct_ratios(ᶜχL, ᶜχ0, ᶜmass, ᶠA, ᶠc_face)
    @. ρχ = ᶜfct_update(ρ_new, ᶜχL, ᶜJ, ᶠA, ᶜR)
    return nothing
end

@inline function _transport_chunk_fct!(
    ρχs::Tuple{Vararg{Any, K}},
    nonnegs::Tuple{Vararg{Any, K}},
    ᶜM,
    ρ_new,
    ᶜJ,
    ᶜmass,
    ᶜρ0,
    ᶠJF,
    ᶠdt_JF_wC,
    ᶠc_face,
    ::Val{FT},
) where {K, FT}
    if K == 1
        return _transport_single_fct!(
            ρχs[1],
            nonnegs[1],
            ᶜM,
            ρ_new,
            ᶜJ,
            ᶜmass,
            ᶜρ0,
            ᶠJF,
            ᶠdt_JF_wC,
            ᶠc_face,
        )
    end
    ᶠupw3 = Operators.Upwind3rdOrderFaceIncrementC2F()
    ᶜfct_update = Operators.FCTAntidiffusiveUpdate()
    ᶜρχ_vec = PackSVector{FT}().(ρχs...)
    ᶜχL_vec = Operators.register_similar(ᶜρχ_vec, eltype(ᶜρχ_vec))
    MatrixFields.single_field_solve!(ᶜχL_vec, ᶜM, ᶜρχ_vec)
    unrolled_foreach(StaticOneTo(K)) do i
        @inline
        @inbounds begin
            ρχ = ρχs[i]
            get_i = GetComp(i)
            ᶜfct_ratios = Operators.FCTCellRatios(nonnegs[i])
            ᶜχL = @. get_i(ᶜχL_vec)
            ᶠA = @. ᶠdt_JF_wC * ᶠupw3(ᶠJF, ᶜχL, ᶜJ)
            fmin = floatmin(FT)
            ᶜχ0 = @. ifelse(ᶜρ0 > fmin, ρχ / max(ᶜρ0, fmin), ᶜχL)
            ᶜR = @. ᶜfct_ratios(ᶜχL, ᶜχ0, ᶜmass, ᶠA, ᶠc_face)
            @. ρχ = ᶜfct_update(ρ_new, ᶜχL, ᶜJ, ᶠA, ᶜR)
        end
    end
    return nothing
end

# Non-recursive split into at most two chunks (outer launches cap `N <= 8` and
# `ChunkMax >= 4`), which avoids Julia's inference cycle limit on recursive
# `Broadcast`.
@inline function _transport_chunks_first_order!(
    ρχs::Tuple{Vararg{Any, N}},
    ᶜM,
    ρ_new,
    vft::Val{FT},
    ::Val{ChunkMax},
) where {N, FT, ChunkMax}
    if N <= ChunkMax
        _transport_chunk_first_order!(ρχs, ᶜM, ρ_new, vft)
    else
        _transport_chunk_first_order!(ntuple(j -> ρχs[j], Val(ChunkMax)), ᶜM, ρ_new, vft)
        R = N - ChunkMax
        _transport_chunk_first_order!(
            ntuple(j -> ρχs[ChunkMax + j], Val(R)),
            ᶜM,
            ρ_new,
            vft,
        )
    end
    return nothing
end

@inline function _transport_chunks_third_order!(
    ρχs::Tuple{Vararg{Any, N}},
    ᶜM,
    ρ_new,
    ᶜJ,
    ᶠJF,
    ᶠdt_JF_wC,
    vft::Val{FT},
    ::Val{ChunkMax},
) where {N, FT, ChunkMax}
    if N <= ChunkMax
        _transport_chunk_third_order!(ρχs, ᶜM, ρ_new, ᶜJ, ᶠJF, ᶠdt_JF_wC, vft)
    else
        _transport_chunk_third_order!(
            ntuple(j -> ρχs[j], Val(ChunkMax)),
            ᶜM,
            ρ_new,
            ᶜJ,
            ᶠJF,
            ᶠdt_JF_wC,
            vft,
        )
        R = N - ChunkMax
        _transport_chunk_third_order!(
            ntuple(j -> ρχs[ChunkMax + j], Val(R)),
            ᶜM,
            ρ_new,
            ᶜJ,
            ᶠJF,
            ᶠdt_JF_wC,
            vft,
        )
    end
    return nothing
end

@inline function _transport_chunks_fct!(
    ρχs::Tuple{Vararg{Any, N}},
    nonnegs::Tuple{Vararg{Any, N}},
    ᶜM,
    ρ_new,
    ᶜJ,
    ᶜmass,
    ᶜρ0,
    ᶠJF,
    ᶠdt_JF_wC,
    ᶠc_face,
    vft::Val{FT},
    ::Val{ChunkMax},
) where {N, FT, ChunkMax}
    if N <= ChunkMax
        _transport_chunk_fct!(
            ρχs,
            nonnegs,
            ᶜM,
            ρ_new,
            ᶜJ,
            ᶜmass,
            ᶜρ0,
            ᶠJF,
            ᶠdt_JF_wC,
            ᶠc_face,
            vft,
        )
    else
        _transport_chunk_fct!(
            ntuple(j -> ρχs[j], Val(ChunkMax)),
            ntuple(j -> nonnegs[j], Val(ChunkMax)),
            ᶜM,
            ρ_new,
            ᶜJ,
            ᶜmass,
            ᶜρ0,
            ᶠJF,
            ᶠdt_JF_wC,
            ᶠc_face,
            vft,
        )
        R = N - ChunkMax
        _transport_chunk_fct!(
            ntuple(j -> ρχs[ChunkMax + j], Val(R)),
            ntuple(j -> nonnegs[ChunkMax + j], Val(R)),
            ᶜM,
            ρ_new,
            ᶜJ,
            ᶜmass,
            ᶜρ0,
            ᶠJF,
            ᶠdt_JF_wC,
            ᶠc_face,
            vft,
        )
    end
    return nothing
end

# Per-column `foreach_column` functor assembling the donor-cell matrix once and
# advancing up to 8 tracers under mode `M` (`:none`, `:first_order`,
# `:third_order`, or `:fct`).
struct TransportColumnOp{FT, M, NN}
    Δt::FT
    nonneg::NN
end

@inline function (op::TransportColumnOp{FT, :none})(
    ρχs::Tuple{Vararg{Any, N}},
    ρ_new,
    ᶜJ,
    ᶠlg,
    ᶠmass_flux,
) where {FT, N}
    Δt = op.Δt
    z = zero(FT)
    ᶠset_zero = Operators.SetBoundaryOperator(;
        bottom = Operators.SetValue(z),
        top = Operators.SetValue(z),
    )
    ᶜdiff = Operators.FaceDifferenceF2C()
    to_ft = ToFT{FT}()
    to_ext = ToExtensiveFlux{FT}()
    ᶠinterp = Operators.InterpolateC2F(;
        bottom = Operators.Extrapolate(),
        top = Operators.Extrapolate(),
    )

    ᶠJF = @. ᶠset_zero(to_ext(ᶠmass_flux, ᶠlg))
    ᶜρ0 = @. to_ft(ρ_new) + (Δt / to_ft(ᶜJ)) * ᶜdiff(ᶠJF)
    unrolled_foreach(StaticOneTo(N)) do i
        @inline
        @inbounds begin
            ρχ = ρχs[i]
            ᶜχ0 = @. ρχ / max(ᶜρ0, floatmin(FT))
            ᶠF = @. Δt * ᶠJF * ᶠinterp(ᶜχ0)
            @. ρχ -= ᶜdiff(ᶠF) / to_ft(ᶜJ)
        end
    end
    return nothing
end

@inline function (op::TransportColumnOp{FT, :first_order})(
    ρχs,
    ρ_new,
    ᶜJ,
    ᶠlg,
    ᶠmass_flux,
) where {FT}
    Δt = op.Δt
    z = zero(FT)
    ᶠset_zero = Operators.SetBoundaryOperator(;
        bottom = Operators.SetValue(z),
        top = Operators.SetValue(z),
    )
    to_ext = ToExtensiveFlux{FT}()
    donor_mat = DonorMatrixF2C(Δt)

    ᶠJF = @. ᶠset_zero(to_ext(ᶠmass_flux, ᶠlg))
    ᶜM = @. donor_mat(ᶠJF, ρ_new, ᶜJ)

    _transport_chunks_first_order!(ρχs, ᶜM, ρ_new, Val(FT), _batch_chunk_size(FT))
    return nothing
end

@inline function (op::TransportColumnOp{FT, :third_order})(
    ρχs,
    ρ_new,
    ᶜJ,
    ᶠlg,
    ᶠmass_flux,
) where {FT}
    Δt = op.Δt
    z = zero(FT)
    o = one(FT)
    ᶠset_zero = Operators.SetBoundaryOperator(;
        bottom = Operators.SetValue(z),
        top = Operators.SetValue(z),
    )
    to_ft = ToFT{FT}()
    to_ext = ToExtensiveFlux{FT}()
    donor_mat = DonorMatrixF2C(Δt)
    face_cfl = Operators.FaceCourantC2F(Δt)

    ᶠJF = @. ᶠset_zero(to_ext(ᶠmass_flux, ᶠlg))
    ᶜM = @. donor_mat(ᶠJF, ρ_new, ᶜJ)
    ᶜmass = @. to_ft(ᶜJ) * to_ft(ρ_new)
    ᶠc_face = @. face_cfl(ᶠJF, ᶜmass)
    ᶠdt_JF_wC = @. Δt * ᶠJF * ifelse(ᶠc_face > o, inv(ᶠc_face), o)

    _transport_chunks_third_order!(
        ρχs,
        ᶜM,
        ρ_new,
        ᶜJ,
        ᶠJF,
        ᶠdt_JF_wC,
        Val(FT),
        _batch_chunk_size(FT),
    )
    return nothing
end

@inline function (op::TransportColumnOp{FT, :fct})(
    ρχs,
    ρ_new,
    ᶜJ,
    ᶠlg,
    ᶠmass_flux,
) where {FT}
    Δt = op.Δt
    z = zero(FT)
    o = one(FT)
    ᶠset_zero = Operators.SetBoundaryOperator(;
        bottom = Operators.SetValue(z),
        top = Operators.SetValue(z),
    )
    ᶜdiff = Operators.FaceDifferenceF2C()
    to_ft = ToFT{FT}()
    to_ext = ToExtensiveFlux{FT}()
    donor_mat = DonorMatrixF2C(Δt)
    face_cfl = Operators.FaceCourantC2F(Δt)

    ᶠJF = @. ᶠset_zero(to_ext(ᶠmass_flux, ᶠlg))
    ᶜM = @. donor_mat(ᶠJF, ρ_new, ᶜJ)
    ᶜmass = @. to_ft(ᶜJ) * to_ft(ρ_new)
    ᶠc_face = @. face_cfl(ᶠJF, ᶜmass)
    ᶠdt_JF_wC = @. Δt * ᶠJF * ifelse(ᶠc_face > o, inv(ᶠc_face), o)
    ᶜρ0 = @. to_ft(ρ_new) + (Δt / to_ft(ᶜJ)) * ᶜdiff(ᶠJF)

    _transport_chunks_fct!(
        ρχs,
        op.nonneg,
        ᶜM,
        ρ_new,
        ᶜJ,
        ᶜmass,
        ᶜρ0,
        ᶠJF,
        ᶠdt_JF_wC,
        ᶠc_face,
        Val(FT),
        _batch_chunk_size(FT),
    )
    return nothing
end

function _launch_transport_batch!(
    ρχs::Tuple{Vararg{Fields.Field, N}},
    nonneg_tuple::Tuple{Vararg{Val, N}},
    ρ_new::Fields.Field,
    ᶜJ::Fields.Field,
    ᶠlg::Fields.Field,
    ᶠmass_flux::Fields.Field,
    Δt_ft::FT,
    ::Val{M},
    mask,
) where {N, FT, M}
    # At most 8 tracers per `foreach_column` launch, so that the
    # `_transport_chunks_*!` functions split them into at most two `SVector`
    # chunks (of 4 for `Float64`, one of 8 for `Float32`) without recursion.
    if N <= 8
        DataLayouts.foreach_column(
            TransportColumnOp{FT, M, typeof(nonneg_tuple)}(Δt_ft, nonneg_tuple),
            ρχs,
            ρ_new,
            ᶜJ,
            ᶠlg,
            ᶠmass_flux;
            mask = mask,
        )
    else
        _launch_transport_batch!(
            ntuple(i -> ρχs[i], Val(8)),
            ntuple(i -> nonneg_tuple[i], Val(8)),
            ρ_new,
            ᶜJ,
            ᶠlg,
            ᶠmass_flux,
            Δt_ft,
            Val(M),
            mask,
        )
        R = N - 8
        _launch_transport_batch!(
            ntuple(i -> ρχs[8 + i], Val(R)),
            ntuple(i -> nonneg_tuple[8 + i], Val(R)),
            ρ_new,
            ᶜJ,
            ᶠlg,
            ᶠmass_flux,
            Δt_ft,
            Val(M),
            mask,
        )
    end
    return nothing
end

"""
    implicit_vertical_transport!(
        ρχs, ρ_new, ᶠmass_flux, Δt;
        order = Val(:fct), nonneg = Val(false),
    )

Advance one cell-center conserved scalar `Fields.Field` or a `Tuple` of `Fields.Field`s
`ρχs` in place over step `Δt` by implicit donor-cell vertical transport with optional
third-order antidiffusive flux and Zalesak FCT limiting. Returns `nothing`.

# Arguments

  - `ρχs`: a cell-center `Fields.Field` or `Tuple` of cell-center `Fields.Field`s on
    `axes(ρ_new)`, holding pre-transport densities `(ρχ)⁰ = ρ⁰ χ⁰` where
    `ρ⁰ = ρ_new + (Δt / J) δ(JF)`, with `δ` the difference of face values across a cell.
  - `ρ_new`: post-transport cell-center density `Fields.Field` on a finite-difference or
    extruded space (`ρ_new > 0`).
  - `ᶠmass_flux`: cell-face `Fields.Field` on `Spaces.face_space(axes(ρ_new))` giving the
    upward-positive mass flux on interior faces. May hold a rank-1
    `Geometry.AbstractTensor{1}` (such as `Geometry.Contravariant3Vector`, converted via
    `Geometry.Jcontravariant3`) or a scalar `Real` extensive flux `JF`. Boundary faces are
    treated as impermeable (`JF = 0`), conserving the column integral `∑_k J_k (ρχ)_k` to
    rounding error.
  - `Δt`: time step size.

# Keyword Arguments

  - `order`: upwinding mode, one of `Val(:none)` (explicit central), `Val(:first_order)`
    (implicit donor-cell), `Val(:third_order)` (unlimited third-order), or `Val(:fct)`
    (Zalesak FCT limiting of the third-order increment of
    `Operators.Upwind3rdOrderFaceIncrementC2F`).
  - `nonneg`: lower-bound clamping flag for `Val(:fct)`. Either `Val(::Bool)` applied to
    all tracers, or a matching-length `Tuple` of `Val(::Bool)` for per-tracer control.

# Extended help

Executes inside `DataLayouts.foreach_column` with `mask = Spaces.get_mask(axes(ρ_new))` and
batched `MatrixFields.single_field_solve!` (parallel cyclic reduction across levels on GPUs,
Thomas elimination on CPUs) with zero heap allocations on CPUs.
"""
function implicit_vertical_transport!(
    ρχ::Fields.Field,
    ρ_new::Fields.Field,
    ᶠmass_flux::Fields.Field,
    Δt;
    order::Val{M} = Val(:fct),
    nonneg = Val(false),
) where {M}
    return implicit_vertical_transport!(
        (ρχ,),
        ρ_new,
        ᶠmass_flux,
        Δt;
        order = order,
        nonneg = nonneg,
    )
end

function implicit_vertical_transport!(
    ρχs::Tuple{Vararg{Fields.Field, N}},
    ρ_new::Fields.Field,
    ᶠmass_flux::Fields.Field,
    Δt;
    order::Val{M} = Val(:fct),
    nonneg = Val(false),
) where {N, M}
    _check_transport_mode(order)
    nonneg_tuple =
        unrolled_map(_validate_nonneg_flag, _per_tracer_tuple(nonneg, Val(N), "nonneg"))
    N == 0 && return nothing
    cspace, fspace = _column_solve_spaces(ρχs, ρ_new, ᶠmass_flux, "ρ_new", "ᶠmass_flux")
    Δt_ft = ConvertScalarToSpace{Spaces.undertype(cspace)}()(Δt)

    _launch_transport_batch!(
        ρχs,
        nonneg_tuple,
        ρ_new,
        Fields.local_geometry_field(cspace).J,
        Fields.local_geometry_field(fspace),
        ᶠmass_flux,
        Δt_ft,
        order,
        Spaces.get_mask(cspace),
    )
    return nothing
end
