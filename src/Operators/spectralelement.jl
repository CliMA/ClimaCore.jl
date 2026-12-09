"""
    FormType

Supertype of the singleton types [`StrongForm`](@ref) and [`WeakForm`](@ref),
which distinguish the variational form of a spectral element operator.

The strong and weak variants of an operator share the same interior
computation; they differ only in three form-dependent factors:

  - whether the derivative matrix is applied directly or transposed with a sign
    flip (from integration by parts); see `deriv_matrix`,
  - whether the argument is multiplied by the quadrature weights `W` or by
    one of the Jacobian factors `J` or `WJ`; see
    `materialize_quadrature_weighted` and `materialize_jacobian_weighted`,
  - whether the result is divided by the quadrature weights or by one of the
    Jacobian factors; see `quadrature_unweighted` and `jacobian_unweighted`.

Operators that have strong/weak variants use a `FormType` parameter; e.g.,
`Divergence()` is a `Divergence{StrongForm}`, and the weak divergence is
`Divergence{WeakForm}()`.
"""
abstract type FormType end

"""
    StrongForm()

The [`FormType`](@ref) of an operator that discretizes a derivative directly at
the quadrature points (e.g. [`Divergence`](@ref), [`Gradient`](@ref), and
[`Curl`](@ref)).
"""
struct StrongForm <: FormType end

"""
    WeakForm()

The [`FormType`](@ref) of an operator that discretizes the volume-integral
contribution of the corresponding weak-form expression, obtained after
integration by parts (e.g. [`Divergence{WeakForm}`](@ref Divergence),
[`Gradient{WeakForm}`](@ref Gradient), and [`Curl{WeakForm}`](@ref Curl)).
"""
struct WeakForm <: FormType end

# Lazy expression applying the component extractor f to each value of arg, with
# lg narrowed to just the metric f reads (at most one 3x3 tensor per point).
@inline @noconsts function components_broadcasted(f::F, basis, arg, lg) where {F}
    eltype′ = drop_auto_broadcasters(Utilities.safe_eltype(arg))
    metric = Geometry.metric_for_components_type(basis, eltype′, lg)
    return isnothing(metric) ? Base.broadcasted(Base.Fix2(f, nothing), arg) :
           Base.broadcasted(f, arg, metric)
end

# Multiply arg by, or divide dest by, the Jacobian factor for the given form:
# J for StrongForm, WJ for WeakForm; the weighted values are evaluated by own_point_values.
jacobian_weight(::StrongForm, arg) = Fields.local_geometry_field(arg).J
jacobian_weight(::WeakForm, arg) = Fields.local_geometry_field(arg).WJ
@inline @noconsts materialize_jacobian_weighted(form::FormType, arg) =
    own_point_values(Base.broadcasted(*, arg, jacobian_weight(form, arg)))
@inline @noconsts jacobian_unweighted(form, dest) =
    Base.broadcasted(/, dest, jacobian_weight(form, dest))

# Lazily multiply arg by, or divide dest by, the quadrature weights W = WJ / J
# for WeakForm operators; a no-op for StrongForm. In both forms arg is
# evaluated once via own_point_values, never in a shared buffer, which would stay live for
# the whole application and could share memory with the first dimension's intermediate.
@inline @noconsts materialize_quadrature_weighted(::StrongForm, arg) = own_point_values(arg)
@inline @noconsts function materialize_quadrature_weighted(::WeakForm, arg)
    (; WJ, J) = Fields.local_geometry_field(arg)
    has_private_buffers(arg) ||
        return own_point_values(Base.broadcasted(*, arg, Base.broadcasted(/, WJ, J)))
    return Base.broadcasted(*, maybe_private_buffer(arg), Base.broadcasted(/, WJ, J))
end

# The values that materialize_quadrature_weighted evaluates, as a lazy expression whose eltype
# is that of the intermediate values of an operator (see buffer_bytes).
quadrature_weighted(::StrongForm, arg) = arg
function quadrature_weighted(::WeakForm, arg)
    (; WJ, J) = Fields.local_geometry_field(arg)
    return Base.broadcasted(*, arg, Base.broadcasted(/, WJ, J))
end

@inline @noconsts quadrature_unweighted(::StrongForm, dest) = dest
@inline @noconsts function quadrature_unweighted(::WeakForm, dest)
    (; WJ, J) = Fields.local_geometry_field(dest)
    return Base.broadcasted(*, dest, Base.broadcasted(/, J, WJ))
end

# The derivative matrix for the given form: D for StrongForm, and its discrete
# integration-by-parts counterpart -Dᵀ for WeakForm.
deriv_matrix(::StrongForm, dest) = Quadratures.differentiation_matrix(
    Spaces.undertype(axes(dest)),
    Spaces.quadrature_style(axes(dest)),
)
deriv_matrix(::WeakForm, dest) = -deriv_matrix(StrongForm(), dest)'

# The matrix that remaps arg into dest: I for Interpolate (StrongForm), and
# (I⁻¹)ᵀ for Restrict (WeakForm); the two satisfy a discrete "interpolation by
# parts" identity.
interp_matrix(::StrongForm, dest, arg) = Quadratures.interpolation_matrix(
    Spaces.undertype(Fields.shared_space(dest)),
    Spaces.quadrature_style(Fields.shared_space(dest)),
    Spaces.quadrature_style(Fields.shared_space(arg)),
)
interp_matrix(::WeakForm, dest, arg) = interp_matrix(StrongForm(), arg, dest)'

# Tuple of the horizontal dimensions covered by a Field: (1, 2), (1,), (2,),
# or () (e.g., for a point or column Field).
function horizontal_dims(arg)
    (; Ni, Nj) = DataLayouts.vijh_params(arg)
    Nq = DataLayouts.nquadpoints(arg)
    return Nq == 1 ? () : Ni == Nj ? (1, 2) : (Ni == Nq ? 1 : 2,)
end

"""
    SpectralElementOperator

Operator applied to the quadrature points in each spectral element of a `Field`.
Each subtype must define [`return_eltype`](@ref) and [`apply_operator`](@ref).
"""
abstract type SpectralElementOperator <: AbstractOperator end

slab(op::SpectralElementOperator, _...) = op
level(op::SpectralElementOperator, _...) = op

struct SpectralStyle <: OperatorStyle end

OperatorStyle(::SpectralElementOperator) = SpectralStyle()
slice_operator(::SpectralStyle) = slab

const SpectralBroadcasted{F} = Broadcast.Broadcasted{SpectralStyle, <:Any, F}
const SpectralOperatorBroadcasted{Op <: SpectralElementOperator} = SpectralBroadcasted{Op}

# The muladd_slab! variants loop over DataLayouts instead of Fields so slicing
# does not construct a new space type per distinct argument type. Instantiate so
# every node carries its own axes; without them, Base recombines the arguments'
# axes once per node per quadrature point.
slab_data(arg) = Broadcast.instantiate(Fields.field_values(Base.broadcastable(arg)))

# Zero out the destination before calling muladd_slab! or one of its variants.
@inline muladd_slab_init!(dest) =
    fill!(slab_data(dest), zero(eltype(Base.broadcastable(dest))))

# Read one point of a muladd_slab! argument. A fused lazy expression (see
# fused_buffer) is evaluated at the point rather than sliced: slicing would
# rebuild its axes-free Broadcasted tree at every point.
@inline @noconsts arg_point_value(arg_data, i, j) =
    @inbounds DataLayouts.unchecked_column(arg_data, i, j, 1)[]
@inline @noconsts arg_point_value(bc::DataLayouts.LazyDataLayout, i, j) =
    @inbounds Base.Broadcast._broadcast_getindex(bc, CartesianIndex(1, i, j, 1))

# arg_data, or a view of it that only reads the calling thread's own points, which device
# extensions provide when it is cheaper (e.g., registers instead of exchanges between threads).
own_values(arg_data) = arg_data

# The function passed to unrolled_sum in muladd_slab!; @inline, since past the
# inliner's threshold CPUs would call it once per term.
sum_value(matrix, arg_value::F, dim::Union{Val{:i}, Val{:j}}, i, j) where {F} =
    dim isa Val{:i} ?
    (@inline i′ -> (@inbounds matrix[i, i′] * arg_value(i′, j))) :
    (@inline j′ -> (@inbounds matrix[j, j′] * arg_value(i, j′)))

# Indices summed over by the muladd_slab! variants, as a Tuple (a compile-time
# constant) rather than a UnitRange, so unrolled_sum stays on UnrolledUtilities'
# Tuple fast path instead of its generic output-type-promotion chain
# (re-inferred per matrix/argument type combination).
@inline summed_indices(matrix) = ntuple(identity, Val(size(matrix, 2)))

# Set dest_slice .+= matrix * arg_slice for each 1D i or j slice of the inputs.
# All threads that materialize arg must be synchronized before this is called.
# A single thread owning the whole slab (as on CPUs) visits a slice as a unit;
# otherwise each thread may only write the destination points in its own
# registers (see register_similar), so it visits them one at a time, in rounds.
@inline @noconsts muladd_slab!(dest, matrix, arg, dim) =
    has_private_buffers(dest) ? sliced_muladd_slab!(dest, matrix, arg, dim) :
    pointwise_muladd_slab!(dest, matrix, arg, dim)

@inline function pointwise_muladd_slab!(dest, matrix, arg, dim)
    arg_data = slab_data(arg)
    DataLayouts.update_points!(+, slab_data(dest), column) do dest_index
        (i, j, _) = Tuple(dest_index)
        arg_value(i′, j′) = arg_point_value(arg_data, i′, j′)
        @inbounds unrolled_sum(
            sum_value(matrix, arg_value, dim, i, j),
            summed_indices(matrix),
        )
    end
end

# Destination indices come from each_slice_index so their bounds checks are
# still elided under --check-bounds: an index of unproven provenance lets
# dest's MArray escape into the check's error path, moving it to the heap.
# The point-read closure is @inline, since it exceeds the threshold and calls block folding.
@inline @noconsts function sliced_muladd_slab!(dest, matrix, arg, dim)
    (arg_data, dest_data) = (slab_data(arg), slab_data(dest))
    n′s = summed_indices(matrix)
    indices = DataLayouts.each_slice_index(column, dest_data)
    ordered(k, n) = dim isa Val{:i} ? (k, n) : (n, k)
    @inbounds for n in axes(indices, dim isa Val{:i} ? 2 : 1)
        @inline @noconsts point_value(n′) = arg_point_value(arg_data, ordered(n′, n)...)
        values = unrolled_map(point_value, n′s)
        for k in axes(indices, dim isa Val{:i} ? 1 : 2)
            column(dest_data, Tuple(indices[ordered(k, n)..., 1])...)[] +=
                unrolled_sum(n′ -> matrix[k, n′] * values[n′], n′s)
        end
    end
end

# Like muladd_slab!, but skipping output points beyond the size of arg along
# the non-sliced dimension or of matrix along the sliced one; either can occur
# in sequential_muladd_slab!, where partial_result is larger; arg must allow branching.
@inline function clipped_muladd_slab!(dest, matrix, arg, dim)
    arg_data = slab_data(arg)
    DataLayouts.foreach_column(
        slab_data(dest); enumerate = Val(true),
    ) do dest_index, dest_point
        (i, j, _) = Tuple(dest_index)
        arg_value(i′, j′) = arg_point_value(arg_data, i′, j′)
        (; Ni, Nj) = DataLayouts.vijh_params(arg_data)
        Nq = size(matrix, 1)
        in_bounds = dim isa Val{:i} ? (i <= Nq && j <= Nj) : (i <= Ni && j <= Nq)
        in_bounds && @inbounds dest_point[] += unrolled_sum(
            sum_value(matrix, arg_value, dim, i, j),
            summed_indices(matrix),
        )
        nothing
    end
end

# Set dest_slice[n] .+= (matrix * Fₙ)[n] for each 1D i or j slice of the inputs,
# where Fₙ = (arg1[n] + arg1) * (arg2[n] + arg2) / 2 is a slice of the symmetric
# two-point flux tensor F[n, m] = (arg1[n] + arg1[m]) * (arg2[n] + arg2[m]) / 2.
@inline @noconsts function split_muladd_slab!(dest, matrix, arg1, arg2, dim)
    arg1_data = slab_data(arg1)
    arg2_data = slab_data(arg2)
    DataLayouts.update_points!(+, slab_data(dest), column) do dest_index
        (i, j, _) = Tuple(dest_index)
        @noconsts arg1_value(i′, j′) = arg_point_value(arg1_data, i′, j′)
        arg2_value(i′, j′) = arg_point_value(arg2_data, i′, j′)
        # The destination point is the calling thread's own (see update_points!).
        arg1_ij = arg_point_value(own_values(arg1_data), i, j)
        arg2_ij = arg_point_value(own_values(arg2_data), i, j)
        @noconsts flux_value(i′, j′) =
            @inbounds (arg1_ij + arg1_value(i′, j′)) * (arg2_ij + arg2_value(i′, j′)) / 2
        @inbounds unrolled_sum(
            sum_value(matrix, flux_value, dim, i, j),
            summed_indices(matrix),
        )
    end
end

# Apply clipped_muladd_slab! along all available horizontal dimensions (or plain
# muladd_slab! when only one is available), reading arg at other threads' points, so a
# buffer arg is published first: by a synchronization along one dimension, and along two by
# the allocation of partial_result, which synchronizes (see the buffer reuse invariant). The
# two synchronizations after that make every write to partial_result visible before it is
# read, and every read complete before its buffer can be reused.
@inline sequential_muladd_slab!(dest, matrix, arg, offset = Val(0)) =
    if horizontal_dims(arg) == (1,)
        reads_buffer(arg) && DataLayouts.synchronize(DataLayouts.DataScope(arg))
        muladd_slab!(dest, matrix, arg, Val(:i))
    elseif horizontal_dims(arg) == (2,)
        reads_buffer(arg) && DataLayouts.synchronize(DataLayouts.DataScope(arg))
        muladd_slab!(dest, matrix, arg, Val(:j))
    elseif horizontal_dims(arg) == (1, 2)
        # partial_result crosses threads (the :j pass reads the :i pass's
        # points), so it must be a shared buffer, never registers, placed after arg's.
        partial_result =
            DataLayouts.nquadpoints(dest) > DataLayouts.nquadpoints(arg) ?
            buffer_similar(dest, eltype(dest), offset) :
            buffer_similar(arg, eltype(arg), offset)
        muladd_slab_init!(partial_result)
        clipped_muladd_slab!(partial_result, matrix, arg, Val(:i))
        DataLayouts.synchronize(DataLayouts.DataScope(partial_result))
        clipped_muladd_slab!(dest, matrix, partial_result, Val(:j))
        DataLayouts.synchronize(DataLayouts.DataScope(partial_result))
    end

# Zero out dest, then muladd! each dimension h's contribution, materialized by
# intermediate(Val(h)). The two intermediates have the same byte size and would
# alias, so each is materialized, used, and retired before the next; when they
# are in buffers, the synchronizations enforce this (the last one also protects
# later applications). See the buffer reuse invariant in apply_operator.
@inline @noconsts function muladd_slab_dims!(
    muladd!::M, intermediate::I, scope, dims, dest, matrix, trailing_args...,
) where {M, I}
    muladd_slab_init!(dest)
    if unrolled_in(1, dims)
        arg = intermediate(Val(1))
        syncs = unrolled_any(reads_buffer, (arg, trailing_args...))
        syncs && DataLayouts.synchronize(scope)
        muladd!(dest, matrix, arg, trailing_args..., Val(:i))
        syncs && DataLayouts.synchronize(scope)
    end
    if unrolled_in(2, dims)
        arg = intermediate(Val(2))
        syncs = unrolled_any(reads_buffer, (arg, trailing_args...))
        syncs && DataLayouts.synchronize(scope)
        muladd!(dest, matrix, arg, trailing_args..., Val(:j))
        syncs && DataLayouts.synchronize(scope)
    end
    return dest
end

# Whether arg can be a buffer that threads write in the same loop (see materialize_buffer),
# so that reading it at other threads' points must be synchronized with its writes: any
# Field except one read through other threads' registers (see allows_branching).
@inline reads_buffer(arg) = arg isa Field && allows_branching(arg)

# Contravariant component along horizontal dimension h of a Jacobian-weighted
# argument, and the covariant basis vector eʰ that Gradient multiplies by.
@inline @noconsts materialize_contravariant(::Val{h}, arg, lg, offset = Val(0)) where {h} =
    cached_arg(
        components_broadcasted(
            h == 1 ? Geometry.contravariant1 : Geometry.contravariant2,
            Geometry.Contravariant(),
            arg,
            lg,
        ),
        Val(true),
        offset,
    )
@inline covariant_basis_vector(::Val{h}) where {h} =
    h == 1 ? Geometry.Covariant1Vector(true) : Geometry.Covariant2Vector(true)

# Levi-Civita contraction εʰⁿᵐ argₙ eₘ of a quadrature-weighted argument, whose
# two nonzero terms reinterpret the covariant components f₁ and f₂ of arg as the
# contravariant vectors V₁ and V₂. A term is dropped when arg's values are covariant
# vectors without its component (e.g., the third of a Covariant12Vector), since it
# is zero everywhere but would be exchanged between threads like any other value.
@inline @noconsts materialize_levi_civita(dim, arg, lg) =
    cached_arg(levi_civita(dim, arg, lg), Val(true))
@inline @noconsts function levi_civita(::Val{h}, arg, lg) where {h}
    (V₁, f₁, n₁, V₂, f₂, n₂) =
        h == 1 ?
        (
            Geometry.Contravariant3Vector, Geometry.covariant2, 2,
            Geometry.Contravariant2Vector, Geometry.covariant3, 3,
        ) :
        (
            Geometry.Contravariant1Vector, Geometry.covariant3, 3,
            Geometry.Contravariant3Vector, Geometry.covariant1, 1,
        )
    @noconsts term(V, f) =
        Base.broadcasted(V, components_broadcasted(f, Geometry.Covariant(), arg, lg))
    T = drop_auto_broadcasters(Utilities.safe_eltype(arg))
    (has₁, has₂) = (has_covariant_component(T, n₁), has_covariant_component(T, n₂))
    return has₁ && !has₂ ? term(V₁, f₁) :
           has₂ && !has₁ ? Base.broadcasted(-, term(V₂, f₂)) :
           Base.broadcasted(-, term(V₁, f₁), term(V₂, f₂))
end
@inline has_covariant_component(::Type{<:Geometry.CovariantVector{<:Any, I}}, n) where {I} =
    unrolled_in(n, I)
@inline has_covariant_component(::Type, _) = true

"""
    div = Divergence()              # strong form, == Divergence{StrongForm}()
    wdiv = Divergence{WeakForm}()   # weak form
    div.(u)

Compute the per-element spectral divergence of a vector field ``u``.
`Divergence()` computes the strong form; `Divergence{WeakForm}()` computes the
weak form (the volume-integral contribution obtained after integration by
parts), distinguished by the [`FormType`](@ref) parameter.

# Strong form

The divergence of a vector field ``u`` is defined as

```math
\\nabla \\cdot u = \\sum_i \\frac{1}{J} \\frac{\\partial (J u^i)}{\\partial \\xi^i}
```

where ``J`` is the Jacobian determinant, ``u^i`` is the ``i``th contravariant
component of ``u``.

This is discretized by

```math
\\sum_i I \\left\\{\\frac{1}{J} \\frac{\\partial (I\\{J u^i\\})}{\\partial \\xi^i} \\right\\}
```

where ``I\\{x\\}`` is the interpolation operator that projects to the
unique polynomial interpolating ``x`` at the quadrature points. In matrix
form, this can be written as

```math
J^{-1} \\sum_i D_i J u^i
```

where ``D_i`` is the derivative matrix along the ``i``th dimension.

# Weak form

The weak divergence is the scalar field ``\\theta \\in V_0`` such
that for all ``\\phi\\in V_0``

```math
\\int_\\Omega \\phi \\theta \\, d \\Omega
=
- \\int_\\Omega (\\nabla \\phi) \\cdot u \\,d \\Omega
```

where ``V_0`` is the space of ``u``. It arises as the contribution
of the volume integral after applying integration by parts to the weak form
expression of the divergence

```math
\\int_\\Omega \\phi (\\nabla \\cdot u) \\, d \\Omega
=
- \\int_\\Omega (\\nabla \\phi) \\cdot u \\,d \\Omega
+ \\oint_{\\partial \\Omega} \\phi (u \\cdot n) \\,d \\sigma
```

It can be written in matrix form as

```math
ϕ^\\top WJ θ = - \\sum_i (D_i ϕ)^\\top WJ u^i
```

which reduces to

```math
θ = -(WJ)^{-1} \\sum_i D_i^\\top WJ u^i
```

where ``W`` is the diagonal matrix of quadrature weights.

# References

  - [Taylor2010](@cite), equation 15.
"""
struct Divergence{F <: FormType} <: SpectralElementOperator end
Divergence() = Divergence{StrongForm}()

return_space(::Divergence, arg) = Fields.shared_space(arg)
return_eltype(::Divergence, arg) = Geometry.divergence_result_type(eltype(arg))

# Strong form is J⁻¹ ∑ₕ Dₕ J argʰ;
# weak form is -(WJ)⁻¹ ∑ₕ Dₕᵀ WJ argʰ.
@noconsts function apply_operator(op::Divergence{F}, arg) where {F}
    dims = horizontal_dims(arg)
    lg = Fields.local_geometry_field(arg)
    arg′ = materialize_jacobian_weighted(F(), arg)
    dest = register_similar(arg, return_eltype(op, arg))
    matrix = isempty(dims) ? nothing : deriv_matrix(F(), dest)
    @inline contravariant(dim) = materialize_contravariant(dim, arg′, lg)
    muladd_slab_dims!(
        muladd_slab!, contravariant, DataLayouts.DataScope(arg), dims, dest, matrix,
    )
    return jacobian_unweighted(F(), constant_field(dest))
end

# The contravariant component cached per dimension has the type of the divergence of the
# Jacobian-weighted argument, and the dimensions share one buffer (see the buffer reuse
# invariant in apply_operator).
@noconsts buffer_bytes(bc::SpectralOperatorBroadcasted{<:Divergence{F}}) where {F} =
    isempty(horizontal_dims(bc.args[1])) ? 0 :
    cached_bytes(bc.args[1], weighted_divergence_type(F(), bc.args[1]))

weighted_divergence_type(form, arg) = Geometry.divergence_result_type(
    eltype(Base.broadcasted(*, arg, jacobian_weight(form, arg))),
)

"""
    split_div = SplitDivergence()
    split_div.(ρu, ψ)

Compute the divergence of the product `ρu * ψ` using a split-form
(entropy-stable) discretization.

This operator is designed for the advection of scalar quantities in
conservation laws (e.g., thermodynamic variables or tracers). By evaluating the
divergence using an average of the conservative and advective forms, this
formulation cancels aliasing errors that arise from the product of two
spectrally variable fields, which inhibits the growth of quadratic instabilities
(such as cold temperature spikes) without requiring hyperviscosity.

# Arguments

  - `ρu`: The transport vector field, typically the mass flux. It must be a
    vector quantity (e.g., `Geometry.Contravariant12Vector`).
  - `ψ`: The specific scalar quantity to be advected (e.g., specific total
    energy ``e_{tot}`` or specific humidity ``q_{tot}``).

# Mathematical Formulation

## Continuous

The split form of the divergence operator is defined as the arithmetic mean of
the conservative and advective forms:

```math
\\nabla \\cdot (\\rho \\mathbf{u} \\psi)|_\\textrm{split} =
    \\frac{1}{2} \\nabla \\cdot (\\rho \\mathbf{u} \\psi) +
    \\frac{1}{2} \\left(
        \\psi \\nabla \\cdot (\\rho \\mathbf{u}) +
        \\rho \\mathbf{u} \\cdot \\nabla \\psi
    \\right)
```

## Discrete

The discretized split operator is equivalent to using the strong formulation of
the gradient operator and the weak formulation of the divergence operator:

```math
\\textrm{split_div}(\\rho \\mathbf{u}, \\psi) =
    \\frac{1}{2} \\textrm{wdiv}(\\rho \\mathbf{u} \\psi) +
    \\frac{1}{2} \\left(
        \\psi \\textrm{wdiv}(\\rho \\mathbf{u}) +
        \\rho \\mathbf{u} \\cdot \\textrm{grad}(\\psi)
    \\right)
```

Swapping the weak and strong formulations in the last two terms also results in
the same operator. The discrete form of the divergence theorem, which stems from
the generalized summation-by-parts (SBP) property, guarantees that the integral
of the first term vanishes,

```math
\\int_\\Omega \\textrm{wdiv}(\\rho \\mathbf{u} \\psi) dV = 0
```

while the integrals of the other two terms cancel out,

```math
\\int_\\Omega \\psi \\textrm{wdiv}(\\rho \\mathbf{u}) dV =
    -\\int_\\Omega \\rho \\mathbf{u} \\cdot \\textrm{grad}(\\psi) dV
```

So, this discretization ensures that the split operator conserves the integral
of ``\\rho \\mathbf{u} \\psi``.

## Two-Point

A more compact representation of the discretized operator can be obtained with
the symmetric two-point flux, whose values in one dimension are

```math
(F^1)_{ij} =
    \\frac{1}{2} (\\rho_i J_i (u^1)_i + \\rho_j J_j (u^1)_j) (\\psi_i + \\psi_j)
```

With ``D`` denoting the spectral derivative matrix, the split operator in one
dimension can be expressed as

```math
\\textrm{split_div}(\\rho \\mathbf{u}, \\psi)_i =
    \\frac{1}{J_i} \\sum_{j \\neq i} D_{ij} (F^1)_{ij}
```

In two dimensions, ``F^1`` and the analogous quantity ``F^2`` provide a similar
expression for the split divergence, with the one-dimensional operator applied
sequentially along each dimension.

# Properties

 1. **Conservation:** The split operator conserves ``\\rho \\mathbf{u} \\psi``.
 2. **Consistency:** If ``\\psi = 1``, the split operator degenerates to the
    weak formulation of ``\\nabla \\cdot \\rho \\mathbf{u}`` (mass continuity).
 3. **Complexity:** The split operator has the same ``O(N^2)`` complexity per
    element as the strong and weak operators, but needs twice as many
    operations.

# References

  - Fisher, T. C., & Carpenter, M. H. (2013). High-order entropy stable finite difference schemes for nonlinear conservation laws: Finite domains. Journal of Computational Physics, 252, 518-557. [https://doi.org/10.1016/j.jcp.2013.06.014](https://doi.org/10.1016/j.jcp.2013.06.014)
  - Gassner, G. J. (2013). A skew-symmetric discontinuous Galerkin spectral element discretization and its relation to SBP-SAT finite difference methods. SIAM Journal on Scientific Computing, 35, A1233-A1253. [https://doi.org/10.1137/120890144](https://doi.org/10.1137/120890144)
"""
struct SplitDivergence <: SpectralElementOperator end

return_space(::SplitDivergence, arg1, _) = Fields.shared_space(arg1)
return_eltype(::SplitDivergence, arg1, arg2) = Utilities.return_type(
    *,
    Tuple{Geometry.divergence_result_type(eltype(arg1)), eltype(arg2)},
)

# Split form at index n is J⁻¹ ∑ₕ [Dₕ - Diag(Dₕ)] Fʰ[n, :], where F[n, :] is a
# slice of the tensor F[n, m] = (arg1[n] + arg1[m]) * (arg2[n] + arg2[m]) / 2.
@noconsts function apply_operator(op::SplitDivergence, arg1, arg2)
    dims = horizontal_dims(arg1)
    lg = Fields.local_geometry_field(arg1)
    arg1′ = materialize_jacobian_weighted(StrongForm(), arg1)
    # Like the intermediates, arg2 is read at other threads' points; a Field in memory is
    # also cached when threads can exchange its values without synchronizing (see
    # reads_buffer), which replaces each thread's reads of other points with one read.
    arg2′ =
        arg2 isa Field && !has_private_buffers(arg2) ?
        cached_values(DataLayouts.DataScope(arg2), arg2, Val(true)) :
        cached_arg(arg2, Val(true))
    dest = register_similar(arg1, return_eltype(op, arg1, arg2))
    matrix = if isempty(dims)
        nothing
    else
        full_matrix = deriv_matrix(StrongForm(), dest)
        full_matrix - LinearAlgebra.Diagonal(full_matrix)
    end
    # The intermediates are live at the same time as a buffer of arg2′, so they follow it.
    offset = shared_buffer_bytes(arg2′)
    @inline contravariant(dim) = materialize_contravariant(dim, arg1′, lg, offset)
    muladd_slab_dims!(
        split_muladd_slab!, contravariant, DataLayouts.DataScope(arg1), dims, dest,
        matrix, arg2′,
    )
    return jacobian_unweighted(StrongForm(), constant_field(dest))
end

# The dimensions share one buffer, as in Divergence.
buffer_bytes(bc::SpectralOperatorBroadcasted{<:SplitDivergence}) =
    (
        isempty(horizontal_dims(bc.args[1])) ? 0 :
        cached_bytes(bc.args[1], weighted_divergence_type(StrongForm(), bc.args[1]))
    ) + (is_cached(bc.args[2]) ? cached_bytes(bc.args[2]) : 0)

"""
    grad = Gradient()              # strong form, == Gradient{StrongForm}()
    wgrad = Gradient{WeakForm}()   # weak form
    grad.(f)

Compute the gradient of `f` on each element, returning a
`CovariantVector`-field. `Gradient()` computes the strong form;
`Gradient{WeakForm}()` computes the weak form (the volume-integral
contribution obtained after integration by parts), distinguished by the
[`FormType`](@ref) parameter.

# Strong form

The ``i``th covariant component of the gradient is the partial derivative with
respect to the reference element:

```math
(\\nabla f)_i = \\frac{\\partial f}{\\partial \\xi^i}
```

Discretely, this can be written in matrix form as

```math
D_i f
```

where ``D_i`` is the derivative matrix along the ``i``th dimension.

# Weak form

The weak gradient is the vector field ``\\theta \\in V_0`` such that
for all ``\\phi \\in V_0``

```math
\\int_\\Omega \\phi \\cdot \\theta \\, d \\Omega
=
- \\int_\\Omega (\\nabla \\cdot \\phi) f \\, d\\Omega
```

where ``V_0`` is the space of ``f``. It arises from the contribution
of the volume integral after applying integration by parts to the weak form
expression of the gradient

```math
\\int_\\Omega \\phi \\cdot (\\nabla f) \\, d \\Omega
=
- \\int_\\Omega f (\\nabla \\cdot \\phi) \\, d\\Omega
+ \\oint_{\\partial \\Omega} f (\\phi \\cdot n) \\, d \\sigma
```

In matrix form, this becomes

```math
{\\phi^i}^\\top W J \\theta_i = - ( J^{-1} D_i J \\phi^i )^\\top W J f
```

which reduces to

```math
\\theta_i = -W^{-1} D_i^\\top W f
```

# References

  - [Taylor2010](@cite), equation 16.
"""
struct Gradient{F <: FormType} <: SpectralElementOperator end
Gradient() = Gradient{StrongForm}()

return_space(::Gradient, arg) = Fields.shared_space(arg)
return_eltype(::Gradient, arg) =
    Geometry.gradient_result_type(Val(horizontal_dims(arg)), eltype(arg))

# Strong form is ∑ₕ Dₕ eʰ ⊗ f, weak form is -W⁻¹ ∑ₕ Dₕᵀ eʰ ⊗ W f.
@noconsts function apply_operator(op::Gradient{F}, arg) where {F}
    dims = horizontal_dims(arg)
    arg′ = materialize_quadrature_weighted(F(), arg)
    dest = register_similar(arg, return_eltype(op, arg))
    matrix = isempty(dims) ? nothing : deriv_matrix(F(), dest)
    @inline eʰ_arg′(dim) =
        fused_buffer(Base.broadcasted(⊗, (covariant_basis_vector(dim),), arg′))
    muladd_slab_dims!(
        muladd_slab!, eʰ_arg′, DataLayouts.DataScope(arg), dims, dest, matrix,
    )
    return quadrature_unweighted(F(), constant_field(dest))
end

# The term eʰ ⊗ arg′ cached per dimension holds one dimension's part of the gradient.
@noconsts function buffer_bytes(bc::SpectralOperatorBroadcasted{<:Gradient{F}}) where {F}
    arg = bc.args[1]
    value_type = eltype(quadrature_weighted(F(), arg))
    gradient_type = Geometry.gradient_result_type(Val(horizontal_dims(arg)), value_type)
    return cached_bytes(arg, gradient_type)
end

"""
    curl = Curl()              # strong form, == Curl{StrongForm}()
    wcurl = Curl{WeakForm}()   # weak form
    curl.(u)

Compute the per-element spectral curl of a covariant vector field ``u``.
`Curl()` computes the strong form; `Curl{WeakForm}()` computes the weak form
(the volume-integral contribution obtained after integration by parts),
distinguished by the [`FormType`](@ref) parameter.

The vector field ``u`` must be explicitly converted to a `CovariantVector`, as
then the curl is independent of the local metric tensor.

# Strong form

The curl of a vector field ``u`` is a vector field with contravariant components

```math
(\\nabla \\times u)^i = \\frac{1}{J} \\sum_{jk} \\epsilon^{ijk} \\frac{\\partial u_k}{\\partial \\xi^j}
```

where ``J`` is the Jacobian determinant, ``u_k`` is the ``k``th covariant
component of ``u``, and ``\\epsilon^{ijk}`` are the [Levi-Civita
symbols](https://en.wikipedia.org/wiki/Levi-Civita_symbol#Three_dimensions_2).
In other words

```math
\\begin{bmatrix}
  (\\nabla \\times u)^1 \\\\
  (\\nabla \\times u)^2 \\\\
  (\\nabla \\times u)^3
\\end{bmatrix}
=
\\frac{1}{J} \\begin{bmatrix}
  \\frac{\\partial u_3}{\\partial \\xi^2} - \\frac{\\partial u_2}{\\partial \\xi^3} \\\\
  \\frac{\\partial u_1}{\\partial \\xi^3} - \\frac{\\partial u_3}{\\partial \\xi^1} \\\\
  \\frac{\\partial u_2}{\\partial \\xi^1} - \\frac{\\partial u_1}{\\partial \\xi^2}
\\end{bmatrix}
```

In matrix form, this becomes

```math
\\epsilon^{ijk} J^{-1} D_j u_k
```

Unused dimensions are dropped: e.g. the 2D curl of a `Covariant12Vector`-field
returns a `Contravariant3Vector`.

# Weak form

The weak curl is the vector field ``\\theta \\in V_0`` such that for
all ``\\phi \\in V_0``

```math
\\int_\\Omega \\phi \\cdot \\theta \\, d \\Omega
=
\\int_\\Omega (\\nabla \\times \\phi) \\cdot u \\,d \\Omega
```

where ``V_0`` is the space of ``u``. It arises from the contribution
of the volume integral after applying integration by parts to the weak form
expression of the curl

```math
\\int_\\Omega \\phi \\cdot (\\nabla \\times u) \\,d\\Omega
=
\\int_\\Omega (\\nabla \\times \\phi) \\cdot u \\,d \\Omega
- \\oint_{\\partial \\Omega} (\\phi \\times u) \\cdot n \\,d\\sigma
```

In matrix form, this becomes

```math
{\\phi_i}^\\top W J \\theta^i = (J^{-1} \\epsilon^{kji} D_j \\phi_i)^\\top W J u_k
```

which, by using the anti-symmetry of the Levi-Civita symbol, reduces to

```math
\\theta^i = - \\epsilon^{ijk} (WJ)^{-1} D_j^\\top W u_k
```

# References

  - [Taylor2010](@cite), equation 17.
"""
struct Curl{F <: FormType} <: SpectralElementOperator end
Curl() = Curl{StrongForm}()

return_space(::Curl, arg) = Fields.shared_space(arg)
return_eltype(::Curl, arg) =
    Geometry.curl_result_type(Val(horizontal_dims(arg)), eltype(arg))

# Strong form is J⁻¹ ∑ₕₙₘ εʰⁿᵐ Dₕ argₙ eₘ;
# weak form is -(WJ)⁻¹ ∑ₕₙₘ εʰⁿᵐ Dₕᵀ W argₙ eₘ.
@noconsts function apply_operator(op::Curl{F}, arg) where {F}
    dims = horizontal_dims(arg)
    lg = Fields.local_geometry_field(arg)
    arg′ = materialize_quadrature_weighted(F(), arg)
    dest = register_similar(arg, return_eltype(op, arg))
    matrix = isempty(dims) ? nothing : deriv_matrix(F(), dest)
    @inline @noconsts εʰⁿᵐ_arg′ₙ_eₘ(dim) = materialize_levi_civita(dim, arg′, lg)
    muladd_slab_dims!(
        muladd_slab!, εʰⁿᵐ_arg′ₙ_eₘ, DataLayouts.DataScope(arg), dims, dest, matrix,
    )
    return jacobian_unweighted(F(), constant_field(dest))
end

@noconsts function buffer_bytes(bc::SpectralOperatorBroadcasted{<:Curl{F}}) where {F}
    (arg,) = bc.args
    (dims, lg) = (horizontal_dims(arg), Fields.local_geometry_field(arg))
    term_bytes(dim) =
        cached_bytes(arg, eltype(levi_civita(dim, quadrature_weighted(F(), arg), lg)))
    # The terms cached per dimension can differ in type, and share one buffer (see the
    # buffer reuse invariant in apply_operator).
    return max(
        unrolled_in(1, dims) ? term_bytes(Val(1)) : 0,
        unrolled_in(2, dims) ? term_bytes(Val(2)) : 0,
    )
end

abstract type TensorOperator <: SpectralElementOperator end

return_space(op::TensorOperator, _) = op.space
return_eltype(::TensorOperator, arg) = eltype(arg)

Base.@propagate_inbounds slab(op::TensorOperator, inds...) =
    unionall_type(typeof(op))(slab(op.space, inds...))
Base.@propagate_inbounds level(op::TensorOperator, inds...) =
    unionall_type(typeof(op))(level(op.space, inds...))

Adapt.adapt_structure(to, op::TensorOperator) =
    unionall_type(typeof(op))(Adapt.adapt(to, op.space))

"""
    i = Interpolate(space)
    i.(f)

Interpolate `f` to `space`. If `space` has equal or higher polynomial degree
than the space of `f`, this is exact; otherwise it is lossy.

In matrix form, it is the linear operator

```math
I = \\bigotimes_i I_i
```

where ``I_i`` is the barycentric interpolation matrix in the ``i``th dimension.

See also [`Restrict`](@ref).
"""
struct Interpolate{S} <: TensorOperator
    space::S
end

"""
    r = Restrict(space)
    r.(f)

Compute the projection of a field `f` on ``V_0`` to a lower degree
polynomial space `space` (``V_0^*``). `space` must be on the same
topology as the space of `f`, but have a lower polynomial degree.

It is defined as the field ``\\theta \\in V_0^*`` such that for all ``\\phi \\in V_0^*``

```math
\\int_\\Omega \\phi \\theta \\,d\\Omega = \\int_\\Omega \\phi f \\,d\\Omega
```

In matrix form, this is

```math
\\phi^\\top W^* J^* \\theta = (I \\phi)^\\top WJ f
```

where ``W^*`` and ``J^*`` are the quadrature weights and Jacobian determinant of
``V_0^*``, and ``I`` is the interpolation operator (see [`Interpolate`](@ref))
from ``V_0^*`` to ``V_0``. This reduces to

```math
\\theta = (W^* J^*)^{-1} I^\\top WJ f
```
"""
struct Restrict{S} <: TensorOperator
    space::S
end

# Interpolate leaves its argument unweighted, while Restrict weights it by WJ
# and divides the result by WJ.
tensor_form(::Interpolate) = StrongForm()
tensor_form(::Restrict) = WeakForm()
tensor_weighted(::Interpolate, arg) = materialize_buffer(arg)
# Restrict reads the lazily weighted argument at other threads' points, so register-resident
# values are republished through a buffer (which the partial result of
# sequential_muladd_slab! is placed after).
tensor_weighted(::Restrict, arg) =
    let weighted = Base.broadcasted(*, arg, jacobian_weight(WeakForm(), arg))
        DataLayouts.stored_in_registers(Fields.field_values(arg)) ?
        materialize_buffer(weighted) : maybe_private_buffer(weighted)
    end
tensor_unweighted(::Interpolate, dest) = dest
tensor_unweighted(::Restrict, dest) = jacobian_unweighted(WeakForm(), dest)

@noconsts function apply_operator(op::TensorOperator, arg)
    arg′ = tensor_weighted(op, arg)
    # The destination's shape comes from the output space's local geometry type
    # (not a value, which would make the buffer's size dynamic and its
    # allocation dynamically dispatched) and its scope from the argument.
    dest_space = slab(op.space, 1, 1)
    dest_shape = DataLayouts.reassign(
        Spaces.local_geometry_data(dest_space),
        DataLayouts.DataScope(slab_data(arg′)),
    )
    dest =
        Fields.Field(DataLayouts.register_similar(dest_shape, eltype(arg)), dest_space)
    matrix = interp_matrix(tensor_form(op), dest, arg)
    muladd_slab_init!(dest)
    # A buffered arg′ is published by sequential_muladd_slab!, whose partial result is placed
    # after it; both are retired by the synchronization at the end of that function.
    sequential_muladd_slab!(dest, matrix, arg′, shared_buffer_bytes(arg′))
    # Synchronize before returning; see the comment in the Divergence method.
    DataLayouts.synchronize(DataLayouts.DataScope(arg))
    return tensor_unweighted(op, constant_field(dest))
end

# Interpolate copies a lazy or register-resident argument into a buffer, while Restrict reads
# its weighted argument lazily unless it is register-resident; two-dimensional slabs also
# need a partial result buffer.
function buffer_bytes(bc::SpectralOperatorBroadcasted{<:TensorOperator})
    (arg,) = bc.args
    scope = DataLayouts.DataScope(arg)
    T′ =
        bc.f isa Interpolate ? eltype(arg) :
        eltype(Base.broadcasted(*, arg, jacobian_weight(WeakForm(), arg)))
    arg_bytes =
        (bc.f isa Interpolate ? is_cached(arg) : in_registers_when_applied(arg)) ?
        DataLayouts.scoped_buffer_bytes(scope, single_field_buffer_bytes(arg, T′)) : 0
    horizontal_dims(arg) == (1, 2) || return arg_bytes
    return arg_bytes + DataLayouts.scoped_buffer_bytes(
        scope,
        max(single_field_buffer_bytes(arg, T′), single_field_buffer_bytes(bc)),
    )
end


"""
    lumped = LumpedRestriction(Quadratures.GLL{2}())   # == LumpedRestriction()
    lumped.(f)

Within each spectral element, restricts `f` onto the nodal basis of the
lower-degree quadrature passed to the constructor, using a lumped (diagonal)
mass matrix, and interpolates the result back to the element's own quadrature
points. The result lives on the space of `f`, so the operator composes with
other spectral operators inside one broadcast expression, e.g.
`@. lumped(norm_sqr(grad(f)))`. On a space without a horizontal spectral
element (a column), or when the quadrature is the space's own, `f` is returned
unchanged; any other quadrature must have fewer points than the space's.

With ``B`` the interpolation matrix from the coarse quadrature points ``\\xi^*_a``
to the element's quadrature points ``\\xi_i`` (``B_{ia} = \\ell^*_a(\\xi_i)``, the
coarse Lagrange basis evaluated at the fine points) and ``WJ`` the quadrature
weights times the Jacobian determinant, the operator computes in each element

```math
\\theta_{ab} = \\frac{\\sum_{ij} B_{ia} B_{jb} \\, WJ_{ij} \\, f_{ij}}
                    {\\sum_{ij} B_{ia} B_{jb} \\, WJ_{ij}},
\\qquad
(\\mathrm{lumped}\\, f)_{ij} = \\sum_{ab} B_{ia} B_{jb} \\, \\theta_{ab}.
```

This is the lumped-mass form of [`Restrict`](@ref) followed by
[`Interpolate`](@ref): the denominator is the row sum of the exact coarse mass
matrix ``B^\\top \\mathrm{diag}(WJ) B``, so no second space and no linear solve
are needed. Because ``\\sum_{ab} B_{ia} B_{jb} = 1`` at every point, the operator
reproduces a constant and conserves the ``WJ``-weighted integral of `f` over
every element (both to round-off). It is linear in `f` and applies componentwise to vector- or
tensor-valued fields. It is a smoothing filter, not a projection: a linear
variation within an element is retained with a reduced slope (one third of it
for `GLL{2}` on `GLL{4}`), and the result is discontinuous across element
boundaries.

The default `GLL{2}` restricts onto the element's corner (bilinear) basis, so
the result varies at most bilinearly inside each element. With `GL{1}` (a single
Gauss point), it returns the ``WJ``-weighted element mean at every point. For
both `GLL{2}` and `GL{1}`, ``B_{ia} \\ge 0`` everywhere (so non-negativity is
preserved) and the coarse basis has degree at most 1 (so a `GLL{Nq}` quadrature
integrates ``\\ell^*_a |\\nabla f|^2`` of degree ``\\le 2 N_q - 3`` without Lobatto
aliasing); higher-degree coarse quadratures (``N_c \\ge 3``) have mixed-sign
``B_{ia}`` and neither preserve non-negativity nor remove the boundary excess.

## Motivation

The nodal derivative of a degree-``N`` element polynomial carries the end-of-
interval error of polynomial differentiation: once a field has structure within
about three elements per wavelength, its per-element [`Gradient`](@ref) is
systematically too large at the boundary quadrature points and too small at
the interior ones, while the element integral stays about right. In a linear
expression this error alternates in sign and averages out, but in a
positive-definite invariant like `norm_sqr(grad(f))` it is rectified into a
same-sign excess at every element edge and corner that a weighted DSS cannot
remove (DSS conserves the weighted sum over a node's copies, and the excess has
the same sign on both sides). Applying this operator to the invariant removes
the node-position bias while conserving each element's integral of it, so a
quantity like a gradient-based subgrid-scale variance no longer imprints the
element mesh on the fields it feeds.

# Continuity

The result is continuous within each element but not across element boundaries,
where the two adjacent elements generally hold different values at their shared
nodes. A consumer that applies a convex nonlinearity pointwise and then a
weighted DSS to the result (e.g., a condensation threshold on the standard
deviation derived from `lumped(norm_sqr(grad(f)))`, followed by DSS of the
tendency) will recover a small boundary excess from that discontinuity; applying
`Spaces.weighted_dss!` to the output of this operator before the nonlinearity
removes it while leaving the operator's node-class means unchanged.

# Buffer usage

Two buffers are live in sequence, never at once: the ``WJ``-weighted argument
(the size of one slab of `f`) while the coarse values are accumulated, and the
coarse values ``\\theta`` (the size of one coarse slab) while they are
interpolated back; see the buffer reuse invariant in [`apply_operator`](@ref).
"""
struct LumpedRestriction{Q <: Quadratures.QuadratureStyle} <: SpectralElementOperator
    quadrature_style::Q
end
LumpedRestriction() = LumpedRestriction(Quadratures.GLL{2}())


return_eltype(::LumpedRestriction, arg) = eltype(arg)

# The coarse quadrature is validated here, when the broadcast's axes are first
# computed on the host, rather than in apply_operator: a throw in kernel code
# only traps on GPUs and never surfaces as an ArgumentError. The operator is the
# identity for the space's own quadrature, a no-op on spaces without a
# horizontal quadrature (columns), and otherwise needs fewer coarse points than
# the space has: a different quadrature with the same number of points would
# give the coarse buffer the byte size of the weighted argument's buffer (see
# the buffer reuse invariant), so it is rejected rather than handled.
function return_space(op::LumpedRestriction, arg)
    check_coarse_quadrature(op, Fields.shared_space(arg))
    return Fields.shared_space(arg)
end
check_coarse_quadrature(op, space) = nothing
function check_coarse_quadrature(
    op,
    space::Union{Spaces.AbstractSpectralElementSpace, Spaces.ExtrudedFiniteDifferenceSpace},
)
    fine_quadrature_style = Spaces.quadrature_style(space)
    op.quadrature_style == fine_quadrature_style && return nothing
    Quadratures.degrees_of_freedom(op.quadrature_style) <
    Quadratures.degrees_of_freedom(fine_quadrature_style) || throw(
        ArgumentError(
            "LumpedRestriction requires either the quadrature of its argument's space \
             or a quadrature with fewer points",
        ),
    )
    return nothing
end

# The interpolation matrix along horizontal dimension h, or a 1×1 identity when
# h is not a horizontal dimension of the slab (as on a 1D horizontal space, where
# the other dimension has a single point).
@inline dim_matrix(::Val{h}, dims, B) where {h} =
    unrolled_in(h, dims) ? B : SMatrix{1, 1}(one(eltype(B)))

# A buffer for the coarse values of one slab: the layout of data, with its
# horizontal dimensions in dims shrunk to Nc points, allocated through data's
# DataScope so that every thread of the slab can read it.
@inline function coarse_buffer(
    data,
    ::Type{T},
    dims,
    ::Val{Nc},
    offset = Val(0),
) where {T, Nc}
    B = DataLayouts.checked_valid_basetype(eltype(DataLayouts.parent_type(data)), T)
    Nf = DataLayouts.num_basetypes(B, T)
    (; Nv, Ni, Nj, Nh) = DataLayouts.vijh_params(data)
    Ni′ = unrolled_in(1, dims) ? Nc : Ni
    Nj′ = unrolled_in(2, dims) ? Nc : Nj
    array_size = DataLayouts.add_f_dim((Nv, Ni′, Nj′, Nh), Nf, Val(DataLayouts.f_dim(data)))
    array =
        DataLayouts.scoped_static_array(DataLayouts.DataScope(data), B, array_size, offset)
    return DataLayouts.rebuild(data, array, T; Ni = Ni′, Nj = Nj′)
end

# Like constant_field, but for a DataLayout: freeze a thread-local buffer into an
# immutable SArray once it is fully written, so that reading it through the
# closures below does not force it onto the heap.
@inline constant_data(data) =
    has_private_buffers(data) ? DataLayouts.rebuild(data, StaticArrays.SArray) : data

# Set θ_ab = Σ_ij Bᵢ[i, a] Bⱼ[j, b] arg′_ij / Σ_ij Bᵢ[i, a] Bⱼ[j, b] WJ_ij for every
# coarse point (a, b), where arg′ = WJ f has already been materialized. Every
# coarse point reads the whole slab, so all threads that materialized arg′ must
# be synchronized before this is called.
@inline @noconsts function lumped_restrict_slab!(θ, Bᵢ, Bⱼ, arg′, WJ)
    arg_data = slab_data(arg′)
    WJ_data = slab_data(WJ)
    i′s = ntuple(identity, Val(size(Bᵢ, 1)))
    j′s = ntuple(identity, Val(size(Bⱼ, 1)))
    DataLayouts.foreach_column(θ; enumerate = Val(true)) do index, θ_point
        (a, b, _) = Tuple(index)
        @noconsts weighted_sum(data) = unrolled_sum(j′s) do j
            @inbounds Bⱼ[j, b] * unrolled_sum(
                i -> (@inbounds Bᵢ[i, a] * arg_point_value(data, i, j)),
                i′s,
            )
        end
        @inbounds θ_point[] = weighted_sum(arg_data) / weighted_sum(WJ_data)
        nothing
    end
end

# Set dest_ij = Σ_ab Bᵢ[i, a] Bⱼ[j, b] θ_ab for every point (i, j) of the slab.
# All threads that wrote θ must be synchronized before this is called.
@inline @noconsts function prolong_slab!(dest, Bᵢ, Bⱼ, θ)
    a′s = ntuple(identity, Val(size(Bᵢ, 2)))
    b′s = ntuple(identity, Val(size(Bⱼ, 2)))
    DataLayouts.foreach_column(
        slab_data(dest); enumerate = Val(true),
    ) do index, dest_point
        (i, j, _) = Tuple(index)
        @inbounds dest_point[] = unrolled_sum(b′s) do b
            @inbounds Bⱼ[j, b] * unrolled_sum(
                a -> (@inbounds Bᵢ[i, a] * arg_point_value(θ, a, b)),
                a′s,
            )
        end
        nothing
    end
end

@noconsts function apply_operator(op::LumpedRestriction, arg)
    dims = horizontal_dims(arg)
    isempty(dims) && return arg # no horizontal element to filter within
    fine_quadrature_style = Spaces.quadrature_style(Fields.shared_space(arg))
    # Other quadratures with Nc ≥ Nq were rejected on the host (see return_space).
    op.quadrature_style == fine_quadrature_style && return arg # identity on the space's own basis
    Nc = Quadratures.degrees_of_freedom(op.quadrature_style)
    T = return_eltype(op, arg)
    dest = register_similar(arg, T)
    FT = Spaces.undertype(axes(dest))
    scope = DataLayouts.DataScope(arg)
    WJ = Fields.local_geometry_field(arg).WJ
    # Every coarse point reads every point of WJ f, so publish it through a
    # buffer even when arg is register-resident (e.g., the result of Gradient).
    arg′ = materialize_buffer(Base.broadcasted(*, arg, WJ))
    B = Quadratures.interpolation_matrix(FT, fine_quadrature_style, op.quadrature_style)
    Bᵢ = dim_matrix(Val(1), dims, B)
    Bⱼ = dim_matrix(Val(2), dims, B)
    # θ is live at the same time as arg′, so it is placed after it; see the buffer reuse
    # invariant. Its allocation synchronizes the scope, which publishes arg′ before
    # lumped_restrict_slab! reads it.
    θ = coarse_buffer(slab_data(arg′), T, dims, Val(Nc), shared_buffer_bytes(arg′))
    lumped_restrict_slab!(θ, Bᵢ, Bⱼ, arg′, WJ)
    DataLayouts.synchronize(scope)
    prolong_slab!(dest, Bᵢ, Bⱼ, constant_data(θ))
    # Synchronize before returning; see the comment in the Divergence method.
    DataLayouts.synchronize(scope)
    return constant_field(dest)
end

function buffer_bytes(bc::SpectralOperatorBroadcasted{<:LumpedRestriction})
    (arg,) = bc.args
    dims = horizontal_dims(arg)
    (
        isempty(dims) ||
        bc.f.quadrature_style == Spaces.quadrature_style(Fields.shared_space(arg))
    ) &&
        return 0
    Nc = Quadratures.degrees_of_freedom(bc.f.quadrature_style)
    scope = DataLayouts.DataScope(arg)
    WJ = Fields.local_geometry_field(arg).WJ
    return DataLayouts.scoped_buffer_bytes(
        scope,
        single_field_buffer_bytes(arg, eltype(Base.broadcasted(*, arg, WJ))),
    ) + DataLayouts.scoped_buffer_bytes(scope, sizeof(eltype(bc)) * Nc^length(dims))
end

"""
    tensor_product!(out, in, M)
    tensor_product!(inout, M)

Compute the tensor product `out = (M ⊗ M) * in` on each element (`M * in` for
1D elements) and return `out`; the two-argument form applies it in place to
`inout`.
"""
function tensor_product! end

function tensor_product!(
    out::Union{
        DataLayouts.VIJHWithF{S, Nv, Ni_out, 1},
        DataLayouts.VIH1{S, Nv, Ni_out},
    },
    indata::DataLayouts.VIJHWithF{S, Nv, Ni_in, 1},
    M::SMatrix{Ni_out, Ni_in},
) where {S, Nv, Ni_out, Ni_in}
    Nh_in = DataLayouts.nelems(indata)
    Nh_out = DataLayouts.nelems(out)
    # TODO: assumes the same number of levels (horizontal only)
    @assert Nh_in == Nh_out
    @inbounds for h in 1:Nh_out, v in 1:Nv
        in_slab = slab(indata, v, h)
        out_slab = slab(out, v, h)
        for i in 1:Ni_out
            r = M[i, 1] * in_slab[1]
            for ii in 2:Ni_in
                r = muladd(M[i, ii], in_slab[ii], r)
            end
            out_slab[i] = r
        end
    end
    return out
end

function tensor_product!(
    out::DataLayouts.VIJHWithF{S, Nv, Nij_out, Nij_out},
    indata::DataLayouts.VIJHWithF{S, Nv, Nij_in, Nij_in},
    M::SMatrix{Nij_out, Nij_in},
) where {S, Nv, Nij_out, Nij_in}
    Nh = size(indata, 4)
    @assert Nh == size(out, 4)

    # temporary storage
    temp = MArray{Tuple{1, Nij_out, Nij_in, 1}, S, 4, Nij_out * Nij_in}(undef)

    @inbounds for h in 1:Nh, v in 1:Nv
        in_slab = slab(indata, v, h)
        out_slab = slab(out, v, h)
        for j in 1:Nij_in, i in 1:Nij_out
            temp[1, i, j, 1] = rmatmul1(M, in_slab, i, j)
        end
        for j in 1:Nij_out, i in 1:Nij_out
            out_slab[1, i, j, 1] = rmatmul2(M, temp, i, j)
        end
    end
    return out
end

function tensor_product!(
    out::DataLayouts.IH1JH2{S, Nij_out, Nij_out},
    indata::DataLayouts.VIJHWithF{S, 1, Nij_in, Nij_in},
    M::SMatrix{Nij_out, Nij_in},
) where {S, Nij_out, Nij_in}
    Nh = DataLayouts.nelems(indata)
    @assert Nh == DataLayouts.nelems(out)

    # temporary storage
    temp = MArray{Tuple{1, Nij_out, Nij_in, 1}, S, 4, Nij_out * Nij_in}(undef)

    @inbounds for h in 1:Nh
        in_slab = slab(indata, 1, h)
        out_slab = slab(out, 1, h)
        for j in 1:Nij_in, i in 1:Nij_out
            temp[1, i, j, 1] = rmatmul1(M, in_slab, i, j)
        end
        for j in 1:Nij_out, i in 1:Nij_out
            out_slab[i, j] = rmatmul2(M, temp, i, j)
        end
    end
    return out
end

function tensor_product!(
    out_slab::DataLayouts.VIJHWithF{S, 1, Nij_out, Nij_out, 1},
    in_slab::DataLayouts.VIJHWithF{S, 1, Nij_in, Nij_in, 1},
    M::SMatrix{Nij_out, Nij_in},
) where {S, Nij_out, Nij_in}
    # temporary storage
    temp = MArray{Tuple{1, Nij_out, Nij_in, 1}, S, 4, Nij_out * Nij_in}(undef)
    @inbounds for j in 1:Nij_in, i in 1:Nij_out
        temp[1, i, j, 1] = rmatmul1(M, in_slab, i, j)
    end
    @inbounds for j in 1:Nij_out, i in 1:Nij_out
        out_slab[1, i, j, 1] = rmatmul2(M, temp, i, j)
    end
    return out_slab
end

function tensor_product!(
    inout::DataLayouts.VIJHWithF{S, Nv, Nij, Nij},
    M::SMatrix{Nij, Nij},
) where {S, Nv, Nij}
    inout_bc = Base.broadcastable(inout)
    tensor_product!(inout_bc, inout_bc, M)
end

"""
    matrix_interpolate(field, quadrature)

Interpolate `field` onto the uniform `quadrature` points of each element with
`tensor_product!`, and return the result as a 2D `Matrix` for plotting
or visualizing 2D fields.
"""
function matrix_interpolate end

function matrix_interpolate(
    field::Fields.SpectralElementField2D,
    Q_interp::Quadratures.Uniform{Nu},
) where {Nu}
    S = eltype(field)
    space = axes(field)
    topology = Spaces.topology(space)
    quadrature_style = Spaces.quadrature_style(space)
    mesh = topology.mesh
    n1, n2 = size(Meshes.elements(mesh))
    interp_data =
        DataLayouts.IH1JH2{S, Nu, Nu, nothing}(Matrix{S}(undef, (Nu * n1, Nu * n2)))
    M = Quadratures.interpolation_matrix(Float64, Q_interp, quadrature_style)
    tensor_product!(interp_data, Fields.field_values(field), M)
    return parent(interp_data)
end

function matrix_interpolate(
    field::Fields.ExtrudedFiniteDifferenceField,
    Q_interp::Union{Quadratures.Uniform{Nu}, Quadratures.ClosedUniform{Nu}},
) where {Nu}
    S = eltype(field)
    space = axes(field)
    quadrature_style = Spaces.quadrature_style(space)
    nl = Spaces.nlevels(space)
    n1 = Topologies.nlocalelems(Spaces.topology(space))
    interp_data =
        DataLayouts.VIH1{S, nl, Nu, nothing}(Matrix{S}(undef, (nl, Nu * n1)))
    M = Quadratures.interpolation_matrix(Float64, Q_interp, quadrature_style)
    tensor_product!(interp_data, Fields.field_values(field), M)
    return parent(interp_data)
end

"""
    matrix_interpolate(field, Nu::Integer)

Interpolate `field` onto `Nu` uniformly spaced points per dimension in each
element (`Quadratures.Uniform{Nu}()`), and return the result as a 2D `Matrix`
for plotting or visualizing 2D fields.
"""
matrix_interpolate(field::Field, Nu::Integer) =
    matrix_interpolate(field, Quadratures.Uniform{Nu}())

"""
    rmatmul1(W, S, i, j)

Compute the matrix product of `W` along the 1st dimension of the slab `S`.
Equivalent to:

    mapreduce(*, +, W[i,:], S[:,j])
"""
function rmatmul1(W, S, i, j)
    Nq = size(W, 2)
    @inbounds r = W[i, 1] * S[1, 1, j, 1]
    @inbounds for ii in 2:Nq
        r = muladd(W[i, ii], S[1, ii, j, 1], r)
    end
    return r
end

"""
    rmatmul2(W, S, i, j)

Compute the matrix product of `W` along the 2nd dimension of the slab `S`.
Equivalent to:

    mapreduce(*, +, W[j,:], S[i, :])
"""
function rmatmul2(W, S, i, j)
    Nq = size(W, 2)
    @inbounds r = W[j, 1] * S[1, i, 1, 1]
    @inbounds for jj in 2:Nq
        r = muladd(W[j, jj], S[1, i, jj, 1], r)
    end
    return r
end
