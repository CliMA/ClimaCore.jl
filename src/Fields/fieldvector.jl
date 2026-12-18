import BlockArrays


"""
    FieldVector{T, M} <: BlockArrays.AbstractBlockVector{T}

Wrapper around one or more `Field`s that acts like a vector of the underlying
arrays. Unlike a plain concatenation of the underlying arrays, its components can
be referred to by name.

# Constructor

    FieldVector(; name1 = field1, name2 = field2, ...)

Construct a `FieldVector` wrapping `field1, field2, ...` under the names
`name1, name2, ...`. `Real` components are wrapped in a `ScalarWrapper` and
`NamedTuple` components become nested `FieldVector`s (see `Fields.wrap`). The
element type `T` is the promotion of the component element types.

`ClimaComms.context` and `ClimaComms.device` of a `FieldVector` are those of its
first `Field` at any nesting depth that is not a `PointField`, or else of its
first `PointField`. A `FieldVector` without a `Field` has neither.
"""
struct FieldVector{T, M} <: BlockArrays.AbstractBlockVector{T}
    values::M
end
FieldVector{T}(values::M) where {T, M} = FieldVector{T, M}(values)

function Adapt.adapt_structure(to, fv::FieldVector)
    pn = propertynames(fv)
    vals = map(key -> Adapt.adapt(to, getproperty(fv, key)), pn)
    return FieldVector(; NamedTuple{pn}(vals)...)
end

"""
    Fields.ScalarWrapper{T} <: AbstractArray{T, 0}

Mutable wrapper around a scalar value, so that it can be mutated as part of a
`FieldVector`. `getproperty` on a `FieldVector` with such a component returns the
scalar, not the wrapper.
"""
mutable struct ScalarWrapper{T} <: AbstractArray{T, 0}
    val::T
end
Base.size(::ScalarWrapper) = ()
Base.getindex(s::ScalarWrapper) = s.val
Base.setindex!(s::ScalarWrapper, value) = s.val = value
Base.similar(s::ScalarWrapper) = ScalarWrapper(s.val)
# Without this method, zero(::ScalarWrapper) would return a 0-dimensional
# Array, so zero(::FieldVector) would not preserve the component types of
# FieldVectors with scalar components (breaking strict equality with them).
Base.zero(s::ScalarWrapper) = ScalarWrapper(zero(s.val))

"""
    Fields.wrap(x)

Construct a mutable wrapper around `x` for use as a `FieldVector` component. This
can be extended for new types, especially immutable ones.
"""
wrap(x) = x
wrap(x::Real) = ScalarWrapper(x)
wrap(x::NamedTuple) = FieldVector(; pairs(x)...)


"""
    Fields.unwrap(x::T)

Return the value exposed by `getproperty` on a `FieldVector` for the stored
component `x`. `ScalarWrapper` components unwrap to their scalar; other components
are returned as is.
"""
unwrap(x) = x

# The recursion goes through the backing array, not the `DataLayout`: `eltype`
# of a heterogeneous-`Tuple`-valued layout reaches `Any` (via `eltype(Tuple{A,
# B})`), which would type the `FieldVector` as `FieldVector{Any}`; the backing
# array bottoms out at the scalar.
recursive_bottom_eltype(field::Field) =
    recursive_bottom_eltype(parent(field))
unwrap(x::ScalarWrapper) = x[]

function FieldVector(; kwargs...)
    values = map(wrap, NamedTuple(kwargs))
    T = promote_type(
        map(recursive_bottom_eltype, values)...,
    )
    return FieldVector{T}(values)
end

"""
    Fields.field_vector_values(fv::FieldVector)

Return the `NamedTuple` of the top-level values of `fv`, keyed by the names
passed to the constructor. Fields and nested `FieldVector`s are returned as
stored; scalar components are returned as their `ScalarWrapper` (use
`getproperty` to unwrap them).
"""
field_vector_values(fv::FieldVector) = getfield(fv, :values)
# Internal name kept for existing callers and downstream packages.
const _values = field_vector_values

"""
    backing_array(x)

Return the `AbstractArray` that backs `x`, allowing it to be treated as a
component of a `FieldVector`.
"""
backing_array(x) = x
backing_array(x::Field) = parent(x)


Base.propertynames(fv::FieldVector) = propertynames(field_vector_values(fv))
# On Julia 1.13.3, the second method can make the GC segfault; see
# https://github.com/JuliaLang/julia/pull/60924
@static if VERSION == v"1.13.3"
    @inline Base.getproperty(fv::FieldVector, name::Symbol) =
        getfield(unrolled_map(unwrap, field_vector_values(fv)), name)
else
    @inline Base.getproperty(fv::FieldVector, name::Symbol) =
        unwrap(getfield(field_vector_values(fv), name))
end

@inline function Base.setproperty!(fv::FieldVector, name::Symbol, value)
    x = getfield(field_vector_values(fv), name)
    x .= value
end


BlockArrays.blockaxes(fv::FieldVector) =
    (BlockArrays.BlockRange(1:length(field_vector_values(fv))),)
Base.axes(fv::FieldVector) =
    (BlockArrays.blockedrange(map(length ∘ backing_array, Tuple(field_vector_values(fv)))),)

# The AbstractArray fallback computes length from axes, whose blockedrange is
# not inferrable for nested FieldVectors and allocates on every call; sum the
# block lengths directly instead (length recurses into nested FieldVectors,
# whose backing_array is the FieldVector itself).
Base.length(fv::FieldVector) = unrolled_reduce(
    (n, value) -> n + length(backing_array(value)),
    Tuple(field_vector_values(fv)),
    0,
)

Base.@propagate_inbounds Base.getindex(
    fv::FieldVector,
    block::BlockArrays.Block{1},
) = backing_array(field_vector_values(fv)[block.n...])
Base.@propagate_inbounds function Base.getindex(
    fv::FieldVector,
    bidx::BlockArrays.BlockIndex{1},
)
    X = fv[BlockArrays.block(bidx)]
    X[bidx.α...]
end

# TODO: drop support for this
Base.@propagate_inbounds Base.getindex(fv::FieldVector, i::Integer) =
    getindex(fv, BlockArrays.findblockindex(axes(fv, 1), i))

Base.@propagate_inbounds function Base.setindex!(
    fv::FieldVector,
    val,
    bidx::BlockArrays.BlockIndex{1},
)
    X = fv[BlockArrays.block(bidx)]
    X[bidx.α...] = val
end
# TODO: drop support for this
Base.@propagate_inbounds Base.setindex!(fv::FieldVector, val, i::Integer) =
    setindex!(fv, val, BlockArrays.findblockindex(axes(fv, 1), i))

Base.similar(fv::FieldVector{T}) where {T} =
    FieldVector{T}(map(similar, field_vector_values(fv)))
Base.similar(fv::FieldVector{T}, ::Type{T}) where {T} =
    FieldVector{T}(map(similar, field_vector_values(fv)))
_similar(x, ::Type{T}) where {T} = similar(x, T)
_similar(x::Field, ::Type{T}) where {T} =
    Field(DataLayouts.replace_basetype(field_values(x), T), axes(x))
Base.similar(fv::FieldVector{T}, ::Type{T′}) where {T, T′} =
    FieldVector{T′}(map(x -> _similar(x, T′), field_vector_values(fv)))

Base.copy(fv::FieldVector{T}) where {T} = FieldVector{T}(map(copy, field_vector_values(fv)))
Base.zero(fv::FieldVector{T}) where {T} = FieldVector{T}(map(zero, field_vector_values(fv)))

for op in (:level, :slab, :column)
    @eval Base.@propagate_inbounds $op(fv::FieldVector{T}, inds...) where {T} =
        FieldVector{T}($op(field_vector_values(fv), inds...))
end

struct FieldVectorStyle <: Base.Broadcast.AbstractArrayStyle{1} end

Base.Broadcast.BroadcastStyle(::Type{<:FieldVector}) = FieldVectorStyle()

Base.Broadcast.BroadcastStyle(
    fs::FieldVectorStyle,
    as::Base.Broadcast.DefaultArrayStyle{0},
) = fs
Base.Broadcast.BroadcastStyle(
    as::Base.Broadcast.DefaultArrayStyle{0},
    fs::FieldVectorStyle,
) = fs
Base.Broadcast.BroadcastStyle(
    fs::FieldVectorStyle,
    as::Base.Broadcast.AbstractArrayStyle{0},
) = fs
Base.Broadcast.BroadcastStyle(
    as::Base.Broadcast.AbstractArrayStyle{0},
    fs::FieldVectorStyle,
) = fs
Base.Broadcast.BroadcastStyle(
    fs::FieldVectorStyle,
    as::Base.Broadcast.DefaultArrayStyle,
) = as
Base.Broadcast.BroadcastStyle(
    as::Base.Broadcast.DefaultArrayStyle,
    fs::FieldVectorStyle,
) = as
Base.Broadcast.BroadcastStyle(
    fs::FieldVectorStyle,
    as::Base.Broadcast.AbstractArrayStyle,
) = as
Base.Broadcast.BroadcastStyle(
    as::Base.Broadcast.AbstractArrayStyle,
    fs::FieldVectorStyle,
) = as
# `FieldVectorStyle` is itself an `AbstractArrayStyle`, so combining two of them
# matches the two methods above equally. Two FieldVectors broadcast together
# stay a FieldVector.
Base.Broadcast.BroadcastStyle(fs::FieldVectorStyle, ::FieldVectorStyle) = fs

function Base.similar(
    bc::Base.Broadcast.Broadcasted{FieldVectorStyle},
    ::Type{T},
) where {T}
    for arg in bc.args
        if arg isa FieldVector ||
           arg isa Base.Broadcast.Broadcasted{FieldVectorStyle}
            return similar(arg, T)
        end
    end
    error("Cannot construct FieldVector")
end

"""
    Spaces.create_dss_buffer(fv::FieldVector)

Create a `NamedTuple` mapping the name of each field in `fv` to its DSS buffer.
"""
function Spaces.create_dss_buffer(fv::FieldVector)
    NamedTuple{propertynames(fv)}(
        map(
            key -> Spaces.create_dss_buffer(getproperty(fv, key)),
            propertynames(fv),
        ),
    )
end

"""
    Spaces.weighted_dss!(fv::FieldVector, dss_buffer = Spaces.create_dss_buffer(fv))

Apply weighted direct stiffness summation (DSS) to each field in `fv` in place. If
`dss_buffer` is not provided, a buffer is created for each field in `fv`. The
fields are passed to the `Pair` method of `Spaces.weighted_dss!`, which overlaps
their communication.
"""
function Spaces.weighted_dss!(
    fv::FieldVector,
    dss_buffer = Spaces.create_dss_buffer(fv),
)
    pairs = map(propertynames(fv)) do key
        Pair(getproperty(fv, key), getproperty(dss_buffer, key))
    end
    Spaces.weighted_dss!(pairs...)
end

"""
    Spaces.weighted_dss!(fv::FieldVector, dss_buffer::Topologies.MultiDSSBuffer)

Apply weighted DSS to all fields in `fv` with one exchange, using a buffer created
with `Spaces.create_dss_buffer(fv.field1, fv.field2, ...)` for the fields of `fv` in
the order of `propertynames(fv)`.
"""
Spaces.weighted_dss!(fv::FieldVector, dss_buffer::Topologies.MultiDSSBuffer) =
    Spaces.weighted_dss!(
        map(key -> getproperty(fv, key), propertynames(fv)) => dss_buffer,
    )

@inline function first_fieldvector_in_bc(args::Tuple, rargs...)
    idx = unrolled_findfirst(args) do arg
        !isnothing(first_fieldvector_in_bc(arg))
    end
    return isnothing(idx) ? nothing : first_fieldvector_in_bc(args[idx])
end

@inline first_fieldvector_in_bc(
    bc::Base.Broadcast.Broadcasted{FieldVectorStyle},
) = first_fieldvector_in_bc(bc.args)
@inline first_fieldvector_in_bc(fv::FieldVector) = fv
@inline first_fieldvector_in_bc(x) = nothing

@inline _is_diagonal_bc_args(
    ::Type{TStart},
    args::Tuple,
) where {TStart} =
    unrolled_all(args) do arg
        _is_diagonal_bc(TStart, arg)
    end

@inline function _is_diagonal_bc(
    ::Type{TStart},
    bc::Base.Broadcast.Broadcasted{FieldVectorStyle},
) where {TStart}
    return _is_diagonal_bc_args(TStart, bc.args)
end

@inline _is_diagonal_bc(
    ::Type{TStart},
    ::TStart,
) where {TStart <: FieldVector} = true
@inline _is_diagonal_bc(
    ::Type{TStart},
    x::FieldVector,
) where {TStart} = false
@inline _is_diagonal_bc(::Type{TStart}, x) where {TStart} = true

# Find the first fieldvector in the broadcast expression (BCE),
# and compare against every other fieldvector in the BCE
@inline is_diagonal_bc(bc::Base.Broadcast.Broadcasted{FieldVectorStyle}) =
    _is_diagonal_bc_args(typeof(first_fieldvector_in_bc(bc)), bc.args)

# Specialize on FieldVectorStyle to avoid inference failure
# in fieldvector broadcast expressions:
# https://github.com/JuliaArrays/BlockArrays.jl/issues/310
function Base.Broadcast.instantiate(
    bc::Base.Broadcast.Broadcasted{FieldVectorStyle},
)
    if bc.axes isa Nothing # Not done via dispatch to make it easier to extend instantiate(::Broadcasted{Style})
        axes = Base.Broadcast.combine_axes(bc.args...)
    else
        axes = bc.axes
        # Base.Broadcast.check_broadcast_axes is type-unstable
        # for broadcast expressions with multiple fieldvectors.
        # So, let's statically elide this when we have "diagonal"
        # broadcast expressions:
        if !is_diagonal_bc(bc)
            Base.Broadcast.check_broadcast_axes(axes, bc.args...)
        end
    end
    return Base.Broadcast.Broadcasted{FieldVectorStyle}(bc.f, bc.args, axes)
end

# Val-wrap property names so broadcast transformations and closures receive type
# parameters rather than runtime Symbols; deeply nested broadcasts can exhaust the
# constant-propagation budget before the getfield calls, causing runtime allocations.
@inline property_name_vals(fv::FieldVector) = property_name_vals(field_vector_values(fv))
@inline property_name_vals(::NamedTuple{names}) where {names} =
    unrolled_map(Val, names)
@inline unval(::Val{value}) where {value} = value

# Recursively call transform_bc_args() on broadcast arguments in a way that the
# optimizer can reduce statically.
# see Base.Broadcast.preprocess_args
@inline transform_bc_args(args::Tuple, inds...) =
    unrolled_map(args) do arg
        transform_broadcasted(arg, inds...)
    end

@inline function transform_broadcasted(
    bc::Base.Broadcast.Broadcasted{FieldVectorStyle},
    symb_val,
    axes,
)
    Base.Broadcast.Broadcasted(
        bc.f,
        transform_bc_args(bc.args, symb_val, axes),
        axes,
    )
end
@inline transform_broadcasted(fv::FieldVector, ::Val{symb}, axes) where {symb} =
    parent(getfield(field_vector_values(fv), symb))
@inline transform_broadcasted(x, symb_val, axes) = x

# FieldVector entries are N-dimensional arrays, and broadcasting over them on
# GPU performs an N-dimensional Cartesian index computation (one integer
# division and modulo per dimension) in every thread. When the destination and
# every array in the broadcast have the same shape and support fast linear
# indexing (`Base.IndexStyle` is `IndexLinear`: dense arrays and contiguous
# views), the expression can instead be evaluated over `vec`s of the arrays,
# with plain linear indexing. `vec` enumerates elements in the same
# column-major order as the Cartesian traversal, so the rewrite is exact on
# any device; the path is nevertheless gated to GPU arrays (marked by the GPU
# extension via is_gpu_array_type) because the `vec` wrapper headers allocate
# host memory, and CPU FieldVector broadcasts guarantee zero allocations
# (see the sentinel for issue 1465 in test/Fields/unit_field.jl).
is_gpu_array_type(::Type) = false
is_gpu_array_type(::Type{<:SubArray{<:Any, <:Any, P}}) where {P} =
    is_gpu_array_type(P)

@inline supports_flat_indexing(a::AbstractArray) =
    is_gpu_array_type(typeof(a)) &&
    IndexStyle(typeof(a)) === IndexLinear() &&
    ndims(a) > 0

# is_flat_compatible gates flatten_bc_arg: the argument types the gate accepts
# must be exactly those the transform below has methods for, so that any type
# added to one without the other fails with a MethodError instead of flattening
# incorrectly. Arrays must match the destination's size exactly (broadcasts
# that expand a smaller argument keep Cartesian indexing).
@inline is_flat_compatible(dest::AbstractArray, arg::AbstractArray) =
    supports_flat_indexing(dest) &&
    supports_flat_indexing(arg) &&
    size(dest) == size(arg)
@inline is_flat_compatible(dest::AbstractArray, arg::Number) = true
@inline is_flat_compatible(dest::AbstractArray, arg) = false
@inline is_flat_compatible(dest::AbstractArray, bc::Base.Broadcast.Broadcasted) =
    supports_flat_indexing(dest) &&
    unrolled_all(Base.Fix1(is_flat_compatible, dest), bc.args)

# flatten_bc_arg replaces every array in the broadcast with its `vec`, except
# the destination itself, which must map to the same `flat_dest` object that
# is passed to `copyto!`: `Broadcast.broadcast_unalias` only skips its
# defensive copy when destination and argument are identical (`===`), and two
# separate `vec` wrappers around the same memory alias without being
# identical, so every in-place update like `x .-= dx` would allocate a device
# copy of `x`.
@inline flatten_bc_arg(
    dest::AbstractArray,
    flat_dest::AbstractArray,
    arg::AbstractArray,
) = dest === arg ? flat_dest : vec(arg)
@inline flatten_bc_arg(
    dest::AbstractArray,
    flat_dest::AbstractArray,
    arg::Number,
) = arg
@inline flatten_bc_arg(
    dest::AbstractArray,
    flat_dest::AbstractArray,
    bc::Base.Broadcast.Broadcasted,
) = Base.Broadcast.Broadcasted(
    bc.f,
    unrolled_map(arg -> flatten_bc_arg(dest, flat_dest, arg), bc.args),
    (Base.OneTo(length(dest)),),
)

# is_cpu_linear_compatible gates the linear loop in copyto_linear_bc! the same
# way is_flat_compatible gates flatten_bc_arg: the argument types accepted here
# must be exactly those eval_linear_bc has methods for, so that any type added
# to one without the other fails with a MethodError instead of being evaluated
# incorrectly. The loop is restricted to multidimensional Arrays because a
# FieldVector's leaves are multidimensional whenever they come from a Field.
# The Array signature excludes the SubArray leaves that other packages attach
# to FieldVectors, and ndims > 1 excludes their Vector leaves.
#
# The loop deliberately bypasses two things Base's copyto! would do.
#
#   - `Broadcast.instantiate` is skipped, so the broadcast's axes are never
#     computed or validated. check_linear_bc_sizes takes that responsibility:
#     it requires every Array in the broadcast to have exactly the same size as
#     the destination, which is stricter than Base's singleton expansion, and
#     it falls back to the general path when that fails. Equal sizes imply
#     equal linear index ranges, so linear indexing visits corresponding
#     elements in every argument.
#
#   - `Broadcast.broadcast_unalias` is skipped, so no defensive copy is made of
#     an argument that shares memory with the destination. This is safe because
#     equal sizes also mean that every argument is either `===` the destination
#     (in which case element i is read before it is written, as in `x .+= y`)
#     or a distinct Array, and distinct Arrays owned by distinct Fields do not
#     overlap. That same argument is what licenses `@simd ivdep`: with no
#     partial overlap possible, no iteration can depend on another.
@inline is_cpu_linear_compatible(dest::Array, arg::Array) =
    ndims(dest) > 1 && ndims(dest) == ndims(arg)
@inline is_cpu_linear_compatible(dest::Array, arg::Number) = true
@inline is_cpu_linear_compatible(dest::Array, arg::Base.RefValue) = true
@inline is_cpu_linear_compatible(dest::Array, arg::Tuple{Any}) = true
@inline is_cpu_linear_compatible(dest::Array, arg) = false
@inline is_cpu_linear_compatible(
    dest::Array,
    bc::Base.Broadcast.Broadcasted,
) =
    ndims(dest) > 1 &&
    unrolled_all(Base.Fix1(is_cpu_linear_compatible, dest), bc.args)
@inline is_cpu_linear_compatible(dest::AbstractArray, arg) = false

@inline check_linear_bc_sizes(sz::Tuple, arg::Array) = sz == size(arg)
@inline check_linear_bc_sizes(sz::Tuple, arg) = true
@inline check_linear_bc_sizes(sz::Tuple, bc::Base.Broadcast.Broadcasted) =
    unrolled_all(Base.Fix1(check_linear_bc_sizes, sz), bc.args)

@inline eval_linear_bc(arg::Array, i::Int) = @inbounds arg[i]
@inline eval_linear_bc(arg::Number, i::Int) = arg
@inline eval_linear_bc(arg::Base.RefValue, i::Int) = arg[]
@inline eval_linear_bc(arg::Tuple{Any}, i::Int) = arg[1]
@inline @noconsts eval_linear_bc(bc::Base.Broadcast.Broadcasted, i::Int) =
    bc.f(unrolled_map(arg -> eval_linear_bc(arg, i), bc.args)...)

# The slow path out of copyto_linear_bc!, taken only when the sizes in a
# broadcast do not all match. @noinline keeps Base's generic machinery out of
# the caller, and Base.inferencebarrier (an undocumented but stable Base
# internal, present in 1.10-1.12) discards the broadcast's concrete type so
# that this whole path is compiled once rather than once per broadcast shape.
# The resulting dynamic dispatch is acceptable precisely because the path is
# rare; the fast path above never reaches it.
@noinline function _copyto_broadcast_fallback!(
    dest::AbstractArray,
    bc::Base.Broadcast.Broadcasted,
)
    bc_any = Base.inferencebarrier(bc)::Base.Broadcast.Broadcasted
    bct = Base.Broadcast.Broadcasted(bc_any.f, bc_any.args, axes(dest))
    return copyto!(dest, Base.Broadcast.instantiate(bct))
end

@inline function copyto_linear_bc!(
    dest::Array,
    bc::Base.Broadcast.Broadcasted,
)
    check_linear_bc_sizes(size(dest), bc) ||
        return _copyto_broadcast_fallback!(dest, bc)
    @inbounds @simd ivdep for i in 1:length(dest)
        dest[i] = eval_linear_bc(bc, i)
    end
    return dest
end

@inline @noconsts function Base.copyto!(
    dest::FieldVector,
    bc::Union{FieldVector, Base.Broadcast.Broadcasted{FieldVectorStyle}},
)
    unrolled_foreach(property_name_vals(dest)) do symb_val
        array = parent(getfield(field_vector_values(dest), unval(symb_val)))
        if array isa FieldVector
            bct = transform_broadcasted(bc, symb_val, nothing)
            copyto!(array, bct)
        elseif bc isa Base.Broadcast.Broadcasted &&
               is_cpu_linear_compatible(
            array,
            transform_broadcasted(bc, symb_val, nothing),
        )
            copyto_linear_bc!(array, transform_broadcasted(bc, symb_val, nothing))
        else
            bct = transform_broadcasted(bc, symb_val, axes(array))
            if is_flat_compatible(array, bct)
                flat_dest = vec(array)
                copyto!(
                    flat_dest,
                    Base.Broadcast.instantiate(flatten_bc_arg(array, flat_dest, bct)),
                )
            else
                copyto!(array, Base.Broadcast.instantiate(bct))
            end
        end
    end
    call_post_op_callback() && post_op_callback(dest, dest, bc)
    return dest
end

# The incoming broadcast carries the FieldVector's own axes, which are the
# BlockedOneTo of the flattened vector and bear no relation to the axes of any
# individual leaf array. They must be replaced by the leaf's axes before
# instantiating, just as transform_broadcasted does for FieldVectorStyle:
# instantiate only checks the axes for singleton-expansion compatibility, but
# the copyto! it feeds requires them to match the destination exactly. Scalar
# styles happen to survive the mismatch because Base short-circuits them to
# fill!, while Style{Tuple} would otherwise throw a DimensionMismatch.
@inline function _copyto_scalar_broadcast!(dest::FieldVector, bc)
    unrolled_foreach(property_name_vals(dest)) do symb_val
        array = parent(getfield(field_vector_values(dest), unval(symb_val)))
        if array isa FieldVector
            copyto!(array, bc)
        else
            bc_leaf =
                Base.Broadcast.Broadcasted(bc.style, bc.f, bc.args, axes(array))
            copyto!(array, Base.Broadcast.instantiate(bc_leaf))
        end
    end
    call_post_op_callback() && post_op_callback(dest, dest, bc)
    return dest
end

# Define separate methods for Style{Tuple} and AbstractArrayStyle{0}, instead
# of a single method for their Union, to avoid a dispatch ambiguity with the
# method for AbstractArrays in Base.Broadcast. The StaticArrayStyle{0} and
# AbstractBlockStyle{0} methods likewise avoid ambiguities with the
# `copyto!(::AbstractArray, ::Broadcasted{<:StaticArrayStyle})` and
# `copyto!(::AbstractArray, ::Broadcasted{<:AbstractBlockStyle{N}})` methods in
# StaticArrays and BlockArrays, in the same way as the DataLayout methods in
# DataLayouts/loops.jl. ClimaCoreCUDAExt adds the corresponding
# AbstractGPUArrayStyle{0} method, which cannot be defined here because
# GPUArrays is not a dependency of ClimaCore. All of these styles are
# zero-dimensional, so the scalar-broadcast implementation above is the correct
# one to use in every case.
for S in (
    :(Base.Broadcast.Style{Tuple}),
    :(Base.Broadcast.AbstractArrayStyle{0}),
    :(StaticArrays.StaticArrayStyle{0}),
    :(BlockArrays.AbstractBlockStyle{0}),
)
    @eval @inline @noconsts Base.copyto!(
        dest::FieldVector,
        bc::Base.Broadcast.Broadcasted{<:$S},
    ) = _copyto_scalar_broadcast!(dest, bc)
end

# Copying a scalar fills every entry with it, as in fill!. Without this method,
# Base's fallback would iterate over the scalar and call setindex!, which is a
# disallowed scalar indexing operation for a FieldVector backed by a GPU array.
@inline @noconsts Base.copyto!(dest::FieldVector, value::Number) = fill!(dest, value)

@inline @noconsts function Base.fill!(dest::FieldVector, value)
    unrolled_foreach(property_name_vals(dest)) do symb_val
        fill!(parent(getfield(field_vector_values(dest), unval(symb_val))), value)
    end
    call_post_op_callback() && post_op_callback(dest, dest, value)
    return dest
end

Base.mapreduce(f, op, fv::FieldVector) =
    mapreduce(x -> mapreduce(f, op, backing_array(x)), op, field_vector_values(fv))

Base.any(f, fv::FieldVector) = any(x -> any(f, backing_array(x)), field_vector_values(fv))
Base.any(f::Function, fv::FieldVector) = # avoid ambiguities
    any(x -> any(f, backing_array(x)), field_vector_values(fv))
Base.any(fv::FieldVector) = any(identity, fv)

Base.all(f, fv::FieldVector) = all(x -> all(f, backing_array(x)), field_vector_values(fv))
Base.all(f::Function, fv::FieldVector) =
    all(x -> all(f, backing_array(x)), field_vector_values(fv))
Base.all(fv::FieldVector) = all(identity, fv)

# TODO: figure out a better way to handle these
# https://github.com/JuliaArrays/BlockArrays.jl/issues/185
LinearAlgebra.ldiv!(
    x::FieldVector,
    A::LinearAlgebra.QRCompactWY,
    b::FieldVector,
) = x .= LinearAlgebra.ldiv!(A, Vector(b))
LinearAlgebra.ldiv!(A::LinearAlgebra.QRCompactWY, x::FieldVector) =
    x .= LinearAlgebra.ldiv!(A, Vector(x))

# `ldiv!(::LU, ::AbstractVector)` is claimed by several packages with methods
# that are unconstrained in their second argument, e.g. LinearAlgebra's
# `ldiv!(::LU{T, Tridiagonal{T, V}}, ::AbstractVecOrMat)` and the twelve
# `ldiv!(::LU{<:Any, <:Typ}, ::Any)` methods that ArrayLayouts generates from
# `@layoutfactorizations`. A single `ldiv!(::LU, ::FieldVector)` method is
# ambiguous with every one of them, and there is no way to disambiguate without
# mirroring ArrayLayouts' internal list of wrapper types. Instead, dispatch on
# the two factor types that `lu`/`lu!` produces for the Jacobians a
# FieldVector is solved against: a dense `Matrix` and a `Tridiagonal` (from a
# vertical-only Jacobian). Both are disjoint from all of the layout wrapper
# types, so no ambiguity remains. The three-argument methods cover the same two
# factor types.
#
# The Tridiagonal methods are more specific than LinearAlgebra's
# `ldiv!(::LU{T, Tridiagonal{T, V}}, ::AbstractVecOrMat)`, which would index
# into the FieldVector elementwise. Their first argument has to spell out
# `Tridiagonal{T, V}` with a method-level `where`, as that method does:
# `LU{T, <:Tridiagonal{T}}` describes the same set of types but is not
# recognized as being as specific, and `LU{T, Tridiagonal{T}}` matches no
# factorization at all, since `Tridiagonal{T}` is a `UnionAll`.
for (LUType, params) in (
    (:(LinearAlgebra.LU{T, Matrix{T}}), (:T,)),
    (:(LinearAlgebra.LU{T, LinearAlgebra.Tridiagonal{T, V}}), (:T, :V)),
)
    @eval LinearAlgebra.ldiv!(A::$LUType, x::FieldVector) where {$(params...)} =
        x .= LinearAlgebra.ldiv!(A, Vector(x))
    @eval LinearAlgebra.ldiv!(
        x::FieldVector,
        A::$LUType,
        b::FieldVector,
    ) where {$(params...)} = x .= LinearAlgebra.ldiv!(A, Vector(b))
end

function LinearAlgebra.norm_sqr(x::FieldVector)
    value_norm_sqrs = unrolled_map(field_vector_values(x)) do value
        LinearAlgebra.norm_sqr(backing_array(value))
    end
    return sum(value_norm_sqrs; init = zero(eltype(x)))
end
function LinearAlgebra.norm(x::FieldVector)
    sqrt(LinearAlgebra.norm_sqr(x))
end

"""
    fieldvector2array!(array, fv)

Copy the entries of the `FieldVector` `fv` into the flat `AbstractVector`
`array` of the same length, without allocating or scalar indexing: each
component block is copied with a single array-level `copyto!`, so
`FieldVector`s backed by GPU arrays are supported (including mixed cases,
where `array` and some components live on different devices). Entries are
ordered as in the `FieldVector`'s own linear indexing: component blocks in
order, each in the linear order of its backing array.

Scalar (`ScalarWrapper`) components are written to `array` with a `fill!` on a
one-element view, which is GPU-safe.

Intended for interfacing with libraries that operate on flat vectors, such as
the Krylov.jl workspace vectors given by `Krylov.ktypeof(::FieldVector)` (see
`KrylovExt`). See [`array2fieldvector!`](@ref) for the inverse copy and
[`fieldvector2array`](@ref) for an allocating version.
"""
function fieldvector2array!(array::AbstractVector, fv::FieldVector)
    length(array) == length(fv) || throw(
        DimensionMismatch(
            "cannot copy FieldVector of length $(length(fv)) to array of \
             length $(length(array))",
        ),
    )
    _blocks2array!(array, 0, Tuple(field_vector_values(fv)))
    return array
end

"""
    array2fieldvector!(fv, array)

Copy the entries of the flat `AbstractVector` `array` into the `FieldVector`
`fv` of the same length — the inverse of [`fieldvector2array!`](@ref), with
the same entry ordering, allocation-free block-wise copies, and GPU support.

Copying a scalar (`ScalarWrapper`) component out of `array` requires a scalar
read, so scalar components are only supported when `array` is a CPU array (a
GPU-backed `array` throws a scalar-indexing error rather than performing a
hidden synchronizing transfer).

See [`array2fieldvector`](@ref) for an allocating version.
"""
function array2fieldvector!(fv::FieldVector, array::AbstractVector)
    length(array) == length(fv) || throw(
        DimensionMismatch(
            "cannot copy array of length $(length(array)) to FieldVector of \
             length $(length(fv))",
        ),
    )
    _array2blocks!(array, 0, Tuple(field_vector_values(fv)))
    return fv
end

"""
    fieldvector2array(fv)

Allocating version of [`fieldvector2array!`](@ref): copy `fv` into a freshly
allocated flat vector of `fv`'s device array type,
`ClimaComms.array_type(fv){eltype(fv), 1}`.
"""
fieldvector2array(fv::FieldVector) = fieldvector2array!(
    ClimaComms.array_type(fv){eltype(fv), 1}(undef, length(fv)),
    fv,
)

"""
    array2fieldvector(array, fv_prototype)

Allocating version of [`array2fieldvector!`](@ref): copy `array` into a
freshly allocated `FieldVector` with the same structure as `fv_prototype`
(created with `similar`, which preserves component types).
"""
array2fieldvector(array::AbstractVector, fv_prototype::FieldVector) =
    array2fieldvector!(similar(fv_prototype), array)

# Both directions fold an entry offset over the component blocks with
# unrolled_reduce; _block2array!/_array2block! copy one block and return the
# offset advanced past it, recursing into nested FieldVectors.
_blocks2array!(array, offset, vals::Tuple) = unrolled_reduce(
    (off, value) -> _block2array!(array, off, backing_array(value)),
    vals,
    offset,
)
_block2array!(array, offset, block::FieldVector) =
    _blocks2array!(array, offset, Tuple(field_vector_values(block)))
function _block2array!(array, offset, block::AbstractArray)
    n = length(block)
    copyto!(array, offset + 1, block, 1, n)
    return offset + n
end
# A 0-dimensional block (a ScalarWrapper) holds a CPU scalar; fill! on a
# one-element view writes it to `array` without allocating or scalar indexing.
function _block2array!(array, offset, block::AbstractArray{T, 0}) where {T}
    fill!(view(array, (offset + 1):(offset + 1)), block[])
    return offset + 1
end

_array2blocks!(array, offset, vals::Tuple) = unrolled_reduce(
    (off, value) -> _array2block!(array, off, backing_array(value)),
    vals,
    offset,
)
_array2block!(array, offset, block::FieldVector) =
    _array2blocks!(array, offset, Tuple(field_vector_values(block)))
function _array2block!(array, offset, block::AbstractArray)
    n = length(block)
    copyto!(block, 1, array, offset + 1, n)
    return offset + n
end
# Reading a scalar block back requires a scalar getindex on `array`; this is
# allocation-free on CPU arrays and throws a scalar-indexing error for
# GPU-backed arrays (see the docstring above).
function _array2block!(array, offset, block::AbstractArray{T, 0}) where {T}
    block[] = array[offset + 1]
    return offset + 1
end

import ClimaComms

function ClimaComms.array_type(x::FieldVector)
    T = _array_type(x)
    # Union{} means x contains nothing but scalars, which live on the CPU.
    return T === Union{} ? Array : T
end
# ScalarWrapper components hold CPU scalars regardless of where the other
# components live, so they must not participate in the promotion, at any
# nesting depth: their contribution is Union{}, the identity of promote_type
# (which a nested FieldVector of nothing but scalars also promotes to).
_array_type(x) = ClimaComms.array_type(x) # Fields
_array_type(x::FieldVector) =
    unrolled_mapreduce(_array_type, promote_type, field_vector_values(x); init = Union{})
_array_type(::ScalarWrapper) = Union{}
_array_type(x::A) where {A <: AbstractArray} =
    parent(x) === x ? Base.typename(A).wrapper : _array_type(parent(x))

ClimaComms.device(x::FieldVector) = ClimaComms.device(ClimaComms.context(x))
# Devices and contexts have no promotion, so one Field decides. A PointField can
# store its data on a different device from the other Fields to avoid scalar
# indexing on GPUs, and scalars and plain arrays have no context.
function ClimaComms.context(x::FieldVector)
    fields = _fields_at_any_depth(x)
    isempty(fields) && error("FieldVector without a Field has no device or context")
    index = unrolled_findfirst(!Base.Fix2(isa, PointField), fields)
    return ClimaComms.context(fields[isnothing(index) ? 1 : index])
end
_fields_at_any_depth(x) = ()
_fields_at_any_depth(x::Field) = (x,)
_fields_at_any_depth(x::FieldVector) =
    unrolled_flatmap(_fields_at_any_depth, field_vector_values(x))

function __rprint_diff(
    io::IO,
    x::T,
    y::T;
    pc,
    xname,
    yname,
) where {T <: Union{FieldVector, Field, DataLayouts.DataLayout, NamedTuple}}
    for pn in propertynames(x)
        pc_full = (pc..., ".", pn)
        xi = getproperty(x, pn)
        yi = getproperty(y, pn)
        __rprint_diff(io, xi, yi; pc = pc_full, xname, yname)
    end
end;

function __rprint_diff(io::IO, xi, yi; pc, xname, yname) # assume we can compute difference here
    if !(xi == yi)
        xs = xname * string(join(pc))
        ys = yname * string(join(pc))
        println(io, "==================== Difference found:")
        println(io, "$xs: ", xi)
        println(io, "$ys: ", yi)
        println(io, "($xs .- $ys): ", (xi .- yi))
    end
    return nothing
end

"""
    _rprint_diff(io::IO, x::T, y::T, xname, yname) where {T <: Union{FieldVector, NamedTuple}}
    _rprint_diff(x::T, y::T, xname, yname) where {T <: Union{FieldVector, NamedTuple}}

Recursively print the differences between `x` and `y` to `io` (default `stdout`),
labeling them with `xname` and `yname`. Called by `@rprint_diff`.
"""
_rprint_diff(
    io::IO,
    x::T,
    y::T,
    xname,
    yname,
) where {T <: Union{FieldVector, NamedTuple}} =
    __rprint_diff(io, x, y; pc = (), xname, yname)
_rprint_diff(
    x::T,
    y::T,
    xname,
    yname,
) where {T <: Union{FieldVector, NamedTuple}} =
    _rprint_diff(stdout, x, y, xname, yname)

"""
    @rprint_diff x y

Recursively print the differences between `x` and `y`, which are `FieldVector`s or
`NamedTuple`s of the same type, to `stdout`.
"""
macro rprint_diff(x, y)
    return :(_rprint_diff(
        stdout,
        $(esc(x)),
        $(esc(y)),
        $(string(x)),
        $(string(y)),
    ))
end


# Recursively compare contents of similar fieldvectors
_rcompare(pass, x::T, y::T; strict) where {T <: Field} =
    pass && _rcompare(pass, field_values(x), field_values(y); strict)
_rcompare(pass, x::T, y::T; strict) where {T <: DataLayouts.DataLayout} =
    pass && (parent(x) == parent(y))
_rcompare(pass, x::T, y::T; strict) where {T} = pass && (x == y)

_rcompare(pass, x::NamedTuple, y::NamedTuple; strict) =
    _rcompare_nt(pass, x, y; strict)
_rcompare(pass, x::FieldVector, y::FieldVector; strict) =
    _rcompare_nt(pass, x, y; strict)

function _rcompare_nt(pass, x, y; strict)
    length(propertynames(x)) ≠ length(propertynames(y)) && return false
    if strict
        typeof(x) == typeof(y) || return false
    end
    for pn in propertynames(x)
        pass &= _rcompare(pass, getproperty(x, pn), getproperty(y, pn); strict)
    end
    return pass
end

"""
    rcompare(x::T, y::T; strict = true) where {T <: Union{FieldVector, NamedTuple}}

Recursively compare `x` and `y` via `==`; return `true` if all components are
equal.

With `strict = true`, the types must match as well, and `FieldVector`s or
`NamedTuple`s of different types compare unequal. With `strict = false`,
`rcompare` returns `true` for `FieldVector`s and `NamedTuple`s with the same
properties in permuted order. For example:

  - `rcompare((; a = 1, b = 2), (; b = 2, a = 1); strict = true)` returns `false`.
  - `rcompare((; a = 1, b = 2), (; b = 2, a = 1); strict = false)` returns `true`.
"""
rcompare(
    x::T,
    y::T;
    strict = true,
) where {T <: Union{FieldVector, NamedTuple}} = _rcompare(true, x, y; strict)

rcompare(x::T, y::T; strict = true) where {T <: FieldVector} =
    _rcompare(true, x, y; strict)

rcompare(x::T, y::T; strict = true) where {T <: NamedTuple} =
    _rcompare(true, x, y; strict)

# FieldVectors with different types are always different
rcompare(x::FieldVector, y::FieldVector; strict::Bool = true) =
    strict ? false : _rcompare(true, x, y; strict)

rcompare(x::NamedTuple, y::NamedTuple; strict::Bool = true) =
    strict ? false : _rcompare(true, x, y; strict)

# Define == to call rcompare for two fieldvectors
Base.:(==)(x::FieldVector, y::FieldVector) = rcompare(x, y; strict = true)
