const IndexableData = Union{DataLayout, MaybeFusedDataLayoutBroadcast}
const PointIndex = Union{Integer, CartesianIndex}

# Check for a SubArray built by struct_field_view whose parent is IndexLinear
# and whose indices are full Slice ranges except at position F. The index at F
# must select contiguous entries (a unit range), since the constant-stride
# accessors read consecutive parent fields; a StepRange there would silently
# read the wrong entries.
@inline is_constant_stride_view_type(::Type{A}, ::Val{F}) where {A, F} = false
@inline function is_constant_stride_view_type(
    ::Type{<:SubArray{<:Any, <:Any, P, I}},
    ::Val{F},
) where {P, I, F}
    isnothing(F) && return false
    Base.IndexStyle(P) == Base.IndexLinear() || return false
    params = fieldtypes(I)
    (1 <= F <= length(params)) || return false
    params[F] <: AbstractUnitRange || return false
    return unrolled_all(
        ((i, param),) -> i == F || param <: Base.Slice,
        unrolled_map(tuple, ntuple(identity, Val(length(params))), params),
    )
end

# Allow linear indexing if parent(data)[1:length(data)] has one value per point.
Base.IndexStyle(::Type{D}) where {D <: DataLayout} =
    ndims(D) <= 1 ? IndexLinear() :
    (is_constant_stride_view_type(parent_type(D), Val(f_dim(D))) && ncomponents(D) <= 1) ?
    IndexLinear() :
    ncomponents(D) <= 1 || unrolled_all(==(1), inferred_size(D)[f_dim(D):end]) ?
    IndexStyle(parent_type(D)) : IndexCartesian()

@inline is_non_point_arg(arg) = !iszero(ndims(arg))

# Whether all non-point layouts share a shape, so that a linear point index
# denotes the same point in every one of them.
# The non-point args are collected into a tuple with unrolled_flatmap, which
# keeps every intermediate type concrete. Folding the checks into a reduction
# over a reference arg would instead accumulate a union over the distinct
# layout types among the args, which exceeds inference's union-splitting
# limits for heterogeneous broadcast expressions and makes the shape checks
# dynamic.
# Layouts are collected recursively, so that a singleton layout nested inside
# a broadcast expression is seen by the shape checks: a nested broadcast's own
# merged shape_params would hide it, and a linear index does not project onto
# singleton dimensions, so reading such a layout at a linear index would go
# out of range.
@inline get_non_point_arg_tuple(arg) = is_non_point_arg(arg) ? (arg,) : ()
@inline get_non_point_arg_tuple(bc::MaybeFusedDataLayoutBroadcast) =
    unrolled_flatmap(get_non_point_arg_tuple, layout_args(bc))

@inline function equal_layout_shapes(args)
    non_point_args = unrolled_flatmap(get_non_point_arg_tuple, args)
    return unrolled_allequal(layout_type, non_point_args) &&
           unrolled_allequal(shape_params, non_point_args)
end

# A broadcast expression permits linear point indices whenever its non-point
# layouts share a shape: each argument then converts a linear index as its own
# layout requires. Layouts with different shapes require Cartesian indices,
# which Broadcast.newindex projects onto singleton dimensions.
@inline Base.IndexStyle(bc::MaybeFusedDataLayoutBroadcast) =
    equal_layout_shapes(layout_args(bc)) ? IndexLinear() : IndexCartesian()

# The index style and indices of a tuple of layouts, found with unrolled functions, which take
# any number of layouts (e.g., the arguments in the containers of a loop; see foreach_slice).
@inline index_style((arg,)::Tuple{Any}) = IndexStyle(arg)
@inline index_style(args) =
    equal_layout_shapes(args) ? unrolled_mapreduce(IndexStyle, IndexStyle, args) :
    IndexCartesian()

@inline unrolled_eachindex(args) = unrolled_eachindex(index_style(args), args)
@inline unrolled_eachindex(::IndexLinear, args) =
    unrolled_allequal(length, args) ? Base.OneTo(length(first(args))) :
    throw(DimensionMismatch("Inputs to eachindex must have the same length"))
@inline unrolled_eachindex(::IndexCartesian, args) =
    unrolled_allequal(size, args) ? CartesianIndices(size(first(args))) :
    throw(DimensionMismatch("Inputs to eachindex must have the same size"))

# Allow linear indexing if all DataLayouts in an expression have the same shape.
# Add DataLayout-only methods to avoid ambiguities with AbstractArray methods.
for T in (:IndexableData, :DataLayout)
    @eval @inline Base.IndexStyle(arg1::$T, arg2::$T, args::$T...) =
        index_style((arg1, arg2, args...))
    @eval @inline Base.eachindex(arg::$T, args::$T...) = unrolled_eachindex((arg, args...))
    @eval @inline Base.eachindex(style::IndexLinear, arg::$T, args::$T...) =
        unrolled_eachindex(style, (arg, args...))
    @eval @inline Base.eachindex(style::IndexCartesian, arg::$T, args::$T...) =
        unrolled_eachindex(style, (arg, args...))
end

"""
    each_slice_index(op, arg)

Return an iterator over the indices of the slices that the slice operator `op`
produces from `arg`, generalizing `eachindex` to [`level`](@ref), [`slab`](@ref),
[`column`](@ref), and `view` (for single-point slices). The result is always an
iterator of Cartesian indices.
"""
@inline each_slice_index(::typeof(view), arg) = CartesianIndices(size(arg))
@inline each_slice_index(::typeof(level), arg) = CartesianIndices((nlevels(arg),))
@inline each_slice_index(::typeof(slab), arg) =
    CartesianIndices((nlevels(arg), nelems(arg)))
@inline each_slice_index(::typeof(column), arg) =
    CartesianIndices((vijh_params(arg).Ni, vijh_params(arg).Nj, nelems(arg)))

# Preserve linear indices into broadcast arguments: Base's newindex fallback
# reinterprets an integer as a CartesianIndex along the first dimension, which
# is incorrect for multidimensional arguments. IndexStyle only permits linear
# indices when all nonzero-dimensional layouts share a shape, so only
# 0-dimensional data needs conversion (its single point read by every index).
# CartesianIndex arguments keep Base's newindex, which projects them onto
# singleton dimensions.
@inline Broadcast.newindex(arg::IndexableData, index::Integer) =
    iszero(ndims(arg)) ? CartesianIndex() : index

# Override checkbounds for LazyDataLayouts to prevent unnecessary BoundsErrors.
@inline Base.checkbounds(bc::LazyDataLayout, index::Integer) =
    1 <= index <= length(bc) || Base.throw_boundserror(bc, (index,))
@inline Base.checkbounds(bc::LazyDataLayout, ::CartesianIndex{0}) = checkbounds(bc, 1)

# Avoid unnecessary indexing arithmetic whenever possible. Base's default array
# access methods use Cartesian-to-linear index conversions, without any constant
# propagation of array dimensions. Even worse, Base's default SubArray access
# methods use linear-to-Cartesian index conversions, calling div/rem at runtime.
# This function ensures that Cartesian-to-linear conversion is constant-folded,
# and it uses a linear index to access the parent of a constant-stride SubArray.
@inline field_offset(array::SubArray, ::Val{F}) where {F} =
    first(parentindices(array)[F]) - 1

# Constant-folded Cartesian-to-linear index conversion for array of size `dims`.
@inline function linear_index(dims, indices)
    dim_index_pairs = unrolled_map(tuple, dims, indices)
    (offset, _) =
        unrolled_reduce(dim_index_pairs; init = (0, 1)) do (offset, stride), (dim, index)
            (offset + (index - 1) * stride, stride * dim)
        end
    return offset + 1
end

# Linear-to-Cartesian conversion of a point index, divisionless if has_one_inferred_axis.
@propagate_inbounds function cartesian_point_index(data, index)
    has_inferred_size(data) || return CartesianIndices(data)[index]
    dims = inferred_size(data)
    has_one_inferred_axis(data) || return cartesian_index_from_linear(dims, index)
    @boundscheck 1 <= index <= length(data) || Base.throw_boundserror(data, (index,))
    return CartesianIndex(unrolled_map(dim -> isone(dim) ? 1 : index, dims))
end
# The same at an index that is valid by construction. GPU (UInt32) indices skip the
# conversion's check; CPU indices keep it, because its range lets LLVM simplify the index
# arithmetic in point loops.
@inline function unchecked_cartesian_point_index(data, index)
    has_inferred_size(data) || return @inbounds CartesianIndices(data)[index]
    dims = inferred_size(data)
    has_one_inferred_axis(data) ||
        return index isa UInt32 ? unchecked_cartesian_index_from_linear(dims, index) :
               cartesian_index_from_linear(dims, index)
    return CartesianIndex(unrolled_map(dim -> isone(dim) ? 1 : index, dims))
end

@inline has_one_inferred_axis(data) =
    has_inferred_size(data) &&
    unrolled_sum(dim -> Int(!isone(dim)), inferred_size(data)) <= 1

# Whether to access points by Cartesian index when that is free (as RegisterArray needs,
# and as CuArrays outside of kernels need for their views to be broadcastable).
@inline has_cartesian_components(_) = false

# Linear-to-Cartesian conversion in 32 bits for a UInt32 (GPU) index; Base uses 64 bits.
@inline cartesian_index_from_linear(dims, index) = CartesianIndices(dims)[index]
Base.@propagate_inbounds function cartesian_index_from_linear(dims, index::UInt32)
    @boundscheck 1 <= index <= prod(dims) ||
                 Base.throw_boundserror(CartesianIndices(dims), (index,))
    return CartesianIndex(cartesian_components(dims, index - one(index)))
end
@inline unchecked_cartesian_index_from_linear(dims, index::UInt32) =
    CartesianIndex(cartesian_components(dims, index - one(index)))
@inline cartesian_components(::Tuple{}, ::UInt32) = ()
# As in Base, the last axis gets the remaining offset, without dividing by a run-time size.
@inline cartesian_components(::Tuple{Any}, offset::UInt32) = (Int(offset) + 1,)
@inline function cartesian_components(dims, offset::UInt32)
    (remaining_offset, component) = divrem(offset, first(dims) % UInt32)
    return (Int(component) + 1, cartesian_components(Base.tail(dims), remaining_offset)...)
end

# Propagate all Cartesian indices that are specified by the user, without any
# Cartesian-to-linear conversion. Avoid linear-to-Cartesian conversion unless it
# is necessary, using a single integer division to access the components of a
# linear parent array or of the parent of a constant-stride view. Avoid the need
# to reshape single-point views, converting empty Cartesian indices into
# full-rank indices for multidimensional parent arrays.
@propagate_inbounds array_and_index_args(data, index) =
    array_and_index_args(cartesian_point_index, data, index)
@propagate_inbounds function array_and_index_args(point_index::P, data, index) where {P}
    array = parent(data)
    F = f_dim(data)
    (index == CartesianIndex() && isone(length(data))) &&
        return (array, (first(CartesianIndices(data)), Val(F)))
    (index isa CartesianIndex || isnothing(F)) && return (array, (index, Val(F)))
    is_linear_array = IndexStyle(array) == IndexLinear() && !has_cartesian_components(array)
    (
        IndexStyle(data) == IndexCartesian() && !is_linear_array ||
        has_cartesian_components(array) && has_one_inferred_axis(data)
    ) && return (array, (point_index(data, index), Val(F)))
    stride = prod(size(data)[1:(F - 1)])
    IndexStyle(data) == IndexStyle(array) == IndexLinear() &&
        return (array, (index, stride))
    # Column and level slices skip the divrem below, so that CPU column loops vectorize.
    has_one_inferred_axis(data) &&
        return (array, (point_index(data, index), Val(F)))
    # The arithmetic is in the integer type I of the index (UInt32 in GPU kernels).
    I = typeof(index)
    index_for_dims_after_F, offset_for_dims_before_F = divrem(index - one(I), stride % I)
    strided_array = is_linear_array ? array : parent(array)
    parent_f = is_linear_array ? 0 : field_offset(array, Val(F))
    num_strides_in_parent =
        index_for_dims_after_F * (size(strided_array, F) % I) + parent_f % I
    parent_index = num_strides_in_parent * (stride % I) + offset_for_dims_before_F + one(I)
    # Hide the stride's value from inference (LLVM still folds it): a constant stride makes
    # each point view a PartialStruct, constant-propagated through every read of the point.
    return (strided_array, (parent_index, Base.compilerbarrier(:const, stride % I)))
end
# The same with parent_array_and_index_args, at an index that is valid by construction.
@inline unchecked_array_and_index_args(data, index) =
    @inbounds parent_array_and_index_args(
        array_and_index_args(unchecked_cartesian_point_index, data, index)...,
    )

# A DataF is the only layout with a one-dimensional parent array, which holds
# its single value, so every in-bounds index selects that value and none is
# passed on. Passing a Cartesian index would make view_struct wrap the parent
# in a reshaped SubArray, and slicing that view again (a spectral broadcast
# inside foreach_slab slices its arguments a second time) reaches a reshape
# error whose message is built from a string, which does not compile on GPUs.
@inline checkbounds_single_point(array, index) =
    all(isone, Tuple(index)) || Base.throw_boundserror(array, Tuple(index))
@propagate_inbounds function array_and_index_args(data::DataF, index)
    array = parent(data)
    @boundscheck checkbounds_single_point(array, index)
    return (array, ())
end

# Arrays and views with unit range indices are accessed at one linear index per value:
# indexing per component generates much more code (mostly dead checks on Julia 1.10).
@inline parent_array_and_index_args(array, index_args) = (array, index_args)
@propagate_inbounds function parent_array_and_index_args(
    array::Union{DenseArray{<:Any, N}, UnitRangeSubArray{<:DenseArray{<:Any, N}}},
    (index, val_F)::Tuple{CartesianIndex, Val{F}},
) where {N, F}
    # 4-D (v,i,j,h) indices of 2-D layouts take the generic path, which allows trailing 1s.
    length(index) == (isnothing(F) ? N : N - 1) || return (array, (index, val_F))
    # Types are asserted for inferability when the layout type is abstract (e.g., in JET).
    view_index = Tuple(index)::NTuple{isnothing(F) ? N : N - 1, Int}
    @boundscheck in_view(view_index, parentindices(array)::Tuple, Val(something(F, 0))) ||
                 Base.throw_boundserror(array, view_index)
    (parent_array, index_args) = linear_index_and_stride(Int, array, view_index, val_F)
    return (parent_array, index_args::Tuple{Int, Int})
end
@inline in_view(_, ::Tuple{}, ::Val) = true
@inline in_view(index, ranges, ::Val{F}) where {F} =
    F == 1 ? in_view(index, Base.tail(ranges), Val(0)) :
    (1 <= first(index) <= length(first(ranges))) &
    in_view(Base.tail(index), Base.tail(ranges), Val(F - 1))

# Always convert to the element type of a DataLayout when modifying its values.
@propagate_inbounds @noconsts function Base.setindex!(
    data::DataLayout,
    value,
    index::PointIndex,
)
    (array, index_args) = parent_array_and_index_args(array_and_index_args(data, index)...)
    return set_struct!(array, convert(eltype(data), value), index_args...)
end
# The same at an index that is valid by construction (see slice_arg).
@inline @noconsts function unchecked_setindex!(data::DataLayout, value, index::PointIndex)
    BOUNDS_CHECKS_FORCED && return setindex!(data, value, index)
    (array, index_args) = unchecked_array_and_index_args(data, index)
    return unchecked_set_struct!(array, convert(eltype(data), value), index_args...)
end

@propagate_inbounds function Base.getindex(data::DataLayout, index::PointIndex)
    (array, index_args) = parent_array_and_index_args(array_and_index_args(data, index)...)
    return get_struct(array, eltype(data), index_args...)
end
@inline function unchecked_getindex(data::DataLayout, index::PointIndex)
    BOUNDS_CHECKS_FORCED && return data[index]
    (array, index_args) = unchecked_array_and_index_args(data, index)
    return unchecked_get_struct(array, eltype(data), index_args...)
end

# The only point of a DataF is valid by construction.
@inline Base.getindex(data::DataF, index::CartesianIndex{0}) =
    unchecked_getindex(data, index)
@inline @noconsts Base.setindex!(data::DataF, value, index::CartesianIndex{0}) =
    unchecked_setindex!(data, value, index)
# A DataF's array holds exactly the entries of its value (see check_parent). The forced
# check is written out, since data[CartesianIndex()] calls these functions.
@inline function unchecked_getindex(data::DataF, index::PointIndex)
    if BOUNDS_CHECKS_FORCED
        checkbounds_single_point(parent(data), index)
        return get_struct(parent(data), eltype(data))
    end
    return unchecked_get_struct(parent(data), eltype(data))
end
@inline @noconsts function unchecked_setindex!(data::DataF, value, index::PointIndex)
    if BOUNDS_CHECKS_FORCED
        checkbounds_single_point(parent(data), index)
        return set_struct!(parent(data), convert(eltype(data), value))
    end
    return unchecked_set_struct!(parent(data), convert(eltype(data), value))
end

# Represent every single-point DataLayout view using a zero-dimensional DataF.
# The view of the parent has the canonical size and base type, so the checked
# constructor is skipped.
@propagate_inbounds @noconsts function Base.view(data::DataLayout, index::PointIndex)
    (array, index_args) = parent_array_and_index_args(array_and_index_args(data, index)...)
    point = view_struct(array, eltype(data), index_args...)
    return DataF{eltype(data), typeof(DataScope(data)), typeof(point)}(point)
end
@inline @noconsts function unchecked_view(data::DataLayout, index::PointIndex)
    BOUNDS_CHECKS_FORCED && return view(data, index)
    (array, index_args) = unchecked_array_and_index_args(data, index)
    point = unchecked_view_struct(array, eltype(data), index_args...)
    return DataF{eltype(data), typeof(DataScope(data)), typeof(point)}(point)
end
# Other arguments (e.g., spaces) are viewed under @inbounds, so their checks are inferred.
@inline unchecked_view(arg, index) = @inbounds view(arg, index)
# A DataF is already a single-point view, so an in-bounds slice of it is itself.
@propagate_inbounds function Base.view(data::DataF, index::PointIndex)
    @boundscheck checkbounds_single_point(parent(data), index)
    return data
end

# Use Broadcast.newindex to match the behavior of getindex for LazyDataLayouts.
#
# The argument loop is expanded by a generated function rather than routed
# through modify_args, whose two extra closure layers add 10% compilation
# memory on the vector hyperdiffusion benchmark (point views are taken once per
# node of a broadcast expression per slice loop over it).
@noconsts @generated Base.view(bc::LazyDataLayout, index::PointIndex) = quote
    Base.@_propagate_inbounds_meta
    args = getfield(bc, :args)
    return Broadcast.Broadcasted(
        getfield(bc, :style),
        getfield(bc, :f),
        Base.Cartesian.@ntuple(
            $(length(bc.parameters[4].parameters)),
            n -> let arg = getfield(args, n)
                arg isa MaybeLazyDataLayout ?
                view(arg, Broadcast.newindex(arg, index)) : arg
            end,
        ),
    )
end
@noconsts @generated unchecked_view(bc::LazyDataLayout, index::PointIndex) = quote
    Base.@_propagate_inbounds_meta
    BOUNDS_CHECKS_FORCED && return view(bc, index)
    args = getfield(bc, :args)
    return Broadcast.Broadcasted(
        getfield(bc, :style),
        getfield(bc, :f),
        Base.Cartesian.@ntuple(
            $(length(bc.parameters[4].parameters)),
            n -> let arg = getfield(args, n)
                arg isa MaybeLazyDataLayout ?
                unchecked_view(arg, Broadcast.newindex(arg, index)) : arg
            end,
        ),
    )
end
@propagate_inbounds Base.view(bc::FusedMultiBroadcast, index::PointIndex) =
    FusedMultiBroadcast(
        unrolled_map(bc.pairs) do (dest, arg)
            Base.@_propagate_inbounds_meta
            Pair(
                view(dest, Broadcast.newindex(dest, index)),
                arg isa MaybeLazyDataLayout ?
                view(arg, Broadcast.newindex(arg, index)) : arg,
            )
        end,
    )
@propagate_inbounds function unchecked_view(bc::FusedMultiBroadcast, index::PointIndex)
    BOUNDS_CHECKS_FORCED && return view(bc, index)
    return FusedMultiBroadcast(
        unrolled_map(bc.pairs) do (dest, arg)
            Base.@_propagate_inbounds_meta
            Pair(
                unchecked_view(dest, Broadcast.newindex(dest, index)),
                arg isa MaybeLazyDataLayout ?
                unchecked_view(arg, Broadcast.newindex(arg, index)) : arg,
            )
        end,
    )
end
# Slices of zero-dimensional data are no-ops, without extra SubArray wrappers.
@inline Base.view(data::DataLayout{<:Any, 0}, index::PointIndex) =
    unrolled_all(isone, Tuple(index)) ? data : Base.throw_boundserror(data, (index,))
@inline function unchecked_view(data::DataLayout{<:Any, 0}, index::PointIndex)
    BOUNDS_CHECKS_FORCED && return view(data, index)
    return data
end

# A single-point slice of multidimensional data keeps its number of dimensions,
# so single-point broadcasts are identified by their length instead of ndims.
# One method per broadcast type, avoiding ambiguity with the PointIndex methods.
@inline Base.view(bc::LazyDataLayout, ::CartesianIndex{0}) =
    isone(length(bc)) ? bc : Base.throw_boundserror(bc, (CartesianIndex(),))
@inline function unchecked_view(bc::LazyDataLayout, index::CartesianIndex{0})
    BOUNDS_CHECKS_FORCED && return view(bc, index)
    return bc
end
@inline Base.view(bc::FusedMultiBroadcast, ::CartesianIndex{0}) =
    isone(length(bc)) ? bc : Base.throw_boundserror(bc, (CartesianIndex(),))
@inline function unchecked_view(bc::FusedMultiBroadcast, index::CartesianIndex{0})
    BOUNDS_CHECKS_FORCED && return view(bc, index)
    return bc
end

@propagate_inbounds @noconsts Base.setindex!(
    data::DataLayout,
    value,
    indices::PointIndex...,
) =
    setindex!(data, value, CartesianIndex(indices...))
@propagate_inbounds Base.getindex(data::DataLayout, indices::PointIndex...) =
    getindex(data, CartesianIndex(indices...))
@propagate_inbounds Base.view(arg::IndexableData, indices::PointIndex...) =
    view(arg, CartesianIndex(indices...))

# Reduce latency by only constructing slice views when necessary. A slice with
# exactly one point is returned as a zero-dimensional view, so that every way
# of slicing down to one point produces the same representation (see the note
# on single-point views above); a single-point broadcast slice would otherwise
# keep multidimensional style and axes, incompatible with zero-dimensional
# slices of materialized data.
@propagate_inbounds @noconsts function level(arg::IndexableData, v)
    (; Nv, Ni, Nj, Nh) = vijh_params(arg)
    if Ni == Nj == Nh == 1
        stored_in_scope_registers(arg) || return view(arg, CartesianIndex(v, 1, 1, 1))
        # Every thread of the column's scope has to read the level at once, but only one of
        # them owns it when the column is in their registers (see owns_point), so its value
        # is shared with the other threads.
        value = shared_level_value(DataScope(arg), arg, v)
        entries = bitcast_struct(NTuple{ncomponents(arg), eltype(parent_type(arg))}, value)
        return DataF{eltype(arg), typeof(DataScope(arg))}(StaticArrays.SVector(entries))
    end
    Nv == 1 || return level_view(arg, v)
    @boundscheck v == 1 || throw(ArgumentError("DataLayout has only one level"))
    return arg
end

# The owner of the level writes its value into a buffer that every thread reads.
@inline function shared_level_value(scope, column, v)
    buffer = scoped_static_array(scope, eltype(column), 1)
    owns_point(scope, v) && (@inbounds buffer[1] = column[CartesianIndex(v, 1, 1, 1)])
    synchronize(scope)
    return @inbounds buffer[1]
end

@propagate_inbounds function slab(arg::IndexableData, v, h)
    (; Nv, Ni, Nj, Nh) = vijh_params(arg)
    Ni == Nj == 1 && return view(arg, CartesianIndex(v, 1, 1, h))
    Nv == Nh == 1 || return slab_view(arg, v, h)
    @boundscheck v == h == 1 || throw(ArgumentError("DataLayout has only one slab"))
    return arg
end
@propagate_inbounds function column(arg::IndexableData, i, j, h)
    (; Nv, Ni, Nj, Nh) = vijh_params(arg)
    Nv == 1 && return view(arg, CartesianIndex(1, i, j, h))
    Ni == Nj == Nh == 1 || return column_view(arg, i, j, h)
    @boundscheck i == j == h == 1 || throw(ArgumentError("DataLayout has only one column"))
    return arg
end
# A column at indices that are valid by construction (see slice_arg).
@propagate_inbounds function unchecked_column(arg, i, j, h)
    BOUNDS_CHECKS_FORCED && return column(arg, i, j, h)
    return slice_arg(column, arg, i, j, h)
end

# Convenience methods for data with a single vertical level or a single
# horizontal dimension, matching the corresponding methods for spaces.
@propagate_inbounds slab(arg::IndexableData, h) = slab(arg, 1, h)
@propagate_inbounds column(arg::IndexableData, i, h) = column(arg, i, 1, h)
