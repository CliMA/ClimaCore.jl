@inline default_basetype_size(::Type{T}) where {T} =
    default_basetype_size(Val(T))
@inline field_type_by_size(::Type{T}, ::Val{num_bytes}) where {T, num_bytes} =
    field_type_by_size(Val(T), Val(num_bytes))

# Wrap each type in a Val to guarantee recursive inlining
@inline default_basetype_size(::Val{T}) where {T} =
    Base.issingletontype(T) || iszero(fieldcount(T)) ? sizeof(T) :
    unrolled_mapreduce(default_basetype_size, gcd, fieldtype_vals(T))
@inline field_type_by_size(::Val{T}, ::Val{num_bytes}) where {T, num_bytes} =
    sizeof(T) == num_bytes ? T :
    Base.issingletontype(T) || iszero(fieldcount(T)) ? nothing :
    unrolled_mapreduce(
        Base.Fix2(field_type_by_size, Val(num_bytes)),
        (option1, option2) -> isnothing(option2) ? option1 : option2,
        fieldtype_vals(T),
    )

"""
    default_basetype(T)

Return a type that [`set_struct!`](@ref) and [`get_struct`](@ref) can use to
store either a value of type `T` or any of the fields within such a value. If
possible, this type is found by recursively searching the `fieldtypes` of `T`;
otherwise, an unsigned integer type is selected based on the `fieldtype` sizes.
"""
@inline function default_basetype(::Type{T}) where {T}
    Base.issingletontype(T) && return UInt8
    B = field_type_by_size(T, Val(default_basetype_size(T)))
    !isnothing(B) && return B
    default_basetype_size(T) == 1 && return UInt8
    default_basetype_size(T) == 2 && return UInt16
    default_basetype_size(T) == 4 && return UInt32
    default_basetype_size(T) == 8 && return UInt64
    default_basetype_size(T) == 16 && return UInt128
end

@inline is_valid_basetype(::Type{B}, ::Type{T}) where {B, T} =
    Base.issingletontype(T) || iszero(sizeof(T) % sizeof(B))

@inline function invalid_basetype_error(::Type{B}, ::Type{T}) where {B, T}
    i = unrolled_findfirst(Base.Fix1(!is_valid_basetype, B), fieldtypes(T))
    isnothing(i) && return throw(ArgumentError(invalid_basetype_string(B, T)))
    return invalid_basetype_error(B, fieldtype(T, i))
end
@generated invalid_basetype_string(
    ::Type{B},
    ::Type{T},
) where {B, T} = "Cannot store value of type $T ($(sizeof(T)) bytes) using values of type \
                  $B ($(sizeof(B)) bytes)"

"""
    check_basetype(B, T)

Check whether [`set_struct!`](@ref) and [`get_struct`](@ref) can use values of
type `B` to store a value of type `T`. Return `nothing` if so; otherwise throw an
`ArgumentError` that names a specific field which cannot use `B` as a basetype.
"""
@inline check_basetype(::Type{B}, ::Type{T}) where {B, T} =
    is_valid_basetype(B, T) ? nothing : invalid_basetype_error(B, T)

"""
    checked_valid_basetype(B, T)

Return either `B` or the [`default_basetype`](@ref) of `T`, depending on
whether `B` satisfies [`check_basetype`](@ref) for `T`.
"""
@inline checked_valid_basetype(::Type{B}, ::Type{T}) where {B, T} =
    is_valid_basetype(B, T) ? B : default_basetype(T)

"""
    num_basetypes(B, T)

Return the number of values of type `B` that [`set_struct!`](@ref) and
[`get_struct`](@ref) use to store a single value of type `T`.
"""
@inline num_basetypes(::Type{B}, ::Type{T}) where {B, T} = sizeof(T) ÷ sizeof(B)

# Base's fieldoffset lowers to a ccall that cannot be compiled in GPU kernels,
# so the generated branch evaluates it at compile time and returns the offset as
# a constant. The identical non-generated branch is still needed for inference
# to analyze this function when the field index is a runtime value
# (e.g., data.:(i) in a loop over i), where it infers to an Int and keeps view
# types concrete; a plain @generated function would infer to Any in that case.
@inline stable_fieldoffset(::Type{T}, ::Val{i}) where {T, i} =
    if @generated
        fieldoffset(T, i)
    else
        fieldoffset(T, i)
    end

"""
    struct_field_view(array, T, Val(i), [Val(F)])

Return a view of the data in `array` that corresponds to a particular field of
`T`, assuming that `array` has been populated by [`set_struct!`](@ref). The
field is specified through a `Val` that contains its index `i`, and it can be
loaded from the resulting view using [`get_struct`](@ref).

For multidimensional arrays with values stored along a particular dimension, the
resulting view contains the specified field from each value, with the dimension
identified by a `Val` that contains its index `F`. When there is no such
dimension, `F` may be replaced with `nothing`.
"""
@inline function struct_field_view(array, ::Type{T}, ::Val{i}, ::Val{F}) where {T, i, F}
    check_basetype(eltype(array), fieldtype(T, i))
    @boundscheck checkbounds(array, struct_field_indices(array, T, Val(i), Val(F))...)
    return unchecked_stable_view(array, struct_field_indices(array, T, Val(i), Val(F))...)
end

# Field view of an array that holds whole values of T (see property_view).
@inline function unchecked_struct_field_view(
    array, ::Type{T}, val_i::Val, val_F::Val,
) where {T}
    BOUNDS_CHECKS_FORCED && return struct_field_view(array, T, val_i, val_F)
    return unchecked_stable_view(array, struct_field_indices(array, T, val_i, val_F)...)
end

@inline function struct_field_indices(array, ::Type{T}, ::Val{i}, ::Val{F}) where {T, i, F}
    num_D_indices = num_basetypes(eltype(array), fieldtype(T, i))
    first_D_index = Int(stable_fieldoffset(T, Val(i))) ÷ sizeof(eltype(array)) + 1
    D_indices = first_D_index:(first_D_index + num_D_indices - 1)
    other_indices = ntuple(Returns(:), Val(ndims(array))) # Use colons for FastSubArray view.
    return isnothing(F) ? other_indices :
           unrolled_setindex(other_indices, D_indices, Val(F))
end

# Convert the first index into a range so that point views of layouts without
# an F axis are one-dimensional, matching point views of layouts with an F axis.
@inline single_component_struct_indices(index, ::Val{Nf}) where {Nf} =
    isone(Nf) ? (index[1]:index[1], Base.tail(Tuple(index))...) :
    throw(ArgumentError("F axis is required unless Nf = 1"))

@inline struct_index(i, array) = i
@inline struct_indices(array, ::Val{Nf}) where {Nf} = (Base.OneTo(Nf),)

# Split Cartesian index ranges into scalar components and a range from 1 to Nf;
# a Cartesian range would build a much costlier view with singleton dimensions.
@inline struct_index(i, array, index::CartesianIndex, ::Val{F}) where {F} =
    isnothing(F) ? index : CartesianIndex(unrolled_insert(Tuple(index), i, Val(F)))
@inline struct_indices(array, ::Val{Nf}, index::CartesianIndex, ::Val{F}) where {Nf, F} =
    isnothing(F) ? single_component_struct_indices(index, Val(Nf)) :
    unrolled_insert(Tuple(index), Base.OneTo(Nf), Val(F))

@inline struct_index(i, array, index::Integer, ::Val{F}) where {F} =
    isnothing(F) ? index : struct_index(i, array, index, prod(size(array)[1:(F - 1)]))
@inline struct_indices(array, ::Val{Nf}, index::Integer, ::Val{F}) where {Nf, F} =
    isnothing(F) ? single_component_struct_indices(index, Val(Nf)) :
    struct_indices(array, Val(Nf), index, prod(size(array)[1:(F - 1)]))

@inline struct_index(i, array, index::Integer, stride::Integer) =
    index + (i - 1) % typeof(index) * stride

# A StridedRange instead of range(index; step, length), a StepRange whose
# length Base obtains by division once per view built from it (see the note on
# StridedRange); the stride is not a compile-time constant when a slab is
# spread over several threads, and a point view is taken once per point.
@inline struct_indices(array, ::Val{Nf}, index::Integer, stride::Integer) where {Nf} =
    (StridedRange{Int}(index, stride, index + (Nf - 1) * stride),)

# Check the bounds of struct_indices at their first and last entries (none for zero-size
# values), since last divides for a StridedRange. Julia 1.10 keeps the dead checks of
# @inbounds reads, and inlining costs count them, so a division here keeps closures that
# read points from inlining into loops.
@inline check_struct_bounds(array, val_Nf, index...) =
    checkbounds(array, struct_indices(array, val_Nf, index...)...)
@inline function check_struct_bounds(
    array, ::Val{Nf}, index::Integer, stride::Integer,
) where {Nf}
    in_bounds =
        iszero(Nf) ||
        checkbounds(Bool, array, index) &
        (isone(Nf) || checkbounds(Bool, array, index + (Nf - 1) * stride))
    in_bounds ||
        Base.throw_boundserror(array, struct_indices(array, Val(Nf), index, stride))
    return nothing
end

"""
    set_struct!(array, value, [index, Val(F)])
    set_struct!(array, value, [index, stride])

Populate `array` with data that represents any `isbits` `value`, using
[`bitcast_struct`](@ref) to convert `value` into entries of the array, and return
`array`.

For multidimensional arrays with values stored along a particular dimension, an
index is used to identify the location of one value, with the dimension
specified as `Val(F)`. The target value's index should be a `CartesianIndex`
that contains its coordinate along every dimension except `F`. When there is no
such dimension, `F` may be replaced with `nothing`.

Arrays that support linear indexing can also be accessed using two integers,
where one corresponds to the start of a value, and another corresponds to the
stride along the `F` axis between consecutive components of the value.

# Examples

```julia-repl
julia> set_struct!(zeros(Int8, 4), Int32(1))
4-element Vector{Int8}:
 1
 0
 0
 0

julia> set_struct!(zeros(Int64, 4), (Int32(2), Int32(0), Int128(1)))
4-element Vector{Int64}:
 2
 0
 1
 0

julia> set_struct!(zeros(Int64, 4, 2), (Int32(2), Int32(0), Int128(1)), 5, Val(1))
4×2 Matrix{Int64}:
 0  2
 0  0
 0  1
 0  0

julia> set_struct!(zeros(Int64, 3, 4), (Int32(2), Int32(0), Int128(1)), 2, 3)
3×4 Matrix{Int64}:
 0  0  0  0
 2  0  1  0
 0  0  0  0
```
"""
@propagate_inbounds function set_struct!(
    array::AbstractArray{T},
    value::T,
    index...,
) where {T}
    @boundscheck check_struct_bounds(array, Val(1), index...)
    return unchecked_set_struct!(array, value, index...)
end

@propagate_inbounds function set_struct!(
    array::AbstractArray{B},
    value::T,
    index...,
) where {B, T}
    @boundscheck check_struct_bounds(array, Val(num_basetypes(B, T)), index...)
    return unchecked_set_struct!(array, value, index...)
end

# Access at an index that is valid by construction: a dead check stays in every caller's IR.
@inline function unchecked_set_struct!(
    array::AbstractArray{T},
    value::T,
    index...,
) where {T}
    @inbounds unchecked_setindex!(array, value, struct_index(1, array, index...))
    return array
end
@inline function unchecked_set_struct!(
    array::AbstractArray{B},
    value::T,
    index...,
) where {B, T}
    entries = bitcast_struct(NTuple{num_basetypes(B, T), B}, value)
    unrolled_foreach(enumerate(entries)) do (i, entry)
        @inbounds unchecked_setindex!(array, entry, struct_index(i, array, index...))
    end
    return array
end

# Entry at a valid index; arrays whose own access has a check add methods (see PointView).
@inline unchecked_getindex(array, i) = @inbounds array[i]
@inline unchecked_setindex!(array, value, i) = @inbounds array[i] = value

"""
    get_struct(array, T, [index, Val(F)])
    get_struct(array, T, [index, stride])

Load a value of type `T` that [`set_struct!`](@ref) has stored in `array`,
using [`bitcast_struct`](@ref) to convert entries of the array into this value.

For multidimensional arrays with values stored along a particular dimension, an
index is used to identify the location of one value, with the dimension
specified as `Val(F)`. The target value's index should be a `CartesianIndex`
that contains its coordinate along every dimension except `F`. When there is no
such dimension, `F` may be replaced with `nothing`.

Arrays that support linear indexing can also be accessed using two integers,
where one corresponds to the start of a value, and another corresponds to the
stride along the `F` axis between consecutive components of the value.

# Examples

```julia-repl
julia> get_struct(Int8[1, 0, 0, 0], Int32)
1

julia> get_struct([2, 0, 1, 0], Tuple{Int32, Int32, Int128})
(2, 0, 1)

julia> get_struct([0 2; 0 0; 0 1; 0 0], Tuple{Int32, Int32, Int128}, 5, Val(1))
(2, 0, 1)

julia> get_struct([0 0 0 0; 2 0 1 0; 0 0 0 0], Tuple{Int32, Int32, Int128}, 2, 3)
(2, 0, 1)
```
"""
@propagate_inbounds function get_struct(
    array::AbstractArray{T},
    ::Type{T},
    index...,
) where {T}
    @boundscheck check_struct_bounds(array, Val(1), index...)
    return unchecked_get_struct(array, T, index...)
end

@propagate_inbounds function get_struct(
    array::AbstractArray{B},
    ::Type{T},
    index...,
) where {B, T}
    @boundscheck check_struct_bounds(array, Val(num_basetypes(B, T)), index...)
    return unchecked_get_struct(array, T, index...)
end

@inline unchecked_get_struct(array::AbstractArray{T}, ::Type{T}, index...) where {T} =
    @inbounds unchecked_getindex(array, struct_index(1, array, index...))
@inline unchecked_get_struct(array::AbstractArray{B}, ::Type{T}, index...) where {B, T} =
    bitcast_struct(T, array, Val(num_basetypes(B, T)), index...)

"""
    view_struct(array, T, [index, Val(F)])

Return a view of the struct data that [`get_struct`](@ref) would load, instead of
the value itself. The value can be accessed with `get_struct(struct_view, T)`,
and it can be updated with `set_struct!(struct_view, new_value)`.
"""
@inline function view_struct(array, ::Type{T}, index...) where {T}
    Nf = num_basetypes(eltype(array), T)
    @boundscheck check_struct_bounds(array, Val(Nf), index...)
    return unchecked_view_struct(array, Val(Nf), index...)
end

@inline unchecked_view_struct(array, ::Type{T}, index...) where {T} =
    unchecked_view_struct(array, Val(num_basetypes(eltype(array), T)), index...)
@inline unchecked_view_struct(array, val_Nf, index...) =
    @inbounds unchecked_stable_view(array, struct_indices(array, val_Nf, index...)...)
@inline unchecked_view_struct(array::Array, ::Val{Nf}, i::Integer, s::Integer) where {Nf} =
    PointView{eltype(array), Nf, typeof(array)}(array, i, s)

# A view of the Nf entries of a value in an array, with a linear index and a stride.
struct PointView{T, Nf, A <: AbstractArray{T}} <: AbstractVector{T}
    parent::A
    offset::Int
    stride::Int
end

Base.IndexStyle(::Type{<:PointView}) = IndexLinear()
Base.parent(view::PointView) = view.parent
Base.size(::PointView{<:Any, Nf}) where {Nf} = (Nf,)

@inline point_index(view::PointView, i::Integer) = view.offset + (i % Int - 1) * view.stride

@inline Base.pointer(view::PointView, i::Integer = 1) =
    pointer(parent(view), point_index(view, i))

Base.@propagate_inbounds function Base.getindex(view::PointView, i::Integer)
    @boundscheck checkbounds(view, i)
    return @inbounds parent(view)[point_index(view, i)]
end
# A value's entries are within its PointView by construction.
@inline function unchecked_getindex(view::PointView, i::Integer)
    BOUNDS_CHECKS_FORCED && return view[i]
    return unchecked_getindex(parent(view), point_index(view, i))
end
Base.@propagate_inbounds function Base.setindex!(view::PointView, value, i::Integer)
    @boundscheck checkbounds(view, i)
    @inbounds parent(view)[point_index(view, i)] = value
    return view
end
@inline function unchecked_setindex!(view::PointView, value, i::Integer)
    BOUNDS_CHECKS_FORCED && return setindex!(view, value, i)
    return unchecked_setindex!(parent(view), value, point_index(view, i))
end
