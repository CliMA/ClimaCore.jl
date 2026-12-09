module Fields

import ClimaComms
import MultiBroadcastFusion as MBF
import ..slab, ..column, ..level
import ..DebugOnly: call_post_op_callback, post_op_callback
import ..DataLayouts: DataLayouts, DataLayout, DataStyle, PointIndex
# `@fused_direct` is unused here, but re-exposed as `Fields.@fused_direct` for users
import ..DataLayouts: FusedMultiBroadcast, @fused_direct
import ..Domains
import ..Topologies
import ..Quadratures
import ..Grids: Grids, ColumnIndex, local_geometry_type
import ..Spaces: Spaces, AbstractSpace, AbstractPointSpace
import ..Spaces: nlevels, ncolumns
import ..Spaces: get_mask, set_mask!
import ..Geometry: Geometry
import ..Utilities: PlusHalf, half, safe_eltype, unsafe_eltype
import ..Utilities: recursive_bottom_eltype, @noconsts, @drop_recursion_limits
import ..Utilities: drop_auto_broadcasters, auto_broadcasted
import ..Utilities: add_auto_broadcasters, is_auto_broadcastable
using UnrolledUtilities
using ClimaComms
import Adapt

import StaticArrays, LinearAlgebra, Statistics

"""
    Field(values::DataLayout, space::AbstractSpace)
    Field(T::Type, space::AbstractSpace)

Field of `values` defined at each point of `space`. The second form allocates an
uninitialized field with element type `T` on `space`.

# Fields

  - `values`: The `DataLayout` holding the field values.
  - `space`: The `AbstractSpace` on which the field is defined; returned by `axes`.
"""
struct Field{V <: DataLayout, S <: AbstractSpace}
    values::V
    space::S
end
@noconsts Field(::Type{T}, space::AbstractSpace) where {T} =
    Field(similar(Spaces.coordinates_data(space), T), space)

# Ensure that every Field on a PointSpace has a zero-dimensional DataLayout.
Field(values::DataLayout, space::AbstractPointSpace) = Field(view(values), space)
Field(values::V, space::S) where {V <: DataLayout{<:Any, 0}, S <: AbstractPointSpace} =
    Field{V, S}(values, space)

local_geometry_type(::Field{V, S}) where {V, S} = local_geometry_type(S)

ClimaComms.context(field::Field) = ClimaComms.context(axes(field))

@noconsts Adapt.adapt_structure(to, field::Field) =
    Field(Adapt.adapt(to, field_values(field)), Adapt.adapt(to, axes(field)))

"""
    PointField{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.PointSpace`](@ref).
"""
const PointField{V, S} =
    Field{V, S} where {V <: DataLayout, S <: Spaces.PointSpace}

# TODO: do we need to make this distinction? what about inside cuda kernels
#       when we replace with a PlaceHolerSpace?
const PointDataField{V, S} =
    Field{V, S} where {V <: DataLayout{<:Any, 0}, S <: Spaces.AbstractSpace}

"""
    SpectralElementField{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.AbstractSpectralElementSpace`](@ref).
"""
const SpectralElementField{V, S} = Field{
    V,
    S,
} where {V <: DataLayout, S <: Spaces.AbstractSpectralElementSpace}
"""
    SpectralElementField1D{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.SpectralElementSpace1D`](@ref).
"""
const SpectralElementField1D{V, S} =
    Field{V, S} where {V <: DataLayout, S <: Spaces.SpectralElementSpace1D}
"""
    SpectralElementField2D{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.SpectralElementSpace2D`](@ref).
"""
const SpectralElementField2D{V, S} =
    Field{V, S} where {V <: DataLayout, S <: Spaces.SpectralElementSpace2D}

"""
    FiniteDifferenceField{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.FiniteDifferenceSpace`](@ref).
"""
const FiniteDifferenceField{V, S} =
    Field{V, S} where {V <: DataLayout, S <: Spaces.FiniteDifferenceSpace}
"""
    FaceFiniteDifferenceField{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.FaceFiniteDifferenceSpace`](@ref).
"""
const FaceFiniteDifferenceField{V, S} =
    Field{V, S} where {V <: DataLayout, S <: Spaces.FaceFiniteDifferenceSpace}
"""
    CenterFiniteDifferenceField{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.CenterFiniteDifferenceSpace`](@ref).
"""
const CenterFiniteDifferenceField{V, S} = Field{
    V,
    S,
} where {V <: DataLayout, S <: Spaces.CenterFiniteDifferenceSpace}

# Backwards-compatibility alias for the pre-rewrite ColumnField, which was a
# Field with DataLayouts.DataColumn values. Single-column fields are now
# identified by their space (a FiniteDifferenceSpace, which may wrap a
# ColumnGrid returned by `column(::ExtrudedFiniteDifferenceSpace, ...)`), so
# the old ColumnField is the same set of fields as FiniteDifferenceField.
const ColumnField = FiniteDifferenceField

"""
    ExtrudedFiniteDifferenceField{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.ExtrudedFiniteDifferenceSpace`](@ref).
"""
const ExtrudedFiniteDifferenceField{V, S} = Field{
    V,
    S,
} where {V <: DataLayout, S <: Spaces.ExtrudedFiniteDifferenceSpace}
"""
    ExtrudedFiniteDifferenceField2D{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.ExtrudedFiniteDifferenceSpace2D`](@ref).
"""
const ExtrudedFiniteDifferenceField2D{V, S} = Field{
    V,
    S,
} where {V <: DataLayout, S <: Spaces.ExtrudedFiniteDifferenceSpace2D}
"""
    ExtrudedFiniteDifferenceField3D{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.ExtrudedFiniteDifferenceSpace3D`](@ref).
"""
const ExtrudedFiniteDifferenceField3D{V, S} = Field{
    V,
    S,
} where {V <: DataLayout, S <: Spaces.ExtrudedFiniteDifferenceSpace3D}
"""
    FaceExtrudedFiniteDifferenceField{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.FaceExtrudedFiniteDifferenceSpace`](@ref).
"""
const FaceExtrudedFiniteDifferenceField{V, S} = Field{
    V,
    S,
} where {V <: DataLayout, S <: Spaces.FaceExtrudedFiniteDifferenceSpace}
"""
    CenterExtrudedFiniteDifferenceField{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.CenterExtrudedFiniteDifferenceSpace`](@ref).
"""
const CenterExtrudedFiniteDifferenceField{V, S} = Field{
    V,
    S,
} where {V <: DataLayout, S <: Spaces.CenterExtrudedFiniteDifferenceSpace}

"""
    MultiColumnFiniteDifferenceField{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.MultiColumnFiniteDifferenceSpace`](@ref).
"""
const MultiColumnFiniteDifferenceField{V, S} = Field{
    V,
    S,
} where {V <: DataLayout, S <: Spaces.MultiColumnFiniteDifferenceSpace}
"""
    FaceMultiColumnFiniteDifferenceField{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.FaceMultiColumnFiniteDifferenceSpace`](@ref).
"""
const FaceMultiColumnFiniteDifferenceField{V, S} = Field{
    V,
    S,
} where {V <: DataLayout, S <: Spaces.FaceMultiColumnFiniteDifferenceSpace}
"""
    CenterMultiColumnFiniteDifferenceField{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.CenterMultiColumnFiniteDifferenceSpace`](@ref).
"""
const CenterMultiColumnFiniteDifferenceField{V, S} = Field{
    V,
    S,
} where {
    V <: DataLayout,
    S <: Spaces.CenterMultiColumnFiniteDifferenceSpace,
}

"""
    ExtrudedSpectralElementField2D{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.ExtrudedSpectralElementSpace2D`](@ref).
"""
const ExtrudedSpectralElementField2D{V, S} = Field{
    V,
    S,
} where {V <: DataLayout, S <: Spaces.ExtrudedSpectralElementSpace2D}
"""
    RectilinearSpectralElementField2D{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.RectilinearSpectralElementSpace2D`](@ref).
"""
const RectilinearSpectralElementField2D{V, S} = Field{
    V,
    S,
} where {V <: DataLayout, S <: Spaces.RectilinearSpectralElementSpace2D}
"""
    ExtrudedRectilinearSpectralElementField3D{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.ExtrudedRectilinearSpectralElementSpace3D`](@ref).
"""
const ExtrudedRectilinearSpectralElementField3D{V, S} = Field{
    V,
    S,
} where {
    V <: DataLayout,
    S <: Spaces.ExtrudedRectilinearSpectralElementSpace3D,
}
"""
    CubedSphereSpectralElementField2D{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.CubedSphereSpectralElementSpace2D`](@ref).
"""
const CubedSphereSpectralElementField2D{V, S} = Field{
    V,
    S,
} where {V <: DataLayout, S <: Spaces.CubedSphereSpectralElementSpace2D}
"""
    ExtrudedCubedSphereSpectralElementField3D{V, S}

A [`Fields.Field`](@ref) on a [`Spaces.ExtrudedCubedSphereSpectralElementSpace3D`](@ref).
"""
const ExtrudedCubedSphereSpectralElementField3D{V, S} = Field{
    V,
    S,
} where {
    V <: DataLayout,
    S <: Spaces.ExtrudedCubedSphereSpectralElementSpace3D,
}

Base.propertynames(field::Field) = propertynames(getfield(field, :values))
Base.ndims(::Type{Field{V, S}}) where {V, S} = Base.ndims(V)

"""
    Fields.field_values(field::Field)

The `DataLayouts.DataLayout` holding the values of `field`, without the space.
For a broadcasted expression over fields, return the corresponding broadcasted
expression over their `DataLayout`s.
"""
@inline field_values(field::Field) = getfield(field, :values)

field_values(x::Number) = x
field_values(t::Tuple) = map(field_values, t)
field_values(nt::NamedTuple) = NamedTuple{keys(nt)}(field_values(values(nt)))

@inline Base.axes(field::Field) = getfield(field, :space)

"""
    parent(field::Field)

The array that stores the values of `field`, in the memory order of its
`DataLayouts.DataLayout` (see [`Fields.field_values`](@ref)).
"""
Base.parent(field::Field) = parent(field_values(field))

# Define device and device array type
ClimaComms.device(field::Field) = ClimaComms.device(axes(field))
ClimaComms.array_type(field::Field) =
    ClimaComms.array_type(ClimaComms.device(field))

@inline Base.dotgetproperty(field::Field, prop) = Base.getproperty(field, prop)
@inline Base.getproperty(field::Field, i::Integer) =
    Field(getproperty(field_values(field), i), axes(field))
@inline Base.getproperty(field::Field, name::Symbol) =
    Field(getproperty(field_values(field), name), axes(field))

"""
    Fields.component(field::Field, i::Integer)

Return the `i`th scalar component of `field`, whose element type must be a
`Geometry.Tensor` (a vector or higher-order tensor), as a [`Fields.Field`](@ref) on
the same space that shares memory with `field`. Components are numbered in the
column-major order of the tensor components, so for a vector `i` is the index of
the basis vector, and for a 2-tensor `i` runs down the columns of the matrix.
Equivalent to the property chain `field.components.data.:(i)`.

# Example

```julia
u₁ = Fields.component(uₕ, 1)  # first covariant component of a Covariant12Vector field
```
"""
@inline component(field::Field, i::Integer) =
    eltype(field) <: Geometry.Tensor ? getproperty(field.components.data, i) :
    throw(ArgumentError("Expected Field with Tensor elements, got $(eltype(field))"))

Base.eltype(::Type{<:Field{V}}) where {V} = eltype(V)
Base.IndexStyle(::Type{<:Field{V}}) where {V} = IndexStyle(V)

# Scalar reductions and views on the values of a `Field`. Generic and
# downstream code (NaN checks, plotting) relies on these. `any` reduces over
# the backing array rather than the `DataLayout` so that predicates on numbers
# (`isnan`, `isinf`) work on struct-valued fields, whose entries the predicate
# could not accept; `vec` iterates the `DataLayout`, so its eltype is the
# field's.
Base.any(f, field::Field) = any(f, parent(field))
Base.similar(field::F, ::Type{F}) where {F <: Field} = similar(field)
Base.vec(field::Field) = vec(field_values(field))

DataLayouts.DataScope(field::Field) = DataLayouts.DataScope(field_values(field))
@noconsts DataLayouts.reassign(field::Field, scope) =
    Field(DataLayouts.reassign(field_values(field), scope), axes(field))

Topologies.nlocalelems(field::Field) = Topologies.nlocalelems(axes(field))

Base.@propagate_inbounds Base.setindex!(field::Field, val, indices::PointIndex...) =
    setindex!(field, val, CartesianIndex(indices...))
Base.@propagate_inbounds Base.getindex(field::Field, indices::PointIndex...) =
    getindex(field, CartesianIndex(indices...))
Base.@propagate_inbounds Base.view(field::Field, indices::PointIndex...) =
    view(field, CartesianIndex(indices...))

Base.@propagate_inbounds Base.setindex!(field::Field, val, index::PointIndex) =
    setindex!(field_values(field), val, index)
Base.@propagate_inbounds Base.getindex(field::Field, index::PointIndex) =
    getindex(field_values(field), index)
# The same at an index that is valid by construction (see DataLayouts.slice_arg).
@inline DataLayouts.unchecked_getindex(field::Field, index::PointIndex) =
    DataLayouts.unchecked_getindex(field_values(field), index)
Base.@propagate_inbounds Base.view(field::Field, index::PointIndex) =
    Field(view(field_values(field), index), view(axes(field), index))
Base.@propagate_inbounds DataLayouts.unchecked_view(field::Field, index::PointIndex) =
    Field(
        DataLayouts.unchecked_view(field_values(field), index),
        DataLayouts.unchecked_view(axes(field), index),
    )

Base.getindex(field::Field, ::Colon) = field
Base.view(field::Field, ::Colon) = field

Base.@propagate_inbounds @noconsts level(field::Field, v) = Field(
    level(field_values(field), Spaces.integer_level_index(axes(field), v)),
    level(axes(field), v),
)

Base.@propagate_inbounds slab(field::Field, h) =
    Field(slab(field_values(field), h), slab(axes(field), h))
Base.@propagate_inbounds slab(field::Field, v, h) = Field(
    slab(field_values(field), Spaces.integer_level_index(axes(field), v), h),
    slab(axes(field), v, h),
)

Base.@propagate_inbounds column(field::Field, indices...) =
    Field(column(field_values(field), indices...), column(axes(field), indices...))

Base.@propagate_inbounds DataLayouts.slice_arg(::typeof(level), field::Field, v) = Field(
    DataLayouts.slice_arg(
        level,
        field_values(field),
        Spaces.integer_level_index(axes(field), v),
    ),
    level(axes(field), v),
)
Base.@propagate_inbounds DataLayouts.slice_arg(::typeof(slab), field::Field, v, h) = Field(
    DataLayouts.slice_arg(
        slab,
        field_values(field),
        Spaces.integer_level_index(axes(field), v),
        h,
    ),
    slab(axes(field), v, h),
)
Base.@propagate_inbounds DataLayouts.slice_arg(::typeof(column), field::Field, indices...) =
    Field(
        DataLayouts.slice_arg(column, field_values(field), indices...),
        DataLayouts.slice_arg(column, axes(field), indices...),
    )

# nice printing
# follow x-array like printing?
# repl: #https://earth-env-data-science.github.io/lectures/xarray/xarray.html
# html: https://unidata.github.io/MetPy/latest/tutorials/xarray_tutorial.html
function Base.show(io::IO, field::Field)
    print(io, eltype(field), "-valued Field:")
    _show_compact_field(io, field, "  ", true)
    # print(io, "\non ", axes(field)) # TODO: write a better space print
end
function _show_compact_field(io, field, prefix, isfirst = false)
    #print(io, prefix1)
    if eltype(field) <: Number
        if isfirst
            print(io, "\n", prefix)
        end
        print(
            IOContext(io, :compact => true, :limit => true),
            vec(parent(field)),
        )
    else
        names = propertynames(field)
        for name in names
            subfield = getproperty(field, name)
            if sizeof(eltype(subfield)) == 0
                continue
            end
            print(io, "\n", prefix)
            print(io, name, ": ")
            _show_compact_field(io, getproperty(field, name), prefix * "  ")
        end
    end
end


# https://github.com/gridap/Gridap.jl/blob/master/src/Fields/DiffOperators.jl#L5
# https://github.com/gridap/Gridap.jl/blob/master/src/Fields/FieldsInterfaces.jl#L70


@noconsts Base.similar(field::Field) = Field(similar(field_values(field)), axes(field))
@noconsts Base.similar(field::Field, ::Type{T}) where {T} =
    Field(similar(field_values(field), T), axes(field))

# fields on different spaces
function Base.similar(field::Field, space_to::AbstractSpace)
    similar(field, space_to, eltype(field))
end
function Base.similar(
    field::Field,
    space_to::AbstractSpace,
    ::Type{Eltype},
) where {Eltype}
    # The result is allocated in the scope of field (e.g., a column of a loop).
    scope = DataLayouts.DataScope(field)
    data = DataLayouts.reassign(Spaces.coordinates_data(space_to), scope)
    Field(similar(data, Eltype), space_to)
end

Base.copy(field::Field) = Field(copy(field_values(field)), axes(field))

Base.deepcopy_internal(field::Field, stackdict::IdDict) =
    Field(Base.deepcopy_internal(field_values(field), stackdict), axes(field))

@noconsts function Base.copyto!(
    dest::Field,
    src::Field,
    mask::DataLayouts.DataMask = get_mask(axes(dest)),
)
    @assert axes(dest) == axes(src)
    copyto!(field_values(dest), field_values(src), mask)
    return dest
end

"""
    fill!(field::Field, value; mask = get_mask(axes(field)))

Fill `field` with `value` and return `field`. By default `mask` is the mask of the
space of `field`; `fill!` writes only where the mask is active.
"""
@inline @noconsts function Base.fill!(field::Field, value; mask = get_mask(axes(field)))
    fill!(field_values(field), value; mask)
    return field
end
"""
    fill(value, space::AbstractSpace)

Create a new `Field` on `space` and fill it with `value`.
"""
Base.fill(value::FT, space::AbstractSpace) where {FT} = fill!(Field(FT, space), value)

"""
    zeros(space::AbstractSpace)
    zeros(FT::Type, space::AbstractSpace)

Create a new field on `space` that is zero everywhere, with element type `FT`
(default: the float type of `space`). Unlike `fill`, this also zeroes data at
masked-out points, so that the field contains no uninitialized values.
"""
@noconsts function Base.zeros(::Type{FT}, space::AbstractSpace) where {FT}
    field = Field(FT, space)
    fill!(parent(field), zero(eltype(parent(field))))
    return field
end
Base.zeros(space::AbstractSpace) = zeros(Spaces.undertype(space), space)

"""
    ones(space::AbstractSpace)
    ones(FT::Type, space::AbstractSpace)

Create a new field on `space` that is one everywhere, with element type `FT`
(default: the float type of `space`). Masked-out points are set as well.
"""
function Base.ones(::Type{FT}, space::AbstractSpace) where {FT}
    field = Field(FT, space)
    fill!(parent(field), one(eltype(parent(field))))
    return field
end
Base.ones(space::AbstractSpace) = ones(Spaces.undertype(space), space)

function Base.zero(field::Field)
    zfield = similar(field)
    fill!(parent(zfield), zero(eltype(parent(zfield))))
    return zfield
end


"""
    coordinate_field(space::AbstractSpace)
    coordinate_field(field::Field)

Return the coordinates of `space` (or of the space of `field`) as a `Field`. The
result shares the coordinate data of the space; no copy is made.
"""
coordinate_field(space::AbstractSpace) =
    Field(Spaces.coordinates_data(space), space)
coordinate_field(field::Field) = coordinate_field(axes(field))

"""
    local_geometry_field(space::AbstractSpace)
    local_geometry_field(field::Field)

Return the `LocalGeometry` of `space` (or of the space of `field`) as a `Field`. The
result shares the local geometry data of the space; no copy is made.
"""
local_geometry_field(space::AbstractSpace) =
    Field(Spaces.local_geometry_data(space), space)
local_geometry_field(field::Field) = local_geometry_field(axes(field))

local_geometry_field(bc::Base.Broadcast.Broadcasted) =
    local_geometry_field(axes(bc))

"""
    Δz_field(field::Field)
    Δz_field(space::AbstractSpace)

Return a `Field` on `space` (or on the space of `field`) containing the vertical
extent `Δz` of each cell [m]. The result shares the geometry data of the space.
"""
Δz_field(field::Field) = Δz_field(axes(field))
Δz_field(space::AbstractSpace) = Field(Spaces.Δz_data(space), space)

include("broadcast.jl")
include("mapreduce.jl")
include("fieldvector.jl")
include("field_iterator.jl")
include("indices.jl")

function interpcoord(elemrange, x::Real)
    n = length(elemrange) - 1
    z = x == elemrange[end] ? n : searchsortedlast(elemrange, x) # element index
    @assert 1 <= z <= n
    lo = elemrange[z]
    hi = elemrange[z + 1]
    # Find ξ ∈ [-1,1] such that
    # x = (1-ξ)/2 * lo + (1+ξ)/2 * hi
    #   = (lo + hi) / 2 + ξ * (hi - lo) / 2
    ξ = (2x - (lo + hi)) / (hi - lo)
    return z, ξ
end

"""
    Spaces.weighted_dss!(f::Field, dss_buffer = Spaces.create_dss_buffer(field))

Apply weighted direct stiffness summation (DSS) to `f` in place and return `f`.
`dss_buffer` holds the buffers for communication in a distributed setting; see
[`Spaces.create_dss_buffer`](@ref). On a discontinuous (DG) space this is a no-op.

This is a projection operation from the piecewise polynomial space
``V_0`` to the continuous space ``V_1 = V_0 \\cap C_0``, defined as the field ``\\theta \\in V_1``
such that for all ``\\phi \\in V_1``

```math
\\int_\\Omega \\phi \\theta \\,d\\Omega = \\int_\\Omega \\phi f \\,d\\Omega
```

In matrix form, we define ``\\bar \\theta`` to be the unique global node
representation, and ``Q`` to be the "scatter" operator which maps to the
redundant node representation ``\\theta``

```math
\\theta = Q \\bar \\theta
```

Then the problem can be written as

```math
(Q \\bar\\phi)^\\top W J Q \\bar\\theta = (Q \\bar\\phi)^\\top W J f
```

which reduces to

```math
\\theta = Q \\bar\\theta = Q (Q^\\top W J Q)^{-1} Q^\\top W J f
```
"""
function Spaces.weighted_dss!(
    field::Field,
    dss_buffer = Spaces.create_dss_buffer(field),
)
    Spaces.weighted_dss!(field_values(field), axes(field), dss_buffer)
    return field
end
Spaces.weighted_dss_start!(field::Field, dss_buffer) =
    Spaces.weighted_dss_start!(field_values(field), axes(field), dss_buffer)

Spaces.weighted_dss_internal!(field::Field, dss_buffer) =
    Spaces.weighted_dss_internal!(field_values(field), axes(field), dss_buffer)

Spaces.weighted_dss_ghost!(field::Field, dss_buffer) =
    Spaces.weighted_dss_ghost!(field_values(field), axes(field), dss_buffer)

"""
    Spaces.weighted_dss!(field1 => dss_buffer1, field2 => dss_buffer2, ...)
    Spaces.weighted_dss!((field1, field2, ...) => multi_dss_buffer, ...)

Call [`Spaces.weighted_dss!`](@ref) on multiple fields at once, overlapping the
communication of all fields with computation. Returns `nothing`.

Each pair is either a field and its buffer from [`Spaces.create_dss_buffer`](@ref),
or a tuple of fields and a buffer created for them with
`Spaces.create_dss_buffer(field1, field2, ...)`. The fields in such a tuple share
one exchange, which sends one message per neighboring process instead of one per
field. All send buffers are filled before the communication starts, so the device
is synchronized once before the sends (by `ClimaComms.start`). Each buffer, and
each `MultiDSSBuffer`, may appear only once; passing the buffers of one
`MultiDSSBuffer` as separate pairs is an error, since they share one exchange.
"""
function Spaces.weighted_dss!(pair1::Pair, pairs::Pair...)
    dss_pairs = (pair1, pairs...)
    dss_pairs_start!(dss_pairs)
    dss_pairs_internal!(dss_pairs)
    dss_pairs_ghost!(dss_pairs)
    return nothing
end

"""
    Spaces.weighted_dss_start!((field1, field2, ...), multi_dss_buffer)
    Spaces.weighted_dss_internal!((field1, field2, ...), multi_dss_buffer)
    Spaces.weighted_dss_ghost!((field1, field2, ...), multi_dss_buffer)

The phases of [`Spaces.weighted_dss!`](@ref) for fields that share a
[`Topologies.MultiDSSBuffer`](@ref), created with
`Spaces.create_dss_buffer(field1, field2, ...)`.
"""
Spaces.weighted_dss_start!(fields::Tuple, dss_buffer::Topologies.MultiDSSBuffer) =
    dss_pairs_start!((fields => dss_buffer,))
Spaces.weighted_dss_internal!(fields::Tuple, dss_buffer::Topologies.MultiDSSBuffer) =
    dss_pairs_internal!((fields => dss_buffer,))
Spaces.weighted_dss_ghost!(fields::Tuple, dss_buffer::Topologies.MultiDSSBuffer) =
    dss_pairs_ghost!((fields => dss_buffer,))

# The fields of a DSS pair with their buffers, and the graph context of the pair.
dss_items((field, dss_buffer)::Pair{<:Field}) =
    (check_dss_buffer_eltype(field, dss_buffer),)
function dss_items((fields, dss_buffer)::Pair{<:Tuple, <:Topologies.MultiDSSBuffer})
    length(fields) == length(dss_buffer.buffers) || throw(
        ArgumentError("the DSS buffer was created for $(length(dss_buffer.buffers)) \
                       fields, but $(length(fields)) fields were passed"),
    )
    return map(check_dss_buffer_eltype, fields, dss_buffer.buffers)
end
check_dss_buffer_eltype(field, dss_buffer) = (field, dss_buffer)
function check_dss_buffer_eltype(field, dss_buffer::Topologies.DSSBuffer{T}) where {T}
    eltype(field) == T || throw(
        ArgumentError("a DSS buffer for values of type $T was passed with a field \
                       of $(eltype(field))"),
    )
    return (field, dss_buffer)
end
dss_graph_context((_, dss_buffer)::Pair{<:Field}) =
    dss_buffer isa Topologies.DSSBuffer ? dss_buffer.graph_context : nothing
dss_graph_context((_, dss_buffer)::Pair{<:Tuple, <:Topologies.MultiDSSBuffer}) =
    dss_buffer.graph_context

function dss_pairs_start!(dss_pairs::Tuple)
    items = unrolled_flatmap(dss_items, dss_pairs)
    graph_contexts = unrolled_filter(
        context ->
            !isnothing(context) && !(context isa ClimaComms.SingletonGraphContext),
        unrolled_map(dss_graph_context, dss_pairs),
    )
    # A context that is started twice before it finishes is erroneous in MPI.
    unrolled_allunique(graph_contexts) || throw(
        ArgumentError("DSS buffers that share an exchange, such as the buffers of \
                       one MultiDSSBuffer, were passed in separate pairs"),
    )
    unrolled_foreach(items) do (field, dss_buffer)
        Spaces.weighted_dss_prepare!(field_values(field), axes(field), dss_buffer)
    end
    # ClimaComms.start synchronizes the device before posting the sends, so the
    # first call waits for all send buffers.
    unrolled_foreach(dss_pairs) do pair
        graph_context = dss_graph_context(pair)
        isnothing(graph_context) || ClimaComms.start(graph_context)
    end
    return nothing
end

function dss_pairs_internal!(dss_pairs::Tuple)
    unrolled_foreach(unrolled_flatmap(dss_items, dss_pairs)) do (field, dss_buffer)
        Spaces.weighted_dss_internal!(field, dss_buffer)
    end
    return nothing
end

function dss_pairs_ghost!(dss_pairs::Tuple)
    unrolled_foreach(dss_pairs) do pair
        graph_context = dss_graph_context(pair)
        isnothing(graph_context) || ClimaComms.finish(graph_context)
    end
    unrolled_foreach(unrolled_flatmap(dss_items, dss_pairs)) do (field, dss_buffer)
        Spaces.weighted_dss_unpack!(field_values(field), axes(field), dss_buffer)
    end
    return nothing
end

"""
    Spaces.create_dss_buffer(field::Field)

Create a DSS buffer for communicating the neighbor information of `field`, or
`nothing` if `field` needs no buffer.
"""
Spaces.create_dss_buffer(field::Field) =
    Spaces.create_dss_buffer(field_values(field), axes(field))

"""
    Spaces.create_dss_buffer(field1::Field, field2::Field, fields::Field...)

Create a [`Topologies.MultiDSSBuffer`](@ref) for the DSS of several fields with one
exchange, which sends one message per neighboring process for all fields. Use it
with `Spaces.weighted_dss!((field1, field2, ...) => buffer)`. The fields must be on
spaces with the same horizontal topology, or at least the same neighboring
processes, and share their floating-point type.
"""
function Spaces.create_dss_buffer(field1::Field, field2::Field, fields::Field...)
    all_fields = (field1, field2, fields...)
    return Spaces.create_dss_buffer(map(field_values, all_fields), map(axes, all_fields))
end

"""
    set!(f::Function, field::Field, args = ())

Populate `field` with the values of `f`, which is called as
`f(::LocalGeometry, args...)` at every point. Returns `nothing`.

# Examples

```julia
using ClimaCore.Fields
using ClimaCore.CommonSpaces
ᶜspace = ExtrudedCubedSphereSpace(Float64;
    z_elem = 10,
    z_min = 0,
    z_max = 1,
    radius = 10,
    h_elem = 10,
    n_quad_points = 4,
    staggering = CellCenter(),
)
x = Fields.Field(Float64, ᶜspace)
Fields.set!(x) do lg
    sin(lg.coordinates.z)
end
```
"""
function set!(f::Function, field::Field, args = ())
    space = axes(field)
    local_geometry = local_geometry_field(space)
    field .= f.(local_geometry, args...)
    return nothing
end

if VERSION < v"1.10"
    #=
    This function can be used to truncate the printing
    of ClimaCore `Field` types, which can get rather
    long.

    # Example
    ```
    import ClimaCore
    ClimaCore.truncate_printing_field_types() = true
    ```
    =#
    truncate_printing_field_types() = false

    function Base.show(io::IO, ::Type{T}) where {T <: Field}
        if truncate_printing_field_types()
            print(io, truncated_field_type_string(T))
        else
            invoke(show, Tuple{IO, Type}, io, T)
        end
    end

    # Defined for testing
    function truncated_field_type_string(::Type{T}) where {T <: Field}
        values_type(::Type{T}) where {V, T <: Field{V}} = V

        _apply!(f, ::T, match_list) where {T} = nothing # sometimes we need this...
        function _apply!(f, ::Type{T}, match_list) where {T}
            if f(T)
                push!(match_list, T)
            end
            for p in T.parameters
                _apply!(f, p, match_list)
            end
        end
        #     apply(::T) where {T <: Any}
        # Recursively traverse type `T` and apply
        # `f` to the types (and type parameters).
        # Returns a list of matches where `f(T)` is true.
        apply(f, ::T) where {T} = apply(f, T)
        function apply(f, ::Type{T}) where {T}
            match_list = []
            _apply!(f, T, match_list)
            return match_list
        end

        # We can't guarantee that printing for all
        # field types will succeed, so fallback to
        # printing `Field{...}` if this fails.
        try
            V = values_type(T)
            nts = apply(x -> x <: NamedTuple, eltype(V))
            syms = unique(map(nt -> fieldnames(nt), nts))
            s = join(syms, ",")
            return "Field{$s} (trunc disp)"
        catch
            @warn "Could not print field. Please open a an issue with the runscript."
            return "Field{...} (trunc disp)"
        end
    end
end


"""
    array2field(array, space)

Wrap `array` in a `Field` defined over `space`, without copying. The element type
of the resulting `Field` is the element type of `array`. Used to get and set values
of external models that store their state in plain arrays, e.g. an `RRTMGPModel`:

```julia
array2field(center_temperature, center_space) .= center_temperature_field
face_flux_field .= array2field(model.face_flux, face_space)
```
"""
@noconsts function array2field(array, space)
    data = Spaces.local_geometry_data(space)
    array_size = DataLayouts.add_f_dim(size(data), 1, Val(DataLayouts.f_dim(data)))
    parent_array = reshape(array, array_size)
    return Field(DataLayouts.rebuild(data, parent_array, eltype(array)), space)
end

"""
    field2array(field)

Return a view of the underlying array of `field`. Used to get and set values of
external models that store their state in plain arrays, e.g. an `RRTMGPModel`:

```julia
center_temperature .= field2array(center_temperature_field)
field2array(face_flux_field) .= face_flux
```

The dimensions of the resulting array are
`(number of vertical nodes, number of horizontal nodes)`, with the first dimension
dropped for fields on horizontal spaces. Only fields of scalars are supported: the
element type of `field` must be the element type of its parent array.
"""
@noconsts function field2array(field::Field)
    if sizeof(eltype(field)) != sizeof(eltype(parent(field)))
        f_axis_size = sizeof(eltype(field)) ÷ sizeof(eltype(parent(field)))
        error("unable to use field2array because each Field element is \
               represented by $f_axis_size array elements (must be 1)")
    end
    Spaces.has_vertical(axes(field)) || return vec(parent(field))
    return reshape(parent(field), nlevels(axes(field)), :)
end

set_mask!(space::Spaces.AbstractSpace, field::Field) =
    set_mask!(Spaces.horizontal_space(space), field_values(field))

end # module
