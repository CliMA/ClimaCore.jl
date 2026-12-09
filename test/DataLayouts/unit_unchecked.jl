# Unchecked point access (DataLayouts/indexing.jl) guards:
#  - at valid indices the unchecked accessors return what the checked ones return, for
#    linear and Cartesian indices of layouts, slices, lazy layouts and single points;
#  - the checked accessors keep their bounds errors;
#  - under --check-bounds=yes, the unchecked accessors and their call sites throw at an index
#    that is wrong but inside the parent array; otherwise they read the neighbouring entry.
using Test
import StaticArrays
import ClimaCore: CommonSpaces, Fields, Grids, Operators, Spaces
import ClimaCore.DataLayouts
import ClimaCore.DataLayouts: DataF, VIJFH, slab, column, level
import ClimaCore.DataLayouts: unchecked_getindex, unchecked_setindex!, unchecked_view
import ClimaCore.Utilities

value(::Type{T}, n) where {T <: Number} = T(n)
value(::Type{T}, n) where {T <: Tuple} =
    ntuple(i -> value(fieldtype(T, i), n + i), fieldcount(T))
value(::Type{NamedTuple{names, T}}, n) where {names, T} =
    NamedTuple{names, T}(value(T, n))

@testset "unchecked point access [$T]" for (T, B) in (
    (Float32, Float32),
    (Float64, Float64),
    (Tuple{Int64, Float64}, Float64),
    (@NamedTuple{a::Float32, b::NTuple{2, Float32}}, Float32),
)
    (Nv, Nij, Nh) = (4, 3, 5)
    data = VIJFH{T, Nv, Nij, Nij, nothing}(Array{B}, Nh)
    parent(data) .= reshape(1:length(parent(data)), size(parent(data)))
    layouts =
        (data, column(data, 2, 1, 3), level(data, 2), slab(data, 2, 4), slab(data, 1, 1))
    for layout in layouts, indices in (eachindex(layout), CartesianIndices(size(layout)))
        for index in indices
            @test unchecked_getindex(layout, index) === layout[index]
            @test Base.Broadcast._broadcast_getindex(layout, index) === layout[index]
            point = unchecked_view(layout, index)
            @test typeof(point) === typeof(view(layout, index))
            @test point[] === layout[index]
            bc = Base.Broadcast.broadcasted(tuple, layout, layout)
            @test Base.Broadcast._broadcast_getindex(
                unchecked_view(bc, index),
                CartesianIndex(),
            ) === Base.Broadcast._broadcast_getindex(view(bc, index), CartesianIndex())
        end
        index = last(indices)
        old = layout[index]
        unchecked_setindex!(layout, value(T, 7), index)
        @test layout[index] === value(T, 7)
        unchecked_view(layout, index)[] = old
        @test layout[index] === old
    end

    # Field views of a layout hold the fields of its values.
    if T <: NamedTuple
        @test all(index -> data.a[index] === data[index].a, eachindex(data))
        @test all(index -> data.b[index] === data[index].b, eachindex(data))
    end

    # The checked accessors still check.
    @test_throws BoundsError data[length(data) + 1]
    @test_throws BoundsError data[CartesianIndex(Nv + 1, 1, 1, 1)]
    @test_throws BoundsError view(data, length(data) + 1)
    @test_throws BoundsError (data[CartesianIndex(1, 1, 1, Nh + 1)] = value(T, 1))
    col = column(data, 1, 1, 1)
    @test_throws BoundsError col[Nv + 1]
    @test_throws BoundsError col[0]

    # The value of a DataF needs no index.
    df = DataF{T}(Array{B})
    df[] = value(T, 3)
    @test df[] === value(T, 3)
    @test unchecked_getindex(df, CartesianIndex()) === value(T, 3)
    @test unchecked_view(df, CartesianIndex()) === df
    @test_throws BoundsError df[2]
end

@testset "unchecked index subsets and views" begin
    for range in (Base.OneTo(10), 3:12),
        sub in (
            DataLayouts.StridedRange(2, 3, 10),
            DataLayouts.StridedRange(UInt32(1), UInt32(4), UInt32(9)),
        )

        @test DataLayouts.unchecked_index_subset(range, sub) == range[sub]
    end
    @test_throws BoundsError Base.OneTo(10)[DataLayouts.StridedRange(2, 3, 13)]

    array = collect(reshape(1.0:60.0, 3, 4, 5))
    for indices in ((4:6,), (2:3, :, 1:1), (:, :, :))
        @test Utilities.unchecked_stable_view(array, indices...) ==
              Utilities.stable_view(array, indices...)
        @test typeof(Utilities.unchecked_stable_view(array, indices...)) ===
              typeof(Utilities.stable_view(array, indices...))
    end
    @test_throws BoundsError Utilities.stable_view(array, 4:61)
end

function test_wrong_index(f, neighbour)
    if DataLayouts.BOUNDS_CHECKS_FORCED
        @test_throws BoundsError f()
    else
        @test isequal(f(), neighbour)
    end
end

@testset "unchecked point access at wrong indices" begin
    @test DataLayouts.BOUNDS_CHECKS_FORCED == (Base.JLOptions().check_bounds == 1)
    T = Tuple{Int64, Float64}
    (Nv, Nij, Nh) = (4, 3, 5)
    function new_data()
        data = VIJFH{T, Nv, Nij, Nij, nothing}(Array{Float64}, Nh)
        parent(data) .= reshape(1:length(parent(data)), size(parent(data)))
        return data
    end
    data = new_data()
    next_column = data[CartesianIndex(1, 2, 1, 1)]

    # Levels past the end of a column, and a column past the end of a level.
    col = column(data, 1, 1, 1)
    test_wrong_index(
        () -> unchecked_getindex(data, CartesianIndex(Nv + 1, 1, 1, 1)),
        next_column,
    )
    test_wrong_index(
        () -> unchecked_view(data, CartesianIndex(Nv + 1, 1, 1, 1))[],
        next_column,
    )
    test_wrong_index(() -> unchecked_getindex(col, Nv + 1), next_column)
    test_wrong_index(() -> unchecked_view(col, Nv + 1)[], next_column)
    test_wrong_index((-1, -1.0)) do
        copy = new_data()
        unchecked_setindex!(column(copy, 1, 1, 1), (-1, -1.0), Nv + 1)
        copy[CartesianIndex(1, 2, 1, 1)]
    end
    test_wrong_index(
        () -> DataLayouts.slice_arg(column, level(data, 1), Nij + 1, 1, 1)[],
        data[CartesianIndex(1, 1, 2, 1)],
    )

    # A second point of a single point.
    df = DataF{T}(Array{Float64})
    df[] = (3, 3.0)
    test_wrong_index(() -> unchecked_getindex(df, 2), (3, 3.0))
    test_wrong_index(() -> unchecked_view(df, 2)[], (3, 3.0))
    test_wrong_index(() -> (unchecked_setindex!(df, (4, 4.0), 2); df[]), (4, 4.0))

    # Lazy layouts and fused broadcasts.
    values2 = getproperty(col, 2)
    bc = Base.Broadcast.broadcasted(+, values2, values2)
    test_wrong_index(() -> unchecked_view(bc, CartesianIndex()), bc)
    test_wrong_index(
        () -> Base.Broadcast._broadcast_getindex(
            unchecked_view(bc, Nv + 1),
            CartesianIndex(),
        ),
        2 * next_column[2],
    )
    fused = DataLayouts.FusedMultiBroadcast((
        getproperty(column(new_data(), 1, 1, 1), 2) => bc,
    ))
    test_wrong_index(() -> unchecked_view(fused, CartesianIndex()), fused)
    test_wrong_index(
        () -> unchecked_view(fused, Nv + 1) isa DataLayouts.FusedMultiBroadcast,
        true,
    )

    # Entries past the value of a point view.
    point_view = parent(view(data, CartesianIndex(1, 1, 1, 1)))
    @test point_view isa DataLayouts.PointView
    test_wrong_index(() -> unchecked_getindex(point_view, 3), parent(data)[1, 1, 1, 1, 2])
    test_wrong_index(-1.0) do
        copy = new_data()
        unchecked_setindex!(parent(view(copy, CartesianIndex(1, 1, 1, 1))), -1.0, 3)
        parent(copy)[1, 1, 1, 1, 2]
    end
    storage = StaticArrays.MVector{10, Float32}(1:10)
    array = DataLayouts.RegisterArray{(4, 1, 1, 5, 1), 4, 2}(storage)
    register_view =
        DataLayouts.RegisterPointView(array, Val(2), CartesianIndex(1, 1, 1, 1), Val(4))
    test_wrong_index(() -> unchecked_getindex(register_view, 3), array[1, 1, 1, 3, 1])
    test_wrong_index(
        () -> (unchecked_setindex!(register_view, -1.0f0, 3); array[1, 1, 1, 3, 1]),
        -1.0f0,
    )

    # A field past the entries of a layout's parent, built without the constructor's check.
    short_data = DataLayouts.unchecked_rebuild(data, view(parent(data), :, :, :, 1:1, :))
    test_wrong_index(
        () -> parent(getproperty(short_data, 2))[1],
        parent(data)[1, 1, 1, 2, 1],
    )

    # Field and operator call sites.
    space = CommonSpaces.ExtrudedCubedSphereSpace(
        Float64;
        z_elem = Nv,
        z_min = 0,
        z_max = 1,
        radius = 10,
        h_elem = 2,
        n_quad_points = Nij,
        staggering = Grids.CellCenter(),
    )
    field = Fields.Field(Float64, space)
    parent(field) .= reshape(1:length(parent(field)), size(parent(field)))
    test_wrong_index(
        () -> unchecked_getindex(field, CartesianIndex(Nv + 1, 1, 1, 1)),
        Fields.field_values(field)[CartesianIndex(1, 2, 1, 1)],
    )
    local_geometry = Grids.local_geometry_data(Spaces.grid(space), Grids.CellCenter())
    column_grid = Spaces.grid(Spaces.column(space, 1, 1, 1))
    test_wrong_index(
        () -> Operators.column_local_geometry(column_grid, Grids.CellCenter(), Nv + 1),
        local_geometry[CartesianIndex(1, 2, 1, 1)],
    )
    test_wrong_index(
        () -> Operators.arg_point_value(slab(data, 1, 1), Nij + 1, 1),
        data[CartesianIndex(1, 1, 2, 1)],
    )
end
