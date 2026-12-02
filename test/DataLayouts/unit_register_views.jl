using Test
import ClimaCore.DataLayouts
import StaticArrays

# A scope of 16 threads, stepped through by one CPU thread, in which layouts are
# allocated in registers (as in unit_loops.jl).
struct FakeGroup{N} <: DataLayouts.DataScope end
DataLayouts.partition(::FakeGroup{N}) where {N} =
    N == 2 ? DataLayouts.ThisThread() : FakeGroup{N ÷ 2}()
DataLayouts.num_threads(::FakeGroup{N}) where {N} = N
DataLayouts.static_num_threads(::FakeGroup{N}) where {N} = N
DataLayouts.thread_rank(::FakeGroup) = 1

const Y = Tuple{Float32, Float32}
const B = @NamedTuple{x::Float32, y::Y}
const T = @NamedTuple{a::Float32, b::B, c::Float32}

nested_view(array) = DataLayouts.struct_field_view(
    DataLayouts.struct_field_view(
        DataLayouts.struct_field_view(array, T, Val(2), Val(4)),
        B,
        Val(2),
        Val(4),
    ),
    Y,
    Val(2),
    Val(4),
)

@testset "Field views of field views of a RegisterArray" begin
    # 4 points, 5 components, 2 threads: this thread stores points 1 and 3, so
    # component f is in entries 2f - 1 and 2f of the storage.
    storage = StaticArrays.MVector{10, Float32}(1:10)
    array = DataLayouts.RegisterArray{(4, 1, 1, 5, 1), 4, 2}(storage)
    b = DataLayouts.struct_field_view(array, T, Val(2), Val(4))
    y = DataLayouts.struct_field_view(b, B, Val(2), Val(4))
    y2 = DataLayouts.struct_field_view(y, Y, Val(2), Val(4))
    @test size(b) == (4, 1, 1, 3, 1)
    @test size(y) == (4, 1, 1, 2, 1)
    @test size(y2) == (4, 1, 1, 1, 1)
    @test collect(b.array) == 3:8
    @test collect(y.array) == 5:8
    @test collect(y2.array) == 7:8

    # Every view is one block of the original storage: GPU compilation infers a
    # reindexed view of a view slowly when the field index is not a constant.
    for view in (b, y, y2)
        @test parent(parent(view.array)) === storage
        @test only(parentindices(parent(view.array))) isa StaticArrays.SUnitRange
    end
    y2[3, 1, 1, 1, 1] = 70
    y[1, 1, 1, 1, 1] = 60
    @test storage[8] == 70 && storage[5] == 60
    @test b[3, 1, 1, 3, 1] == 70 && b[1, 1, 1, 2, 1] == 60

    # Views of a frozen copy (in an SArray) read the same values.
    frozen = StaticArrays.SArray(array)
    @test collect(nested_view(frozen).array) == collect(y2.array) == [7, 70]

    # The view types follow from the array's type, not from its value.
    @test @inferred(nested_view(array)).array == y2.array
end

@testset "Properties of properties of a layout in registers" begin
    column = DataLayouts.VIJFH{T, 9, 1, 1, 1}(Array{Float32})
    registers =
        DataLayouts.register_similar(DataLayouts.reassign(column, FakeGroup{16}()), T)
    @test DataLayouts.parent_type(registers) <: DataLayouts.RegisterArray
    registers[1] = (; a = 1.0f0, b = (; x = 2.0f0, y = (3.0f0, 4.0f0)), c = 5.0f0)
    read_y2(data) = data.b.y.:2
    y2 = @inferred read_y2(registers)
    @test parent(parent(parent(y2).array)) === parent(registers).array
    @test y2[1] == 4
    y2[1] = 40
    @test registers[1] == (; a = 1.0f0, b = (; x = 2.0f0, y = (3.0f0, 40.0f0)), c = 5.0f0)
end
