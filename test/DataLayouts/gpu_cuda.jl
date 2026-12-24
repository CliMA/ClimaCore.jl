using Test
import ClimaComms
using CUDA
import ClimaCore
import ClimaCore: slab, DataLayouts, Fields, Geometry
import ClimaCore.DataLayouts: VIJFH
include(joinpath(pkgdir(ClimaCore), "test", "TestUtilities", "TestUtilities.jl"))
import .TestUtilities as TU
ClimaComms.@import_required_backends

# Cross-check every launch configuration computed by this test against CUDA's
# occupancy API. The check is disabled by default so that a tie-breaking
# difference on an untested device degrades performance instead of crashing.
ClimaCore.DataLayouts.VALIDATE_LAUNCH_CONFIGURATIONS[] = true

function knl_copy!(dest, src)
    i = CUDA.threadIdx().x
    j = CUDA.threadIdx().y
    h = CUDA.blockIdx().x
    p_dest = slab(dest, h)
    p_src = slab(src, h)
    @inbounds p_dest[1, i, j, 1] = p_src[1, i, j, 1]
    return nothing
end

@testset "data in GPU kernels" begin
    device = ClimaComms.device()
    FT = Float64
    A = ClimaComms.array_type(device){FT}
    T = Tuple{Complex{FT}, FT}
    (Nv, Nij, Nh) = (1, 4, 10)
    src = VIJFH{T, Nv, Nij, Nij, nothing}(A, Nh)
    dest = VIJFH{T, Nv, Nij, Nij, nothing}(A, Nh)
    CUDA.@cuda threads = (Nij, Nij) blocks = (Nh,) knl_copy!(dest, src)
    @test parent(dest) == parent(src)
end

@testset "broadcasting" begin
    device = ClimaComms.device()
    FT = Float64
    A = ClimaComms.array_type(device){FT}

    T = NamedTuple{(:a, :b), Tuple{Complex{FT}, FT}}
    f(a1, a2) = a1.a.re * a2 + a1.b
    for (Nv, Nij, Nh) in ((1, 2, 2), (33, 4, 2))
        data1 = VIJFH{T, Nv, Nij, Nij, nothing}(A, Nh)
        data2 = VIJFH{FT, Nv, Nij, Nij, nothing}(A, Nh)
        parent(data1) .= 1
        parent(data2) .= 1
        @test Array(parent(f.(data1, data2))) == repeat(FT[2], Nv, Nij, Nij, 1, Nh)
    end

    T = Complex{FT}
    for (Nv, Nij, Nh) in ((1, 2, 3), (33, 4, 3))
        data = VIJFH{T, Nv, Nij, Nij, nothing}(A, Nh)
        data .= Complex(1, 2)
        @test Array(parent(data.re)) == repeat(FT[1], Nv, Nij, Nij, 1, Nh)
        @test Array(parent(data.im)) == repeat(FT[2], Nv, Nij, Nij, 1, Nh)
    end
end

@testset "kernel argument compaction" begin
    import ClimaCore
    import ClimaCore.Adapt: Adapt
    ext = Base.get_extension(ClimaCore, :ClimaCoreCUDAExt)
    FT = Float32
    T = NamedTuple{(:a, :b, :c), NTuple{3, FT}}
    data = VIJFH{T, 10, 4, 4, nothing}(CUDA.CuArray{FT}, 20)
    to = CUDA.KernelAdaptor()

    # Full arrays compact to CompactDeviceArrays that are read as CuDeviceArrays, and
    # every view to a CompactDeviceView; their types are statically inferred from the
    # host types, so that kernel launches never hit dynamic dispatch.
    full = @inferred Adapt.adapt(to, data)
    @test parent(full) isa CUDA.CuDeviceArray
    @test size(parent(full)) == size(parent(data))
    @test sizeof(typeof(full)) < sizeof(typeof(Adapt.adapt(to, parent(data))))
    for view_data in (data.b, ClimaCore.level(data, 2))
        compact = @inferred Adapt.adapt(to, view_data)
        @test parent(compact) isa ext.CompactDeviceView
        @test size(parent(compact)) == size(parent(view_data))
        @test sizeof(typeof(parent(compact))) <
              sizeof(typeof(Adapt.adapt(to, parent(view_data))))
    end
end

# Point loops whose bodies broadcast over many single-point views
struct ScaledSum{FT}
    scale::FT
end
Base.broadcastable(f::ScaledSum) = tuple(f)
@inline (f::ScaledSum)(args...) = f.scale * +(args...)

@testset "point broadcasts nested in point loops" begin
    device = ClimaComms.device()
    FT = Float32
    A = ClimaComms.array_type(device){FT}
    (Nv, Nij, Nh) = (10, 4, 5)
    dest = VIJFH{FT, Nv, Nij, Nij, nothing}(A, Nh)
    args = ntuple(7) do n
        data = VIJFH{FT, Nv, Nij, Nij, nothing}(A, Nh)
        parent(data) .= n
        data
    end
    f = ScaledSum(FT(2))
    c = FT(1)
    for n in (1, 5, 7)
        ClimaCore.DataLayouts.foreach_point(dest, args[1:n]...) do dest_point, arg_points...
            @. dest_point = f(arg_points..., c)
        end
        @test all(==(2 * (sum(1:n) + 1)), Array(parent(dest)))
    end
end

# Points of CuArrays outside of kernels are views at Cartesian indices, which GPUArrays can
# broadcast over, including points of layouts with several components at linear indices.
@testset "host views of points in GPU layouts" begin
    data = VIJFH{Tuple{Float64, Float64}, 3, 2, 2, nothing}(CuArray{Float64}, 3)
    fill!(parent(data), 0)
    for index in (5, CartesianIndex(2, 1, 2, 3))
        point = view(data, index)
        @test parent(parent(point)) isa CuArray
        parent(point) .+= 1
    end
    @test count(==(1), Array(parent(data))) == 4
end

@testset "point views of compact device views" begin
    CUDA_EXT = Base.get_extension(ClimaCore, :ClimaCoreCUDAExt)
    # Each component of a point in a view of a parent array must be found at the parent
    # index of the corresponding view element, including in views of single levels.
    for (parent_size, indices, F) in (
        ((3, 2, 2, 3, 2), (2:2, :, :, :, :), 5), # VIJHF level
        ((3, 2, 2, 2, 1), (2:2, :, :, :, :), 4), # VIJFH level with one element
        ((3, 2, 2, 2, 3), (2:2, :, :, :, :), 4), # VIJFH level
        ((3, 2, 2, 3, 2), (:, 2:2, 1:1, 2:2, :), 5), # VIJHF column
        ((3, 2, 2, 2, 3), (2:2, :, :, :, 3:3), 4), # VIJFH slab
    )
        array = reshape(collect(1.0:prod(parent_size)), parent_size)
        array_view = view(array, indices...)
        R = filter(d -> indices[d] isa UnitRange, ntuple(identity, length(parent_size)))
        compact_view = CUDA_EXT.CompactDeviceView{
            Float64, length(parent_size), size(array_view), R, length(R), 0,
            typeof(array),
        }(
            array,
            map(d -> UInt32(first(indices[d]) - 1), R),
            (),
        )
        point_indices = CartesianIndices(size(array_view)[filter(!=(F), 1:length(indices))])
        for point_index in point_indices
            index = (Tuple(point_index)[1:(F - 1)]..., 1, Tuple(point_index)[F:end]...)
            (parent_array, (offset, parent_stride)) = CUDA_EXT.device_offset_and_stride(
                compact_view,
                LinearIndices(array_view)[index...],
                prod(size(array_view)[1:(F - 1)]),
            )
            @test [
                parent_array[offset + (f - 1) * parent_stride] for
                f in 1:size(array_view, F)
            ] ==
                  array_view[Base.setindex(index, :, F)...]
        end
    end

    # Writing to a level of a field with multiple components.
    FT = Float64
    for VIJH in (DataLayouts.VIJHF, DataLayouts.VIJFH), helem in (1, 2)
        space = TU.CenterExtrudedFiniteDifferenceSpace(FT; zelem = 2, helem, VIJH)
        cpu_space = TU.CenterExtrudedFiniteDifferenceSpace(
            FT;
            zelem = 2,
            helem,
            VIJH,
            context = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded()),
        )
        value = Geometry.Covariant12Vector(FT(1), FT(2))
        uₕ = fill(zero(value), space)
        cpu_uₕ = fill(zero(value), cpu_space)
        fill!(Fields.level(uₕ, 1), value)
        fill!(Fields.level(cpu_uₕ, 1), value)
        @test Array(parent(uₕ)) == parent(cpu_uₕ)
    end
end

# At every wave cap, a masked loop is launched for the slices that its mask leaves active.
# They are the work count of its launch configuration. A mask without active columns
# launches nothing.
@testset "launches of masked loops" begin
    CUDA_EXT = Base.get_extension(ClimaCore, :ClimaCoreCUDAExt)
    device = ClimaComms.device()
    FT = Float64
    (Nv, Nij, Nh) = (4, 4, 50)
    data = VIJFH{FT, Nv, Nij, Nij, nothing}(ClimaComms.array_type(device){FT}, Nh)
    mask = DataLayouts.IJHMask(data)
    is_active = Array(parent(DataLayouts.is_active(mask)))
    is_active[:, :, :, :, 1:2:Nh] .= false
    copyto!(parent(DataLayouts.is_active(mask)), is_active)
    DataLayouts.set_mask_maps!(mask)
    n = count(is_active)
    point_loop!(maxwaves) =
        DataLayouts.foreach_point(point -> (point[] += 1), data; mask, maxwaves)
    column_loop!(maxwaves) = DataLayouts.foreach_column(
        column -> fill!(column, 1),
        data;
        mask,
        serial = Val(true),
        maxwaves,
    )
    for (loop!, num_slices) in ((column_loop!, n), (point_loop!, Nv * n)), waves in (1, 16)
        empty!(CUDA_EXT.LAUNCH_CONFIGURATION_CACHE)
        kernel = only(TU.recorded_kernels(() -> loop!(Val(waves))))
        key = only(
            filter(
                key -> key[1] == kernel.fun.handle,
                keys(CUDA_EXT.LAUNCH_CONFIGURATION_CACHE),
            ),
        )
        @test key[3] == waves
        @test key[6] == num_slices
    end
    @test Array(parent(data))[:, :, :, :, 2:2:Nh] == fill(3, Nv, Nij, Nij, 1, Nh ÷ 2)

    fill!(parent(DataLayouts.is_active(mask)), false)
    DataLayouts.set_mask_maps!(mask)
    @test DataLayouts.num_active_columns(mask) == 0
    @test isempty(TU.recorded_kernels(() -> point_loop!(Val(:auto))))
    @test isempty(TU.recorded_kernels(() -> column_loop!(Val(:auto))))
end

# The search for a launch configuration depends on the device and on the kernel's
# resources, so it is tested here with given numbers of registers per thread: first with
# the attributes of an A100, which makes the expected shapes the same on every device,
# and then with other attributes, including those of this device, for shapes that follow
# from the number of multiprocessors.
@testset "block sizes of launch configurations" begin
    CUDA_EXT = Base.get_extension(ClimaCore, :ClimaCoreCUDAExt)
    a100_attributes = (;
        threads_per_warp = 32,
        max_block_dim_x = 1024,
        max_block_dim_y = 1024,
        max_block_dim_z = 64,
        max_grid_dim_x = 2147483647,
        max_grid_dim_y = 65535,
        max_grid_dim_z = 65535,
        sm_count = 108,
        max_threads_per_block = 1024,
        max_threads_per_sm = 2048,
        max_regs_per_block = 65536,
        max_regs_per_sm = 65536,
        max_shmem_per_block = 49152,
        max_shmem_per_sm = 167936,
        reserved_shmem_per_block = 1024,
        max_shmem_per_block_optin = 166912,
        regs_per_allocation = 256,
        shmem_per_allocation = 128,
        max_regs_per_thread = 256,
        schedulers_per_sm = 4,
        max_blocks_per_sm = 32,
        max_schedulers_per_sm = 4,
    )
    device_attributes = CUDA_EXT.device_attributes()
    @test issetequal(keys(a100_attributes), keys(device_attributes))

    # The result of the search and whether it is comparable to CUDA's own search, for a
    # kernel with the given registers per thread and limits given as for
    # launch_configuration (max_threads, or max_threads_per_block and max_blocks).
    search(
        regs_per_thread,
        limits...;
        attributes = a100_attributes,
        strict = false,
        max_waves = 16,
        granularity = nothing,
        static_shmem = 0,
        shmem = CUDA_EXT.NO_DYNAMIC_SHMEM,
        kernel_max_threads_per_block = attributes.max_threads_per_block,
    ) = CUDA_EXT.search_launch_configuration(
        attributes,
        regs_per_thread,
        static_shmem,
        kernel_max_threads_per_block,
        strict,
        max_waves,
        granularity,
        shmem,
        limits...,
    )
    function threads_and_blocks(args...; kwargs...)
        (config, _) = search(args...; kwargs...)
        return (config.threads, config.blocks)
    end
    (num_columns, num_levels) = (24576, 79)
    num_points = num_columns * num_levels
    num_sms = a100_attributes.sm_count

    # With a thread for every column, the smallest block size that gives at most one
    # block for each multiprocessor is chosen. Without that rule, these launches would be
    # (160, 154), (224, 110), and (224, 110), with two blocks on some multiprocessors.
    # The launch with one wave would be (160, 154), and those with shared memory or a
    # granularity would be (224, 110), (160, 154), and (189, 131).
    @test threads_and_blocks(150, num_columns) == (256, 96)
    @test threads_and_blocks(46, num_columns) == (256, 96)
    @test threads_and_blocks(20, num_columns) == (256, 96)
    @test threads_and_blocks(150, num_columns; max_waves = 1) == (256, 96)
    @test threads_and_blocks(20, num_columns; static_shmem = 100000) == (256, 96)
    shmem = CUDA_EXT.DynamicShmem(400, 1)
    @test threads_and_blocks(20, num_columns; shmem) == (256, 96)
    @test threads_and_blocks(20, num_columns; granularity = 63) == (252, 98)

    # The rule needs blocks on at least 85% of the multiprocessors, which is 92 of them.
    # One more item than a block of 160 threads for each multiprocessor holds takes
    # blocks of 192 threads, of which there are 91 for up to 17472 items. Without the
    # rule, both launches would be (160, 110).
    @test threads_and_blocks(20, 17472) == (160, 110)
    @test threads_and_blocks(20, 17473) == (192, 92)

    # The rule does not leave half of the multiprocessors idle when one more item than
    # a small block for each multiprocessor holds takes the next block size. The shapes
    # from here on are the same with and without the rule.
    @test threads_and_blocks(20, num_sms * 32) == (32, num_sms)
    @test threads_and_blocks(20, num_sms * 32 + 1) == (32, num_sms + 1)
    @test threads_and_blocks(20, num_sms * 64 + 1) == (64, num_sms + 1)
    @test threads_and_blocks(20, num_sms * 96 + 1) == (96, num_sms + 1)

    # Fewer items than a warp, or than a warp for each multiprocessor
    @test threads_and_blocks(20, 1) == (1, 1)
    @test threads_and_blocks(20, 31) == (31, 1)
    @test threads_and_blocks(20, 33) == (32, 2)
    @test threads_and_blocks(20, 33; strict = true) == (33, 1)
    @test threads_and_blocks(20, 100) == (32, 4)

    # Launches with too many items for one block on each multiprocessor, strict
    # launches, and launches that need more waves than allowed are chosen by the other
    # rules, as are launches whose block sizes cannot give one block on each of most
    # multiprocessors.
    @test threads_and_blocks(150, num_sms * 384) == (384, num_sms)
    @test threads_and_blocks(150, num_sms * 384 + 1) == (384, num_sms + 1)
    @test threads_and_blocks(46, num_sms * 1024 + 1) == (576, 193)
    @test threads_and_blocks(20, 221183) == (1024, 216)
    @test threads_and_blocks(150, num_points) == (384, 1728)
    @test threads_and_blocks(20, num_points) == (672, 2890)
    @test threads_and_blocks(150, num_columns; strict = true) == (192, 128)
    @test threads_and_blocks(20, num_points; strict = true) == (1024, 1896)
    @test threads_and_blocks(20, 3538943; strict = true) == (64, 55295)
    @test threads_and_blocks(150, num_points; max_waves = 1) == (384, 108)
    @test threads_and_blocks(150, 10^9) == (384, 1728)
    @test threads_and_blocks(150) == (384, 1728)
    @test threads_and_blocks(20, num_columns; granularity = 100) == (200, 123)
    @test threads_and_blocks(
        20, num_columns;
        kernel_max_threads_per_block = 200,
    ) == (160, 154)
    shmem = CUDA_EXT.DynamicShmem(1024, 1)
    @test threads_and_blocks(20, num_columns; shmem) == (160, 154)
    @test threads_and_blocks(
        20, 10000;
        static_shmem = 100000,
        max_waves = 1,
    ) == (64, num_sms)
    @test_throws ArgumentError search(20, num_columns; static_shmem = 200000)

    # A maximum number of blocks is not a number of items, so the rule is not applied
    # to it, even in a launch that is not strict.
    @test threads_and_blocks(20, 256, 50) == (256, 50)
    @test threads_and_blocks(150, 1024, num_sms) == (384, num_sms)
    @test threads_and_blocks(20, 64, 50; strict = true) == (64, 50)
    @test threads_and_blocks(20, 64, 10^6; strict = true) == (64, 55296)

    # What limits the number of blocks, and whether the result can be compared to that
    # of CUDA's search, which has neither waves nor the rule above
    @test search(150) == ((; threads = 384, blocks = 1728, limit = :registers), true)
    @test search(20, num_columns) == ((; threads = 256, blocks = 96, limit = :user), false)
    @test search(20, 64, 10^6; strict = true)[1].limit == :num_blocks
    @test search(20, 10000; static_shmem = 100000, max_waves = 1)[1].limit ==
          :shared_memory
    @test search(
        20, 107100;
        static_shmem = 100000,
        max_waves = 1,
        kernel_max_threads_per_block = 1000,
    ) == ((; threads = 992, blocks = num_sms, limit = :user), false)

    # On any device with several multiprocessors, a light kernel with a thread for each
    # of n items gets one block of the given size on every multiprocessor when n is
    # that size for each of them. One more item never leaves more than 15% of them
    # idle. A strict launch has at most n threads, and another launch has at least n.
    all_attributes = (
        a100_attributes,
        merge(a100_attributes, (; sm_count = 2)),
        merge(
            a100_attributes,
            (; sm_count = 40, max_threads_per_sm = 1024, max_blocks_per_sm = 16),
        ),
        (device_attributes.sm_count > 1 ? (device_attributes,) : ())...,
    )
    for attributes in all_attributes
        (; sm_count, threads_per_warp, max_threads_per_block) = attributes
        for threads in (threads_per_warp, 8 * threads_per_warp, max_threads_per_block)
            n = sm_count * threads
            @test threads_and_blocks(20, n; attributes) == (threads, sm_count)
            @test threads_and_blocks(20, n - 1; attributes) == (threads, sm_count)
            (strict_threads, strict_blocks) =
                threads_and_blocks(20, n - 1; attributes, strict = true)
            @test 0 < strict_threads * strict_blocks <= n - 1
            (next_threads, next_blocks) = threads_and_blocks(20, n + 1; attributes)
            @test next_threads * next_blocks >= n + 1
            @test 20 * next_blocks >= 17 * sm_count
            if threads == 8 * threads_per_warp
                @test next_threads == threads + threads_per_warp
                @test next_blocks <= sm_count
            elseif threads == max_threads_per_block
                @test next_blocks > sm_count
            end
        end
    end
end
