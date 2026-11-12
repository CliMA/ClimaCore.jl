ENV["CLIMACOMMS_DEVICE"] = "CUDA"
using Test
import CUDA
import ClimaCore
import ClimaCore.DataLayouts
import ClimaComms
ClimaComms.@import_required_backends
ext = Base.get_extension(ClimaCore, :ClimaCoreCUDAExt)
@assert !isnothing(ext) # cuda must be loaded to test this extension

# A sub-block wider than a warp has no barrier of its own and uses the
# block-wide sync_threads, so every block must hold exactly one of them; see
# ext.max_subblock_launch_threads. Narrower sub-blocks share blocks of up to 1024
# threads, since their shared memory is sized by the launch (see
# ext.scoped_static_array). Either way a block holds whole sub-blocks, the
# granularity of its launch configuration (see the whole subscopes invariant in
# DataLayouts.subscope_indices).
@testset "a block holds one wide sub-block" begin
    for N in (2, 4, 8, 16, 32, 64, 96, 128, 256)
        block_threads = ext.max_subblock_launch_threads(ext.ThisSubBlock{N}())
        @test block_threads % N == 0
        @test cld(block_threads, N) == (N > ext.THREADS_PER_WARP ? 1 : cld(1024, N))
    end
end

# A slice takes a sub-block of the warps that it fills, or the threads of a warp that it
# fills (rounded up to a power of two), and slices of more points than the largest sub-block
# has threads take several points per thread. Sub-blocks of three warps are partitioned into
# warps, and combine the results of their warps in four lanes.
@testset "a slice takes the warps that it fills" begin
    num_threads(n) = DataLayouts.static_num_threads(
        DataLayouts.points_subscope(ext.ThisKernel(), n),
    )
    @test map(num_threads, (1, 3, 32, 33, 64, 65, 80, 96, 97, 128, 129, 192, 193, 300)) ==
          (1, 4, 32, 64, 64, 96, 96, 96, 128, 128, 96, 96, 128, 128)
    @test DataLayouts.partition(ext.ThisSubBlock{96}()) == ext.ThisWarp()
    @test DataLayouts.is_subscope(ext.ThisSubBlock{96}(), ext.ThisKernel())
    @test ext.warps_to_threads(ext.ThisSubBlock{96}()) == ext.ThisSubBlock{4}()
end

# The O(1) is_subscope methods for CUDA scopes must constant-fold and agree with
# the partition chain across all scope combinations (including non-power-of-two
# warp-multiple sub-blocks and varying shared-memory parameters), and accept any
# sub-block whose thread count evenly divides the parent's.
@testset "O(1) is_subscope matches partition chain" begin
    # Initialize the CUDA context before generated `shmem_level_bytes` queries
    # device attributes inside `ThisSubBlock{N}()`.
    CUDA.device()
    val_is_subscope(a, b) = Val(DataLayouts.is_subscope(a, b))
    function ref_is_subscope(sub, scope)
        sub == scope && return true
        scope isa ext.ThisKernel && sub isa ext.ThisCooperativeGroup && return true
        scope isa ext.ThisBlock && sub isa ext.ThisSubBlock && return true
        if sub isa ext.ThisSubBlock && scope isa ext.ThisSubBlock
            DataLayouts.static_num_threads(sub) == DataLayouts.static_num_threads(scope) &&
                return true
        end
        p = DataLayouts.partition(scope)
        return p != scope && ref_is_subscope(sub, p)
    end
    scopes = (
        ext.ThisHost(),
        ext.ThisKernel(),
        ext.ThisBlock(),
        DataLayouts.ThisThread(),
        DataLayouts.ThisThreadPool(),
        ext.ThisSubBlock{2}(),
        ext.ThisSubBlock{4}(),
        ext.ThisSubBlock{8}(),
        ext.ThisSubBlock{16}(),
        ext.ThisSubBlock{32}(),
        ext.ThisSubBlock{64}(),
        ext.ThisSubBlock{96}(),
        ext.ThisSubBlock{128}(),
        ext.ThisSubBlock{32, 0}(),
        ext.ThisSubBlock{16, 0}(),
    )
    for a in scopes, b in scopes
        @test @inferred(val_is_subscope(a, b)) === Val(ref_is_subscope(a, b))
    end
    @test @inferred(
        val_is_subscope(ext.ThisSubBlock{64, 0}(), ext.ThisSubBlock{192, 0}())
    ) === Val(true)
    @test @inferred(
        val_is_subscope(ext.ThisSubBlock{64, 0}(), ext.ThisSubBlock{96, 0}())
    ) === Val(false)
end

# Verify `subwarp_lanes` directly on the device for power-of-two sub-warp sizes
# `N <= 32`, including partial warps where fewer than 32 threads are active.
@testset "subwarp_lanes device masks" begin
    function record_masks_kernel!(out, subwarp_lanes_fn, scope, nthreads_total)
        tid = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x
        if tid <= nthreads_total
            @inbounds out[tid] = subwarp_lanes_fn(scope)
        end
        return nothing
    end
    for N in (2, 4, 8, 16, 32)
        for n_subwarps in (1, 3, 5)
            nthreads = N * n_subwarps
            # Launch a single block of `nthreads` so non-multiples of 32 form a
            # partial last warp.
            out = CUDA.zeros(UInt32, nthreads)
            CUDA.@cuda threads = nthreads blocks = 1 record_masks_kernel!(
                out,
                ext.subwarp_lanes,
                ext.ThisSubBlock{N, 0}(),
                Int32(nthreads),
            )
            host = Array(out)
            for tid in 1:nthreads
                warp_idx = (tid - 1) ÷ 32
                lane_in_warp = (tid - 1) % 32
                warp_active = min(32, nthreads - 32 * warp_idx)
                active_mask = UInt32(0xffffffff) >> (32 - warp_active)
                sub_base = lane_in_warp & ~(N - 1)
                raw_lanes =
                    N == 32 ? UInt32(0xffffffff) :
                    ((UInt32(1) << N) - UInt32(1)) << sub_base
                @test host[tid] === (raw_lanes & active_mask)
            end
        end
    end
end

# Sub-warp barriers (`N <= 32`) must name only the calling sub-warp's active lanes
# (per CUDA's `__syncwarp(mask)` contract), and block barriers (`N > 32`) must work
# under divergent per-column iteration counts. Each iteration exchanges values across
# threads in the column via a cyclic neighbor read so a missing barrier produces
# wrong results.
@testset "sub-warp and block synchronize with divergent sibling columns" begin
    for Nv in (2, 4, 8, 10, 16, 31, 33, 64), Nh in (1, 3)
        data = DataLayouts.VIJFH{Float32, Nv, 1, 1, nothing}(CUDA.CuArray{Float32}, Nh)
        buf = similar(data)
        host_init = Array{Float32}(undef, Nv, 1, 1, 1, Nh)
        for h in 1:Nh, v in 1:Nv
            host_init[v, 1, 1, 1, h] = Float32(v)
        end
        copyto!(parent(data), host_init)
        DataLayouts.foreach_column(data, buf; enumerate = Val(true)) do idx, col, tmp
            scope = DataLayouts.DataScope(col)
            rank = Int(DataLayouts.thread_rank(scope))
            stride = Int(DataLayouts.num_threads(scope))
            n_iters = isodd(idx[3]) ? 3 : 1
            for _ in 1:n_iters
                tmp .= col
                DataLayouts.synchronize(scope)
                # Shift each level from its cyclic neighbor (written by another
                # thread in the same sub-block) and add 1.
                for v in rank:stride:Nv
                    src = v == Nv ? 1 : v + 1
                    @inbounds col[v] = tmp[src] + Float32(1)
                end
                DataLayouts.synchronize(scope)
            end
        end
        host = Array(parent(data))
        for h in 1:Nh
            k = isodd(h) ? 3 : 1
            for v in 1:Nv
                src = mod1(v + k, Nv)
                @test host[v, 1, 1, 1, h] == Float32(src + k)
            end
        end
    end
end

# Code compiled into an image keeps the levels of shared memory of the device it was compiled
# on, and checks that the device it runs on has the same levels.
@testset "shared memory levels in code of an image" begin
    codes = map(Iterators.product((:medium, :large, :max), (4, 32, 64, 128))) do (L, N)
        bytes = ext.shmem_level_bytes(Val(L), Val(N))
        @test ext.shmem_level_bytes_code(L, N, false) === bytes
        code = ext.shmem_level_bytes_code(L, N, true)
        @test code isa Expr
        @test Core.eval(ext, code) === bytes
        code
    end
    # An image compiled on a device with other levels throws instead. Running the code with
    # twice the shared memory in the cached attributes stands in for such a device; no level
    # is generated while they are overridden, so no generated code keeps their bytes.
    attributes = ext.device_attributes()
    try
        ext.DEVICE_ATTRIBUTE_CACHE[] = merge(
            attributes,
            (;
                max_shmem_per_sm = 2 * attributes.max_shmem_per_sm,
                max_shmem_per_block_optin = 2 * attributes.max_shmem_per_block_optin,
            ),
        )
        for code in codes
            @test_throws ArgumentError Core.eval(ext, code)
        end
    finally
        ext.DEVICE_ATTRIBUTE_CACHE[] = attributes
    end
    for L in (:none, 0, 74), in_image in (false, true)
        @test ext.shmem_level_bytes_code(L, 64, in_image) === (L == :none ? 0 : L)
    end

    # The checked level is still inferred as a constant, so subscopes built from it are
    # concrete types.
    bytes = ext.shmem_level_bytes(Val(:medium), Val(64))
    checked_subblock = Core.eval(
        ext,
        :(() -> ThisSubBlock{64, $(ext.shmem_level_bytes_code(:medium, 64, true))}()),
    )
    @test @inferred(checked_subblock()) === ext.ThisSubBlock{64, bytes, false}()

    # Kernels skip the check, which reads the device attributes on the host. The check is
    # passed to the kernel, which cannot read the non-constant global ext.
    function check_in_kernel!(out, check, bytes)
        @inbounds out[1] = check(:medium, 64, bytes)
        return nothing
    end
    out = CUDA.zeros(Bool, 1)
    CUDA.@cuda threads = 1 check_in_kernel!(
        out,
        ext.check_image_shmem_level_bytes,
        bytes + 1,
    )
    @test Array(out)[1]
end
