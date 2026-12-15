const THREADS_PER_WARP = 32
const MAX_WARPS_PER_BLOCK = 32
const MAX_SHMEM_PER_BLOCK = 48 * 1024

# Smallest sub-block that a slice loop can assign a slice to, and therefore the
# last stop before ThisThread in the chain of scopes that slice_subscope
# descends through; see partition(::ThisSubBlock) below.
const MIN_THREADS_PER_SUBBLOCK = 2

# Number of threads in the largest sub-block that a slice loop can assign a slice to, at
# the top of the chain of scopes that slice_subscope descends through (see
# partition(::ThisKernel) below). Slices with more points than this are evaluated with
# multiple points per thread (see DataLayouts.slice_subscope).
const MAX_SUBBLOCK_LAUNCH_THREADS = 128

# To reduce latency, only check device attributes before the first launch.
const DEVICE_ASSUMPTIONS_CHECKED = Ref(false)
function check_device_assumptions()
    DEVICE_ASSUMPTIONS_CHECKED[] && return true
    # The cached attributes may have been read before a device was chosen (see
    # attribute_device), and the levels of shared memory compiled from them.
    device_attributes() == uncached_device_attributes(CUDA.device()) ||
        throw(ArgumentError("The attributes of $(CUDA.device()) differ from those that \
                             ClimaCore read before its CUDA context was created; choose \
                             the device (CUDA.device!) before the first use of ClimaCore \
                             on a GPU"))
    (; threads_per_warp, max_threads_per_block, max_shmem_per_block) =
        device_attributes()
    if THREADS_PER_WARP != threads_per_warp ||
       MAX_WARPS_PER_BLOCK * THREADS_PER_WARP != max_threads_per_block ||
       MAX_SHMEM_PER_BLOCK != max_shmem_per_block
        capability = CUDA.capability(CUDA.device())
        throw(ArgumentError("Compute Capability $(capability.major).\
                             $(capability.minor) is not supported"))
    end
    DEVICE_ASSUMPTIONS_CHECKED[] = true
end

DataLayouts.DataScope(::Type{<:CUDA.CuArray}) = ThisHost()
DataLayouts.DataScope(::Type{<:CUDA.CuDeviceArray{<:Any, <:Any, A}}) where {A} =
    A == CUDA.AS.Local ? DataLayouts.ThisThread() :
    A == CUDA.AS.Shared ? ThisBlock() : ThisKernel()

"""
    ThisHost()

[`DataScope`](@ref) that represents the host device for a GPU. This scope is
assigned to any [`DataLayout`](@ref) backed by a `CuArray`, and it is replaced
with its device-side analogue [`ThisKernel`](@ref) through `Adapt.jl`. Aside
from array allocations, other standard `DataScope` operations are not supported.

The type parameters are the level of shared memory that slice loops over the scope give each
slice (see `shmem` in [`DataLayouts.foreach_slice`](@ref)), the register cap of their
kernels (see `maxregs`), and the wave cap of their launches (see `maxwaves`), each `:auto`
unless another is chosen (see [`DataLayouts.with_shared_memory`](@ref),
[`DataLayouts.with_register_cap`](@ref), and [`DataLayouts.with_wave_cap`](@ref)).
"""
struct ThisHost{L, R, W} <: DataLayouts.DataScope end
ThisHost() = ThisHost{:auto, :auto, :auto}()

# Bytes of dynamic shared memory per thread at a level of DataLayouts.foreach_slice (:auto is
# chosen per loop; see slice_subscope_at_level), for slices of N threads. They are a type
# parameter of ThisSubBlock, so they are read from the device once per process by a generated
# function. Code that is compiled into an image (a precompiled package or a system image)
# keeps the bytes of the device it was compiled on, so it also checks that they match the
# device it runs on (see shmem_level_bytes_code).
@generated shmem_level_bytes(::Val{L}, ::Val{N}) where {L, N} =
    shmem_level_bytes_code(L, N, ccall(:jl_generating_output, Cint, ()) != 0)

# The body of shmem_level_bytes: the bytes of the level as a constant, preceded in code of
# an image by a check that the device it runs on has the same bytes. The constant is still
# returned, so the subscopes built from it are inferred as in any other code.
function shmem_level_bytes_code(L, N, in_image, bytes = nothing)
    L isa Integer && return Int(L)
    L == :none && return 0
    bytes = isnothing(bytes) ? device_shmem_level_bytes(L, N) : bytes
    in_image || return bytes
    return :(check_image_shmem_level_bytes($(QuoteNode(L)), $N, $bytes); $bytes)
end

# Throws if the device has different bytes at a level of shared memory than the device that
# code of an image was compiled on. Kernels cannot read the device attributes, so they skip
# the check, which the host has already done for the levels that a kernel is launched with.
@inline check_image_shmem_level_bytes(L, N, bytes) =
    bytes == device_shmem_level_bytes(L, N) ||
    throw_image_shmem_level_mismatch(L, N, bytes)
# Not CUDA.@device_override, which declares an overlay consistent with the host method (one
# that returns the same values and throws for the same arguments); CUDA 6 moved the method
# table of device code to CUDACore.
const DEVICE_METHOD_TABLE =
    isdefined(CUDA, :CUDACore) ? CUDA.CUDACore.method_table : CUDA.method_table
Base.Experimental.@overlay DEVICE_METHOD_TABLE @inline check_image_shmem_level_bytes(
    L,
    N,
    bytes,
) = true

@noinline throw_image_shmem_level_mismatch(L, N, bytes) =
    throw(ArgumentError("Code that launches GPU loops over slices was precompiled (or \
                         built into a system image) on a device with $bytes bytes of \
                         shared memory per thread at the $L level for slices of $N \
                         threads, but $(CUDA.device()) has \
                         $(device_shmem_level_bytes(L, N)); precompile it again on this \
                         device"))

DataLayouts.with_shared_memory(::ThisHost{<:Any, R, W}, ::Val{L}) where {L, R, W} =
    ThisHost{L, R, W}()
DataLayouts.with_register_cap(::ThisHost{L, <:Any, W}, ::Val{R}) where {L, R, W} =
    ThisHost{L, R, W}()
DataLayouts.with_wave_cap(::ThisHost{L, R}, ::Val{W}) where {L, R, W} = ThisHost{L, R, W}()

DataLayouts.num_threads(::ThisHost) = throw(ArgumentError("Cannot get num_threads on host"))
DataLayouts.thread_rank(::ThisHost) = throw(ArgumentError("Cannot get thread_rank on host"))
DataLayouts.scoped_array(::ThisHost, ::Type{T}, dims; buffer = false) where {T} =
    buffer ? DataLayouts.task_reduction_buffer(CUDA.CuArray{T, 1}, dims) :
    CUDA.CuArray{T}(undef, dims)

"""
    ThisKernel()

[`DataScope`](@ref) that represents all available threads on a GPU. Operations
that require synchronizations or array allocations are not supported.

`num_threads` and `thread_rank` assume that kernels are launched with one-dimensional
grids.
"""
struct ThisKernel <: DataLayouts.DataScope end

# A kernel is partitioned into sub-blocks of MAX_SUBBLOCK_LAUNCH_THREADS threads
# rather than into blocks, so that every scope in the chain that slice_subscope
# descends through has a compile-time thread count (see static_num_threads
# below): DataLayouts.register_similar needs that count to be constant to size a
# thread's register storage, and a dynamically-sized ThisBlock at the top of the
# chain would make it a run-time value for every slice with more than
# THREADS_PER_WARP points. ThisBlock stays a subscope of ThisKernel even though
# it is not part of the static partitioning chain; it is the scope of every
# shared-memory allocation (see DataScope(::Type{<:CUDA.CuDeviceArray}) above).
@inline DataLayouts.partition(::ThisKernel) = ThisSubBlock{MAX_SUBBLOCK_LAUNCH_THREADS}()
@inline DataLayouts.num_threads(::ThisKernel) =
    DataLayouts.num_subscopes(ThisBlock(), ThisKernel()) *
    DataLayouts.num_threads(ThisBlock())
@inline function DataLayouts.thread_rank(::ThisKernel)
    block_rank = DataLayouts.subscope_rank(ThisBlock(), ThisKernel())
    return (block_rank - one(block_rank)) * DataLayouts.num_threads(ThisBlock()) +
           DataLayouts.thread_rank(ThisBlock())
end
@inline DataLayouts.strided_access(::ThisKernel) = true

# To improve occupancy, make the number of warps per subscope as small as possible without
# requiring additional coarsening.
@inline function DataLayouts.points_subscope(scope::ThisKernel, max_slice_points::Int)
    subscope = Base.@invoke DataLayouts.points_subscope(scope::Any, max_slice_points)
    DataLayouts.num_threads(subscope) <= THREADS_PER_WARP && return subscope
    coarsening = cld(max_slice_points, DataLayouts.num_threads(subscope))
    N = cld(max_slice_points, coarsening * THREADS_PER_WARP) * THREADS_PER_WARP
    return ThisSubBlock{N}()
end

"""
    ThisCooperativeGroup

Supertype for scopes that represent a "cooperative group" from the
[`CG`](https://cuda.juliagpu.org/stable/development/kernel/#Cooperative-groups)
module in `CUDA.jl`, which is built on the `cooperative_groups`
[extension](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#cooperative-groups)
of CUDA.

Subtypes:

  - [`ThisBlock`](@ref): one thread block.
  - [`ThisSubBlock`](@ref): `N` threads of a block; [`ThisWarp`](@ref) is the `N = 32` case.
"""
abstract type ThisCooperativeGroup <: DataLayouts.DataScope end

# O(1) subscope checks short-circuit the recursive `partition` chain so that
# `is_subscope` constant-folds on host kernel launches and device code. A
# `ThisSubBlock{M}` is a subscope of `ThisSubBlock{N}` whenever `M` evenly
# divides `N` (`iszero(N % M)`), which agrees with `DataLayouts.partition` on
# the documented domain (see `test/DataLayouts/gpu_cuda_threadblocks.jl`).
@inline DataLayouts.is_subscope(::ThisKernel, ::ThisKernel) = true
@inline DataLayouts.is_subscope(::ThisCooperativeGroup, ::ThisKernel) = true
@inline DataLayouts.is_subscope(::DataLayouts.ThisThread, ::ThisKernel) = true
@inline DataLayouts.is_subscope(::DataLayouts.DataScope, ::ThisKernel) = false

"""
    ThisBlock()

[`DataScope`](@ref) that represents one thread block of [`ThisKernel`](@ref).
Operations that require dynamically-sized array allocations are not supported.

`num_threads` and `thread_rank` assume that kernels are launched with one-dimensional
blocks.
"""
struct ThisBlock <: ThisCooperativeGroup end

# A block is partitioned into warps rather than into individual threads, so that
# slice_subscope can descend past ThisBlock and give a slice with no more points
# than a warp has lanes a group of exactly that many threads. Partitioning
# straight into threads makes num_threads(partition(ThisBlock())) equal to 1,
# which stops the descent at ThisBlock for every slice with more than one point:
# a 4x4 GLL slab then occupies a whole 16-thread block, wasting half of the
# block's only warp and capping occupancy at the hardware limit of 32 blocks per
# multiprocessor (512 of 2048 threads), instead of packing 16 slabs into one
# 256-thread block. Beyond a warp there is nothing to gain.
@inline DataLayouts.partition(::ThisBlock) = ThisWarp()
# As UInt32s, since a signed division by a power of two has to allow for negative values.
@inline DataLayouts.num_threads(::ThisBlock) = CUDA.blockDim().x % UInt32
@inline DataLayouts.thread_rank(::ThisBlock) = CUDA.threadIdx().x % UInt32
@inline DataLayouts.num_subscopes(::ThisBlock, ::ThisKernel) = CUDA.gridDim().x % UInt32
@inline DataLayouts.subscope_rank(::ThisBlock, ::ThisKernel) = CUDA.blockIdx().x % UInt32
@inline DataLayouts.synchronize(::ThisBlock) = CUDA.sync_threads()

"""
    ThisSubBlock{N, B}()

[`DataScope`](@ref) that represents `N` threads in [`ThisBlock`](@ref), where `N` is a power
of two or a multiple of the warp size. The buffers of the sub-block (see
`scoped_static_array`) can use `B` bytes of the block's dynamic shared memory per thread
(`N * B` bytes, rounded down to the buffer alignment), which is set by the level of the
slice loop that assigns a slice to the sub-block (see [`ThisHost`](@ref)) and is the
`:medium` level by default. A third parameter is whether the slice loop has a register cap
(see `thread_rank` below).
"""
struct ThisSubBlock{N, B, R} <: ThisCooperativeGroup end
@inline ThisSubBlock{N, B}() where {N, B} = ThisSubBlock{N, B, false}()
@inline ThisSubBlock{N}() where {N} =
    ThisSubBlock{N, shmem_level_bytes(Val(:medium), Val(N))}()

@inline DataLayouts.is_subscope(::ThisCooperativeGroup, ::ThisBlock) = true
@inline DataLayouts.is_subscope(::DataLayouts.ThisThread, ::ThisBlock) = true
@inline DataLayouts.is_subscope(::DataLayouts.DataScope, ::ThisBlock) = false

@inline DataLayouts.is_subscope(::DataLayouts.ThisThread, ::ThisSubBlock) = true
@inline DataLayouts.is_subscope(
    ::ThisSubBlock{M},
    ::ThisSubBlock{N},
) where {M, N} = iszero(N % M)
@inline DataLayouts.is_subscope(::DataLayouts.DataScope, ::ThisSubBlock) = false

"""
    ThisWarp()

Special case of [`ThisSubBlock`](@ref) that represents an entire warp.
Operations that require dynamically-sized array allocations are not supported.
"""
const ThisWarp = ThisSubBlock{THREADS_PER_WARP}

# Registers per thread that the kernel of a slice loop with the given subscope is compiled
# with, at a register cap of DataLayouts.foreach_slice (see maxregs): nothing at :none and
# at :auto, which leaves the count to ptxas, and the given count otherwise, under which
# ptxas spills what does not fit to local memory. No cap is the default, since a cap that
# suits one body (more blocks resident) pessimizes another (spills), so it is chosen per loop.
#
# On devices of compute capability below 7.0 (such as the P100), every capped kernel is
# compiled with a cap of 255 registers. This is no cap, since no thread can have more
# registers. ptxas miscompiles some capped kernels for these devices. A cap can leave the
# slow path of a `Float32` division without free registers. The path then saves a register
# of its caller to local memory, uses it, and reloads it before returning. ptxas makes
# neither the return nor the caller wait for the reload. The caller can then read the
# register before the reload completes. Which caps do this depends on the kernel, so no
# lower cap is safe for every kernel. The cap is 255 rather than `nothing`, so that it is an
# `Int` on every device. This avoids a dynamic dispatch at every launch.
register_cap(::Val{:none}, _) = nothing
register_cap(::Val{:auto}, _) = nothing
register_cap(::Val{R}, _) where {R} =
    CUDA.capability(CUDA.device()) < v"7" ? 255 : Int(R)

# A sub-block of a power of two threads is halved until it holds MIN_THREADS_PER_SUBBLOCK
# threads, which are partitioned into single threads. Any other sub-block holds a multiple
# of the warp size and is partitioned into warps. Either way, every sub-block stays aligned
# with the lanes of a warp, as thread_rank and synchronize below require.
@inline DataLayouts.partition(::ThisSubBlock{N, B, R}) where {N, B, R} =
    N <= MIN_THREADS_PER_SUBBLOCK ? DataLayouts.ThisThread() :
    ispow2(N) ? ThisSubBlock{N ÷ 2, B, R}() : ThisSubBlock{THREADS_PER_WARP, B, R}()
@inline DataLayouts.num_threads(::ThisSubBlock{N}) where {N} = N % UInt32
@inline DataLayouts.static_num_threads(::ThisSubBlock{N}) where {N} = N

# A sub-block of a power of two threads holds consecutive ranks of its block (or warp), so
# its ranks are remainders. Any other sub-block fills its block (see
# max_subblock_launch_threads) and keeps the block's ranks. In a loop with a register cap, a
# sub-block reads its rank with an opaque instruction. This makes every statement of a fused
# column loop (e.g., in a FieldMatrixSolver) recompute its addresses instead of keeping them
# in registers. Other loops reuse ranks (e.g., in every level of nested stencils).
@inline function DataLayouts.thread_rank(::ThisSubBlock{N, <:Any, R}) where {N, R}
    N == THREADS_PER_WARP && !R && return CUDA.laneid() % UInt32
    rank =
        R ?
        LLVM.Interop.@asmcall("mov.u32 \$0, %tid.x;", "=r", true, UInt32, Tuple{}) +
        one(UInt32) :
        DataLayouts.thread_rank(N > THREADS_PER_WARP ? ThisBlock() : ThisWarp())
    return ispow2(N) ? rem(rank - one(rank), N % UInt32) + one(rank) : rank
end
DataLayouts.with_register_cap(::ThisSubBlock{N, B}, ::Val{R}) where {N, B, R} =
    ThisSubBlock{N, B, R isa Integer}()
# Synchronize only the calling thread's active sub-warp lanes when `N <= THREADS_PER_WARP`,
# matching CUDA's `__syncwarp(mask)` contract that every non-exited lane named in `mask`
# execute the same barrier. Sibling sub-warps sharing a warp thus remain independent under
# partial warps and divergent barrier counts.
@inline DataLayouts.synchronize(scope::ThisSubBlock{N}) where {N} =
    N > THREADS_PER_WARP ? DataLayouts.synchronize(ThisBlock()) :
    CUDA.sync_warp(subwarp_lanes(scope))

# Largest block that a slice loop assigning every slice to this subscope may be launched
# with; the launch keeps every block to whole sub-blocks (see the granularity of
# launch_configuration in _foreach_slice).
#
# ONE WIDE SUB-BLOCK PER BLOCK. A sub-block of at most a warp has a barrier of
# its own (sync_warp), independent of every other warp in the block, so a
# block may hold as many such sub-blocks as its threads allow (the shared memory of
# every sub-block is sized by the number of sub-blocks a block is launched with; see
# scoped_static_array). A wider sub-block has no barrier of its own and is synchronized with
# the block-wide sync_threads instead (see synchronize(::ThisSubBlock) above),
# so a block must hold exactly one of them: two sub-blocks in one block are
# given consecutive ranks by subscope_indices, which hands rank r the strided
# subset r:n:num_slices of the loop's slices, and those subsets differ in
# length by one whenever num_slices is not a multiple of n. The sub-block with
# the extra slice then
# reaches that round's barriers after its neighbours have already returned from
# the kernel, and sync_threads reached by only part of a block is undefined
# behavior. Giving each wide sub-block a block of its own makes the block-wide
# barrier exactly the sub-block's barrier, and makes subscope_rank(scope,
# ThisBlock()) always one.
@inline max_subblock_launch_threads(::ThisSubBlock{N}) where {N} =
    N > THREADS_PER_WARP ? N : MAX_WARPS_PER_BLOCK * THREADS_PER_WARP

# The levels of shared memory per thread for sub-blocks of N threads on the device (see
# shmem_level_bytes): :medium keeps shared memory from limiting occupancy, and :large from
# limiting it below half (see occupancy_shmem_per_thread); :max is the most that a kernel
# can be launched with per block after opting in (see launch_configuration), divided among
# the threads of a block, which holds at least a warp of narrow sub-blocks that share its
# memory.
device_shmem_level_bytes(level, N) =
    level == :medium ? occupancy_shmem_per_thread(N, 1 // 1) :
    level == :large ? occupancy_shmem_per_thread(N, 1 // 2) :
    level == :max ?
    fld(device_attributes().max_shmem_per_block_optin, max(N, THREADS_PER_WARP)) :
    throw(ArgumentError(DataLayouts.invalid_shmem_level_string(Val(level))))

# Bytes of shared memory per thread that keep shared memory from limiting the occupancy of a
# kernel whose slices are sub-blocks of N threads below the given fraction of full
# occupancy, unless registers already do: the memory of a multiprocessor, divided among the
# blocks it runs at that occupancy (each holding one wide sub-block, or 1024 threads of
# narrow ones; see max_subblock_launch_threads), less what the driver reserves for each
# block. The :medium level at full occupancy (66 bytes for 64 threads on an A100) and the
# :large level at half (148 bytes); a block of narrow sub-blocks is at most half of a
# multiprocessor's threads, so its :large level is the memory of one block (163 bytes).
function occupancy_shmem_per_thread(N, fraction)
    (; max_shmem_per_sm, max_threads_per_sm, max_blocks_per_sm, reserved_shmem_per_block) =
        device_attributes()
    block_threads = N > THREADS_PER_WARP ? N : MAX_WARPS_PER_BLOCK * THREADS_PER_WARP
    full_blocks = min(max_blocks_per_sm, max_threads_per_sm ÷ block_threads)
    blocks = max(1, fld(full_blocks * numerator(fraction), denominator(fraction)))
    return fld(fld(max_shmem_per_sm, blocks) - reserved_shmem_per_block, block_threads)
end

# One region of dynamic shared memory per sub-block (or one for a block), holding the
# allocations of the sub-block at their offsets. Co-live allocations have different offsets
# (see the buffer reuse invariant in Operators.apply_operator), and every allocation
# synchronizes its scope, which retires the allocations of its region that it overlaps. The
# regions are disjoint whatever their allocations, since the sub-blocks of a block can be in
# different warps, whose barriers (sync_warp) do not order each other's accesses. The bounds
# check against the launched bytes holds when the level check passes, so it is skipped.
@inline function DataLayouts.scoped_static_array(
    scope::ThisCooperativeGroup,
    ::Type{T},
    dims,
    ::Val{offset} = Val(0),
) where {T, offset}
    bytes = aligned_buffer_bytes(prod(dims) * sizeof(T))
    check_shmem_level(scope, Val(aligned_buffer_bytes(offset) + bytes))
    first_byte = region_first_byte(scope) + UInt32(aligned_buffer_bytes(offset))
    DataLayouts.synchronize(scope)
    return @inbounds CUDA.CuDynamicSharedArray(T, (dims...,), first_byte)
end

# Byte alignment of every array in dynamic shared memory (see scoped_static_array above),
# and the bytes that an array of the given bytes occupies at it. The single definition that
# the host-side byte accounting of Operators (through DataLayouts.scoped_buffer_bytes) and
# the device-side allocations use, so that the offsets computed on the host match the
# device's layout. The alignment is a function because Julia 1.11 does not fold the bytes
# of a loop's buffers through a global constant (see slices_required_shared_memory).
@inline buffer_alignment() = 32
@inline aligned_buffer_bytes(bytes) = cld(bytes, buffer_alignment()) * buffer_alignment()
@inline DataLayouts.scoped_buffer_bytes(::ThisCooperativeGroup, bytes) =
    aligned_buffer_bytes(bytes)

# First byte of the region of a sub-block (the r-th in its block) in the block's dynamic
# shared memory: the bytes of the sub-blocks before it, rounded down to the buffer
# alignment. The regions are tiled by rounding the cumulative bytes, rather than by a stride
# of region_bytes, so that the two regions of a halved sub-block (see partition) tile their
# parent's region.
@inline region_first_byte(::ThisBlock) = UInt32(0)
@inline function region_first_byte(scope::ThisSubBlock{N, B}) where {N, B}
    region = DataLayouts.subscope_rank(scope, ThisBlock())
    alignment = UInt32(buffer_alignment())
    return fld((region - one(region)) * UInt32(N * B), alignment) * alignment
end

# Bytes of the region of every sub-block of N threads at B bytes per thread, which its
# allocations have to fit in (see check_shmem_level and total_buffer_limit): a region's
# first byte is rounded down to the alignment, so a region holds this many bytes at least.
@inline region_bytes(N, B) = fld(N * B, buffer_alignment()) * buffer_alignment()

# An allocation that does not fit in the region of its sub-block fails to compile, with an
# error that names the bytes it needs (see launch_slice_loop, which reports it). Values that
# can be recomputed are never allocated beyond the level (see Operators.caches_values), so
# this is reached by buffers that cannot be, like those of spectral element operators and
# of register temporaries read at neighboring points. Block allocations are sized by their
# launches instead (see DynamicShmem).
@inline check_shmem_level(::ThisBlock, _) = nothing
@generated function check_shmem_level(
    ::ThisSubBlock{N, B},
    ::Val{bytes},
) where {N, B, bytes}
    bytes <= region_bytes(N, B) && return :(nothing)
    name = Symbol("$(SHMEM_LEVEL_ERROR)_$(bytes)_bytes")
    return :(ccall($(QuoteNode(name)), Cvoid, ()))
end
const SHMEM_LEVEL_ERROR = "climacore_shared_memory_exceeds_level"

DataLayouts.total_buffer_limit(::Union{ThisHost, ThisKernel}) = typemax(Int)
DataLayouts.total_buffer_limit(::ThisBlock) = MAX_SHMEM_PER_BLOCK
@inline DataLayouts.total_buffer_limit(::ThisSubBlock{N, B}) where {N, B} =
    region_bytes(N, B)

DataLayouts.optional_buffer_scope(::ThisSubBlock{N, <:Any, R}) where {N, R} =
    ThisSubBlock{N, shmem_level_bytes(Val(:large), Val(N)), R}()

# A GPU thread keeps the factors of its column's solves in local memory when they take at
# most 4 KB, and the threads of a block solve the columns whose factors take more.
DataLayouts.max_bytes_per_thread(::Union{ThisHost, ThisKernel, ThisCooperativeGroup}) = 4096

# The threads of a warp read different columns, so a GPU thread that solves a column on its
# own loads the column's values into local memory in one loop, rather than at every step of
# the solve.
DataLayouts.copies_column_values(::ThisHost) = true

# The last sub-block in a block may be only partially filled, so its active
# thread count is computed from the block's total. This is not the same as using
# CUDA.active_mask, which may be inconsistent across the lanes of a warp (see
# https://stackoverflow.com/questions/54055195).
@inline num_active_threads(scope) = DataLayouts.num_threads(scope)
@inline function num_active_threads(scope::ThisSubBlock)
    max_active_threads = DataLayouts.num_threads(scope)
    block_offset = (DataLayouts.subscope_rank(scope, ThisBlock()) - 1) * max_active_threads
    return clamp(DataLayouts.num_threads(ThisBlock()) - block_offset, 0, max_active_threads)
end

# Mask of the active lanes in the calling thread's sub-warp. Requires
# `N <= THREADS_PER_WARP` and `ispow2(N)` (callers guard `N > THREADS_PER_WARP`).
@inline function subwarp_lanes(::ThisSubBlock{N}) where {N}
    lane_index = DataLayouts.thread_rank(ThisWarp()) - one(UInt32)
    lanes =
        N == THREADS_PER_WARP ? CUDA.FULL_MASK :
        ((one(UInt32) << N) - one(UInt32)) << (lane_index & ~UInt32(N - 1))
    return lanes & (CUDA.FULL_MASK >> (THREADS_PER_WARP - num_active_threads(ThisWarp())))
end

Adapt.@adapt_structure DataLayouts.StridedCartesianIndices

# Point loops must not run under @simd, whose loop restructuring makes kernels
# measurably slower: with bounds checks forced, it inflates the launch latency
# by ~20% (the per-point index conversion is repeated multiple times per loop).
DataLayouts.simd_over_indices(::DataLayouts.StridedCartesianIndices) = false
# @simd would count positions in the strided subsets of device threads, dividing out their
# length (see DataLayouts.index_positions); host StridedRange{Int}s keep it to vectorize.
DataLayouts.simd_over_indices(::DataLayouts.StridedRange{UInt32}) = false
DataLayouts.simd_over_indices(::SubArray{<:Any, 1, <:DataLayouts.ActiveIndices}) = false
DataLayouts.simd_over_indices(::DataLayouts.ActiveIndices) = false

@inline function DataLayouts.subscope_index_view(
    ::Union{ThisKernel, ThisCooperativeGroup},
    indices::CartesianIndices{N},
    view_range,
) where {N}
    return DataLayouts.StridedCartesianIndices(indices, view_range)
end

Base.@propagate_inbounds function DataLayouts.subscope_index_view(
    ::Union{ThisKernel, ThisCooperativeGroup},
    indices::DataLayouts.StridedCartesianIndices,
    view_range,
)
    new_range = indices.view_range[view_range]
    return DataLayouts.StridedCartesianIndices(indices.indices, new_range)
end

Base.@propagate_inbounds function DataLayouts.subscope_index_view(
    ::Union{ThisKernel, ThisCooperativeGroup},
    indices::DataLayouts.ActiveColumnIndices,
    view_range,
)
    return DataLayouts.ActiveColumnIndices(indices.mask, indices.indices[view_range])
end

Base.@propagate_inbounds function DataLayouts.subscope_index_view(
    ::Union{ThisKernel, ThisCooperativeGroup},
    indices::DataLayouts.ActivePointIndices{Nv},
    view_range,
) where {Nv}
    return DataLayouts.ActivePointIndices{Nv}(indices.mask, indices.indices[view_range])
end

# A unit range indexed at the positions in view_range is the same range of
# positions shifted by its offset, which is zero for the Base.OneTo ranges
# returned by eachindex.
@inline function DataLayouts.subscope_index_view(
    ::Union{ThisKernel, ThisCooperativeGroup},
    indices::AbstractUnitRange,
    view_range,
)
    @boundscheck checkbounds(indices, view_range)
    return @inbounds indices[view_range]
end

# The aligned bytes of a layout in an array from scoped_static_array, computed from its type
# alone (the parent array's type, its base type, and the inferred size), so that the Val folds.
@inline function DataLayouts.shared_buffer_bytes(data::DataLayouts.DataLayout)
    A = DataLayouts.parent_type(data)
    is_shared = A <: CUDA.CuDeviceArray{<:Any, <:Any, CUDA.AS.Shared}
    (is_shared && DataLayouts.has_inferred_size(data)) || return Val(0)
    Nf = DataLayouts.num_basetypes(eltype(A), eltype(data))
    bytes = sizeof(eltype(A)) * Nf * unrolled_prod(DataLayouts.inferred_size(data))
    return Val(aligned_buffer_bytes(bytes))
end
