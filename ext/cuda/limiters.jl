import ClimaCore.Limiters:
    QuasiMonotoneLimiter,
    compute_element_bounds!,
    compute_neighbor_bounds_local!,
    compute_neighbor_bounds_ghost!,
    compute_neighbor_bounds_slab!,
    apply_limiter!,
    apply_limit_slab!,
    PositivityLimiter,
    apply_positivity_slab!,
    VerticalMassBorrowingLimiter,
    column_massborrow!
import ClimaCore: DataLayouts, Spaces, Topologies, Fields
using CUDA

function config_threadblock(Nv, Nh)
    nitems = Nv * Nh
    nthreads = min(256, nitems)
    nblocks = cld(nitems, nthreads)
    return (nthreads, nblocks)
end

function compute_element_bounds!(
    limiter::QuasiMonotoneLimiter,
    ρq,
    ρ,
    dev::ClimaComms.CUDADevice,
)
    ρ_values = Base.broadcastable(Fields.field_values(ρ))
    ρq_values = Base.broadcastable(Fields.field_values(ρq))
    (Nv, _, _, Nh) = size(ρ_values)
    nthreads, nblocks = config_threadblock(Nv, Nh)

    args = (limiter.q_bounds, ρq_values, ρ_values)
    auto_launch!(
        compute_element_bounds_kernel!,
        args;
        threads_s = nthreads,
        blocks_s = nblocks,
    )
    call_post_op_callback() &&
        post_op_callback(limiter.q_bounds, limiter, ρq, ρ, dev)
    return nothing
end


function compute_element_bounds_kernel!(q_bounds, ρq, ρ)
    (Nv, Ni, Nj, Nh) = size(ρ)
    n = (Nv, Nh)
    tidx = thread_index()
    @inbounds if 1 <= tidx <= prod(n)
        (v, h) = DataLayouts.cartesian_index_from_linear(n, tidx).I
        local q_min, q_max
        slab_ρq = slab(ρq, v, h)
        slab_ρ = slab(ρ, v, h)
        for j in 1:Nj
            for i in 1:Ni
                q = slab_ρq[1, i, j, 1] / slab_ρ[1, i, j, 1]
                if i == 1 && j == 1
                    q_min = q
                    q_max = q
                else
                    q_min = min(q_min, q)
                    q_max = max(q_max, q)
                end
            end
        end
        slab_q_bounds = slab(q_bounds, v, h)
        slab_q_bounds[1] = q_min
        slab_q_bounds[2] = q_max
    end
    return nothing
end

# The data from which the kernel finds the local neighbors of an element.
# `Topologies.local_neighboring_elements` cannot run in the kernel for an interval,
# because an `IntervalTopology` keeps only its boundaries on the device.
neighbor_data(topology::Topologies.Topology2D) = (;
    elems = topology.local_neighbor_elem,
    offsets = topology.local_neighbor_elem_offset,
)
neighbor_data(topology::Topologies.IntervalTopology) = (;
    nelems = Topologies.nlocalelems(topology),
    periodic = Topologies.isperiodic(topology),
)

@inline neighboring_elements((; elems, offsets)::NamedTuple{(:elems, :offsets)}, h) =
    @inbounds view(elems, offsets[h]:(offsets[h + 1] - 1))
# At a boundary, the element itself replaces the missing neighbor.
@inline function neighboring_elements(
    (; nelems, periodic)::NamedTuple{(:nelems, :periodic)},
    h,
)
    (left_of_first, right_of_last) = periodic ? (nelems, 1) : (1, nelems)
    return (
        ifelse(h == 1, left_of_first, h - 1),
        ifelse(h == nelems, right_of_last, h + 1),
    )
end

function compute_neighbor_bounds_local!(
    limiter::QuasiMonotoneLimiter,
    ρ,
    dev::ClimaComms.CUDADevice,
)
    (; q_bounds, q_bounds_nbr) = limiter
    neighbors = neighbor_data(Spaces.topology(axes(ρ)))
    launch_neighbor_bounds!(q_bounds_nbr, q_bounds, q_bounds, neighbors)
    call_post_op_callback() &&
        post_op_callback(q_bounds_nbr, limiter, ρ, dev)
    return nothing
end

function compute_neighbor_bounds_ghost!(
    limiter::QuasiMonotoneLimiter,
    topology::Topologies.AbstractTopology,
    dev::ClimaComms.CUDADevice,
)
    (; q_bounds_nbr, ghost_buffer) = limiter
    if ghost_buffer isa Topologies.GhostBuffer
        neighbors = (;
            elems = topology.ghost_neighbor_elem,
            offsets = topology.ghost_neighbor_elem_offset,
        )
        launch_neighbor_bounds!(
            q_bounds_nbr,
            q_bounds_nbr,
            ghost_buffer.recv_data,
            neighbors,
        )
    end
    call_post_op_callback() &&
        post_op_callback(limiter.q_bounds_nbr, limiter, topology, dev)
    return nothing
end

# Set `q_bounds_nbr` in each element to the min and max of `q_bounds` in the element,
# and of `source_bounds` in its `neighbors`.
function launch_neighbor_bounds!(q_bounds_nbr, q_bounds, source_bounds, neighbors)
    (Nv, _, _, Nh) = size(q_bounds_nbr)
    nthreads, nblocks = config_threadblock(Nv, Nh)
    args = (
        q_bounds_nbr,
        Base.broadcastable(q_bounds),
        Base.broadcastable(source_bounds),
        neighbors,
    )
    auto_launch!(
        neighbor_bounds_kernel!,
        args;
        threads_s = nthreads,
        blocks_s = nblocks,
    )
    return nothing
end

function neighbor_bounds_kernel!(q_bounds_nbr, q_bounds, source_bounds, neighbors)
    (Nv, _, _, Nh) = size(q_bounds_nbr)
    n = (Nv, Nh)
    tidx = thread_index()
    @inbounds if 1 <= tidx <= prod(n)
        (v, h) = DataLayouts.cartesian_index_from_linear(n, tidx).I
        compute_neighbor_bounds_slab!(
            q_bounds_nbr,
            q_bounds,
            source_bounds,
            neighboring_elements(neighbors, h),
            v,
            h,
        )
    end
    return nothing
end

function apply_limiter!(
    ρq::Fields.Field,
    ρ::Fields.Field,
    limiter::QuasiMonotoneLimiter,
    dev::ClimaComms.CUDADevice;
    warn::Bool = true,
)
    ρq_data = Fields.field_values(ρq)
    (Nv, _, _, Nh) = size(ρq_data)
    WJ = Spaces.local_geometry_data(axes(ρq)).WJ
    nthreads, nblocks = config_threadblock(Nv, Nh)
    args = (limiter.q_bounds_nbr, limiter.rtol, ρq_data, Fields.field_values(ρ), WJ)
    auto_launch!(
        apply_limiter_kernel!,
        args;
        threads_s = nthreads,
        blocks_s = nblocks,
    )
    call_post_op_callback() && post_op_callback(ρq, ρq, ρ, limiter, dev)
    return nothing
end

function apply_limiter_kernel!(q_bounds_nbr, rtol, ρq_data, ρ_data, WJ_data)
    (Nv, _, _, Nh) = size(ρq_data)
    n = (Nv, Nh)
    tidx = thread_index()
    @inbounds if 1 <= tidx <= prod(n)
        (v, h) = DataLayouts.cartesian_index_from_linear(n, tidx).I
        # Convergence statistics are discarded on GPUs (no warning on failure).
        apply_limit_slab!(
            slab(ρq_data, v, h),
            slab(ρ_data, v, h),
            slab(WJ_data, v, h),
            slab(q_bounds_nbr, v, h),
            rtol,
        )
    end
    return nothing
end

function apply_limiter!(
    states::Tuple,
    aux,
    lim::PositivityLimiter,
    dev::ClimaComms.CUDADevice,
)
    dstates = map(Fields.field_values, states)
    (Nv, _, _, Nh) = size(first(dstates))
    nthreads, nblocks = config_threadblock(Nv, Nh)
    args = (
        lim,
        dstates,
        aux === nothing ? nothing : Fields.field_values(aux),
        Spaces.local_geometry_data(axes(first(states))).WJ,
    )
    auto_launch!(
        apply_positivity_limiter_kernel!,
        args;
        threads_s = nthreads,
        blocks_s = nblocks,
    )
    # Once per state: the callback inspects one `Field` result.
    call_post_op_callback() &&
        foreach(s -> post_op_callback(s, s, aux, lim, dev), states)
    return nothing
end

function apply_positivity_limiter_kernel!(
    lim::PositivityLimiter,
    dstates,
    daux,
    dWJ,
)
    (Nv, _, _, Nh) = size(first(dstates))
    n = (Nv, Nh)
    tidx = thread_index()
    @inbounds if 1 <= tidx <= prod(n)
        (v, h) = DataLayouts.cartesian_index_from_linear(n, tidx).I
        apply_positivity_slab!(
            lim,
            map(d -> @inbounds(slab(d, v, h)), dstates),
            daux === nothing ? nothing : slab(daux, v, h),
            slab(dWJ, v, h),
        )
    end
    return nothing
end

"""
    apply_limiter!(
        q::Fields.Field,
        ρ::Fields.Field,
        space,
        limiter::VerticalMassBorrowingLimiter,
        dev::ClimaComms.CUDADevice,
    )

Apply the `VerticalMassBorrowingLimiter` in place to the field `q` with density field `ρ`
on a CUDA device, launching one thread per column, tracer component, and node. Returns
`nothing`.
"""
function apply_limiter!(
    q::Fields.Field,
    ρ::Fields.Field,
    space,
    limiter::VerticalMassBorrowingLimiter,
    dev::ClimaComms.CUDADevice,
)
    q_data = Fields.field_values(q)
    Nf = DataLayouts.ncomponents(q_data)
    q_min = limiter.q_min
    (; J) = Fields.local_geometry_field(ρ)
    # J is the local Jacobian magnitude (determinant), which already represents
    # the volume element per unit horizontal area for column fields.
    # For shallow atmospheres: J ≈ Δz (units: m)
    # For deep atmospheres: J accounts for spherical geometry (units: m)
    (_, Ni, Nj, Nh) = size(q_data)
    ncols = Ni * Nj * Nh
    nthread_x = Ni * Nj
    nthread_y = Nf
    nthread_z = cld(64, nthread_x * nthread_y) # ensure block is at least 64 threads
    # threads x dim represents nodes within an element
    # threads y represents different tracers
    # Threads along z may represent different horizontal elements when needed to reach
    # 64 threads per block.
    # blocks x dim represents different horizontal elements
    nthreads = (nthread_x, nthread_y, nthread_z)
    nblocks = cld(ncols * Nf, prod(nthreads))

    args = (
        typeof(limiter),
        Fields.field_values(q),
        Fields.field_values(ρ),
        Fields.field_values(J),
        q_min,
    )
    auto_launch!(
        apply_limiter_kernel!,
        args;
        threads_s = nthreads,
        blocks_s = nblocks,
    )
    call_post_op_callback() && post_op_callback(q, ρ, limiter, dev)
    return nothing
end

function apply_limiter_kernel!(
    ::Type{LM},
    q_data,
    ρ_data,
    ΔV_data,
    q_min_tuple,
) where {LM <: VerticalMassBorrowingLimiter}
    (_, Ni, _, Nh) = size(q_data)
    j_idx, i_idx = divrem(CUDA.threadIdx().x - UInt32(1), Ni)
    j_idx += UInt32(1)
    i_idx += UInt32(1)
    f_idx = CUDA.threadIdx().y
    # each z in a block is a different element
    h_idx = CUDA.blockDim().z * (CUDA.blockIdx().x - UInt32(1)) + CUDA.threadIdx().z
    @inbounds if h_idx <= Nh
        q_min = q_min_tuple[f_idx]
        q_column_data = column(q_data, i_idx, j_idx, h_idx)
        ρ_column_data = column(ρ_data, i_idx, j_idx, h_idx)
        ΔV_column_data = column(ΔV_data, i_idx, j_idx, h_idx)
        # Use full-rank indices into the 5-D column parents; views at partial
        # indices reshape their parents, which cannot be compiled in kernels.
        column_massborrow!(
            (@view parent(q_column_data)[:, 1, 1, f_idx, 1]),
            (@view parent(ρ_column_data)[:, 1, 1, 1, 1]),
            (@view parent(ΔV_column_data)[:, 1, 1, 1, 1]),
            q_min,
        )
    end
    return
end
