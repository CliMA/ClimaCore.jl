import ClimaCore: DataLayouts, Topologies

# Generic block-size cap; its callers are the DG volume and remapping kernels.
_max_threads_cuda() = 256

# The DSS perimeter kernels have their own cap (CLIMA_DSS_MAX_THREADS
# overrides it), so tuning DSS does not reconfigure the other kernels.
function dss_config(nitems)
    config = linear_partition(nitems, DSS_MAX_THREADS[])
    return (; threads_s = config.threads, blocks_s = config.blocks)
end

function Topologies.dss_local_in_place!(
    ::ClimaComms.CUDADevice,
    data::DataLayouts.VIJHWithF,
    (; local_vertices, local_vertex_offset, interior_faces)::Topologies.Topology2D,
    local_geometry,
    dss_weights,
)
    perimeter = Topologies.Perimeter2D(size(data, 2))
    Nv = DataLayouts.nlevels(data)
    nlocalvertices = length(local_vertex_offset) - 1
    nlocalfaces = length(interior_faces)
    nitems = Nv * (nlocalfaces + nlocalvertices)
    iszero(nitems) && return nothing
    auto_launch!(
        (
            data,
            local_geometry,
            dss_weights,
            local_vertices,
            local_vertex_offset,
            interior_faces,
        );
        dss_config(nitems)...,
    ) do data, local_geometry, dss_weights, vertices, vertex_offset, faces
        gidx = DataLayouts.thread_rank(ThisKernel())
        T = eltype(data)
        @inbounds if gidx <= Nv * nlocalvertices
            (v, vertex_index) = CartesianIndices((Nv, nlocalvertices))[gidx].I
            first_offset = vertex_offset[vertex_index]
            last_offset = vertex_offset[vertex_index + 1] - 1
            # Accumulate in a loop, starting at the first value.
            I = Topologies.vertex_data_index(perimeter, vertices[first_offset], v)
            sum_data = Topologies.dss_transform(data, local_geometry, dss_weights, I)
            for offset in (first_offset + 1):last_offset
                I = Topologies.vertex_data_index(perimeter, vertices[offset], v)
                sum_data += Topologies.dss_transform(data, local_geometry, dss_weights, I)
            end
            for offset in first_offset:last_offset
                I = Topologies.vertex_data_index(perimeter, vertices[offset], v)
                data[I] = Topologies.dss_untransform(T, sum_data, local_geometry, I)
            end
        elseif gidx <= nitems
            (v, face_index) =
                CartesianIndices((Nv, nlocalfaces))[gidx - Nv * nlocalvertices].I
            (h1, face1, h2, face2, reversed) = faces[face_index]
            nfacedof = length(perimeter) ÷ 4 - 1
            pr1 = Topologies.perimeter_face_indices(face1, nfacedof, false)
            pr2 = Topologies.perimeter_face_indices(face2, nfacedof, reversed)
            for (p1, p2) in zip(pr1, pr2)
                I1 = CartesianIndex(v, perimeter[p1]..., h1)
                I2 = CartesianIndex(v, perimeter[p2]..., h2)
                sum_data =
                    Topologies.dss_transform(data, local_geometry, dss_weights, I1) +
                    Topologies.dss_transform(data, local_geometry, dss_weights, I2)
                data[I1] = Topologies.dss_untransform(T, sum_data, local_geometry, I1)
                data[I2] = Topologies.dss_untransform(T, sum_data, local_geometry, I2)
            end
        end
        nothing
    end
end

function Topologies.dss_transform_ghost!(
    ::ClimaComms.CUDADevice,
    (; perimeter_data, recv_target_idx)::Topologies.DSSBuffer,
    data::DataLayouts.VIJHWithF,
    (; ghost_vertices, ghost_vertex_offset, repr_ghost_vertex)::Topologies.Topology2D,
    local_geometry,
    dss_weights,
)
    perimeter = Topologies.Perimeter2D(size(data, 2))
    Nv = DataLayouts.nlevels(data)
    nghostvertices = length(ghost_vertex_offset) - 1
    ntargets = size(recv_target_idx, 1)
    nitems = Nv * (nghostvertices + ntargets)
    iszero(nitems) && return nothing
    auto_launch!(
        (
            perimeter_data,
            data,
            local_geometry,
            dss_weights,
            ghost_vertices,
            ghost_vertex_offset,
            repr_ghost_vertex,
            recv_target_idx,
        );
        dss_config(nitems)...,
    ) do perimeter_data,
    data,
    local_geometry,
    dss_weights,
    vertices,
    vertex_offset,
    repr_vertex,
    targets
        gidx = DataLayouts.thread_rank(ThisKernel())
        @inbounds if gidx <= Nv * nghostvertices
            (v, vertex_index) = CartesianIndices((Nv, nghostvertices))[gidx].I
            # Accumulate in a loop, starting at zero.
            sum_data = zero(eltype(perimeter_data))
            for offset in vertex_offset[vertex_index]:(vertex_offset[vertex_index + 1] - 1)
                (isghost, h, vert) = vertices[offset]
                isghost && continue
                I = Topologies.vertex_data_index(perimeter, (h, vert), v)
                sum_data += Topologies.dss_transform(data, local_geometry, dss_weights, I)
            end
            (h, vert) = repr_vertex[vertex_index]
            p = Topologies.perimeter_vertex_node_index(vert)
            perimeter_data[v, p, 1, h] = sum_data
        elseif gidx <= nitems
            (v, target) = CartesianIndices((Nv, ntargets))[gidx - Nv * nghostvertices].I
            (h, p) = (targets[target, 1], targets[target, 2])
            # Topology2D keeps ghost_faces on the host. Their nodes are the receiving nodes
            # that are not vertices (perimeter nodes 1 to 4).
            if p > 4
                I = CartesianIndex(v, perimeter[p]..., h)
                perimeter_data[v, p, 1, h] =
                    Topologies.dss_transform(data, local_geometry, dss_weights, I)
            end
        end
        nothing
    end
end

function Topologies.dss_untransform_ghost!(
    ::ClimaComms.CUDADevice,
    (; perimeter_data, recv_target_idx)::Topologies.DSSBuffer,
    data::DataLayouts.VIJHWithF,
    (; ghost_vertices, ghost_vertex_offset, repr_ghost_vertex)::Topologies.Topology2D,
    local_geometry,
)
    perimeter = Topologies.Perimeter2D(size(data, 2))
    Nv = DataLayouts.nlevels(data)
    nghostvertices = length(ghost_vertex_offset) - 1
    ntargets = size(recv_target_idx, 1)
    nitems = Nv * (nghostvertices + ntargets)
    iszero(nitems) && return nothing
    auto_launch!(
        (
            perimeter_data,
            data,
            local_geometry,
            ghost_vertices,
            ghost_vertex_offset,
            repr_ghost_vertex,
            recv_target_idx,
        );
        dss_config(nitems)...,
    ) do perimeter_data, data, local_geometry, vertices, vertex_offset, repr_vertex, targets
        gidx = DataLayouts.thread_rank(ThisKernel())
        T = eltype(data)
        @inbounds if gidx <= Nv * nghostvertices
            (v, vertex_index) = CartesianIndices((Nv, nghostvertices))[gidx].I
            (h, vert) = repr_vertex[vertex_index]
            sum_data = perimeter_data[v, Topologies.perimeter_vertex_node_index(vert), 1, h]
            for offset in vertex_offset[vertex_index]:(vertex_offset[vertex_index + 1] - 1)
                (isghost, h, vert) = vertices[offset]
                isghost && continue
                I = Topologies.vertex_data_index(perimeter, (h, vert), v)
                data[I] = Topologies.dss_untransform(T, sum_data, local_geometry, I)
            end
        elseif gidx <= nitems
            (v, target) = CartesianIndices((Nv, ntargets))[gidx - Nv * nghostvertices].I
            (h, p) = (targets[target, 1], targets[target, 2])
            if p > 4
                I = CartesianIndex(v, perimeter[p]..., h)
                data[I] =
                    Topologies.dss_untransform(
                        T,
                        perimeter_data[v, p, 1, h],
                        local_geometry,
                        I,
                    )
            end
        end
        nothing
    end
end

# Enqueues the copy without synchronizing; the caller synchronizes once after
# filling all send buffers, before MPI reads them on its own stream.
function Topologies.fill_send_buffer!(
    ::ClimaComms.CUDADevice,
    (; perimeter_data, send_buf_idx, send_data, buf_offset)::Topologies.DSSBuffer,
)
    Nv = DataLayouts.nlevels(perimeter_data)
    Nf = DataLayouts.ncomponents(perimeter_data)
    nsend = size(send_buf_idx, 1)
    nitems = Nv * nsend
    iszero(nitems) && return nothing
    auto_launch!(
        (perimeter_data, send_data, send_buf_idx, buf_offset);
        dss_config(nitems)...,
    ) do perimeter_data, send_data, send_buf_idx, buf_offset
        gidx = DataLayouts.thread_rank(ThisKernel())
        @inbounds if gidx <= nitems
            (v, send_index) = CartesianIndices((Nv, nsend))[gidx].I
            # Avoid indexing with a colon, which would allocate in the kernel.
            (h, p) = (send_buf_idx[send_index, 1], send_buf_idx[send_index, 2])
            item = perimeter_data[v, p, 1, h]
            buffer_index = buf_offset[send_index] + (v - 1) * Nf + 1
            DataLayouts.set_struct!(send_data, item, buffer_index, Val(1))
        end
        nothing
    end
end

# One thread per level and receiving perimeter node adds that node's receive rows
# in ascending order, the order of the CPU loop, so the result is deterministic
# and matches the CPU bitwise even where several processes send to one node.
function Topologies.load_from_recv_buffer!(
    ::ClimaComms.CUDADevice,
    (;
        perimeter_data,
        recv_data,
        buf_offset,
        recv_target_idx,
        recv_target_offset,
        recv_target_rows,
    )::Topologies.DSSBuffer,
)
    Nv = DataLayouts.nlevels(perimeter_data)
    Nf = DataLayouts.ncomponents(perimeter_data)
    ntargets = size(recv_target_idx, 1)
    nitems = Nv * ntargets
    iszero(nitems) && return nothing
    auto_launch!(
        (
            perimeter_data,
            recv_data,
            buf_offset,
            recv_target_idx,
            recv_target_offset,
            recv_target_rows,
        );
        dss_config(nitems)...,
    ) do perimeter_data,
    recv_data,
    buf_offset,
    recv_target_idx,
    recv_target_offset,
    recv_target_rows
        gidx = DataLayouts.thread_rank(ThisKernel())
        @inbounds if gidx <= nitems
            T = eltype(perimeter_data)
            (v, target) = CartesianIndices((Nv, ntargets))[gidx].I
            (h, p) = (recv_target_idx[target, 1], recv_target_idx[target, 2])
            sum_data = perimeter_data[v, p, 1, h]
            for n in recv_target_offset[target]:(recv_target_offset[target + 1] - 1)
                buffer_index = buf_offset[recv_target_rows[n]] + (v - 1) * Nf + 1
                sum_data += DataLayouts.get_struct(recv_data, T, buffer_index, Val(1))
            end
            perimeter_data[v, p, 1, h] = sum_data
        end
        nothing
    end
end

function Topologies.dss_1d!(
    ::ClimaComms.CUDADevice,
    data::DataLayouts.VIJHWithF,
    topology::Topologies.IntervalTopology,
    local_geometry = nothing,
    dss_weights = nothing,
)
    Nv = DataLayouts.nlevels(data)
    Ni = DataLayouts.nquadpoints(data)
    Nh = DataLayouts.nelems(data)
    nfaces = Topologies.isperiodic(topology) ? Nh : Nh - 1
    nitems = Nv * nfaces
    iszero(nitems) && return nothing
    auto_launch!(
        (Base.broadcastable(data), local_geometry, dss_weights);
        dss_config(nitems)...,
    ) do data, local_geometry, dss_weights
        gidx = DataLayouts.thread_rank(ThisKernel())
        @inbounds if gidx <= nitems
            T = eltype(data)
            (v, h) = CartesianIndices((Nv, nfaces))[gidx].I
            I1 = CartesianIndex(v, Ni, 1, h)
            I2 = CartesianIndex(v, 1, 1, h == Nh ? 1 : h + 1)
            sum_data =
                Topologies.dss_transform(data, local_geometry, dss_weights, I1) +
                Topologies.dss_transform(data, local_geometry, dss_weights, I2)
            data[I1] = Topologies.dss_untransform(T, sum_data, local_geometry, I1)
            data[I2] = Topologies.dss_untransform(T, sum_data, local_geometry, I2)
        end
        nothing
    end
end
