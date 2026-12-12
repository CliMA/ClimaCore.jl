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
    (; ghost_data, ghost_vertex_nodes, ghost_face_nodes)::Topologies.DSSBuffer,
    data::DataLayouts.VIJHWithF,
    (; ghost_vertices, ghost_vertex_offset)::Topologies.Topology2D,
    local_geometry,
    dss_weights,
)
    perimeter = Topologies.Perimeter2D(size(data, 2))
    Nv = DataLayouts.nlevels(data)
    nghostvertices = length(ghost_vertex_offset) - 1
    nfacenodes = size(ghost_face_nodes, 1)
    nitems = Nv * (nghostvertices + nfacenodes)
    iszero(nitems) && return nothing
    auto_launch!(
        (
            ghost_data,
            data,
            local_geometry,
            dss_weights,
            ghost_vertices,
            ghost_vertex_offset,
            ghost_vertex_nodes,
            ghost_face_nodes,
        );
        dss_config(nitems)...,
    ) do ghost_data,
    data,
    local_geometry,
    dss_weights,
    vertices,
    vertex_offset,
    vertex_nodes,
    face_nodes
        gidx = DataLayouts.thread_rank(ThisKernel())
        @inbounds if gidx <= Nv * nghostvertices
            (v, vertex_index) = CartesianIndices((Nv, nghostvertices))[gidx].I
            # Accumulate in a loop, starting at zero.
            sum_data = zero(eltype(ghost_data))
            for offset in vertex_offset[vertex_index]:(vertex_offset[vertex_index + 1] - 1)
                (isghost, h, vert) = vertices[offset]
                isghost && continue
                I = Topologies.vertex_data_index(perimeter, (h, vert), v)
                sum_data += Topologies.dss_transform(data, local_geometry, dss_weights, I)
            end
            ghost_data[v, 1, 1, vertex_nodes[vertex_index]] = sum_data
        elseif gidx <= nitems
            (v, n) = CartesianIndices((Nv, nfacenodes))[gidx - Nv * nghostvertices].I
            (node, h, p) = (face_nodes[n, 1], face_nodes[n, 2], face_nodes[n, 3])
            I = CartesianIndex(v, perimeter[p]..., h)
            ghost_data[v, 1, 1, node] =
                Topologies.dss_transform(data, local_geometry, dss_weights, I)
        end
        nothing
    end
end

function Topologies.dss_untransform_ghost!(
    ::ClimaComms.CUDADevice,
    (; ghost_data, ghost_vertex_nodes, ghost_face_nodes)::Topologies.DSSBuffer,
    data::DataLayouts.VIJHWithF,
    (; ghost_vertices, ghost_vertex_offset)::Topologies.Topology2D,
    local_geometry,
)
    perimeter = Topologies.Perimeter2D(size(data, 2))
    Nv = DataLayouts.nlevels(data)
    nghostvertices = length(ghost_vertex_offset) - 1
    nfacenodes = size(ghost_face_nodes, 1)
    nitems = Nv * (nghostvertices + nfacenodes)
    iszero(nitems) && return nothing
    auto_launch!(
        (
            ghost_data,
            data,
            local_geometry,
            ghost_vertices,
            ghost_vertex_offset,
            ghost_vertex_nodes,
            ghost_face_nodes,
        );
        dss_config(nitems)...,
    ) do ghost_data, data, local_geometry, vertices, vertex_offset, vertex_nodes, face_nodes
        gidx = DataLayouts.thread_rank(ThisKernel())
        T = eltype(data)
        @inbounds if gidx <= Nv * nghostvertices
            (v, vertex_index) = CartesianIndices((Nv, nghostvertices))[gidx].I
            sum_data = ghost_data[v, 1, 1, vertex_nodes[vertex_index]]
            for offset in vertex_offset[vertex_index]:(vertex_offset[vertex_index + 1] - 1)
                (isghost, h, vert) = vertices[offset]
                isghost && continue
                I = Topologies.vertex_data_index(perimeter, (h, vert), v)
                data[I] = Topologies.dss_untransform(T, sum_data, local_geometry, I)
            end
        elseif gidx <= nitems
            (v, n) = CartesianIndices((Nv, nfacenodes))[gidx - Nv * nghostvertices].I
            (node, h, p) = (face_nodes[n, 1], face_nodes[n, 2], face_nodes[n, 3])
            I = CartesianIndex(v, perimeter[p]..., h)
            data[I] =
                Topologies.dss_untransform(T, ghost_data[v, 1, 1, node], local_geometry, I)
        end
        nothing
    end
end

# Enqueues the copy without synchronizing; the caller synchronizes once after
# filling all send buffers, before MPI reads them on its own stream.
function Topologies.fill_send_buffer!(
    ::ClimaComms.CUDADevice,
    (; ghost_data, send_nodes, send_data, buf_offset)::Topologies.DSSBuffer,
)
    Nv = DataLayouts.nlevels(ghost_data)
    Nf = DataLayouts.ncomponents(ghost_data)
    nsend = length(send_nodes)
    nitems = Nv * nsend
    iszero(nitems) && return nothing
    auto_launch!(
        (ghost_data, send_data, send_nodes, buf_offset);
        dss_config(nitems)...,
    ) do ghost_data, send_data, send_nodes, buf_offset
        gidx = DataLayouts.thread_rank(ThisKernel())
        @inbounds if gidx <= nitems
            (v, send_index) = CartesianIndices((Nv, nsend))[gidx].I
            item = ghost_data[v, 1, 1, send_nodes[send_index]]
            buffer_index = buf_offset[send_index] + (v - 1) * Nf + 1
            DataLayouts.set_struct!(send_data, item, buffer_index, Val(1))
        end
        nothing
    end
end

# Each thread handles one level of one ghost node. It adds the receive rows of that node in
# ascending order, which is the order of the CPU loop. The result is therefore
# deterministic. It matches the CPU result bitwise, even where several processes send to one
# node.
function Topologies.load_from_recv_buffer!(
    ::ClimaComms.CUDADevice,
    (;
        ghost_data,
        recv_data,
        buf_offset,
        recv_node_offset,
        recv_node_rows,
    )::Topologies.DSSBuffer,
)
    Nv = DataLayouts.nlevels(ghost_data)
    Nf = DataLayouts.ncomponents(ghost_data)
    nnodes = length(recv_node_offset) - 1
    nitems = Nv * nnodes
    iszero(nitems) && return nothing
    auto_launch!(
        (ghost_data, recv_data, buf_offset, recv_node_offset, recv_node_rows);
        dss_config(nitems)...,
    ) do ghost_data, recv_data, buf_offset, recv_node_offset, recv_node_rows
        gidx = DataLayouts.thread_rank(ThisKernel())
        @inbounds if gidx <= nitems
            T = eltype(ghost_data)
            (v, node) = CartesianIndices((Nv, nnodes))[gidx].I
            sum_data = ghost_data[v, 1, 1, node]
            for n in recv_node_offset[node]:(recv_node_offset[node + 1] - 1)
                buffer_index = buf_offset[recv_node_rows[n]] + (v - 1) * Nf + 1
                sum_data += DataLayouts.get_struct(recv_data, T, buffer_index, Val(1))
            end
            ghost_data[v, 1, 1, node] = sum_data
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
