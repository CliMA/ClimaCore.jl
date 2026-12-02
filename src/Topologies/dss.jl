"""
    DSSBuffer{T, G, D, A, B, O}

Buffers and index maps for the direct stiffness summation (DSS) of one data layout
with element type `T` on a [`Topology2D`](@ref). Construct with
`create_dss_buffer(data, topology, local_geometry = nothing, dss_weights = nothing)`,
or several at once, sharing one exchange, with [`create_dss_buffers`](@ref).

A ghost node is a node shared with other processes: the representative node of a
ghost vertex, or a node of a ghost face. A buffer stores values only at its ghost
nodes, which are numbered by the order of their elements and perimeter nodes. On a
single process, a buffer has no ghost nodes.

# Fields

  - `graph_context`: `ClimaComms` graph context for communication.
  - `ghost_data`: `DataLayout` with one element per ghost node, which holds the
    transformed and weighted values at that node (see [`dss_transform`](@ref)). For
    a ghost vertex, they are summed over its local nodes. The values that other
    processes send are then added to them.
  - `send_data`: Send buffer, an `AbstractVector{FT}`.
  - `recv_data`: Receive buffer, an `AbstractVector{FT}`.
  - `send_nodes`: Ghost node of each send-buffer row.
  - `recv_nodes`: Ghost node of each receive-buffer row, on the host. The device
    reduction uses `recv_node_offset` and `recv_node_rows` instead.
  - `buf_offset`: Offset (0-based) of each row in `send_data` and in `recv_data`.
    A row holds the values at all levels of one ghost node. The send and receive
    rows of each neighbor have the same layout.
  - `recv_node_offset`: Offsets into `recv_node_rows`, one per ghost node plus one,
    in compressed sparse row (CSR) form.
  - `recv_node_rows`: Receive-buffer rows grouped by ghost node, in ascending order
    within each group, so that the device reduction adds them in the order of the
    CPU loop.
  - `ghost_vertex_nodes`: Ghost node of the representative of each ghost vertex.
  - `ghost_face_nodes`: Matrix whose rows are the ghost node, the element `h`, and
    the perimeter node `p` of each node of a ghost face.
"""
struct DSSBuffer{T, G, D, A, B, O}
    graph_context::G
    ghost_data::D
    send_data::A
    recv_data::A
    send_nodes::O
    recv_nodes::Vector{Int}
    buf_offset::O
    recv_node_offset::O
    recv_node_rows::O
    ghost_vertex_nodes::O
    ghost_face_nodes::B
end

"""
    MultiDSSBuffer{G, BS}

DSS buffers for several fields that share one send buffer, one receive buffer, and
one `ClimaComms` graph context, so that their DSS sends one message per neighboring
process. Construct with `Spaces.create_dss_buffer(field1, field2, ...)` and use
with `Spaces.weighted_dss!((field1, field2, ...) => buffer)`.

# Fields

  - `graph_context`: The shared graph context, or `nothing` if no field needs one.
  - `buffers`: One [`DSSBuffer`](@ref) per field, or `nothing` for a field that
    needs no buffer (a discontinuous or 1D space).
"""
struct MultiDSSBuffer{G, BS <: Tuple}
    graph_context::G
    buffers::BS
end

create_dss_buffer(
    data::DataLayouts.VIJHWithF,
    topology::Topology2D,
    local_geometry = nothing,
    dss_weights = nothing,
) = only(create_dss_buffers(((data, topology, local_geometry, dss_weights),)))

"""
    create_dss_buffers(specs)

Create one [`DSSBuffer`](@ref) for each tuple
`(data, topology, local_geometry, dss_weights)` in `specs`. The buffers share one
send buffer, one receive buffer, and one graph context: the segment exchanged with
each neighbor holds the rows of all buffers for that neighbor, in the order of
`specs`. With one spec, the layout is that of a single
[`create_dss_buffer`](@ref).

The topologies must share their communications context and neighbors, and the
data must share their floating-point type.
"""
function create_dss_buffers(specs::Tuple)
    topology = specs[1][2]
    context = ClimaComms.context(topology)
    DA = ClimaComms.array_type(topology)
    # The closures below capture no types, since inference only knows a captured type as a
    # `DataType` or `UnionAll`.
    FT = eltype(parent(specs[1][1]))
    for (data, other, _, _) in specs
        eltype(parent(data)) == FT || error(
            "DSS buffers can only be combined for data of one floating-point type",
        )
        ClimaComms.context(other) === context &&
        other.neighbor_pids == topology.neighbor_pids ||
            error("DSS buffers can only be combined for topologies with the same \
                   communications context and neighbors")
    end
    if context isa ClimaComms.SingletonCommsContext
        # Names differ from the multi-process branch: a variable that a closure
        # captures and that is assigned twice is boxed, which defeats inference.
        singleton_context = ClimaComms.SingletonGraphContext(context)
        empty_data = FT[]
        return map(specs) do spec
            DSSBuffer{eltype(spec[1])}(
                singleton_context,
                dss_ghost_data(spec..., 0),
                empty_data,
                empty_data,
                Int[],
                Int[],
                Int[],
                [1],
                Int[],
                Int[],
                zeros(Int, 0, 3),
            )
        end
    end
    neighbor_pids = topology.neighbor_pids
    # The ghost nodes of each buffer are the distinct perimeter nodes `(h, p)` of its receive
    # rows, in ascending order. The send rows and the representative nodes of ghost vertices
    # are among them.
    node_maps = map(specs) do (data, topology, _, _)
        send_buf_idx, recv_buf_idx = compute_ghost_send_recv_idx(topology, size(data, 2))
        nodes, recv_node_offset, recv_node_rows = recv_targets(recv_buf_idx)
        node_index = Dict((nodes[n, 1], nodes[n, 2]) => n for n in axes(nodes, 1))
        node((h, p)) = node_index[(h, p)]
        ghost_vertex_nodes = map(Array(topology.repr_ghost_vertex)) do (h, vert)
            node((h, perimeter_vertex_node_index(vert)))
        end
        # Perimeter nodes 1 to 4 are vertices, so the others are nodes of ghost faces.
        face_nodes = filter(n -> nodes[n, 2] > 4, axes(nodes, 1))
        (;
            send_nodes = map(node, eachrow(send_buf_idx)),
            recv_nodes = map(node, eachrow(recv_buf_idx)),
            recv_node_offset,
            recv_node_rows,
            ghost_vertex_nodes,
            ghost_face_nodes = [face_nodes nodes[face_nodes, :]],
        )
    end
    ghost_datas = map(specs, node_maps) do spec, maps
        dss_ghost_data(spec..., length(maps.recv_node_offset) - 1)
    end
    # Rows per neighbor and row width (values per row) of each buffer. Each
    # neighbor's segment holds the rows of the first buffer, then of the second...
    rows_per_neighbor = map(specs) do (data, topology, _, _)
        topology.comm_vertex_lengths .+
        topology.comm_face_lengths .* (size(data, 2) - 2)
    end
    row_widths = map(ghost_datas) do ghost_data
        DataLayouts.nlevels(ghost_data) * DataLayouts.ncomponents(ghost_data)
    end
    field_lengths = map((rows, width) -> rows .* width, rows_per_neighbor, row_widths)
    buffer_lengths = sum(field_lengths)
    segment_starts = cumsum(buffer_lengths) .- buffer_lengths
    send_data = DA{FT}(undef, sum(buffer_lengths))
    recv_data = DA{FT}(undef, sum(buffer_lengths))
    graph_context = ClimaComms.graph_context(
        context,
        send_data,
        buffer_lengths,
        neighbor_pids,
        recv_data,
        buffer_lengths,
        neighbor_pids,
        persistent = true,
    )
    field_starts = ntuple(length(specs)) do f
        segment_starts .+ sum(field_lengths[1:(f - 1)]; init = zero(segment_starts))
    end
    return map(
        ghost_datas,
        specs,
        node_maps,
        rows_per_neighbor,
        row_widths,
        field_starts,
    ) do ghost_data, (data, topology, _, _), maps, rows, row_width, starts
        to_device = ClimaComms.array_type(topology)
        # Row r of neighbor k is at starts[k] + (r - first row of k) * row_width.
        buf_offset = Vector{Int}(undef, sum(rows))
        row = 0
        for (start, nrows) in zip(starts, rows), r in 1:nrows
            buf_offset[row += 1] = start + (r - 1) * row_width
        end
        DSSBuffer{eltype(data)}(
            graph_context,
            ghost_data,
            send_data,
            recv_data,
            to_device(maps.send_nodes),
            maps.recv_nodes,
            to_device(buf_offset),
            to_device(maps.recv_node_offset),
            to_device(maps.recv_node_rows),
            to_device(maps.ghost_vertex_nodes),
            to_device(maps.ghost_face_nodes),
        )
    end
end

DSSBuffer{T}(
    graph_context::G,
    ghost_data::D,
    send_data::A,
    recv_data::A,
    send_nodes::O,
    recv_nodes::Vector{Int},
    buf_offset::O,
    recv_node_offset::O,
    recv_node_rows::O,
    ghost_vertex_nodes::O,
    ghost_face_nodes::B,
) where {T, G, D, A, B, O} = DSSBuffer{T, G, D, A, B, O}(
    graph_context,
    ghost_data,
    send_data,
    recv_data,
    send_nodes,
    recv_nodes,
    buf_offset,
    recv_node_offset,
    recv_node_rows,
    ghost_vertex_nodes,
    ghost_face_nodes,
)

# Ghost data with `nnodes` ghost nodes for the DSS of `data` (see DSSBuffer). Its element
# type is that of `dss_transform` applied to `data`. Its count of elements is not a type
# parameter, since the number of ghost nodes differs between processes.
function dss_ghost_data(
    data::DataLayouts.VIJHWithF,
    topology::Topology2D,
    local_geometry,
    dss_weights,
    nnodes,
)
    DA = ClimaComms.array_type(topology)
    FT = eltype(parent(data))
    data_type = eltype(Base.broadcastable(data))
    W = isnothing(dss_weights) ? Nothing : eltype(dss_weights)
    T =
        isnothing(local_geometry) ? data_type :
        return_type(dss_transform, Tuple{data_type, eltype(local_geometry), W})
    return DataLayouts.layout_constructor(data, T; Ni = 1, Nj = 1, Nh = nothing)(
        DA{FT},
        nnodes,
    )
end

"""
    recv_targets(recv_buf_idx)

Group the rows of `recv_buf_idx` by the perimeter node `(h, p)` that they add to.
Returns the distinct nodes as a matrix with columns `h` and `p`, the CSR offsets of
each node's group, and the rows of all groups, in ascending order within each group.
"""
function recv_targets(recv_buf_idx::AbstractMatrix{Int})
    nrecv = size(recv_buf_idx, 1)
    keys = [(recv_buf_idx[r, 1], recv_buf_idx[r, 2], r) for r in 1:nrecv]
    rows = last.(sort!(keys))
    target(n) = (recv_buf_idx[rows[n], 1], recv_buf_idx[rows[n], 2])
    offsets = [n for n in 1:nrecv if n == 1 || target(n) != target(n - 1)]
    targets = Int[target(n)[i] for n in offsets, i in 1:2]
    push!(offsets, nrecv + 1)
    return targets, offsets, rows
end

Base.eltype(::DSSBuffer{T}) where {T} = T

"""
    dss_local_in_place!(device, data, topology, local_geometry, dss_weights)

Perform the DSS of `data` in place at the nodes of the local vertices and interior faces of
`topology`. At each such node, the values are transformed and weighted (see
[`dss_transform`](@ref)), summed, and transformed back (see [`dss_untransform`](@ref)). This
takes one pass and no DSS buffer, as `dss_1d!` does for an `IntervalTopology`.
[`dss_transform_ghost!`](@ref) and [`dss_untransform_ghost!`](@ref) handle the nodes of
ghost vertices and faces. The nodes on the boundary faces of a non-periodic domain keep
their values.

Part of [`ClimaCore.Spaces.weighted_dss!`](@ref) and [`dss!`](@ref).
"""
function dss_local_in_place!(
    ::ClimaComms.AbstractCPUDevice,
    data::DataLayouts.VIJHWithF,
    topology::Topology2D,
    local_geometry,
    dss_weights,
)
    T = eltype(data)
    perimeter = Perimeter2D(size(data, 2))
    (; local_vertices, local_vertex_offset) = topology
    @inbounds for vertex_index in 1:(length(local_vertex_offset) - 1), v in axes(data, 1)
        offsets =
            local_vertex_offset[vertex_index]:(local_vertex_offset[vertex_index + 1] - 1)
        I = vertex_data_index(perimeter, local_vertices[first(offsets)], v)
        sum_data = dss_transform(data, local_geometry, dss_weights, I)
        for offset in offsets[2:end]
            I = vertex_data_index(perimeter, local_vertices[offset], v)
            sum_data += dss_transform(data, local_geometry, dss_weights, I)
        end
        for offset in offsets
            I = vertex_data_index(perimeter, local_vertices[offset], v)
            data[I] = dss_untransform(T, sum_data, local_geometry, I)
        end
    end
    nfacedof = length(perimeter) ÷ 4 - 1
    @inbounds for (h1, face1, h2, face2, reversed) in interior_faces(topology)
        pr1 = perimeter_face_indices(face1, nfacedof, false)
        pr2 = perimeter_face_indices(face2, nfacedof, reversed)
        for (p1, p2) in zip(pr1, pr2), v in axes(data, 1)
            I1 = CartesianIndex(v, perimeter[p1]..., h1)
            I2 = CartesianIndex(v, perimeter[p2]..., h2)
            sum_data =
                dss_transform(data, local_geometry, dss_weights, I1) +
                dss_transform(data, local_geometry, dss_weights, I2)
            data[I1] = dss_untransform(T, sum_data, local_geometry, I1)
            data[I2] = dss_untransform(T, sum_data, local_geometry, I2)
        end
    end
end

"""
    dss_transform_ghost!(device, dss_buffer, data, topology, local_geometry, dss_weights)

Transform and weight the values of `data` at the ghost nodes of `dss_buffer` (see
[`dss_transform`](@ref)), and store them in `dss_buffer.ghost_data`. For each ghost vertex,
the sum over its local nodes is stored at its representative node. The send buffer is
loaded from these values, and the receive buffer is added to them.

Part of [`ClimaCore.Spaces.weighted_dss!`](@ref) and [`dss!`](@ref).
"""
function dss_transform_ghost!(
    ::ClimaComms.AbstractCPUDevice,
    (; ghost_data, ghost_vertex_nodes, ghost_face_nodes)::DSSBuffer,
    data::DataLayouts.VIJHWithF,
    topology::Topology2D,
    local_geometry,
    dss_weights,
)
    perimeter = Perimeter2D(size(data, 2))
    (; ghost_vertices, ghost_vertex_offset) = topology
    @inbounds for vertex_index in 1:(length(ghost_vertex_offset) - 1), v in axes(data, 1)
        sum_data = zero(eltype(ghost_data))
        for offset in
            ghost_vertex_offset[vertex_index]:(ghost_vertex_offset[vertex_index + 1] - 1)

            (isghost, h, vert) = ghost_vertices[offset]
            isghost && continue
            I = vertex_data_index(perimeter, (h, vert), v)
            sum_data += dss_transform(data, local_geometry, dss_weights, I)
        end
        ghost_data[v, 1, 1, ghost_vertex_nodes[vertex_index]] = sum_data
    end
    @inbounds for (node, h, p) in eachrow(ghost_face_nodes), v in axes(data, 1)
        I = CartesianIndex(v, perimeter[p]..., h)
        ghost_data[v, 1, 1, node] = dss_transform(data, local_geometry, dss_weights, I)
    end
end

"""
    dss_untransform_ghost!(device, dss_buffer, data, topology, local_geometry)

Transform the sums in `dss_buffer.ghost_data` back (see [`dss_untransform`](@ref)) and store
them in `data`. The sum at the representative node of each ghost vertex goes to every local
node of that vertex. The sum at each node of a ghost face goes to that node.

Part of [`ClimaCore.Spaces.weighted_dss!`](@ref) and [`dss!`](@ref).
"""
function dss_untransform_ghost!(
    ::ClimaComms.AbstractCPUDevice,
    (; ghost_data, ghost_vertex_nodes, ghost_face_nodes)::DSSBuffer,
    data::DataLayouts.VIJHWithF,
    topology::Topology2D,
    local_geometry,
)
    T = eltype(data)
    perimeter = Perimeter2D(size(data, 2))
    (; ghost_vertices, ghost_vertex_offset) = topology
    @inbounds for vertex_index in 1:(length(ghost_vertex_offset) - 1), v in axes(data, 1)
        sum_data = ghost_data[v, 1, 1, ghost_vertex_nodes[vertex_index]]
        for offset in
            ghost_vertex_offset[vertex_index]:(ghost_vertex_offset[vertex_index + 1] - 1)

            (isghost, h, vert) = ghost_vertices[offset]
            isghost && continue
            I = vertex_data_index(perimeter, (h, vert), v)
            data[I] = dss_untransform(T, sum_data, local_geometry, I)
        end
    end
    @inbounds for (node, h, p) in eachrow(ghost_face_nodes), v in axes(data, 1)
        I = CartesianIndex(v, perimeter[p]..., h)
        data[I] = dss_untransform(T, ghost_data[v, 1, 1, node], local_geometry, I)
    end
end

# The data index of vertex `vert` of element `h` at level `v`.
Base.@propagate_inbounds vertex_data_index(perimeter, (h, vert), v) =
    CartesianIndex(v, perimeter[perimeter_vertex_node_index(vert)]..., h)

"""
    fill_send_buffer!(device, dss_buffer)

Load the send buffer of `dss_buffer` from its `ghost_data`. Of each unique ghost vertex,
only the representative vertex is loaded. It holds the sum over the local nodes of that
vertex.

On a GPU, the copy is only enqueued. `ClimaComms.start` synchronizes the device
before it posts the sends, so a multi-field DSS fills all send buffers before one
synchronization.

Part of [`ClimaCore.Spaces.weighted_dss!`](@ref).
"""
function fill_send_buffer!(
    ::ClimaComms.AbstractCPUDevice,
    (; ghost_data, send_data, send_nodes, buf_offset)::DSSBuffer,
)
    Nf = DataLayouts.ncomponents(ghost_data)
    @inbounds for (row, node) in enumerate(send_nodes), v in axes(ghost_data, 1)
        buffer_index = buf_offset[row] + (v - 1) * Nf + 1
        DataLayouts.set_struct!(send_data, ghost_data[v, 1, 1, node], buffer_index, Val(1))
    end
end

"""
    load_from_recv_buffer!(device, dss_buffer)

Add the data in the receive buffer of `dss_buffer` to the corresponding ghost nodes in its
`ghost_data`. For ghost vertices, the data is added only to the representative vertices.
[`dss_untransform_ghost!`](@ref) then stores the sums at every local vertex of each unique
ghost vertex.

Part of [`ClimaCore.Spaces.weighted_dss!`](@ref).
"""
function load_from_recv_buffer!(
    ::ClimaComms.AbstractCPUDevice,
    (; ghost_data, recv_data, recv_nodes, buf_offset)::DSSBuffer,
)
    T = eltype(ghost_data)
    Nf = DataLayouts.ncomponents(ghost_data)
    @inbounds for (row, node) in enumerate(recv_nodes), v in axes(ghost_data, 1)
        buffer_index = buf_offset[row] + (v - 1) * Nf + 1
        ghost_data[v, 1, 1, node] +=
            DataLayouts.get_struct(recv_data, T, buffer_index, Val(1))
    end
end

"""
    dss!(data, topology)

Perform unweighted DSS of `data` in place: values at nodes shared between elements
are replaced by their sum. Returns `nothing`.
"""
function dss!(data::DataLayouts.VIJHWithF, topology::IntervalTopology)
    sizeof(eltype(data)) > 0 || return nothing
    device = ClimaComms.device(topology)
    dss_1d!(device, Base.broadcastable(data), topology)
    return nothing
end
function dss!(data::DataLayouts.VIJHWithF, topology::Topology2D)
    sizeof(eltype(data)) > 0 || return nothing
    device = ClimaComms.device(topology)
    dss_buffer = create_dss_buffer(data, topology)
    data = Base.broadcastable(data)
    dss_transform_ghost!(device, dss_buffer, data, topology, nothing, nothing)
    fill_send_buffer!(device, dss_buffer)
    # initiate communication (this synchronizes the device)
    ClimaComms.start(dss_buffer.graph_context)
    dss_local_in_place!(device, data, topology, nothing, nothing)
    ClimaComms.finish(dss_buffer.graph_context)
    load_from_recv_buffer!(device, dss_buffer)
    dss_untransform_ghost!(device, dss_buffer, data, topology, nothing)
    return nothing
end

dss_1d!(
    ::ClimaComms.AbstractCPUDevice,
    data::DataLayouts.VIJHWithF,
    topology::IntervalTopology,
    local_geometry = nothing,
    dss_weights = nothing,
) =
    @inbounds for h in axes(data, 4), v in axes(data, 1)
        h == size(data, 4) && (isperiodic(topology) || continue)
        I1 = CartesianIndex(v, size(data, 2), 1, h)
        I2 = CartesianIndex(v, 1, 1, h == size(data, 4) ? 1 : h + 1)
        sum_data =
            dss_transform(data, local_geometry, dss_weights, I1) +
            dss_transform(data, local_geometry, dss_weights, I2)
        data[I1] = dss_untransform(eltype(data), sum_data, local_geometry, I1)
        data[I2] = dss_untransform(eltype(data), sum_data, local_geometry, I2)
    end
