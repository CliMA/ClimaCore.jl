"""
    DSSBuffer{T, G, D, A, B, O}

Buffers and index maps for the direct stiffness summation (DSS) of one data layout
with element type `T` on a [`Topology2D`](@ref). Construct with
`create_dss_buffer(data, topology, local_geometry = nothing, dss_weights = nothing)`,
or several at once, sharing one exchange, with [`create_dss_buffers`](@ref).

# Fields

  - `graph_context`: `ClimaComms` graph context for communication.
  - `perimeter_data`: `DataLayout` holding the (transformed) values at the perimeter
    nodes of each element.
  - `send_data`: Send buffer, an `AbstractVector{FT}`.
  - `recv_data`: Receive buffer, an `AbstractVector{FT}`.
  - `send_buf_idx`: `(h, p)` perimeter location of each send-buffer row.
  - `recv_buf_idx`: `(h, p)` perimeter location of each receive-buffer row, on the
    host; the device reduction uses the `recv_target_*` fields instead.
  - `buf_offset`: Offset (0-based) of each row in `send_data` and in `recv_data`.
    A row holds the values at all levels of one perimeter node; the send and receive
    rows of each neighbor have the same layout.
  - `recv_target_idx`: `(h, p)` of each distinct perimeter node that receives data.
  - `recv_target_offset`: Offsets into `recv_target_rows`, one per receiving node
    plus one, in compressed sparse row (CSR) form.
  - `recv_target_rows`: Receive-buffer rows grouped by receiving node, in ascending
    order within each group, so that the device reduction adds them in the order of
    the CPU loop.
"""
struct DSSBuffer{T, G, D, A, B, O}
    graph_context::G
    perimeter_data::D
    send_data::A
    recv_data::A
    send_buf_idx::B
    recv_buf_idx::Matrix{Int}
    buf_offset::O
    recv_target_idx::B
    recv_target_offset::O
    recv_target_rows::O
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
    layouts = map(spec -> dss_perimeter_layout(spec...), specs)
    # Types are not captured by the closures below or stored in `layouts`:
    # inference only knows such a type as a `DataType` or `UnionAll`.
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
        return map(layouts, specs) do layout, (data, topology, _, _)
            to_device = ClimaComms.array_type(topology)
            DSSBuffer{eltype(data)}(
                singleton_context,
                layout.perimeter_data,
                empty_data,
                empty_data,
                zeros(Int, 0, 2),
                zeros(Int, 0, 2),
                Int[],
                zeros(Int, 0, 2),
                [1],
                Int[],
            )
        end
    end
    neighbor_pids = topology.neighbor_pids
    # Rows per neighbor and row width (values per row) of each buffer. Each
    # neighbor's segment holds the rows of the first buffer, then of the second...
    rows_per_neighbor = map(layouts, specs) do layout, (_, topology, _, _)
        topology.comm_vertex_lengths .+
        topology.comm_face_lengths .* (layout.Nij - 2)
    end
    row_widths = map(layout -> layout.Nv * layout.Nf, layouts)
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
        layouts,
        specs,
        rows_per_neighbor,
        row_widths,
        field_starts,
    ) do layout, (data, topology, _, _), rows, row_width, starts
        to_device = ClimaComms.array_type(topology)
        send_buf_idx, recv_buf_idx = compute_ghost_send_recv_idx(topology, layout.Nij)
        # Row r of neighbor k is at starts[k] + (r - first row of k) * row_width.
        buf_offset = Vector{Int}(undef, sum(rows))
        row = 0
        for (start, nrows) in zip(starts, rows), r in 1:nrows
            buf_offset[row += 1] = start + (r - 1) * row_width
        end
        targets, target_offset, target_rows = recv_targets(recv_buf_idx)
        DSSBuffer{eltype(data)}(
            graph_context,
            layout.perimeter_data,
            send_data,
            recv_data,
            to_device(send_buf_idx),
            recv_buf_idx,
            to_device(buf_offset),
            to_device(targets),
            to_device(target_offset),
            to_device(target_rows),
        )
    end
end

DSSBuffer{T}(
    graph_context::G,
    perimeter_data::D,
    send_data::A,
    recv_data::A,
    send_buf_idx::B,
    recv_buf_idx::Matrix{Int},
    buf_offset::O,
    recv_target_idx::B,
    recv_target_offset::O,
    recv_target_rows::O,
) where {T, G, D, A, B, O} = DSSBuffer{T, G, D, A, B, O}(
    graph_context,
    perimeter_data,
    send_data,
    recv_data,
    send_buf_idx,
    recv_buf_idx,
    buf_offset,
    recv_target_idx,
    recv_target_offset,
    recv_target_rows,
)

# Perimeter storage and sizes for the DSS of `data`; the perimeter data has the
# element type of `dss_transform` applied to `data`.
function dss_perimeter_layout(
    data::DataLayouts.VIJHWithF,
    topology::Topology2D,
    local_geometry = nothing,
    dss_weights = nothing,
)
    DA = ClimaComms.array_type(topology)
    (Nv, Nij, _, Nh) = size(data)
    Np = length(Perimeter2D(Nij))
    FT = eltype(parent(data))
    data_type = eltype(Base.broadcastable(data))
    W = isnothing(dss_weights) ? Nothing : eltype(dss_weights)
    T =
        isnothing(local_geometry) ? data_type :
        return_type(dss_transform, Tuple{data_type, eltype(local_geometry), W})
    Nf = DataLayouts.num_basetypes(FT, T)
    perimeter_data = DataLayouts.layout_constructor(data, T; Ni = Np, Nj = 1)(DA{FT}, Nh)
    return (; Nv, Nij, Nf, perimeter_data)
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
takes one pass and no perimeter buffer, as `dss_1d!` does for an `IntervalTopology`.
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
        value = dss_transform(data, local_geometry, dss_weights, I)
        # The sum starts at zero on CPUs and at the first value on GPUs.
        sum_data = zero(value) + value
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

Transform and weight the values of `data` at the nodes of the ghost vertices and ghost faces
of `topology` (see [`dss_transform`](@ref)), and store them in `dss_buffer.perimeter_data`.
For each ghost vertex, the sum over its local nodes is stored at its representative node.
The send buffer is loaded from these values, and the receive buffer is added to them.

Part of [`ClimaCore.Spaces.weighted_dss!`](@ref) and [`dss!`](@ref).
"""
function dss_transform_ghost!(
    ::ClimaComms.AbstractCPUDevice,
    (; perimeter_data, recv_target_idx)::DSSBuffer,
    data::DataLayouts.VIJHWithF,
    topology::Topology2D,
    local_geometry,
    dss_weights,
)
    perimeter = Perimeter2D(size(data, 2))
    (; ghost_vertices, ghost_vertex_offset, repr_ghost_vertex) = topology
    @inbounds for vertex_index in 1:(length(ghost_vertex_offset) - 1), v in axes(data, 1)
        sum_data = zero(eltype(perimeter_data))
        for offset in
            ghost_vertex_offset[vertex_index]:(ghost_vertex_offset[vertex_index + 1] - 1)

            (isghost, h, vert) = ghost_vertices[offset]
            isghost && continue
            I = vertex_data_index(perimeter, (h, vert), v)
            sum_data += dss_transform(data, local_geometry, dss_weights, I)
        end
        (h, vert) = repr_ghost_vertex[vertex_index]
        perimeter_data[v, perimeter_vertex_node_index(vert), 1, h] = sum_data
    end
    # Topology2D keeps ghost_faces on the host. Their nodes are the receiving nodes that are
    # not vertices (perimeter nodes 1 to 4).
    @inbounds for (h, p) in eachrow(recv_target_idx), v in axes(data, 1)
        p > 4 || continue
        I = CartesianIndex(v, perimeter[p]..., h)
        perimeter_data[v, p, 1, h] = dss_transform(data, local_geometry, dss_weights, I)
    end
end

"""
    dss_untransform_ghost!(device, dss_buffer, data, topology, local_geometry)

Transform the sums in `dss_buffer.perimeter_data` back (see [`dss_untransform`](@ref)) and
store them in `data`. The sum at the representative node of each ghost vertex goes to every
local node of that vertex. The sum at each node of a ghost face goes to that node.

Part of [`ClimaCore.Spaces.weighted_dss!`](@ref) and [`dss!`](@ref).
"""
function dss_untransform_ghost!(
    ::ClimaComms.AbstractCPUDevice,
    (; perimeter_data, recv_target_idx)::DSSBuffer,
    data::DataLayouts.VIJHWithF,
    topology::Topology2D,
    local_geometry,
)
    T = eltype(data)
    perimeter = Perimeter2D(size(data, 2))
    (; ghost_vertices, ghost_vertex_offset, repr_ghost_vertex) = topology
    @inbounds for vertex_index in 1:(length(ghost_vertex_offset) - 1), v in axes(data, 1)
        (h, vert) = repr_ghost_vertex[vertex_index]
        sum_data = perimeter_data[v, perimeter_vertex_node_index(vert), 1, h]
        for offset in
            ghost_vertex_offset[vertex_index]:(ghost_vertex_offset[vertex_index + 1] - 1)

            (isghost, h, vert) = ghost_vertices[offset]
            isghost && continue
            I = vertex_data_index(perimeter, (h, vert), v)
            data[I] = dss_untransform(T, sum_data, local_geometry, I)
        end
    end
    @inbounds for (h, p) in eachrow(recv_target_idx), v in axes(data, 1)
        p > 4 || continue
        I = CartesianIndex(v, perimeter[p]..., h)
        data[I] = dss_untransform(T, perimeter_data[v, p, 1, h], local_geometry, I)
    end
end

# The data index of vertex `vert` of element `h` at level `v`.
Base.@propagate_inbounds vertex_data_index(perimeter, (h, vert), v) =
    CartesianIndex(v, perimeter[perimeter_vertex_node_index(vert)]..., h)

"""
    fill_send_buffer!(device, dss_buffer)

Load the send buffer of `dss_buffer` from its `perimeter_data`. Of each unique ghost vertex,
only the representative vertex is loaded. It holds the sum over the local nodes of that
vertex.

On a GPU, the copy is only enqueued. `ClimaComms.start` synchronizes the device
before it posts the sends, so a multi-field DSS fills all send buffers before one
synchronization.

Part of [`ClimaCore.Spaces.weighted_dss!`](@ref).
"""
function fill_send_buffer!(
    ::ClimaComms.AbstractCPUDevice,
    (; perimeter_data, send_data, send_buf_idx, buf_offset)::DSSBuffer,
)
    Nf = DataLayouts.ncomponents(perimeter_data)
    @inbounds for (row, (h, p)) in enumerate(eachrow(send_buf_idx)),
        v in axes(perimeter_data, 1)

        buffer_index = buf_offset[row] + (v - 1) * Nf + 1
        DataLayouts.set_struct!(send_data, perimeter_data[v, p, 1, h], buffer_index, Val(1))
    end
end

"""
    load_from_recv_buffer!(device, dss_buffer)

Add the data in the receive buffer of `dss_buffer` to the corresponding locations in its
`perimeter_data`. For ghost vertices, the data is added only to the representative vertices.
[`dss_untransform_ghost!`](@ref) then stores the sums at every local vertex of each unique
ghost vertex.

Part of [`ClimaCore.Spaces.weighted_dss!`](@ref).
"""
function load_from_recv_buffer!(
    ::ClimaComms.AbstractCPUDevice,
    (; perimeter_data, recv_data, recv_buf_idx, buf_offset)::DSSBuffer,
)
    T = eltype(perimeter_data)
    Nf = DataLayouts.ncomponents(perimeter_data)
    @inbounds for (row, (h, p)) in enumerate(eachrow(recv_buf_idx)),
        v in axes(perimeter_data, 1)

        buffer_index = buf_offset[row] + (v - 1) * Nf + 1
        perimeter_data[v, p, 1, h] +=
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
