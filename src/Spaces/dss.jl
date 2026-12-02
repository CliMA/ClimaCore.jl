import ..Topologies:
    create_dss_buffer,
    dss_1d!,
    dss_local_in_place!,
    dss_transform_ghost!,
    dss_untransform_ghost!,
    fill_send_buffer!,
    load_from_recv_buffer!

# The DSS transform changes the basis of vectors, including those in Tuples and NamedTuples
# (see Topologies.dss_transform). It only weights other values, such as scalars and structs
# of scalars. So the DSS of data without vectors reads no local geometry. The DSS kernels
# then do not load the local geometry.
Base.@assume_effects :foldable uses_local_geometry(::Type{T}) where {T} =
    T <: Geometry.AbstractTensor ||
    T <: Union{Tuple, NamedTuple} && any(uses_local_geometry, fieldtypes(T))
dss_local_geometry(data, space) =
    uses_local_geometry(eltype(data)) ? local_geometry_data(space) : nothing

"""
    create_dss_buffer(data, space)

Create a [`Topologies.DSSBuffer`](@ref) for the field data `data` on `space`.
Return `nothing` if `space` is discontinuous (DG) or has no second horizontal
dimension (1D spectral element spaces use `dss_1d!` and need no buffer).
"""
create_dss_buffer(data::DataLayouts.VIJHWithF, space) =
    (!is_continuous(space) || isone(size(data, 3))) ? nothing :
    create_dss_buffer(
        data,
        topology(space),
        local_geometry_data(space),
        dss_weights(space),
    )

needs_dss_buffer(data::DataLayouts.VIJHWithF, space) =
    is_continuous(space) && !isone(size(data, 3))
needs_dss_buffer(data, space) = false

"""
    create_dss_buffer(datas::Tuple, spaces::Tuple)

Create a [`Topologies.MultiDSSBuffer`](@ref) for the field data `datas` on `spaces`:
the fields that need a DSS buffer share one send buffer, one receive buffer, and
one graph context, so their DSS sends one message per neighboring process. The
horizontal topologies must share their communications context and neighbors.
"""
function create_dss_buffer(datas::Tuple, spaces::Tuple)
    length(datas) == length(spaces) ||
        throw(ArgumentError("expected one space per field data"))
    fields = unrolled_map(tuple, datas, spaces)
    fields_with_buffer = unrolled_filter(field -> needs_dss_buffer(field...), fields)
    specs = unrolled_map(fields_with_buffer) do (data, space)
        (data, topology(space), local_geometry_data(space), dss_weights(space))
    end
    shared = isempty(specs) ? () : Topologies.create_dss_buffers(specs)
    # Hand out the shared buffers in order, with `nothing` for the other fields.
    states = unrolled_accumulate(fields; init = (nothing, shared)) do (_, rest), field
        needs_dss_buffer(field...) ? (first(rest), Base.tail(rest)) : (nothing, rest)
    end
    buffers = unrolled_map(first, states)
    graph_context = isempty(shared) ? nothing : first(shared).graph_context
    return Topologies.MultiDSSBuffer(graph_context, buffers)
end

"""
    weighted_dss!(data, space, dss_buffer)

Compute the weighted direct stiffness summation (DSS) of `data` in place: values at
nodes shared between elements are replaced by their weighted average. On a
discontinuous (DG) space this is a no-op.

It consists of the following steps:

 1. [`Spaces.weighted_dss_start!`](@ref),
 2. [`Spaces.weighted_dss_internal!`](@ref),
 3. [`Spaces.weighted_dss_ghost!`](@ref).
"""
function weighted_dss!(data::DataLayouts.VIJHWithF, space, dss_buffer)
    weighted_dss_start!(data, space, dss_buffer)
    weighted_dss_internal!(data, space, dss_buffer)
    weighted_dss_ghost!(data, space, dss_buffer)
    call_post_op_callback() && post_op_callback(data, data, space, dss_buffer)
end

function weighted_dss_prepare!(data, space, dss_buffer)
    isnothing(dss_buffer) && return nothing
    is_continuous(space) || return nothing
    device = ClimaComms.device(topology(space))
    dss_transform_ghost!(
        device,
        dss_buffer,
        Base.broadcastable(data),
        topology(horizontal_space(space)),
        dss_local_geometry(data, space),
        dss_weights(space),
    )
    fill_send_buffer!(device, dss_buffer)
    return nothing
end

cuda_synchronize(device::ClimaComms.AbstractDevice; kwargs...) = nothing

"""
    weighted_dss_start!(data, space, dss_buffer)

Start the weighted DSS of `data`: prepare the values at the nodes shared with other
processes and begin communication with neighboring processes. Returns `nothing`.

It consists of the following steps:

 1. Apply [`Topologies.dss_transform_ghost!`](@ref) at the nodes of ghost vertices and
    faces. It weights the values and transforms vectors to the physical basis. It stores
    the results in `dss_buffer.ghost_data`, with the sum over the local nodes of each
    ghost vertex at its representative node.
 2. Apply [`Spaces.fill_send_buffer!`](@ref), which loads the send buffer from
    `ghost_data`. Of each unique ghost vertex, only the representative vertex is
    loaded.
 3. Start the DSS communication with neighboring processes.
"""
function weighted_dss_start!(data, space, dss_buffer)
    isnothing(dss_buffer) && return nothing
    is_continuous(space) || return nothing
    sizeof(eltype(data)) > 0 || return nothing
    weighted_dss_prepare!(data, space, dss_buffer)
    # This synchronizes the device before posting the sends.
    ClimaComms.start(dss_buffer.graph_context)
    return nothing
end

"""
    weighted_dss_internal!(data, space, dss_buffer)

Perform the part of the weighted DSS of `data` that needs no communication, while
the communication started by [`Spaces.weighted_dss_start!`](@ref) is in flight.
Returns `nothing`.

It applies [`Topologies.dss_local_in_place!`](@ref) at the nodes of local vertices and
interior faces, which reads nothing from `dss_buffer`. On a 1D spectral element space, it
performs the whole DSS with `dss_1d!`. On a 2D space that shares nodes with other processes,
`dss_buffer` must not be `nothing`, since the rest of the DSS exchanges the values at those
nodes.
"""
function weighted_dss_internal!(data, space, dss_buffer)
    is_continuous(space) || return nothing
    sizeof(eltype(data)) > 0 || return nothing
    hspace = horizontal_space(space)
    device = ClimaComms.device(topology(hspace))
    if hspace isa SpectralElementSpace1D
        dss_1d!(
            device,
            Base.broadcastable(data),
            topology(hspace),
            dss_local_geometry(data, space),
            dss_weights(space),
        )
    else
        # Without a buffer, the DSS would skip the nodes shared with other processes.
        isnothing(dss_buffer) &&
            !isempty(topology(hspace).neighbor_pids) &&
            throw(
                ArgumentError(
                    "The weighted DSS on a space that shares nodes with other \
                     processes needs a DSS buffer (see Spaces.create_dss_buffer)",
                ),
            )
        dss_local_in_place!(
            device,
            Base.broadcastable(data),
            topology(hspace),
            dss_local_geometry(data, space),
            dss_weights(space),
        )
    end
    return nothing
end

"""
    weighted_dss_ghost!(data, space, dss_buffer)

Finish the weighted DSS of `data` started by [`Spaces.weighted_dss_start!`](@ref).
Returns `data`.

It consists of the following steps:

 1. Finish the communication.
 2. Apply [`Spaces.load_from_recv_buffer!`](@ref), which adds the data in the
    receive buffer to the corresponding ghost nodes in `ghost_data`. For ghost
    vertices, the data is added only to the representative vertices.
 3. Apply [`Topologies.dss_untransform_ghost!`](@ref). It transforms the summed vectors
    back to their original basis. It stores the sums in `data` at the nodes of ghost faces
    and at every local node of each ghost vertex.
"""
function weighted_dss_ghost!(data, space, dss_buffer)
    isnothing(dss_buffer) && return data
    is_continuous(space) || return data
    sizeof(eltype(data)) > 0 || return data
    ClimaComms.finish(dss_buffer.graph_context)
    return weighted_dss_unpack!(data, space, dss_buffer)
end

# The part of `weighted_dss_ghost!` after the communication has finished.
function weighted_dss_unpack!(data, space, dss_buffer)
    isnothing(dss_buffer) && return data
    is_continuous(space) || return data
    sizeof(eltype(data)) > 0 || return data
    hspace = horizontal_space(space)
    device = ClimaComms.device(topology(hspace))
    load_from_recv_buffer!(device, dss_buffer)
    dss_untransform_ghost!(
        device,
        dss_buffer,
        Base.broadcastable(data),
        topology(hspace),
        dss_local_geometry(data, space),
    )
    return data
end
