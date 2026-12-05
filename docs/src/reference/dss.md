# DSS

```@meta
CurrentModule = ClimaCore
```

Direct stiffness summation makes a field on a continuous spectral-element
space single-valued at element boundaries ([DSS and numerical
fluxes](../explanation/interelement.md)). [`Spaces.weighted_dss!`](@ref) is the
user-level entry point; its internal phases are the `Topologies` functions,
exposed for callers that need to overlap communication with computation, or to
run DSS directly on a `DataLayout`.

```@docs
Spaces.weighted_dss!
Spaces.weighted_dss_start!
Spaces.weighted_dss_internal!
Spaces.weighted_dss_ghost!
Spaces.unique_nodes
```

## Buffers

```@docs
Topologies.DSSBuffer
Topologies.MultiDSSBuffer
Topologies.create_dss_buffer
Topologies.create_dss_buffers
Topologies.Perimeter2D
```

## Phases

```@docs
Topologies.dss!
Topologies.dss_local_in_place!
Topologies.dss_transform_ghost!
Topologies.dss_untransform_ghost!
Topologies.fill_send_buffer!
Topologies.load_from_recv_buffer!
```
