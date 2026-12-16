import CUDA, Adapt
import ClimaCore
import ClimaCore: Grids, Spaces, Topologies

# Adapt turns every Ref{Type{T}} into a CuRefType{T}, whose eltype is the
# non-specific DataType instead of Type{T}. CUDA.jl v6 defines CuRefType in
# its CUDACore module, and earlier versions define it at the top level.
const CuRefType = isdefined(CUDA, :CUDACore) ? CUDA.CUDACore.CuRefType : CUDA.CuRefType
Utilities.unsafe_eltype(::CuRefType{T}) where {T} = Type{T}

Adapt.adapt_structure(
    to::CUDA.KernelAdaptor,
    grid::Grids.ExtrudedFiniteDifferenceGrid,
) = Grids.DeviceExtrudedFiniteDifferenceGrid(
    Adapt.adapt(to, Grids.vertical_topology(grid)),
    Adapt.adapt(to, Grids.quadrature_style(grid)),
    Adapt.adapt(to, grid.global_geometry),
    Adapt.adapt(to, grid.center_local_geometry),
    Adapt.adapt(to, grid.face_local_geometry),
)

Adapt.adapt_structure(
    to::CUDA.KernelAdaptor,
    grid::Grids.FiniteDifferenceGrid,
) = Grids.DeviceFiniteDifferenceGrid(
    Adapt.adapt(to, grid.topology),
    Adapt.adapt(to, grid.global_geometry),
    Adapt.adapt(to, grid.center_local_geometry),
    Adapt.adapt(to, grid.face_local_geometry),
)

Adapt.adapt_structure(
    to::CUDA.KernelAdaptor,
    grid::Grids.SpectralElementGrid1D,
) = Grids.DeviceSpectralElementGrid1D(
    Adapt.adapt(to, grid.quadrature_style),
    Adapt.adapt(to, grid.global_geometry),
    Adapt.adapt(to, grid.local_geometry),
)

Adapt.adapt_structure(
    to::CUDA.KernelAdaptor,
    grid::Grids.SpectralElementGrid2D,
) = Grids.DeviceSpectralElementGrid2D(
    Adapt.adapt(to, grid.quadrature_style),
    Adapt.adapt(to, grid.global_geometry),
    Adapt.adapt(to, grid.local_geometry),
    Adapt.adapt(to, grid.mask),
)

Adapt.adapt_structure(to::CUDA.KernelAdaptor, mask::DataLayouts.IJHMask) =
    DataLayouts.IJHMask(
        Adapt.adapt(to, mask.is_active),
        Adapt.adapt(to, mask.N),
        Adapt.adapt(to, mask.i_map),
        Adapt.adapt(to, mask.j_map),
        Adapt.adapt(to, mask.h_map),
        nothing,
    )

Adapt.adapt_structure(to::CUDA.KernelAdaptor, space::Spaces.PointSpace) =
    Spaces.PointSpace(
        ClimaCore.DeviceSideContext(),
        Adapt.adapt(to, Spaces.local_geometry_data(space)),
    )

Adapt.adapt_structure(to::CUDA.KernelAdaptor, space::Spaces.SpectralElementSpaceSlab) =
    Spaces.SpectralElementSpaceSlab(
        ClimaCore.DeviceSideContext(),
        Adapt.adapt(to, Spaces.quadrature_style(space)),
        Adapt.adapt(to, Spaces.local_geometry_data(space)),
    )

Adapt.adapt_structure(
    to::CUDA.KernelAdaptor,
    topology::Topologies.IntervalTopology,
) = Topologies.DeviceIntervalTopology(topology.boundaries)

Adapt.adapt_structure(
    to::CUDA.KernelAdaptor,
    lim::Limiters.QuasiMonotoneLimiter,
) = Limiters.QuasiMonotoneLimiter(
    Adapt.adapt(to, lim.q_bounds),
    Adapt.adapt(to, lim.q_bounds_nbr),
    Adapt.adapt(to, lim.ghost_buffer),
    lim.rtol,
    Limiters.NoConvergenceStats(),
)
