"""
    LevelGrid(full_grid::AbstractExtrudedFiniteDifferenceGrid, level)

Horizontal grid at a single vertical level of an extruded grid, as returned by
`level(grid, v)`: an integer `level` selects a cell center and a
`PlusHalf{Int}` selects a cell face. It shares the topology, quadrature, DSS
weights, and global geometry of `full_grid`, and its local geometry is the
corresponding level of the local geometry of `full_grid`.
"""
struct LevelGrid{
    G <: Union{AbstractExtrudedFiniteDifferenceGrid, PlaceholderGrid},
    L <: Union{Int, PlusHalf{Int}},
} <: AbstractGrid
    full_grid::G
    level::L
    # Check bounds in constructor, so local geometry reads are always inbounds.
    function LevelGrid(grid::G, v::L) where {G, L}
        grid isa ExtrudedFiniteDifferenceGrid && level(level_geometry_args(grid, v)...)
        return new{G, L}(grid, v)
    end
end

level_geometry_args(grid, v::Int) = (local_geometry_data(grid, CellCenter()), v)
@noconsts level_geometry_args(grid, v::PlusHalf{Int}) =
    (local_geometry_data(grid, CellFace()), v + half)

quadrature_style(levelgrid::LevelGrid) = quadrature_style(levelgrid.full_grid)

level(
    grid::AbstractExtrudedFiniteDifferenceGrid,
    level::Union{Int, PlusHalf{Int}},
) = LevelGrid(grid, level)

topology(levelgrid::LevelGrid) = topology(levelgrid.full_grid)

# A level of a discontinuous grid is discontinuous. Without this method, the fallback
# reports `CG()`. `Spaces.weighted_dss!` on a level field would then build a buffer. It
# would also pass the `nothing` DSS weights of the grid to the DSS transforms.
discretization(levelgrid::LevelGrid) = discretization(levelgrid.full_grid)

ClimaComms.context(levelgrid::LevelGrid) = ClimaComms.context(levelgrid.full_grid)
ClimaComms.device(levelgrid::LevelGrid) = ClimaComms.device(levelgrid.full_grid)

# The DSS weights for extruded spaces are currently the same as the weights for
# horizontal spaces. If we ever need to use extruded weights, this method will
# need to extract the weights at a particular level.
dss_weights(levelgrid::LevelGrid, _) = dss_weights(levelgrid.full_grid, nothing)

local_geometry_type(::Type{LevelGrid{G, L}}) where {G, L} =
    local_geometry_type(G)

@noconsts local_geometry_data(levelgrid::LevelGrid, ::Nothing) = DataLayouts.slice_arg(
    level,
    level_geometry_args(levelgrid.full_grid, levelgrid.level)...,
)
global_geometry(levelgrid::LevelGrid) = global_geometry(levelgrid.full_grid)
hypsography(levelgrid::LevelGrid) = hypsography(levelgrid.full_grid)

issubgrid(subgrid::LevelGrid, grid::LevelGrid) = subgrid === grid
maybe_issubgrid(subgrid::LevelGrid, grid::LevelGrid) = true
for f in (:issubgrid, :maybe_issubgrid)
    @eval $f(subgrid::LevelGrid, grid::AbstractGrid) = $f(subgrid.full_grid, grid)
    @eval $f(subgrid::AbstractGrid, grid::LevelGrid) =
        grid.full_grid isa DeviceExtrudedFiniteDifferenceGrid ?
        throw(ArgumentError("Cannot compare device-side slices of extruded grids")) :
        $f(subgrid, grid.full_grid.horizontal_grid)
end

## GPU compatibility
Adapt.adapt_structure(to, grid::LevelGrid) =
    LevelGrid(Adapt.adapt(to, grid.full_grid), grid.level)

## aliases
const LevelCubedSphereSpectralElementGrid2D =
    LevelGrid{<:ExtrudedCubedSphereSpectralElementGrid3D}
const LevelRectilinearSpectralElementGrid2D =
    LevelGrid{<:ExtrudedRectilinearSpectralElementGrid3D}
