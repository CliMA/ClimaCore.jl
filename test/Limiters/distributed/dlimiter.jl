using ClimaCore:
    DataLayouts,
    Fields,
    Domains,
    Geometry,
    Topologies,
    Meshes,
    Spaces,
    Limiters,
    Quadratures
using Test

using ClimaComms
ClimaComms.@import_required_backends
const context = ClimaComms.MPICommsContext()
ClimaComms.init(context)

@testset "QuasiMonotoneLimiter on a distributed extruded space" begin
    FT = Float64
    xlim = (0, 2π)
    ylim = (0, 1)
    zlim = (0, 2)
    xelems = 3
    yelems = 3
    zelems = 3
    Nij = 5

    xdomain = Domains.IntervalDomain(
        Geometry.XPoint{FT}(xlim[1]),
        Geometry.XPoint{FT}(xlim[2]),
        periodic = true,
    )
    ydomain = Domains.IntervalDomain(
        Geometry.YPoint{FT}(ylim[1]),
        Geometry.YPoint{FT}(ylim[2]),
        periodic = true,
    )

    horzdomain = Domains.RectangleDomain(xdomain, ydomain)
    horzmesh = Meshes.RectilinearMesh(horzdomain, xelems, yelems)
    horztopology = Topologies.Topology2D(context, horzmesh)

    zdomain = Domains.IntervalDomain(
        Geometry.ZPoint{FT}(zlim[1]),
        Geometry.ZPoint{FT}(zlim[2]);
        boundary_names = (:bottom, :top),
    )
    vertmesh = Meshes.IntervalMesh(zdomain, nelems = zelems)
    device = ClimaComms.device(context)
    vert_center_space = Spaces.CenterFiniteDifferenceSpace(device, vertmesh)

    quad = Quadratures.GLL{Nij}()
    horzspace = Spaces.SpectralElementSpace2D(horztopology, quad)

    hv_center_space =
        Spaces.ExtrudedFiniteDifferenceSpace(horzspace, vert_center_space)

    # Initialize fields
    ρ = map(
        coord -> exp(-coord.x - coord.z),
        Fields.coordinate_field(hv_center_space),
    )
    q = map(
        coord -> (x = 1.2 * coord.x, y = 1.5 * coord.y),
        Fields.coordinate_field(hv_center_space),
    )
    ρq = ρ .* q
    q_ref = map(
        coord -> (x = coord.x, y = coord.y),
        Fields.coordinate_field(hv_center_space),
    )
    ρq_ref = ρ .* q_ref

    total_ρq = sum(ρq)

    limiter = Limiters.QuasiMonotoneLimiter(ρq)

    Limiters.compute_bounds!(limiter, ρq_ref, ρ)
    Limiters.apply_limiter!(ρq, ρ, limiter)

    @test sum(ρq.x) ≈ total_ρq.x
    @test sum(ρq.y) ≈ total_ρq.y
    @test all(0 .<= parent(ρq) .<= 1)
end

# Each process compares its elements with those of the same space on one process.
@testset "the limiter does not depend on the number of processes ($layout)" for layout in (
    DataLayouts.VIJFH,
    DataLayouts.VIJHF,
)
    function run_limiter(context, FT)
        domain = Domains.RectangleDomain(
            Domains.IntervalDomain(
                Geometry.XPoint{FT}(0),
                Geometry.XPoint{FT}(1);
                periodic = true,
            ),
            Domains.IntervalDomain(
                Geometry.YPoint{FT}(0),
                Geometry.YPoint{FT}(1);
                boundary_names = (:south, :north),
            ),
        )
        topology = Topologies.Topology2D(context, Meshes.RectilinearMesh(domain, 6, 5))
        horzspace = Spaces.SpectralElementSpace2D(
            topology,
            Quadratures.GLL{4}();
            VIJH = layout,
        )
        z_domain = Domains.IntervalDomain(
            Geometry.ZPoint{FT}(0),
            Geometry.ZPoint{FT}(1);
            boundary_names = (:bottom, :top),
        )
        z_mesh = Meshes.IntervalMesh(z_domain; nelems = 3)
        vertspace =
            Spaces.CenterFiniteDifferenceSpace(ClimaComms.device(context), z_mesh)
        space = Spaces.ExtrudedFiniteDifferenceSpace(horzspace, vertspace)
        (; x, y, z) = Fields.coordinate_field(space)
        # Some elements have no positive density. Their bounds come only from the neighbors.
        ρ = @. max(sin(7 * x + 3 * y + z), 0)
        q = @. NamedTuple{(:a, :b)}(tuple(cos(11 * x) * y * z, x + y^2 - z))
        ρq = @. ρ * q
        limiter = Limiters.QuasiMonotoneLimiter(ρq)
        Limiters.compute_bounds!(limiter, ρq, ρ)
        limited = @. 2 * ρq
        Limiters.apply_limiter!(limited, ρ, limiter; warn = false)
        return (topology, limiter, Array(parent(limited)))
    end
    for FT in (Float64, Float32)
        (topology, limiter, limited) = run_limiter(context, FT)
        single_context = ClimaComms.SingletonCommsContext(ClimaComms.device(context))
        (_, single_limiter, single_limited) = run_limiter(single_context, FT)
        bounds = Array(parent(limiter.q_bounds_nbr))
        single_bounds = Array(parent(single_limiter.q_bounds_nbr))
        @test limiter.ghost_buffer isa Topologies.GhostBuffer
        @test Topologies.nghostelems(topology) > 0
        @test all(isfinite, bounds)
        element_dim = layout == DataLayouts.VIJFH ? 5 : 4
        for (h, global_h) in enumerate(topology.local_elem_gidx)
            @test bounds[:, :, :, :, h] == single_bounds[:, :, :, :, global_h]
            @test selectdim(limited, element_dim, h) ==
                  selectdim(single_limited, element_dim, global_h)
        end
    end
end
