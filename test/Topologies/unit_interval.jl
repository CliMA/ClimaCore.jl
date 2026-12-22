using Test
using ClimaCore: Geometry, Domains, Meshes, Topologies
using ClimaComms

# Need to make sure mesh objects with different arrays but same contents give identical topologies
# https://github.com/CliMA/ClimaCore.jl/issues/1592
@testset "IntervalTopology is cached on mesh contents" begin
    domain = Domains.IntervalDomain(
        Geometry.ZPoint(0.0),
        Geometry.ZPoint(10.0);
        boundary_names = (:bottom, :top),
    )
    mesh1 =
        Meshes.IntervalMesh(domain, [Geometry.ZPoint(Float64(i)) for i in 0:10])
    mesh2 =
        Meshes.IntervalMesh(domain, [Geometry.ZPoint(Float64(i)) for i in 0:10])

    @test mesh1 !== mesh2
    @test mesh1 == mesh2
    @test isequal(mesh1, mesh2)
    @test hash(mesh1) == hash(mesh2)

    device = ClimaComms.device()
    topology1 = Topologies.IntervalTopology(device, mesh1)
    topology2 = Topologies.IntervalTopology(device, mesh2)

    @test topology1 === topology2
end

# Mesh `==` ignores the stretching rule and the array type of the faces, so the
# cache must not hand back a topology built from a different but `==` mesh.
@testset "IntervalTopology cache distinguishes equal meshes of different types" begin
    domain = Domains.IntervalDomain(
        Geometry.ZPoint(0.0),
        Geometry.ZPoint(10.0);
        boundary_names = (:bottom, :top),
    )
    uniform_mesh = Meshes.IntervalMesh(domain; nelems = 10)
    explicit_mesh = Meshes.IntervalMesh(domain, collect(uniform_mesh.faces))
    @test uniform_mesh == explicit_mesh
    @test typeof(uniform_mesh) != typeof(explicit_mesh)

    context = ClimaComms.context(ClimaComms.CPUSingleThreaded())
    # Build the explicit mesh's topology first, as an earlier test would.
    explicit_topology = Topologies.IntervalTopology(context, explicit_mesh)
    uniform_topology = Topologies.IntervalTopology(context, uniform_mesh)
    @test uniform_topology !== explicit_topology
    @test typeof(Topologies.mesh(uniform_topology)) == typeof(uniform_mesh)
    @test typeof(Topologies.mesh(explicit_topology)) == typeof(explicit_mesh)

    x_domain = Domains.IntervalDomain(
        Geometry.XPoint(0.0),
        Geometry.XPoint(1.0);
        boundary_names = (:west, :east),
    )
    y_domain = Domains.IntervalDomain(
        Geometry.YPoint(0.0),
        Geometry.YPoint(1.0);
        boundary_names = (:south, :north),
    )
    uniform_x = Meshes.IntervalMesh(x_domain; nelems = 3)
    uniform_y = Meshes.IntervalMesh(y_domain; nelems = 4)
    explicit_rect = Meshes.RectilinearMesh(
        Meshes.IntervalMesh(x_domain, collect(uniform_x.faces)),
        Meshes.IntervalMesh(y_domain, collect(uniform_y.faces)),
    )
    uniform_rect = Meshes.RectilinearMesh(uniform_x, uniform_y)
    @test explicit_rect == uniform_rect
    explicit_topology2d = Topologies.Topology2D(context, explicit_rect)
    uniform_topology2d = Topologies.Topology2D(context, uniform_rect)
    @test uniform_topology2d !== explicit_topology2d
    @test typeof(Topologies.mesh(uniform_topology2d)) == typeof(uniform_rect)
end
