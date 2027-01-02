using Test
using ClimaCore: Geometry, Domains, Meshes, Topologies
using ClimaComms

@testset "opposing faces and neighbors of the elements of an interval" begin
    function interval_topology(; kwargs...)
        domain = Domains.IntervalDomain(
            Geometry.XPoint(0.0),
            Geometry.XPoint(1.0);
            kwargs...,
        )
        mesh = Meshes.IntervalMesh(domain; nelems = 3)
        return Topologies.IntervalTopology(ClimaComms.CPUSingleThreaded(), mesh)
    end

    @testset "with boundaries" begin
        topology = interval_topology(; boundary_names = (:west, :east))
        @test Topologies.opposing_face(topology, 1, 1) == (0, 1, false)
        @test Topologies.opposing_face(topology, 1, 2) == (2, 1, false)
        @test Topologies.opposing_face(topology, 2, 1) == (1, 2, false)
        @test Topologies.opposing_face(topology, 2, 2) == (3, 1, false)
        @test Topologies.opposing_face(topology, 3, 1) == (2, 2, false)
        @test Topologies.opposing_face(topology, 3, 2) == (0, 2, false)
        @test Topologies.local_neighboring_elements(topology, 1) == (2,)
        @test Topologies.local_neighboring_elements(topology, 2) == (1, 3)
        @test Topologies.local_neighboring_elements(topology, 3) == (2,)
    end

    @testset "periodic" begin
        topology = interval_topology(; periodic = true)
        @test Topologies.opposing_face(topology, 1, 1) == (3, 2, false)
        @test Topologies.opposing_face(topology, 1, 2) == (2, 1, false)
        @test Topologies.opposing_face(topology, 2, 1) == (1, 2, false)
        @test Topologies.opposing_face(topology, 2, 2) == (3, 1, false)
        @test Topologies.opposing_face(topology, 3, 1) == (2, 2, false)
        @test Topologies.opposing_face(topology, 3, 2) == (1, 1, false)
        @test Topologies.local_neighboring_elements(topology, 1) == (3, 2)
        @test Topologies.local_neighboring_elements(topology, 2) == (1, 3)
        @test Topologies.local_neighboring_elements(topology, 3) == (2, 1)
    end
end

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
