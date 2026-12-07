using Test
import ClimaCore
using ClimaCore:
    CommonSpaces,
    Geometry,
    Domains,
    Meshes,
    Topologies,
    Spaces,
    Quadratures,
    Fields,
    DataLayouts,
    InputOutput

import ClimaCore.Utilities.Cache
using ClimaComms
ClimaComms.@import_required_backends
const comms_ctx = ClimaComms.context(ClimaComms.CPUSingleThreaded())
pid, nprocs = ClimaComms.init(comms_ctx)
filename = ClimaComms.bcast(comms_ctx, tempname(pwd()))
if ClimaComms.iamroot(comms_ctx)
    @info "Comms context" comms_ctx nprocs filename
end

@testset "HDF5 restart test for 3d hybrid cubed sphere" begin
    FT = Float32
    R = FT(6.371229e6)

    npoly = 4
    z_max = FT(30e3)
    z_elem = 10
    h_elem = 4
    device = ClimaComms.device(comms_ctx)
    # Horizontal space
    domain = Domains.SphereDomain(R)
    horizontal_mesh = Meshes.EquiangularCubedSphere(domain, h_elem)
    topology = Topologies.Topology2D(
        comms_ctx,
        horizontal_mesh,
        Topologies.spacefillingcurve(horizontal_mesh),
    )
    quad = Quadratures.GLL{npoly + 1}()
    h_space = Spaces.SpectralElementSpace2D(topology, quad)
    # Vertical space
    z_domain = Domains.IntervalDomain(
        Geometry.ZPoint(zero(z_max)),
        Geometry.ZPoint(z_max);
        boundary_names = (:bottom, :top),
    )
    z_mesh = Meshes.IntervalMesh(z_domain, nelems = z_elem)
    z_topology = Topologies.IntervalTopology(device, z_mesh)
    z_space = Spaces.CenterFiniteDifferenceSpace(z_topology)
    # Extruded 3D space
    center_space = Spaces.ExtrudedFiniteDifferenceSpace(h_space, z_space)
    face_space = Spaces.FaceExtrudedFiniteDifferenceSpace(center_space)

    ᶜlocal_geometry = Fields.local_geometry_field(center_space)
    ᶠlocal_geometry = Fields.local_geometry_field(face_space)

    Y = Fields.FieldVector(; c = ᶜlocal_geometry, f = ᶠlocal_geometry)

    # Write field vector to hdf5 file
    InputOutput.HDF5Writer(filename, comms_ctx) do writer
        InputOutput.write!(writer, Y, "Y")
    end

    InputOutput.HDF5Reader(filename, comms_ctx) do reader
        restart_Y = InputOutput.read_field(reader, "Y") # read fieldvector from hdf5 file
        @test restart_Y == Y # test if restart is exact
    end

    # With `overwrite = false`, all processes create a missing file together
    new_filename = ClimaComms.bcast(comms_ctx, tempname(pwd()))
    InputOutput.HDF5Writer(new_filename, comms_ctx; overwrite = false) do writer
        InputOutput.write!(writer, Y, "Y")
    end
    InputOutput.HDF5Reader(new_filename, comms_ctx) do reader
        @test InputOutput.read_field(reader, "Y") == Y
    end
end

@testset "HDF5 restart test for a masked cubed sphere" begin
    space = CommonSpaces.CubedSphereSpace(
        Float32;
        radius = 10,
        h_elem = 4,
        n_quad_points = 3,
        enable_mask = true,
        device = ClimaComms.device(comms_ctx),
        context = comms_ctx,
    )
    Spaces.set_mask!(coords -> coords.lat > 0, space)
    field = Fields.coordinate_field(space)
    masked_filename = ClimaComms.bcast(comms_ctx, tempname(pwd()))
    InputOutput.HDF5Writer(masked_filename, comms_ctx) do writer
        InputOutput.write!(writer, field, "field")
    end
    # so that reading builds a new grid instead of reusing the cached one of `space`
    Cache.clean_cache!()
    InputOutput.HDF5Reader(masked_filename, comms_ctx) do reader
        restart = InputOutput.read_field(reader, "field")
        @test parent(restart) == parent(field)
        @test parent(Spaces.get_mask(axes(restart)).is_active) ==
              parent(Spaces.get_mask(space).is_active)
    end
end
