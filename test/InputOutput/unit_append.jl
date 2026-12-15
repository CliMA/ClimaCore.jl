using Test
import ClimaCore
import ClimaCore:
    CommonSpaces,
    Domains,
    Fields,
    Geometry,
    Grids,
    Hypsography,
    InputOutput,
    Meshes,
    Quadratures,
    Spaces,
    Topologies
import ClimaCore.Utilities.Cache
using ClimaComms
ClimaComms.@import_required_backends
@isdefined(TU) || include(
    joinpath(pkgdir(ClimaCore), "test", "TestUtilities", "TestUtilities.jl"),
);
import .TestUtilities as TU;

const context = ClimaComms.context()
ClimaComms.init(context)
const FT = Float64

new_filename() = ClimaComms.bcast(
    context,
    ClimaComms.iamroot(context) ? tempname(pwd(); cleanup = true) : "",
)

function sphere_space(;
    z_elem = 4,
    h_elem = 2,
    n_quad_points = 3,
    topography = true,
    height = 10,
)
    function hypsography_fun(h_grid, z_grid)
        topography || return Grids.Flat()
        (; lat, long) = Fields.coordinate_field(Spaces.SpectralElementSpace2D(h_grid))
        return Hypsography.LinearAdaption(
            @. Geometry.ZPoint((cosd(lat) + cosd(long) + 2) / height)
        )
    end
    return CommonSpaces.ExtrudedCubedSphereSpace(
        FT;
        radius = 10,
        h_elem,
        n_quad_points,
        z_elem,
        z_min = 0,
        z_max = 1,
        staggering = CommonSpaces.CellCenter(),
        hypsography_fun,
        context,
    )
end

cubed_sphere_space(FT = FT; kwargs...) = CommonSpaces.CubedSphereSpace(
    FT;
    radius = 10,
    h_elem = 2,
    n_quad_points = 3,
    context,
    kwargs...,
)

function masked_space(is_active = coords -> coords.lat > 0)
    space = cubed_sphere_space(; enable_mask = true)
    Spaces.set_mask!(is_active, space)
    return space
end

# Spaces are built anew for each writer, so a reopened file shares no objects
# with the writer that created it
function spaces()
    center = sphere_space()
    # columns are not distributed, so every MPI rank holds the whole column
    column_context = ClimaComms.SingletonCommsContext(ClimaComms.device(context))
    spaces = (;
        center,
        face = Spaces.face_space(center),
        level = Spaces.level(center, 1),
        point = TU.PointSpace(FT; context),
        column = TU.ColumnCenterFiniteDifferenceSpace(FT; context = column_context),
    )
    # HDF5Writer supports multi-column spaces only without MPI
    context isa ClimaComms.SingletonCommsContext || return spaces
    columns = TU.MultiColumnSpace(FT; context)
    return (;
        spaces...,
        columns,
        columns_horizontal = Spaces.horizontal_space(columns),
        columns_level = Spaces.level(columns, 1),
    )
end

reopen_spaces() = (;
    spaces()...,
    # equal to `center` but a distinct object, so stored in the same groups
    other_center = sphere_space(),
    masked = masked_space(),
)

group_keys(file) = Dict(
    kind => haskey(file, kind) ? sort(keys(file[kind])) : String[] for
    kind in ("domains", "meshes", "topologies", "grids", "grid_mask")
)

@testset "Append to a reopened HDF5 file" begin
    filename = new_filename()
    first_fields = map(Fields.coordinate_field, reopen_spaces())
    Y = Fields.FieldVector(; c = first_fields.center, f = first_fields.face)
    InputOutput.HDF5Writer(filename, context; overwrite = false) do writer
        foreach(pairs(first_fields)) do (name, field)
            InputOutput.write!(writer, field, "first/$name")
        end
        InputOutput.write!(writer, Y, "Y")
    end
    @test isfile(filename)
    stored_groups =
        InputOutput.HDF5Reader(reader -> group_keys(reader.file), filename, context)

    second_fields = map(Fields.local_geometry_field, reopen_spaces())
    Y2 = Fields.FieldVector(; c = second_fields.center, f = second_fields.face)
    InputOutput.HDF5Writer(filename, context; overwrite = false) do writer
        foreach(pairs(second_fields)) do (name, field)
            InputOutput.write!(writer, field, "second/$name")
        end
        InputOutput.write!(writer, Y2, "Y2")
    end

    # so that reading builds new grids instead of reusing the cached ones
    Cache.clean_cache!()
    InputOutput.HDF5Reader(filename, context) do reader
        @test group_keys(reader.file) == stored_groups
        for (prefix, fields) in (("first", first_fields), ("second", second_fields))
            for (name, field) in pairs(fields)
                restart = InputOutput.read_field(reader, "$prefix/$name")
                @test parent(restart) == parent(field)
                @test parent(Fields.coordinate_field(restart)) ==
                      parent(Fields.coordinate_field(field))
            end
        end
        # equal spaces are stored in the same groups, and so read as one space
        @test axes(InputOutput.read_field(reader, "first/other_center")) ===
              axes(InputOutput.read_field(reader, "second/center"))
        masked = InputOutput.read_field(reader, "second/masked")
        @test parent(Spaces.get_mask(axes(masked)).is_active) ==
              parent(Spaces.get_mask(axes(second_fields.masked)).is_active)
        Y_read = InputOutput.read_field(reader, "Y")
        @test parent(Y_read.c) == parent(Y.c)
        @test parent(Y_read.f) == parent(Y.f)
        @test InputOutput.read_field(reader, "Y2") == Y2
    end

    # A different surface is caught by comparing the stored data, whose path the
    # error names
    @testset "Mismatched space: $description" for (description, space, msg) in (
        ("vertical elements", sphere_space(; z_elem = 5), "does not match"),
        ("horizontal elements", sphere_space(; h_elem = 3), "does not match"),
        ("quadrature", sphere_space(; n_quad_points = 4), "does not match"),
        ("no topography", sphere_space(; topography = false), "does not match"),
        ("topography", sphere_space(; height = 20), "_z_surface"),
    )
        @test_throws msg InputOutput.HDF5Writer(
            filename,
            context;
            overwrite = false,
        ) do writer
            InputOutput.write!(writer, Fields.coordinate_field(space), "mismatch")
        end
    end
    InputOutput.HDF5Reader(filename, context) do reader
        @test group_keys(reader.file) == stored_groups
        @test !haskey(reader.file, "fields/mismatch")
        @test InputOutput.read_field(reader, "Y2") == Y2
    end
end

@testset "Append grids that share a name in another order" begin
    filename = new_filename()
    write_spheres(prefix, quadratures) =
        InputOutput.HDF5Writer(filename, context; overwrite = false) do writer
            for n_quad_points in quadratures
                # so that each grid, named "horizontal_grid", is on a new topology
                Cache.clean_cache!()
                space = cubed_sphere_space(; n_quad_points)
                name = "$prefix$n_quad_points"
                InputOutput.write!(writer, Fields.coordinate_field(space), name)
            end
        end
    # Store grids with 3 points and 4 points
    write_spheres("first", (3, 4))
    stored_groups =
        InputOutput.HDF5Reader(reader -> group_keys(reader.file), filename, context)
    @test stored_groups["topologies"] == ["2d"]
    # Order of writes shouldn't matter
    write_spheres("reversed", (4, 3))
    write_spheres("subset", (4,))
    Cache.clean_cache!()
    InputOutput.HDF5Reader(filename, context) do reader
        @test group_keys(reader.file) == stored_groups
        for prefix in ("first", "reversed", "subset")
            space = axes(InputOutput.read_field(reader, "$(prefix)4"))
            @test Spaces.quadrature_style(space) == Quadratures.GLL{4}()
        end
    end
end

@testset "Append a mismatched mask" begin
    filename = new_filename()
    write_masked(name, is_active) =
        InputOutput.HDF5Writer(filename, context; overwrite = false) do writer
            space = masked_space(is_active)
            InputOutput.write!(writer, Fields.coordinate_field(space), name)
        end
    write_masked("first", coords -> coords.lat > 0)
    # differs only at the north pole, so under MPI not every process sees it
    @test_throws "is_active" write_masked("second", coords -> 0 < coords.lat < 80)
end

@testset "Append a field of another float type" begin
    filename = new_filename()
    write_sphere(FT) =
        InputOutput.HDF5Writer(filename, context; overwrite = false) do writer
            space = cubed_sphere_space(FT)
            InputOutput.write!(writer, Fields.coordinate_field(space), string(FT))
        end
    write_sphere(Float64)
    # the Float32 radius equals the stored Float64 one, but its type differs
    @test_throws "domains/sphere" write_sphere(Float32)
end

@testset "Append a mismatched element order" begin
    filename = new_filename()
    mesh = Meshes.EquiangularCubedSphere(Domains.SphereDomain{FT}(10), 2)
    write_elemorder(name, elemorder) =
        InputOutput.HDF5Writer(filename, context; overwrite = false) do writer
            topology = Topologies.Topology2D(context, mesh, elemorder)
            space = Spaces.SpectralElementSpace2D(topology, Quadratures.GLL{3}())
            InputOutput.write!(writer, Fields.coordinate_field(space), name)
        end
    write_elemorder("default", Meshes.elements(mesh))
    @test_throws "elemorder" write_elemorder("curve", Topologies.spacefillingcurve(mesh))
end

# HDF5Writer supports multi-point spaces only without MPI
if context isa ClimaComms.SingletonCommsContext
    @testset "Append mismatched multi-point points" begin
        filename = new_filename()
        write_points(name, longs) =
            InputOutput.HDF5Writer(filename, context; overwrite = false) do writer
                points = Geometry.LatLongPoint.(FT[0, 1, 2], FT.(longs))
                columns = CommonSpaces.MultiColumnSpace(
                    FT;
                    points,
                    z_elem = 2,
                    z_min = 0,
                    z_max = 1,
                    staggering = CommonSpaces.CellCenter(),
                    device = ClimaComms.device(context),
                )
                space = Spaces.horizontal_space(columns)
                InputOutput.write!(writer, Fields.coordinate_field(space), name)
            end
        write_points("first", [3, 4, 5])
        @test_throws "points" write_points("shifted", [4, 5, 6])
    end
end

# A field with two components that depends on `i`
field(space, i) =
    map(lg -> (; a = i * lg.J, b = -lg.J), Fields.local_geometry_field(space))

function test_indices(filename, spaces, is)
    # so that reading builds new grids instead of reusing the cached ones
    Cache.clean_cache!()
    InputOutput.HDF5Reader(filename, context) do reader
        for (name, space) in pairs(spaces)
            @test InputOutput.nindices(reader, "$name") == length(is)
            for (index, i) in enumerate(is)
                restart = InputOutput.read_field(reader, "$name"; index)
                @test parent(restart) == parent(field(space, i))
                @test parent(Fields.coordinate_field(restart)) ==
                      parent(Fields.coordinate_field(space))
            end
        end
    end
end

@testset "Indexed fields" begin
    filename = new_filename()
    first_spaces = spaces()
    InputOutput.HDF5Writer(filename, context) do writer
        for i in 1:3, (name, space) in pairs(first_spaces)
            InputOutput.write!(writer, field(space, i), "$name"; index = i)
        end
        @test InputOutput.nindices(writer, "center") == 3
        @test InputOutput.nindices(writer, "missing") == 0
        InputOutput.write!(writer, field(first_spaces.center, 1), "plain")
        vector = Fields.FieldVector(; c = field(first_spaces.center, 1))
        InputOutput.write!(writer, vector, "vector")

        # a taken name is caught before the new grid is written
        stored_groups = group_keys(writer.file)
        new_space = sphere_space(; z_elem = 5)
        @test_throws "already in" InputOutput.write!(writer, field(new_space, 1), "plain")
        @test group_keys(writer.file) == stored_groups
    end
    test_indices(filename, first_spaces, 1:3)
    InputOutput.HDF5Reader(filename, context) do reader
        dataset = reader.file["fields/center"]
        @test last(InputOutput.HDF5.get_chunk(dataset)) == 1
        @test last(last(InputOutput.HDF5.get_extent_dims(dataset))) == -1
    end

    # overwrite index 2 and append index 4, given as any `Integer`, in a reopened
    # file
    second_spaces = spaces()
    InputOutput.HDF5Writer(filename, context; overwrite = false) do writer
        for (name, space) in pairs(second_spaces)
            InputOutput.write!(writer, field(space, 20), "$name"; index = 2)
            InputOutput.write!(writer, field(space, 4), "$name"; index = Int32(4))
        end
    end
    test_indices(filename, second_spaces, (1, 20, 3, 4))

    (; center, column) = second_spaces
    InputOutput.HDF5Writer(filename, context; overwrite = false) do writer
        for (msg, f, name, index) in (
            ("not in 1:5", field(center, 1), "center", 6),
            ("not in 1:5", field(center, 1), "center", 0),
            ("does not match", Fields.Field(Float32, center), "center", 5),
            ("does not match", field(column, 1), "center", 5),
            ("not an indexed field", field(center, 1), "plain", 1),
            ("not an indexed field", field(center, 1), "vector", 1),
        )
            @test_throws msg InputOutput.write!(writer, f, name; index)
        end
    end
    InputOutput.HDF5Reader(filename, context) do reader
        @test InputOutput.nindices(reader, "center") == 4
        @test_throws "with 4 indices" InputOutput.read_field(reader, "center")
        @test_throws "no index 5" InputOutput.read_field(reader, "center"; index = 5)
        @test_throws "not an indexed field" InputOutput.read_field(
            reader,
            "plain";
            index = 1,
        )
        @test parent(InputOutput.read_field(reader, "plain")) ==
              parent(field(center, 1))
    end
end

@testset "Dataset keyword arguments" begin
    filename = new_filename()
    center = sphere_space()
    face = Spaces.face_space(center)
    vector = Fields.FieldVector(; c = field(center, 1), f = field(face, 2))
    create_dataset_kwargs = (; shuffle = true, deflate = 4)
    InputOutput.HDF5Writer(filename, context) do writer
        InputOutput.write!(writer, field(center, 1), "plain")
        InputOutput.write!(writer, field(center, 1), "compressed"; create_dataset_kwargs)
        InputOutput.write!(writer, vector, "vector"; create_dataset_kwargs)
        for i in 1:2
            InputOutput.write!(
                writer,
                field(center, i),
                "indexed";
                index = i,
                create_dataset_kwargs,
            )
        end
    end
    InputOutput.HDF5Reader(filename, context) do reader
        properties(name) =
            InputOutput.HDF5.get_create_properties(reader.file["fields/$name"])
        (; Shuffle, Deflate) = InputOutput.HDF5.Filters
        @test properties("plain").layout == :contiguous
        for name in ("compressed", "vector/c", "vector/f", "indexed")
            @test collect(properties(name).filters) == [Shuffle(), Deflate(4)]
        end
        @test parent(InputOutput.read_field(reader, "compressed")) ==
              parent(field(center, 1))
        @test InputOutput.read_field(reader, "vector") == vector
        for i in 1:2
            restart = InputOutput.read_field(reader, "indexed"; index = i)
            @test parent(restart) == parent(field(center, i))
        end
    end
end
