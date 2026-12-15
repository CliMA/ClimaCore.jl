abstract type AbstractWriter end

"""
    layout_string(values)

Return the layout string of the `DataLayout` `values` (`"DataF"`, `"VIJFH"`, or
`"VIJHF"`), stored as the `data_layout` attribute of a dataset in an HDF5 file.
The strings match the layout names used by earlier versions of ClimaCore, so
files written by [`HDF5Writer`](@ref) remain readable by them. Other layouts
throw an error.
"""
layout_string(values) =
    values isa DataLayouts.DataF ? "DataF" :
    values isa DataLayouts.VIJFH ? "VIJFH" :
    values isa DataLayouts.VIJHF ? "VIJHF" :
    error("Cannot write layout $(typeof(values)) to an HDF5 file")

# Axis of the `H` dimension in the parent array of a `VIJHWithF` layout
parent_h_dim(values::DataLayouts.VIJHWithF) =
    something(DataLayouts.f_dim(values), 5) == 5 ? 4 : 5

"""
    HDF5Writer(filename::AbstractString,
               context::ClimaComms.AbstractCommsContext;
               overwrite::Bool = true)
    HDF5Writer(::Function,
               filename::AbstractString,
               context::ClimaComms.AbstractCommsContext;
               overwrite::Bool = true)

Open `filename` for writing ClimaCore objects with the ClimaCore HDF5 storage
conventions. Objects are written with [`write!`](@ref) and read back with
[`HDF5Reader`](@ref). The writer caches the domains, meshes, topologies, and
grids it has written, so each is stored once per file.

# Arguments

  - `filename`: Path of the HDF5 file.
  - `context`: The `ClimaComms` context of the run (`ClimaComms.context()`). For
    distributed fields it is the `MPICommsContext` the fields are distributed
    with; the file is then opened with MPI-IO.

# Keyword Arguments

  - `overwrite = true`: Replace an existing file. With `overwrite = false`, an
    existing file is opened for appending, and a missing file is created. The
    domains, meshes, topologies, and grids already in an appended file are
    reused when they match the ones being written, and a mismatch throws an
    error.

The `do`-block form passes the writer to the function and closes the file when
the function returns. Both forms require `context`.

!!! note

    The default Julia HDF5 binaries are built without MPI support. Writing with
    an `MPICommsContext` requires HDF5.jl configured with an MPI-enabled HDF5
    library; see [the HDF5.jl
    documentation](https://juliaio.github.io/HDF5.jl/stable/#Parallel-HDF5).

# Examples

```julia
InputOutput.HDF5Writer(filename, ClimaComms.context()) do writer
    InputOutput.write!(writer, Y, "Y")
end
```
"""
struct HDF5Writer{C <: ClimaComms.AbstractCommsContext} <: AbstractWriter
    file::HDF5.File
    context::C
    # written object => its group name, so that an object is looked up in the
    # file only once
    cache::IdDict{Any, String}
    # top-level group => names of the groups it held when the file was opened
    stored::Dict{String, Vector{String}}
end

function HDF5Writer(
    f::Function,
    filename::AbstractString,
    context::ClimaComms.AbstractCommsContext;
    overwrite::Bool = true,
)

    writer = HDF5Writer(filename, context; overwrite)
    try
        f(writer)
    finally
        Base.close(writer)
    end
end

function HDF5Writer(
    filename::AbstractString,
    context::ClimaComms.AbstractCommsContext;
    overwrite::Bool = true,
)
    # The root decides, since MPI ranks that disagree on creating the file hang.
    # See
    # https://github.com/JuliaIO/HDF5.jl/blob/9e003dc6df12b5b97722634e7b4798a69f94bc94/src/file.jl#L41-L58
    # Only the root looks the file up. On a Network File System, a node that
    # looks up a missing file can keep seeing it as missing for a while after
    # another node creates it, so the MPI-IO open on that node fails and the
    # other ranks hang.
    append =
        !overwrite &&
        ClimaComms.bcast(context, ClimaComms.iamroot(context) && isfile(filename))
    mode = append ? "r+" : "w"

    if context isa ClimaComms.SingletonCommsContext
        file = h5open(filename, mode)
    else
        file = h5open(filename, mode, context.mpicomm)
    end
    # Add an attribute to the file if it doesn't already exist
    if haskey(attributes(file), "ClimaCore version")
        file_version = VersionNumber(attrs(file)["ClimaCore version"])
        current_version = VERSION
        if file_version != current_version
            @warn "$filename was written using a different version of ClimaCore than is currently loaded" file_version current_version
        end
    else
        write_attribute(file, "ClimaCore version", string(VERSION))
    end
    stored = Dict{String, Vector{String}}(
        kind => group_names(file, kind) for kind in keys(file)
    )
    return HDF5Writer(file, context, IdDict{Any, String}(), stored)
end

function Base.close(hdfwriter::HDF5Writer)
    empty!(hdfwriter.cache)
    empty!(hdfwriter.stored)
    close(hdfwriter.file)
    return nothing
end

"""
    write_attributes!(writer::HDF5Writer, name::AbstractString, data::Dict)

Write the key-value pairs of `data` as attributes of the object at path `name`
in the file of `writer`.
"""
write_attributes!(writer::HDF5Writer, name::AbstractString, data::Dict) =
    h5writeattr(writer.file.filename, name, data)

function cartesianindices_to_matrix(elemorder)
    m, n = length(elemorder), length(eltype(elemorder))
    elemordermatrix = zeros(Int, m, n)
    for (i, order) in enumerate(elemorder)
        for j in 1:n
            elemordermatrix[i, j] = order[j]
        end
    end
    return elemordermatrix
end

"""
    write!(writer::HDF5Writer, obj[, name])

Write a domain, mesh, topology, or grid `obj` to the file of `writer` and return
the name it is stored under. `name` defaults to [`defaultname`](@ref).

Each object is written once per file: writing an object that is already in the
cache of `writer` leaves the file unchanged and returns the name it was first
stored under. References between objects use the returned name. `Field`s and
`FieldVector`s are written with the three-argument method below, are not cached,
and require an explicit `name`.

Objects that request the same name are stored in the groups `name`, `name_2`,
`name_3`, and so on. An object is stored in the first of them that matches it,
whether `writer` or an earlier writer of the file created the group, so objects
that match share a group. Objects match when their parameters, their data, and the
names of the objects they reference are the same. An object that matches none of
the groups gets a new group with the first free name. If `name` was already in the
file when `writer` opened it (e.g. with `overwrite = false`), an error is thrown
instead.
"""
function write!(writer::HDF5Writer, obj, name = defaultname(obj))
    get!(writer.cache, obj) do
        write_new!(writer, obj, name)
    end
end

# Top-level group of each kind of object; every path the writer builds starts with it
groupkind(::Domains.AbstractDomain) = "domains"
groupkind(::Meshes.AbstractMesh) = "meshes"
groupkind(::Topologies.AbstractTopology) = "topologies"
groupkind(::Grids.AbstractGrid) = "grids"
groupkind(::DataLayouts.IJHMask) = "grid_mask"

# Names of the groups in the top-level group `kind` of `file`
function group_names(file, kind)
    haskey(file, kind) || return String[]
    group = file[kind]
    names = group isa HDF5.Group ? keys(group) : String[]
    close(group)
    return names
end

"""
    group!([write, ]writer::HDF5Writer, kind, name, attributes[, mismatch])

Return the name `uname` of the group of `kind` that stores the object with
`attributes`, `key => value` pairs. A value that is a function is called with
`uname`.

The object is stored in the first group named `name` or `name_<n>` that has
exactly `attributes` and for which `mismatch(uname)`, which compares the data of
the object, is `nothing`. If there is none, a group is created under the first
free of these names, with `attributes`, and `write(group, uname)` writes its
data. If `name` was in the file when it was opened, an error with the mismatch
of each group is thrown instead.
"""
function group!(
    write,
    writer::HDF5Writer,
    kind,
    name,
    attributes,
    mismatch = Returns(nothing),
)
    named(uname) =
        [key => value isa Function ? value(uname) : value for (key, value) in attributes]
    names = group_names(writer.file, kind)
    candidates = filter(names) do uname
        startswith(uname, name) && occursin(r"^(_\d+)?$", chopprefix(uname, name))
    end
    messages = String[]
    for uname in candidates
        message = attribute_mismatch(writer, "$kind/$uname", named(uname))
        isnothing(message) && (message = mismatch(uname))
        isnothing(message) && return uname
        push!(messages, message)
    end
    any(in(get(writer.stored, kind, String[])), candidates) &&
        error(join(messages, "\n"))
    unames = (n == 1 ? String(name) : "$(name)_$n" for n in Iterators.countfrom(1))
    uname = first(Iterators.filter(!in(names), unames))
    group = create_group(writer.file, "$kind/$uname")
    for (key, value) in named(uname)
        write_attribute(group, key, value)
    end
    write(group, uname)
    return uname
end

group!(writer::HDF5Writer, kind, name, attributes) =
    group!(Returns(nothing), writer, kind, name, attributes)

# Message of the functions that compare an object with the file
function mismatch_message(writer::HDF5Writer, path)
    return "$path in $(writer.file.filename) does not match the object being written"
end

"""
    attribute_mismatch(writer::HDF5Writer, path::AbstractString, attributes)

Return `nothing` if the object `path` has exactly `attributes`, `name => value`
pairs, with the same types, and a message that lists the differences otherwise.
"""
function attribute_mismatch(writer::HDF5Writer, path::AbstractString, attributes)
    obj = writer.file[path]
    stored = Dict(attrs(obj))
    close(obj)
    expected = Dict{String, Any}(attributes)
    same(key) =
        haskey(stored, key) &&
        haskey(expected, key) &&
        typeof(stored[key]) == typeof(expected[key]) &&
        isequal(stored[key], expected[key])
    describe(dict, key) =
        haskey(dict, key) ? "$(dict[key]) ($(typeof(dict[key])))" : "absent"
    mismatch(key) =
        "\n  $key: $(describe(stored, key)) in the file, " *
        "$(describe(expected, key)) in the object"
    mismatched = filter(!same, sort!(collect(union(keys(stored), keys(expected)))))
    isempty(mismatched) && return nothing
    return string(mismatch_message(writer, path), ":", map(mismatch, mismatched)...)
end

"""
    dataset_mismatch(writer::HDF5Writer, path::AbstractString, data)

Return `nothing` if the dataset `path` holds `data`, or is missing if `data` is
`nothing`, and a message otherwise.
"""
function dataset_mismatch(writer::HDF5Writer, path::AbstractString, data)
    stored = haskey(writer.file, path) ? read(writer.file, path) : nothing
    # all processes take the same branch, even if one cannot yet read what another wrote
    ClimaComms.allreduce(writer.context, Int(stored != data), +) == 0 && return nothing
    return mismatch_message(writer, path)
end

"""
    data_mismatch(writer::HDF5Writer, path::AbstractString, data, access)

Return `nothing` if the dataset `path` holds the `Field` or `DataLayout` `data`,
whose `dataset_access` is `access`, and a message otherwise. The size of the
dataset is compared first, and then each MPI process compares its elements.
"""
function data_mismatch(writer::HDF5Writer, path::AbstractString, data, access)
    dims, localidx, transfer = access
    dataset = open_dataset(writer.file, path; transfer...)
    # all processes take the same branches, so none is left waiting in a collective call
    differs = size(dataset) != dims || dataset[localidx...] != Array(parent(data))
    close(dataset)
    ClimaComms.allreduce(writer.context, Int(differs), +) == 0 && return nothing
    return mismatch_message(writer, path)
end

# Domains
"""
    defaultname(obj)

Return the default name under which [`write!`](@ref) stores a domain, mesh,
topology, or grid, e.g. `"sphere"`, `"z-interval"`, `"cubedsphere"`, or
`"horizontal_grid"`. `Field`s and `FieldVector`s have no default name.
"""
function defaultname end
defaultname(::Domains.SphereDomain) = "sphere"
function defaultname(domain::Domains.IntervalDomain)
    Domains.coordinate_type(domain) <: Geometry.XPoint && return "x-interval"
    Domains.coordinate_type(domain) <: Geometry.YPoint && return "y-interval"
    Domains.coordinate_type(domain) <: Geometry.ZPoint && return "z-interval"
    return "interval"
end

"""
    write_new!(writer::HDF5Writer, obj, name::AbstractString = defaultname(obj))

Write `obj` to the file of `writer`, bypassing the cache, and return the name of
its group, `name` or `name_<n>`. Methods exist for `Domains.IntervalDomain`,
`Domains.SphereDomain`, `Meshes.IntervalMesh`, `Meshes.RectilinearMesh`,
`Meshes.AbstractCubedSphere`, `Topologies.IntervalTopology`,
`Topologies.Topology2D`, and the grid types `Grids.SpectralElementGrid1D`,
`Grids.SpectralElementGrid2D`, `Grids.FiniteDifferenceGrid`,
`Grids.MultiPointGrid`, `Grids.ExtrudedFiniteDifferenceGrid`, and
`Grids.LevelGrid`. Each method writes the objects that `obj` depends on (e.g.
the mesh of a topology) with [`write!`](@ref), and stores `obj` with `group!` in
a group under `domains/`, `meshes/`, `topologies/`, or `grids/`, with its
parameters and the names of the objects it depends on as attributes.

Called from [`write!`](@ref).
"""
function write_new!(
    writer::HDF5Writer,
    domain::Domains.IntervalDomain,
    name::AbstractString = defaultname(domain),
)
    attributes = Pair{String, Any}[
        "type" => "IntervalDomain",
        "coord_type" => string(nameof(typeof(domain.coord_min))),
        "coord_min" => Geometry.component(domain.coord_min, 1),
        "coord_max" => Geometry.component(domain.coord_max, 1),
    ]
    !isnothing(domain.boundary_names) && push!(
        attributes,
        "boundary_names" => [String(bname) for bname in domain.boundary_names],
    )
    return group!(writer, groupkind(domain), name, attributes)
end

function write_new!(
    writer::HDF5Writer,
    domain::Domains.SphereDomain,
    name::AbstractString = defaultname(domain),
)
    attributes = ("type" => "SphereDomain", "radius" => domain.radius)
    return group!(writer, groupkind(domain), name, attributes)
end

# Meshes
defaultname(mesh::Meshes.IntervalMesh) = defaultname(mesh.domain)
defaultname(::Meshes.RectilinearMesh) = "rectilinear"
defaultname(::Meshes.AbstractCubedSphere) = "cubedsphere"

function write_new!(
    writer::HDF5Writer,
    mesh::Meshes.IntervalMesh,
    name::AbstractString = defaultname(mesh),
)
    attributes = Pair{String, Any}[
        "type" => "IntervalMesh",
        "domain" => write!(writer, mesh.domain),
        "nelements" => Meshes.nelements(mesh),
        "reverse_mode" => mesh.reverse_mode,
    ]
    if occursin("LinRange", string(typeof(mesh.faces)))
        push!(attributes, "faces_type" => "Range")
    else
        push!(
            attributes,
            "faces_type" => "Array",
            "faces" => [getfield(mesh.faces[i], 1) for i in 1:length(mesh.faces)],
        )
    end
    (; stretch) = mesh
    push!(attributes, "stretch_type" => string(nameof(typeof(stretch))))
    fns = fieldnames(typeof(stretch))
    if !isempty(fns)
        vals = map(fns) do fn
            getfield(stretch, fn)
        end
        push!(attributes, "stretch_params" => [vals...])
    end
    return group!(writer, groupkind(mesh), name, attributes)
end

function write_new!(
    writer::HDF5Writer,
    mesh::Meshes.RectilinearMesh,
    name::AbstractString = defaultname(mesh),
)
    attributes = (
        "type" => "RectilinearMesh",
        "intervalmesh1" => write!(writer, mesh.intervalmesh1),
        "intervalmesh2" => write!(writer, mesh.intervalmesh2),
    )
    return group!(writer, groupkind(mesh), name, attributes)
end

function write_new!(
    writer::HDF5Writer,
    mesh::Meshes.AbstractCubedSphere,
    name::AbstractString = defaultname(mesh),
)
    attributes = (
        "type" => string(nameof(typeof(mesh))),
        "ne" => Meshes.n_elements_per_panel_direction(mesh),
        "localelementmap" => string(nameof(typeof(mesh.localelementmap))),
        "domain" => write!(writer, mesh.domain),
    )
    return group!(writer, groupkind(mesh), name, attributes)
end

# Topologies
defaultname(::Topologies.Topology2D) = "2d"
defaultname(topology::Topologies.IntervalTopology) = defaultname(topology.mesh)

function write_new!(
    writer::HDF5Writer,
    topology::Topologies.IntervalTopology,
    name::AbstractString = defaultname(topology),
)
    attributes =
        ("type" => "IntervalTopology", "mesh" => write!(writer, topology.mesh))
    return group!(writer, groupkind(topology), name, attributes)
end

function write_new!(
    writer::HDF5Writer,
    topology::Topologies.Topology2D,
    name::AbstractString = defaultname(topology),
)
    @assert writer.context == topology.context

    kind = groupkind(topology)
    attributes =
        ("type" => "Topology2D", "mesh" => write!(writer, topology.mesh))
    elemorder_matrix =
        topology.elemorder isa CartesianIndices ? nothing :
        reinterpret(reshape, Int, topology.elemorder)
    # the element order is global, so every rank compares all of it
    mismatch(uname) =
        dataset_mismatch(writer, "$kind/$uname/elemorder", elemorder_matrix)
    return group!(writer, kind, name, attributes, mismatch) do group, uname
        isnothing(elemorder_matrix) && return
        if writer.context isa ClimaComms.SingletonCommsContext
            write_dataset(group, "elemorder", elemorder_matrix)
        else
            elemorder_dataset = create_dataset(
                group,
                "elemorder",
                datatype(eltype(elemorder_matrix)),
                dataspace(size(elemorder_matrix));
                dxpl_mpio = :collective,
            )
            elemorder_dataset[:, topology.local_elem_gidx] =
                elemorder_matrix[:, topology.local_elem_gidx]
        end
    end
end

# Grids
#
defaultname(::DataLayouts.IJHMask) = "IJHMask"
defaultname(::Grids.SpectralElementGrid1D) = "horizontal_grid"
defaultname(::Grids.SpectralElementGrid2D) = "horizontal_grid"
defaultname(::Grids.ExtrudedFiniteDifferenceGrid) = "extruded_finite_difference_grid"
defaultname(grid::Grids.FiniteDifferenceGrid) = defaultname(grid.topology)
defaultname(::Grids.MultiPointGrid) = "multi_point_grid"
defaultname(grid::Grids.LevelGrid) = "$(defaultname(grid.full_grid)): level $(grid.level)"

function write_new!(
    writer::HDF5Writer,
    grid::Grids.SpectralElementGrid1D,
    name::AbstractString = defaultname(grid),
)
    quad = Spaces.quadrature_style(grid)
    attributes = (
        "type" => "SpectralElementGrid1D",
        "quadrature_type" => string(nameof(typeof(quad))),
        "quadrature_num_points" => Quadratures.degrees_of_freedom(quad),
        "discretization" => grid.discretization isa Grids.DG ? "DG" : "CG",
        "topology" => write!(writer, Spaces.topology(grid)),
    )
    return group!(writer, groupkind(grid), name, attributes)
end

function write_new!(
    writer::HDF5Writer,
    grid::Grids.SpectralElementGrid2D,
    name::AbstractString = defaultname(grid),
)
    quad = Spaces.quadrature_style(grid)
    attributes = Pair{String, Any}[
        "type" => "SpectralElementGrid2D",
        "quadrature_type" => string(nameof(typeof(quad))),
        "quadrature_num_points" => Quadratures.degrees_of_freedom(quad),
        "bubble" => grid.enable_bubble ? "true" : "false",
        "discretization" => grid.discretization isa Grids.DG ? "DG" : "CG",
        "topology" => write!(writer, Spaces.topology(grid)),
    ]
    if !(grid.mask isa DataLayouts.NoMask)
        push!(
            attributes,
            "grid_mask" => write!(writer, grid.mask, Spaces.topology(grid)),
        )
    end
    return group!(writer, groupkind(grid), name, attributes)
end

function write_new!(
    writer::HDF5Writer,
    grid::Grids.FiniteDifferenceGrid,
    name::AbstractString = defaultname(grid),
)
    attributes = (
        "type" => "FiniteDifferenceGrid",
        "topology" => write!(writer, Spaces.topology(grid)),
    )
    return group!(writer, groupkind(grid), name, attributes)
end

function write_new!(
    writer::HDF5Writer,
    grid::Grids.MultiPointGrid,
    name::AbstractString = defaultname(grid),
)
    kind = groupkind(grid)
    attributes =
        ("type" => "MultiPointGrid", "radius" => grid.global_geometry.radius)
    # 2×N matrix of (lat, long) coordinates, one column per point
    points = Array(parent(grid.local_geometry.coordinates))[1, 1, 1, :, :]
    mismatch(uname) = dataset_mismatch(writer, "$kind/$uname/points", points)
    return group!(writer, kind, name, attributes, mismatch) do group, uname
        write_dataset(group, "points", points)
    end
end


function write_new!(
    writer::HDF5Writer,
    grid::Grids.ExtrudedFiniteDifferenceGrid,
    name::AbstractString = defaultname(grid),
)
    attributes = Pair{String, Any}[
        "type" => "ExtrudedFiniteDifferenceGrid",
        "horizontal_grid" => write!(writer, grid.horizontal_grid),
        "vertical_grid" => write!(writer, grid.vertical_grid),
        "deep" => grid.global_geometry isa Geometry.DeepSphericalGlobalGeometry,
    ]
    hypsography = grid.hypsography
    surface_name(uname) = "_z_surface/$uname"
    if hypsography isa Hypsography.LinearAdaption
        push!(
            attributes,
            "hypsography_type" => "LinearAdaption",
            "hypsography_surface" => surface_name,
        )
    elseif hypsography isa Hypsography.SLEVEAdaption
        push!(
            attributes,
            "hypsography_type" => "SLEVEAdaption",
            "hypsography_ηₕ" => hypsography.ηₕ,
            "hypsography_s" => hypsography.s,
            "hypsography_surface" => surface_name,
        )
    end
    hypsography isa Grids.Flat &&
        return group!(writer, groupkind(grid), name, attributes)
    (; surface) = hypsography
    access = dataset_access(writer, surface)
    mismatch(uname) =
        data_mismatch(writer, "fields/$(surface_name(uname))", surface, access)
    return group!(writer, groupkind(grid), name, attributes, mismatch) do group, uname
        write!(writer, surface, surface_name(uname))
    end
end


function write_new!(
    writer::HDF5Writer,
    grid::Grids.LevelGrid,
    name::AbstractString = defaultname(grid),
)
    attributes = Pair{String, Any}[
        "type" => "LevelGrid",
        "full_grid" => write!(writer, grid.full_grid),
    ]
    if grid.level isa PlusHalf
        push!(attributes, "level_half" => grid.level - half)
    else
        push!(attributes, "level" => grid.level)
    end
    return group!(writer, groupkind(grid), name, attributes)
end

function write!(
    writer::HDF5Writer,
    mask::DataLayouts.IJHMask,
    topology::Topologies.AbstractTopology,
    name::AbstractString = defaultname(mask),
)
    get!(writer.cache, mask) do
        kind = groupkind(mask)
        access = dataset_access(writer, mask.is_active, topology)
        mismatch(uname) =
            data_mismatch(writer, "$kind/$uname/is_active", mask.is_active, access)
        group!(writer, kind, name, (), mismatch) do group, uname
            write!(writer, group, mask.is_active, "is_active", topology)
        end
    end
end

# write fields
"""
    write!(
        writer::HDF5Writer,
        field::Fields.Field,
        name::AbstractString;
        index,
        create_dataset_kwargs,
    )
    write!(
        writer::HDF5Writer,
        fieldvector::Fields.FieldVector,
        name::AbstractString;
        create_dataset_kwargs,
    )

Write `field` or `fieldvector` to the file of `writer` under `name` and return
`name`.

A `Field` is stored as the dataset `fields/<name>`, with its data layout,
element type, grid name, and staggering as attributes; the grid is written
with [`write!`](@ref) if it is not in the file yet. A `FieldVector` is stored
as the group `fields/<name>`, and each component is written as a `Field` (or a
nested `FieldVector`) under `<name>/<key>`, so the component `Y.c` of a
`FieldVector` named `"Y"` is stored as `"Y/c"`. `Field`s and `FieldVector`s are
not cached and can be written more than once under different names.

With the keyword `index`, `field` is written at position `index` of the indexed
field `name`, a dataset `fields/<name>` with one more dimension than the parent
array of `field`, along which it grows. `index` must be in `1:n+1`, where `n` is
the number of fields stored ([`nindices`](@ref)). An `index` of `n + 1` appends
`field`, and a smaller `index` overwrites the field stored there. The fields of an
indexed field share one space, element type, and data layout, which writing to a
stored indexed field (e.g. in a file reopened with `overwrite = false`) checks.
Read them back with [`read_field`](@ref) and `index`. Only a `Field` can be
indexed, not a `FieldVector`.

When `write!` creates the datasets of `field` or `fieldvector`, it passes
`create_dataset_kwargs`, a `NamedTuple` of keyword arguments of HDF5.jl's
`create_dataset` (e.g. `(; shuffle = true, deflate = 4)`). The chunks, fill
time, and MPI transfer properties that `write!` sets cannot be changed this way.
"""
function write!(
    writer::HDF5Writer,
    field::Fields.Field,
    name::AbstractString;
    index::Union{Integer, Nothing} = nothing,
    create_dataset_kwargs::NamedTuple = (;),
)
    isnothing(index) &&
        return write!(writer, field, name, axes(field); create_dataset_kwargs)
    path = "fields/$name"
    n = nindices(writer, name)
    1 <= index <= n + 1 ||
        error("cannot write $path at index $index, which is not in 1:$(n + 1)")
    space = axes(field)
    array = parent(field)
    attributes = field_attributes(field, "IndexedField", write!(writer, space))
    dims, localidx, transfer = dataset_access(writer, field)
    if n == 0
        dataset = create_dataset(
            writer.file,
            path,
            datatype(eltype(array)),
            ((dims..., 1), (dims..., -1));
            # first, so that the keywords below take precedence
            create_dataset_kwargs...,
            # no chunk holds data of two indices
            chunk = (field_chunk(Fields.field_values(field), dims)..., 1),
            fill_time = :never,
            transfer...,
        )
        for (key, value) in attributes
            write_attribute(dataset, key, value)
        end
        space isa Spaces.AbstractPointSpace &&
            write_local_geometry!(writer, name, space)
    else
        message = attribute_mismatch(writer, path, attributes)
        if isnothing(message) && space isa Spaces.AbstractPointSpace
            lg_array = Array(parent(Spaces.local_geometry_data(space)))
            message =
                dataset_mismatch(writer, "local_geometry_data/$name", lg_array)
        end
        isnothing(message) || error(message)
        dataset = open_dataset(writer.file, path; transfer...)
        index == n + 1 && HDF5.set_extent_dims(dataset, (dims..., n + 1))
    end
    dataset[localidx..., Int(index)] = array
    close(dataset)
    return name
end

"""
    field_chunk(values, dims)

Return the HDF5 chunk size of a field with the data layout `values` and the size
`dims`.

A field is one chunk, except with a `VIJHWithF` layout, where a field larger
than 16 MiB is split along its elements into several chunks of about 16 MiB
each. For example, a 40 MiB field of 100 elements is stored in three chunks of
up to 34 elements.
"""
function field_chunk(values, dims)
    values isa DataLayouts.VIJHWithF || return dims
    h_dim = parent_h_dim(values)
    field_bytes = sizeof(eltype(parent(values))) * prod(dims)
    # HDF5 limits a chunk to 4 GiB
    nchunks = cld(field_bytes, 16 * 2^20)
    chunk_nelems = cld(dims[h_dim], nchunks)
    return ntuple(d -> d == h_dim ? chunk_nelems : dims[d], length(dims))
end

"""
    dataset_access(writer::HDF5Writer, field::Fields.Field)
    dataset_access(writer::HDF5Writer, values::DataLayouts.DataLayout, topology)

Return `(dims, localidx, transfer)`, which describes how this process accesses
the dataset holding `field`, or `values` on `topology`, in the file of `writer`.

`dims` is the size of the dataset, `localidx` indexes the part that this process
reads or writes, and `transfer` holds the HDF5 transfer properties.
"""
function dataset_access(writer::HDF5Writer, field::Fields.Field)
    space = axes(field)
    # topology is only queried under MPI: point spaces have no grid, and
    # multi-point and multi-column spaces have no topology and are
    # single-process only
    topology =
        writer.context isa ClimaComms.SingletonCommsContext ||
        space isa Spaces.AbstractPointSpace ? nothing : Spaces.topology(space)
    return dataset_access(writer, Fields.field_values(field), topology)
end

function dataset_access(
    writer::HDF5Writer,
    values::DataLayouts.DataLayout,
    topology,
)
    array = parent(values)
    nd = ndims(array)
    if writer.context isa ClimaComms.SingletonCommsContext ||
       !(topology isa Topologies.Topology2D)
        return size(array), ntuple(_ -> (:), nd), (;)
    end
    h_dim = parent_h_dim(values)
    dims = ntuple(d -> d == h_dim ? Topologies.nelems(topology) : size(array, d), nd)
    localidx = ntuple(d -> d == h_dim ? topology.local_elem_gidx : (:), nd)
    return dims, localidx, (; dxpl_mpio = :collective)
end

"""
    write!(
        writer::HDF5Writer,
        group,
        values::DataLayouts.DataLayout,
        name::AbstractString,
        topology::Topologies.AbstractTopology,
    )

Write the `DataLayout` `values` on `topology` as the dataset `name` in the HDF5
`group`, with its layout and element type as attributes, and return `name`.
Used for grid masks.
"""
function write!(
    writer::HDF5Writer,
    group,
    values::DataLayouts.DataLayout,
    name::AbstractString,
    topology::Topologies.AbstractTopology,
)
    dims, localidx, transfer = dataset_access(writer, values, topology)
    array = parent(values)
    dataset = create_dataset(
        group,
        name,
        datatype(eltype(array)),
        dataspace(dims);
        transfer...,
    )
    dataset[localidx...] = array
    write_attribute(dataset, "type", layout_string(values))
    write_attribute(dataset, "data_eltype", string(eltype(values)))
    return name
end


"""
    write!(
        writer::HDF5Writer,
        field::Fields.Field,
        name::AbstractString,
        space::Spaces.AbstractSpace;
        create_dataset_kwargs = (;),
    )

Write a `Field` on `space` as the dataset `fields/<name>` and return `name`.

The dataset is created with `create_dataset_kwargs` and, if they are not empty,
in chunks. The grid of `space` is written first with [`write!`](@ref), and its
name is stored in the `grid` attribute of the dataset, together with the data
layout, element type, and staggering of the field. With a distributed `writer`
context on a `Topology2D`, each rank writes its own elements with a collective
MPI write. A `PointSpace` has no grid to reference, so its local geometry data
is stored as the dataset `local_geometry_data/<name>` instead.
"""
function write!(
    writer::HDF5Writer,
    field::Fields.Field,
    name::AbstractString,
    space::Spaces.AbstractSpace;
    create_dataset_kwargs::NamedTuple = (;),
)
    path = "fields/$name"
    haskey(writer.file, path) && error("$path is already in $(writer.file.filename)")
    attributes = field_attributes(field, "Field", write!(writer, space))
    dims, localidx, transfer = dataset_access(writer, field)
    array = parent(field)
    # filters such as compression need a chunked dataset
    chunk =
        isempty(create_dataset_kwargs) ? (;) :
        (; chunk = field_chunk(Fields.field_values(field), dims))
    dataset = create_dataset(
        writer.file,
        path,
        datatype(eltype(array)),
        dataspace(dims);
        # first, so that the keywords below take precedence
        create_dataset_kwargs...,
        chunk...,
        transfer...,
    )
    dataset[localidx...] = array
    for (key, value) in attributes
        write_attribute(dataset, key, value)
    end
    space isa Spaces.AbstractPointSpace &&
        write_local_geometry!(writer, name, space)
    return name
end

"""
    write!(writer::HDF5Writer, space::Spaces.AbstractSpace)

Write the grid of `space` and return the name it is stored under. A point space
has no grid, so nothing is written and `nothing` is returned.
"""
write!(writer::HDF5Writer, space::Spaces.AbstractSpace) = write!(writer, Spaces.grid(space))
write!(::HDF5Writer, ::Spaces.AbstractPointSpace) = nothing

"""
    field_attributes(field::Fields.Field, type::AbstractString, grid_name)

Return the attributes of the dataset of `field`, whose type is `type`, as
`name => value` pairs. `grid_name` is the name of the group of the grid of
`field`, from `write!(writer, axes(field))`.
"""
function field_attributes(
    field::Fields.Field,
    type::AbstractString,
    grid_name,
)
    space = axes(field)
    attributes = Pair{String, Any}[
        "type" => type,
        "data_layout" => layout_string(Fields.field_values(field)),
        "field_eltype" => string(eltype(field)),
    ]
    space isa Spaces.AbstractPointSpace && return attributes
    push!(attributes, "grid" => grid_name)
    staggering = Spaces.staggering(space)
    isnothing(staggering) || push!(
        attributes,
        "staggering" => string(nameof(typeof(staggering))),
    )
    return attributes
end

"""
    write_local_geometry!(writer::HDF5Writer, name::AbstractString, space)

Write the local geometry data of the point space `space` as the dataset
`local_geometry_data/<name>`, which [`read_field`](@ref) reads to rebuild the
space of the field `name`.
"""
function write_local_geometry!(writer::HDF5Writer, name::AbstractString, space)
    lg_array = parent(Spaces.local_geometry_data(space))
    dataset = create_dataset(
        writer.file,
        "local_geometry_data/$name",
        datatype(eltype(lg_array)),
        dataspace(size(lg_array)),
    )
    dataset[:] = lg_array
    write_attribute(
        dataset,
        "local_geometry_type",
        string(Grids.local_geometry_type(typeof(space))),
    )
end

function write!(
    writer::HDF5Writer,
    fieldvector::Fields.FieldVector,
    name::AbstractString;
    create_dataset_kwargs::NamedTuple = (;),
)
    group = create_group(writer.file, "fields/$name")
    write_attribute(group, "type", "FieldVector")
    for (key, component) in pairs(Fields.field_vector_values(fieldvector))
        write!(writer, component, "$name/$key"; create_dataset_kwargs)
    end
    return name
end


"""
    write!(writer::HDF5Writer, name => value...)

Write one or more `name => value` pairs to `writer`, as
`write!(writer, value, name)` for each pair. Return `nothing`.
"""
function write!(writer::HDF5Writer, pairs::Pair...)
    for (name, value) in pairs
        write!(writer, value, name)
    end
    return nothing
end


"""
    write!(filename::AbstractString, name => value...)

Open an [`HDF5Writer`](@ref) on `filename`, write one or more `name => value`
pairs to it, and close the file.
"""
function write!(filename::AbstractString, pairs::Pair...)
    hdfwriter = HDF5Writer(filename)
    try
        write!(hdfwriter, pairs...)
    finally
        Base.close(hdfwriter)
    end
end
