# Edge-case meshes for GPU operator kernels, compared against a CPU reference:
#  - single-element meshes, where every element face is a periodic self-neighbor
#    (1x1 rectangle) or a panel seam (ne = 1 cubed sphere), so DSS and operator
#    kernels get no interior element connectivity;
#  - boundary-only columns, where the boundary windows of a finite difference
#    stencil cover the whole column and the interior loop is empty.
# Registered :gpu_only because the point is the CPU-vs-GPU comparison; on a CPU
# device it degenerates to comparing two CPU runs.
using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaCore:
    Domains,
    Meshes,
    Topologies,
    Spaces,
    Fields,
    Geometry,
    Operators,
    MatrixFields,
    Quadratures
import ClimaCore.CommonSpaces:
    MultiColumnSpace, ColumnSpace, ExtrudedCubedSphereSpace, CellCenter

import ClimaCore  # for `pkgdir` below
@isdefined(TU) || include(
    joinpath(pkgdir(ClimaCore), "test", "TestUtilities", "TestUtilities.jl"),
);
import .TestUtilities as TU
using .TestUtilities: device_matches_cpu

const test_device = ClimaComms.device()
const cpu_device = ClimaComms.CPUSingleThreaded()
@info "gpu_edge_cases: comparing $test_device against $cpu_device"

function periodic_1x1_space(::Type{FT}, device) where {FT}
    context = ClimaComms.SingletonCommsContext(device)
    domain = Domains.RectangleDomain(
        Domains.IntervalDomain(
            Geometry.XPoint(-FT(π)),
            Geometry.XPoint(FT(π)),
            periodic = true,
        ),
        Domains.IntervalDomain(
            Geometry.YPoint(-FT(π)),
            Geometry.YPoint(FT(π)),
            periodic = true,
        ),
    )
    mesh = Meshes.RectilinearMesh(domain, 1, 1)
    topology = Topologies.Topology2D(context, mesh)
    return Spaces.SpectralElementSpace2D(topology, Quadratures.GLL{4}())
end

function ne1_sphere_space(::Type{FT}, device) where {FT}
    context = ClimaComms.SingletonCommsContext(device)
    domain = Domains.SphereDomain(FT(1))
    mesh = Meshes.EquiangularCubedSphere(domain, 1)
    topology = Topologies.Topology2D(context, mesh)
    return Spaces.SpectralElementSpace2D(topology, Quadratures.GLL{4}())
end

function single_level_column_spaces(::Type{FT}, device) where {FT}
    context = ClimaComms.SingletonCommsContext(device)
    domain = Domains.IntervalDomain(
        Geometry.ZPoint(FT(0)),
        Geometry.ZPoint(FT(1));
        boundary_names = (:bottom, :top),
    )
    mesh = Meshes.IntervalMesh(domain; nelems = 1)
    topology = Topologies.IntervalTopology(context, mesh)
    center_space = Spaces.CenterFiniteDifferenceSpace(topology)
    return (center_space, Spaces.FaceFiniteDifferenceSpace(center_space))
end

function se_operator_results(space)
    coords = Fields.coordinate_field(space)
    is_sphere = :lat in propertynames(coords)
    f =
        is_sphere ? (@. sind(coords.lat) + cosd(coords.long)) :
        (@. sin(coords.x) + cos(coords.y))
    u = @. Geometry.UVVector(f, 2 * f)
    grad_f = Operators.Gradient().(f)
    wdiv_u = Operators.Divergence{Operators.WeakForm}().(u)
    Spaces.weighted_dss!(grad_f)
    Spaces.weighted_dss!(wdiv_u)
    return (grad_f, wdiv_u)
end

@testset "single-element SE meshes (device vs CPU) [$FT]" for FT in (
    Float32,
    Float64,
)
    for get_space in (periodic_1x1_space, ne1_sphere_space)
        results = se_operator_results(get_space(FT, test_device))
        results_cpu = se_operator_results(get_space(FT, cpu_device))
        for (field, field_cpu) in zip(results, results_cpu)
            @test device_matches_cpu(field, field_cpu; rtol = 10 * eps(FT))
            @test all(isfinite, Array(parent(field)))
        end
    end
end

function fd_f2c_results(center_space, face_space)
    FT = Spaces.undertype(center_space)
    zf = Fields.coordinate_field(face_space).z
    u = @. Geometry.WVector(zf + FT(0.5))
    w = @. zf^2 + 1
    divf2c = Operators.DivergenceF2C()
    gradf2c = Operators.GradientF2C()
    interpf2c = Operators.InterpolateF2C()
    return (divf2c.(u), gradf2c.(w), interpf2c.(w))
end

function fd_c2f_results(center_space, face_space)
    FT = Spaces.undertype(center_space)
    zc = Fields.coordinate_field(center_space).z
    f = @. zc^2 + 1
    gradc2f = Operators.GradientC2F(
        bottom = Operators.SetGradient(Geometry.WVector(FT(1))),
        top = Operators.SetGradient(Geometry.WVector(FT(2))),
    )
    interpc2f = Operators.InterpolateC2F(
        bottom = Operators.Extrapolate(),
        top = Operators.Extrapolate(),
    )
    return (gradc2f.(f), interpc2f.(f))
end

# Advection and nested-multiply stencils, covering advection (pointwise and
# operator-matrix) and matrix multiplication in GPU kernels.
function fd_advection_inputs(center_space, face_space)
    FT = Spaces.undertype(center_space)
    zc = Fields.coordinate_field(center_space).z
    zf = Fields.coordinate_field(face_space).z
    x = @. zc / (zc + 1) + FT(0.5)
    w = @. Geometry.WVector(zf / (zf + 1) + FT(0.5))
    u³ = Geometry.Contravariant3Vector.(
        Geometry.contravariant3.(w, Fields.local_geometry_field(face_space)),
    )
    return (; FT, x, w, u³)
end

function fd_advection_results(center_space, face_space)
    (; FT, x, w) = fd_advection_inputs(center_space, face_space)
    up3 = Operators.Upwind3rdOrderBiasedProductC2F(
        bottom = Operators.Extrapolate(1),
        top = Operators.Extrapolate(1),
    )
    div_sv = Operators.DivergenceF2C(
        bottom = Operators.SetValue(Geometry.Contravariant3Vector(FT(0))),
        top = Operators.SetValue(Geometry.Contravariant3Vector(FT(0))),
    )
    gradc2f = Operators.GradientC2F(
        bottom = Operators.SetGradient(Geometry.WVector(FT(1))),
        top = Operators.SetGradient(Geometry.WVector(FT(0))),
    )
    divf2c = Operators.DivergenceF2C()
    return (
        (@. div_sv(up3(w, x))),
        (@. divf2c(gradc2f(x))),
        fd_pointwise_advection_results(center_space, face_space)...,
    )
end

# The pointwise-evaluated advection operators (no operator-matrix rewrite):
# LinVanLeerC2F, FCTZalesak (tuple-valued advected field and neighboring-face
# velocities) and TVDLimitedFluxC2F (contravariant extra parameter). Safe on
# 1- and 2-center columns, where they clamp all indices.
function fd_pointwise_advection_results(center_space, face_space)
    (; FT, x, w, u³) = fd_advection_inputs(center_space, face_space)
    lvl = Operators.LinVanLeerC2F(
        constraint = Operators.MonotoneLocalExtrema(),
    )
    fctz = Operators.FCTZalesak()
    tvd = Operators.TVDLimitedFluxC2F(method = Operators.MinModLimiter())
    return (
        lvl.(w, x, FT(0.1)),
        fctz.(u³, tuple.(x, x .* FT(0.9))),
        tvd.(u³, x, u³),
    )
end

# Fluxes of a NamedTuple-valued field under divergences whose SetValue
# conditions impose plain vectors, which apply to every component of the flux.
# On GPUs, a divergence caches its operand, where every imposed value must have
# the NamedTuple type of the flux.
tracer_densities(x) = (; tot = x, liq = x / 10, ice = x / 5)
function fd_tuple_flux_results(center_space, face_space)
    (; FT, x, u³) = fd_advection_inputs(center_space, face_space)
    ρq = tracer_densities.(x)
    zero_flux = Operators.SetValue(Geometry.Contravariant3Vector(FT(0)))
    div_sv = Operators.DivergenceF2C(bottom = zero_flux, top = zero_flux)
    div_sv_ex =
        Operators.DivergenceF2C(bottom = zero_flux, top = Operators.Extrapolate())
    lvl = Operators.LinVanLeerC2F(
        constraint = Operators.MonotoneLocalExtrema(),
    )
    up3 = Operators.Upwind3rdOrderBiasedProductC2F(
        bottom = Operators.Extrapolate(),
        top = Operators.Extrapolate(),
    )
    return ((@. div_sv(lvl(u³, ρq, FT(0.5)))), (@. div_sv_ex(up3(u³, ρq))))
end

# The mean over the two faces of each cell, where the first interior face replaces
# the bottom face, and the last interior face the top face. Each of the two
# boundary values is a level of the operand, which varies between columns.
function mean_over_interior_faces(x)
    top_level = Spaces.nlevels(axes(x)) - 1 - Fields.half
    below = Operators.BottomBiasedF2C(
        bottom = Operators.SetValue(Fields.level(x, 1 + Fields.half)),
    )
    above = Operators.TopBiasedF2C(
        top = Operators.SetValue(Fields.level(x, top_level)),
    )
    return @. (below(x) + above(x)) / 2
end

# Mean gradients of a scalar (vector-valued) and of a vector (tensor-valued).
function fd_level_boundary_results(center_space)
    FT = Spaces.undertype(center_space)
    (; lat, z) = Fields.coordinate_field(center_space)
    f = @. (2 + sind(lat)) * z^2
    u = @. Geometry.UVWVector(f, 2 * f, z)
    zero_u = Geometry.UVWVector(FT(0), FT(0), FT(0))
    ∇f_bc = Operators.SetGradient(Geometry.WVector(FT(0)))
    ∇u_bc = Operators.SetGradient(Geometry.outer(Geometry.WVector(FT(0)), zero_u))
    ∇f = Operators.GradientC2F(bottom = ∇f_bc, top = ∇f_bc).(f)
    gradᵥ_u = Operators.GradientC2F(bottom = ∇u_bc, top = ∇u_bc)
    ∇u = @. Geometry.project((Geometry.UVWAxis(),), gradᵥ_u(u))
    return (mean_over_interior_faces(∇f), mean_over_interior_faces(∇u))
end

@testset "boundary-only column, Nv = 1 (device vs CPU) [$FT]" for FT in (
    Float32,
    Float64,
)
    spaces = single_level_column_spaces(FT, test_device)
    spaces_cpu = single_level_column_spaces(FT, cpu_device)

    # Face-to-center stencils need no boundary windows, so they support a
    # single-level column, where the boundary faces are the whole column.
    for (field, field_cpu) in zip(fd_f2c_results(spaces...), fd_f2c_results(spaces_cpu...))
        @test device_matches_cpu(field, field_cpu; rtol = 10 * eps(FT))
        @test all(isfinite, Array(parent(field)))
    end

    # Center-to-face stencils on a column whose interior window is empty: the
    # boundary windows overlap (boundary handling is dispatched per index, with
    # the left window taking precedence), so both faces are computed with their
    # boundary rows.
    for (field, field_cpu) in
        zip(fd_c2f_results(spaces...), fd_c2f_results(spaces_cpu...))
        @test device_matches_cpu(field, field_cpu; rtol = 10 * eps(FT))
        @test all(isfinite, Array(parent(field)))
    end

    # Pointwise advection operators, whose ghost handling clamps every index.
    # (The matrix-rewritten Upwind3rdOrderBiasedProductC2F is excluded on 1-
    # and 2-center columns: the CPU matrix multiply currently reads past the
    # column end when the two boundary windows overlap, which is a BoundsError
    # under --check-bounds=yes; see matrix_multiplication.jl.)
    for (field, field_cpu) in zip(
        fd_pointwise_advection_results(spaces...),
        fd_pointwise_advection_results(spaces_cpu...),
    )
        @test device_matches_cpu(field, field_cpu; rtol = 10 * eps(FT))
        @test all(isfinite, Array(parent(field)))
    end
end

@testset "smallest column with an interior, Nv = 2 (device vs CPU) [$FT]" for FT in (
    Float32,
    Float64,
)
    two_level_spaces(device) = begin
        context = ClimaComms.SingletonCommsContext(device)
        domain = Domains.IntervalDomain(
            Geometry.ZPoint(FT(0)),
            Geometry.ZPoint(FT(1));
            boundary_names = (:bottom, :top),
        )
        mesh = Meshes.IntervalMesh(domain; nelems = 2)
        topology = Topologies.IntervalTopology(context, mesh)
        center_space = Spaces.CenterFiniteDifferenceSpace(topology)
        (center_space, Spaces.FaceFiniteDifferenceSpace(center_space))
    end
    spaces = two_level_spaces(test_device)
    spaces_cpu = two_level_spaces(cpu_device)
    # As for Nv = 1, the pointwise advection operators are included and the
    # matrix-rewritten ones excluded (see the comment there).
    results = (
        fd_f2c_results(spaces...)...,
        fd_c2f_results(spaces...)...,
        fd_pointwise_advection_results(spaces...)...,
    )
    results_cpu = (
        fd_f2c_results(spaces_cpu...)...,
        fd_c2f_results(spaces_cpu...)...,
        fd_pointwise_advection_results(spaces_cpu...)...,
    )
    for (field, field_cpu) in zip(results, results_cpu)
        @test device_matches_cpu(field, field_cpu; rtol = 10 * eps(FT))
        @test all(isfinite, Array(parent(field)))
    end
end

@testset "vertically periodic column (device vs CPU) [$FT]" for FT in (
    Float32,
    Float64,
)
    # On a vertically periodic column, stencil indices wrap instead of
    # clamping (`mod1` in `Operators.level_index`), and boundary conditions are
    # ignored; nothing else in the GPU tier covers the periodic vertical topology.
    periodic_column_spaces(device) = begin
        context = ClimaComms.SingletonCommsContext(device)
        domain = Domains.IntervalDomain(
            Geometry.ZPoint(FT(0)),
            Geometry.ZPoint(FT(1));
            periodic = true,
        )
        mesh = Meshes.IntervalMesh(domain; nelems = 8)
        topology = Topologies.IntervalTopology(context, mesh)
        center_space = Spaces.CenterFiniteDifferenceSpace(topology)
        (center_space, Spaces.FaceFiniteDifferenceSpace(center_space))
    end
    periodic_results(center_space, face_space) = begin
        zc = Fields.coordinate_field(center_space).z
        zf = Fields.coordinate_field(face_space).z
        f = @. sinpi(2 * zc) + 2
        u = @. Geometry.WVector(cospi(2 * zf) + FT(0.5))
        (
            Operators.DivergenceF2C().(u),
            Operators.GradientC2F().(f),
            Operators.InterpolateC2F().(f),
            fd_advection_results(center_space, face_space)...,
        )
    end
    spaces = periodic_column_spaces(test_device)
    spaces_cpu = periodic_column_spaces(cpu_device)
    for (field, field_cpu) in zip(
        periodic_results(spaces...),
        periodic_results(spaces_cpu...),
    )
        @test device_matches_cpu(field, field_cpu; rtol = 10 * eps(FT))
        @test all(isfinite, Array(parent(field)))
    end
end

@testset "multi-column FD space (device vs CPU) [$FT]" for FT in (
    Float32,
    Float64,
)
    # MultiColumnFiniteDifferenceSpace is one of the finite difference space
    # families (`Operators.AllFiniteDifferenceSpace`); a GPU kernel must read
    # each leaf field at the thread's level, not misread the space as a level
    # field and read everything at level 1 -- the CPU references vary with z,
    # so that failure mode cannot match them.
    mc_spaces(device) = begin
        points = [
            Geometry.LatLongPoint(FT(10i - 40), FT(20i - 80)) for i in 1:7
        ]
        center_space = MultiColumnSpace(
            FT;
            points,
            z_elem = 8,
            z_min = FT(0),
            z_max = FT(1000),
            device,
            staggering = CellCenter(),
        )
        (center_space, Spaces.face_space(center_space))
    end
    spaces = mc_spaces(test_device)
    spaces_cpu = mc_spaces(cpu_device)
    results = (
        fd_f2c_results(spaces...)...,
        fd_c2f_results(spaces...)...,
        fd_advection_results(spaces...)...,
    )
    results_cpu = (
        fd_f2c_results(spaces_cpu...)...,
        fd_c2f_results(spaces_cpu...)...,
        fd_advection_results(spaces_cpu...)...,
    )
    for (field, field_cpu) in zip(results, results_cpu)
        @test device_matches_cpu(field, field_cpu; rtol = 10 * eps(FT))
        @test all(isfinite, Array(parent(field)))
    end
end

@testset "high-resolution column (device vs CPU) [$FT]" for FT in (
    Float32,
    Float64,
)
    # A column of 301 faces has more points than the threads of a GPU sub-block,
    # so each thread evaluates several of its points. This covers nested limiter
    # and operator matrix expressions on such columns.
    high_resolution_column_spaces(device) = begin
        context = ClimaComms.SingletonCommsContext(device)
        domain = Domains.IntervalDomain(
            Geometry.ZPoint(FT(0)),
            Geometry.ZPoint(FT(1));
            boundary_names = (:bottom, :top),
        )
        mesh = Meshes.IntervalMesh(domain; nelems = 300)
        topology = Topologies.IntervalTopology(context, mesh)
        center_space = Spaces.CenterFiniteDifferenceSpace(topology)
        (center_space, Spaces.FaceFiniteDifferenceSpace(center_space))
    end
    nested_results(center_space, face_space) = begin
        (; x, w) = fd_advection_inputs(center_space, face_space)
        ᶠρ = Fields.coordinate_field(face_space).z .+ 1
        up1 = Operators.UpwindBiasedProductC2F(
            bottom = Operators.Extrapolate(0),
            top = Operators.Extrapolate(0),
        )
        up3 = Operators.Upwind3rdOrderBiasedProductC2F(
            bottom = Operators.Extrapolate(1),
            top = Operators.Extrapolate(1),
        )
        div_sv = Operators.DivergenceF2C(
            bottom = Operators.SetValue(Geometry.Contravariant3Vector(FT(0))),
            top = Operators.SetValue(Geometry.Contravariant3Vector(FT(0))),
        )
        fctz = Operators.FCTZalesak()
        c3_zero = zero(Geometry.Covariant3Vector{FT})
        ᶜdiv_matrix = MatrixFields.operator_matrix(Operators.DivergenceF2C())
        ᶠgrad_matrix = MatrixFields.operator_matrix(
            Operators.GradientC2F(
                bottom = Operators.SetGradient(c3_zero),
                top = Operators.SetGradient(c3_zero),
            ),
        )
        ᶠupwind_matrix =
            MatrixFields.operator_matrix(Operators.UpwindBiasedProductC2F())
        (
            # flux-corrected advection, as in examples/hybrid/sphere/deformation_flow.jl
            (@. -div_sv(
                ᶠρ * up1(w, x) + fctz(
                    ᶠρ * (up3(w, x) - up1(w, x)),
                    tuple(x, x - div_sv(ᶠρ * up1(w, x)) / x),
                ),
            )),
            (@. ᶜdiv_matrix() * MatrixFields.DiagonalMatrixRow(ᶠρ) * ᶠgrad_matrix() * x +
                ᶜdiv_matrix() * (ᶠupwind_matrix(w) * x)),
        )
    end
    spaces = high_resolution_column_spaces(test_device)
    spaces_cpu = high_resolution_column_spaces(cpu_device)
    for (field, field_cpu) in
        zip(fd_advection_results(spaces...), fd_advection_results(spaces_cpu...))
        @test device_matches_cpu(field, field_cpu; rtol = 10 * eps(FT))
        @test all(isfinite, Array(parent(field)))
    end
    # The operator matrix product contains a second derivative, so a 1-ulp
    # change in x can change it by ~4000 eps at this resolution.
    for (field, field_cpu, rtol) in zip(
        nested_results(spaces...),
        nested_results(spaces_cpu...),
        (100 * eps(FT), 10_000 * eps(FT)),
    )
        @test device_matches_cpu(field, field_cpu; rtol)
        @test all(isfinite, Array(parent(field)))
    end
end

@testset "NamedTuple fluxes, vector boundary values (device vs CPU) [$FT]" for FT in (
    Float32,
    Float64,
)
    # The columns of the extruded space are short enough for a divergence to
    # keep its cached operand in registers (read with warp shuffles), and those
    # of the column space are too tall, so it is cached in shared memory.
    tuple_flux_spaces(device) = map(
        center_space -> (center_space, Spaces.face_space(center_space)),
        (
            ColumnSpace(
                FT;
                z_elem = 40,
                z_min = 0,
                z_max = 1,
                device,
                context = ClimaComms.SingletonCommsContext(device),
                staggering = CellCenter(),
            ),
            ExtrudedCubedSphereSpace(
                FT;
                z_elem = 10,
                z_min = 0,
                z_max = 1,
                radius = 10,
                h_elem = 2,
                n_quad_points = 3,
                device,
                context = ClimaComms.SingletonCommsContext(device),
                staggering = CellCenter(),
            ),
        ),
    )
    for (spaces, spaces_cpu) in
        zip(tuple_flux_spaces(test_device), tuple_flux_spaces(cpu_device))
        for (field, field_cpu) in zip(
            fd_tuple_flux_results(spaces...),
            fd_tuple_flux_results(spaces_cpu...),
        )
            @test device_matches_cpu(field, field_cpu; rtol = 10 * eps(FT))
            @test all(isfinite, Array(parent(field)))
        end
    end
end

@testset "levels of fields as boundary values (device vs CPU) [$FT]" for FT in (
    Float32,
    Float64,
)
    sphere_space(device) = ExtrudedCubedSphereSpace(
        FT;
        z_elem = 10,
        z_min = 0,
        z_max = 1,
        radius = 10,
        h_elem = 2,
        n_quad_points = 3,
        device,
        context = ClimaComms.SingletonCommsContext(device),
        staggering = CellCenter(),
    )
    results = fd_level_boundary_results(sphere_space(test_device))
    results_cpu = fd_level_boundary_results(sphere_space(cpu_device))
    for (field, field_cpu) in zip(results, results_cpu)
        @test device_matches_cpu(field, field_cpu; rtol = 10 * eps(FT))
        @test all(isfinite, Array(parent(field)))
    end
end
