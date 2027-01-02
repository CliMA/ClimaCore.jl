using ClimaComms
ClimaComms.@import_required_backends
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
using ClimaCore: slab
using ClimaCore.CommonSpaces
using Test

# 2D mesh setup
function rectangular_mesh_space(
    n1,
    n2,
    x1periodic,
    x2periodic;
    FT = Float32,
    x1min = 0.0,
    x1max = 1.0,
    x2min = 0.0,
    x2max = 1.0,
    Nij,
    device = ClimaComms.device(),
    comms_ctx = ClimaComms.SingletonCommsContext(device),
)
    domain = Domains.RectangleDomain(
        Domains.IntervalDomain(
            Geometry.XPoint{FT}(x1min),
            Geometry.XPoint{FT}(x1max);
            periodic = x1periodic,
            boundary_names =  boundary =
                x1periodic ? nothing : (:west, :east) ,
        ),
        Domains.IntervalDomain(
            Geometry.YPoint{FT}(x2min),
            Geometry.YPoint{FT}(x2max);
            periodic = x2periodic,
            boundary_names =  boundary =
                x2periodic ? nothing : (:south, :north) ,
        ),
    )
    mesh = Meshes.RectilinearMesh(domain, n1, n2)
    topology = Topologies.Topology2D(comms_ctx, mesh)
    quad = Quadratures.GLL{Nij}()
    return Spaces.SpectralElementSpace2D(topology, quad)
end

# 2D x 1D hybrid function space setup
function hvspace_3D(
    FT = Float32;
    xlim = (-2π, 2π),
    ylim = (-2π, 2π),
    zlim = (0, 4π),
    xelems = 4,
    yelems = 8,
    zelems = 16,
    Nij = 4,
    device = ClimaComms.device(),
    comms_ctx = ClimaComms.SingletonCommsContext(device),
)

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
    horztopology = Topologies.Topology2D(comms_ctx, horzmesh)

    zdomain = Domains.IntervalDomain(
        Geometry.ZPoint{FT}(zlim[1]),
        Geometry.ZPoint{FT}(zlim[2]);
        boundary_names = (:bottom, :top),
    )
    vertmesh = Meshes.IntervalMesh(zdomain, nelems = zelems)
    z_topology = Topologies.IntervalTopology(comms_ctx, vertmesh)

    vert_center_space = Spaces.CenterFiniteDifferenceSpace(z_topology)

    quad = Quadratures.GLL{Nij}()
    horzspace = Spaces.SpectralElementSpace2D(horztopology, quad)

    hv_center_space =
        Spaces.ExtrudedFiniteDifferenceSpace(horzspace, vert_center_space)
    hv_face_space = Spaces.FaceExtrudedFiniteDifferenceSpace(hv_center_space)
    return (horzspace, hv_center_space, hv_face_space)
end


@testset "compute_bounds" begin

    Nij = 4
    n1 = n2 = 5
    device = ClimaComms.device()
    comms_ctx = ClimaComms.SingletonCommsContext(device)

    for FT in (Float64, Float32)
        lim_tol = FT(5e-14)
        space = rectangular_mesh_space(
            n1,
            n2,
            false,
            false;
            FT = FT,
            x1min = 0.0,
            x1max = 2.0 * n1,
            x2min = 0.0,
            x2max = 3.0 * n2,
            Nij,
            comms_ctx,
        )

        # Initialize fields
        ρ = map(coord -> exp(-coord.y), Fields.coordinate_field(space))
        q = map(coord -> (; coord.x, coord.y), Fields.coordinate_field(space))
        ρq = ρ .* q

        limiter = Limiters.QuasiMonotoneLimiter(ρq)
        Limiters.compute_element_bounds!(limiter, ρq, ρ)

        S = map(Iterators.product(1:n1, 1:n2)) do (h1, h2)
            (h1, h2, slab(limiter.q_bounds, h1 + n1 * (h2 - 1)))
        end
        ClimaComms.allowscalar(device) do
            @test all(map(T -> T[3][1].x ≈ 2 * (T[1] - 1), S)) # q_min
            @test all(map(T -> T[3][1].y ≈ 3 * (T[2] - 1), S)) # q_min
            @test all(map(T -> T[3][2].x ≈ 2 * T[1], S)) # q_max
            @test all(map(T -> T[3][2].y ≈ 3 * T[2], S)) # q_max
        end

        Limiters.compute_neighbor_bounds_local!(limiter, ρ)
        SN = map(Iterators.product(1:n1, 1:n2)) do (h1, h2)
            (h1, h2, slab(limiter.q_bounds_nbr, h1 + n1 * (h2 - 1)))
        end
        ClimaComms.allowscalar(device) do
            @test all(map(T -> T[3][1].x ≈ 2 * max(T[1] - 2, 0), SN))  # q_min
            @test all(map(T -> T[3][1].y ≈ 3 * max(T[2] - 2, 0), SN))  # q_min
            @test all(map(T -> T[3][2].x ≈ 2 * min(T[1] + 1, n1), SN))  # q_max
            @test all(map(T -> T[3][2].y ≈ 3 * min(T[2] + 1, n2), SN))  # q_max
        end
    end
end

@testset "the bounds and the limiter in an x-z plane" begin
    for FT in (Float64, Float32), periodic_x in (false, true)
        # Three elements of width 1 in x, and two levels at z = 0 and z = 1
        space = SliceXZSpace(
            FT;
            x_elem = 3,
            x_min = 0,
            x_max = 3,
            periodic_x,
            n_quad_points = 4,
            z_elem = 2,
            z_min = -0.5,
            z_max = 1.5,
            staggering = CellCenter(),
        )
        (; x, z) = Fields.coordinate_field(space)
        ρ = ones(space)
        ρq = @. ρ * (x + 10 * z)
        limiter = Limiters.QuasiMonotoneLimiter(ρq)
        Limiters.compute_bounds!(limiter, ρq, ρ)
        bounds = Array(parent(limiter.q_bounds_nbr))
        q_min = bounds[:, 1:1, :, :, :]
        q_max = bounds[:, 2:2, :, :, :]
        # One row per level, and one column per element
        @test q_min[:, 1, 1, 1, :] == (periodic_x ? [0 0 0; 10 10 10] : [0 0 1; 10 10 11])
        @test q_max[:, 1, 1, 1, :] == (periodic_x ? [3 3 3; 13 13 13] : [2 3 3; 12 13 13])

        # The wave exceeds the bounds, and does not change the mean of an element.
        @. ρq += 4 * sin(2 * FT(π) * x)
        limited = copy(ρq)
        Limiters.apply_limiter!(limited, ρ, limiter)
        @test !all(q_min .<= Array(parent(ρq)) .<= q_max)
        @test all(q_min .<= Array(parent(limited)) .<= q_max)
        @test sum(limited) ≈ sum(ρq)
    end
end

@testset "elements of a plane converge if their mean is outside the bounds" begin
    # Only the limiter on a CPU reports elements that do not converge.
    device = ClimaComms.CPUSingleThreaded()
    for FT in (Float64, Float32)
        space = SliceXZSpace(
            FT;
            device,
            x_elem = 500,
            x_min = 0,
            x_max = 500,
            periodic_x = true,
            n_quad_points = 4,
            z_elem = 2,
            z_min = 0,
            z_max = 1,
            staggering = CellCenter(),
        )
        (; x, z) = Fields.coordinate_field(space)
        ρ = @. 2 + sin(5 * x + z)
        ρq_start = @. ρ * (4 + sin(7 * x))
        ρq = @. ρ * (1 + sin(7 * x))
        limiter = Limiters.QuasiMonotoneLimiter(ρq)
        Limiters.compute_bounds!(limiter, ρq_start, ρ)
        limited = copy(ρq)
        Limiters.apply_limiter!(limited, ρ, limiter; warn = false)
        @test sum(limited) ≈ sum(ρq)
        @test limiter.convergence_stats.n_times_unconverged == 0
    end
end

@testset "nodes and elements without positive density" begin
    device = ClimaComms.device()
    comms_ctx = ClimaComms.SingletonCommsContext(device)
    for FT in (Float64, Float32)
        # Three elements of width 1 in x. The density is zero in the last one,
        # and not positive in a part of the second one.
        space =
            rectangular_mesh_space(3, 1, false, false; FT, x1max = 3, Nij = 4, comms_ctx)
        (; x) = Fields.coordinate_field(space)
        ρ = @. ifelse(x < FT(1.5), one(x), ifelse(x < 2, -one(x), zero(x)))
        q = @. 1 + x
        ρq = @. ifelse(ρ > 0, q, 7 * one(x))
        limiter = Limiters.QuasiMonotoneLimiter(ρq)
        Limiters.compute_bounds!(limiter, ρq, ρ)
        element(field, h) = Array(parent(slab(Fields.field_values(field), h)))
        bounds(h) = Tuple(Array(parent(slab(limiter.q_bounds_nbr, h))))
        q_max = maximum(element(q, 2)[element(ρ, 2) .> 0])
        @test bounds(1) == (1, q_max)
        @test bounds(2) == (1, q_max)
        @test bounds(3) == (2, q_max)

        # The tracer moves to the nodes of positive density, if the element has any.
        Limiters.set_bounds!(limiter, 0, Inf)
        limited = copy(ρq)
        Limiters.apply_limiter!(limited, ρ, limiter; warn = false)
        @test sum(limited) ≈ sum(ρq)
        @test element(limited, 1) == element(ρq, 1)
        @test all(iszero, element(limited, 2)[element(ρ, 2) .<= 0])
        @test all(element(limited, 2)[element(ρ, 2) .> 0] .> 2)
        @test element(limited, 3) == element(ρq, 3)

        # A kernel on a GPU raises another error.
        if device isa ClimaComms.AbstractCPUDevice
            ρ_nan = @. ifelse(x < FT(0.1), FT(NaN), one(x))
            @test_throws "must not be NaN" Limiters.apply_limiter!(
                copy(ρq),
                ρ_nan,
                limiter,
            )
        end
    end
end

@testset "a negative density counts as zero" begin
    device = ClimaComms.device()
    comms_ctx = ClimaComms.SingletonCommsContext(device)
    for FT in (Float64, Float32)
        space = rectangular_mesh_space(3, 3, true, true; FT, Nij = 4, comms_ctx)
        (; x, y) = Fields.coordinate_field(space)
        # Each element has nodes of positive and of negative density.
        ρ = @. FT(0.3) + sin(7 * x + 5 * y)
        ρ_nonnegative = max.(ρ, 0)
        ρq = @. cos(11 * x) + 2 * y
        limiter = Limiters.QuasiMonotoneLimiter(ρq)
        function neighbor_bounds(density)
            Limiters.compute_bounds!(limiter, ρq, density)
            return Array(parent(limiter.q_bounds_nbr))
        end
        @test neighbor_bounds(ρ) == neighbor_bounds(ρ_nonnegative)
        for (q_min, q_max) in ((0.5, 2), (-Inf, -0.5))
            Limiters.set_bounds!(limiter, q_min, q_max)
            (limited, expected) = (copy(ρq), copy(ρq))
            Limiters.apply_limiter!(limited, ρ, limiter; warn = false)
            Limiters.apply_limiter!(expected, ρ_nonnegative, limiter; warn = false)
            @test limited == expected
            @test sum(limited) ≈ sum(ρq)
            @test all(iszero, Array(parent(limited))[Array(parent(ρ)) .<= 0])
        end
    end
end

@testset "a ratio that overflows" begin
    device = ClimaComms.device()
    comms_ctx = ClimaComms.SingletonCommsContext(device)
    FT = Float32
    space = rectangular_mesh_space(2, 1, false, false; FT, x1max = 2, Nij = 4, comms_ctx)
    (; x) = Fields.coordinate_field(space)
    ρ = fill(FT(1e-32), space)
    ρq = @. 1 + FT(1e8) * x
    limiter = Limiters.QuasiMonotoneLimiter(ρq)
    Limiters.set_bounds!(limiter, 0, Inf)
    limited = copy(ρq)
    Limiters.apply_limiter!(limited, ρ, limiter)
    @test limited == ρq
end

@testset "elements that do not converge, without statistics" begin
    # Only the limiter on a CPU reports elements that do not converge.
    device = ClimaComms.CPUSingleThreaded()
    space = rectangular_mesh_space(2, 2, false, false; Nij = 3, device)
    ρ = ones(Float32, space)
    ρq = 1 .+ Fields.coordinate_field(space).x
    convergence_stats = Limiters.NoConvergenceStats()
    # No element can reach a negative tolerance.
    limiter = Limiters.QuasiMonotoneLimiter(ρq; rtol = -1.0f0, convergence_stats)
    Limiters.compute_bounds!(limiter, ρq, ρ)
    @test_logs Limiters.apply_limiter!(ρq, ρ, limiter; warn = false)
    @test_logs (:warn, r"did not converge") Limiters.apply_limiter!(ρq, ρ, limiter)
end

@testset "set_bounds!" begin
    device = ClimaComms.device()
    comms_ctx = ClimaComms.SingletonCommsContext(device)
    for FT in (Float64, Float32)
        space = rectangular_mesh_space(3, 3, true, true; FT, Nij = 4, comms_ctx)
        coords = Fields.coordinate_field(space)
        ρ = @. 1 + coords.y / 2
        wave(x) = oftype(x, 0.3) + sin(6 * oftype(x, π) * x) # one period per element
        ρq = @. ρ * NamedTuple{(:a, :b)}(tuple(wave(coords.x), wave(coords.y)))
        limiter = Limiters.QuasiMonotoneLimiter(ρq)
        for (q_min, q_max) in ((0, Inf), (0, 1), (-Inf, 1))
            limited = copy(ρq)
            Limiters.set_bounds!(limiter, q_min, q_max)
            Limiters.apply_limiter!(limited, ρ, limiter; warn = false)
            for name in (:a, :b)
                (before, after) = getproperty.((ρq, limited), name)
                @test sum(after) ≈ sum(before)
                @test minimum(after) >= q_min
                @test maximum(@. after / ρ) <= q_max * (1 + 10 * eps(FT))
                @test maximum(@. abs(after - before)) > 0.01
            end
        end
        @test_throws ArgumentError Limiters.set_bounds!(limiter, 1, 0)
        Limiters.set_bounds!(limiter, -Inf, Inf)
        limited = copy(ρq)
        Limiters.apply_limiter!(limited, ρ, limiter)
        @test limited == ρq
        # The element mean of `a`, 0.3, is outside the bounds.
        Limiters.set_bounds!(limiter, 1, 2)
        Limiters.apply_limiter!(limited, ρ, limiter; warn = false)
        @test all(≈(FT(0.3)), Array(parent(@. limited.a / ρ)))
    end
end

@testset "apply_limit_slab!" begin
    for FT in (Float64, Float32)
        q = DataLayouts.VIJFH{Tuple{FT, FT}, 1, 5, 5, 1}(
            FT[i + f for v in 1:1, i in 1:5, j in 1:5, f in 1:2, h in 1:1],
        )
        ρ = DataLayouts.VIJFH{FT, 1, 5, 5, 1}(
            FT[j / 2 for v in 1:1, i in 1:5, j in 1:5, f in 1:1, h in 1:1],
        )
        ρq = ρ .* q
        WJ = DataLayouts.VIJFH{FT, 1, 5, 5, 1}(ones(FT, 1, 5, 5, 1, 1))
        q_min = (FT(3.2), FT(3.0))
        q_max = (FT(5.2), FT(5.0))
        q_bounds = DataLayouts.VIJFH{Tuple{FT, FT}, 1, 2, 1, 1}(
            zeros(FT, 1, 2, 1, 2, 1),
        )
        q_bounds[1] = q_min
        q_bounds[2] = q_max


        ρq_new = deepcopy(ρq)
        Limiters.apply_limit_slab!(ρq_new, ρ, WJ, q_bounds, eps(FT))

        q_new = ρq_new ./ ρ
        for j in 1:5, i in 1:5
            @test q_min[1] <= q_new[1, i, j, 1][1] <= q_max[1]
            @test q_min[2] <= q_new[1, i, j, 1][2] <= q_max[2]
        end
        @test sum(ρq_new.:1 .* WJ) ≈ sum(ρq.:1 .* WJ)
        @test sum(ρq_new.:2 .* WJ) ≈ sum(ρq.:2 .* WJ)
    end
end

@testset "Limiting a slab with no tracer mass" begin
    for FT in (Float64, Float32)
        ρq = DataLayouts.VIJFH{FT, 1, 4, 4, 1}(zeros(FT, 1, 4, 4, 1, 1))
        ρ = DataLayouts.VIJFH{FT, 1, 4, 4, 1}(ones(FT, 1, 4, 4, 1, 1))
        WJ = DataLayouts.VIJFH{FT, 1, 4, 4, 1}(ones(FT, 1, 4, 4, 1, 1))
        q_bounds = DataLayouts.VIJFH{FT, 1, 2, 1, 1}(zeros(FT, 1, 2, 1, 1, 1))
        @test Limiters.apply_limit_slab!(ρq, ρ, WJ, q_bounds, eps(FT)) ==
              (true, zero(FT), zero(FT))
        @test all(iszero, parent(ρq))
    end

    # A tracer that is zero everywhere converges, so the limiter records no
    # failure and does not warn.
    device = ClimaComms.device()
    comms_ctx = ClimaComms.SingletonCommsContext(device)
    space = rectangular_mesh_space(2, 2, false, false; Nij = 3, comms_ctx)
    ρ = ones(Float32, space)
    ρq = zeros(Float32, space)
    limiter = Limiters.QuasiMonotoneLimiter(ρq)
    Limiters.compute_bounds!(limiter, ρq, ρ)
    @test_logs Limiters.apply_limiter!(ρq, ρ, limiter)
    @test limiter.convergence_stats.n_times_unconverged == 0
    @test all(iszero, Array(parent(ρq)))
end

@testset "Optimization-based limiter on a 1×1 elem 2D domain space" begin

    Nij = 2
    device = ClimaComms.device()
    comms_ctx = ClimaComms.SingletonCommsContext(device)

    for FT in (Float32,)
        lim_tol = FT(5e-14)
        space =
            rectangular_mesh_space(1, 1, false, false; FT = FT, Nij, comms_ctx)

        # Initialize fields
        ρ = ones(FT, space)
        q = ones(FT, space)
        _q = Array(parent(q))
        _q[1, :, :, 1, 1] = [FT(-0.2) FT(0.00001); FT(1.1) FT(1)]
        copyto!(parent(q), _q)

        ρq = @. ρ .* q

        limiter = Limiters.QuasiMonotoneLimiter(ρq)
        initial_Q_mass = sum(ρq)

        # Initialize variables needed for limiters
        q_ref = ones(FT, space)
        _q_ref = Array(parent(q_ref))
        _q_ref[1, :, :, 1, 1] = [FT(0) FT(0.00001); FT(1) FT(1)]
        copyto!(parent(q_ref), _q_ref)
        ρq_ref = ρ .* q_ref

        Limiters.compute_bounds!(limiter, ρq_ref, ρ)
        Limiters.apply_limiter!(ρq, ρ, limiter)

        @test Array(parent(ρq))[1, :, :, 1, 1] ≈
              [FT(0.0) FT(0.0); FT(0.950005) FT(0.950005)] rtol = 10eps(FT)
        # Check mass conservation after application of limiter
        @test sum(ρq) ≈ initial_Q_mass rtol = 10eps(FT)
    end
end

@testset "Optimization-based limiter on a 3×3 elem 2D domain space" begin

    Nij = 5
    device = ClimaComms.device()
    comms_ctx = ClimaComms.SingletonCommsContext(device)

    for FT in (Float64, Float32)
        space =
            rectangular_mesh_space(3, 3, false, false; FT = FT, Nij, comms_ctx)

        x_scale = FT(1.2)
        y_scale = FT(1.5)

        # Initialize fields
        ρ = map(coord -> exp(-coord.y), Fields.coordinate_field(space))
        coords = Fields.coordinate_field(space)
        q₀(coords, x_scale, y_scale) =
            (x = x_scale * coords.x, y = y_scale * coords.y)
        q = @. q₀(coords, x_scale, y_scale)
        ρq = ρ .* q
        q_ref = map(
            coord -> (x = coord.x, y = coord.y),
            Fields.coordinate_field(space),
        )
        ρq_ref = ρ .* q_ref

        total_ρq = (; x = sum(ρq.x), y = sum(ρq.y))

        limiter = Limiters.QuasiMonotoneLimiter(ρq)

        Limiters.compute_bounds!(limiter, ρq_ref, ρ)
        Limiters.apply_limiter!(ρq, ρ, limiter)
        q = ρq ./ ρ

        @test sum(ρq.x) ≈ total_ρq.x
        @test sum(ρq.y) ≈ total_ρq.y
        @test maximum(Array(parent(ρq))) ≈ 1 rtol = eps(FT)
        @test minimum(Array(parent(ρq))) ≈ 0 rtol = eps(FT)
    end
end

@testset "Optimization-based limiter on a doubly-periodic 3x3×3 elem 2D x 1D hybrid domain space" begin

    Nij = 5
    n1 = n2 = 3
    n3 = 3
    device = ClimaComms.device()
    comms_ctx = ClimaComms.SingletonCommsContext(device)

    for FT in (Float64, Float32)
        horzspace, hv_center_space, hv_face_space = hvspace_3D(
            FT;
            xlim = (FT(0), FT(1)),
            ylim = (FT(0), FT(1)),
            zlim = (FT(0), FT(2)),
            Nij = Nij,
            xelems = n1,
            yelems = n2,
            zelems = n3,
            comms_ctx,
        )

        x_scale = FT(1.2)
        y_scale = FT(1.5)

        # Initialize fields
        ρ = map(
            coord -> exp(-coord.x - coord.z),
            Fields.coordinate_field(hv_center_space),
        )
        coords = Fields.coordinate_field(hv_center_space)
        q₀(coords, x_scale, y_scale) =
            (x = x_scale * coords.x, y = y_scale * coords.y)
        q = @. q₀(coords, x_scale, y_scale)
        ρq = ρ .* q
        q_ref = map(
            coord -> (x = coord.x, y = coord.y),
            Fields.coordinate_field(hv_center_space),
        )
        ρq_ref = ρ .* q_ref

        total_ρq = (; x = sum(ρq.x), y = sum(ρq.y))

        limiter = Limiters.QuasiMonotoneLimiter(ρq)

        Limiters.compute_bounds!(limiter, ρq_ref, ρ)
        Limiters.apply_limiter!(ρq, ρ, limiter)
        q = ρq ./ ρ

        @test sum(ρq.x) ≈ total_ρq.x
        @test sum(ρq.y) ≈ total_ρq.y
        @test maximum(Array(parent(ρq))) ≤ 1
        @test minimum(Array(parent(ρq))) ≥ 0
    end
end
