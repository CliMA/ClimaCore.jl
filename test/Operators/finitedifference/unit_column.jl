using Test
using StaticArrays, IntervalSets, LinearAlgebra
using ClimaCore
using ClimaComms
ClimaComms.@import_required_backends
import ClimaCore: slab, Domains, Meshes, Topologies, Spaces, Fields, Operators
import ClimaCore.Domains: Geometry
import ClimaCore.Operators: Stencil, SetValue, Extrapolate
import ClimaCore.Utilities: half, PlusHalf
@isdefined(TU) || include(
    joinpath(pkgdir(ClimaCore), "test", "TestUtilities", "TestUtilities.jl"),
);
import .TestUtilities as TU

device = ClimaComms.device()

@testset "Scalar Field FiniteDifferenceSpaces" begin
    for FT in (Float32, Float64)
        domain = Domains.IntervalDomain(
            Geometry.ZPoint{FT}(0.0),
            Geometry.ZPoint{FT}(pi);
            boundary_names = (:left, :right),
        )
        @test eltype(domain) === Geometry.ZPoint{FT}

        mesh = Meshes.IntervalMesh(domain; nelems = 16)
        topology = Topologies.IntervalTopology(
            ClimaComms.SingletonCommsContext(device),
            mesh,
        )
        center_space = Spaces.CenterFiniteDifferenceSpace(topology)
        face_space = Spaces.FaceFiniteDifferenceSpace(center_space)

        @test sum(ones(FT, center_space)) ≈ pi
        @test sum(ones(FT, face_space)) ≈ pi

        centers = getproperty(Fields.coordinate_field(center_space), :z)
        @test sum(sin.(centers)) ≈ FT(2.0) atol = 1e-2

        faces = getproperty(Fields.coordinate_field(face_space), :z)
        @test sum(sin.(faces)) ≈ FT(2.0) atol = 1e-2

        ∇ᶜ = Operators.GradientF2C()
        ∂sin = Geometry.WVector.(∇ᶜ.(sin.(faces)))
        @test ∂sin ≈ Geometry.WVector.(cos.(centers)) atol = 1e-2

        divᶜ = Operators.DivergenceF2C()
        ∂sin = divᶜ.(Geometry.WVector.(sin.(faces)))
        @test ∂sin ≈ cos.(centers) atol = 1e-2

        # Extrapolate replicates the divergence at the closest interior
        # center: D(v)[1] = D(v)[2] and D(v)[n] = D(v)[n-1].
        divᶜ_extrap = Operators.DivergenceF2C(
            left = Operators.Extrapolate(),
            right = Operators.Extrapolate(),
        )
        ∂sin_extrap = divᶜ_extrap.(Geometry.WVector.(sin.(faces)))
        ∂sin_arr = vec(Array(parent(∂sin)))
        ∂sin_extrap_arr = vec(Array(parent(∂sin_extrap)))
        @test ∂sin_extrap_arr[1] == ∂sin_arr[2]
        @test ∂sin_extrap_arr[end] == ∂sin_arr[end - 1]
        @test ∂sin_extrap_arr[2:(end - 1)] == ∂sin_arr[2:(end - 1)]

        # Center -> Face operator
        # first order convergence at boundaries

        ∇ᶠ = Operators.GradientC2F(
            left = Operators.SetGradient(Geometry.WVector(FT(0))),
            right = Operators.SetGradient(Geometry.WVector(FT(0))),
        )
        ∂cos = Geometry.WVector.(∇ᶠ.(cos.(centers)))
        @test ∂cos ≈ Geometry.WVector.(.-sin.(faces)) atol = 1e-2

        # The gradient of the coordinate field is exactly 1 at the interior
        # faces, and SetGradient prescribes it exactly at the boundary faces,
        # so the whole result is exact (up to roundoff).
        ∇ᶠ_exact = Operators.GradientC2F(
            left = Operators.SetGradient(Geometry.WVector(FT(1))),
            right = Operators.SetGradient(Geometry.WVector(FT(1))),
        )
        ∂z = Geometry.WVector.(∇ᶠ_exact.(centers))
        @test ∂z ≈ Geometry.WVector.(ones(FT, face_space)) rtol = 10 * eps(FT)

        # Test that broadcasting into incorrect field space throws an error
        empty_centers = zeros(FT, center_space)
        @test_throws Exception empty_centers .= ∇ᶠ.(cos.(centers))
    end
end


@testset "Scalar Field FiniteDifferenceSpaces - periodic" begin
    for FT in (Float32, Float64)
        domain = Domains.IntervalDomain(
            Geometry.ZPoint{FT}(0.0),
            Geometry.ZPoint{FT}(2pi);
            periodic = true,
        )
        @test eltype(domain) === Geometry.ZPoint{FT}

        mesh = Meshes.IntervalMesh(domain; nelems = 16)
        topology = Topologies.IntervalTopology(
            ClimaComms.ClimaComms.SingletonCommsContext(),
            mesh,
        )

        center_space = Spaces.CenterFiniteDifferenceSpace(topology)
        face_space = Spaces.FaceFiniteDifferenceSpace(center_space)

        @test sum(ones(FT, center_space)) ≈ 2pi
        @test sum(ones(FT, face_space)) ≈ 2pi

        sinz_c = sin.(Fields.coordinate_field(center_space).z)
        cosz_c = cos.(Fields.coordinate_field(center_space).z)
        @test sum(sinz_c) ≈ FT(0.0) atol = 1e-2

        sinz_f = sin.(Fields.coordinate_field(face_space).z)
        cosz_f = cos.(Fields.coordinate_field(face_space).z)
        @test sum(sinz_f) ≈ FT(0.0) atol = 1e-2

        ∇ᶜ = Operators.GradientF2C()
        ∂sin = Geometry.WVector.(∇ᶜ.(sinz_f))
        @test ∂sin ≈ Geometry.WVector.(cosz_c) atol = 1e-2

        divᶜ = Operators.DivergenceF2C()
        ∂sin = divᶜ.(Geometry.WVector.(sinz_f))
        @test ∂sin ≈ cosz_c atol = 1e-2

        ∇ᶠ = Operators.GradientC2F()
        ∂cos = Geometry.WVector.(∇ᶠ.(cosz_c))
        @test ∂cos ≈ Geometry.WVector.(.-sinz_f) atol = 1e-2
    end
end

@testset "Test composed stencils" begin
    are_boundschecks_forced = Base.JLOptions().check_bounds == 1
    device = ClimaComms.device()
    for FT in (Float32, Float64)
        domain = Domains.IntervalDomain(
            Geometry.ZPoint{FT}(0.0),
            Geometry.ZPoint{FT}(pi);
            boundary_names = (:left, :right),
        )
        @test eltype(domain) === Geometry.ZPoint{FT}

        mesh = Meshes.IntervalMesh(domain; nelems = 16)

        center_space = Spaces.CenterFiniteDifferenceSpace(device, mesh)
        face_space = Spaces.FaceFiniteDifferenceSpace(center_space)

        centers = getproperty(Fields.coordinate_field(center_space), :z)
        w = ones(FT, face_space)
        θ = sin.(centers)

        # 1) we set boundaries on the 2nd operator
        I = Operators.InterpolateC2F()
        ∂ = Operators.GradientF2C(
            left = Operators.SetValue(FT(0)),
            right = Operators.SetValue(FT(0)),
        )

        ∂sin = Geometry.WVector.(∂.(w .* I.(θ)))
        @test ∂sin ≈ Geometry.WVector.(cos.(centers)) atol = 1e-2

        # Extrapolate is not accepted by GradientF2C
        @test_throws AssertionError Operators.GradientF2C(
            left = Operators.Extrapolate(),
            right = Operators.Extrapolate(),
        )

        # SetGradient prescribes the gradient at the boundary centers
        ∂ = Operators.GradientF2C(
            left = Operators.SetGradient(Geometry.Covariant3Vector(FT(0))),
            right = Operators.SetGradient(Geometry.Covariant3Vector(FT(0))),
        )
        ∂sin = Geometry.WVector.(∂.(w .* I.(θ)))
        ∂sin_arr = vec(Array(parent(∂sin)))
        @test ∂sin_arr[1] == 0
        @test ∂sin_arr[end] == 0
        @test maximum(
            abs.(
                ∂sin_arr[2:(end - 1)] .-
                cos.(vec(Array(parent(centers))))[2:(end - 1)],
            ),
        ) ≤ 1e-2

        # 2) we set boundaries on the 1st operator
        I = Operators.InterpolateC2F(
            left = Operators.SetValue(FT(0)),
            right = Operators.SetValue(FT(0)),
        )
        ∂ = Operators.GradientF2C()

        ∂sin = Geometry.WVector.(∂.(w .* I.(θ)))
        @test ∂sin ≈ Geometry.WVector.(cos.(centers)) atol = 1e-2

        # 3) we set boundaries on both: 2nd should take precedence. The NaN
        # boundary values prove that the inner boundary values do not enter
        # the result at all (any leak, even through a zero coefficient, would
        # poison it).
        I = Operators.InterpolateC2F(
            left = Operators.SetValue(FT(NaN)),
            right = Operators.SetValue(FT(NaN)),
        )
        ∂ = Operators.GradientF2C(
            left = Operators.SetValue(FT(0)),
            right = Operators.SetValue(FT(0)),
        )

        ∂sin = Geometry.WVector.(∂.(w .* I.(θ)))
        @test ∂sin ≈ Geometry.WVector.(cos.(centers)) atol = 1e-2

        # Test that broadcasting into incorrect field space throws an error
        empty_faces = zeros(FT, face_space)
        @test_throws Exception empty_faces .= ∂.(w .* I.(θ))
    end
end

@testset "Composite Field FiniteDifferenceSpaces" begin
    device = ClimaComms.device()
    for FT in (Float32, Float64)
        domain = Domains.IntervalDomain(
            Geometry.ZPoint{FT}(0.0),
            Geometry.ZPoint{FT}(pi);
            boundary_names = (:left, :right),
        )

        @test eltype(domain) === Geometry.ZPoint{FT}
        mesh = Meshes.IntervalMesh(domain; nelems = 16)

        center_space = Spaces.CenterFiniteDifferenceSpace(device, mesh)
        face_space = Spaces.FaceFiniteDifferenceSpace(center_space)

        FieldType = NamedTuple{(:a, :b), Tuple{FT, FT}}

        center_sum = sum(ones(FieldType, center_space))
        @test center_sum isa FieldType
        @test center_sum.a ≈ FT(pi)
        @test center_sum.b ≈ FT(pi)

        face_sum = sum(ones(FieldType, face_space))
        @test face_sum isa FieldType
        @test face_sum.a ≈ FT(pi)
        @test face_sum.b ≈ FT(pi)
    end
end

@testset "Biased interpolation [$FT]" for FT in (Float32, Float64)
    n_elems = 10
    device = ClimaComms.device()

    domain = Domains.IntervalDomain(
        Geometry.ZPoint{FT}(0.0),
        Geometry.ZPoint{FT}(pi);
        boundary_names = (:bottom, :top),
    )
    mesh = Meshes.IntervalMesh(domain; nelems = n_elems)

    cs = Spaces.CenterFiniteDifferenceSpace(device, mesh)
    fs = Spaces.FaceFiniteDifferenceSpace(cs)

    zc = getproperty(Fields.coordinate_field(cs), :z)
    zf = getproperty(Fields.coordinate_field(fs), :z)

    field_vars() = (; y = FT(0))

    cfield = fill(field_vars(), cs)
    ffield = fill(field_vars(), fs)

    cy = cfield.y
    fy = ffield.y

    cyp = parent(cy)
    fyp = parent(fy)

    # C2F biased operators
    LBC2F = Operators.BottomBiasedC2F(; bottom = Operators.SetValue(FT(10)))
    @. cy = cos(zc)
    @. fy = LBC2F(cy)
    fy_ref = ClimaComms.allowscalar(device) do
        [FT(10), [cyp[i] for i in eachindex(cyp)]...]
    end
    @test all(fy_ref .== parent(ClimaCore.to_cpu(fy)))

    RBC2F = Operators.TopBiasedC2F(; top = Operators.SetValue(FT(10)))
    @. cy = cos(zc)
    @. fy = RBC2F(cy)
    fy_ref = ClimaComms.allowscalar(device) do
        [[cyp[i] for i in eachindex(cyp)]..., FT(10)]
    end
    @test all(fy_ref .== parent(ClimaCore.to_cpu(fy)))

    # F2C biased operators
    LBF2C = Operators.BottomBiasedF2C(; bottom = Operators.SetValue(FT(10)))
    @. cy = cos(zc)
    @. cy = LBF2C(fy)
    cy_ref = ClimaComms.allowscalar(device) do
        [i == 1 ? FT(10) : fyp[i] for i in 1:length(cyp)]
    end
    @test all(cy_ref .== parent(ClimaCore.to_cpu(cy)))

    RBF2C = Operators.TopBiasedF2C(; top = Operators.SetValue(FT(10)))
    @. cy = cos(zc)
    @. cy = RBF2C(fy)
    cy_ref = ClimaComms.allowscalar(device) do
        [i == length(cyp) ? FT(10) : fyp[i + 1] for i in 1:length(cyp)]
    end
    @test all(cy_ref .== parent(ClimaCore.to_cpu(cy)))
end

# https://github.com/CliMA/ClimaCore.jl/issues/994
@testset "Spatially varying BC with Grad [$FT]" for FT in (Float32, Float64)
    zmin = FT(1.0)
    zmax = FT(2.0)
    xlim = FT.((0.0, 10.0))
    ylim = FT.((0.0, 1.0))
    zlim = FT.((zmin, zmax))
    nelements = (1, 1, 5)
    npolynomial = 3
    domain_x = Domains.IntervalDomain(
        Geometry.XPoint(xlim[1]),
        Geometry.XPoint(xlim[2]);
        periodic = true,
    )
    domain_y = Domains.IntervalDomain(
        Geometry.YPoint(ylim[1]),
        Geometry.YPoint(ylim[2]);
        periodic = true,
    )
    plane = Domains.RectangleDomain(domain_x, domain_y)
    context = ClimaComms.context()
    mesh = Meshes.RectilinearMesh(plane, nelements[1], nelements[2])
    grid_topology = Topologies.Topology2D(context, mesh)
    quad = ClimaCore.Quadratures.GLL{npolynomial + 1}()
    horzspace = Spaces.SpectralElementSpace2D(grid_topology, quad)

    vertdomain = Domains.IntervalDomain(
        Geometry.ZPoint(zlim[1]),
        Geometry.ZPoint(zlim[2]);
        boundary_names = (:bottom, :top),
    )
    vertmesh = Meshes.IntervalMesh(vertdomain, nelems = nelements[3])
    vert_center_space =
        Spaces.CenterFiniteDifferenceSpace(ClimaComms.device(context), vertmesh)

    hv_center_space =
        Spaces.ExtrudedFiniteDifferenceSpace(horzspace, vert_center_space)

    surface_field = Fields.zeros(horzspace)

    ψ = Fields.ones(hv_center_space)
    value = surface_field # same type/instance of underlying space as horizontal space of \psi

    gradc2f_no_bc = Operators.GradientC2F()
    divf2c = Operators.DivergenceF2C(
        top = Operators.SetValue(Geometry.WVector.(value)),
        bottom = Operators.SetValue(Geometry.WVector(FT(0.0))),
    )
    @. divf2c(gradc2f_no_bc(ψ)) # runs

    # A boundary condition whose value is a Field on the horizontal space,
    # rather than a constant.
    gradc2f = Operators.GradientC2F(;
        top = Operators.SetGradient(Geometry.WVector.(value)),
        bottom = Operators.SetGradient(Geometry.WVector(FT(0.0))),
    )
    ∇ψ = gradc2f.(ψ)
    @test all(isfinite, parent(ClimaCore.to_cpu(∇ψ)))
end

# There are no center-to-center or face-to-face advection or flux-correction
# operators. These tests pin the recommended way of writing each of those in
# terms of the operators that do exist, and the `SetValue` stencils of
# `GradientC2F`, `DivergenceC2F`, `CurlC2F` and `UpwindBiasedProductC2F` (with
# their equivalent expressions and Dirichlet helpers), against the stencils they
# reproduce, on a stretched mesh (so that a dropped metric term would show up).
@testset "Boundary values and advection built from the primitive operators" begin
    FT = Float64
    n = 8
    domain = Domains.IntervalDomain(
        Geometry.ZPoint{FT}(0.0),
        Geometry.ZPoint{FT}(1.0);
        boundary_names = (:bottom, :top),
    )
    mesh = Meshes.IntervalMesh(
        domain,
        Meshes.ExponentialStretching(FT(0.3));
        nelems = n,
    )
    cs = Spaces.CenterFiniteDifferenceSpace(device, mesh)
    fs = Spaces.face_space(cs)

    ᶜlg = Fields.local_geometry_field(cs)
    ᶠlg = Fields.local_geometry_field(fs)
    θᶜ = sin.(3 .* Fields.coordinate_field(cs).z)
    θᶠ = sin.(3 .* Fields.coordinate_field(fs).z)
    wᶜ = Geometry.WVector.(1 .+ sin.(Fields.coordinate_field(cs).z))
    wᶠ = Geometry.WVector.(1 .+ sin.(Fields.coordinate_field(fs).z))

    # the reference values below are built with scalar indexing, so the data
    # they are built from has to be moved to the CPU first
    cpu_parent(field) = Array(parent(field))

    # the quantities the reference stencils below are written in terms of
    tᶜ = cpu_parent(θᶜ)[:]
    tᶠ = cpu_parent(θᶠ)[:]
    w³ᶜ = cpu_parent(Geometry.contravariant3.(wᶜ, ᶜlg))[:]
    w³ᶠ = cpu_parent(Geometry.contravariant3.(wᶠ, ᶠlg))[:]
    Jᶜ = cpu_parent(ᶜlg.J)[:]
    Jᶠ = cpu_parent(ᶠlg.J)[:]
    θ₀ = FT(0.5) # boundary value
    interpf2c = Operators.InterpolateF2C()

    θ_bot = Fields.level(θᶜ, 1)
    θ_top = Fields.level(θᶜ, n)

    @testset "GradientC2F with a prescribed boundary value" begin
        # G(x)[1/2] = 2 (x[1] - x₀), G(x)[n+1/2] = 2 (x₀ - x[n])
        ref = [
            i == 1 ? 2 * (tᶜ[1] - θ₀) :
            i == n + 1 ? 2 * (θ₀ - tᶜ[n]) : tᶜ[i] - tᶜ[i - 1] for i in 1:(n + 1)
        ]
        gradc2f = Operators.GradientC2F(
            bottom = Operators.SetGradient(
                Geometry.Covariant3Vector.(2 .* (θ_bot .- θ₀)),
            ),
            top = Operators.SetGradient(
                Geometry.Covariant3Vector.(2 .* (θ₀ .- θ_top)),
            ),
        )
        @test cpu_parent(gradc2f.(θᶜ))[:] ≈ ref

        # the helper that builds the same expression, with scalar and
        # Field-valued boundary values
        helped = Operators.gradient_c2f_dirichlet(θᶜ; bottom = θ₀, top = θ₀)
        @test cpu_parent(helped)[:] ≈ ref
        # the SetValue stencil that the helper applies
        setvalue_op = Operators.GradientC2F(
            bottom = Operators.SetValue(θ₀),
            top = Operators.SetValue(θ₀),
        )
        @test setvalue_op isa Operators.GradientC2F
        @test cpu_parent(setvalue_op.(θᶜ))[:] ≈ ref
        θ₀_bot = @. 0 * θ_bot + θ₀
        helped = Operators.gradient_c2f_dirichlet(θᶜ; bottom = θ₀_bot, top = θ₀)
        @test cpu_parent(helped)[:] ≈ ref
        # a lazy boundary value or a full-field boundary value is read at the
        # level adjacent to the boundary
        helped = Operators.gradient_c2f_dirichlet(
            θᶜ;
            bottom = Base.Broadcast.broadcasted(θ -> 0 * θ + θ₀, θᶜ),
            top = 0 .* θᶠ .+ θ₀,
        )
        @test cpu_parent(helped)[:] ≈ ref
        # lazy operator arguments are passed through unmaterialized
        @test cpu_parent(@. setvalue_op(θᶜ + 0))[:] ≈ ref
        # an explicit boundary condition is passed through unchanged
        helped = Operators.gradient_c2f_dirichlet(
            θᶜ;
            bottom = θ₀,
            top = Operators.SetGradient(
                Geometry.Covariant3Vector.(2 .* (θ₀ .- θ_top)),
            ),
        )
        @test cpu_parent(helped)[:] ≈ ref
        @test_throws ErrorException Operators.gradient_c2f_dirichlet(
            θᶜ;
            bottom = θ₀,
            outer_space = θ₀,
        )
    end

    @testset "DivergenceC2F with a zero boundary value" begin
        # D(v)[1/2] = (Jv³[1] - 0) 2 / J[1/2]
        ref = [
            i == 1 ? (Jᶜ[1] * w³ᶜ[1]) * 2 / Jᶠ[1] :
            i == n + 1 ? -(Jᶜ[n] * w³ᶜ[n]) * 2 / Jᶠ[n + 1] :
            (Jᶜ[i] * w³ᶜ[i] - Jᶜ[i - 1] * w³ᶜ[i - 1]) / Jᶠ[i] for i in 1:(n + 1)
        ]
        # `BottomBiasedF2C(x)[i] = x[i-half]`, so its first level is the bottom
        # face; `TopBiasedF2C(x)[i] = x[i+half]`, so its last level is the top.
        # These are applied to `J` rather than to the local geometry itself, so
        # that the stencil only ever operates on scalars.
        J_bot_face = Fields.level(Operators.BottomBiasedF2C().(ᶠlg.J), 1)
        J_top_face = Fields.level(Operators.TopBiasedF2C().(ᶠlg.J), n)
        set_bcs = Operators.SetBoundaryOperator(
            bottom = Operators.SetValue(
                Geometry.Jcontravariant3.(
                    Fields.level(wᶜ, 1),
                    Fields.level(ᶜlg, 1),
                ) .* (2 .* inv.(J_bot_face)),
            ),
            top = Operators.SetValue(
                Geometry.Jcontravariant3.(
                    Fields.level(wᶜ, n),
                    Fields.level(ᶜlg, n),
                ) .* (-2 .* inv.(J_top_face)),
            ),
        )
        divc2f = Operators.DivergenceC2F()
        @test cpu_parent(@. set_bcs(divc2f(wᶜ)))[:] ≈ ref

        # the helper that builds the same expression
        w₀ = Geometry.WVector(zero(FT))
        helped = Operators.divergence_c2f_dirichlet(wᶜ; bottom = w₀, top = w₀)
        @test cpu_parent(helped)[:] ≈ ref
    end

    @testset "DivergenceC2F with a nonzero boundary value" begin
        # D(v)[1/2] = (Jv³[1] - Jv³₀) 2 / J[1/2], with Jv³₀ computed from the
        # prescribed boundary value and the boundary face's local geometry
        w₀ = Geometry.WVector(FT(0.3))
        w³₀ᶠ = cpu_parent(Geometry.contravariant3.(Ref(w₀), ᶠlg))[:]
        ref = [
            i == 1 ? (Jᶜ[1] * w³ᶜ[1] - Jᶠ[1] * w³₀ᶠ[1]) * 2 / Jᶠ[1] :
            i == n + 1 ?
            (Jᶠ[n + 1] * w³₀ᶠ[n + 1] - Jᶜ[n] * w³ᶜ[n]) * 2 / Jᶠ[n + 1] :
            (Jᶜ[i] * w³ᶜ[i] - Jᶜ[i - 1] * w³ᶜ[i - 1]) / Jᶠ[i] for i in 1:(n + 1)
        ]
        helped = Operators.divergence_c2f_dirichlet(wᶜ; bottom = w₀, top = w₀)
        @test cpu_parent(helped)[:] ≈ ref
        # the SetValue stencil that the helper applies
        setvalue_op = Operators.DivergenceC2F(
            bottom = Operators.SetValue(w₀),
            top = Operators.SetValue(w₀),
        )
        @test cpu_parent(setvalue_op.(wᶜ))[:] ≈ ref
        # an explicit boundary condition is passed through unchanged, imposed
        # on the result with a SetBoundaryOperator
        helped = Operators.divergence_c2f_dirichlet(
            wᶜ;
            bottom = w₀,
            top = Operators.SetDivergence(zero(FT)),
        )
        @test cpu_parent(helped)[:] ≈ [ref[1:n]..., zero(FT)]
        # boundary values may also be Fields or lazy broadcasts over a whole
        # space; only the level adjacent to the boundary is read
        w₀ᶠ = map(_ -> w₀, ᶠlg)
        helped =
            Operators.divergence_c2f_dirichlet(wᶜ; bottom = w₀ᶠ, top = w₀ᶠ)
        @test cpu_parent(helped)[:] ≈ ref
        w₀lazy = Base.Broadcast.broadcasted(w -> 0 * w + w₀, wᶜ)
        helped = Operators.divergence_c2f_dirichlet(
            wᶜ;
            bottom = w₀lazy,
            top = w₀lazy,
        )
        @test cpu_parent(helped)[:] ≈ ref
    end

    @testset "CurlC2F with a prescribed boundary value" begin
        # C(u)[1/2]¹ = -(u₂[1] - u₂₀) 2 / J[1/2],
        # C(u)[1/2]² = (u₁[1] - u₁₀) 2 / J[1/2]
        zᶜ = Fields.coordinate_field(cs).z
        uᶜ = @. Geometry.Covariant12Vector(sin(zᶜ), cos(zᶜ))
        u₁₀, u₂₀ = FT(0.7), FT(-0.3)
        u₀ = Geometry.Covariant12Vector(u₁₀, u₂₀)
        u₁c = cpu_parent(uᶜ.components.data.:1)[:]
        u₂c = cpu_parent(uᶜ.components.data.:2)[:]
        ref₁ = [
            i == 1 ? -(u₂c[1] - u₂₀) * 2 / Jᶠ[1] :
            i == n + 1 ? -(u₂₀ - u₂c[n]) * 2 / Jᶠ[n + 1] :
            -(u₂c[i] - u₂c[i - 1]) / Jᶠ[i] for i in 1:(n + 1)
        ]
        ref₂ = [
            i == 1 ? (u₁c[1] - u₁₀) * 2 / Jᶠ[1] :
            i == n + 1 ? (u₁₀ - u₁c[n]) * 2 / Jᶠ[n + 1] :
            (u₁c[i] - u₁c[i - 1]) / Jᶠ[i] for i in 1:(n + 1)
        ]
        helped = Operators.curl_c2f_dirichlet(uᶜ; bottom = u₀, top = u₀)
        @test cpu_parent(helped.components.data.:1)[:] ≈ ref₁
        @test cpu_parent(helped.components.data.:2)[:] ≈ ref₂
        # the SetValue stencil that the helper applies
        setvalue_curl = Operators.CurlC2F(
            bottom = Operators.SetValue(u₀),
            top = Operators.SetValue(u₀),
        ).(
            uᶜ,
        )
        @test cpu_parent(setvalue_curl.components.data.:1)[:] ≈ ref₁
        @test cpu_parent(setvalue_curl.components.data.:2)[:] ≈ ref₂
        # an explicit boundary condition is passed through unchanged
        helped = Operators.curl_c2f_dirichlet(
            uᶜ;
            bottom = u₀,
            top = Operators.SetCurl(
                Geometry.Contravariant12Vector(zero(FT), zero(FT)),
            ),
        )
        @test cpu_parent(helped.components.data.:1)[:] ≈
              [ref₁[1:n]..., zero(FT)]
        @test cpu_parent(helped.components.data.:2)[:] ≈
              [ref₂[1:n]..., zero(FT)]
    end

    @testset "CurlC2F element type" begin
        # The vertical curl only has horizontal components, so a lazy curl
        # has the same element type as its result
        zᶜ = Fields.coordinate_field(cs).z
        uᶜ = @. Geometry.Covariant12Vector(zᶜ, 1)
        zero_curl = Operators.SetCurl(Geometry.Contravariant12Vector(FT(0), FT(0)))
        curl = Operators.CurlC2F(; bottom = zero_curl, top = zero_curl)
        lazy_curl = Base.Broadcast.broadcasted(curl, uᶜ)
        @test eltype(lazy_curl) == Geometry.Contravariant12Vector{FT}
        @test eltype(Base.materialize(lazy_curl)) == Geometry.Contravariant12Vector{FT}
        # Horizontal curls keep the full vector type
        @test Geometry.curl_result_type(Val((1, 2)), eltype(uᶜ)) ==
              Geometry.Contravariant123Vector{FT}
    end

    @testset "UpwindBiasedProductC2F with a prescribed boundary value" begin
        upwind_biased_product(v, a⁻, a⁺) = ((v + abs(v)) * a⁻ + (v - abs(v)) * a⁺) / 2
        # U(v,x)[1/2] uses x₀ on the outside of the boundary
        ref = [
            i == 1 ?
            upwind_biased_product(w³ᶠ[1], θ₀, tᶜ[1]) :
            i == n + 1 ?
            upwind_biased_product(w³ᶠ[n + 1], tᶜ[n], θ₀) :
            upwind_biased_product(w³ᶠ[i], tᶜ[i - 1], tᶜ[i])
            for i in 1:(n + 1)
        ]
        v_bot = w³ᶠ[1]
        v_top = w³ᶠ[n + 1]
        set_bcs = Operators.SetBoundaryOperator(
            bottom = Operators.SetValue(
                Geometry.Contravariant3Vector(
                    upwind_biased_product(v_bot, θ₀, tᶜ[1]),
                ),
            ),
            top = Operators.SetValue(
                Geometry.Contravariant3Vector(
                    upwind_biased_product(v_top, tᶜ[n], θ₀),
                ),
            ),
        )
        upwind = Operators.UpwindBiasedProductC2F()
        @test cpu_parent(@. set_bcs(upwind(wᶠ, θᶜ)))[:] ≈ ref

        # the helper that builds the same expression
        helped = Operators.upwind_biased_product_c2f_dirichlet(
            wᶠ,
            θᶜ;
            bottom = θ₀,
            top = θ₀,
        )
        @test cpu_parent(helped)[:] ≈ ref
        # the SetValue stencil that the helper applies
        setvalue_op = Operators.UpwindBiasedProductC2F(
            bottom = Operators.SetValue(θ₀),
            top = Operators.SetValue(θ₀),
        )
        @test cpu_parent(setvalue_op.(wᶠ, θᶜ))[:] ≈ ref
        # with a lazy operator velocity, which the boundary faces read as well
        interpc2f = Operators.InterpolateC2F(
            bottom = Operators.Extrapolate(),
            top = Operators.Extrapolate(),
        )
        lazy_wᶠ = Base.Broadcast.broadcasted(interpc2f, wᶜ)
        @test cpu_parent(setvalue_op.(lazy_wᶠ, θᶜ)) ≈
              cpu_parent(setvalue_op.(Base.materialize(lazy_wᶠ), θᶜ))
        # any Extrapolate (the default) at the other boundary uses the closest
        # center value on the outside
        bottom_op = Operators.UpwindBiasedProductC2F(bottom = Operators.SetValue(θ₀))
        extrapolated = upwind_biased_product(w³ᶠ[n + 1], tᶜ[n], tᶜ[n])
        @test cpu_parent(bottom_op.(wᶠ, θᶜ))[:] ≈ [ref[1:n]..., extrapolated]
        bottom_op2 = Operators.UpwindBiasedProductC2F(
            bottom = Operators.SetValue(θ₀),
            top = Operators.Extrapolate(2),
        )
        @test cpu_parent(bottom_op2.(wᶠ, θᶜ)) == cpu_parent(bottom_op.(wᶠ, θᶜ))
        # an explicit boundary condition is passed through unchanged, imposed
        # on the result with a SetBoundaryOperator
        helped = Operators.upwind_biased_product_c2f_dirichlet(
            wᶠ,
            θᶜ;
            bottom = θ₀,
            top = Operators.SetValue(
                Geometry.Contravariant3Vector(zero(FT)),
            ),
        )
        @test cpu_parent(helped)[:] ≈ [ref[1:n]..., zero(FT)]
    end

    @testset "DirichletOperator, kept for backward compatibility" begin
        w₀ = Geometry.WVector(FT(0.3))
        zᶜ = Fields.coordinate_field(cs).z
        uᶜ = @. Geometry.Covariant12Vector(sin(zᶜ), cos(zᶜ))
        u₀ = Geometry.Covariant12Vector(FT(0.1), FT(0.2))
        for (Op, helper, args, x₀) in (
            (Operators.GradientC2F, Operators.gradient_c2f_dirichlet, (θᶜ,), θ₀),
            (Operators.DivergenceC2F, Operators.divergence_c2f_dirichlet, (wᶜ,), w₀),
            (Operators.CurlC2F, Operators.curl_c2f_dirichlet, (uᶜ,), u₀),
            (
                Operators.UpwindBiasedProductC2F,
                Operators.upwind_biased_product_c2f_dirichlet,
                (wᶠ, θᶜ),
                θ₀,
            ),
        )
            # SetValues are unwrapped, and applying the operator applies the helper lazily
            op = Operators.DirichletOperator{Op}((;
                bottom = Operators.SetValue(x₀),
                top = x₀,
            ))
            @test op.bcs == (; bottom = x₀, top = x₀)
            @test Base.Broadcast.broadcasted(op, args...) isa Base.AbstractBroadcasted
            @test cpu_parent(op.(args...)) ==
                  cpu_parent(helper(args...; bottom = x₀, top = x₀))
            native_op = Op(; bottom = Operators.SetValue(x₀), top = Operators.SetValue(x₀))
            @test cpu_parent(op.(args...)) == cpu_parent(native_op.(args...))
        end
        # other boundary conditions are passed through to the helper as given
        set_gradient = Operators.SetGradient(Geometry.Covariant3Vector(FT(0)))
        op = Operators.DirichletOperator{Operators.GradientC2F}((;
            bottom = Operators.SetValue(θ₀),
            top = set_gradient,
        ))
        helped =
            Operators.gradient_c2f_dirichlet(θᶜ; bottom = θ₀, top = set_gradient)
        @test cpu_parent(@. op(θᶜ + 0)) == cpu_parent(helped)
        # the error for a boundary name that is not in the space lists only that name
        bcs = (; bottom = θ₀, outer_space = θ₀)
        op = Operators.DirichletOperator{Operators.GradientC2F}(bcs)
        @test_throws "got outer_space" op.(θᶜ)
    end

    @testset "Centered advection of a center field" begin
        # A(v,θ)[i] = (v³[i+1/2] ∂θ⁺ + v³[i-1/2] ∂θ⁻) / 2, with the boundary
        # difference taken over half a cell
        ref = map(1:n) do i
            ∂⁺ = i == n ? 2 * (θ₀ - tᶜ[n]) : tᶜ[i + 1] - tᶜ[i]
            ∂⁻ = i == 1 ? 2 * (tᶜ[1] - θ₀) : tᶜ[i] - tᶜ[i - 1]
            (w³ᶠ[i + 1] * ∂⁺ + w³ᶠ[i] * ∂⁻) / 2
        end
        gradc2f = Operators.GradientC2F(
            bottom = Operators.SetGradient(
                Geometry.Covariant3Vector.(2 .* (θ_bot .- θ₀)),
            ),
            top = Operators.SetGradient(
                Geometry.Covariant3Vector.(2 .* (θ₀ .- θ_top)),
            ),
        )
        new = @. interpf2c(
            Geometry.dot(Geometry.Contravariant3Vector(wᶠ), gradc2f(θᶜ)),
        )
        @test cpu_parent(new)[:] ≈ ref
    end

    @testset "Centered advection of a face field" begin
        # A(v,θ)[i] = v³[i] (θ[i+1] - θ[i-1]) / 2, interior only
        ref = [w³ᶠ[i] * (tᶠ[i + 1] - tᶠ[i - 1]) / 2 for i in 2:n]
        gradf2c = Operators.GradientF2C()
        interpc2f = Operators.InterpolateC2F()
        new = @. Geometry.dot(
            Geometry.Contravariant3Vector(wᶠ),
            interpc2f(gradf2c(θᶠ)),
        )
        @test cpu_parent(new)[2:n] ≈ ref
    end

    @testset "Diffusive flux correction of a center field" begin
        # A(v,θ)[i] = |v³[i+1/2]| ∂θ⁺ - |v³[i-1/2]| ∂θ⁻, where the zero
        # boundary gradient drops the term outside of the boundary (no flux
        # through the boundary face)
        ref = map(1:n) do i
            fc⁺ = i == n ? zero(FT) : abs(w³ᶠ[i + 1]) * (tᶜ[i + 1] - tᶜ[i])
            fc⁻ = i == 1 ? zero(FT) : abs(w³ᶠ[i]) * (tᶜ[i] - tᶜ[i - 1])
            fc⁺ - fc⁻
        end
        zero_gradient =
            Operators.SetGradient(Geometry.Covariant3Vector(zero(FT)))
        gradc2f = Operators.GradientC2F(
            bottom = zero_gradient,
            top = zero_gradient,
        )
        gradf2c = Operators.GradientF2C()
        flux = @. Geometry.dot(
            Geometry.Contravariant3Vector(
                abs(Geometry.contravariant3(wᶠ, ᶠlg)),
            ),
            gradc2f(θᶜ),
        )
        # `GradientF2C` returns a `Covariant3Vector`, whose component is the
        # difference of the fluxes across the cell
        @test cpu_parent(gradf2c.(flux))[:] ≈ ref
    end
end

@testset "Divergence with value-fixing conditions of a lazy flux" begin
    # Constructing these divergences decides whether the flux is cached in its unsliced
    # scope, where the number of columns of an extruded space is only known at run time.
    FT = Float64
    ᶜspace = TU.CenterExtrudedFiniteDifferenceSpace(FT; zelem = 10, helem = 2)
    ᶠspace = Spaces.face_space(ᶜspace)
    ᶜz = Fields.coordinate_field(ᶜspace).z
    ᶠz = Fields.coordinate_field(ᶠspace).z
    ᶜJ = Fields.local_geometry_field(ᶜspace).J
    ᶜx = @. ᶜz / (ᶜz + 1) + FT(0.5)
    ᶠw = @. Geometry.WVector(ᶠz / (ᶠz + 1) + FT(0.5))
    ᶠu³ = @. Geometry.Contravariant3Vector(ᶠz + 1)
    ᶠinterp = Operators.InterpolateC2F()
    ᶠwinterp = Operators.WeightedInterpolateC2F(;
        bottom = Operators.Extrapolate(),
        top = Operators.Extrapolate(),
    )
    ᶠupwind3 = Operators.Upwind3rdOrderBiasedProductC2F(;
        bottom = Operators.Extrapolate(1),
        top = Operators.Extrapolate(1),
    )
    zero_flux = Operators.SetValue(Geometry.Contravariant3Vector(FT(0)))
    ᶜdiv = Operators.DivergenceF2C(; bottom = zero_flux, top = zero_flux)
    for ᶠflux in (
        Base.broadcasted(*, Base.broadcasted(ᶠinterp, ᶜx), ᶠu³),
        Base.broadcasted(*, Base.broadcasted(ᶠwinterp, ᶜJ, ᶜx), ᶠu³),
        Base.broadcasted(ᶠupwind3, ᶠw, ᶜx),
    )
        @test parent(Base.materialize(@inferred Base.broadcasted(ᶜdiv, ᶠflux))) ≈
              parent(ᶜdiv.(Base.materialize(ᶠflux)))
    end
end

@testset "Linear operators on 1- and 2-center columns" begin
    # Columns too short for a stencil's interior are supported: the two
    # boundary windows overlap, and every level is computed with the
    # appropriate boundary row. These are the linear-operator counterparts of
    # the short-column advection tests in unit_upwind_schemes.jl.
    for FT in (Float32, Float64)
        context = ClimaComms.SingletonCommsContext()
        domain = Domains.IntervalDomain(
            Geometry.ZPoint{FT}(0),
            Geometry.ZPoint{FT}(1);
            boundary_names = (:bottom, :top),
        )
        make_spaces(n) = begin
            mesh = Meshes.IntervalMesh(domain; nelems = n)
            topology = Topologies.IntervalTopology(context, mesh)
            center_space = Spaces.CenterFiniteDifferenceSpace(topology)
            (center_space, Spaces.FaceFiniteDifferenceSpace(center_space))
        end
        cpu(x) = Array(parent(x))[:]

        # --- 2-center column (Δz = 1/2) -----------------------------------
        (center_space, face_space) = make_spaces(2)
        θ = sin.(3 .* Fields.coordinate_field(center_space).z)
        t = cpu(θ)
        dz = FT(1) / 2

        interp_set = Operators.InterpolateC2F(;
            bottom = Operators.SetValue(FT(7)),
            top = Operators.SetValue(FT(-3)),
        )
        @test cpu(interp_set.(θ)) ≈ [7, (t[1] + t[2]) / 2, -3]

        interp_extrap = Operators.InterpolateC2F(;
            bottom = Operators.Extrapolate(),
            top = Operators.Extrapolate(),
        )
        @test cpu(interp_extrap.(θ)) ≈ [t[1], (t[1] + t[2]) / 2, t[2]]

        # a missing boundary condition gives a NaN boundary row
        interp_no_bc = cpu(Operators.InterpolateC2F().(θ))
        @test isnan(interp_no_bc[1]) && isnan(interp_no_bc[3])
        @test interp_no_bc[2] ≈ (t[1] + t[2]) / 2

        grad_c2f = Operators.GradientC2F(;
            bottom = Operators.SetGradient(Geometry.WVector(FT(2))),
            top = Operators.SetGradient(Geometry.WVector(FT(-5))),
        )
        @test cpu(Geometry.WVector.(grad_c2f.(θ))) ≈
              [2, (t[2] - t[1]) / dz, -5]

        # face-valued input field, for the F2C operators
        ψ = cos.(2 .* Fields.coordinate_field(face_space).z)
        p = cpu(ψ)
        @test cpu(Geometry.WVector.(Operators.GradientF2C().(ψ))) ≈
              [(p[2] - p[1]) / dz, (p[3] - p[2]) / dz]
        grad_f2c_set = Operators.GradientF2C(;
            bottom = Operators.SetValue(FT(1)),
            top = Operators.SetValue(FT(-1)),
        )
        @test cpu(Geometry.WVector.(grad_f2c_set.(ψ))) ≈
              [(p[2] - 1) / dz, (-1 - p[2]) / dz]

        # DivergenceF2C with SetValue replaces the boundary-face input values
        w = Geometry.WVector.(ψ)
        div_set = Operators.DivergenceF2C(;
            bottom = Operators.SetValue(Geometry.WVector(FT(1))),
            top = Operators.SetValue(Geometry.WVector(FT(-1))),
        )
        @test cpu(div_set.(w)) ≈ [(p[2] - 1) / dz, (-1 - p[2]) / dz]

        # CurlC2F: C(v)¹ = -∂v₂/J, C(v)² = ∂v₁/J at the interior face, and
        # the prescribed curl at the boundary faces
        v12 = @. Geometry.Covariant12Vector(θ, 2 * θ)
        curl = Operators.CurlC2F(;
            bottom = Operators.SetCurl(Geometry.Contravariant12Vector(FT(0), FT(0))),
            top = Operators.SetCurl(Geometry.Contravariant12Vector(FT(0), FT(0))),
        )
        curl_vals = cpu(curl.(v12)) # layout: (face, component)
        Δv₁ = t[2] - t[1]
        Δv₂ = 2 * (t[2] - t[1])
        @test curl_vals ≈ [0, -Δv₂ / dz, 0, 0, Δv₁ / dz, 0]

        # WeightedInterpolateC2F
        zc2 = Fields.coordinate_field(center_space).z
        ω = @. 1 + zc2
        ω_vals = cpu(ω)
        winterp = Operators.WeightedInterpolateC2F(;
            bottom = Operators.SetValue(FT(4)),
            top = Operators.SetValue(FT(-6)),
        )
        @test cpu(winterp.(ω, θ)) ≈ [
            4,
            (ω_vals[1] * t[1] + ω_vals[2] * t[2]) / (ω_vals[1] + ω_vals[2]),
            -6,
        ]

        # --- 1-center column (Δz = 1) --------------------------------------
        (center_space1, face_space1) = make_spaces(1)
        θ1 = FT(0.3) .* ones(center_space1)
        @test cpu(
            Operators.InterpolateC2F(;
                bottom = Operators.Extrapolate(),
                top = Operators.Extrapolate(),
            ).(
                θ1,
            ),
        ) ≈ [0.3, 0.3]
        @test cpu(
            Operators.InterpolateC2F(;
                bottom = Operators.SetValue(FT(1)),
                top = Operators.SetValue(FT(2)),
            ).(
                θ1,
            ),
        ) ≈ [1, 2]
        @test cpu(
            Geometry.WVector.(
                Operators.GradientC2F(;
                    bottom = Operators.SetGradient(Geometry.WVector(FT(2))),
                    top = Operators.SetGradient(Geometry.WVector(FT(-5))),
                ).(
                    θ1,
                ),
            ),
        ) ≈ [2, -5]

        # both boundary-face input values are replaced, and the single center
        # differences them
        ψ1 = cos.(2 .* Fields.coordinate_field(face_space1).z)
        w1 = Geometry.WVector.(ψ1)
        div_set1 = Operators.DivergenceF2C(;
            bottom = Operators.SetValue(Geometry.WVector(FT(1))),
            top = Operators.SetValue(Geometry.WVector(FT(-1))),
        )
        @test cpu(div_set1.(w1)) ≈ [-2]
        p1 = cpu(ψ1)
        @test cpu(Geometry.WVector.(Operators.GradientF2C().(ψ1))) ≈
              [p1[2] - p1[1]]
    end
end

@testset "Extrapolation of any order on interpolations and divergences" begin
    # Only the boundary rows of these operators read ghost points (or replicate
    # an interior output), where every order of extrapolation is equivalent
    for FT in (Float32, Float64), nelems in (2, 3, 10)
        domain = Domains.IntervalDomain(
            Geometry.ZPoint{FT}(0),
            Geometry.ZPoint{FT}(1);
            boundary_names = (:bottom, :top),
        )
        context = ClimaComms.SingletonCommsContext(device)
        topology = Topologies.IntervalTopology(context, Meshes.IntervalMesh(domain; nelems))
        center_space = Spaces.CenterFiniteDifferenceSpace(topology)
        ᶜz = Fields.coordinate_field(center_space).z
        ᶠz = Fields.coordinate_field(Spaces.face_space(center_space)).z
        ᶜx = @. sin(7 * ᶜz) + ᶜz^3
        ᶜJ = Fields.local_geometry_field(center_space).J
        ᶠu = @. Geometry.WVector(cos(5 * ᶠz) + ᶠz^2)
        bcs(n) = (; bottom = Operators.Extrapolate(n), top = Operators.Extrapolate(n))
        interp(n) = Operators.InterpolateC2F(; bcs(n)...)
        winterp(n) = Operators.WeightedInterpolateC2F(; bcs(n)...)
        div(n) = Operators.DivergenceF2C(; bcs(n)...)
        for n in (1, 2)
            @test parent(interp(n).(ᶜx)) == parent(interp(0).(ᶜx))
            @test parent(winterp(n).(ᶜJ, ᶜx)) == parent(winterp(0).(ᶜJ, ᶜx))
            @test parent(div(n).(ᶠu)) == parent(div(0).(ᶠu))
        end
    end
end

@testset "Stencil paddings" begin
    @test_throws ArgumentError Stencil{-half, 1}()
    @test_throws ArgumentError Stencil{1, -1}()
    @test_throws ArgumentError Stencil{0, 1}(SetValue(1.0))
    @test_throws AssertionError Stencil{0, 1}(; bottom = Operators.SetGradient(1.0))
    column_spaces(zelem, periodic = false) =
        TU.ColumnFiniteDifferenceSpaces(Float64; zelem, z_max = 1, periodic)
    rows(field) = reshape(Array(parent(field)), size(parent(field), 1), :)
    pad(bc, y) =
        bc isa SetValue ? (bc.val isa Function ? bc.val(Float64) : bc.val) :
        bc isa Extrapolate{0} || length(y) == 1 ? y[1] :
        bc isa Extrapolate{1} || length(y) == 2 ? 2 * y[1] - y[2] : 3 * (y[1] - y[2]) + y[3]

    # The values of x at inds, padded beyond each end of the column by the padding of that
    # end from the values at inds in the column closest to it (or the end value if none).
    function padded(x, inds, bottom, top, periodic)
        n = length(x)
        periodic && return x[mod1.(inds, n)]
        y = x[filter(in(1:n), inds)]
        isempty(y) && push!(y, x[clamp(inds[1], 1, n)])
        return [i < 1 ? pad(bottom, y) : i > n ? pad(top, reverse(y)) : x[i] for i in inds]
    end
    windows = ((-1, 1), (0, 2), (-half, half), (-half - 1, half + 1), (half, 1 + half))
    paddings = (SetValue(Operators.nan), Extrapolate.((0, 1, 2))..., SetValue(7.0))
    on_cpu = device isa ClimaComms.AbstractCPUDevice
    for (d, u) in (on_cpu ? windows : windows[3:4]), on_centers in (true, false)
        inds(j) = [j + (o isa PlusHalf ? o.i + !on_centers : o) for o in d:u]
        for (nelems, periodic) in ((1, false), (2, false), (5, false), (5, true))
            (cspace, fspace) = column_spaces(nelems, periodic)
            x = @. 1 + sin(4 * $(Fields.coordinate_field(on_centers ? cspace : fspace).z))
            for (k, bottom) in enumerate(periodic ? paddings[1:1] : paddings)
                top = paddings[mod1(k + 3, 5)]
                result = Stencil{d, u}(; bottom, top).(x)
                @test axes(result) === (xor(on_centers, d isa PlusHalf) ? cspace : fspace)
                values = rows(result)
                reference = stack(axes(values, 1); dims = 1) do j
                    padded(vec(rows(x)), inds(j), bottom, top, periodic)
                end
                @test isapprox(values, reference; nans = true)
            end
        end
    end
    (cspace, fspace) = column_spaces(4)
    (ᶜz, ᶠz) = (Fields.coordinate_field(cspace).z, Fields.coordinate_field(fspace).z)

    # Padding values of another type promote every value, unless they are never used.
    Row = ClimaCore.MatrixFields.BidiagonalMatrixRow
    padded_ints = Stencil{-half, half}(; bottom = SetValue(1.5), top = SetValue(1.5))
    @test eltype(padded_ints.(@. round(Int, 10 * ᶜz))) == Row{Float64}
    @test_throws ErrorException Operators.nan(Int)
    @test eltype(Stencil{-half, half}(Extrapolate()).(@. round(Int, 10 * ᶜz))) == Row{Int}
    @test eltype(Stencil{-half, half}().(@. round(Int, 10 * ᶠz))) == Row{Int}

    # Tuple values are padded componentwise.
    ᶜx = @. 1 + ᶜz^2
    (x₁, x₄) = rows(ᶜx)[[1, 4]]
    padded_tuples = Stencil{-half, half}(; bottom = SetValue(1.0)).(map(x -> (x, 2x), ᶜx))
    @test isequal(rows(padded_tuples)[[1, 5], :], [1 1 x₁ 2x₁; x₄ 2x₄ NaN NaN])

    # A level and a whole-space Field or lazy broadcast are read at the ends of their
    # columns, and a stencil expression is evaluated at the ends of its own column.
    stencil(b, t) =
        rows(Stencil{-half, half}(; bottom = SetValue(b), top = SetValue(t)).(ᶜx))
    expected = stencil(rows(ᶜz)[1], rows(ᶜz)[4])
    @test stencil(Fields.level(ᶜz, 1), ᶜz) ≈ expected
    deep(x) = foldl((x, _) -> Base.broadcasted(identity, x), 1:3; init = x)
    @test stencil(deep(ᶜz), Base.broadcasted(Operators.InterpolateF2C(), ᶠz)) ≈ expected

    # FCTZalesak caches its lazy arguments in one pass, even those too deep to recompute.
    (ᶠA, ᶜΦ) = (Geometry.Contravariant3Vector.(ᶠz), Base.broadcasted(tuple, ᶜx, deep(ᶜx)))
    zalesak = Base.broadcasted(Operators.FCTZalesak(), deep(ᶠA), ᶜΦ)
    @test Operators.num_caching_operators(Base.Broadcast.instantiate(zalesak)) == 1
end

@testset "Removed boundary conditions are rejected" begin
    # These operator/boundary-condition combinations were removed; each can be
    # written in terms of the remaining operators and boundary conditions (see
    # the testset above and NEWS.md). Pin the removals, so that they cannot
    # silently come back without boundary rows to support them.
    FT = Float64
    @test_throws AssertionError Operators.InterpolateC2F(;
        bottom = Operators.SetGradient(Geometry.WVector(FT(0))),
    )
    @test_throws AssertionError Operators.WeightedInterpolateC2F(;
        bottom = Operators.SetGradient(Geometry.WVector(FT(0))),
    )
    @test_throws AssertionError Operators.GradientF2C(;
        bottom = Operators.Extrapolate(),
    )
end

@testset "Dual-valued fields through composed stencils and axis conversion" begin
    # Regression test: a stencil composition such as `GradientF2C(InterpolateC2F(θ))` is
    # rewritten into a band-matrix product whose (Float) coefficients multiply the
    # (Dual) data.
    import ForwardDiff
    for FT in (Float32, Float64)
        domain = Domains.IntervalDomain(
            Geometry.ZPoint{FT}(0.0),
            Geometry.ZPoint{FT}(1000.0);
            boundary_names = (:bottom, :top),
        )
        mesh = Meshes.IntervalMesh(domain; nelems = 10)
        topology = Topologies.IntervalTopology(
            ClimaComms.SingletonCommsContext(device),
            mesh,
        )
        cspace = Spaces.CenterFiniteDifferenceSpace(topology)
        D = ForwardDiff.Dual{Nothing, FT, 2}
        θ = Fields.Field(D, cspace)
        θ .= ForwardDiff.Dual{Nothing}(FT(300), FT(1), FT(0))
        ᶠinterp = Operators.InterpolateC2F(
            bottom = Operators.Extrapolate(),
            top = Operators.Extrapolate(),
        )
        ᶜgradᵥ = Operators.GradientF2C()

        bc = Base.broadcasted(
            Geometry.WVector,
            Base.broadcasted(ᶜgradᵥ, Base.broadcasted(ᶠinterp, θ)),
        )
        @test eltype(bc) == Geometry.WVector{D}
        @test eltype(Base.Broadcast.instantiate(bc)) == Geometry.WVector{D}

        dest = Fields.Field(D, cspace)
        @. dest = Geometry.WVector(ᶜgradᵥ(ᶠinterp(θ))).components.data.:1
        @test eltype(dest) == D
        # The gradient of a uniform field vanishes, and so does its derivative.
        @test maximum(x -> abs(ForwardDiff.value(x)), dest) == 0
        @test maximum(x -> maximum(abs, ForwardDiff.partials(x)), dest) == 0
    end
end

@testset "Operators check the spaces of their arguments and destinations" begin
    import ForwardDiff
    FT = Float64
    domain = Domains.IntervalDomain(
        Geometry.ZPoint{FT}(0.0),
        Geometry.ZPoint{FT}(1.0);
        boundary_names = (:bottom, :top),
    )
    mesh = Meshes.IntervalMesh(domain; nelems = 4)
    topology = Topologies.IntervalTopology(ClimaComms.SingletonCommsContext(device), mesh)
    ᶜspace = Spaces.CenterFiniteDifferenceSpace(topology)
    ᶜfield = ones(ᶜspace)
    ᶠfield = ones(Spaces.face_space(ᶜspace))
    ᶠinterp = Operators.InterpolateC2F(
        bottom = Operators.Extrapolate(),
        top = Operators.Extrapolate(),
    )

    # Arguments on the wrong staggering are rejected.
    @test_throws DimensionMismatch Operators.InterpolateF2C().(ᶜfield)
    @test_throws DimensionMismatch ᶠinterp.(ᶠfield)
    @test_throws DimensionMismatch Operators.WeightedInterpolateF2C().(ᶜfield, ᶠfield)
    # So are destinations that differ from the space of the operator's result, including
    # center destinations of face values on periodic columns (where the sizes are equal).
    @test_throws DimensionMismatch (@. ᶜfield = ᶠinterp(ᶜfield))
    periodic_domain = Domains.IntervalDomain(
        Geometry.ZPoint{FT}(0.0),
        Geometry.ZPoint{FT}(1.0);
        periodic = true,
    )
    periodic_topology = Topologies.IntervalTopology(
        ClimaComms.SingletonCommsContext(device),
        Meshes.IntervalMesh(periodic_domain; nelems = 4),
    )
    ᶜperiodic_field = ones(Spaces.CenterFiniteDifferenceSpace(periodic_topology))
    ᶠperiodic_interp = Operators.InterpolateC2F()
    @test_throws DimensionMismatch (@. ᶜperiodic_field = ᶠperiodic_interp(ᶜperiodic_field))

    # The arguments of an operator must be on one space up to staggering, so arguments with
    # other levels or horizontal spaces are rejected, as are columns of other spaces, but
    # columns of that space are broadcast against it.
    W = Geometry.WVector
    C3 = Geometry.Contravariant3Vector
    ᶜinterp = Operators.InterpolateF2C()
    ᶜdiv = Operators.DivergenceF2C()
    ᶠupwind = Operators.UpwindBiasedProductC2F()
    ᶠupwind3 = Operators.Upwind3rdOrderBiasedProductC2F()
    ᶠvanleer = Operators.LinVanLeerC2F(; constraint = Operators.MonotoneLocalExtrema())
    ᶠfct = Operators.FCTBorisBook()
    ᶠzalesak = Operators.FCTZalesak()
    ᶠtvd = Operators.TVDLimitedFluxC2F(; method = Operators.MinModLimiter())
    ᶠwinterp = Operators.WeightedInterpolateC2F(;
        bottom = Operators.Extrapolate(),
        top = Operators.Extrapolate(),
    )
    ᶜwinterp = Operators.WeightedInterpolateF2C()
    bidiagonal_row = ClimaCore.MatrixFields.BidiagonalMatrixRow
    # The argument whose space is that of an operator's result is from ᶜa or ᶠa, and the
    # other arguments are from ᶜb or ᶠb.
    expressions = (
        (ᶜa, ᶠa, ᶜb, ᶠb) -> (@. ᶜdiv(ᶠupwind(W(ᶠinterp(ᶜa)), ᶜb))),
        (ᶜa, ᶠa, ᶜb, ᶠb) -> (@. ᶜdiv(ᶠupwind(W(ᶠb), ᶜa))),
        (ᶜa, ᶠa, ᶜb, ᶠb) -> (@. ᶜdiv(ᶠupwind3(W(ᶠa), ᶜb))),
        (ᶜa, ᶠa, ᶜb, ᶠb) -> (@. ᶜdiv(ᶠvanleer(W(ᶠinterp(ᶜa)), ᶜb, FT(0.1)))),
        (ᶜa, ᶠa, ᶜb, ᶠb) -> (@. ᶜdiv(ᶠvanleer(W(ᶠb), ᶜa, FT(0.1)))),
        (ᶜa, ᶠa, ᶜb, ᶠb) -> (@. ᶜdiv(ᶠfct(C3(ᶠa), ᶜb))),
        (ᶜa, ᶠa, ᶜb, ᶠb) -> (@. ᶜdiv(ᶠzalesak(C3(ᶠa), tuple(ᶜb, ᶜb)))),
        (ᶜa, ᶠa, ᶜb, ᶠb) -> (@. ᶜdiv(ᶠtvd(C3(ᶠa), ᶜb, C3(ᶠb)))),
        (ᶜa, ᶠa, ᶜb, ᶠb) -> (@. ᶜinterp(ᶠwinterp(ᶜb, ᶜa))),
        (ᶜa, ᶠa, ᶜb, ᶠb) -> (@. ᶜwinterp(ᶠb, ᶠa)),
        (ᶜa, ᶠa, ᶜb, ᶠb) -> (@. bidiagonal_row(ᶜb, ᶜb) * ᶠa),
    )
    ᶜextruded_space = TU.CenterExtrudedFiniteDifferenceSpace(FT; zelem = 10, helem = 2)
    ᶜz = Fields.coordinate_field(ᶜextruded_space).z
    ᶠz = Fields.coordinate_field(Spaces.face_space(ᶜextruded_space)).z
    (ᶜx, ᶠy) = (@. 1 + sin(ᶜz), @. 2 + cos(ᶠz))
    for (zelem, helem) in ((7, 2), (10, 3))
        ᶜother_space = TU.CenterExtrudedFiniteDifferenceSpace(FT; zelem, helem)
        (ᶜx_other, ᶠy_other) = (ones(ᶜother_space), ones(Spaces.face_space(ᶜother_space)))
        (ᶜcolumn_other, ᶠcolumn_other) =
            (Spaces.column(ᶜx_other, 1, 1, 1), Spaces.column(ᶠy_other, 1, 1, 1))
        for expression in expressions
            @test_throws DimensionMismatch expression(ᶜx_other, ᶠy_other, ᶜx, ᶠy)
            @test_throws DimensionMismatch expression(ᶜx, ᶠy, ᶜx_other, ᶠy_other)
            @test_throws DimensionMismatch expression(ᶜx, ᶠy, ᶜcolumn_other, ᶠcolumn_other)
        end
    end
    (ᶜcolumn, ᶠcolumn) = (Spaces.column(ᶜx, 2, 2, 3), Spaces.column(ᶠy, 2, 2, 3))
    (ᶜcolumn_copy, ᶠcolumn_copy) = (similar(ᶜx), similar(ᶠy))
    @. ᶜcolumn_copy = ᶜcolumn
    @. ᶠcolumn_copy = ᶠcolumn
    for expression in expressions
        @test parent(expression(ᶜx, ᶠy, ᶜcolumn, ᶠcolumn)) ≈
              parent(expression(ᶜx, ᶠy, ᶜcolumn_copy, ᶠcolumn_copy))
    end
    # Spaces are compared before slice loops, so a column captured by the body of a column
    # loop is broadcast against the column of each slice.
    ᶜresult = similar(ᶜx)
    ClimaCore.DataLayouts.foreach_column(ᶜresult, ᶜx) do ᶜresult, ᶜx
        @. ᶜresult =
            ᶜdiv(ᶠupwind3(Geometry.WVector(ᶠcolumn), ᶜx)) + ᶜinterp(ᶠwinterp(ᶜcolumn, ᶜx))
        return nothing
    end
    @test parent(ᶜresult) ≈
          parent(@. ᶜdiv(ᶠupwind3(W(ᶠcolumn), ᶜx)) + ᶜinterp(ᶠwinterp(ᶜcolumn, ᶜx)))

    # Integer and floating-point boundary values are converted to the type of the space,
    # but any other value (e.g., a Dual number used for differentiation) is kept.
    dual = ForwardDiff.Dual{Nothing}(FT(1), FT(2))
    @test Operators.promote_val(1, FT) === FT(1)
    @test Operators.promote_val(1.0, Float32) === 1.0f0
    @test Operators.promote_val(dual, FT) === dual
    @test Operators.promote_bc(Operators.SetValue(dual), FT) === Operators.SetValue(dual)
end
