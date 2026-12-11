# Implicit donor-cell vertical transport conserves the column integral
# `∑ J ρχ`, preserves a constant `χ`, agrees with a dense solve of the same
# backward-Euler system, and with the FCT limiter creates no new extrema.
# Mass-weighted column projection and top-down integration keep `Float32`
# accuracy in a stratified 60 km column.
using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaCore
import ClimaCore: DataLayouts, Spaces, Fields, Geometry, Operators, ColumnSolvers

@isdefined(TU) || include(
    joinpath(pkgdir(ClimaCore), "test", "TestUtilities", "TestUtilities.jl"),
)
import .TestUtilities as TU

function _consistent_rho0(ρ_new, ᶠmass_flux, Δt)
    cspace = axes(ρ_new)
    fspace = Spaces.face_space(cspace)
    FT = Spaces.undertype(cspace)
    ᶜJ = Fields.local_geometry_field(cspace).J
    ᶠlg = Fields.local_geometry_field(fspace)
    ᶠset_zero = Operators.SetBoundaryOperator(;
        bottom = Operators.SetValue(zero(FT)),
        top = Operators.SetValue(zero(FT)),
    )
    ᶜbot = Operators.BottomBiasedF2C()
    ᶜtop = Operators.TopBiasedF2C()
    ᶠJF = @. ᶠset_zero(ColumnSolvers.extensive_face_flux(ᶠmass_flux, ᶠlg))
    return @. ρ_new + (convert(FT, Δt) / ᶜJ) * (ᶜtop(ᶠJF) - ᶜbot(ᶠJF))
end

function _dense_donor_reference(ρχ_in, ρ_new, J, JF, Δt)
    nz = length(ρ_new)
    A = zeros(Float64, nz, nz)
    for k in 1:nz
        s_k = Float64(Δt) / Float64(J[k])
        JF_top = Float64(JF[k + 1])
        JF_bot = Float64(JF[k])
        A[k, k] = Float64(ρ_new[k]) + s_k * (max(JF_top, 0.0) + max(-JF_bot, 0.0))
        k > 1 && (A[k, k - 1] = -s_k * max(JF_bot, 0.0))
        k < nz && (A[k, k + 1] = -s_k * max(-JF_top, 0.0))
    end
    return A \ Float64.(ρχ_in)
end

@testset "ColumnSolvers implicit vertical transport" begin
    device = ClimaComms.device()
    context = ClimaComms.context(device)

    @testset "projection & integration: 79-level 60 km stratified column ($FT)" for FT in (
        Float32,
        Float64,
    )
        cspace, fspace = TU.ColumnFiniteDifferenceSpaces(
            FT;
            zelem = 79,
            z_max = 60e3,
            h_scale = 8e3,
            context,
        )
        ᶜz = Fields.coordinate_field(cspace).z
        ᶠz = Fields.coordinate_field(fspace).z
        ᶜJ = Fields.local_geometry_field(cspace).J
        ᶠJ = Fields.local_geometry_field(fspace).J

        ᶜρ = @. FT(1.2) * exp(-(ᶜz) / FT(7500))
        ᶠset_zero = Operators.SetBoundaryOperator(;
            bottom = Operators.SetValue(zero(FT)),
            top = Operators.SetValue(zero(FT)),
        )
        ᶠJF_true = @. ᶠset_zero(
            FT(1.2) * exp(-(ᶠz) / FT(7500)) * sin(FT(π) * ᶠz / FT(60e3)) * FT(0.5),
        )
        ᶜbot = Operators.BottomBiasedF2C()
        ᶜtop = Operators.TopBiasedF2C()
        # Exact flux divergence D = -(JF_top - JF_bot) / J plus an unprojected
        # bias α_true * ρ.
        α_true = FT(1.5e-5)
        ᶜD = @. -(ᶜtop(ᶠJF_true) - ᶜbot(ᶠJF_true)) / ᶜJ + α_true * ᶜρ

        # 1. Projection coefficient matches α_true.
        α_field = Fields.level(similar(ᶜρ), 1)
        ColumnSolvers.project_column_flux_divergence!(α_field, ᶜD, ᶜρ)
        α_got = Array(parent(α_field))[1]
        @test α_got ≈ α_true rtol = FT == Float32 ? FT(2e-4) : FT(1e-11)

        # 2. Scalar extensive flux integration recovers ᶠJF_true on all levels.
        ᶠJF_got = similar(ᶠJF_true)
        ColumnSolvers.integrate_column_mass_flux!(ᶠJF_got, ᶜD, ᶜρ)
        JF_true_h = vec(Array(parent(ᶠJF_true)))
        JF_got_h = vec(Array(parent(ᶠJF_got)))
        @test JF_got_h[1] == zero(FT)
        @test JF_got_h[end] == zero(FT)
        @test JF_got_h ≈ JF_true_h rtol = FT == Float32 ? FT(5e-4) : FT(1e-11)

        # 3. Contravariant3Vector integration satisfies J * u³ == JF.
        ᶠmass_flux_ct3 = Fields.Field(Geometry.Contravariant3Vector{FT}, fspace)
        ColumnSolvers.integrate_column_mass_flux!(ᶠmass_flux_ct3, ᶜD, ᶜρ)
        ᶠlg = Fields.local_geometry_field(fspace)
        ᶠJF_from_ct3 = @. ColumnSolvers.extensive_face_flux(ᶠmass_flux_ct3, ᶠlg)
        @test Array(parent(ᶠJF_from_ct3)) ≈ Array(parent(ᶠJF_got)) rtol = 20 * eps(FT)
    end

    @testset "donor-cell dense parity ($FT)" for FT in (Float32, Float64)
        cspace, fspace =
            TU.ColumnFiniteDifferenceSpaces(FT; zelem = 20, h_scale = 5e3, context)
        ᶜz = Fields.coordinate_field(cspace).z
        ᶠz = Fields.coordinate_field(fspace).z
        ᶜJ = Fields.local_geometry_field(cspace).J
        ᶠset_zero = Operators.SetBoundaryOperator(;
            bottom = Operators.SetValue(zero(FT)),
            top = Operators.SetValue(zero(FT)),
        )
        ᶜρ_new = @. FT(1.2) * exp(-(ᶜz) / FT(8000))
        ᶠJF = @. ᶠset_zero(
            FT(1.2) * exp(-(ᶠz) / FT(8000)) * sin(FT(2π) * ᶠz / FT(20e3)) * FT(2.0),
        )
        Δt = FT(60)
        ᶜρ0 = _consistent_rho0(ᶜρ_new, ᶠJF, Δt)
        ᶜρχ0 = @. ᶜρ0 * (FT(1.0) + FT(0.5) * cos(ᶜz / FT(3000)))
        ᶜρχ = copy(ᶜρχ0)

        ColumnSolvers.implicit_vertical_transport!(
            ᶜρχ,
            ᶜρ_new,
            ᶠJF,
            Δt;
            order = Val(:first_order),
        )
        χL_ref = _dense_donor_reference(
            vec(Array(parent(ᶜρχ0))),
            vec(Array(parent(ᶜρ_new))),
            vec(Array(parent(ᶜJ))),
            vec(Array(parent(ᶠJF))),
            Δt,
        )
        χL_got = vec(Array(parent(@. ᶜρχ / ᶜρ_new)))
        @test χL_got ≈ FT.(χL_ref) rtol = FT == Float32 ? FT(5e-5) : FT(1e-11)
    end

    @testset "constant preservation (χ ≡ 1) on $FT" for FT in (Float32, Float64)
        cspace, fspace =
            TU.ColumnFiniteDifferenceSpaces(FT; zelem = 24, h_scale = 5e3, context)
        ᶜz = Fields.coordinate_field(cspace).z
        ᶠz = Fields.coordinate_field(fspace).z
        ᶜρ_new = @. FT(1.2) * exp(-(ᶜz) / FT(8000))
        ᶠset_zero = Operators.SetBoundaryOperator(;
            bottom = Operators.SetValue(zero(FT)),
            top = Operators.SetValue(zero(FT)),
        )
        ᶠJF = @. ᶠset_zero(
            FT(1.2) * exp(-(ᶠz) / FT(8000)) * sin(FT(π) * ᶠz / FT(20e3)) * FT(3.0),
        )
        Δt = FT(45)
        ᶜρ0 = _consistent_rho0(ᶜρ_new, ᶠJF, Δt)
        tol = FT == Float32 ? FT(5e-5) : FT(1e-11)

        for mode in (Val(:none), Val(:first_order), Val(:third_order), Val(:fct))
            ᶜρχ = copy(ᶜρ0)
            ColumnSolvers.implicit_vertical_transport!(
                ᶜρχ,
                ᶜρ_new,
                ᶠJF,
                Δt;
                order = mode,
                nonneg = Val(true),
            )
            @test Array(parent(ᶜρχ)) ≈ Array(parent(ᶜρ_new)) rtol = tol atol = tol
        end
    end

    @testset "conservation, chunking & multi-tracer parity: 3D terrain sphere ($FT)" for FT in
                                                                                         (
        Float32,
        Float64,
    )
        cspace = TU.CenterExtrudedFiniteDifferenceSpace(
            FT;
            zelem = 16,
            helem = 2,
            topography = true,
            context,
        )
        fspace = Spaces.face_space(cspace)
        ᶜz = Fields.coordinate_field(cspace).z
        ᶠz = Fields.coordinate_field(fspace).z
        ᶜJ = Fields.local_geometry_field(cspace).J
        ᶠJ = Fields.local_geometry_field(fspace).J

        ᶜρ_new = @. FT(1.2) * exp(-(ᶜz) / FT(7500))
        ᶠset_zero = Operators.SetBoundaryOperator(;
            bottom = Operators.SetValue(zero(FT)),
            top = Operators.SetValue(zero(FT)),
        )
        ᶠJF = @. ᶠset_zero(
            FT(1.2) * exp(-(ᶠz) / FT(7500)) * sin(FT(2π) * ᶠz / FT(15e3)) * FT(2.0),
        )
        ᶠmass_flux_ct3 = @. Geometry.Contravariant3Vector(ᶠJF / ᶠJ)
        Δt = FT(60)
        ᶜρ0 = _consistent_rho0(ᶜρ_new, ᶠmass_flux_ct3, Δt)

        # 9 tracers exercise inner chunking (F64: 4+4+1) and outer chunking of
        # more than 8 (8+1).
        ρχ0s = ntuple(9) do i
            fi = FT(i)
            @. ᶜρ0 * (FT(1e-3) + FT(2e-3) * exp(-((ᶜz - FT(1500) * fi) / FT(3000))^2))
        end
        nonnegs = (
            Val(false),
            Val(true),
            Val(true),
            Val(false),
            Val(true),
            Val(true),
            Val(false),
            Val(true),
            Val(true),
        )
        tol = FT == Float32 ? FT(5e-5) : FT(1e-11)

        for mode in (Val(:none), Val(:first_order), Val(:third_order), Val(:fct))
            ρχs_batched = map(copy, ρχ0s)
            ColumnSolvers.implicit_vertical_transport!(
                ρχs_batched,
                ᶜρ_new,
                ᶠmass_flux_ct3,
                Δt;
                order = mode,
                nonneg = nonnegs,
            )

            J_h = reshape(Array(parent(ᶜJ)), 16, :)
            for i in (1, 5, 9)
                a0 = reshape(Array(parent(ρχ0s[i])), 16, :)
                a1 = reshape(Array(parent(ρχs_batched[i])), 16, :)
                for c in axes(J_h, 2)
                    m0 = sum(Float64.(J_h[:, c]) .* Float64.(a0[:, c]))
                    m1 = sum(Float64.(J_h[:, c]) .* Float64.(a1[:, c]))
                    @test abs(m1 - m0) <= 100 * eps(FT) * abs(m0)
                end

                # Batched matches single-tracer call.
                ᶜsingle = copy(ρχ0s[i])
                ColumnSolvers.implicit_vertical_transport!(
                    ᶜsingle,
                    ᶜρ_new,
                    ᶠmass_flux_ct3,
                    Δt;
                    order = mode,
                    nonneg = nonnegs[i],
                )
                @test Array(parent(ρχs_batched[i])) ≈ Array(parent(ᶜsingle)) rtol = tol atol =
                    tol
            end
        end
    end

    @testset "positivity & monotonicity across Courant 0.1..20 ($FT)" for FT in (
        Float32,
        Float64,
    )
        cspace, fspace =
            TU.ColumnFiniteDifferenceSpaces(FT; zelem = 32, z_max = 32, context)
        ᶜz = Fields.coordinate_field(cspace).z
        ᶠz = Fields.coordinate_field(fspace).z
        ᶜρ_new = fill(one(FT), cspace)
        ᶠset_zero = Operators.SetBoundaryOperator(;
            bottom = Operators.SetValue(zero(FT)),
            top = Operators.SetValue(zero(FT)),
        )
        for cfl in (FT(0.1), FT(0.8), FT(2.5), FT(8.0), FT(20.0))
            ᶠJF = @. ᶠset_zero(cfl * sin(FT(π) * ᶠz / FT(32)))
            Δt = one(FT)
            ᶜρ0 = _consistent_rho0(ᶜρ_new, ᶠJF, Δt)
            # Ensure ρ0 > 0 by shifting ρ_new upward if needed.
            ρ_shift = max(zero(FT), -minimum(Array(parent(ᶜρ0))) + FT(0.5))
            ᶜρ_use = @. ᶜρ_new + ρ_shift
            ᶜρ0_use = _consistent_rho0(ᶜρ_use, ᶠJF, Δt)
            # Step-function profile in [0, 1].
            ᶜχ0 = @. ifelse((ᶜz >= FT(8)) & (ᶜz <= FT(16)), one(FT), zero(FT))
            ᶜρχ = @. ᶜρ0_use * ᶜχ0
            ColumnSolvers.implicit_vertical_transport!(
                ᶜρχ,
                ᶜρ_use,
                ᶠJF,
                Δt;
                order = Val(:fct),
                nonneg = Val(true),
            )
            χ_new = Array(parent(@. ᶜρχ / ᶜρ_use))
            @test minimum(χ_new) >= -20 * eps(FT)
            @test maximum(χ_new) <= one(FT) + 20 * eps(FT)
        end
    end

    @testset "3rd-order spatial convergence (:third_order and :fct)" begin
        FT = Float64
        errs_3rd = Float64[]
        errs_fct = Float64[]
        # Smooth monotone profile `χ(z) = 0.5 + 0.4 * tanh((z - 0.5) / 0.15)`
        # with exact cell averages `χ̄_k = (P(z_{k+1/2}) - P(z_{k-1/2})) / Δz`.
        # One step of `Δt = 1e-7` isolates the spatial truncation error
        # `O(Δz³)` from the backward-Euler `O(Δt)` error. The profile is
        # monotone, so `:third_order` and `:fct` both converge at 3rd order.
        w_prof = 0.15
        χ_exact_fn(z) = 0.5 + 0.4 * tanh((z - 0.5) / w_prof)
        P_exact_fn(z) = 0.5 * z + 0.4 * w_prof * log(cosh((z - 0.5) / w_prof))
        u = 1.0
        Δt = 1e-7
        for nz in (32, 64, 128)
            cspace, fspace =
                TU.ColumnFiniteDifferenceSpaces(FT; zelem = nz, z_max = 1.0, context)
            ᶜz = Fields.coordinate_field(cspace).z
            ᶠz = Fields.coordinate_field(fspace).z
            z_f = vec(Array(parent(ᶠz)))
            χ_init_h = [
                (P_exact_fn(z_f[k + 1]) - P_exact_fn(z_f[k])) / (z_f[k + 1] - z_f[k])
                for
                k in 1:nz
            ]
            tend_exact_h = [
                -u * (χ_exact_fn(z_f[k + 1]) - χ_exact_fn(z_f[k])) /
                (z_f[k + 1] - z_f[k]) for k in 1:nz
            ]

            ᶜρ = fill(1.0, cspace)
            ᶠset_zero = Operators.SetBoundaryOperator(;
                bottom = Operators.SetValue(0.0),
                top = Operators.SetValue(0.0),
            )
            ᶠu = fill(u, fspace)
            ᶠJF = @. ᶠset_zero(ᶠu)

            ᶜρχ_3rd = similar(ᶜρ)
            copyto!(parent(ᶜρχ_3rd), reshape(χ_init_h, size(parent(ᶜρχ_3rd))))
            ᶜρχ_fct = copy(ᶜρχ_3rd)

            ColumnSolvers.implicit_vertical_transport!(
                ᶜρχ_3rd,
                ᶜρ,
                ᶠJF,
                Δt;
                order = Val(:third_order),
            )
            ColumnSolvers.implicit_vertical_transport!(
                ᶜρχ_fct,
                ᶜρ,
                ᶠJF,
                Δt;
                order = Val(:fct),
                nonneg = Val(true),
            )

            # Interior cells away from the zero-flux boundary layers.
            mask_int = [0.2 < z < 0.8 for z in vec(Array(parent(ᶜz)))]
            t3 = (vec(Array(parent(ᶜρχ_3rd))) .- χ_init_h) ./ Δt
            tf = (vec(Array(parent(ᶜρχ_fct))) .- χ_init_h) ./ Δt
            e3 = sqrt(sum(abs2, t3[mask_int] .- tend_exact_h[mask_int]) / count(mask_int))
            ef = sqrt(sum(abs2, tf[mask_int] .- tend_exact_h[mask_int]) / count(mask_int))
            push!(errs_3rd, e3)
            push!(errs_fct, ef)
        end
        @test log2(errs_3rd[1] / errs_3rd[2]) > 2.85
        @test log2(errs_3rd[2] / errs_3rd[3]) > 2.92
        @test log2(errs_fct[1] / errs_fct[2]) > 2.85
        @test log2(errs_fct[2] / errs_fct[3]) > 2.92
    end

    @testset "edge cases & argument validation" begin
        FT = Float64
        cspace1, fspace1 = TU.ColumnFiniteDifferenceSpaces(FT; zelem = 1, context)
        ᶜρ1 = fill(1.5, cspace1)
        ᶜρχ1 = fill(3.0, cspace1)
        ᶠF1 = fill(0.2, fspace1)
        for mode in (Val(:none), Val(:first_order), Val(:third_order), Val(:fct))
            ᶜx = copy(ᶜρχ1)
            ColumnSolvers.implicit_vertical_transport!(ᶜx, ᶜρ1, ᶠF1, 10.0; order = mode)
            @test Array(parent(ᶜx)) == Array(parent(ᶜρχ1))
        end

        @test ColumnSolvers.implicit_vertical_transport!((), ᶜρ1, ᶠF1, 10.0) === nothing
        @test_throws ArgumentError ColumnSolvers.implicit_vertical_transport!(
            ᶜρχ1,
            ᶜρ1,
            ᶠF1,
            10.0;
            order = Val(:invalid),
        )
        @test_throws ArgumentError ColumnSolvers.implicit_vertical_transport!(
            ᶜρχ1,
            ᶜρ1,
            ᶠF1,
            10.0;
            nonneg = Val(:bad),
        )
        @test_throws ArgumentError ColumnSolvers.implicit_vertical_transport!(
            (ᶜρχ1, ᶜρχ1),
            ᶜρ1,
            ᶠF1,
            10.0;
            nonneg = (Val(true),),
        )

        # Converging vertical fluxes with c_bot = c_top = 0.5 yield ρ0 == 0 at
        # the convergence cell; FCT stays finite, nonnegative, and
        # conservative.
        for FTc in (Float32, Float64)
            cspace_c, fspace_c = TU.ColumnFiniteDifferenceSpaces(FTc; zelem = 5, context)
            ᶜρ_c = fill(FTc(1.0), cspace_c)
            ᶜJ_c = Fields.local_geometry_field(cspace_c).J
            dz_c = Array(parent(ᶜJ_c))[3]
            ᶠF_c = Fields.zeros(FTc, fspace_c)
            f_arr = Array(parent(ᶠF_c))
            f_arr[3] = FTc(0.5) * dz_c
            f_arr[4] = -FTc(0.5) * dz_c
            copyto!(parent(ᶠF_c), f_arr)
            ᶜq1 = fill(FTc(0.2), cspace_c)
            ᶜq2 = fill(FTc(0.4), cspace_c)
            m1_0 = sum(ᶜq1)
            m2_0 = sum(ᶜq2)
            ColumnSolvers.implicit_vertical_transport!(
                ᶜq1,
                ᶜρ_c,
                ᶠF_c,
                FTc(1.0);
                order = Val(:fct),
                nonneg = Val(true),
            )
            @test all(isfinite, Array(parent(ᶜq1)))
            @test minimum(Array(parent(ᶜq1))) >= zero(FTc)
            @test isapprox(sum(ᶜq1), m1_0; rtol = 100 * eps(FTc))

            ᶜq1b = fill(FTc(0.2), cspace_c)
            ColumnSolvers.implicit_vertical_transport!(
                (ᶜq1b, ᶜq2),
                ᶜρ_c,
                ᶠF_c,
                FTc(1.0);
                order = Val(:fct),
                nonneg = Val(true),
            )
            @test all(isfinite, Array(parent(ᶜq1b)))
            @test all(isfinite, Array(parent(ᶜq2)))
            @test minimum(Array(parent(ᶜq1b))) >= zero(FTc)
            @test isapprox(sum(ᶜq2), m2_0; rtol = 100 * eps(FTc))
        end
    end
end
