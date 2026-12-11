# Implicit vertical diffusion changes the column integral `∑ J ρχ` by the
# prescribed boundary fluxes alone, preserves a constant `χ`, and agrees with a
# dense solve of the same backward-Euler system.
using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaCore
import ClimaCore: DataLayouts, Spaces, Fields, Geometry, Operators, ColumnSolvers

@isdefined(TU) || include(
    joinpath(pkgdir(ClimaCore), "test", "TestUtilities", "TestUtilities.jl"),
)
import .TestUtilities as TU

function _dense_diffusion_reference(ρχ_in, ρ, J, G, Δt, JF_bot, JF_top)
    nz = length(ρ)
    FT = typeof(Δt)
    A = zeros(Float64, nz, nz)
    b = zeros(Float64, nz)
    for k in 1:nz
        G_bot = k > 1 ? Float64(G[k]) : 0.0
        G_top = k < nz ? Float64(G[k + 1]) : 0.0
        A[k, k] = Float64(J[k]) * Float64(ρ[k]) + Float64(Δt) * (G_top + G_bot)
        k > 1 && (A[k, k - 1] = -Float64(Δt) * G_bot)
        k < nz && (A[k, k + 1] = -Float64(Δt) * G_top)
        b[k] = Float64(J[k]) * Float64(ρχ_in[k])
    end
    b[1] += Float64(Δt) * Float64(JF_bot)
    b[nz] -= Float64(Δt) * Float64(JF_top)
    χ_new = A \ b
    ρχ_out = Float64.(ρχ_in)
    for k in 1:nz
        JF_bot_k = k > 1 ? -Float64(G[k]) * (χ_new[k] - χ_new[k - 1]) : Float64(JF_bot)
        JF_top_k = k < nz ? -Float64(G[k + 1]) * (χ_new[k + 1] - χ_new[k]) : Float64(JF_top)
        ρχ_out[k] -= (Float64(Δt) / Float64(J[k])) * (JF_top_k - JF_bot_k)
    end
    return FT.(ρχ_out)
end

_face_conductance(lg, w) = lg.J * parent(lg.gⁱʲ)[end] * w

@testset "ColumnSolvers implicit vertical diffusion" begin
    device = ClimaComms.device()
    context = ClimaComms.context(device)

    @testset "1D stretched column: dense parity, conservation, BCs, nz = 1 ($FT)" for FT in
                                                                                      (
        Float32,
        Float64,
    )
        cspace, fspace =
            TU.ColumnFiniteDifferenceSpaces(FT; zelem = 14, h_scale = 5e3, context)
        ᶜz = Fields.coordinate_field(cspace).z
        ᶠz = Fields.coordinate_field(fspace).z
        ᶜJ = Fields.local_geometry_field(cspace).J
        ᶠlg = Fields.local_geometry_field(fspace)

        ᶜρ = @. FT(1.2) * exp(-(ᶜz) / FT(8000))
        ᶠw = @. FT(25) * (FT(0.2) + exp(-(ᶠz) / FT(6000)))
        ᶜρχ_init = @. ᶜρ * (FT(1.5) + sin(ᶜz / FT(3000)) + FT(0.3) * cos(ᶜz / FT(1700)))
        Δt = FT(300)

        J_h = vec(Array(parent(ᶜJ)))
        ρ_h = vec(Array(parent(ᶜρ)))
        ρχ0_h = vec(Array(parent(ᶜρχ_init)))
        G_h = vec(Array(parent(_face_conductance.(ᶠlg, ᶠw))))
        lg_bot = ClimaComms.allowscalar(device) do
            Fields.field_values(ᶠlg)[1]
        end
        lg_top = ClimaComms.allowscalar(device) do
            Fields.field_values(ᶠlg)[15]
        end

        flux_cases = (
            (nothing, nothing),
            (zero(FT), zero(FT)),
            (FT(0.75), FT(-0.25)),
            (Geometry.Covariant3Vector(FT(1e-3)), Geometry.Covariant3Vector(FT(5e-4))),
            (
                Geometry.Contravariant3Vector(FT(2e-4)),
                Geometry.Contravariant3Vector(FT(-1e-4)),
            ),
            (Geometry.WVector(FT(0.05)), Geometry.WVector(FT(0.02))),
        )

        tol = FT == Float32 ? FT(5e-5) : FT(1e-11)
        for (bf, tf) in flux_cases
            ᶜρχ = copy(ᶜρχ_init)
            ᶠjf = Fields.zeros(FT, fspace)
            ColumnSolvers.implicit_vertical_diffusion!(
                ᶜρχ,
                ᶜρ,
                ᶠw,
                Δt;
                bottom_flux = bf,
                top_flux = tf,
                face_flux = ᶠjf,
            )

            jf_bot = ColumnSolvers.extensive_face_flux(bf, lg_bot)
            jf_top = ColumnSolvers.extensive_face_flux(tf, lg_top)
            ref = _dense_diffusion_reference(ρχ0_h, ρ_h, J_h, G_h, Δt, jf_bot, jf_top)
            got = vec(Array(parent(ᶜρχ)))
            @test got ≈ ref rtol = tol atol = tol

            # The face-flux output holds the prescribed boundary fluxes, and its
            # divergence is the realized update.
            jf_h = vec(Array(parent(ᶠjf)))
            @test jf_h[1] == FT(jf_bot)
            @test jf_h[end] == FT(jf_top)
            @test got ≈ ρχ0_h .- (Δt ./ J_h) .* diff(jf_h) rtol = 20 * eps(FT)

            m0 = sum(Float64.(J_h) .* Float64.(ρχ0_h))
            m1 = sum(Float64.(J_h) .* Float64.(got))
            expected_dm = Float64(Δt) * (Float64(jf_bot) - Float64(jf_top))
            @test abs((m1 - m0) - expected_dm) <=
                  200 * eps(FT) * (abs(m0) + abs(expected_dm))
        end

        # At diffusion number Δt G / (J ρ) ≈ 530, with grid-scale structure in
        # χ, the update stays at rounding level. Without the refinement solve,
        # the Float32 error is 2e-5 with Thomas elimination and 2e-3 with PCR;
        # with it, below 1e-7.
        ᶜodd = similar(ᶜρ)
        odd_h = reshape(FT[isodd(k) ? FT(0.1) : zero(FT) for k in 1:14], :, 1)
        parent(ᶜodd) .= ClimaComms.array_type(device)(odd_h)
        ᶜρχ_rough = @. ᶜρ * (FT(1.5) + sin(ᶜz / FT(3000))) + ᶜρ * ᶜodd
        ᶠw_stiff = @. FT(1e4) * ᶠw
        G_stiff_h = vec(Array(parent(_face_conductance.(ᶠlg, ᶠw_stiff))))
        ρχ_rough_h = vec(Array(parent(ᶜρχ_rough)))
        ColumnSolvers.implicit_vertical_diffusion!(ᶜρχ_rough, ᶜρ, ᶠw_stiff, Δt)
        ref = _dense_diffusion_reference(ρχ_rough_h, ρ_h, J_h, G_stiff_h, Δt, 0, 0)
        @test vec(Array(parent(ᶜρχ_rough))) ≈ ref rtol = FT == Float32 ? 1e-6 : 1e-11

        # A constant specific scalar χ is preserved at diffusion number 10^6.
        ᶜχ_const = @. ᶜρ * FT(2.75)
        ᶠw_huge = @. FT(1e6) * ᶠw
        ColumnSolvers.implicit_vertical_diffusion!(ᶜχ_const, ᶜρ, ᶠw_huge, Δt)
        @test Array(parent(@. ᶜχ_const / ᶜρ)) ≈ fill(FT(2.75), 14) rtol = 50 * eps(FT)

        # Edge case nz == 1.
        cspace1, fspace1 = TU.ColumnFiniteDifferenceSpaces(FT; zelem = 1, context)
        ᶜρ1 = fill(FT(1.1), cspace1)
        ᶜρχ1 = fill(FT(2.2), cspace1)
        ᶠw1 = fill(FT(10), fspace1)
        ColumnSolvers.implicit_vertical_diffusion!(
            ᶜρχ1,
            ᶜρ1,
            ᶠw1,
            FT(60);
            bottom_flux = FT(0.5),
            top_flux = FT(-0.25),
        )
        J1 = vec(Array(parent(Fields.local_geometry_field(cspace1).J)))[1]
        @test vec(Array(parent(ᶜρχ1)))[1] ≈ FT(2.2) + FT(60) * FT(0.75) / J1 rtol =
            20 * eps(FT)
    end

    @testset "3D terrain sphere: multi-tracer chunking, horizontal Field BCs ($FT)" for FT in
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
        hspace = Spaces.horizontal_space(cspace)
        ᶜz = Fields.coordinate_field(cspace).z
        ᶠz = Fields.coordinate_field(fspace).z
        ᶜJ = Fields.local_geometry_field(cspace).J
        ᶠlg = Fields.local_geometry_field(fspace)

        ᶜρ = @. FT(1.2) * exp(-(ᶜz) / FT(7500))
        ᶠw = @. FT(15) * (FT(0.1) + exp(-(ᶠz) / FT(5000)))
        Δt = FT(120)

        # 9 tracers exercise inner chunking (F64: 4+4+1) and outer chunking of
        # more than 8 (8+1).
        ρχ0s = ntuple(9) do i
            fi = FT(i)
            @. ᶜρ * (FT(0.5) * fi + sin(ᶜz / FT(2500) + fi))
        end
        lat = Fields.coordinate_field(hspace).lat
        bot_field = @. FT(0.1) + FT(0.05) * cosd(lat)
        top_field = @. Geometry.Covariant3Vector(FT(-1e-4) * sind(lat))
        bot_bcs = (
            nothing,
            FT(0.2),
            bot_field,
            Geometry.Covariant3Vector(FT(2e-4)),
            nothing,
            FT(-0.1),
            bot_field,
            nothing,
            FT(0.05),
        )
        top_bcs = (
            nothing,
            FT(-0.05),
            top_field,
            nothing,
            FT(0.1),
            top_field,
            nothing,
            FT(0.02),
            nothing,
        )

        # The batched multi-tracer solve agrees with single-tracer solves.
        # Tracers 1 and 5 add their face fluxes to `ᶠjf_a`, tracer 9 (second
        # outer batch) to `ᶠjf_b`, and the others have no flux output.
        ρχs_batched = map(copy, ρχ0s)
        ᶠjf_a = Fields.zeros(FT, fspace)
        ᶠjf_b = Fields.zeros(FT, fspace)
        jf_outs =
            (ᶠjf_a, nothing, nothing, nothing, ᶠjf_a, nothing, nothing, nothing, ᶠjf_b)
        ColumnSolvers.implicit_vertical_diffusion!(
            ρχs_batched,
            ᶜρ,
            ᶠw,
            Δt;
            bottom_flux = bot_bcs,
            top_flux = top_bcs,
            face_flux = jf_outs,
        )
        tol = FT == Float32 ? FT(5e-5) : FT(1e-11)
        ᶠjf_a_ref = Fields.zeros(FT, fspace)
        ᶠjf_b_ref = Fields.zeros(FT, fspace)
        jf_refs = (
            ᶠjf_a_ref, nothing, nothing, nothing, ᶠjf_a_ref, nothing, nothing, nothing,
            ᶠjf_b_ref,
        )
        for i in 1:9
            ᶜsingle = copy(ρχ0s[i])
            ColumnSolvers.implicit_vertical_diffusion!(
                ᶜsingle,
                ᶜρ,
                ᶠw,
                Δt;
                bottom_flux = bot_bcs[i],
                top_flux = top_bcs[i],
                face_flux = jf_refs[i],
            )
            @test Array(parent(ρχs_batched[i])) ≈ Array(parent(ᶜsingle)) rtol = tol atol =
                tol
        end
        jf_scale = maximum(abs, Array(parent(ᶠjf_a_ref)))
        @test jf_scale > 0
        @test Array(parent(ᶠjf_a)) ≈ Array(parent(ᶠjf_a_ref)) rtol = tol atol =
            tol * jf_scale
        @test Array(parent(ᶠjf_b)) ≈ Array(parent(ᶠjf_b_ref)) rtol = tol atol =
            tol * jf_scale

        # One accumulator for all tracers of a tuple receives the sum of their
        # fluxes, and adds to its content on every call.
        ρχ_pair = (copy(ρχ0s[1]), copy(ρχ0s[5]))
        ᶠjf_sum = copy(ᶠjf_a_ref)
        ColumnSolvers.implicit_vertical_diffusion!(
            ρχ_pair,
            ᶜρ,
            ᶠw,
            Δt;
            bottom_flux = (bot_bcs[1], bot_bcs[5]),
            top_flux = (top_bcs[1], top_bcs[5]),
            face_flux = ᶠjf_sum,
        )
        @test Array(parent(ᶠjf_sum)) ≈ 2 .* Array(parent(ᶠjf_a_ref)) rtol = tol atol =
            tol * jf_scale
        @test_throws ArgumentError ColumnSolvers.implicit_vertical_diffusion!(
            copy(ρχ0s[1]),
            ᶜρ,
            ᶠw,
            Δt;
            face_flux = copy(ᶜρ),
        )

        # Empty tuple is a no-op; mismatched arguments throw ArgumentError.
        @test ColumnSolvers.implicit_vertical_diffusion!((), ᶜρ, ᶠw, Δt) === nothing
        @test_throws ArgumentError ColumnSolvers.implicit_vertical_diffusion!(
            (copy(ρχ0s[1]), copy(ρχ0s[2])),
            ᶜρ,
            ᶠw,
            Δt;
            bottom_flux = (nothing,),
        )
        @test_throws ArgumentError ColumnSolvers.implicit_vertical_diffusion!(
            copy(ρχ0s[1]),
            ᶠw,
            ᶠw,
            Δt,
        )
    end
end
