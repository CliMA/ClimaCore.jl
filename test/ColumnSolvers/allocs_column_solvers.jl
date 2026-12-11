using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaCore
import ClimaCore: Fields, Spaces, Operators, Geometry, ColumnSolvers

@isdefined(TU) || include(
    joinpath(pkgdir(ClimaCore), "test", "TestUtilities", "TestUtilities.jl"),
);
import .TestUtilities as TU

# Implicit vertical diffusion, column mass-flux projection and integration, and
# implicit vertical transport of every order run without heap allocations on
# CPUs.

@testset "ColumnSolvers do not allocate" begin
    context = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())

    TU.@test_precisions FT begin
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

        ᶜρ = @. FT(1.2) * exp(-(ᶜz) / FT(7500))
        ᶠw = @. FT(15) * (FT(0.1) + exp(-(ᶠz) / FT(5000)))
        Δt = FT(120)

        # Implicit vertical diffusion (single and multi-tracer with Field BCs).
        lat = Fields.coordinate_field(hspace).lat
        bot_field = @. FT(0.1) + FT(0.05) * cosd(lat)
        top_field = @. Geometry.Covariant3Vector(FT(-1e-4) * sind(lat))
        ρχ_pair = (
            @. ᶜρ * (FT(1.5) + sin(ᶜz / FT(2500))),
        @. ᶜρ * (FT(2.0) + cos(ᶜz / FT(2500)))
        )
        TU.@test_zero_allocations ColumnSolvers.implicit_vertical_diffusion!(
            ρχ_pair[1],
            ᶜρ,
            ᶠw,
            Δt;
            bottom_flux = bot_field,
            top_flux = top_field,
        )
        TU.@test_zero_allocations ColumnSolvers.implicit_vertical_diffusion!(
            ρχ_pair,
            ᶜρ,
            ᶠw,
            Δt;
            bottom_flux = (bot_field, FT(0.1)),
            top_flux = (nothing, top_field),
        )
        ᶠjf = Fields.zeros(FT, Spaces.face_space(cspace))
        TU.@test_zero_allocations ColumnSolvers.implicit_vertical_diffusion!(
            ρχ_pair,
            ᶜρ,
            ᶠw,
            Δt;
            bottom_flux = (bot_field, FT(0.1)),
            top_flux = (nothing, top_field),
            face_flux = (ᶠjf, nothing),
        )
        TU.@test_zero_allocations ColumnSolvers.implicit_vertical_diffusion!(
            ρχ_pair,
            ᶜρ,
            ᶠw,
            Δt;
            face_flux = ᶠjf,
        )

        # Column mass-flux projection and integration (scalar and
        # Contravariant3Vector).
        ᶜD = @. FT(1e-4) * cos(ᶜz / FT(2000))
        α_field = Fields.Field(FT, hspace)
        ᶠJF_got = Fields.Field(FT, fspace)
        ᶠmass_flux_ct3 = Fields.Field(Geometry.Contravariant3Vector{FT}, fspace)
        TU.@test_zero_allocations ColumnSolvers.project_column_flux_divergence!(
            α_field,
            ᶜD,
            ᶜρ,
        )
        TU.@test_zero_allocations ColumnSolvers.integrate_column_mass_flux!(
            ᶠJF_got,
            ᶜD,
            ᶜρ,
        )
        TU.@test_zero_allocations ColumnSolvers.integrate_column_mass_flux!(
            ᶠmass_flux_ct3,
            ᶜD,
            ᶜρ,
        )

        # Implicit vertical transport of every order (single and paired
        # tracers).
        ᶠset_zero = Operators.SetBoundaryOperator(;
            bottom = Operators.SetValue(zero(FT)),
            top = Operators.SetValue(zero(FT)),
        )
        ᶠmass_flux_vel =
            @. Geometry.Contravariant3Vector(ᶠset_zero(FT(0.3) * sin(ᶠz / FT(2500))))
        for mode in (Val(:none), Val(:first_order), Val(:third_order), Val(:fct))
            TU.@test_zero_allocations ColumnSolvers.implicit_vertical_transport!(
                ρχ_pair[1],
                ᶜρ,
                ᶠmass_flux_vel,
                Δt;
                order = mode,
                nonneg = Val(true),
            )
            TU.@test_zero_allocations ColumnSolvers.implicit_vertical_transport!(
                ρχ_pair,
                ᶜρ,
                ᶠmass_flux_vel,
                Δt;
                order = mode,
                nonneg = (Val(false), Val(true)),
            )
        end
    end
end
