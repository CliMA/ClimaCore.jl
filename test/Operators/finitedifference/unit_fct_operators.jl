# The stretched-grid third-order upwind increment reconstructs the face values
# of a cell-averaged quadratic exactly away from boundaries, and the Zalesak FCT
# update conserves `∑ J ρχ` and keeps a nonnegative tracer nonnegative.
using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaCore
import ClimaCore: DataLayouts, Spaces, Fields, Geometry, Operators

@isdefined(TU) || include(
    joinpath(pkgdir(ClimaCore), "test", "TestUtilities", "TestUtilities.jl"),
)
import .TestUtilities as TU

function _fct_fused_step!(
    ᶜρχ_out,
    ᶜχL,
    ᶜχ0,
    ᶜρ_new,
    ᶜJ,
    ᶠJF,
    ᶠdt_JF_wC,
    ᶠc_face,
    ::Val{NN},
) where {NN}
    DataLayouts.foreach_column(
        ᶜρχ_out,
        ᶜχL,
        ᶜχ0,
        ᶜρ_new,
        ᶜJ,
        ᶠJF,
        ᶠdt_JF_wC,
        ᶠc_face;
        mask = Spaces.get_mask(axes(ᶜχL)),
    ) do ᶜρχ_out, ᶜχL, ᶜχ0, ᶜρ_new, ᶜJ, ᶠJF, ᶠdt_JF_wC, ᶠc_face
        ᶠupw3 = Operators.Upwind3rdOrderFaceIncrementC2F()
        ᶜfct_ratios = Operators.FCTCellRatios{NN}()
        ᶜfct_update = Operators.FCTAntidiffusiveUpdate()
        ᶜmass = @. ᶜJ * ᶜρ_new
        ᶠA = @. ᶠdt_JF_wC * ᶠupw3(ᶠJF, ᶜχL, ᶜJ)
        ᶜR = @. ᶜfct_ratios(ᶜχL, ᶜχ0, ᶜmass, ᶠA, ᶠc_face)
        @. ᶜρχ_out = ᶜfct_update(ᶜρ_new, ᶜχL, ᶜJ, ᶠA, ᶜR)
        return nothing
    end
end

@testset "Operators FCT & stretched upwind3" begin
    device = ClimaComms.device()
    context = ClimaComms.context(device)

    @testset "Upwind3rdOrderFaceIncrementC2F exact quadratic on stretched 1D grid ($FT)" for FT in
                                                                                             (
        Float32,
        Float64,
    )
        cspace, fspace =
            TU.ColumnFiniteDifferenceSpaces(FT; zelem = 24, h_scale = 4e3, context)
        ᶜJ = Fields.local_geometry_field(cspace).J
        ᶠz = Fields.coordinate_field(fspace).z
        z_f = vec(Array(parent(ᶠz)))
        nz = length(z_f) - 1

        # Cell-averaged quadratic p(z) = a + b z + c z^2, with primitive
        # P(z) = a z + b/2 z^2 + c/3 z^3.
        a, b, c = FT(1.5), FT(-2e-4), FT(3e-8)
        P(z) = a * z + (b / 2) * z^2 + (c / 3) * z^3
        p_val(z) = a + b * z + c * z^2
        χ_cell_h = FT[(P(z_f[k + 1]) - P(z_f[k])) / (z_f[k + 1] - z_f[k]) for k in 1:nz]
        ᶜχ = similar(ᶜJ)
        copyto!(parent(ᶜχ), reshape(χ_cell_h, size(parent(ᶜχ))))

        ᶠupw3 = Operators.Upwind3rdOrderFaceIncrementC2F()
        tol = FT == Float32 ? FT(5e-5) : FT(1e-11)

        # Upward flux: interior faces f = 3:nz have a far-upwind neighbor, so
        # the quadratic is exact.
        ᶠJF_pos = fill(FT(1), fspace)
        ᶠΔ_pos = @. ᶠupw3(ᶠJF_pos, ᶜχ, ᶜJ)
        Δ_pos_h = vec(Array(parent(ᶠΔ_pos)))
        @test Δ_pos_h[1] == zero(FT)
        @test Δ_pos_h[nz + 1] == zero(FT)
        for f in 3:nz
            @test χ_cell_h[f - 1] + Δ_pos_h[f] ≈ p_val(z_f[f]) rtol = tol atol = tol
        end
        # Boundary-adjacent face f = 2 uses 2-cell linear reconstruction.
        J_h = vec(Array(parent(ᶜJ)))
        @test Δ_pos_h[2] ≈ J_h[1] * (χ_cell_h[2] - χ_cell_h[1]) / (J_h[1] + J_h[2]) rtol =
            tol

        # Downward flux: interior faces f = 2:(nz - 1) have a far-upwind
        # neighbor.
        ᶠJF_neg = fill(FT(-1), fspace)
        ᶠΔ_neg = @. ᶠupw3(ᶠJF_neg, ᶜχ, ᶜJ)
        Δ_neg_h = vec(Array(parent(ᶠΔ_neg)))
        @test Δ_neg_h[1] == zero(FT)
        @test Δ_neg_h[nz + 1] == zero(FT)
        for f in 2:(nz - 1)
            @test χ_cell_h[f] + Δ_neg_h[f] ≈ p_val(z_f[f]) rtol = tol atol = tol
        end

        # Constant field has zero increment everywhere.
        ᶜconst = fill(FT(3.25), cspace)
        @test all(iszero, Array(parent(@. ᶠupw3(ᶠJF_pos, ᶜconst, ᶜJ))))
        @test all(iszero, Array(parent(@. ᶠupw3(ᶠJF_neg, ᶜconst, ᶜJ))))

        # With nz == 1, both faces are boundary faces and return zero.
        cspace1, fspace1 = TU.ColumnFiniteDifferenceSpaces(FT; zelem = 1, context)
        ᶠJF1 = fill(FT(1), fspace1)
        ᶜχ1 = fill(FT(2), cspace1)
        ᶜJ1 = Fields.local_geometry_field(cspace1).J
        ᶠΔ1 = @. ᶠupw3(ᶠJF1, ᶜχ1, ᶜJ1)
        @test all(iszero, Array(parent(ᶠΔ1)))
    end

    @testset "FCTCellRatios & FCTAntidiffusiveUpdate: conservation and bounds ($FT)" for FT in
                                                                                         (
        Float32,
        Float64,
    )
        cspace = TU.CenterExtrudedFiniteDifferenceSpace(FT; zelem = 16, helem = 2, context)
        fspace = Spaces.face_space(cspace)
        ᶜz = Fields.coordinate_field(cspace).z
        ᶠz = Fields.coordinate_field(fspace).z
        ᶜJ = Fields.local_geometry_field(cspace).J

        ᶜρ_new = @. FT(1.2) * exp(-(ᶜz) / FT(8000))
        ᶜχL = @. max(zero(FT), sin(ᶜz / FT(1500)))
        ᶜχ0 = @. max(zero(FT), cos(ᶜz / FT(1700)))
        ᶠset_zero = Operators.SetBoundaryOperator(;
            bottom = Operators.SetValue(zero(FT)),
            top = Operators.SetValue(zero(FT)),
        )
        ᶠJF = @. ᶠset_zero(FT(0.4) * sin(ᶠz / FT(2000)))
        ᶠc_face = @. abs(ᶠJF) * FT(2)
        ᶠdt_JF_wC = @. FT(10) * ᶠJF * ifelse(ᶠc_face > one(FT), inv(ᶠc_face), one(FT))
        ᶜρχ_out = similar(ᶜχL)

        _fct_fused_step!(ᶜρχ_out, ᶜχL, ᶜχ0, ᶜρ_new, ᶜJ, ᶠJF, ᶠdt_JF_wC, ᶠc_face, Val(true))

        # Conservation: ∑ J (ρχ_out) == ∑ J (ρ_new * χL) per column.
        J_h = reshape(Array(parent(ᶜJ)), 16, :)
        ρ_h = reshape(Array(parent(ᶜρ_new)), 16, :)
        χL_h = reshape(Array(parent(ᶜχL)), 16, :)
        out_h = reshape(Array(parent(ᶜρχ_out)), 16, :)
        for c in axes(J_h, 2)
            m_in = sum(Float64.(J_h[:, c]) .* Float64.(ρ_h[:, c]) .* Float64.(χL_h[:, c]))
            m_out = sum(Float64.(J_h[:, c]) .* Float64.(out_h[:, c]))
            @test abs(m_out - m_in) <= 50 * eps(FT) * max(abs(m_in), one(Float64))
        end
        # Nonnegativity with Val(true).
        @test minimum(out_h) >= -10 * eps(FT)
    end
end
