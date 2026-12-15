# Finite-difference operators for stretched-grid third-order upwind
# reconstruction and Zalesak FCT flux limiting in fused `foreach_column` loops.

"""
    zalesak_ratio(P, Q)

Return the Zalesak flux-correction ratio `min(1, Q / P)` of a cell with the flux
demand `P` and the capacity `Q ≥ 0`: `1` where `P ≤ 0` or `Q ≥ P`, and `Q / P`
otherwise, without branches.
"""
@inline zalesak_ratio(P, Q) = zalesak_ratio(promote(P, Q)...)
@inline zalesak_ratio(P::T, Q::T) where {T} =
    ifelse((P <= zero(T)) | (P <= Q), one(float(T)), Q / P)

"""
    Upwind3rdOrderFaceIncrementC2F()

Finite-difference operator computing the stretched-grid third-order upwind finite-volume
reconstruction increment `χ_f - χ_c` from a face-valued flux `ᶠJF`, a cell-center scalar
`ᶜχ`, and cell thicknesses `ᶜh` (such as cell-center Jacobians `ᶜJ`), where `χ_f` is the
reconstructed face value and `χ_c` the value in the upwind cell (the cell below the face where
`ᶠJF ≥ 0`, and the cell above it elsewhere).

Generalizes the uniform-grid third-order upwind stencil of [WickerSkamarock2002](@cite)
(eq. 4(a)) to non-uniform cell thicknesses: on a uniform grid (`h_u = h_c = h_d`),
`χ_c + Upwind3rdOrderFaceIncrementC2F(ᶠJF, ᶜχ, ᶜh)` reduces to
`(-2 χ_u + 10 χ_c + 4 χ_d) / 12`. Beyond the ends of the column, the values are padded by
[`Extrapolate(1)`](@ref Extrapolate) and the thicknesses by `Extrapolate()`. At the faces next
to the boundary faces, where the far-upwind cell is a ghost cell, this gives the exact
two-cell linear face increment `h_c (χ_d - χ_c) / (h_c + h_d)` on uniform grids, and a
second-order increment on stretched grids. At the boundary faces, it is the increment
reconstructed from the ghost cells.
"""
struct Upwind3rdOrderFaceIncrementC2F <: FiniteDifferenceOperator end

return_space(::Upwind3rdOrderFaceIncrementC2F, ᶠJF, ᶜχ, ᶜh) =
    check_faces(ᶠJF) && check_centers(ᶜχ, ᶜh) && Fields.shared_space(ᶠJF)

# Values and thicknesses in the two cells below and the two above each face, which hold its
# far-upwind, upwind (donor) and downwind cells for either sign of the flux. Beyond the
# ends, values are extrapolated linearly and thicknesses are those of the end cells.
@noconsts operator_broadcasted(_, ::Upwind3rdOrderFaceIncrementC2F, (ᶠJF, ᶜχ, ᶜh)) =
    stencil_broadcasted(
        ᶠJF,
        stencil_broadcasted(Stencil{-half - 1, half + 1}(Extrapolate(1)), ᶜχ),
        stencil_broadcasted(Stencil{-half - 1, half + 1}(Extrapolate()), ᶜh),
    ) do JF, χ_values, h_values
        @inline

        # The far-upwind, upwind and downwind cells u, c and d are the first three cells of
        # the window where JF >= 0 and the last three reversed elsewhere, without branches.
        window = ((χ_values...,), (h_values...,))
        ((χ_u, χ_c, χ_d), (h_u, h_c, h_d)) =
            ifelse.(JF >= zero(JF), Base.front.(window), Base.front.(reverse.(window)))
        FT = float(promote_type(typeof(JF), eltype(χ_values), eltype(h_values)))
        (χ_u, χ_c, χ_d, h_u, h_c, h_d) = convert.(FT, (χ_u, χ_c, χ_d, h_u, h_c, h_d))

        # Combined thickness of the two upwind cells `u` and `c`.
        h_uc = h_u + h_c

        # The stretched-grid quadratic finite-volume increment, which on a uniform grid is
        # `(-2 χ_u + 10 χ_c + 4 χ_d) / 12 - χ_c`.
        return (h_c / (h_uc + h_d)) *
               ((h_uc / (h_c + h_d)) * (χ_d - χ_c) + (h_d / h_uc) * (χ_c - χ_u))
    end

"""
    FaceCourantC2F(Δt)

Finite-difference operator computing the face Courant number
`Δt * |ᶠJF| / min(M_lo, M_hi)` on interior faces (`0` on boundary faces) from an extensive
face mass flux `ᶠJF` and extensive cell masses `ᶜmass = J * ρ`. The result is clipped at
`floatmax(FT)`, so it is finite for a vanishing cell mass. Used alongside `FCTCellRatios` to
attenuate antidiffusive fluxes above Courant number 1 and gate pre-transport neighbor bounds.
"""
struct FaceCourantC2F{FT} <: FiniteDifferenceOperator
    Δt::FT
end

return_space(::FaceCourantC2F, ᶠJF, ᶜmass) =
    check_faces(ᶠJF) && check_centers(ᶜmass) && Fields.shared_space(ᶠJF)

# Cells beyond an end of the column have zero mass, which gives a zero Courant number (the
# division uses a unit mass there, so that it does not overflow).
@noconsts operator_broadcasted(_, op::FaceCourantC2F, (ᶠJF, ᶜmass)) =
    stencil_broadcasted(
        op.Δt,
        ᶠJF,
        stencil_broadcasted(Stencil{-half, half}(SetValue(zero)), ᶜmass),
    ) do Δt, JF, mass_values
        @inline
        FT = typeof(Δt)
        M = min(convert.(FT, (mass_values...,))...)
        M_min = ifelse(iszero(M), one(FT), max(M, floatmin(FT)))
        return ifelse(
            iszero(M),
            zero(FT),
            min((Δt * abs(convert(FT, JF))) / M_min, floatmax(FT)),
        )
    end

"""
    FCTCellRatios{NonNeg}()

Finite-difference operator computing Zalesak [zalesak1979fully](@cite) cell flux-correction
ratios `(; plus, minus)` on cell centers from `(ᶜχL, ᶜχ0, ᶜmass, ᶠA, ᶠc_face)`: `plus`
limits the antidiffusive fluxes into a cell, and `minus` those out of it. Pre-transport neighbor bounds from `ᶜχ0` are included where
both incident faces have `ᶠc_face ≤ 1`. When `NonNeg == true`, the lower bound is clamped
to `max(χ_min, 0)`.
"""
struct FCTCellRatios{NonNeg} <: FiniteDifferenceOperator end
FCTCellRatios(::Val{NonNeg}) where {NonNeg} = FCTCellRatios{NonNeg}()

return_space(::FCTCellRatios, ᶜχL, ᶜχ0, ᶜmass, ᶠA, ᶠc_face) =
    check_centers(ᶜχL, ᶜχ0, ᶜmass) && check_faces(ᶠA, ᶠc_face) && Fields.shared_space(ᶜχL)

@noconsts operator_broadcasted(_, op::FCTCellRatios, (ᶜχL, ᶜχ0, ᶜmass, ᶠA, ᶠc_face)) =
    stencil_broadcasted(
        (op,),
        stencil_broadcasted(Stencil{-1, 1}(Extrapolate()), ᶜχL),
        stencil_broadcasted(Stencil{-1, 1}(Extrapolate()), ᶜχ0),
        ᶜmass,
        stencil_broadcasted(Stencil{-half, half}(), ᶠA),
        stencil_broadcasted(Stencil{-half, half}(), ᶠc_face),
    ) do op, χL_values, χ0_values, M, A_values, c_values
        @inline
        FT = float(
            promote_type(
                eltype(χL_values),
                eltype(χ0_values),
                typeof(M),
                eltype(A_values),
                eltype(c_values),
            ),
        )
        z = zero(FT)
        o = one(FT)

        (χL_km, χL_k, χL_kp) = convert.(FT, (χL_values...,))
        (χ0_km, χ0_k, χ0_kp) = convert.(FT, (χ0_values...,))

        χ_max = max(χL_km, χL_k, χL_kp)
        χ_min = min(χL_km, χL_k, χL_kp)

        is_sub1 = max(convert.(FT, (c_values...,))...) <= o
        χ_max = ifelse(is_sub1, max(χ_max, χ0_km, χ0_k, χ0_kp), χ_max)
        χ_min = ifelse(is_sub1, min(χ_min, χ0_km, χ0_k, χ0_kp), χ_min)
        if op isa FCTCellRatios{true}
            χ_min = max(χ_min, z)
        end

        M_k = convert(FT, M)
        Q_plus = M_k * max(z, χ_max - χL_k)
        Q_minus = M_k * max(z, χL_k - χ_min)

        (A_bot, A_top) = convert.(FT, (A_values...,))
        P_plus = max(z, A_bot) - min(z, A_top)
        P_minus = max(z, A_top) - min(z, A_bot)

        return (;
            plus = zalesak_ratio(P_plus, Q_plus),
            minus = zalesak_ratio(P_minus, Q_minus),
        )
    end

"""
    FCTAntidiffusiveUpdate()

Finite-difference operator applying the Zalesak [zalesak1979fully](@cite) limited
antidiffusive flux update `ρ_new * χL + (α_bot * A_bot - α_top * A_top) / J` on cell
centers from `(ρ_new, ᶜχL, ᶜJ, ᶠA, ᶜR)` where `ᶜR` holds the ratios of `FCTCellRatios`.
Boundary antidiffusive fluxes `ᶠA` are assumed zero.
"""
struct FCTAntidiffusiveUpdate <: FiniteDifferenceOperator end

return_space(::FCTAntidiffusiveUpdate, ρ_new, ᶜχL, ᶜJ, ᶠA, ᶜR) =
    check_centers(ρ_new, ᶜχL, ᶜJ, ᶜR) && check_faces(ᶠA) && Fields.shared_space(ᶜχL)

@noconsts operator_broadcasted(_, ::FCTAntidiffusiveUpdate, (ρ_new, ᶜχL, ᶜJ, ᶠA, ᶜR)) =
    stencil_broadcasted(
        ρ_new,
        ᶜχL,
        ᶜJ,
        stencil_broadcasted(Stencil{-half, half}(), ᶠA),
        stencil_broadcasted(Stencil{-1, 1}(Extrapolate()), ᶜR),
    ) do ρ_k, χL_k, J_k, A_values, R_values
        @inline
        FT = float(promote_type(typeof(ρ_k), typeof(χL_k), typeof(J_k), eltype(A_values)))
        z = zero(FT)

        (A_bot, A_top) = convert.(FT, (A_values...,))
        (R_m, R_k, R_p) = R_values

        α_bot = ifelse(A_bot >= z, min(R_m.minus, R_k.plus), min(R_m.plus, R_k.minus))
        α_top = ifelse(A_top >= z, min(R_k.minus, R_p.plus), min(R_k.plus, R_p.minus))
        flux_diff = muladd(α_bot, A_bot, -α_top * A_top)

        return convert(
            FT,
            muladd(convert(FT, ρ_k), convert(FT, χL_k), flux_diff / convert(FT, J_k)),
        )
    end
