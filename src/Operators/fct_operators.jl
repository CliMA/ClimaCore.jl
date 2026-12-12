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
reconstruction increment `χ_f - χ_c` on interior faces (`0` on boundary faces) from a
face-valued flux `ᶠJF`, a cell-center scalar `ᶜχ`, and cell thicknesses `ᶜh` (such as
cell-center Jacobians `ᶜJ`).

Generalizes the uniform-grid third-order upwind stencil of [WickerSkamarock2002](@cite)
(eq. 4(a)) to non-uniform cell thicknesses: on a uniform grid (`h_u = h_c = h_d`),
`χ_c + Upwind3rdOrderFaceIncrementC2F(ᶠJF, ᶜχ, ᶜh)` reduces to
`(-2 χ_u + 10 χ_c + 4 χ_d) / 12`. At faces adjacent to domain boundaries where no
far-upwind cell exists, it falls back to the exact two-cell linear face increment
`h_c (χ_d - χ_c) / (h_c + h_d)`.
"""
struct Upwind3rdOrderFaceIncrementC2F <: FiniteDifferenceOperator end

return_space(::Upwind3rdOrderFaceIncrementC2F, ᶠJF, ᶜχ, ᶜh) =
    check_faces(ᶠJF) && check_centers(ᶜχ, ᶜh) && Fields.shared_space(ᶠJF)
return_eltype(::Upwind3rdOrderFaceIncrementC2F, ᶠJF, ᶜχ, ᶜh) =
    float(promote_type(eltype(ᶠJF), eltype(ᶜχ), eltype(ᶜh)))
stencil_interior_width(::Upwind3rdOrderFaceIncrementC2F, ᶠJF, ᶜχ, ᶜh) =
    ((0, 0), (-half - 1, half + 1), (-half - 1, half + 1))
reads_without_branching(::Upwind3rdOrderFaceIncrementC2F) = true
reads_neighbors(::Upwind3rdOrderFaceIncrementC2F, ᶠJF, ᶜχ, ᶜh) =
    (Val(false), Val(true), Val(true))

Base.@propagate_inbounds @noconsts stencil_value(
    op::Upwind3rdOrderFaceIncrementC2F,
    space,
    idx,
    ᶠJF,
    ᶜχ,
    ᶜh,
) = stencil_interior(op, space, idx, ᶠJF, ᶜχ, ᶜh)

Base.@propagate_inbounds function stencil_interior(
    op::Upwind3rdOrderFaceIncrementC2F,
    space,
    idx,
    ᶠJF,
    ᶜχ,
    ᶜh,
)
    FT = return_eltype(op, ᶠJF, ᶜχ, ᶜh)
    is_boundary =
        (idx == left_face_boundary_idx(space)) | (idx == right_face_boundary_idx(space))
    c_lo = left_center_boundary_idx(space)
    c_hi = right_center_boundary_idx(space)
    F = convert(FT, column_value(ᶠJF, space, idx))
    # Flow-oriented cell indices around face `idx` (`upward = F ≥ 0`):
    #   - `c`: upwind-adjacent (donor) cell
    #   - `d`: downwind-adjacent cell
    #   - `u`: far-upwind cell (one cell further upwind than `c`)
    upward = F >= zero(FT)
    i_c_raw = ifelse(upward, idx - half, idx + half)
    i_d_raw = ifelse(upward, idx + half, idx - half)
    i_u_raw = ifelse(upward, idx - half - 1, idx + half + 1)
    i_c = clamp(i_c_raw, c_lo, c_hi)
    i_d = clamp(i_d_raw, c_lo, c_hi)
    has_far_upwind = (c_lo <= i_u_raw) & (i_u_raw <= c_hi)
    i_u = ifelse(has_far_upwind, i_u_raw, i_c)

    χ_c = convert(FT, column_value(ᶜχ, space, i_c))
    χ_d = convert(FT, column_value(ᶜχ, space, i_d))
    χ_u = convert(FT, column_value(ᶜχ, space, i_u))
    h_c = convert(FT, column_value(ᶜh, space, i_c))
    h_d = convert(FT, column_value(ᶜh, space, i_d))
    # Combined thickness of the two upwind cells `u` and `c`.
    h_uc = convert(FT, column_value(ᶜh, space, i_u)) + h_c

    # `two_cell` is the exact linear face increment where no far-upwind cell `u`
    # exists; `three_cell` is the stretched-grid quadratic finite-volume
    # increment, which on a uniform grid is
    # `(-2 χ_u + 10 χ_c + 4 χ_d) / 12 - χ_c`.
    two_cell = h_c * (χ_d - χ_c) / (h_c + h_d)
    three_cell =
        (h_c / (h_uc + h_d)) *
        ((h_uc / (h_c + h_d)) * (χ_d - χ_c) + (h_d / h_uc) * (χ_c - χ_u))
    return ifelse(is_boundary, zero(FT), ifelse(has_far_upwind, three_cell, two_cell))
end

"""
    FaceCourantC2F(Δt)

Finite-difference operator computing the face Courant number
`Δt * |ᶠJF| / min(M_lo, M_hi)` on interior faces (`0` on boundary faces) from an extensive
face mass flux `ᶠJF` and extensive cell masses `ᶜmass = J * ρ`, reading `ᶜmass` once in
shared memory. The result is clipped at `floatmax(FT)`, so it is finite for a vanishing
cell mass. Used alongside `FCTCellRatios` to attenuate
antidiffusive fluxes above Courant number 1 and gate pre-transport neighbor bounds.
"""
struct FaceCourantC2F{FT} <: FiniteDifferenceOperator
    Δt::FT
end

return_space(::FaceCourantC2F, ᶠJF, ᶜmass) =
    check_faces(ᶠJF) && check_centers(ᶜmass) && Fields.shared_space(ᶠJF)
return_eltype(::FaceCourantC2F{FT}, ᶠJF, ᶜmass) where {FT} = FT
stencil_interior_width(::FaceCourantC2F, ᶠJF, ᶜmass) = ((0, 0), (-half, half))
reads_without_branching(::FaceCourantC2F) = true
reads_neighbors(::FaceCourantC2F, ᶠJF, ᶜmass) = (Val(false), Val(true))

Base.@propagate_inbounds @noconsts stencil_value(
    op::FaceCourantC2F,
    space,
    idx,
    ᶠJF,
    ᶜmass,
) = stencil_interior(op, space, idx, ᶠJF, ᶜmass)

Base.@propagate_inbounds function stencil_interior(
    op::FaceCourantC2F{FT},
    space,
    idx,
    ᶠJF,
    ᶜmass,
) where {FT}
    is_boundary =
        (idx == left_face_boundary_idx(space)) | (idx == right_face_boundary_idx(space))
    c_lo = left_center_boundary_idx(space)
    c_hi = right_center_boundary_idx(space)
    JF_f = convert(FT, column_value(ᶠJF, space, idx))
    M_lo = convert(FT, column_value(ᶜmass, space, clamp(idx - half, c_lo, c_hi)))
    M_hi = convert(FT, column_value(ᶜmass, space, clamp(idx + half, c_lo, c_hi)))
    M_min = max(min(M_lo, M_hi), floatmin(FT))
    courant = min((op.Δt * abs(JF_f)) / M_min, floatmax(FT))
    return ifelse(is_boundary, zero(FT), courant)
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
function return_eltype(::FCTCellRatios, ᶜχL, ᶜχ0, ᶜmass, ᶠA, ᶠc_face)
    FT = float(
        promote_type(eltype(ᶜχL), eltype(ᶜχ0), eltype(ᶜmass), eltype(ᶠA), eltype(ᶠc_face)),
    )
    return @NamedTuple{plus::FT, minus::FT}
end
stencil_interior_width(::FCTCellRatios, ᶜχL, ᶜχ0, ᶜmass, ᶠA, ᶠc_face) =
    ((-1, 1), (-1, 1), (0, 0), (-half, half), (-half, half))
reads_without_branching(::FCTCellRatios) = true
reads_neighbors(::FCTCellRatios, ᶜχL, ᶜχ0, ᶜmass, ᶠA, ᶠc_face) =
    (Val(true), Val(true), Val(false), Val(true), Val(true))

Base.@propagate_inbounds @noconsts stencil_value(
    op::FCTCellRatios,
    space,
    idx,
    ᶜχL,
    ᶜχ0,
    ᶜmass,
    ᶠA,
    ᶠc_face,
) = stencil_interior(op, space, idx, ᶜχL, ᶜχ0, ᶜmass, ᶠA, ᶠc_face)

Base.@propagate_inbounds function stencil_interior(
    op::FCTCellRatios{NonNeg},
    space,
    idx,
    ᶜχL,
    ᶜχ0,
    ᶜmass,
    ᶠA,
    ᶠc_face,
) where {NonNeg}
    FT = fieldtype(return_eltype(op, ᶜχL, ᶜχ0, ᶜmass, ᶠA, ᶠc_face), :plus)
    z = zero(FT)
    o = one(FT)

    km = clamped_column_index(space, idx - 1)
    kp = clamped_column_index(space, idx + 1)

    χL_km = convert(FT, column_value(ᶜχL, space, km))
    χL_k = convert(FT, column_value(ᶜχL, space, idx))
    χL_kp = convert(FT, column_value(ᶜχL, space, kp))

    χ0_km = convert(FT, column_value(ᶜχ0, space, km))
    χ0_k = convert(FT, column_value(ᶜχ0, space, idx))
    χ0_kp = convert(FT, column_value(ᶜχ0, space, kp))

    χ_max = max(χL_km, χL_k, χL_kp)
    χ_min = min(χL_km, χL_k, χL_kp)

    c_bot = convert(FT, column_value(ᶠc_face, space, idx - half))
    c_top = convert(FT, column_value(ᶠc_face, space, idx + half))
    is_sub1 = max(c_bot, c_top) <= o
    χ_max = ifelse(is_sub1, max(χ_max, χ0_km, χ0_k, χ0_kp), χ_max)
    χ_min = ifelse(is_sub1, min(χ_min, χ0_km, χ0_k, χ0_kp), χ_min)
    if NonNeg
        χ_min = max(χ_min, z)
    end

    M_k = convert(FT, column_value(ᶜmass, space, idx))
    Q_plus = M_k * max(z, χ_max - χL_k)
    Q_minus = M_k * max(z, χL_k - χ_min)

    A_bot = convert(FT, column_value(ᶠA, space, idx - half))
    A_top = convert(FT, column_value(ᶠA, space, idx + half))
    P_plus = max(z, A_bot) - min(z, A_top)
    P_minus = max(z, A_top) - min(z, A_bot)

    return (; plus = zalesak_ratio(P_plus, Q_plus), minus = zalesak_ratio(P_minus, Q_minus))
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
return_eltype(::FCTAntidiffusiveUpdate, ρ_new, ᶜχL, ᶜJ, ᶠA, ᶜR) =
    float(promote_type(eltype(ρ_new), eltype(ᶜχL), eltype(ᶜJ), eltype(ᶠA)))
stencil_interior_width(::FCTAntidiffusiveUpdate, ρ_new, ᶜχL, ᶜJ, ᶠA, ᶜR) =
    ((0, 0), (0, 0), (0, 0), (-half, half), (-1, 1))
reads_without_branching(::FCTAntidiffusiveUpdate) = true
reads_neighbors(::FCTAntidiffusiveUpdate, ρ_new, ᶜχL, ᶜJ, ᶠA, ᶜR) =
    (Val(false), Val(false), Val(false), Val(true), Val(true))

Base.@propagate_inbounds @noconsts stencil_value(
    op::FCTAntidiffusiveUpdate,
    space,
    idx,
    ρ_new,
    ᶜχL,
    ᶜJ,
    ᶠA,
    ᶜR,
) = stencil_interior(op, space, idx, ρ_new, ᶜχL, ᶜJ, ᶠA, ᶜR)

Base.@propagate_inbounds function stencil_interior(
    op::FCTAntidiffusiveUpdate,
    space,
    idx,
    ρ_new,
    ᶜχL,
    ᶜJ,
    ᶠA,
    ᶜR,
)
    FT = return_eltype(op, ρ_new, ᶜχL, ᶜJ, ᶠA, ᶜR)
    z = zero(FT)

    A_bot = convert(FT, column_value(ᶠA, space, idx - half))
    A_top = convert(FT, column_value(ᶠA, space, idx + half))

    R_m = column_value(ᶜR, space, clamped_column_index(space, idx - 1))
    R_k = column_value(ᶜR, space, idx)
    R_p = column_value(ᶜR, space, clamped_column_index(space, idx + 1))

    α_bot = ifelse(A_bot >= z, min(R_m.minus, R_k.plus), min(R_m.plus, R_k.minus))
    α_top = ifelse(A_top >= z, min(R_k.minus, R_p.plus), min(R_k.plus, R_p.minus))
    flux_diff = muladd(α_bot, A_bot, -α_top * A_top)

    ρ_k = convert(FT, column_value(ρ_new, space, idx))
    χL_k = convert(FT, column_value(ᶜχL, space, idx))
    J_k = convert(FT, column_value(ᶜJ, space, idx))
    return muladd(ρ_k, χL_k, flux_diff / J_k)
end
