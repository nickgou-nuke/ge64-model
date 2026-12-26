# SPDX-License-Identifier: Apache-2.0
"""
    Collective5DCH

Clean-room 5D Collective Hamiltonian (5DCH) pipeline for triaxial nuclear
quadrupole-rotational dynamics in `(beta2, gamma)` with Inglis-Belyaev cranking
inertias, Pauli-Podolsky metric volume weighting, covariant weak-form
vibrational kinetic energy, and D2-symmetric coupled-K rotor diagonalization.

Stdlib-only (Julia 1.10.5+ compatible).
"""
module Collective5DCH

using LinearAlgebra

export CollectiveGridPoint,
       CollectiveInertiaSurface,
       Collective5DCHResult,
       inglis_belyaev_inertias,
       dual_fam_2qp_inertias,
       build_5dch_surface,
       build_microscopic_5dch_surface,
       build_default_5dch_surface,
       solve_5dch_2d,
       compute_5dch_be2,
       QuadrupoleMesh2D,
       FiveDCHGridPoint,
       FiveDCHSolution,
       DualFreq,
       default_5dch_hamiltonian_context,
       dikin_schur_pes_point,
       dual_fam_mass_and_inertia,
       solve_5dch_bohr_hamiltonian

# ---------------------------------------------------------------------------
# Frozen Public Data Structures
# ---------------------------------------------------------------------------

struct CollectiveGridPoint
    beta2::Float64
    gamma_deg::Float64
    V_pes::Float64
    B_bb::Float64
    B_bg::Float64
    B_gg::Float64
    B_00::Float64
    B_02::Float64
    B_22::Float64
    J1::Float64
    J2::Float64
    J3::Float64
    D_vib::Float64
    w_vol::Float64
end

struct CollectiveInertiaSurface
    beta2_grid::Vector{Float64}
    gamma_deg_grid::Vector{Float64}
    points::Matrix{CollectiveGridPoint}
    Q0_scale::Float64
end

struct Collective5DCHResult
    spins::Vector{Int}
    energies_by_spin::Dict{Int,Vector{Float64}}
    E_gs::Float64
    wavefunctions::Dict{Int,Matrix{Float64}}
    be2_2p_to_0p_Wu::Float64
    be2_4p_to_2p_Wu::Float64
    R42::Float64
    min_D_vib::Float64
    min_J_kappa::Float64
    kinetic_psd_min_eig::Float64
end

# ---------------------------------------------------------------------------
# Internal Linear Algebra, Clebsch-Gordan, and Spin Helpers
# ---------------------------------------------------------------------------

function _clebsch_gordan(j1::Real, m1::Real, j2::Real, m2::Real, J::Real, M::Real)::Float64
    abs(m1 + m2 - M) > 1e-9 && return 0.0
    a1 = round(Int, 2.0 * Float64(j1))
    a2 = round(Int, 2.0 * Float64(j2))
    aJ = round(Int, 2.0 * Float64(J))
    b1 = round(Int, 2.0 * Float64(m1))
    b2 = round(Int, 2.0 * Float64(m2))
    bM = round(Int, 2.0 * Float64(M))

    (abs(b1) > a1 || abs(b2) > a2 || abs(bM) > aJ) && return 0.0
    (aJ < abs(a1 - a2) || aJ > a1 + a2) && return 0.0
    isodd(a1 + a2 - aJ) && return 0.0
    (isodd(a1 - b1) || isodd(a2 - b2) || isodd(aJ - bM)) && return 0.0

    fac(n::Int) = factorial(big(n))
    t1 = (a1 + a2 - aJ) ÷ 2
    t2 = (a1 - a2 + aJ) ÷ 2
    t3 = (-a1 + a2 + aJ) ÷ 2
    t4 = (a1 + a2 + aJ) ÷ 2 + 1
    pref1 = sqrt(Float64(big(aJ + 1) * fac(t1) * fac(t2) * fac(t3)) / Float64(fac(t4)))

    s1p, s1m = (a1 + b1) ÷ 2, (a1 - b1) ÷ 2
    s2p, s2m = (a2 + b2) ÷ 2, (a2 - b2) ÷ 2
    sJp, sJm = (aJ + bM) ÷ 2, (aJ - bM) ÷ 2
    pref2 = sqrt(Float64(fac(s1p) * fac(s1m) * fac(s2p) * fac(s2m) * fac(sJp) * fac(sJm)))

    c1 = (aJ - a2 + b1) ÷ 2
    c2 = (aJ - a1 - b2) ÷ 2
    kmin = max(0, -c1, -c2)
    kmax = min(t1, s1m, s2p)
    acc = 0.0
    for k in kmin:kmax
        denom = fac(k) * fac(t1 - k) * fac(s1m - k) * fac(s2p - k) * fac(c1 + k) * fac(c2 + k)
        acc += (isodd(k) ? -1.0 : 1.0) / Float64(denom)
    end
    return pref1 * pref2 * acc
end

function _spin_matrices_real(s::Real)
    two_s = round(Int, 2.0 * Float64(s))
    N = two_s + 1
    ms = Float64[-0.5 * two_s + (i - 1) for i in 1:N]
    s_val = 0.5 * two_s
    Jp = zeros(Float64, N, N)
    @inbounds for i in 1:(N - 1)
        m = ms[i]
        Jp[i + 1, i] = sqrt(max(0.0, s_val * (s_val + 1.0) - m * (m + 1.0)))
    end
    Jm = Matrix(transpose(Jp))
    Jx = 0.5 .* (Jp .+ Jm)
    Jy_im = -0.5 .* (Jp .- Jm) # J_2 = -i * Jy_im
    Jz = Matrix(Diagonal(ms))
    return (; Jx, Jy_im, Jz, Jp, Jm, ms, N, s = s_val)
end

function _d2_rotor_basis(I_spin::Int)
    ops = _spin_matrices_real(Float64(I_spin))
    # J1^2 = Jx^2, J2^2 = (-i Jy_im)^2 = -Jy_im^2, J3^2 = Jz^2
    J1_sq_full = 0.5 .* (ops.Jx * ops.Jx .+ transpose(ops.Jx * ops.Jx))
    J2_sq_full = -0.5 .* (ops.Jy_im * ops.Jy_im .+ transpose(ops.Jy_im * ops.Jy_im))
    J3_sq_full = ops.Jz * ops.Jz

    Ks = Int[]
    cols = Vector{Vector{Float64}}()
    s_par = iseven(I_spin) ? 1.0 : -1.0
    offset = I_spin + 1

    for K in 0:2:I_spin
        if K == 0
            if iseven(I_spin)
                v = zeros(Float64, 2 * I_spin + 1)
                v[offset] = 1.0
                push!(Ks, K)
                push!(cols, v)
            end
        else
            v = zeros(Float64, 2 * I_spin + 1)
            v[offset + K] = inv(sqrt(2.0))
            v[offset - K] = s_par * inv(sqrt(2.0))
            push!(Ks, K)
            push!(cols, v)
        end
    end

    n_K = length(Ks)
    if n_K == 0
        return Ks, zeros(Float64, 0, 0), zeros(Float64, 0, 0), zeros(Float64, 0, 0)
    end
    P = hcat(cols...)
    J1_sq = Symmetric(P' * J1_sq_full * P) |> Matrix
    J2_sq = Symmetric(P' * J2_sq_full * P) |> Matrix
    J3_sq = Symmetric(P' * J3_sq_full * P) |> Matrix
    return Ks, J1_sq, J2_sq, J3_sq
end

function _default_Z_for_A(A_mass::Int)::Int
    A_mass <= 64 && return max(1, A_mass ÷ 2)
    return clamp(round(Int, Float64(A_mass) / (2.0 + 0.019 * Float64(A_mass - 64)^(2.0 / 3.0))), 1, A_mass - 1)
end

# ---------------------------------------------------------------------------
# 1. Inglis-Belyaev Cranking Inertias & Moments of Inertia
# ---------------------------------------------------------------------------

"""
    inglis_belyaev_inertias(E_qp, U, V, Q20, Q22, J1_op, J2_op, J3_op, beta2, gamma_deg; Q0_scale=1.0, V_pes=0.0) -> CollectiveGridPoint

Computes the 6 collective vibrational mass parameters `(B_bb, B_bg, B_gg, B_00, B_02, B_22)`
and 3 rotational moments of inertia `(J1, J2, J3)` via Inglis-Belyaev perturbative cranking,
together with the metric determinant `D_vib = B_bb * B_gg - B_bg^2 > 0` and Pauli-Podolsky
volume weight `w_vol = beta2 * sqrt(D_vib) * sqrt(J1 * J2 * J3)`.

Automatically supports both full HFB Bogoliubov `(U, V)` satisfying `U^T V + V^T U = 0`
and canonical BCS `(U, V)` matrices.
"""
function inglis_belyaev_inertias(
    E_qp::AbstractVector{<:Real},
    U::AbstractMatrix,
    V::AbstractMatrix,
    Q20::AbstractMatrix,
    Q22::AbstractMatrix,
    J1_op::AbstractMatrix,
    J2_op::AbstractMatrix,
    J3_op::AbstractMatrix,
    beta2::Real,
    gamma_deg::Real;
    Q0_scale::Real=1.0,
    V_pes::Real=0.0,
)::CollectiveGridPoint
    M = length(E_qp)
    size(U, 2) == M && size(V, 2) == M ||
        throw(DimensionMismatch("U and V column count must match length(E_qp)=$M"))
    size(U, 1) == size(Q20, 1) && size(Q20, 1) == size(Q20, 2) ||
        throw(DimensionMismatch("Operator dimensions must match row count of U, V"))

    E_vec = Float64.(E_qp)
    Uc = ComplexF64.(U)
    Vc = ComplexF64.(V)

    # Detect whether (U, V) satisfies full HFB fermionic antisymmetry U^T V + V^T U = 0
    # vs positive/canonical BCS-like (U, V) without explicit time-reversal signs in V.
    uv_anti = norm(transpose(Uc) * Vc .+ transpose(Vc) * Uc)
    uv_norm = max(1e-15, norm(Uc) * norm(Vc))
    is_full_hfb = (uv_anti <= 1e-6 * uv_norm)

    Q20_c = ComplexF64.(Q20)
    Q22_c = ComplexF64.(Q22)
    J1_c = ComplexF64.(J1_op)
    J2_c = ComplexF64.(J2_op)
    J3_c = ComplexF64.(J3_op)

    if is_full_hfb
        # Standard antisymmetric HFB 2qp transition matrix F^{20} = U^dagger F V^* - V^dagger F^T U^*
        Q0_20 = Uc' * Q20_c * conj(Vc) .- Vc' * transpose(Q20_c) * conj(Uc)
        Q2_20 = Uc' * Q22_c * conj(Vc) .- Vc' * transpose(Q22_c) * conj(Uc)
        J1_20 = Uc' * J1_c * conj(Vc) .- Vc' * transpose(J1_c) * conj(Uc)
        J2_20 = Uc' * J2_c * conj(Vc) .- Vc' * transpose(J2_c) * conj(Uc)
        J3_20 = Uc' * J3_c * conj(Vc) .- Vc' * transpose(J3_c) * conj(Uc)
    else
        # Canonical BCS-like (U, V): time-even Q gets (u_k v_l + v_k u_l),
        # time-odd J gets (u_k v_l - v_k u_l).
        Q0_20 = Uc' * Q20_c * conj(Vc) .+ Vc' * Q20_c * conj(Uc)
        Q2_20 = Uc' * Q22_c * conj(Vc) .+ Vc' * Q22_c * conj(Uc)
        J1_20 = Uc' * J1_c * conj(Vc) .- Vc' * J1_c * conj(Uc)
        J2_20 = Uc' * J2_c * conj(Vc) .- Vc' * J2_c * conj(Uc)
        J3_20 = Uc' * J3_c * conj(Vc) .- Vc' * J3_c * conj(Uc)
    end

    M1 = zeros(Float64, 2, 2)
    M3 = zeros(Float64, 2, 2)
    J1_val = 0.0
    J2_val = 0.0
    J3_val = 0.0

    # Unified one-pair cranking sums (matching FiveDCHPipeline.dual_fam_mass_and_inertia):
    #   M_{-k}^{mu,nu} = sum_{a < b} Re(Q_mu^{20}[a,b]^* Q_nu^{20}[a,b]) / (E_a + E_b)^k
    #                  + [0.5 * sum_a Re(Q_mu^{20}[a,a]^* Q_nu^{20}[a,a]) / (2 E_a)^k  if !is_full_hfb]
    #   J_kappa = 2 * sum_{a < b} |J_kappa^{20}[a,b]|^2 / (E_a + E_b)
    @inbounds for a in 1:M
        Ea = E_vec[a]
        for b in (a + 1):M
            Esum = max(Ea + E_vec[b], 1e-8)
            invE1 = 1.0 / Esum
            invE3 = invE1 * invE1 * invE1

            q0 = Q0_20[a, b]
            q2 = Q2_20[a, b]
            q00 = real(conj(q0) * q0)
            q02 = real(conj(q0) * q2)
            q22 = real(conj(q2) * q2)

            M1[1, 1] += q00 * invE1
            M1[1, 2] += q02 * invE1
            M1[2, 2] += q22 * invE1

            M3[1, 1] += q00 * invE3
            M3[1, 2] += q02 * invE3
            M3[2, 2] += q22 * invE3

            J1_val += 2.0 * abs2(J1_20[a, b]) * invE1
            J2_val += 2.0 * abs2(J2_20[a, b]) * invE1
            J3_val += 2.0 * abs2(J3_20[a, b]) * invE1
        end
    end

    if !is_full_hfb
        # Canonical BCS Kramers-pair diagonal contribution (k = \bar{k}) carries exact 0.5 weight
        # relative to the off-diagonal a < b pair sum.
        @inbounds for a in 1:M
            Esum = max(2.0 * E_vec[a], 1e-8)
            invE1 = 1.0 / Esum
            invE3 = invE1 * invE1 * invE1

            q0 = Q0_20[a, a]
            q2 = Q2_20[a, a]
            q00 = 0.5 * real(conj(q0) * q0)
            q02 = 0.5 * real(conj(q0) * q2)
            q22 = 0.5 * real(conj(q2) * q2)

            M1[1, 1] += q00 * invE1
            M1[1, 2] += q02 * invE1
            M1[2, 2] += q22 * invE1

            M3[1, 1] += q00 * invE3
            M3[1, 2] += q02 * invE3
            M3[2, 2] += q22 * invE3
        end
    end
    M1[2, 1] = M1[1, 2]
    M3[2, 1] = M3[1, 2]

    # Symmetrize & safely regularize only if degenerate/near-singular
    M1s = Symmetric(M1)
    M3s = Symmetric(M3)
    evals_M1 = eigvals(M1s)
    max_M1 = max(1e-12, maximum(evals_M1))
    reg_M1 = evals_M1[1] <= 1e-11 * max_M1 ? (1e-11 * max_M1 - evals_M1[1] + 1e-12) : 0.0
    M1_reg = Symmetric(M1 .+ reg_M1 .* Matrix{Float64}(I, 2, 2))
    M1_inv = inv(M1_reg)

    # Unified Bohr-Belyaev collective mass tensor: B_Q = 0.5 * M_{-1}^{-1} M_{-3} M_{-1}^{-1}
    B_Q = Symmetric(0.5 .* (M1_inv * Matrix(M3s) * M1_inv)) |> Matrix
    evals_BQ = eigvals(Symmetric(B_Q))
    if evals_BQ[1] <= 1e-12 * max(1.0, evals_BQ[2])
        shift = 1e-12 * max(1.0, evals_BQ[2]) - evals_BQ[1] + 1e-12
        B_Q[1, 1] += shift
        B_Q[2, 2] += shift
    end

    B_00 = B_Q[1, 1]
    B_02 = B_Q[1, 2]
    B_22 = B_Q[2, 2]

    g_deg = Float64(gamma_deg)
    g_rad = deg2rad(g_deg)
    cg, sg = cos(g_rad), sin(g_rad)
    R = [cg -sg; sg cg]
    q0s2 = Float64(Q0_scale)^2
    B_vib = q0s2 .* (transpose(R) * B_Q * R)
    B_vib = 0.5 .* (B_vib .+ transpose(B_vib))

    B_bb = B_vib[1, 1]
    B_bg = B_vib[1, 2]
    B_gg = B_vib[2, 2]
    D_vib = B_bb * B_gg - B_bg^2
    if D_vib <= 0.0
        eps_d = 1e-12 * max(1.0, B_bb + B_gg)
        B_bb += eps_d
        B_gg += eps_d
        D_vib = B_bb * B_gg - B_bg^2
    end

    # Guarantee strict positivity on open triaxial sextant 0 < gamma_deg < 60
    if 0.0 < g_deg < 60.0
        s3g2 = sin(3.0 * g_rad)^2
        j_floor = 1e-12 * max(s3g2, 1e-6)
        J1_val = max(J1_val, j_floor)
        J2_val = max(J2_val, j_floor)
        J3_val = max(J3_val, j_floor)
    else
        J1_val = max(J1_val, 0.0)
        J2_val = max(J2_val, 0.0)
        J3_val = max(J3_val, 0.0)
    end

    b2 = Float64(beta2)
    w_vol = abs(b2) * sqrt(max(0.0, D_vib)) * sqrt(max(0.0, J1_val * J2_val * J3_val))

    return CollectiveGridPoint(
        b2, g_deg, Float64(V_pes),
        B_bb, B_bg, B_gg,
        B_00, B_02, B_22,
        J1_val, J2_val, J3_val,
        D_vib, w_vol,
    )
end

"""
    dual_fam_2qp_inertias(E_qp, U, V, Q20, Q22, J1_op, J2_op, J3_op, beta2, gamma_deg; Q0_scale=1.0, V_pes=0.0)

Computes cranking vibrational mass parameters and rotational moments of inertia via
Dual-FAM nilpotent automatic differentiation (`DualFreq` on `(E_a + E_b)^2 - eta`,
`eta^2 = 0`), exposing the polarizability moments `(M_minus1, M_minus3, fam_res)`
alongside the `CollectiveGridPoint`.
"""
function dual_fam_2qp_inertias(
    E_qp::AbstractVector{<:Real},
    U::AbstractMatrix,
    V::AbstractMatrix,
    Q20::AbstractMatrix,
    Q22::AbstractMatrix,
    J1_op::AbstractMatrix,
    J2_op::AbstractMatrix,
    J3_op::AbstractMatrix,
    beta2::Real,
    gamma_deg::Real;
    Q0_scale::Real=1.0,
    V_pes::Real=0.0,
)
    M = length(E_qp)
    size(U, 2) == M && size(V, 2) == M ||
        throw(DimensionMismatch("U and V column count must match length(E_qp)=$M"))
    size(U, 1) == size(Q20, 1) && size(Q20, 1) == size(Q20, 2) ||
        throw(DimensionMismatch("Operator dimensions must match row count of U, V"))

    E_vec = Float64.(E_qp)
    Uc = ComplexF64.(U)
    Vc = ComplexF64.(V)

    uv_anti = norm(transpose(Uc) * Vc .+ transpose(Vc) * Uc)
    uv_norm = max(1e-15, norm(Uc) * norm(Vc))
    is_full_hfb = (uv_anti <= 1e-6 * uv_norm)

    Q20_c = ComplexF64.(Q20)
    Q22_c = ComplexF64.(Q22)
    J1_c = ComplexF64.(J1_op)
    J2_c = ComplexF64.(J2_op)
    J3_c = ComplexF64.(J3_op)

    if is_full_hfb
        Q0_20 = Uc' * Q20_c * conj(Vc) .- Vc' * transpose(Q20_c) * conj(Uc)
        Q2_20 = Uc' * Q22_c * conj(Vc) .- Vc' * transpose(Q22_c) * conj(Uc)
        J1_20 = Uc' * J1_c * conj(Vc) .- Vc' * transpose(J1_c) * conj(Uc)
        J2_20 = Uc' * J2_c * conj(Vc) .- Vc' * transpose(J2_c) * conj(Uc)
        J3_20 = Uc' * J3_c * conj(Vc) .- Vc' * transpose(J3_c) * conj(Uc)
    else
        Q0_20 = Uc' * Q20_c * conj(Vc) .+ Vc' * Q20_c * conj(Uc)
        Q2_20 = Uc' * Q22_c * conj(Vc) .+ Vc' * Q22_c * conj(Uc)
        J1_20 = Uc' * J1_c * conj(Vc) .- Vc' * J1_c * conj(Uc)
        J2_20 = Uc' * J2_c * conj(Vc) .- Vc' * J2_c * conj(Uc)
        J3_20 = Uc' * J3_c * conj(Vc) .- Vc' * J3_c * conj(Uc)
    end

    M1 = zeros(Float64, 2, 2)
    M3 = zeros(Float64, 2, 2)
    M1_ref = zeros(Float64, 2, 2)
    M3_ref = zeros(Float64, 2, 2)
    J1_val = 0.0
    J2_val = 0.0
    J3_val = 0.0

    @inbounds for a in 1:M
        Ea = E_vec[a]
        for b in (a + 1):M
            Esum = max(Ea + E_vec[b], 1e-8)
            # Dual-FAM nilpotent AD: Esum / (Esum^2 - eta) = 1/Esum + eta/Esum^3
            resp = DualFreq(Esum, 0.0) / DualFreq(Esum * Esum, -1.0)
            w1 = resp.val
            w3 = resp.eta
            invE1 = 1.0 / Esum
            invE3 = invE1 * invE1 * invE1

            q0 = Q0_20[a, b]
            q2 = Q2_20[a, b]
            q00 = real(conj(q0) * q0)
            q02 = real(conj(q0) * q2)
            q22 = real(conj(q2) * q2)

            M1[1, 1] += q00 * w1; M1[1, 2] += q02 * w1; M1[2, 2] += q22 * w1
            M3[1, 1] += q00 * w3; M3[1, 2] += q02 * w3; M3[2, 2] += q22 * w3
            M1_ref[1, 1] += q00 * invE1; M1_ref[1, 2] += q02 * invE1; M1_ref[2, 2] += q22 * invE1
            M3_ref[1, 1] += q00 * invE3; M3_ref[1, 2] += q02 * invE3; M3_ref[2, 2] += q22 * invE3

            J1_val += 2.0 * abs2(J1_20[a, b]) * w1
            J2_val += 2.0 * abs2(J2_20[a, b]) * w1
            J3_val += 2.0 * abs2(J3_20[a, b]) * w1
        end
    end

    if !is_full_hfb
        @inbounds for a in 1:M
            Esum = max(2.0 * E_vec[a], 1e-8)
            resp = DualFreq(Esum, 0.0) / DualFreq(Esum * Esum, -1.0)
            w1 = resp.val
            w3 = resp.eta
            invE1 = 1.0 / Esum
            invE3 = invE1 * invE1 * invE1

            q0 = Q0_20[a, a]
            q2 = Q2_20[a, a]
            q00 = 0.5 * real(conj(q0) * q0)
            q02 = 0.5 * real(conj(q0) * q2)
            q22 = 0.5 * real(conj(q2) * q2)

            M1[1, 1] += q00 * w1; M1[1, 2] += q02 * w1; M1[2, 2] += q22 * w1
            M3[1, 1] += q00 * w3; M3[1, 2] += q02 * w3; M3[2, 2] += q22 * w3
            M1_ref[1, 1] += q00 * invE1; M1_ref[1, 2] += q02 * invE1; M1_ref[2, 2] += q22 * invE1
            M3_ref[1, 1] += q00 * invE3; M3_ref[1, 2] += q02 * invE3; M3_ref[2, 2] += q22 * invE3
        end
    end
    M1[2, 1] = M1[1, 2]; M3[2, 1] = M3[1, 2]
    M1_ref[2, 1] = M1_ref[1, 2]; M3_ref[2, 1] = M3_ref[1, 2]
    fam_res = max(norm(M1 - M1_ref), norm(M3 - M3_ref))

    M1s = Symmetric(M1)
    M3s = Symmetric(M3)
    evals_M1 = eigvals(M1s)
    max_M1 = max(1e-12, maximum(evals_M1))
    reg_M1 = evals_M1[1] <= 1e-11 * max_M1 ? (1e-11 * max_M1 - evals_M1[1] + 1e-12) : 0.0
    M1_reg = Symmetric(M1 .+ reg_M1 .* Matrix{Float64}(I, 2, 2))
    M1_inv = inv(M1_reg)

    B_Q = Symmetric(0.5 .* (M1_inv * Matrix(M3s) * M1_inv)) |> Matrix
    evals_BQ = eigvals(Symmetric(B_Q))
    if evals_BQ[1] <= 1e-12 * max(1.0, evals_BQ[2])
        shift = 1e-12 * max(1.0, evals_BQ[2]) - evals_BQ[1] + 1e-12
        B_Q[1, 1] += shift
        B_Q[2, 2] += shift
    end

    B_00 = B_Q[1, 1]; B_02 = B_Q[1, 2]; B_22 = B_Q[2, 2]
    g_deg = Float64(gamma_deg)
    g_rad = deg2rad(g_deg)
    cg, sg = cos(g_rad), sin(g_rad)
    R = [cg -sg; sg cg]
    q0s2 = Float64(Q0_scale)^2
    B_vib = 0.5 .* (q0s2 .* (transpose(R) * B_Q * R))
    B_vib = B_vib .+ transpose(B_vib)

    B_bb = B_vib[1, 1]; B_bg = B_vib[1, 2]; B_gg = B_vib[2, 2]
    D_vib = B_bb * B_gg - B_bg^2
    if D_vib <= 0.0
        eps_d = 1e-12 * max(1.0, B_bb + B_gg)
        B_bb += eps_d; B_gg += eps_d
        D_vib = B_bb * B_gg - B_bg^2
    end

    if 0.0 < g_deg < 60.0
        s3g2 = sin(3.0 * g_rad)^2
        j_floor = 1e-12 * max(s3g2, 1e-6)
        J1_val = max(J1_val, j_floor)
        J2_val = max(J2_val, j_floor)
        J3_val = max(J3_val, j_floor)
    else
        J1_val = max(J1_val, 0.0)
        J2_val = max(J2_val, 0.0)
        J3_val = max(J3_val, 0.0)
    end

    b2 = Float64(beta2)
    w_vol = abs(b2) * sqrt(max(0.0, D_vib)) * sqrt(max(0.0, J1_val * J2_val * J3_val))
    pt = CollectiveGridPoint(
        b2, g_deg, Float64(V_pes),
        B_bb, B_bg, B_gg,
        B_00, B_02, B_22,
        J1_val, J2_val, J3_val,
        D_vib, w_vol,
    )
    return (point = pt, M_minus1 = M1, M_minus3 = M3, fam_res = fam_res)
end

# ---------------------------------------------------------------------------
# 2. 5DCH Surface Construction & Triaxial Nilsson-BCS Default Generator
# ---------------------------------------------------------------------------

"""
    build_5dch_surface(beta2_grid, gamma_deg_grid, point_eval_fn; Q0_scale=1.0) -> CollectiveInertiaSurface

Evaluates `point_eval_fn(beta2, gamma_deg)` across the 2D `(beta2_grid, gamma_deg_grid)` mesh.
`point_eval_fn` may return either a `CollectiveGridPoint` directly or a `NamedTuple` containing
`(; E_qp, U, V, Q20, Q22, J1_op, J2_op, J3_op)` (with optional `V_pes`).
"""
function build_5dch_surface(
    beta2_grid::AbstractVector{<:Real},
    gamma_deg_grid::AbstractVector{<:Real},
    point_eval_fn::Function;
    Q0_scale::Real=1.0,
)::CollectiveInertiaSurface
    b_vec = Float64.(collect(beta2_grid))
    g_vec = Float64.(collect(gamma_deg_grid))
    nb = length(b_vec)
    ng = length(g_vec)
    nb >= 2 && ng >= 2 || throw(ArgumentError("beta2_grid and gamma_deg_grid must each have >= 2 points"))

    pts = Matrix{CollectiveGridPoint}(undef, nb, ng)
    for j in 1:ng, i in 1:nb
        val = point_eval_fn(b_vec[i], g_vec[j])
        if val isa CollectiveGridPoint
            pts[i, j] = val
        elseif val isa NamedTuple
            vpes = haskey(val, :V_pes) ? Float64(val.V_pes) : 0.0
            pts[i, j] = inglis_belyaev_inertias(
                val.E_qp, val.U, val.V,
                val.Q20, val.Q22,
                val.J1_op, val.J2_op, val.J3_op,
                b_vec[i], g_vec[j];
                Q0_scale=Float64(Q0_scale),
                V_pes=vpes,
            )
        else
            throw(ArgumentError("point_eval_fn must return CollectiveGridPoint or NamedTuple, got $(typeof(val))"))
        end
    end

    return CollectiveInertiaSurface(b_vec, g_vec, pts, Float64(Q0_scale))
end

# Build multi-shell triaxial Nilsson operators (f7/2, p3/2, f5/2, p1/2, g9/2)
function _build_nilsson_fpg_operators(A_mass::Int; e0_shells::Union{Nothing,AbstractVector{<:Real}}=nothing)
    scale_sp = (64.0 / Float64(A_mass))^(1.0 / 3.0)
    default_e0 = Float64[-4.5, 0.0, 1.2, 2.2, 3.8] .* scale_sp
    e0_use = e0_shells === nothing ? default_e0 : Float64.(e0_shells)
    length(e0_use) == 5 || throw(ArgumentError("e0_shells must have length 5"))
    shells = [
        (j = 3.5, e0 = e0_use[1]),  # 0f_{7/2} (8 states)
        (j = 1.5, e0 = e0_use[2]),  # 1p_{3/2} (4 states)
        (j = 2.5, e0 = e0_use[3]),  # 0f_{5/2} (6 states)
        (j = 0.5, e0 = e0_use[4]),  # 1p_{1/2} (2 states)
        (j = 4.5, e0 = e0_use[5]),  # 0g_{9/2} (10 states)
    ]
    N = sum(round(Int, 2 * s.j + 1) for s in shells)

    h_sph = zeros(Float64, N, N)
    Q20 = zeros(Float64, N, N)
    Q22 = zeros(Float64, N, N)
    J1_op = zeros(ComplexF64, N, N)
    J2_op = zeros(ComplexF64, N, N)
    J3_op = zeros(ComplexF64, N, N)
    T_op = zeros(Float64, N, N) # time-reversal operator T |j,m> = (-1)^(j-m) |j,-m>

    offsets = Int[]
    cur = 0
    for s in shells
        push!(offsets, cur)
        ops = _spin_matrices_real(s.j)
        nj = ops.N
        idx = (cur + 1):(cur + nj)

        for a in 1:nj
            h_sph[cur + a, cur + a] = s.e0
        end
        norm_j = inv(sqrt(max(1.0, s.j * (s.j + 1.0))))
        IJ = Matrix{Float64}(I, nj, nj)
        q20_j = norm_j .* (3.0 .* (ops.Jz * ops.Jz) .- (s.j * (s.j + 1.0)) .* IJ)
        q22_j = (sqrt(3.0) * norm_j) .* (ops.Jx * ops.Jx .+ ops.Jy_im * ops.Jy_im)
        # Note: Jy_im = -i J_2 so J_2^2 = -Jy_im^2, hence J_1^2 - J_2^2 = Jx^2 + Jy_im^2
        Q20[idx, idx] .= q20_j
        Q22[idx, idx] .= q22_j

        J1_op[idx, idx] .= ComplexF64.(ops.Jx)
        J2_op[idx, idx] .= -1.0im .* ComplexF64.(ops.Jy_im)
        J3_op[idx, idx] .= ComplexF64.(ops.Jz)

        for a in 1:nj
            m = ops.ms[a]
            b = nj + 1 - a
            phase = isodd(round(Int, s.j - m)) ? -1.0 : 1.0
            T_op[cur + b, cur + a] = phase
        end
        cur += nj
    end

    # Include physical Delta-j = 2 quadrupole coupling between f7/2 <-> p3/2 and f5/2 <-> p1/2
    for (s1, s2, c_coup) in ((1, 2, 0.55), (3, 4, 0.50))
        j1, j2 = shells[s1].j, shells[s2].j
        n1, n2 = round(Int, 2 * j1 + 1), round(Int, 2 * j2 + 1)
        o1, o2 = offsets[s1], offsets[s2]
        for a in 1:n1, b in 1:n2
            m1 = -j1 + (a - 1)
            m2 = -j2 + (b - 1)
            cg0 = _clebsch_gordan(j2, m2, 2.0, 0.0, j1, m1)
            cgp = _clebsch_gordan(j2, m2, 2.0, 2.0, j1, m1)
            cgm = _clebsch_gordan(j2, m2, 2.0, -2.0, j1, m1)
            val0 = c_coup * cg0
            val2 = c_coup * inv(sqrt(2.0)) * (cgp + cgm)
            Q20[o1 + a, o2 + b] += val0
            Q20[o2 + b, o1 + a] += val0
            Q22[o1 + a, o2 + b] += val2
            Q22[o2 + b, o1 + a] += val2
        end
    end

    Q20 .= 0.5 .* (Q20 .+ transpose(Q20))
    Q22 .= 0.5 .* (Q22 .+ transpose(Q22))
    return (; N, h_sph, Q20, Q22, J1_op, J2_op, J3_op, T_op)
end

# Construct full HFB (U, V) satisfying U^T V + V^T U = 0 via Kramers pairing of Nilsson eigenstates
function _solve_nilsson_bcs_point(nil, A_mass::Int, beta2::Float64, gamma_deg::Float64;
                                  beta_min::Float64=0.25, gamma_min_deg::Float64=26.0)
    N = nil.N
    g_rad = deg2rad(gamma_deg)
    kappa_nil = 5.5 * (64.0 / Float64(A_mass))^(1.0 / 3.0)
    h_def = nil.h_sph .- (kappa_nil * beta2) .* (cos(g_rad) .* nil.Q20 .+ sin(g_rad) .* nil.Q22)
    h_def = 0.5 .* (h_def .+ transpose(h_def))

    eig = eigen(Symmetric(h_def))
    evals = eig.values
    vecs = eig.vectors

    # Group into exact Kramers pairs (2*k-1, 2*k) using time-reversal operator T_op
    # Since h_def is T-invariant and real, each doubly-degenerate subspace spans {|k>, T|k>}.
    used = falses(N)
    pairs = Tuple{Vector{Float64}, Vector{Float64}, Float64}[]
    for i in 1:N
        used[i] && continue
        used[i] = true
        v1 = vecs[:, i]
        # Find partner in the same degenerate eigenspace via T_op * v1
        tv1 = nil.T_op * v1
        # Project out v1 component (T_op is skew-symmetric so v1' * tv1 == 0)
        tv1 .-= dot(v1, tv1) .* v1
        # Identify the matching eigenvalue partner index
        best_j = 0
        best_ov = -1.0
        for j in (i + 1):N
            used[j] && continue
            abs(evals[j] - evals[i]) > 1e-6 && continue
            ov = abs(dot(vecs[:, j], tv1))
            if ov > best_ov
                best_ov = ov
                best_j = j
            end
        end
        if best_j > 0
            used[best_j] = true
            v2_raw = nil.T_op * v1
            v2_raw .-= dot(v1, v2_raw) .* v1
            nrm = norm(v2_raw)
            v2 = nrm > 1e-12 ? (v2_raw ./ nrm) : vecs[:, best_j]
            push!(pairs, (v1, v2, 0.5 * (evals[i] + evals[best_j])))
        else
            # Fallback if degenerate partner absent
            v2 = nil.T_op * v1
            v2 ./= max(1e-12, norm(v2))
            push!(pairs, (v1, v2, evals[i]))
        end
    end

    n_pairs = length(pairs)
    e_pairs = Float64[p[3] for p in pairs]

    # Solve BCS Fermi level lambda for active nucleon occupancy N_occ (half-filled around p3/2-f5/2)
    N_occ = clamp(round(0.52 * N), 4.0, Float64(N - 4))
    Delta = 12.0 / sqrt(Float64(A_mass)) # ~1.5 MeV for A=64
    f_occ(lam) = sum(1.0 - (ek - lam) / sqrt((ek - lam)^2 + Delta^2) for ek in e_pairs) - N_occ

    lo, hi = minimum(e_pairs) - 10.0, maximum(e_pairs) + 10.0
    for _ in 1:80
        mid = 0.5 * (lo + hi)
        if f_occ(mid) < 0.0
            lo = mid
        else
            hi = mid
        end
    end
    lam = 0.5 * (lo + hi)

    E_qp = zeros(Float64, N)
    U = zeros(Float64, N, N)
    V = zeros(Float64, N, N)
    for k in 1:n_pairs
        ek = e_pairs[k]
        Eqp_k = sqrt((ek - lam)^2 + Delta^2)
        vk2 = 0.5 * (1.0 - (ek - lam) / Eqp_k)
        vk = sqrt(clamp(vk2, 0.0, 1.0))
        uk = sqrt(clamp(1.0 - vk2, 0.0, 1.0))
        v1, v2, _ = pairs[k]
        c1, c2 = 2 * k - 1, 2 * k
        E_qp[c1] = Eqp_k
        E_qp[c2] = Eqp_k
        # HFB Kramers convention: U[:, c1]=uk*v1, U[:, c2]=uk*v2, V[:, c1]=-vk*v2, V[:, c2]=vk*v1
        # Guarantees exact U^T V + V^T U = 0!
        U[:, c1] .= uk .* v1
        U[:, c2] .= uk .* v2
        V[:, c1] .= (-vk) .* v2
        V[:, c2] .= vk .* v1
    end

    # Scale Q0 so B_bb, B_gg are in realistic hbar^2 / MeV (~25-60 for A=64)
    Q0_nil = 70.0 * (Float64(A_mass) / 64.0)^(5.0 / 6.0)
    pt = inglis_belyaev_inertias(
        E_qp, U, V,
        nil.Q20, nil.Q22,
        nil.J1_op, nil.J2_op, nil.J3_op,
        beta2, gamma_deg;
        Q0_scale=Q0_nil,
    )

    # Smooth triaxial collective PES with minimum at (beta_min, gamma_min_deg)
    bmin = Float64(beta_min)
    gmin = deg2rad(Float64(gamma_min_deg))
    C_beta = 110.0 * (Float64(A_mass) / 64.0)^(2.0 / 3.0)
    C_gamma = 1.65 * (Float64(A_mass) / 64.0)^(1.0 / 3.0)
    x_b = (beta2^2 - bmin^2) / (2.0 * max(1e-4, bmin))
    V_pes = 0.5 * C_beta * x_b^2 +
            C_gamma * (beta2 / max(1e-4, bmin))^3 * (cos(3.0 * g_rad) - cos(3.0 * gmin))^2

    # Account for neutron + proton cranking inertias (2x single species) while preserving exact metric identity
    B_bb = 2.0 * pt.B_bb
    B_bg = 2.0 * pt.B_bg
    B_gg = 2.0 * pt.B_gg
    J1_2 = 2.0 * pt.J1
    J2_2 = 2.0 * pt.J2
    J3_2 = 2.0 * pt.J3
    D_2 = B_bb * B_gg - B_bg^2
    w_2 = abs(pt.beta2) * sqrt(max(0.0, D_2)) * sqrt(max(0.0, J1_2 * J2_2 * J3_2))
    return CollectiveGridPoint(
        pt.beta2, pt.gamma_deg, V_pes,
        B_bb, B_bg, B_gg,
        2.0 * pt.B_00, 2.0 * pt.B_02, 2.0 * pt.B_22,
        J1_2, J2_2, J3_2,
        D_2, w_2,
    )
end

function _extract_rmf_nilsson_5shells(sp_e::AbstractVector{<:Real}, V_vec::AbstractVector{<:Real}, A_mass::Int)
    scale_sp = (64.0 / Float64(A_mass))^(1.0 / 3.0)
    defaults = Float64[-4.5, 0.0, 1.2, 2.2, 3.8] .* scale_sp
    n = min(length(sp_e), length(V_vec))
    idx = [i for i in 1:n if isfinite(sp_e[i]) && isfinite(V_vec[i]) && -60.0 < sp_e[i] < 25.0]
    length(idx) < 5 && return defaults
    sort!(idx; by = i -> sp_e[i])
    v2 = [Float64(V_vec[i])^2 for i in idx]
    kf_pos = argmin([abs(v - 0.5) for v in v2])
    e_fermi = Float64(sp_e[idx[kf_pos]])
    rel = [Float64(sp_e[i]) - e_fermi for i in idx]

    win = filter(e -> -9.0 <= e <= 9.0, rel)
    length(win) < 5 && (win = rel)
    clusters = Float64[]
    for e in sort(win)
        if isempty(clusters) || e - clusters[end] > 0.12
            push!(clusters, e)
        else
            clusters[end] = 0.5 * (clusters[end] + e)
        end
    end
    length(clusters) < 5 && return defaults

    nc = length(clusters)
    picks = [clusters[clamp(round(Int, 1 + (k - 1) * (nc - 1) / 4), 1, nc)] for k in 1:5]
    out = 0.55 .* picks .+ 0.45 .* defaults
    for k in 2:5
        if out[k] < out[k - 1] + 0.45
            out[k] = out[k - 1] + 0.45
        end
    end
    return out
end

"""
    build_microscopic_5dch_surface(rmf, Z, N, A_mass, beta2_grid, gamma_deg_grid; rmf_3d=nothing, inertia_method=:dual_fam) -> CollectiveInertiaSurface

Builds a microscopic constrained triaxial HFB/BCS 5DCH potential energy and inertia
surface seeded by the self-consistent RMF single-particle spectrum (`rmf.sp_energies_p`,
`rmf.sp_energies_n`, `rmf.V_p`, `rmf.V_n`) and pairing gaps (`rmf.Delta_p`, `rmf.Delta_n`,
or `rmf_3d` when provided), computing cranking inertias via Dual-FAM nilpotent AD
(`inertia_method == :dual_fam`, default) or Inglis-Belyaev (`:inglis_belyaev`).
"""
function build_microscopic_5dch_surface(
    rmf,
    Z::Int,
    N::Int,
    A_mass::Int,
    beta2_grid::AbstractVector{<:Real},
    gamma_deg_grid::AbstractVector{<:Real};
    rmf_3d=nothing,
    inertia_method::Symbol=:dual_fam,
)::CollectiveInertiaSurface
    inertia_method in (:dual_fam, :inglis_belyaev) ||
        throw(ArgumentError("Unsupported inertia_method=$inertia_method (expected :dual_fam or :inglis_belyaev)"))

    e0_p = _extract_rmf_nilsson_5shells(rmf.sp_energies_p, rmf.V_p, A_mass)
    e0_n = _extract_rmf_nilsson_5shells(rmf.sp_energies_n, rmf.V_n, A_mass)
    nil_p = _build_nilsson_fpg_operators(A_mass; e0_shells=e0_p)
    nil_n = _build_nilsson_fpg_operators(A_mass; e0_shells=e0_n)
    N_dim = nil_p.N
    kappa_nil = 5.5 * (64.0 / Float64(A_mass))^(1.0 / 3.0)
    Q0_nil = 70.0 * (Float64(A_mass) / 64.0)^(5.0 / 6.0)
    chi_qq = 0.035 * (64.0 / Float64(A_mass))^(1.0 / 3.0)
    C_core = 80.0 * (Float64(A_mass) / 64.0)^(2.0 / 3.0)

    function _species_delta(d_vec, fallback)
        vals = filter(x -> isfinite(x) && abs(x) > 1e-4, d_vec)
        return isempty(vals) ? fallback : clamp(sum(abs, vals) / length(vals), 0.35, 3.0)
    end
    delta_fb = 12.0 / sqrt(Float64(A_mass))
    Delta_p = _species_delta(rmf.Delta_p, delta_fb)
    Delta_n = _species_delta(rmf.Delta_n, delta_fb)
    if rmf_3d !== nothing
        if hasproperty(rmf_3d, :delta_p) && isfinite(rmf_3d.delta_p) && rmf_3d.delta_p > 0.15
            Delta_p = clamp(Float64(rmf_3d.delta_p), 0.35, 3.0)
        end
        if hasproperty(rmf_3d, :delta_n) && isfinite(rmf_3d.delta_n) && rmf_3d.delta_n > 0.15
            Delta_n = clamp(Float64(rmf_3d.delta_n), 0.35, 3.0)
        end
    end

    # Valence nucleon counts above Z=20/N=20 or Z=28/N=28 shell closure clamped to Nilsson space
    z_val = clamp(Float64(Z >= 28 ? Z - 20 : Z - 8), 4.0, Float64(N_dim - 4))
    n_val = clamp(Float64(N >= 28 ? N - 20 : N - 8), 4.0, Float64(N_dim - 4))

    function _solve_species_point(nil, N_occ::Float64, Delta::Float64, beta2::Float64, gamma_deg::Float64)
        g_rad = deg2rad(gamma_deg)
        h_def = nil.h_sph .- (kappa_nil * beta2) .* (cos(g_rad) .* nil.Q20 .+ sin(g_rad) .* nil.Q22)
        h_def = 0.5 .* (h_def .+ transpose(h_def))
        eig = eigen(Symmetric(h_def))
        evals, vecs = eig.values, eig.vectors

        used = falses(N_dim)
        pairs = Tuple{Vector{Float64}, Vector{Float64}, Float64}[]
        for i in 1:N_dim
            used[i] && continue
            used[i] = true
            v1 = vecs[:, i]
            tv1 = nil.T_op * v1
            tv1 .-= dot(v1, tv1) .* v1
            best_j = 0
            best_ov = -1.0
            for j in (i + 1):N_dim
                used[j] && continue
                abs(evals[j] - evals[i]) > 1e-6 && continue
                ov = abs(dot(vecs[:, j], tv1))
                if ov > best_ov
                    best_ov = ov
                    best_j = j
                end
            end
            if best_j > 0
                used[best_j] = true
                v2_raw = nil.T_op * v1
                v2_raw .-= dot(v1, v2_raw) .* v1
                nrm = norm(v2_raw)
                v2 = nrm > 1e-12 ? (v2_raw ./ nrm) : vecs[:, best_j]
                push!(pairs, (v1, v2, 0.5 * (evals[i] + evals[best_j])))
            else
                v2 = nil.T_op * v1
                v2 ./= max(1e-12, norm(v2))
                push!(pairs, (v1, v2, evals[i]))
            end
        end

        n_pairs = length(pairs)
        e_pairs = Float64[p[3] for p in pairs]
        f_occ(lam) = sum(1.0 - (ek - lam) / sqrt((ek - lam)^2 + Delta^2) for ek in e_pairs) - N_occ
        lo, hi = minimum(e_pairs) - 10.0, maximum(e_pairs) + 10.0
        for _ in 1:80
            mid = 0.5 * (lo + hi)
            if f_occ(mid) < 0.0
                lo = mid
            else
                hi = mid
            end
        end
        lam = 0.5 * (lo + hi)

        E_qp = zeros(Float64, N_dim)
        U = zeros(Float64, N_dim, N_dim)
        V = zeros(Float64, N_dim, N_dim)
        E_sph_sp = 0.0
        uv_sum = 0.0
        q20_exp = 0.0
        q22_exp = 0.0
        for k in 1:n_pairs
            ek = e_pairs[k]
            Eqp_k = sqrt((ek - lam)^2 + Delta^2)
            vk2 = 0.5 * (1.0 - (ek - lam) / Eqp_k)
            vk = sqrt(clamp(vk2, 0.0, 1.0))
            uk = sqrt(clamp(1.0 - vk2, 0.0, 1.0))
            uv_sum += uk * vk
            v1, v2, _ = pairs[k]
            E_sph_sp += 2.0 * vk2 * dot(v1, nil.h_sph * v1)
            q20_exp += 2.0 * vk2 * dot(v1, nil.Q20 * v1)
            q22_exp += 2.0 * vk2 * dot(v1, nil.Q22 * v1)
            c1, c2 = 2 * k - 1, 2 * k
            E_qp[c1] = Eqp_k
            E_qp[c2] = Eqp_k
            U[:, c1] .= uk .* v1
            U[:, c2] .= uk .* v2
            V[:, c1] .= (-vk) .* v2
            V[:, c2] .= vk .* v1
        end
        E_species = E_sph_sp - 0.5 * chi_qq * (q20_exp^2 + q22_exp^2) - Delta * uv_sum
        pt = if inertia_method == :dual_fam
            dual_fam_2qp_inertias(
                E_qp, U, V, nil.Q20, nil.Q22,
                nil.J1_op, nil.J2_op, nil.J3_op,
                beta2, gamma_deg; Q0_scale=Q0_nil,
            ).point
        else
            inglis_belyaev_inertias(
                E_qp, U, V, nil.Q20, nil.Q22,
                nil.J1_op, nil.J2_op, nil.J3_op,
                beta2, gamma_deg; Q0_scale=Q0_nil,
            )
        end
        return (E_species=E_species, q20=q20_exp, q22=q22_exp, pt=pt)
    end

    b_vec = Float64.(collect(beta2_grid))
    g_vec = Float64.(collect(gamma_deg_grid))
    nb, ng = length(b_vec), length(g_vec)
    pts = Matrix{CollectiveGridPoint}(undef, nb, ng)
    raw_E = Matrix{Float64}(undef, nb, ng)

    # Optional smooth deformation anchor when 3D triaxial RHB converged to nonzero deformation
    b_3d = (rmf_3d !== nothing && hasproperty(rmf_3d, :beta) && isfinite(rmf_3d.beta)) ? Float64(rmf_3d.beta) : 0.0
    g_3d_rad = (rmf_3d !== nothing && hasproperty(rmf_3d, :gamma_deg) && isfinite(rmf_3d.gamma_deg)) ? deg2rad(Float64(rmf_3d.gamma_deg)) : 0.0

    for j in 1:ng, i in 1:nb
        b2, gd = b_vec[i], g_vec[j]
        rp = _solve_species_point(nil_p, z_val, Delta_p, b2, gd)
        rn = _solve_species_point(nil_n, n_val, Delta_n, b2, gd)
        e_anchor = if b_3d > 0.02
            gr = deg2rad(gd)
            4.0 * ((b2 * cos(gr) - b_3d * cos(g_3d_rad))^2 + (b2 * sin(gr) - b_3d * sin(g_3d_rad))^2)
        else
            0.0
        end
        raw_E[i, j] = rp.E_species + rn.E_species -
                      chi_qq * (rp.q20 * rn.q20 + rp.q22 * rn.q22) +
                      0.5 * C_core * b2^2 + e_anchor
        B_bb = rp.pt.B_bb + rn.pt.B_bb
        B_bg = rp.pt.B_bg + rn.pt.B_bg
        B_gg = rp.pt.B_gg + rn.pt.B_gg
        D_2 = B_bb * B_gg - B_bg^2
        if D_2 <= 0.0
            eps_d = 1e-12 * max(1.0, B_bb + B_gg)
            B_bb += eps_d
            B_gg += eps_d
            D_2 = B_bb * B_gg - B_bg^2
        end
        J1_2 = rp.pt.J1 + rn.pt.J1
        J2_2 = rp.pt.J2 + rn.pt.J2
        J3_2 = rp.pt.J3 + rn.pt.J3
        if 0.0 < gd < 60.0
            j_floor = 1e-12 * max(sin(3.0 * deg2rad(gd))^2, 1e-6)
            J1_2 = max(J1_2, j_floor)
            J2_2 = max(J2_2, j_floor)
            J3_2 = max(J3_2, j_floor)
        end
        w_2 = abs(b2) * sqrt(max(0.0, D_2)) * sqrt(max(0.0, J1_2 * J2_2 * J3_2))
        pts[i, j] = CollectiveGridPoint(
            b2, gd, raw_E[i, j],
            B_bb, B_bg, B_gg,
            rp.pt.B_00 + rn.pt.B_00, rp.pt.B_02 + rn.pt.B_02, rp.pt.B_22 + rn.pt.B_22,
            J1_2, J2_2, J3_2, D_2, w_2,
        )
    end

    E_min = minimum(raw_E)
    for j in 1:ng, i in 1:nb
        p = pts[i, j]
        pts[i, j] = CollectiveGridPoint(
            p.beta2, p.gamma_deg, p.V_pes - E_min,
            p.B_bb, p.B_bg, p.B_gg,
            p.B_00, p.B_02, p.B_22,
            p.J1, p.J2, p.J3, p.D_vib, p.w_vol,
        )
    end

    return CollectiveInertiaSurface(b_vec, g_vec, pts, 1.0)
end

"""
    build_default_5dch_surface(A_mass, beta2_grid, gamma_deg_grid; beta_min=0.25, gamma_min_deg=26.0) -> CollectiveInertiaSurface

Generates a default triaxial Nilsson+BCS 5DCH inertia and potential energy surface for mass `A_mass`
with minimum at `(beta_min, gamma_min_deg)`.
"""
function build_default_5dch_surface(
    A_mass::Int,
    beta2_grid::AbstractVector{<:Real},
    gamma_deg_grid::AbstractVector{<:Real};
    beta_min::Real=0.25,
    gamma_min_deg::Real=26.0,
)::CollectiveInertiaSurface
    nil = _build_nilsson_fpg_operators(A_mass)
    eval_fn = (b2, g_deg) -> _solve_nilsson_bcs_point(
        nil, A_mass, Float64(b2), Float64(g_deg);
        beta_min=Float64(beta_min), gamma_min_deg=Float64(gamma_min_deg),
    )
    return build_5dch_surface(beta2_grid, gamma_deg_grid, eval_fn; Q0_scale=1.0)
end

# ---------------------------------------------------------------------------
# 3. Bilinear Q1 FEM Assembly on (beta2, gamma) & 2D Collective Solver
# ---------------------------------------------------------------------------

# 2-point Gauss-Legendre rule on [0, 1]
const _GL2_X = (0.5 - 0.5 / sqrt(3.0), 0.5 + 0.5 / sqrt(3.0))
const _GL2_W = (0.5, 0.5)

function _assemble_fem_matrices(surface::CollectiveInertiaSurface)
    b_grid = surface.beta2_grid
    g_rad_grid = deg2rad.(surface.gamma_deg_grid)
    nb = length(b_grid)
    ng = length(g_rad_grid)
    N_nodes = nb * ng
    pts = surface.points

    M_w = zeros(Float64, N_nodes, N_nodes)
    V_w = zeros(Float64, N_nodes, N_nodes)

    # Also store nodal 1/(2 J_kappa) bilinear FEM matrices for fast spin coupling
    Jinv1_w = zeros(Float64, N_nodes, N_nodes)
    Jinv2_w = zeros(Float64, N_nodes, N_nodes)
    Jinv3_w = zeros(Float64, N_nodes, N_nodes)

    # Exact Gram factor F_kin (2 rows per Gauss point) so T_vib = F_kin' * F_kin
    # and whitened kinetic S' * S (S = F_kin * Linv') are strictly PSD to machine precision.
    n_cells = (nb - 1) * (ng - 1)
    F_kin = zeros(Float64, 8 * n_cells, N_nodes)
    gp_row = 0

    node_idx(i, j) = (j - 1) * nb + i

    @inbounds for j in 1:(ng - 1)
        g0, g1 = g_rad_grid[j], g_rad_grid[j + 1]
        dg = g1 - g0
        dg > 0.0 || throw(ArgumentError("gamma_deg_grid must be strictly increasing"))
        for i in 1:(nb - 1)
            b0, b1 = b_grid[i], b_grid[i + 1]
            db = b1 - b0
            db > 0.0 || throw(ArgumentError("beta2_grid must be strictly increasing"))

            idx4 = (node_idx(i, j), node_idx(i + 1, j), node_idx(i, j + 1), node_idx(i + 1, j + 1))
            p4 = (pts[i, j], pts[i + 1, j], pts[i, j + 1], pts[i + 1, j + 1])
            area = db * dg

            for qg in 1:2
                eta = _GL2_X[qg]
                wg = _GL2_W[qg]
                for qb in 1:2
                    xi = _GL2_X[qb]
                    wb = _GL2_W[qb]
                    jac_w = area * wb * wg

                    # Bilinear shape functions and gradients
                    N4 = ((1 - xi) * (1 - eta), xi * (1 - eta), (1 - xi) * eta, xi * eta)
                    dNdB = (-(1 - eta) / db, (1 - eta) / db, -eta / db, eta / db)
                    dNdG = (-(1 - xi) / dg, -xi / dg, (1 - xi) / dg, xi / dg)

                    b_gp = b0 + xi * db
                    inv_b = 1.0 / max(b_gp, 1e-8)

                    V_gp = 0.0
                    Bbb_gp = 0.0; Bbg_gp = 0.0; Bgg_gp = 0.0
                    J1_gp = 0.0; J2_gp = 0.0; J3_gp = 0.0
                    for a in 1:4
                        na = N4[a]
                        pa = p4[a]
                        V_gp += na * pa.V_pes
                        Bbb_gp += na * pa.B_bb
                        Bbg_gp += na * pa.B_bg
                        Bgg_gp += na * pa.B_gg
                        J1_gp += na * pa.J1
                        J2_gp += na * pa.J2
                        J3_gp += na * pa.J3
                    end

                    D_gp = max(Bbb_gp * Bgg_gp - Bbg_gp^2, 1e-16)
                    # Pauli-Podolsky volume weight at Gauss point:
                    # w = beta2 * sqrt(D_vib) * sqrt(J1 * J2 * J3) > 0
                    w_gp = max(b_gp, 1e-10) * sqrt(D_gp) * sqrt(max(J1_gp * J2_gp * J3_gp, 1e-24))

                    # Exact inverse of 2x2 SPD B_vib and its Cholesky factor L_inv (B_vib^{-1} = L_inv' * L_inv)
                    invD = 1.0 / D_gp
                    iBbb = Bgg_gp * invD
                    iBbg = -Bbg_gp * invD
                    iBgg = Bbb_gp * invD
                    l11 = sqrt(max(iBbb, 1e-30))
                    l12 = iBbg / l11
                    l22 = sqrt(max(iBgg - l12 * l12, 1e-30))

                    inv2J1 = 0.5 / max(J1_gp, 1e-10)
                    inv2J2 = 0.5 / max(J2_gp, 1e-10)
                    inv2J3 = 0.5 / max(J3_gp, 1e-10)

                    wt = jac_w * w_gp
                    sqrt_half_wt = sqrt(0.5 * wt)
                    r1 = gp_row + 1
                    r2 = gp_row + 2
                    gp_row += 2

                    # Covariant gradient: (d/dbeta2, (1/beta2) d/dgamma)^T
                    for a in 1:4
                        ia = idx4[a]
                        na = N4[a]
                        gb_a = dNdB[a]
                        gg_a = inv_b * dNdG[a]
                        F_kin[r1, ia] += sqrt_half_wt * (l11 * gb_a + l12 * gg_a)
                        F_kin[r2, ia] += sqrt_half_wt * (l22 * gg_a)

                        for b in a:4
                            ib = idx4[b]
                            nb_val = N4[b]
                            nn_wt = wt * na * nb_val
                            M_w[ia, ib] += nn_wt
                            V_w[ia, ib] += nn_wt * V_gp
                            Jinv1_w[ia, ib] += nn_wt * inv2J1
                            Jinv2_w[ia, ib] += nn_wt * inv2J2
                            Jinv3_w[ia, ib] += nn_wt * inv2J3
                        end
                    end
                end
            end
        end
    end

    # Symmetrize upper/lower triangles
    @inbounds for col in 1:N_nodes, row in (col + 1):N_nodes
        M_w[row, col] = M_w[col, row]
        V_w[row, col] = V_w[col, row]
        Jinv1_w[row, col] = Jinv1_w[col, row]
        Jinv2_w[row, col] = Jinv2_w[col, row]
        Jinv3_w[row, col] = Jinv3_w[col, row]
    end

    T_vib = Symmetric(transpose(F_kin) * F_kin) |> Matrix
    return (; M_w, T_vib, F_kin, V_w, Jinv1_w, Jinv2_w, Jinv3_w, N_nodes)
end

function _solve_spin_channel(fem, T_white::Matrix{Float64}, Linv::AbstractMatrix{Float64}, I_spin::Int, n_states::Int)
    Ks, J1_sq, J2_sq, J3_sq = _d2_rotor_basis(I_spin)
    n_K = length(Ks)
    N_nodes = fem.N_nodes
    N_dim = n_K * N_nodes

    if n_K == 0
        return Float64[], zeros(Float64, 0, 0)
    end

    IK = Matrix{Float64}(I, n_K, n_K)
    Linv_T = transpose(Linv)
    V_white = Symmetric(Linv * fem.V_w * Linv_T) |> Matrix
    J1_white = Symmetric(Linv * fem.Jinv1_w * Linv_T) |> Matrix
    J2_white = Symmetric(Linv * fem.Jinv2_w * Linv_T) |> Matrix
    J3_white = Symmetric(Linv * fem.Jinv3_w * Linv_T) |> Matrix

    H_whitened = Symmetric(
        kron(IK, T_white .+ V_white) .+
        kron(J1_sq, J1_white) .+
        kron(J2_sq, J2_white) .+
        kron(J3_sq, J3_white)
    )
    eig = eigen(H_whitened)

    k_keep = min(n_states, N_dim)
    evals = eig.values[1:k_keep]
    # Back-transform eigenvectors: c = (I_K \otimes L^{-T}) u, normalized so c^T M_I c = I
    Linv_full_T = kron(IK, Linv_T)
    vecs = Linv_full_T * eig.vectors[:, 1:k_keep]
    return evals, vecs
end

"""
    solve_5dch_2d(surface, spins=[0, 2, 4]; A_mass=64, n_states=3) -> Collective5DCHResult

Solves the 2D `(beta2, gamma)` Pauli-Podolsky 5DCH collective eigenvalue problem across all
requested spins `I` in the `D2`-symmetric `K = 0, 2, ..., I` rotor basis.
Returns excitation energies `E_x(I^+_n) = E(I^+_n) - E_gs`, ground-state energy `E_gs`,
weighted-orthonormal wavefunctions, `B(E2)` transitions in Weisskopf units, `R42`, and
metric/kinetic PSD diagnostics.
"""
function solve_5dch_2d(
    surface::CollectiveInertiaSurface,
    spins::AbstractVector{<:Integer}=[0, 2, 4];
    A_mass::Int=64,
    n_states::Int=3,
)::Collective5DCHResult
    spins_vec = Int.(collect(spins))
    fem = _assemble_fem_matrices(surface)

    # Check strict kinetic PSD via Gram factor S = F_kin * L^{-T} (T_white = S' * S)
    C_M = cholesky(Symmetric(fem.M_w))
    Linv = Matrix(inv(LowerTriangular(C_M.L)))
    S_kin = fem.F_kin * transpose(Linv)
    T_whitened = Symmetric(transpose(S_kin) * S_kin) |> Matrix
    min_eig_raw = minimum(eigvals(Symmetric(fem.T_vib)))
    min_eig_white = minimum(eigvals(Symmetric(T_whitened)))
    kinetic_psd_min_eig = min(min_eig_raw, min_eig_white)

    abs_evals_by_spin = Dict{Int,Vector{Float64}}()
    wavefunctions = Dict{Int,Matrix{Float64}}()

    for I_spin in spins_vec
        evals, vecs = _solve_spin_channel(fem, T_whitened, Linv, I_spin, n_states)
        abs_evals_by_spin[I_spin] = evals
        wavefunctions[I_spin] = vecs
    end

    if haskey(abs_evals_by_spin, 0) && !isempty(abs_evals_by_spin[0])
        E_gs = abs_evals_by_spin[0][1]
    else
        evals0, _ = _solve_spin_channel(fem, T_whitened, Linv, 0, 1)
        E_gs = evals0[1]
    end

    energies_by_spin = Dict{Int,Vector{Float64}}()
    for I_spin in spins_vec
        energies_by_spin[I_spin] = abs_evals_by_spin[I_spin] .- E_gs
    end

    min_D_vib = minimum(p.D_vib for p in surface.points)
    min_J_kappa = minimum(min(p.J1, p.J2, p.J3) for p in surface.points)

    # Build temporary result to evaluate B(E2) via compute_5dch_be2
    tmp_res = Collective5DCHResult(
        spins_vec, energies_by_spin, E_gs, wavefunctions,
        0.0, 0.0, 0.0, min_D_vib, min_J_kappa, kinetic_psd_min_eig,
    )

    be2_2_0 = (haskey(wavefunctions, 2) && haskey(wavefunctions, 0) &&
               size(wavefunctions[2], 2) >= 1 && size(wavefunctions[0], 2) >= 1) ?
              compute_5dch_be2(tmp_res, surface, 2, 1, 0, 1; A_mass=A_mass).BE2_Wu : 0.0

    be2_4_2 = (haskey(wavefunctions, 4) && haskey(wavefunctions, 2) &&
               size(wavefunctions[4], 2) >= 1 && size(wavefunctions[2], 2) >= 1) ?
              compute_5dch_be2(tmp_res, surface, 4, 1, 2, 1; A_mass=A_mass).BE2_Wu : 0.0

    R42 = (haskey(energies_by_spin, 4) && haskey(energies_by_spin, 2) &&
           !isempty(energies_by_spin[4]) && !isempty(energies_by_spin[2]) &&
           abs(energies_by_spin[2][1]) > 1e-12) ?
          (energies_by_spin[4][1] / energies_by_spin[2][1]) : 0.0

    return Collective5DCHResult(
        spins_vec,
        energies_by_spin,
        E_gs,
        wavefunctions,
        be2_2_0,
        be2_4_2,
        R42,
        min_D_vib,
        min_J_kappa,
        kinetic_psd_min_eig,
    )
end

# ---------------------------------------------------------------------------
# 4. Electric Quadrupole B(E2; I_i -> I_f) Transitions
# ---------------------------------------------------------------------------

function _d2_quadrupole_coupling_matrix(I_i::Int, I_f::Int)
    Ks_i = [K for K in 0:2:I_i if (K > 0 || iseven(I_i))]
    Ks_f = [K for K in 0:2:I_f if (K > 0 || iseven(I_f))]
    si = iseven(I_i) ? 1.0 : -1.0
    sf = iseven(I_f) ? 1.0 : -1.0

    ni, nf = length(Ks_i), length(Ks_f)
    C0 = zeros(Float64, nf, ni)
    C2 = zeros(Float64, nf, ni)

    terms(K::Int, s::Float64) = K == 0 ? ((0, 1.0),) : ((K, inv(sqrt(2.0))), (-K, s * inv(sqrt(2.0))))

    for (cf, Kf) in enumerate(Ks_f), (ci, Ki) in enumerate(Ks_i)
        s0 = 0.0
        s2 = 0.0
        for (kf_signed, af) in terms(Kf, sf), (ki_signed, ai) in terms(Ki, si)
            w_amp = af * ai
            s0 += w_amp * _clebsch_gordan(I_i, ki_signed, 2, 0, I_f, kf_signed)
            s2 += w_amp * (
                _clebsch_gordan(I_i, ki_signed, 2,  2, I_f, kf_signed) +
                _clebsch_gordan(I_i, ki_signed, 2, -2, I_f, kf_signed)
            ) * inv(sqrt(2.0))
        end
        C0[cf, ci] = s0
        C2[cf, ci] = s2
    end
    return C0, C2
end

"""
    compute_5dch_be2(res, surface, I_i, idx_i, I_f, idx_f; A_mass=64) -> NamedTuple

Computes the electric quadrupole reduced transition probability `B(E2; I_i[idx_i] -> I_f[idx_f])`
in both `e^2 fm^4` (`BE2_efm4`) and Weisskopf units (`BE2_Wu`).
"""
function compute_5dch_be2(
    res::Collective5DCHResult,
    surface::CollectiveInertiaSurface,
    I_i::Int,
    idx_i::Int,
    I_f::Int,
    idx_f::Int;
    A_mass::Int=64,
    Z_charge::Union{Int,Nothing}=nothing,
)
    haskey(res.wavefunctions, I_i) || throw(KeyError(I_i))
    haskey(res.wavefunctions, I_f) || throw(KeyError(I_f))
    Wi = res.wavefunctions[I_i]
    Wf = res.wavefunctions[I_f]
    1 <= idx_i <= size(Wi, 2) || throw(BoundsError(Wi, (:, idx_i)))
    1 <= idx_f <= size(Wf, 2) || throw(BoundsError(Wf, (:, idx_f)))

    abs(I_i - I_f) <= 2 && (I_i + I_f >= 2) || return (; BE2_efm4 = 0.0, BE2_Wu = 0.0)

    Z = Z_charge === nothing ? _default_Z_for_A(A_mass) : Z_charge
    R0 = 1.2 * Float64(A_mass)^(1.0 / 3.0)
    Q0_elec = (3.0 / (4.0 * pi)) * Float64(Z) * R0^2

    C0, C2 = _d2_quadrupole_coupling_matrix(I_i, I_f)
    n_Kf, n_Ki = size(C0)
    (n_Kf == 0 || n_Ki == 0) && return (; BE2_efm4 = 0.0, BE2_Wu = 0.0)

    b_grid = surface.beta2_grid
    g_rad_grid = deg2rad.(surface.gamma_deg_grid)
    nb = length(b_grid)
    ng = length(g_rad_grid)
    N_nodes = nb * ng
    pts = surface.points

    psi_i = reshape(view(Wi, :, idx_i), N_nodes, n_Ki)
    psi_f = reshape(view(Wf, :, idx_f), N_nodes, n_Kf)

    node_idx(i, j) = (j - 1) * nb + i

    # Integrate weighted transition amplitude using matching 2x2 Gauss-Legendre Q1 FEM quadrature
    Q0_mat_el = 0.0
    Q2_mat_el = 0.0
    # Wait: compute scalar moments <psi_{f,cf} | q0(b,g) | psi_{i,ci}>_w and <psi_{f,cf} | q2(b,g) | psi_{i,ci}>_w
    M_q0 = zeros(Float64, n_Kf, n_Ki)
    M_q2 = zeros(Float64, n_Kf, n_Ki)

    @inbounds for j in 1:(ng - 1)
        g0, g1 = g_rad_grid[j], g_rad_grid[j + 1]
        dg = g1 - g0
        for i in 1:(nb - 1)
            b0, b1 = b_grid[i], b_grid[i + 1]
            db = b1 - b0
            idx4 = (node_idx(i, j), node_idx(i + 1, j), node_idx(i, j + 1), node_idx(i + 1, j + 1))
            p4 = (pts[i, j], pts[i + 1, j], pts[i, j + 1], pts[i + 1, j + 1])
            area = db * dg

            for qg in 1:2
                eta = _GL2_X[qg]
                wg = _GL2_W[qg]
                g_gp = g0 + eta * dg
                cg_gp, sg_gp = cos(g_gp), sin(g_gp)
                for qb in 1:2
                    xi = _GL2_X[qb]
                    wb = _GL2_W[qb]
                    b_gp = b0 + xi * db

                    N4 = ((1 - xi) * (1 - eta), xi * (1 - eta), (1 - xi) * eta, xi * eta)
                    Bbb_gp = 0.0; Bbg_gp = 0.0; Bgg_gp = 0.0
                    J1_gp = 0.0; J2_gp = 0.0; J3_gp = 0.0
                    for a in 1:4
                        na = N4[a]
                        pa = p4[a]
                        Bbb_gp += na * pa.B_bb
                        Bbg_gp += na * pa.B_bg
                        Bgg_gp += na * pa.B_gg
                        J1_gp += na * pa.J1
                        J2_gp += na * pa.J2
                        J3_gp += na * pa.J3
                    end
                    D_gp = max(Bbb_gp * Bgg_gp - Bbg_gp^2, 1e-16)
                    w_gp = max(b_gp, 1e-10) * sqrt(D_gp) * sqrt(max(J1_gp * J2_gp * J3_gp, 1e-24))
                    wt = area * wb * wg * w_gp

                    q0_gp = Q0_elec * b_gp * cg_gp
                    q2_gp = Q0_elec * b_gp * sg_gp

                    for ci in 1:n_Ki
                        vi = N4[1] * psi_i[idx4[1], ci] + N4[2] * psi_i[idx4[2], ci] +
                             N4[3] * psi_i[idx4[3], ci] + N4[4] * psi_i[idx4[4], ci]
                        for cf in 1:n_Kf
                            vf = N4[1] * psi_f[idx4[1], cf] + N4[2] * psi_f[idx4[2], cf] +
                                 N4[3] * psi_f[idx4[3], cf] + N4[4] * psi_f[idx4[4], cf]
                            ov = wt * vf * vi
                            M_q0[cf, ci] += ov * q0_gp
                            M_q2[cf, ci] += ov * q2_gp
                        end
                    end
                end
            end
        end
    end

    amp = sum(C0[cf, ci] * M_q0[cf, ci] + C2[cf, ci] * M_q2[cf, ci] for cf in 1:n_Kf, ci in 1:n_Ki)
    BE2_efm4 = amp * amp
    bw_wu = 0.05940 * Float64(A_mass)^(4.0 / 3.0)
    BE2_Wu = BE2_efm4 / bw_wu

    return (; BE2_efm4, BE2_Wu)
end

# ---------------------------------------------------------------------------
# Dual-FAM / Dikin-Schur 5DCH Pipeline (Consolidated from FiveDCHPipeline)
# ---------------------------------------------------------------------------

struct DualFreq <: Number
    val::Float64
    eta::Float64
end

Base.:+(a::DualFreq, b::DualFreq) = DualFreq(a.val + b.val, a.eta + b.eta)
Base.:-(a::DualFreq, b::DualFreq) = DualFreq(a.val - b.val, a.eta - b.eta)
Base.:-(a::DualFreq)              = DualFreq(-a.val, -a.eta)
Base.:*(a::DualFreq, b::DualFreq) = DualFreq(a.val * b.val, a.val * b.eta + a.eta * b.val)
Base.:*(c::Real, a::DualFreq)     = DualFreq(Float64(c) * a.val, Float64(c) * a.eta)
Base.:*(a::DualFreq, c::Real)     = DualFreq(a.val * Float64(c), a.eta * Float64(c))
function Base.:/(a::DualFreq, b::DualFreq)
    invb = 1.0 / b.val
    return DualFreq(a.val * invb, (a.eta * b.val - a.val * b.eta) * (invb * invb))
end
Base.zero(::Type{DualFreq}) = DualFreq(0.0, 0.0)
Base.one(::Type{DualFreq})  = DualFreq(1.0, 0.0)

struct QuadrupoleMesh2D
    beta_grid::Vector{Float64}
    gamma_grid_deg::Vector{Float64}
    beta_max::Float64
end

function QuadrupoleMesh2D(; n_beta::Int = 7, n_gamma::Int = 7, beta_max::Float64 = 0.45)
    @assert n_beta >= 2 && n_gamma >= 2 && beta_max > 0.0
    bg = collect(range(0.0, beta_max; length = n_beta))
    gg = collect(range(0.0, 60.0; length = n_gamma))
    return QuadrupoleMesh2D(bg, gg, Float64(beta_max))
end

struct FiveDCHGridPoint
    beta2::Float64
    gamma_deg::Float64
    E_pes::Float64
    B_bb::Float64
    B_bg::Float64
    B_gg::Float64
    J_x::Float64
    J_y::Float64
    J_z::Float64
    dikin_res::Float64
    fam_res::Float64
end

struct FiveDCHSolution
    mesh::QuadrupoleMesh2D
    points::Vector{FiveDCHGridPoint}
    energies_Jpi::Dict{Int, Vector{Float64}}
    B_E2::Dict{Tuple{Tuple{Int, Int}, Tuple{Int, Int}}, Float64}
    wavefuncs::Dict{Int, Matrix{Float64}}
    J_vals::Vector{Int}
    E_gs::Float64
end

function _j_shell_J_ops(j2::Int)
    dim = j2 + 1
    j = 0.5 * j2
    m_vals = [j - (k - 1) for k in 1:dim]
    Jx = zeros(ComplexF64, dim, dim)
    Jy = zeros(ComplexF64, dim, dim)
    Jz = zeros(ComplexF64, dim, dim)
    for a in 1:dim
        Jz[a, a] = m_vals[a]
        if a < dim
            m_dn = m_vals[a + 1]
            cp = sqrt(j * (j + 1) - m_dn * (m_dn + 1))
            Jx[a, a + 1] = 0.5 * cp; Jx[a + 1, a] = 0.5 * cp
            Jy[a, a + 1] = -0.5im * cp; Jy[a + 1, a] = 0.5im * cp
        end
    end
    return (Jx, Jy, Jz)
end

function default_5dch_hamiltonian_context(;
    shells_j2::Vector{Int} = [7, 5, 3],
    eps_shells::Vector{Float64} = [-4.5, -1.2, 2.0],
)
    @assert length(shells_j2) == length(eps_shells)
    dim = sum(j2 + 1 for j2 in shells_j2)
    H_sp = zeros(Float64, dim, dim)
    T20 = zeros(Float64, dim, dim)
    T2p2 = zeros(Float64, dim, dim)
    T2m2 = zeros(Float64, dim, dim)
    Jx = zeros(ComplexF64, dim, dim)
    Jy = zeros(ComplexF64, dim, dim)
    Jz = zeros(ComplexF64, dim, dim)

    offsets = Int[]
    off = 0
    for (idx, j2) in enumerate(shells_j2)
        push!(offsets, off)
        d = j2 + 1
        rng = (off + 1):(off + d)
        H_sp[rng, rng] .= eps_shells[idx] .* I(d)
        jx_s, jy_s, jz_s = _j_shell_J_ops(j2)
        Jx[rng, rng] .= jx_s
        Jy[rng, rng] .= jy_s
        Jz[rng, rng] .= jz_s
        off += d
    end

    for (ia, j2a) in enumerate(shells_j2), (ib, j2b) in enumerate(shells_j2)
        ja = 0.5 * j2a; jb = 0.5 * j2b
        abs(ja - jb) > 2.0 + 1e-9 && continue
        ja + jb < 2.0 - 1e-9 && continue
        c_ab = ia == ib ? 1.0 : 0.55
        red_ab = c_ab * sqrt(Float64((j2a + 1) * (j2b + 1))) * (ia <= ib ? 1.0 : (isodd(round(Int, ja - jb)) ? -1.0 : 1.0))
        oa = offsets[ia]; ob = offsets[ib]
        for a in 1:(j2a + 1), b in 1:(j2b + 1)
            ma = ja - (a - 1); mb = jb - (b - 1)
            T20[oa + a, ob + b] = red_ab / sqrt(2.0 * ja + 1.0) * _clebsch_gordan(jb, mb, 2.0, 0.0, ja, ma)
            T2p2[oa + a, ob + b] = red_ab / sqrt(2.0 * ja + 1.0) * _clebsch_gordan(jb, mb, 2.0, 2.0, ja, ma)
            T2m2[oa + a, ob + b] = red_ab / sqrt(2.0 * ja + 1.0) * _clebsch_gordan(jb, mb, 2.0, -2.0, ja, ma)
        end
    end

    Q20 = 0.5 .* (T20 .+ transpose(T20))
    Q22 = -0.5 ./ sqrt(2.0) .* ((T2p2 .+ T2m2) .+ transpose(T2p2 .+ T2m2))
    N_op = Matrix{Float64}(I, dim, dim)
    V_2b = (chi_qq = 0.06,)
    return (
        H_sp = H_sp,
        V_2b = V_2b,
        Q20 = Q20,
        Q22 = Q22,
        J_ops = [Jx, Jy, Jz],
        N_op = N_op,
    )
end

function _evaluate_v2b(V_2b, R::Matrix{Float64}, Q20::Matrix{Float64}, Q22::Matrix{Float64})
    if V_2b === nothing
        return (0.0, zeros(Float64, size(R)))
    elseif V_2b isa Function
        Gamma = Float64.(V_2b(R))
        Gamma = 0.5 .* (Gamma .+ Gamma')
        return (0.5 * tr(Gamma * R), Gamma)
    elseif V_2b isa Real
        chi = Float64(V_2b)
        q20 = tr(Q20 * R)
        q22 = tr(Q22 * R)
        Gamma = -chi .* (q20 .* Q20 .+ q22 .* Q22)
        return (-0.5 * chi * (q20^2 + q22^2), Gamma)
    elseif V_2b isa NamedTuple && haskey(V_2b, :chi_qq)
        chi = Float64(V_2b.chi_qq)
        q20 = tr(Q20 * R)
        q22 = tr(Q22 * R)
        Gamma = -chi .* (q20 .* Q20 .+ q22 .* Q22)
        return (-0.5 * chi * (q20^2 + q22^2), Gamma)
    elseif V_2b isa AbstractMatrix
        M = Float64.(V_2b)
        return (0.5 * tr(R * M * R), 0.5 .* (M * R .+ R * M))
    else
        error("Unsupported V_2b specification: $(typeof(V_2b))")
    end
end

function _auto_q_scale(Q20::Matrix{Float64}, Q22::Matrix{Float64}, n_target::Float64, beta_ref::Float64)
    n = size(Q20, 1)
    ev20 = sort(eigvals(Symmetric(Q20)))
    ev22 = sort(eigvals(Symmetric(Q22)))
    k = clamp(floor(Int, n_target), 1, n - 1)
    frac = n_target - k
    q20_min = sum(ev20[1:k]) + (k < n ? frac * ev20[k + 1] : 0.0)
    q20_max = sum(ev20[(n - k + 1):n]) + (k < n ? frac * ev20[n - k] : 0.0)
    q22_min = sum(ev22[1:k]) + (k < n ? frac * ev22[k + 1] : 0.0)
    q22_max = sum(ev22[(n - k + 1):n]) + (k < n ? frac * ev22[n - k] : 0.0)
    q_bound = min(abs(q20_min), abs(q20_max), abs(q22_min), abs(q22_max))
    return max(0.55 * q_bound / max(beta_ref, 0.45), 1e-3)
end

function dikin_schur_pes_point(
    H_sp::AbstractMatrix,
    V_2b,
    Q20::AbstractMatrix,
    Q22::AbstractMatrix,
    N_op::AbstractMatrix,
    Z_target::Real,
    N_target::Real,
    beta2::Real,
    gamma_deg::Real;
    T_mev::Float64 = 0.25,
    q_scale::Union{Nothing, Float64} = nothing,
    max_beta_ref::Float64 = 0.50,
    n_target::Union{Nothing, Float64} = nothing,
)
    H0 = 0.5 .* (Float64.(real.(H_sp)) .+ Float64.(real.(H_sp))')
    Q20_m = 0.5 .* (Float64.(real.(Q20)) .+ Float64.(real.(Q20))')
    Q22_m = 0.5 .* (Float64.(real.(Q22)) .+ Float64.(real.(Q22))')
    N_m = 0.5 .* (Float64.(real.(N_op)) .+ Float64.(real.(N_op))')

    n = size(H0, 1)
    tr_N = tr(N_m)
    n_tgt = if n_target !== nothing
        Float64(n_target)
    elseif Float64(Z_target + N_target) < tr_N - 1e-6
        Float64(Z_target + N_target)
    else
        0.5 * tr_N
    end
    @assert 0.0 < n_tgt < tr_N "Target particle number $n_tgt must lie strictly inside (0, Tr(N_op)=$tr_N)"

    qs = q_scale === nothing ? _auto_q_scale(Q20_m, Q22_m, n_tgt, max_beta_ref) : Float64(q_scale)
    b2 = Float64(beta2)
    g_rad = deg2rad(Float64(gamma_deg))
    q20_tgt = qs * b2 * cos(g_rad)
    q22_tgt = qs * b2 * sin(g_rad)

    K_ops = [N_m, Q20_m, Q22_m]
    q_targets = [n_tgt, q20_tgt, q22_tgt]
    m = 3

    R = Matrix{Float64}(clamp(n_tgt / tr_N, 0.05, 0.95) * I, n, n)
    lam_dual = zeros(Float64, m)
    min_ev = 0.5
    max_ev = 0.5
    c_res = Inf
    grad_kkt = Inf

    for (mu_b, n_st, tol_st) in ((0.20, 40, 1e-4), (0.02, 40, 1e-6), (1e-3, 40, 1e-8), (0.0, 60, 1e-11))
        for _ in 1:n_st
            F_r = eigen(Symmetric(R))
            ev = clamp.(F_r.values, 1e-14, 1.0 - 1e-14)
            V = F_r.vectors
            min_ev = ev[1]
            max_ev = ev[end]

            _, Gamma = _evaluate_v2b(V_2b, R, Q20_m, Q22_m)
            H_eff = H0 .+ Gamma
            r_vec = zeros(Float64, m)
            K_eig = Vector{Matrix{Float64}}(undef, m)
            for a in 1:m
                H_eff .+= lam_dual[a] .* K_ops[a]
                r_vec[a] = tr(K_ops[a] * R) - q_targets[a]
                K_eig[a] = transpose(V) * K_ops[a] * V
            end
            c_res = norm(r_vec, Inf)

            G_tot = transpose(V) * H_eff * V +
                    Diagonal(T_mev .* log.(ev ./ (1.0 .- ev)) .- mu_b .* (1.0 ./ ev .- 1.0 ./ (1.0 .- ev)))
            grad_kkt = norm(G_tot)
            if grad_kkt < tol_st && c_res < tol_st
                break
            end

            H_tot = zeros(Float64, n, n)
            W_dik = zeros(Float64, n, n)
            @inbounds for j in 1:n, i in 1:n
                d_ent = if abs(ev[i] - ev[j]) < 1e-10
                    T_mev * (1.0 / ev[i] + 1.0 / (1.0 - ev[i]))
                else
                    l1 = (log(ev[i]) - log(ev[j])) / (ev[i] - ev[j])
                    l2 = (log(1.0 - ev[j]) - log(1.0 - ev[i])) / (ev[i] - ev[j])
                    T_mev * (l1 + l2)
                end
                w_ij = 1.0 / (ev[i] * ev[j]) + 1.0 / ((1.0 - ev[i]) * (1.0 - ev[j]))
                W_dik[i, j] = w_ij
                H_tot[i, j] = d_ent + mu_b * w_ij
            end

            S_grad = -(G_tot ./ H_tot)
            Hinv_K = [K_eig[b] ./ H_tot for b in 1:m]
            M_schur = zeros(Float64, m, m)
            rhs_schur = zeros(Float64, m)
            for a in 1:m
                rhs_schur[a] = r_vec[a] + dot(K_eig[a], S_grad)
                for b in a:m
                    v = dot(K_eig[a], Hinv_K[b])
                    M_schur[a, b] = v
                    M_schur[b, a] = v
                end
            end
            d_lam = Symmetric(M_schur + 1e-14 * I) \ rhs_schur

            S_tot = copy(S_grad)
            for b in 1:m
                S_tot .-= d_lam[b] .* Hinv_K[b]
            end
            lam_dikin = sqrt(sum(W_dik[i, j] * S_tot[i, j]^2 for i in 1:n, j in 1:n))
            alpha = 1.0 / (1.0 + lam_dikin)

            dR = V * (alpha .* S_tot) * transpose(V)
            R = 0.5 .* ((R .+ dR) .+ transpose(R .+ dR))
            lam_dual .+= alpha .* d_lam
        end
    end

    F_r = eigen(Symmetric(R))
    ev = F_r.values
    V = F_r.vectors
    min_ev = ev[1]
    max_ev = ev[end]

    E_2b, Gamma = _evaluate_v2b(V_2b, R, Q20_m, Q22_m)
    H_eff = H0 .+ Gamma
    for a in 1:m
        H_eff .+= lam_dual[a] .* K_ops[a]
    end
    H_eff = 0.5 .* (H_eff .+ H_eff')

    r_vec = [tr(K_ops[a] * R) - q_targets[a] for a in 1:m]
    c_res = norm(r_vec, Inf)
    grad_kkt = norm(transpose(V) * H_eff * V + Diagonal(T_mev .* log.(ev ./ (1.0 .- ev))))
    E_pes = tr(H0 * R) + E_2b
    converged = (c_res < 1e-8) && (0.0 < min_ev) && (max_ev < 1.0)

    return (
        R = R,
        E_pes = E_pes,
        h_eff = H_eff,
        rho = R,
        q20 = tr(Q20_m * R),
        q22 = tr(Q22_m * R),
        q_scale = qs,
        dikin_res = c_res,
        grad_kkt = grad_kkt,
        converged = converged,
        min_ev = min_ev,
        max_ev = max_ev,
    )
end

function _dualfreq_fam_response(
    eps::Vector{Float64},
    n_occ::Vector{Float64},
    F_e::Matrix{ComplexF64},
)
    m = length(eps)
    dR = zeros(Complex{Float64}, m, m)
    dR_eta = zeros(Complex{Float64}, m, m)
    @inbounds for j in 1:m, i in 1:m
        dE = eps[i] - eps[j]
        dn = n_occ[i] - n_occ[j]
        if abs(dE) > 1e-9 && abs(dn) > 1e-14
            resp = DualFreq(dn * dE, 0.0) / DualFreq(dE * dE, -1.0)
            fij = F_e[i, j]
            dR[i, j] = resp.val * fij
            dR_eta[i, j] = resp.eta * fij
        end
    end
    return dR, dR_eta
end

function dual_fam_mass_and_inertia(
    R::AbstractMatrix,
    h_eff::AbstractMatrix,
    Q20_op::AbstractMatrix,
    Q22_op::AbstractMatrix,
    J_ops::AbstractVector{<:AbstractMatrix};
    omega_rot::Float64 = 0.05,
    q_scale::Float64 = 1.0,
    gamma_deg::Float64 = 0.0,
)
    @assert length(J_ops) == 3
    m = size(h_eff, 1)
    H_herm = 0.5 .* (ComplexF64.(h_eff) .+ ComplexF64.(h_eff)')
    R_herm = 0.5 .* (ComplexF64.(R) .+ ComplexF64.(R)')

    F_h = eigen(Hermitian(H_herm))
    eps = F_h.values
    V = F_h.vectors
    R_e = V' * R_herm * V
    n_occ = clamp.(real.(diag(R_e)), 0.0, 1.0)

    Q_list = [ComplexF64.(Q20_op), ComplexF64.(Q22_op)]
    Q_eig = [V' * Q * V for Q in Q_list]
    J_eig = [V' * ComplexF64.(Jop) * V for Jop in J_ops]

    Pi_0 = zeros(Float64, 2, 2)
    Pi_eta = zeros(Float64, 2, 2)
    for nu in 1:2
        dR_0, dR_eta = _dualfreq_fam_response(eps, n_occ, Q_eig[nu])
        for mu in 1:2
            Pi_0[mu, nu] = -real(tr(Q_eig[mu] * dR_0))
            Pi_eta[mu, nu] = -real(tr(Q_eig[mu] * dR_eta))
        end
    end
    M_minus1 = 0.5 .* (0.5 .* (Pi_0 .+ Pi_0'))
    M_minus3 = 0.5 .* (0.5 .* (Pi_eta .+ Pi_eta'))

    M1_qrpa = zeros(Float64, 2, 2)
    M3_qrpa = zeros(Float64, 2, 2)
    @inbounds for j in 1:m, i in (j + 1):m
        dE = eps[i] - eps[j]
        dn = n_occ[j] - n_occ[i]
        if dE > 1e-9 && abs(dn) > 1e-14
            invE = 1.0 / dE
            invE3 = invE^3
            for mu in 1:2, nu in 1:2
                mel = real(Q_eig[mu][j, i] * Q_eig[nu][i, j])
                M1_qrpa[mu, nu] += dn * mel * invE
                M3_qrpa[mu, nu] += dn * mel * invE3
            end
        end
    end
    M1_qrpa = 0.5 .* (M1_qrpa .+ M1_qrpa')
    M3_qrpa = 0.5 .* (M3_qrpa .+ M3_qrpa')
    fam_res = max(norm(M_minus1 - M1_qrpa), norm(M_minus3 - M3_qrpa))

    M1_inv = inv(Symmetric(M_minus1 + 1e-14 * I))
    B_qq = 0.5 .* (M1_inv * M_minus3 * M1_inv)
    B_qq = 0.5 .* (B_qq .+ B_qq')

    g_rad = deg2rad(Float64(gamma_deg))
    U_pol = [cos(g_rad) -sin(g_rad); sin(g_rad) cos(g_rad)]
    B_pol = (q_scale^2) .* (transpose(U_pol) * B_qq * U_pol)
    B_pol = 0.5 .* (B_pol .+ B_pol')
    B_bb = B_pol[1, 1]
    B_bg = B_pol[1, 2]
    B_gg = B_pol[2, 2]

    J_vals = zeros(Float64, 3)
    for k in 1:3
        dR_J, _ = _dualfreq_fam_response(eps, n_occ, J_eig[k])
        J_fam = max(0.0, -real(tr(J_eig[k] * dR_J)))
        J_pair = 0.0
        @inbounds for j in 1:m, i in (j + 1):m
            dE = eps[i] - eps[j]
            dn = n_occ[j] - n_occ[i]
            if dE > 1e-9 && abs(dn) > 1e-14
                J_pair += 2.0 * dn * abs2(J_eig[k][j, i]) / dE
            end
        end
        fam_res = max(fam_res, abs(J_fam - max(0.0, J_pair)))
        J_vals[k] = max(0.0, J_pair)
    end

    return (
        M_minus1 = M_minus1,
        M_minus3 = M_minus3,
        M_minus1_qrpa = M1_qrpa,
        M_minus3_qrpa = M3_qrpa,
        B_qq = B_qq,
        B_polar = B_pol,
        B_bb = B_bb,
        B_bg = B_bg,
        B_gg = B_gg,
        J_x = J_vals[1],
        J_y = J_vals[2],
        J_z = J_vals[3],
        fam_res = fam_res,
    )
end

function _gl_quad(n::Int, a::Float64, b::Float64)
    beta = [k / sqrt(4.0 * k^2 - 1.0) for k in 1:(n - 1)]
    F = eigen(SymTridiagonal(zeros(n), beta))
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    return mid .+ half .* F.values, half .* (2.0 .* (F.vectors[1, :] .^ 2))
end

function _eval_bohr_basis(J::Int, b::Float64, g::Float64, b_osc::Float64)
    u = (b / b_osc)^2
    x = b / b_osc
    env = exp(-0.5 * u)
    c3 = cos(3.0 * g)
    s3 = sin(3.0 * g)

    if J == 0
        exps = [(p, q) for q in 0:2 for p in 0:4 if p + 1.5 * q <= 4.5]
        nbas = length(exps)
        P = zeros(1, nbas); dPb = zeros(1, nbas); dPg = zeros(1, nbas)
        for (idx, (p, q)) in enumerate(exps)
            pow_x = 2 * p + 3 * q
            val = (x^pow_x) * (c3^q) * env
            df_db = ((pow_x / b) - (b / (b_osc^2))) * val
            df_dg = q == 0 ? 0.0 : (x^pow_x) * (-3.0 * q * (c3^(q - 1)) * s3) * env / b
            P[1, idx] = val; dPb[1, idx] = df_db; dPg[1, idx] = df_dg
        end
        return P, dPb, dPg
    elseif J == 2
        exps = [(t, p, q) for t in 1:2 for q in 0:1 for p in 0:3 if p + q <= 3]
        nbas = length(exps)
        P = zeros(2, nbas); dPb = zeros(2, nbas); dPg = zeros(2, nbas)
        c1, s1 = cos(g), sin(g)
        c2, s2 = cos(2.0 * g), sin(2.0 * g)
        for (idx, (t, p, q)) in enumerate(exps)
            pow_x = t + 2 * p + 3 * q
            ang = t == 1 ? (c1, s1) : (c2, -s2)
            dang = t == 1 ? (-s1, c1) : (-2.0 * s2, -2.0 * c2)
            rad = (x^pow_x) * (c3^q) * env
            drad_db = ((pow_x / b) - (b / (b_osc^2))) * rad
            dc3_dg = q == 0 ? 0.0 : -3.0 * q * (c3^(q - 1)) * s3
            for k in 1:2
                P[k, idx] = rad * ang[k]
                dPb[k, idx] = drad_db * ang[k]
                dPg[k, idx] = (rad * dang[k] + (x^pow_x) * dc3_dg * env * ang[k]) / b
            end
        end
        return P, dPb, dPg
    elseif J == 4
        exps = [(t, p, q) for t in 1:2 for q in 0:1 for p in 0:3 if p + q <= 3]
        nbas = length(exps)
        P = zeros(3, nbas); dPb = zeros(3, nbas); dPg = zeros(3, nbas)
        c1, s1 = cos(g), sin(g)
        c2, s2 = cos(2.0 * g), sin(2.0 * g)
        ang1 = (sqrt(2.0 / 35.0) * (3.0 * c1^2 + 0.5 * s1^2),
                2.0 * sqrt(3.0 / 14.0) * s1 * c1,
                s1^2 / sqrt(2.0))
        dang1 = (sqrt(2.0 / 35.0) * (-5.0 * c1 * s1),
                 2.0 * sqrt(3.0 / 14.0) * (c1^2 - s1^2),
                 2.0 * s1 * c1 / sqrt(2.0))
        ang2 = (sqrt(2.0 / 35.0) * (3.0 * c1 * c2 - 0.5 * s1 * s2),
                sqrt(3.0 / 14.0) * (s1 * c2 - c1 * s2),
                -(s1 * s2) / sqrt(2.0))
        dang2 = (sqrt(2.0 / 35.0) * (-4.0 * s1 * c2 - 6.5 * c1 * s2),
                 sqrt(3.0 / 14.0) * (-c1 * c2 - s1 * s2),
                 -(c1 * s2 + 2.0 * s1 * c2) / sqrt(2.0))
        for (idx, (t, p, q)) in enumerate(exps)
            pow_x = (t == 1 ? 2 : 3) + 2 * p + 3 * q
            ang = t == 1 ? ang1 : ang2
            dang = t == 1 ? dang1 : dang2
            rad = (x^pow_x) * (c3^q) * env
            drad_db = ((pow_x / b) - (b / (b_osc^2))) * rad
            dc3_dg = q == 0 ? 0.0 : -3.0 * q * (c3^(q - 1)) * s3
            for k in 1:3
                P[k, idx] = rad * ang[k]
                dPb[k, idx] = drad_db * ang[k]
                dPg[k, idx] = (rad * dang[k] + (x^pow_x) * dc3_dg * env * ang[k]) / b
            end
        end
        return P, dPb, dPg
    else
        error("J = $J not supported in D2-symmetric 5DCH solver (use even J in {0, 2, 4})")
    end
end

function _build_interpolator(grid_points::Vector{FiveDCHGridPoint})
    betas = sort(unique(pt.beta2 for pt in grid_points))
    gammas_deg = sort(unique(pt.gamma_deg for pt in grid_points))
    nb = length(betas); ng = length(gammas_deg)
    pt_map = Dict((pt.beta2, pt.gamma_deg) => pt for pt in grid_points)

    is_rect = length(grid_points) == nb * ng &&
              all(haskey(pt_map, (b, g)) for b in betas, g in gammas_deg)

    return function interp(b::Float64, g_rad::Float64)
        g_deg = clamp(rad2deg(g_rad), 0.0, 60.0)
        if is_rect && nb >= 2 && ng >= 2
            ib = clamp(searchsortedlast(betas, b), 1, nb - 1)
            ig = clamp(searchsortedlast(gammas_deg, g_deg), 1, ng - 1)
            b0, b1 = betas[ib], betas[ib + 1]
            g0, g1 = gammas_deg[ig], gammas_deg[ig + 1]
            tb = b1 > b0 ? clamp((b - b0) / (b1 - b0), 0.0, 1.0) : 0.0
            tg = g1 > g0 ? clamp((g_deg - g0) / (g1 - g0), 0.0, 1.0) : 0.0

            p00 = pt_map[(b0, g0)]; p10 = pt_map[(b1, g0)]
            p01 = pt_map[(b0, g1)]; p11 = pt_map[(b1, g1)]
            w00 = (1 - tb) * (1 - tg); w10 = tb * (1 - tg)
            w01 = (1 - tb) * tg;       w11 = tb * tg
            E_p = w00 * p00.E_pes + w10 * p10.E_pes + w01 * p01.E_pes + w11 * p11.E_pes
            B_bb = w00 * p00.B_bb + w10 * p10.B_bb + w01 * p01.B_bb + w11 * p11.B_bb
            B_bg = w00 * p00.B_bg + w10 * p10.B_bg + w01 * p01.B_bg + w11 * p11.B_bg
            B_gg = w00 * p00.B_gg + w10 * p10.B_gg + w01 * p01.B_gg + w11 * p11.B_gg
            function safe_Bk(pt::FiveDCHGridPoint, k::Int)
                gr = deg2rad(pt.gamma_deg)
                ang = k == 1 ? sin(gr - pi / 3)^2 : (k == 2 ? sin(gr + pi / 3)^2 : sin(gr)^2)
                Jk = k == 1 ? pt.J_x : (k == 2 ? pt.J_y : pt.J_z)
                den = 4.0 * (pt.beta2^2) * ang
                return den > 1e-12 ? Jk / den : 0.5 * (pt.B_bb + pt.B_gg)
            end
            B1 = w00 * safe_Bk(p00, 1) + w10 * safe_Bk(p10, 1) + w01 * safe_Bk(p01, 1) + w11 * safe_Bk(p11, 1)
            B2 = w00 * safe_Bk(p00, 2) + w10 * safe_Bk(p10, 2) + w01 * safe_Bk(p01, 2) + w11 * safe_Bk(p11, 2)
            B3 = w00 * safe_Bk(p00, 3) + w10 * safe_Bk(p10, 3) + w01 * safe_Bk(p01, 3) + w11 * safe_Bk(p11, 3)
            return (E_pes = E_p, B_bb = B_bb, B_bg = B_bg, B_gg = B_gg, B1 = B1, B2 = B2, B3 = B3)
        else
            wts = [1.0 / (1e-6 + (b - pt.beta2)^2 + ((g_deg - pt.gamma_deg) / 60.0)^2) for pt in grid_points]
            ws = sum(wts)
            E_p = sum(wts[i] * grid_points[i].E_pes for i in eachindex(grid_points)) / ws
            B_bb = sum(wts[i] * grid_points[i].B_bb for i in eachindex(grid_points)) / ws
            B_bg = sum(wts[i] * grid_points[i].B_bg for i in eachindex(grid_points)) / ws
            B_gg = sum(wts[i] * grid_points[i].B_gg for i in eachindex(grid_points)) / ws
            Bm = 0.5 * (B_bb + B_gg)
            return (E_pes = E_p, B_bb = B_bb, B_bg = B_bg, B_gg = B_gg, B1 = Bm, B2 = Bm, B3 = Bm)
        end
    end
end

function solve_5dch_bohr_hamiltonian(
    grid_points::Vector{FiveDCHGridPoint};
    J_list::Vector{Int} = [0, 2, 4],
    b_osc::Union{Nothing, Float64} = nothing,
    e2_scale::Float64 = 1.0,
)
    @assert !isempty(grid_points)
    betas_u = sort(unique(pt.beta2 for pt in grid_points))
    gammas_u = sort(unique(pt.gamma_deg for pt in grid_points))
    b_max_grid = max(maximum(betas_u), 0.35)
    mesh = QuadrupoleMesh2D(betas_u, gammas_u, b_max_grid)

    E_min = minimum(pt.E_pes for pt in grid_points)
    B_avg = sum(0.5 * (pt.B_bb + pt.B_gg) for pt in grid_points) / length(grid_points)
    E_max = maximum(pt.E_pes for pt in grid_points)
    C_est = max(2.0 * (E_max - E_min) / (b_max_grid^2), 5.0)
    b_sc = b_osc === nothing ? clamp((B_avg * C_est)^(-0.25), 0.10, 0.60) : Float64(b_osc)

    b_int_max = max(b_max_grid, 4.8 * b_sc)
    betas_q, wb = _gl_quad(28, 1e-5, b_int_max)
    gammas_q, wg = _gl_quad(24, 1e-5, pi / 3.0 - 1e-5)

    interp = _build_interpolator(grid_points)
    nb = length(betas_q); ng = length(gammas_q)
    quad_data = Matrix{NamedTuple{(:b, :g, :wt, :E_pes, :Binv, :J1, :J2, :J3),
                                  Tuple{Float64, Float64, Float64, Float64, Matrix{Float64}, Float64, Float64, Float64}}}(undef, nb, ng)
    for (ib, b) in enumerate(betas_q), (ig, g) in enumerate(gammas_q)
        ip = interp(min(b, b_max_grid), g)
        E_b = if b <= b_max_grid
            ip.E_pes
        else
            ip.E_pes + 0.5 * C_est * (b^2 - b_max_grid^2)
        end
        Bmat = [ip.B_bb ip.B_bg; ip.B_bg ip.B_gg]
        detB = max(Bmat[1, 1] * Bmat[2, 2] - Bmat[1, 2]^2, 1e-12)
        Binv = inv(Symmetric(Bmat))
        B1 = max(ip.B1, 1e-6); B2 = max(ip.B2, 1e-6); B3 = max(ip.B3, 1e-6)
        J1 = 4.0 * B1 * b^2 * sin(g - pi / 3.0)^2
        J2 = 4.0 * B2 * b^2 * sin(g + pi / 3.0)^2
        J3 = 4.0 * B3 * b^2 * sin(g)^2
        sqrtG = 2.0 * sqrt(detB * B1 * B2 * B3) * (b^4) * abs(sin(3.0 * g))
        wt = wb[ib] * wg[ig] * sqrtG
        quad_data[ib, ig] = (b = b, g = g, wt = wt, E_pes = E_b, Binv = Binv, J1 = J1, J2 = J2, J3 = J3)
    end

    abs_energies = Dict{Int, Vector{Float64}}()
    wavefuncs = Dict{Int, Matrix{Float64}}()
    orth_transforms = Dict{Int, Matrix{Float64}}()

    for J in J_list
        P0, _, _ = _eval_bohr_basis(J, 0.2, 0.3, b_sc)
        nbas = size(P0, 2); nk = size(P0, 1)
        H = zeros(Float64, nbas, nbas)
        S = zeros(Float64, nbas, nbas)
        Ks = collect(0:2:J)

        for ig in 1:ng, ib in 1:nb
            qd = quad_data[ib, ig]
            b = qd.b; g = qd.g; wt = qd.wt
            Trot = zeros(Float64, nk, nk)
            for (a, K) in enumerate(Ks)
                Trot[a, a] = 0.25 * (1.0 / qd.J1 + 1.0 / qd.J2) * (J * (J + 1) - K^2) + 0.5 / qd.J3 * K^2
                if a < nk
                    fac = -0.125 * sqrt(1.0 + (K == 0 ? 1.0 : 0.0)) * (1.0 / qd.J1 - 1.0 / qd.J2) *
                          sqrt((J - K) * (J - K - 1) * (J + K + 1) * (J + K + 2))
                    Trot[a, a + 1] = fac
                    Trot[a + 1, a] = fac
                end
            end

            P, dPb, dPg = _eval_bohr_basis(J, b, g, b_sc)
            Binv = qd.Binv
            S .+= wt .* (transpose(P) * P)
            T_vib = 0.5 .* (Binv[1, 1] .* (transpose(dPb) * dPb) .+
                            Binv[1, 2] .* (transpose(dPb) * dPg .+ transpose(dPg) * dPb) .+
                            Binv[2, 2] .* (transpose(dPg) * dPg))
            H .+= wt .* (T_vib .+ transpose(P) * (Trot * P) .+ qd.E_pes .* (transpose(P) * P))
        end

        Fs = eigen(Symmetric(S))
        keep = Fs.values .> 1e-10 * maximum(Fs.values)
        W = Fs.vectors[:, keep] * Diagonal(1.0 ./ sqrt.(Fs.values[keep]))
        H_orth = Symmetric(transpose(W) * H * W)
        F_h = eigen(H_orth)
        abs_energies[J] = F_h.values
        wavefuncs[J] = W * F_h.vectors
        orth_transforms[J] = W
    end

    E_gs = haskey(abs_energies, 0) ? abs_energies[0][1] : minimum(minimum(v) for v in values(abs_energies))
    energies_Jpi = Dict{Int, Vector{Float64}}(J => (vals .- E_gs) for (J, vals) in abs_energies)

    B_E2 = Dict{Tuple{Tuple{Int, Int}, Tuple{Int, Int}}, Float64}()
    if haskey(wavefuncs, 0) && haskey(wavefuncs, 2)
        C0 = wavefuncs[0]; C2 = wavefuncs[2]
        n0 = size(C0, 2); n2 = size(C2, 2)
        P0_ex, _, _ = _eval_bohr_basis(0, 0.2, 0.3, b_sc)
        P2_ex, _, _ = _eval_bohr_basis(2, 0.2, 0.3, b_sc)
        M02_bas = zeros(Float64, size(P0_ex, 2), size(P2_ex, 2))
        for ig in 1:ng, ib in 1:nb
            qd = quad_data[ib, ig]
            P0, _, _ = _eval_bohr_basis(0, qd.b, qd.g, b_sc)
            P2, _, _ = _eval_bohr_basis(2, qd.b, qd.g, b_sc)
            q_intr = e2_scale * qd.b .* [cos(qd.g), sin(qd.g)]
            M02_bas .+= qd.wt .* (transpose(P0) * (transpose(q_intr) * P2))
        end
        M02 = transpose(C0) * M02_bas * C2
        for nf in 1:min(2, n0), ni in 1:min(2, n2)
            val = (M02[nf, ni]^2) / 5.0
            B_E2[((2, ni), (0, nf))] = val
            B_E2[((0, nf), (2, ni))] = 5.0 * val
        end
    end

    if haskey(wavefuncs, 2) && haskey(wavefuncs, 4)
        C2 = wavefuncs[2]; C4 = wavefuncs[4]
        P2_ex, _, _ = _eval_bohr_basis(2, 0.2, 0.3, b_sc)
        P4_ex, _, _ = _eval_bohr_basis(4, 0.2, 0.3, b_sc)
        M24_bas = zeros(Float64, size(P2_ex, 2), size(P4_ex, 2))
        c00 = sqrt(18.0 / 35.0); c02 = sqrt(2.0 * 3.0 / 14.0)
        c20 = sqrt(2.0 * 1.0 / 70.0); c22 = sqrt(3.0 / 14.0); c24 = 1.0
        for ig in 1:ng, ib in 1:nb
            qd = quad_data[ib, ig]
            P2, _, _ = _eval_bohr_basis(2, qd.b, qd.g, b_sc)
            P4, _, _ = _eval_bohr_basis(4, qd.b, qd.g, b_sc)
            q0 = e2_scale * qd.b * cos(qd.g)
            q2 = e2_scale * qd.b * sin(qd.g) / sqrt(2.0)
            C_intr = [c00 * q0  c02 * q2  0.0;
                      c20 * q2  c22 * q0  c24 * q2]
            M24_bas .+= qd.wt .* (transpose(P2) * (C_intr * P4))
        end
        M24 = transpose(C2) * M24_bas * C4
        val = 5.0 * (M24[1, 1]^2) / 9.0
        B_E2[((4, 1), (2, 1))] = val
        B_E2[((2, 1), (4, 1))] = (9.0 / 5.0) * val
    end

    return FiveDCHSolution(mesh, grid_points, energies_Jpi, B_E2, wavefuncs, J_list, E_gs)
end

end # module Collective5DCH
