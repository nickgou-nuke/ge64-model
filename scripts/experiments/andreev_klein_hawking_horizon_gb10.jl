# SPDX-License-Identifier: Apache-2.0
# Unified Horizon Scattering: Andreev (Δ), Klein (2M*), SU(1,1) Superradiance,
# Jackiw-Rebbi Zero Mode, and Weyl-Pivot Bruhat Crossing

module AndreevKleinHawkingHorizon

using LinearAlgebra
using Printf

export HBAR_C_MEV_FM,
       REPORT_PATH,
       solve_bdg_eigenvector,
       solve_btk_scattering,
       beenakker_abs_matrix,
       sns_secular_function,
       solve_sns_abs,
       solve_dirac_step_klein,
       solve_su11_superradiance,
       solve_su11_multistep,
       solve_kg_superradiant_step,
       solve_jackiw_rebbi_lattice,
       verify_weyl_pivot_bruhat_crossing,
       run_horizon_suite

const _REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const HBAR_C_MEV_FM = 197.3269804
const REPORT_PATH = joinpath(_REPO_ROOT, "runs", "andreev_klein_hawking_horizon_report.txt")

# ---------------------------------------------------------------------------
# 1. BdG Eigenvector, BTK 4x4 NS Scattering, and Beenakker SNS ABS Solver
# ---------------------------------------------------------------------------

"""
    solve_bdg_eigenvector(E, Delta)

Assemble the 2×2 Bogoliubov–de Gennes Hamiltonian H_BdG(ξ, Δ) = [ξ Δ; Δ -ξ]
for quasiparticle energy E > Δ > 0 with ξ = sqrt(E^2 - Δ^2), extract the
positive-energy eigenvector χ = (u0, v0)^T via Symmetric eigendecomposition,
and verify residual, normalization, and coherence identities.
"""
function solve_bdg_eigenvector(E::Real, Delta::Real)
    Delta > 0 || throw(ArgumentError("Pairing gap Delta must be positive, got $Delta"))
    E > Delta || throw(ArgumentError("Energy E=$E must exceed Delta=$Delta for propagating BdG mode"))

    Ef = Float64(E)
    Df = Float64(Delta)
    xi = sqrt(Ef^2 - Df^2)
    H_bdg = [xi Df; Df -xi]
    eig = eigen(Symmetric(H_bdg))
    idx_pos = argmin(abs.(eig.values .- Ef))
    chi = copy(eig.vectors[:, idx_pos])
    if chi[1] < 0
        chi = -chi
    end
    u0, v0 = chi[1], chi[2]

    residual = norm(H_bdg * chi - Ef * chi)
    norm_err = abs(u0^2 + v0^2 - 1.0)
    uv_err = abs(u0 * v0 - Df / (2.0 * Ef))
    coherence_err = abs((u0^2 - v0^2)^2 + 4.0 * u0^2 * v0^2 - 1.0)

    return (
        u0 = u0,
        v0 = v0,
        xi = xi,
        H_bdg = H_bdg,
        eigenvalue = eig.values[idx_pos],
        residual = residual,
        norm_err = norm_err,
        uv_err = uv_err,
        coherence_err = coherence_err,
    )
end

"""
    solve_btk_scattering(E, Delta, Z)

Solve the 4×4 complex Blonder–Tinkham–Klapwijk (BTK) boundary-condition linear
system at an N/S interface with pairing gap Δ > 0, dimensionless δ-barrier
strength Z ≥ 0, and quasiparticle energy E > 0 for (r_N, r_A, t_e, t_h).
Verifies boundary-condition residual and probability current conservation:
- Sub-gap (0 < E < Δ): |r_A|^2 + |r_N|^2 = 1 (zero quasiparticle transmission).
- Above-gap (E > Δ): |r_A|^2 + |r_N|^2 + (|t_e|^2 + |t_h|^2)*(u0^2 - v0^2) = 1.
"""
function solve_btk_scattering(E::Real, Delta::Real, Z::Real)
    Delta > 0 || throw(ArgumentError("Pairing gap Delta must be positive, got $Delta"))
    E > 0 || throw(ArgumentError("Energy E must be positive, got $E"))
    Z >= 0 || throw(ArgumentError("Barrier parameter Z must be non-negative, got $Z"))

    Ef = Float64(E)
    Df = Float64(Delta)
    Zf = Float64(Z)
    is_subgap = Ef < Df

    if is_subgap
        gamma = (Ef - im * sqrt(Df^2 - Ef^2)) / Df
        u_S = ComplexF64(1.0 / sqrt(2.0))
        v_S = gamma / sqrt(2.0)
    elseif Ef == Df
        u_S = ComplexF64(1.0 / sqrt(2.0))
        v_S = ComplexF64(1.0 / sqrt(2.0))
    else
        bdg = solve_bdg_eigenvector(Ef, Df)
        u_S = ComplexF64(bdg.u0)
        v_S = ComplexF64(bdg.v0)
    end

    # Unknown vector x = [r_N, r_A, t_e, t_h]^T
    M_btk = ComplexF64[
        -1.0           0.0            u_S   v_S;
         0.0          -1.0            v_S   u_S;
         1.0 + 2im*Zf  0.0            u_S  -v_S;
         0.0          -(1.0 - 2im*Zf) v_S  -u_S
    ]
    rhs_btk = ComplexF64[1.0, 0.0, 1.0 - 2im * Zf, 0.0]

    sol = M_btk \ rhs_btk
    r_N, r_A, t_e, t_h = sol[1], sol[2], sol[3], sol[4]
    bc_residual = norm(M_btk * sol - rhs_btk)

    R_N = abs2(r_N)
    R_A = abs2(r_A)
    T_qp = is_subgap ? 0.0 : (abs2(t_e) + abs2(t_h)) * real(u_S^2 - v_S^2)
    current_sum = R_A + R_N + T_qp
    current_err = abs(current_sum - 1.0)

    return (
        r_N = r_N,
        r_A = r_A,
        t_e = t_e,
        t_h = t_h,
        R_N = R_N,
        R_A = R_A,
        T_qp = T_qp,
        current_sum = current_sum,
        current_err = current_err,
        bc_residual = bc_residual,
        is_subgap = is_subgap,
        u_S = u_S,
        v_S = v_S,
    )
end

"""
    beenakker_abs_matrix(E, Delta, tau, phi)

Construct the 2×2 Beenakker Andreev-bound-state scattering matrix
M_ABS(E, φ) = I_2 - exp(-2i α(E)) U_φ, where α(E) = acos(E/Δ),
S_N = [√(1-τ) √τ; √τ -√(1-τ)], and
U_φ = S_N^* diag(e^{-iφ/2}, e^{iφ/2}) S_N diag(e^{iφ/2}, e^{-iφ/2}).
"""
function beenakker_abs_matrix(E::Real, Delta::Real, tau::Real, phi::Real)
    Delta > 0 || throw(ArgumentError("Pairing gap Delta must be positive, got $Delta"))
    0 < tau <= 1 || throw(ArgumentError("Transparency tau must lie in (0, 1], got $tau"))
    abs(E) <= Delta || throw(ArgumentError("Sub-gap energy |E|=$E must not exceed Delta=$Delta"))

    r = sqrt(1.0 - Float64(tau))
    t = sqrt(Float64(tau))
    S_N = ComplexF64[r t; t -r]
    D_plus = Diagonal(ComplexF64[exp(0.5im * phi), exp(-0.5im * phi)])
    D_minus = Diagonal(ComplexF64[exp(-0.5im * phi), exp(0.5im * phi)])
    U_phi = conj.(S_N) * D_minus * S_N * D_plus
    alpha = acos(clamp(Float64(E) / Float64(Delta), -1.0, 1.0))
    I2 = Matrix{ComplexF64}(I, 2, 2)
    M_ABS = I2 - exp(-2.0im * alpha) * U_phi
    M_phase_removed = exp(1.0im * alpha) * I2 - exp(-1.0im * alpha) * U_phi
    return (M_ABS = M_ABS, M_phase_removed = M_phase_removed, U_phi = U_phi, alpha = alpha)
end

"""
    sns_secular_function(E, Delta, tau, phi)

Evaluate the phase-removed real Beenakker secular determinant
f_ABS(E, φ) = Re det(e^{iα(E)} I_2 - e^{-iα(E)} U_φ), which eliminates the
spurious cos(2α) = 0 roots at E = ±Δ/√2 present in Re det M_ABS(E, φ).
"""
function sns_secular_function(E::Real, Delta::Real, tau::Real, phi::Real)
    res = beenakker_abs_matrix(E, Delta, tau, phi)
    d = det(res.M_phase_removed)
    return real(d)
end

function _bisect_monotone(f, a::Float64, b::Float64; tol::Float64=1e-14, maxiter::Int=100)
    fa = f(a)
    fb = f(b)
    if abs(fa) <= tol
        return a
    end
    if abs(fb) <= tol
        return b
    end
    fa * fb <= 0 || throw(ArgumentError("Root not bracketed on [$a, $b]: f(a)=$fa, f(b)=$fb"))
    lo, hi = a, b
    flo = fa
    for _ in 1:maxiter
        mid = 0.5 * (lo + hi)
        fmid = f(mid)
        if abs(fmid) <= tol || 0.5 * (hi - lo) <= tol * max(1.0, abs(mid))
            return mid
        end
        if flo * fmid <= 0
            hi = mid
        else
            lo = mid
            flo = fmid
        end
    end
    return 0.5 * (lo + hi)
end

"""
    solve_sns_abs(Delta, tau, phi; tol=1e-14)

Find the positive and negative Andreev bound-state energies on [-Δ, Δ] by
bisection on the phase-removed real secular function f_ABS(E, φ), verify
singular values of M_ABS(E, φ), and cross-check against Δ√(1 - τ sin^2(φ/2)).
"""
function solve_sns_abs(Delta::Real, tau::Real, phi::Real; tol::Real=1e-14)
    Df = Float64(Delta)
    tf = Float64(tau)
    pf = Float64(phi)
    f(E) = sns_secular_function(E, Df, tf, pf)

    E_pos = _bisect_monotone(f, 0.0, Df; tol=Float64(tol))
    E_neg = _bisect_monotone(f, -Df, 0.0; tol=Float64(tol))
    E_4pi = cos(0.5 * pf) >= 0.0 ? E_pos : E_neg

    mat_pos = beenakker_abs_matrix(E_pos, Df, tf, pf)
    mat_neg = beenakker_abs_matrix(E_neg, Df, tf, pf)
    sv_min_pos = svdvals(mat_pos.M_ABS)[end]
    sv_min_neg = svdvals(mat_neg.M_ABS)[end]
    imag_det_err = abs(imag(det(mat_pos.M_phase_removed)))
    f_val = f(E_pos)

    analytic_E = Df * sqrt(max(0.0, 1.0 - tf * sin(0.5 * pf)^2))
    analytic_err = abs(E_pos - analytic_E)

    return (
        E_pos = E_pos,
        E_neg = E_neg,
        E_4pi = E_4pi,
        f_val = f_val,
        imag_det_err = imag_det_err,
        sv_min = sv_min_pos,
        sv_min_neg = sv_min_neg,
        analytic_E = analytic_E,
        analytic_err = analytic_err,
    )
end

# ---------------------------------------------------------------------------
# 2. General 1D Dirac Step Klein Tunneling (Exact +M* Sign & 2x2 Continuity)
# ---------------------------------------------------------------------------

"""
    solve_dirac_step_klein(E_inc, M_star, V_0)

Solve 1D Dirac step scattering across potential V(x) = V_0 Θ(x) in natural
relativistic units (ħ = c = 1, energies/masses in MeV) via direct 2×2 spinor
continuity matching ψ_L(0) = ψ_R(0) with the exact +M* denominator (E - V_0 + M*).
Supports three physical regimes:
- `:subthreshold` (`E_inc - V_0 > M_star`)
- `:evanescent` (`|E_inc - V_0| < M_star`)
- `:supercritical_klein` (`E_inc - V_0 < -M_star`, causal `p_trans = -q_sea`)

Computes Dirac current j(ψ) = Re(ψ† σ_1 ψ) independently and checks
j_inc + j_refl = j_trans, plus the negative-Krein superradiant branch.
"""
function solve_dirac_step_klein(E_inc::Real, M_star::Real, V_0::Real)
    M_star > 0 || throw(ArgumentError("Effective mass M_star must be positive, got $M_star"))
    E_inc > M_star || throw(ArgumentError("Incident energy E_inc=$E_inc must exceed M_star=$M_star"))

    Ef = Float64(E_inc)
    Mf = Float64(M_star)
    Vf = Float64(V_0)
    E_rel = Ef - Vf
    denom_L = Ef + Mf
    denom_R = E_rel + Mf
    abs(denom_R) > 1e-14 || throw(ArgumentError("Singular Dirac sea threshold E_inc - V_0 + M_star = 0"))

    k_in = sqrt(Ef^2 - Mf^2)
    alpha_L = k_in / denom_L

    if E_rel >= Mf
        regime = :subthreshold
        q_trans = sqrt(max(0.0, E_rel^2 - Mf^2))
        p_trans = ComplexF64(q_trans)
        kappa_K = ComplexF64((k_in * denom_R) / (q_trans * denom_L))
    elseif abs(E_rel) < Mf
        regime = :evanescent
        q_trans = sqrt(Mf^2 - E_rel^2)
        p_trans = im * ComplexF64(q_trans)
        kappa_K = ComplexF64((k_in * denom_R) / (p_trans * denom_L))
    else
        regime = :supercritical_klein
        q_trans = sqrt(E_rel^2 - Mf^2)
        # Causal right-moving Dirac sea wave packet (v_g = p / (E - V_0) > 0) requires p_trans = -q_sea
        p_trans = ComplexF64(sign(denom_R) * q_trans) # = -q_trans since denom_R = E - V_0 + M* < 0
        kappa_K = ComplexF64((k_in * denom_R) / (q_trans * denom_L))
    end

    chi_R = p_trans / denom_R
    A_mat = ComplexF64[-1.0 1.0; alpha_L chi_R]
    b_vec = ComplexF64[1.0, alpha_L]
    sol = A_mat \ b_vec
    r, t = sol[1], sol[2]

    psi_inc = ComplexF64[1.0, alpha_L]
    psi_refl = r * ComplexF64[1.0, -alpha_L]
    psi_trans = t * ComplexF64[1.0, chi_R]
    continuity_err = norm((psi_inc + psi_refl) - psi_trans)

    sigma1 = ComplexF64[0.0 1.0; 1.0 0.0]
    dirac_current(psi) = real(dot(psi, sigma1 * psi))
    j_inc = dirac_current(psi_inc)
    j_refl = dirac_current(psi_refl)
    j_trans = dirac_current(psi_trans)

    R = abs2(r)
    T_klein = j_trans / j_inc
    current_err = abs(j_inc + j_refl - j_trans) / j_inc

    # Analytical cross-check: r = (κ_K + 1)/(κ_K - 1) in Klein regime, or (κ_K - 1)/(κ_K + 1) below threshold
    if regime == :supercritical_klein
        r_ana = (kappa_K + 1.0) / (kappa_K - 1.0)
        t_ana = 2.0 * kappa_K / (kappa_K - 1.0)
    else
        r_ana = (kappa_K - 1.0) / (kappa_K + 1.0)
        t_ana = 2.0 * kappa_K / (kappa_K + 1.0)
    end
    analytic_r_err = abs(r - r_ana)
    analytic_t_err = abs(t - t_ana)

    # Negative-Krein superradiant branch (p_trans = +q_sea in supercritical Klein regime)
    if regime == :supercritical_klein
        chi_R_sr = ComplexF64(q_trans) / denom_R
        A_sr = ComplexF64[-1.0 1.0; alpha_L chi_R_sr]
        sol_sr = A_sr \ b_vec
        r_sr, t_sr = sol_sr[1], sol_sr[2]
        psi_trans_sr = t_sr * ComplexF64[1.0, chi_R_sr]
        j_trans_sr = dirac_current(psi_trans_sr)
        T_sr = j_trans_sr / j_inc # negative Krein current
        sr_flux_err = abs(abs2(r_sr) - abs(T_sr) - 1.0)
    else
        r_sr = ComplexF64(NaN)
        t_sr = ComplexF64(NaN)
        T_sr = NaN
        sr_flux_err = NaN
    end

    return (
        regime = regime,
        E_inc = Ef,
        M_star = Mf,
        V_0 = Vf,
        k_in = k_in,
        q_trans = q_trans,
        p_trans = p_trans,
        kappa_K = kappa_K,
        r = r,
        t = t,
        R = R,
        T_klein = T_klein,
        j_inc = j_inc,
        j_refl = j_refl,
        j_trans = j_trans,
        continuity_err = continuity_err,
        current_err = current_err,
        analytic_r_err = analytic_r_err,
        analytic_t_err = analytic_t_err,
        r_sr = r_sr,
        t_sr = t_sr,
        T_sr = T_sr,
        sr_flux_err = sr_flux_err,
    )
end

# ---------------------------------------------------------------------------
# 3. SU(1,1) Exponential Transfer Matrix & 1D Klein-Gordon Superradiant Step
# ---------------------------------------------------------------------------

"""
    solve_su11_superradiance(delta, kappa, L)

Construct an SU(1,1) transfer matrix by genuine Lie-algebra exponentiation
M = exp(L * [iδ κ; κ* -iδ]) (no hardcoded cosh/sinh), and verify Krein-unitarity
M† J M = J, det(M) = 1, and |α|^2 - |β|^2 = 1.
"""
function solve_su11_superradiance(delta::Real, kappa::Number, L::Real)
    k_c = ComplexF64(kappa)
    d_f = Float64(delta)
    L_f = Float64(L)

    G = ComplexF64[im * d_f k_c; conj(k_c) -im * d_f]
    M = exp(L_f * G)
    J_krein = ComplexF64[1.0 0.0; 0.0 -1.0]

    alpha = M[1, 1]
    beta = M[1, 2]
    R_sq = abs2(alpha)
    T_sq = abs2(beta)

    krein_err = norm(M' * J_krein * M - J_krein)
    det_err = abs(det(M) - 1.0)
    flux_err = abs(R_sq - T_sq - 1.0)
    sym_err = max(abs(M[2, 2] - conj(alpha)), abs(M[2, 1] - conj(beta)))

    return (
        M = M,
        G = G,
        alpha = alpha,
        beta = beta,
        R_sq = R_sq,
        T_sq = T_sq,
        krein_err = krein_err,
        det_err = det_err,
        flux_err = flux_err,
        sym_err = sym_err,
    )
end

"""
    solve_su11_multistep(dzs, deltas, kappas)

Construct a spatially inhomogeneous SU(1,1) transfer matrix as the ordered
product M = ∏_k exp(Δz_k G_k) over piecewise-constant segments, verifying
Krein-unitarity M† J M = J, det(M) = 1, and |α|^2 - |β|^2 = 1.
"""
function solve_su11_multistep(
    dzs::AbstractVector{<:Real},
    deltas::AbstractVector{<:Real},
    kappas::AbstractVector{<:Number},
)
    length(dzs) == length(deltas) == length(kappas) ||
        throw(ArgumentError("dzs, deltas, and kappas must have identical length"))
    !isempty(dzs) || throw(ArgumentError("At least one step is required"))

    M = Matrix{ComplexF64}(I, 2, 2)
    for (dz, d, k) in zip(dzs, deltas, kappas)
        k_c = ComplexF64(k)
        G_k = ComplexF64[im * Float64(d) k_c; conj(k_c) -im * Float64(d)]
        M = exp(Float64(dz) * G_k) * M
    end

    J_krein = ComplexF64[1.0 0.0; 0.0 -1.0]
    alpha = M[1, 1]
    beta = M[1, 2]
    R_sq = abs2(alpha)
    T_sq = abs2(beta)

    return (
        M = M,
        alpha = alpha,
        beta = beta,
        R_sq = R_sq,
        T_sq = T_sq,
        krein_err = norm(M' * J_krein * M - J_krein),
        det_err = abs(det(M) - 1.0),
        flux_err = abs(R_sq - T_sq - 1.0),
        sym_err = max(abs(M[2, 2] - conj(alpha)), abs(M[2, 1] - conj(beta))),
    )
end

"""
    solve_kg_superradiant_step(omega, m, V_0)

Solve 1D Klein–Gordon supercritical step scattering (ω - V(x))^2 φ = (-∂_x^2 + m^2) φ
for ω > m > 0 and V_0 > ω + m via 2×2 matching of (φ(0), φ'(0)), verifying
bosonic Krein-flux superradiance |r_KG|^2 - (q/k)|t_KG|^2 = 1 with |r_KG|^2 > 1.
"""
function solve_kg_superradiant_step(omega::Real, m::Real, V_0::Real)
    m > 0 || throw(ArgumentError("Mass m must be positive, got $m"))
    omega > m || throw(ArgumentError("Frequency omega=$omega must exceed mass m=$m"))
    V_0 > omega + m || throw(ArgumentError("Potential V_0=$V_0 must exceed omega + m = $(omega + m)"))

    wf = Float64(omega)
    mf = Float64(m)
    Vf = Float64(V_0)
    k = sqrt(wf^2 - mf^2)
    q = sqrt((wf - Vf)^2 - mf^2)
    abs(k - q) > 1e-14 || throw(ArgumentError("Degenerate Klein-Gordon step resonance k == q (V_0 = 2*omega)"))

    # φ_L(x) = e^{ikx} + r e^{-ikx}, φ_R(x) = t e^{-iqx} (v_g = p / (ω - V_0) > 0 => p = -q)
    # Continuity: -r + t = 1; Derivative: -ik r + iq t = -ik
    A = ComplexF64[-1.0 1.0; -im * k im * q]
    b = ComplexF64[1.0, -im * k]
    sol = A \ b
    r_KG, t_KG = sol[1], sol[2]

    R_KG = abs2(r_KG)
    T_KG = (q / k) * abs2(t_KG)
    flux_err = abs(R_KG - T_KG - 1.0)
    bc_err = norm(A * sol - b)

    return (
        k = k,
        q = q,
        r_KG = r_KG,
        t_KG = t_KG,
        R_KG = R_KG,
        T_KG = T_KG,
        flux_err = flux_err,
        bc_err = bc_err,
    )
end

# ---------------------------------------------------------------------------
# 4. Jackiw-Rebbi Index-1 Lattice Dirac Operator with Explicit Units (MeV, fm)
# ---------------------------------------------------------------------------

"""
    solve_jackiw_rebbi_lattice(; L_fm=10.0, N_lat=81, M0_MeV=100.0, xi_fm=1.5, hbar_c=HBAR_C_MEV_FM)

Construct the index-1 rectangular link-midpoint finite-difference Dirac
operator D ∈ ℝ^{(N_lat-1) × N_lat} in MeV on x ∈ [-L_fm, L_fm] (in fm) with
kink mass M(x) = M0_MeV * tanh(x / xi_fm) and supersymmetric Hamiltonian
H_lat = [0 D; D' 0] ∈ ℝ^{(2N_lat-1) × (2N_lat-1)}.
Verifies chiral anticommutation {H_lat, Γ_5} = 0, exact zero mode |E_0| < 1e-12 MeV,
‖D v_0‖_2 < 1e-12 MeV, bulk spectral gap ≈ M0_MeV, chirality |⟨Ψ_0|Γ_5|Ψ_0⟩| = 1,
and sech-profile localization ratio > 1e3.
"""
function solve_jackiw_rebbi_lattice(;
    L_fm::Real = 10.0,
    N_lat::Int = 81,
    M0_MeV::Real = 100.0,
    xi_fm::Real = 1.5,
    hbar_c::Real = HBAR_C_MEV_FM,
)
    L_fm > 0 || throw(ArgumentError("Domain half-width L_fm must be positive, got $L_fm"))
    N_lat >= 5 || throw(ArgumentError("N_lat must be at least 5, got $N_lat"))
    M0_MeV > 0 || throw(ArgumentError("Mass amplitude M0_MeV must be positive, got $M0_MeV"))
    xi_fm > 0 || throw(ArgumentError("Kink width xi_fm must be positive, got $xi_fm"))
    hbar_c > 0 || throw(ArgumentError("hbar_c must be positive, got $hbar_c"))

    Lf = Float64(L_fm)
    M0 = Float64(M0_MeV)
    xi = Float64(xi_fm)
    hc = Float64(hbar_c)

    xs = collect(range(-Lf, Lf; length = N_lat))
    dx = xs[2] - xs[1]

    D = zeros(Float64, N_lat - 1, N_lat)
    for n in 1:(N_lat - 1)
        x_mid = 0.5 * (xs[n] + xs[n + 1])
        M_mid = M0 * tanh(x_mid / xi)
        D[n, n] = -hc / dx + 0.5 * M_mid
        D[n, n + 1] = hc / dx + 0.5 * M_mid
    end

    Z_top = zeros(Float64, N_lat - 1, N_lat - 1)
    Z_bot = zeros(Float64, N_lat, N_lat)
    H_lat = [Z_top D; D' Z_bot]
    Gamma5 = Diagonal(vcat(ones(Float64, N_lat - 1), -ones(Float64, N_lat)))

    anticomm_err = norm(H_lat * Gamma5 + Gamma5 * H_lat)

    eig = eigen(Symmetric(H_lat))
    abs_evals = abs.(eig.values)
    idx0 = argmin(abs_evals)
    E_0 = abs_evals[idx0]
    Psi_0 = eig.vectors[:, idx0]
    Psi_0 ./= norm(Psi_0)

    top_comp = Psi_0[1:(N_lat - 1)]
    v_0 = copy(Psi_0[N_lat:end])
    if v_0[cld(N_lat, 2)] < 0
        v_0 = -v_0
        Psi_0 = -Psi_0
    end

    Dv0_norm = norm(D * v_0)
    Dv0_rel = Dv0_norm / opnorm(D)
    top_norm = norm(top_comp)
    chirality = dot(Psi_0, Gamma5 * Psi_0)
    chirality_err = abs(abs(chirality) - 1.0)

    nonzero_evals = [e for e in abs_evals if e > 1e-8 * M0]
    E_gap = minimum(nonzero_evals)

    # Continuum Jackiw-Rebbi profile: ψ_cont(x) ∝ sech^{M0 * ξ / (ħc)}(x / ξ)
    exponent = M0 * xi / hc
    psi_cont = [sech(x / xi)^exponent for x in xs]
    psi_cont ./= norm(psi_cont)
    profile_l2_err = norm(abs.(v_0) .- psi_cont)

    center_idx = argmax(abs2.(v_0))
    edge_density = max(abs2(v_0[1]), abs2(v_0[end]))
    loc_ratio = abs2(v_0[center_idx]) / edge_density

    return (
        xs_fm = xs,
        dx_fm = dx,
        D = D,
        H_lat = H_lat,
        Gamma5 = Gamma5,
        E_0 = E_0,
        E_gap = E_gap,
        Psi_0 = Psi_0,
        v_0 = v_0,
        psi_cont = psi_cont,
        profile_l2_err = profile_l2_err,
        Dv0_norm = Dv0_norm,
        Dv0_rel = Dv0_rel,
        top_norm = top_norm,
        anticomm_err = anticomm_err,
        chirality = chirality,
        chirality_err = chirality_err,
        loc_ratio = loc_ratio,
    )
end

# ---------------------------------------------------------------------------
# 5. Weyl-Pivot Bruhat Horizon Crossing across θ = π in SO(2N)
# ---------------------------------------------------------------------------

function _rotation_block_2x2(theta::Float64)
    c, s = cos(theta), sin(theta)
    return [c -s; s c]
end

"""
    verify_weyl_pivot_bruhat_crossing(; N=2, theta_grid=collect(range(0.0, 2π; length=25)), Q_basis=nothing)

Construct a parameterized SO(2N) path R(θ) crossing the Bruhat wall at θ = π
where R(π) has an even-multiplicity -1 eigenspace, extract the exact Weyl
pivot involution W_p = I - 2 V_{-1} V_{-1}^T spanning the full -1 eigenspace,
and verify:
1. Standard Cayley chart I + R(π) is singular (σ_min < 1e-14).
2. Pivoted chart I + W_p R(θ) is well-conditioned across θ = π (cond = 1 at π).
3. Pivoted Cayley transform X_p(θ) = (I - W_p R(θ))(I + W_p R(θ))^{-1} is skew-symmetric.
4. Exact reconstruction R_rec(θ) = W_p^{-1} (I - X_p(θ))(I + X_p(θ))^{-1} = R(θ).
5. Overlap chart-transition identity W_p (I - X_p)(I + X_p)^{-1} = (I - X)(I + X)^{-1}.
"""
function verify_weyl_pivot_bruhat_crossing(;
    N::Int = 2,
    theta_grid::AbstractVector{<:Real} = collect(range(0.0, 2π; length = 25)),
    Q_basis::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
)
    N >= 1 || throw(ArgumentError("N must be at least 1, got $N"))
    dim = 2 * N

    if Q_basis === nothing
        # Deterministic non-diagonal SO(2N) basis from skew-symmetric generator
        A_gen = zeros(Float64, dim, dim)
        for i in 1:(dim - 1), j in (i + 1):dim
            val = 0.37 * sin(1.3 * i + 0.7 * j)
            A_gen[i, j] = val
            A_gen[j, i] = -val
        end
        Q0 = exp(A_gen)
    else
        size(Q_basis) == (dim, dim) || throw(ArgumentError("Q_basis must be $dim×$dim"))
        Q0 = Float64.(Matrix(Q_basis))
    end

    function R_path(theta::Real)
        B = zeros(Float64, dim, dim)
        tf = Float64(theta)
        for k in 1:N
            idx = (2 * k - 1):(2 * k)
            B[idx, idx] = _rotation_block_2x2(tf)
        end
        return Q0 * B * Q0'
    end

    I2N = Matrix{Float64}(I, dim, dim)
    R_pi = R_path(pi)
    sv_wall = svdvals(I2N + R_pi)[end]

    # Extract full -1 eigenspace of R(π) via SVD of (I + R(π))
    F_wall = svd(I2N + R_pi)
    neg_indices = findall(s -> s < 1e-10, F_wall.S)
    !isempty(neg_indices) || throw(ErrorException("R(π) has no -1 eigenspace"))
    iseven(length(neg_indices)) || throw(ErrorException("-1 eigenspace in SO(2N) must have even dimension"))
    V_neg = F_wall.Vt[neg_indices, :]'
    W_p = I2N - 2.0 * (V_neg * V_neg')

    wp_involution_err = norm(W_p * W_p - I2N)
    wp_ortho_err = norm(W_p' * W_p - I2N)
    wp_det = det(W_p)

    pivoted_pi = I2N + W_p * R_pi
    cond_pi = cond(pivoted_pi)

    max_skew_err = 0.0
    max_recon_err = 0.0
    max_transition_err = 0.0
    max_cond_near_pi = 0.0
    n_pivoted_eval = 0
    n_overlap_eval = 0

    for th in theta_grid
        tf = Float64(th)
        R_th = R_path(tf)
        P_th = I2N + W_p * R_th
        if svdvals(P_th)[end] > 1e-8
            n_pivoted_eval += 1
            if abs(tf - pi) <= 0.6
                max_cond_near_pi = max(max_cond_near_pi, cond(P_th))
            end
            X_p = (I2N - W_p * R_th) / P_th
            max_skew_err = max(max_skew_err, norm(X_p' + X_p))

            cay_Xp = (I2N - X_p) / (I2N + X_p)
            R_rec = W_p \ cay_Xp
            max_recon_err = max(max_recon_err, norm(R_rec - R_th))

            # Overlap region: standard Cayley chart also non-singular
            S_th = I2N + R_th
            if svdvals(S_th)[end] > 1e-8
                n_overlap_eval += 1
                X = (I2N - R_th) / S_th
                cay_X = (I2N - X) / (I2N + X)
                max_transition_err = max(max_transition_err, norm(W_p * cay_Xp - cay_X))
            end
        end
    end

    return (
        N = N,
        dim = dim,
        W_p = W_p,
        neg_eigenspace_dim = length(neg_indices),
        sv_wall = sv_wall,
        wp_involution_err = wp_involution_err,
        wp_ortho_err = wp_ortho_err,
        wp_det = wp_det,
        cond_pi = cond_pi,
        max_cond_near_pi = max_cond_near_pi,
        max_skew_err = max_skew_err,
        max_recon_err = max_recon_err,
        max_transition_err = max_transition_err,
        n_pivoted_eval = n_pivoted_eval,
        n_overlap_eval = n_overlap_eval,
    )
end

# ---------------------------------------------------------------------------
# 6. Full Unified Horizon Verification Suite
# ---------------------------------------------------------------------------

function run_horizon_suite()
    t0 = time()
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))

    # 1. BdG eigenvector, BTK 4x4 NS scattering, & SNS Beenakker ABS
    Delta = 1.18 # MeV (64Ge/66Ge pairing gap)
    bdg = solve_bdg_eigenvector(2.0 * Delta, Delta)
    @assert bdg.residual < 1e-13 && bdg.norm_err < 1e-14 && bdg.uv_err < 1e-14 && bdg.coherence_err < 1e-14

    btk_sub0 = solve_btk_scattering(0.5 * Delta, Delta, 0.0)
    btk_subZ = solve_btk_scattering(0.6 * Delta, Delta, 1.2)
    btk_above = solve_btk_scattering(1.8 * Delta, Delta, 0.9)
    btk_max_curr_err = maximum(
        solve_btk_scattering(e_ratio * Delta, Delta, z).current_err
        for e_ratio in (0.25, 0.75, 1.25, 2.5) for z in (0.0, 0.7, 2.0)
    )
    @assert abs(btk_sub0.R_A - 1.0) < 1e-14 && btk_sub0.R_N < 1e-14
    @assert btk_subZ.current_err < 1e-14 && btk_above.current_err < 1e-14 && btk_max_curr_err < 1e-13
    @assert btk_subZ.bc_residual < 1e-14 && btk_above.bc_residual < 1e-14

    phi_grid = range(0.0, 4pi; length = 25)
    abs_tau1 = [solve_sns_abs(Delta, 1.0, phi) for phi in phi_grid]
    abs_tau08 = [solve_sns_abs(Delta, 0.8, phi) for phi in phi_grid]
    abs_sv_max = max(maximum(a.sv_min for a in abs_tau1), maximum(a.sv_min for a in abs_tau08))
    abs_4pi_err = abs(abs_tau1[1].E_4pi - Delta) +
                  abs(abs_tau1[13].E_4pi + Delta) +
                  abs(abs_tau1[end].E_4pi - Delta)
    avoided_gap = 2.0 * minimum(a.E_pos for a in abs_tau08)
    expected_gap = 2.0 * Delta * sqrt(1.0 - 0.8)
    @assert abs_sv_max < 1e-12 && abs_4pi_err < 1e-12
    @assert abs(avoided_gap - expected_gap) < 1e-12

    # 2. Klein Tunneling across Dirac SeaGap (2 M* with M* = 563.4 MeV)
    M_star = 563.4
    E_inc = 580.0
    V_super = 1250.0
    klein = solve_dirac_step_klein(E_inc, M_star, V_super)
    klein_sub = solve_dirac_step_klein(E_inc, M_star, 5.0)
    klein_evan = solve_dirac_step_klein(E_inc, M_star, 600.0)
    @assert klein.regime == :supercritical_klein && real(klein.kappa_K) < 0 && abs(imag(klein.kappa_K)) < 1e-14
    @assert klein.continuity_err < 1e-13 && klein.current_err < 1e-13
    @assert klein.analytic_r_err < 1e-14 && klein.analytic_t_err < 1e-14
    @assert 0.0 < klein.T_klein <= 1.0 && klein.sr_flux_err < 1e-13
    @assert klein_sub.current_err < 1e-13 && klein_evan.current_err < 1e-13

    # 3. SU(1,1) Exponential Transfer Matrix & Klein-Gordon Superradiance
    su11 = solve_su11_superradiance(0.15, 0.72 * exp(0.3im), 0.95)
    su11_multi = solve_su11_multistep([0.3, 0.4, 0.25], [0.1, -0.2, 0.15], [0.6, 0.8 * exp(0.5im), 0.5])
    kg = solve_kg_superradiant_step(2.5, 1.0, 6.0)
    @assert su11.krein_err < 1e-13 && su11.det_err < 1e-13 && su11.flux_err < 1e-13 && su11.R_sq > 1.0
    @assert su11_multi.krein_err < 1e-13 && su11_multi.det_err < 1e-13 && su11_multi.flux_err < 1e-13
    @assert kg.R_KG > 1.0 && kg.flux_err < 1e-13 && kg.bc_err < 1e-13

    # 4. Jackiw-Rebbi Index-1 Lattice Dirac Operator (MeV, fm)
    jr81 = solve_jackiw_rebbi_lattice(L_fm = 10.0, N_lat = 81, M0_MeV = 100.0, xi_fm = 1.5)
    jr161 = solve_jackiw_rebbi_lattice(L_fm = 10.0, N_lat = 161, M0_MeV = 100.0, xi_fm = 1.5)
    jr_L20 = solve_jackiw_rebbi_lattice(L_fm = 20.0, N_lat = 161, M0_MeV = 100.0, xi_fm = 1.5)
    @assert jr81.anticomm_err < 1e-12
    @assert jr81.E_0 < 1e-12 && jr81.Dv0_rel < 1e-14 && jr81.Dv0_norm < 1e-11
    @assert jr81.chirality_err < 1e-12 && jr81.loc_ratio > 1e3
    @assert jr161.profile_l2_err < 0.3 * jr81.profile_l2_err
    @assert abs(jr_L20.E_gap - 100.0) < abs(jr81.E_gap - 100.0)

    # 5. Weyl-Pivot Bruhat Crossing across θ = π
    bruhat = verify_weyl_pivot_bruhat_crossing(N = 2, theta_grid = collect(range(0.0, 2pi; length = 25)))
    @assert bruhat.sv_wall < 1e-14
    @assert bruhat.wp_involution_err < 1e-14 && bruhat.wp_ortho_err < 1e-14 && abs(bruhat.wp_det - 1.0) < 1e-13
    @assert abs(bruhat.cond_pi - 1.0) < 1e-13
    @assert bruhat.max_skew_err < 1e-12 && bruhat.max_recon_err < 1e-14 && bruhat.max_transition_err < 1e-13

    logline("=== Unified Horizon Suite: Andreev/BTK/ABS, Klein, SU(1,1)+KG, Jackiw-Rebbi, Weyl Pivot ===")
    logline(@sprintf("Elapsed = %.3f s", time() - t0))
    logline(@sprintf("1. BdG/BTK/ABS (Δ=%.2f MeV): bdg_res=%.2e, btk_curr_err=%.2e, abs_sv_min=%.2e, 4pi_err=%.2e, gap=%.4f MeV",
                     Delta, bdg.residual, btk_max_curr_err, abs_sv_max, abs_4pi_err, avoided_gap))
    logline(@sprintf("2. Klein SeaGap (2M*=%.1f, V=%.1f MeV): κ_K=%.5f, |r_K|^2=%.5f, T_Klein=%.5f, j_err=%.2e, sr_err=%.2e",
                     2 * M_star, V_super, real(klein.kappa_K), klein.R, klein.T_klein, klein.current_err, klein.sr_flux_err))
    logline(@sprintf("3. SU(1,1)+KG Superradiance: |α|^2=%.4f > 1, Krein_err=%.2e, KG |r|^2=%.4f, KG_flux_err=%.2e",
                     su11.R_sq, su11.krein_err, kg.R_KG, kg.flux_err))
    logline(@sprintf("4. Jackiw-Rebbi (MeV, fm): |E_0|=%.2e MeV, ||Dv_0||=%.2e (rel=%.2e), E_gap(L=10)=%.3f -> E_gap(L=20)=%.3f MeV, loc=%.1f, chir=%.1f",
                     jr81.E_0, jr81.Dv0_norm, jr81.Dv0_rel, jr81.E_gap, jr_L20.E_gap, jr81.loc_ratio, jr81.chirality))
    logline(@sprintf("5. Weyl-Pivot Bruhat (SO(%d)): sv_wall=%.2e, cond(π)=%.3f, recon_err=%.2e, trans_err=%.2e",
                     bruhat.dim, bruhat.sv_wall, bruhat.cond_pi, bruhat.max_recon_err, bruhat.max_transition_err))
    logline("ALL_HORIZON_SCATTERING_CHECKS_PASSED")

    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
    return (
        bdg = bdg,
        btk_max_curr_err = btk_max_curr_err,
        abs_sv_max = abs_sv_max,
        klein = klein,
        su11 = su11,
        su11_multi = su11_multi,
        kg = kg,
        jr81 = jr81,
        jr161 = jr161,
        bruhat = bruhat,
    )
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    AndreevKleinHawkingHorizon.run_horizon_suite()
end
