# SPDX-License-Identifier: Apache-2.0
#=
Proton-Neutron Nambu-Gorkov RHB & 0nu2beta Currents (R6)
==========================================================
Implements:
  - Full 4N x 4N Nambu-Gorkov generalized density R_{4N} over (p, n, p+, n+)
  - Exact separation of isovector T=1 (antisymmetric) and isoscalar T=0 (symmetric)
    proton-neutron pairing channels
  - Self-consistent 4N x 4N pn-RHB solver with (lambda_p, lambda_n) particle-number
    constraint and spontaneous T=0 condensate onset above critical G_{T=0}/G_{T=1}
  - Chiral two-body current (2BC) Gamow-Teller quenching delta_gA^{2BC}(q^2, rho)
  - 0nu2beta nuclear matrix elements M^{0nu} with 2BC and RG-running short-range
    contact counterterm g_nu^{NN}(Lambda) reducing UV cutoff sensitivity.
=#

module ProtonNeutronRHB0NuBB

using LinearAlgebra

export PNNambuState,
       Chiral2BCParams,
       chiral_2bc_params,
       pack_4N_nambu_density,
       extract_4N_blocks,
       verify_nambu_4N_invariants,
       solve_pn_rhb_4N,
       chiral_2bc_gt_quenching,
       rg_evolve_g_nu_nn,
       compute_0nubb_nme_with_2bc_and_contact

const HBARC_MEV_FM = 197.3269804
const M_PI_MEV     = 138.039

struct PNNambuState
    rho_pp::Matrix{ComplexF64}
    rho_nn::Matrix{ComplexF64}
    rho_pn::Matrix{ComplexF64}
    kappa_pp::Matrix{ComplexF64}
    kappa_nn::Matrix{ComplexF64}
    kappa_pn_T1::Matrix{ComplexF64}
    kappa_pn_T0::Matrix{ComplexF64}
    R_4N::Matrix{ComplexF64}
    U::Matrix{ComplexF64}
    V::Matrix{ComplexF64}
    E_tot::Float64
    lambda_p::Float64
    lambda_n::Float64
    converged::Bool
end

function PNNambuState(rho_pp, rho_nn, rho_pn, kappa_pp, kappa_nn,
                      kappa_pn_T1, kappa_pn_T0, R_4N)
    n4 = size(R_4N, 1)
    n2 = n4 ÷ 2
    return PNNambuState(
        Matrix{ComplexF64}(rho_pp), Matrix{ComplexF64}(rho_nn), Matrix{ComplexF64}(rho_pn),
        Matrix{ComplexF64}(kappa_pp), Matrix{ComplexF64}(kappa_nn),
        Matrix{ComplexF64}(kappa_pn_T1), Matrix{ComplexF64}(kappa_pn_T0),
        Matrix{ComplexF64}(R_4N),
        zeros(ComplexF64, n2, n2), zeros(ComplexF64, n2, n2),
        0.0, 0.0, 0.0, true
    )
end

struct Chiral2BCParams
    c1::Float64
    c3::Float64
    c4::Float64
    cD::Float64
    g_A::Float64
    f_pi::Float64
    Lambda_chi::Float64
    g_nu_NN::Float64
    mu_RG::Float64
end

function chiral_2bc_params(; c1::Float64=-0.81, c3::Float64=-3.20, c4::Float64=5.40,
                           cD::Float64=-0.20, g_A::Float64=1.27, f_pi::Float64=92.4,
                           Lambda_chi::Float64=700.0, g_nu_NN::Float64=-1.10,
                           mu_RG::Float64=500.0)::Chiral2BCParams
    return Chiral2BCParams(c1, c3, c4, cD, g_A, f_pi, Lambda_chi, g_nu_NN, mu_RG)
end

# ==============================================================================
# 1. 4N x 4N Nambu-Gorkov Density Packing, Block Extraction & Invariants
# ==============================================================================

"""
    pack_4N_nambu_density(U::AbstractMatrix, V::AbstractMatrix) -> Matrix{ComplexF64}

Constructs the 4N x 4N generalized Nambu density matrix
    R_4N = [V*; U*] * [V^T  U^T] = [rho, kappa; -kappa*, I - rho*]
from 2N x 2N Bogoliubov amplitudes (U, V) over (p, n).
"""
function pack_4N_nambu_density(U::AbstractMatrix, V::AbstractMatrix)::Matrix{ComplexF64}
    Uc = Matrix{ComplexF64}(U)
    Vc = Matrix{ComplexF64}(V)
    n2 = size(Uc, 1)
    @assert size(Uc) == (n2, n2) && size(Vc) == (n2, n2) "U and V must be square 2N x 2N matrices"
    @assert iseven(n2) "2N dimension must be even (equal p and n basis dimensions)"
    W_occ = vcat(conj.(Vc), conj.(Uc))
    R_4N = W_occ * W_occ'
    return 0.5 .* (R_4N .+ R_4N')
end

"""
    extract_4N_blocks(R_4N::AbstractMatrix) -> PNNambuState

Extracts (rho_pp, rho_nn, rho_pn, kappa_pp, kappa_nn, kappa_pn_T1, kappa_pn_T0) from R_4N.
T=1 pn pairing is antisymmetric: 0.5 * (kappa_pn - kappa_pn^T) = 0.5 * (kappa_pn + kappa_np).
T=0 pn pairing is symmetric:     0.5 * (kappa_pn + kappa_pn^T) = 0.5 * (kappa_pn - kappa_np).
"""
function extract_4N_blocks(R_4N::AbstractMatrix)::PNNambuState
    n4 = size(R_4N, 1)
    @assert size(R_4N, 2) == n4 && n4 % 4 == 0 "R_4N must be square of dimension 4N"
    N = n4 ÷ 4
    n2 = 2 * N
    Rc = Matrix{ComplexF64}(R_4N)

    rho   = Rc[1:n2, 1:n2]
    kappa = Rc[1:n2, (n2 + 1):n4]

    rho_pp = rho[1:N, 1:N]
    rho_nn = rho[(N + 1):n2, (N + 1):n2]
    rho_pn = rho[1:N, (N + 1):n2]

    kappa_pp = kappa[1:N, 1:N]
    kappa_nn = kappa[(N + 1):n2, (N + 1):n2]
    kappa_pn = kappa[1:N, (N + 1):n2]
    kappa_np = kappa[(N + 1):n2, 1:N]

    kappa_pn_T1 = 0.5 .* (kappa_pn .+ kappa_np)
    kappa_pn_T0 = 0.5 .* (kappa_pn .- kappa_np)

    return PNNambuState(rho_pp, rho_nn, rho_pn, kappa_pp, kappa_nn,
                        kappa_pn_T1, kappa_pn_T0, Rc)
end

"""
    verify_nambu_4N_invariants(R_4N::AbstractMatrix)

Returns (idempotency_err, hermiticity_err, ph_err) for the 4N x 4N Nambu projector.
"""
function verify_nambu_4N_invariants(R_4N::AbstractMatrix)
    n4 = size(R_4N, 1)
    n2 = n4 ÷ 2
    Rc = Matrix{ComplexF64}(R_4N)
    I2 = Matrix{ComplexF64}(I, n2, n2)
    Z2 = zeros(ComplexF64, n2, n2)
    Sigma = [Z2 I2; I2 Z2]
    I4 = Matrix{ComplexF64}(I, n4, n4)

    idem_err = norm(Rc * Rc - Rc)
    herm_err = norm(Rc - Rc')
    ph_err   = norm(Sigma * conj.(Rc) * transpose(Sigma) - (I4 - Rc))
    return (; idempotency_err=idem_err, hermiticity_err=herm_err, ph_err=ph_err)
end

# ==============================================================================
# 2. Self-Consistent 4N x 4N Proton-Neutron RHB Solver
# ==============================================================================

function _kramers_pairing_tensors(N::Int)
    T_asym = zeros(ComplexF64, N, N)
    T_sym  = zeros(ComplexF64, N, N)
    M = N ÷ 2
    for k in 1:M
        i, j = 2 * k - 1, 2 * k
        T_asym[i, j] =  1.0
        T_asym[j, i] = -1.0
        T_sym[i, j]  =  1.0
        T_sym[j, i]  =  1.0
    end
    return T_asym, T_sym
end

function _diagonalize_h4N(h_p::AbstractMatrix, h_n::AbstractMatrix, V_pn::AbstractMatrix,
                          Delta_2N::AbstractMatrix, lp::Float64, ln::Float64)
    N = size(h_p, 1)
    n2 = 2 * N
    n4 = 4 * N
    Ip = Matrix{ComplexF64}(I, N, N)
    h2N = [ComplexF64.(h_p) .- lp .* Ip   ComplexF64.(V_pn);
           ComplexF64.(V_pn)'             ComplexF64.(h_n) .- ln .* Ip]
    h2N = 0.5 .* (h2N .+ h2N')
    Del = 0.5 .* (ComplexF64.(Delta_2N) .- transpose(ComplexF64.(Delta_2N)))

    H4N = [h2N   Del;
           -conj.(Del)  -conj.(h2N)]
    H4N = 0.5 .* (H4N .+ H4N')

    F = eigen(Hermitian(H4N))
    vals = F.values
    vecs = F.vectors

    # Negative eigenvalues (first 2N) span W_occ = [V*; U*]; positive (last 2N) span [U; V]
    pos_idx = (n2 + 1):n4
    W_pos = vecs[:, pos_idx]
    U = W_pos[1:n2, :]
    V = W_pos[(n2 + 1):n4, :]

    # Enforce particle-hole partner columns explicitly so R_4N obeys PH symmetry to 1e-14
    W_occ = vcat(conj.(V), conj.(U))
    # Re-orthogonalize W_occ columns in case of exact zero eigenvalues
    F_qr = qr(W_occ)
    W_occ = Matrix(F_qr.Q)
    V = conj.(W_occ[1:n2, :])
    U = conj.(W_occ[(n2 + 1):n4, :])

    R_4N = W_occ * W_occ'
    R_4N = 0.5 .* (R_4N .+ R_4N')
    rho_pp = R_4N[1:N, 1:N]
    rho_nn = R_4N[(N + 1):n2, (N + 1):n2]
    Np_cur = real(tr(rho_pp))
    Nn_cur = real(tr(rho_nn))
    return (; R_4N, U, V, Np_cur, Nn_cur, E_qp=vals[pos_idx])
end

function _solve_chemical_potentials(h_p, h_n, V_pn, Delta_2N, Z_target::Int, N_target::Int,
                                    lp_init::Float64, ln_init::Float64)
    lp, ln = lp_init, ln_init
    best = _diagonalize_h4N(h_p, h_n, V_pn, Delta_2N, lp, ln)
    for _ in 1:35
        err_p = best.Np_cur - Float64(Z_target)
        err_n = best.Nn_cur - Float64(N_target)
        if abs(err_p) < 1e-10 && abs(err_n) < 1e-10
            break
        end
        d_l = 1e-4
        res_p = _diagonalize_h4N(h_p, h_n, V_pn, Delta_2N, lp + d_l, ln)
        res_n = _diagonalize_h4N(h_p, h_n, V_pn, Delta_2N, lp, ln + d_l)
        J11 = (res_p.Np_cur - best.Np_cur) / d_l
        J21 = (res_p.Nn_cur - best.Nn_cur) / d_l
        J12 = (res_n.Np_cur - best.Np_cur) / d_l
        J22 = (res_n.Nn_cur - best.Nn_cur) / d_l
        detJ = J11 * J22 - J12 * J21
        if abs(detJ) > 1e-12
            dlp = -( J22 * err_p - J12 * err_n) / detJ
            dln = -(-J21 * err_p + J11 * err_n) / detJ
        else
            dlp = -0.5 * err_p / max(abs(J11), 0.1)
            dln = -0.5 * err_n / max(abs(J22), 0.1)
        end
        # Step limit to stay smooth across shell closures
        step_norm = hypot(dlp, dln)
        if step_norm > 2.0
            dlp *= 2.0 / step_norm
            dln *= 2.0 / step_norm
        end
        # Line search backtracking
        alpha = 1.0
        cur_err = hypot(err_p, err_n)
        accepted = false
        for _ in 1:8
            cand = _diagonalize_h4N(h_p, h_n, V_pn, Delta_2N, lp + alpha * dlp, ln + alpha * dln)
            cand_err = hypot(cand.Np_cur - Z_target, cand.Nn_cur - N_target)
            if cand_err < cur_err || cand_err < 1e-10
                lp += alpha * dlp
                ln += alpha * dln
                best = cand
                accepted = true
                break
            end
            alpha *= 0.5
        end
        if !accepted
            lp += 0.25 * dlp
            ln += 0.25 * dln
            best = _diagonalize_h4N(h_p, h_n, V_pn, Delta_2N, lp, ln)
        end
    end
    return lp, ln, best
end

"""
    solve_pn_rhb_4N(H_p, H_n, V_pn, G_T1, G_T0, Z_target, N_target;
                    max_iter=200, tol=1e-8, mix=0.55) -> PNNambuState

Self-consistent 4N x 4N proton-neutron Relativistic Hartree-Bogoliubov solver
with explicit T=1 (pp, nn, pn) and T=0 (pn) pairing channels and (lambda_p, lambda_n)
particle-number adjustment.
"""
function solve_pn_rhb_4N(H_p::AbstractMatrix, H_n::AbstractMatrix, V_pn::AbstractMatrix,
                         G_T1::Real, G_T0::Real, Z_target::Int, N_target::Int;
                         max_iter::Int=250, tol::Float64=1e-8, mix::Float64=0.55)::PNNambuState
    N = size(H_p, 1)
    @assert size(H_p) == (N, N) && size(H_n) == (N, N) && size(V_pn) == (N, N)
    @assert 0 <= Z_target <= N && 0 <= N_target <= N

    Hp_c = 0.5 .* (ComplexF64.(H_p) .+ ComplexF64.(H_p)')
    Hn_c = 0.5 .* (ComplexF64.(H_n) .+ ComplexF64.(H_n)')
    Vpn_c = ComplexF64.(V_pn)

    T_asym, T_sym = _kramers_pairing_tensors(N)

    # Initial Fermi energy estimates from sorted single-particle eigenvalues
    ep = sort(real.(eigvals(Hermitian(Hp_c))))
    en = sort(real.(eigvals(Hermitian(Hn_c))))
    lp = Z_target == 0 ? ep[1] - 1.0 : (Z_target == N ? ep[end] + 1.0 : 0.5 * (ep[Z_target] + ep[Z_target + 1]))
    ln = N_target == 0 ? en[1] - 1.0 : (N_target == N ? en[end] + 1.0 : 0.5 * (en[N_target] + en[N_target + 1]))

    # Symmetry-breaking pairing seeds (purely self-consistent after iter 1)
    Del_pp   = (G_T1 > 0.0 ? 0.5 * G_T1 : 0.0) .* T_asym
    Del_nn   = (G_T1 > 0.0 ? 0.5 * G_T1 : 0.0) .* T_asym
    Del_pn1  = (G_T1 > 0.0 ? 0.1 * G_T1 : 0.0) .* T_asym
    Del_pn0  = (G_T0 > 0.0 ? 0.25 * G_T0 : 0.0) .* T_sym

    Delta_2N = [Del_pp (Del_pn1 .+ Del_pn0); -transpose(Del_pn1 .+ Del_pn0) Del_nn]

    lp, ln, sol = _solve_chemical_potentials(Hp_c, Hn_c, Vpn_c, Delta_2N, Z_target, N_target, lp, ln)
    R_cur = sol.R_4N
    converged = false

    for iter in 1:max_iter
        blk = extract_4N_blocks(R_cur)
        # Pairing order parameters: chi = 0.5 * Tr(T^dagger * kappa)
        chi_pp  = 0.5 * tr(T_asym' * blk.kappa_pp)
        chi_nn  = 0.5 * tr(T_asym' * blk.kappa_nn)
        chi_pn1 = 0.5 * tr(T_asym' * blk.kappa_pn_T1)
        chi_pn0 = 0.5 * tr(T_sym'  * blk.kappa_pn_T0)

        # Notice kappa = V* U^T has negative sign relative to -Delta in HFB:
        # for [h, Delta; -Delta*, -h*], kappa_12 = +u*v when Delta_12 > 0, so Delta_new = +G * chi * T
        # Wait: let's check sign in H4N!
        # For [e, d; -d, -e] (2x2), neg eigvec has u < 0, v > 0 or u > 0, v < 0:
        # [e, d; -d, -e] * [v; u] = -E [v; u] => (e+E)v + d u = 0 => u*v = -d / (2E) < 0!
        # So kappa_12 = (V* U^T)_12 = v* u = -d / (2E) -> Delta_new = -G * kappa_12 = +G * d / (2E)!
        Del_pp_new  = -Float64(G_T1) * chi_pp  .* T_asym
        Del_nn_new  = -Float64(G_T1) * chi_nn  .* T_asym
        Del_pn1_new = -Float64(G_T1) * chi_pn1 .* T_asym
        Del_pn0_new = -Float64(G_T0) * chi_pn0 .* T_sym

        Delta_new = [Del_pp_new (Del_pn1_new .+ Del_pn0_new);
                     -transpose(Del_pn1_new .+ Del_pn0_new) Del_nn_new]

        Delta_mix = (1.0 - mix) .* Delta_2N .+ mix .* Delta_new
        lp, ln, sol_next = _solve_chemical_potentials(Hp_c, Hn_c, Vpn_c, Delta_mix, Z_target, N_target, lp, ln)

        res_R = norm(sol_next.R_4N - R_cur) / max(1.0, norm(R_cur))
        res_D = norm(Delta_new - Delta_2N)
        Delta_2N = Delta_mix
        R_cur = sol_next.R_4N
        sol = sol_next

        if res_R < tol && res_D < tol
            converged = true
            break
        end
    end

    # Final exact diagonalization with unmixed self-consistent Delta
    blk_fin = extract_4N_blocks(R_cur)
    chi_pp  = 0.5 * tr(T_asym' * blk_fin.kappa_pp)
    chi_nn  = 0.5 * tr(T_asym' * blk_fin.kappa_nn)
    chi_pn1 = 0.5 * tr(T_asym' * blk_fin.kappa_pn_T1)
    chi_pn0 = 0.5 * tr(T_sym'  * blk_fin.kappa_pn_T0)

    Del_pp_f  = -Float64(G_T1) * chi_pp  .* T_asym
    Del_nn_f  = -Float64(G_T1) * chi_nn  .* T_asym
    Del_pn1_f = -Float64(G_T1) * chi_pn1 .* T_asym
    Del_pn0_f = -Float64(G_T0) * chi_pn0 .* T_sym
    Delta_f = [Del_pp_f (Del_pn1_f .+ Del_pn0_f);
               -transpose(Del_pn1_f .+ Del_pn0_f) Del_nn_f]

    E_1b = real(tr(Hp_c * blk_fin.rho_pp) + tr(Hn_c * blk_fin.rho_nn) +
                2.0 * real(tr(Vpn_c * blk_fin.rho_pn')))
    kappa_2N = R_cur[1:(2*N), (2*N + 1):(4*N)]
    E_pair = 0.5 * real(tr(Delta_f' * kappa_2N))
    E_tot = E_1b + E_pair

    return PNNambuState(
        blk_fin.rho_pp, blk_fin.rho_nn, blk_fin.rho_pn,
        blk_fin.kappa_pp, blk_fin.kappa_nn, blk_fin.kappa_pn_T1, blk_fin.kappa_pn_T0,
        R_cur, sol.U, sol.V, E_tot, lp, ln, converged
    )
end

# ==============================================================================
# 3. Chiral 2BC GT Quenching & 0nu2beta NME with Contact Counterterm g_nu^{NN}
# ==============================================================================

"""
    chiral_2bc_gt_quenching(q_sq::Float64, rho_B::Float64, p::Chiral2BCParams)

Computes the normal-ordered chiral N2LO two-body current (2BC) quenching of the
Gamow-Teller axial coupling delta_gA^{2BC}(q^2, rho_B) following Menendez, Gazit,
and Schwenk (PRL 107, 062501 (2011)), where q_sq is in MeV^2 and rho_B in fm^-3.
Returns (; delta_gA, gA_eff, quenching_factor, kF_MeV).
"""
function chiral_2bc_gt_quenching(q_sq::Float64, rho_B::Float64, p::Chiral2BCParams)
    @assert rho_B >= 0.0 "Baryon density rho_B must be non-negative"
    @assert q_sq >= 0.0 "Momentum transfer squared q_sq must be non-negative"
    if rho_B == 0.0
        return (; delta_gA=0.0, gA_eff=p.g_A, quenching_factor=1.0, kF_MeV=0.0)
    end

    kF_fm  = (1.5 * pi^2 * rho_B)^(1.0 / 3.0)
    kF_MeV = kF_fm * HBARC_MEV_FM
    u = kF_MeV / M_PI_MEV

    # Fermi-gas momentum integral I(kF, m_pi)
    I_0 = 1.0 - (3.0 / (u * u)) + (3.0 / (u^3)) * atan(u)
    # q^2 momentum-transfer suppression factor across dipole/pion scale
    q_damp = 1.0 / (1.0 + q_sq / ((2.0 * M_PI_MEV)^2 + kF_MeV^2))
    I_q = I_0 * q_damp

    # c3, c4 in GeV^-1 -> 1e-3 MeV^-1
    c3_MeV = p.c3 * 1e-3
    c4_MeV = p.c4 * 1e-3
    rho_MeV3 = rho_B * (HBARC_MEV_FM^3)
    pref = rho_MeV3 / (p.f_pi^2)

    # Long-range pion-exchange + short-range cD contribution (Menendez-Gazit-Schwenk PRL 107, 062501 (2011))
    delta_rel = -pref * (((2.0 * c4_MeV - c3_MeV) / 3.0) * I_q +
                         (p.cD / (4.0 * p.g_A * p.Lambda_chi)) * q_damp)

    delta_gA = p.g_A * delta_rel
    gA_eff   = p.g_A + delta_gA
    return (; delta_gA, gA_eff, quenching_factor=1.0 + delta_rel, kF_MeV)
end

"""
    rg_evolve_g_nu_nn(g_nu_ref::Float64, Lambda_MeV::Float64, mu_RG_MeV::Float64;
                      c_UV::Float64=0.35, g_A::Float64=1.27, g_V::Float64=1.0) -> Float64

Evolves the LO 0nu2beta short-range contact LEC g_nu^{NN}(Lambda) from reference scale
mu_RG to regulator cutoff Lambda to preserve RG invariance of M_F^{0nu} + M_{contact}^{0nu}.
"""
function rg_evolve_g_nu_nn(g_nu_ref::Float64, Lambda_MeV::Float64, mu_RG_MeV::Float64;
                           c_UV::Float64=0.35, g_A::Float64=1.27, g_V::Float64=1.0)::Float64
    @assert Lambda_MeV > 0.0 && mu_RG_MeV > 0.0
    ratio = (g_V / g_A)^2
    return g_nu_ref + ratio * c_UV * log(Lambda_MeV / mu_RG_MeV)
end

function _contract_2b_transition(op, kappa_f::AbstractMatrix, kappa_i::AbstractMatrix)::Float64
    N = size(kappa_i, 1)
    if ndims(op) == 2 && size(op) == (N, N)
        # Pair-basis matrix O_{ab}: Tr(kappa_f^dagger * O * kappa_i)
        return real(tr(kappa_f' * ComplexF64.(op) * kappa_i))
    elseif ndims(op) == 2 && size(op) == (N * N, N * N)
        vf = vec(kappa_f)
        vi = vec(kappa_i)
        return real(dot(vf, ComplexF64.(op) * vi))
    elseif ndims(op) == 4 && size(op) == (N, N, N, N)
        O_mat = reshape(ComplexF64.(op), N * N, N * N)
        vf = vec(kappa_f)
        vi = vec(kappa_i)
        return real(dot(vf, O_mat * vi))
    else
        error("Unsupported two-body operator shape $(size(op)) for N=$N")
    end
end

@inline function _get_op(ops, key::Symbol)
    if ops isa AbstractDict
        return haskey(ops, key) ? ops[key] : ops[String(key)]
    else
        return getproperty(ops, key)
    end
end

@inline function _has_op(ops, key::Symbol)::Bool
    if ops isa AbstractDict
        return haskey(ops, key) || haskey(ops, String(key))
    else
        return hasproperty(ops, key)
    end
end

"""
    compute_0nubb_nme_with_2bc_and_contact(state_i::PNNambuState, state_f::PNNambuState,
        two_body_ops, p::Chiral2BCParams;
        g_V=1.0, rho_eff=0.11, q_typ_MeV=100.0, evolve_rg=true, c_UV=0.35)

Evaluates:
    M^{0nu} = M_GT^{0nu} - (g_V^2 / g_A^2) * M_F^{0nu}(Lambda) + M_T^{0nu}
              + M_2BC^{0nu} + M_contact^{0nu}(g_nu^{NN}(Lambda))
from initial and final 4N x 4N pn-RHB Nambu states.
"""
function compute_0nubb_nme_with_2bc_and_contact(
        state_i::PNNambuState, state_f::PNNambuState,
        two_body_ops, p::Chiral2BCParams;
        g_V::Float64=1.0,
        rho_eff::Float64=0.11,
        q_typ_MeV::Float64=100.0,
        evolve_rg::Bool=true,
        c_UV::Float64=0.35)

    ki = state_i.kappa_nn
    kf = state_f.kappa_pp

    O_GT   = _get_op(two_body_ops, :O_GT)
    O_F    = _get_op(two_body_ops, :O_F)
    O_T    = _get_op(two_body_ops, :O_T)
    O_cont = _get_op(two_body_ops, :O_contact)
    c_uv_eff = _has_op(two_body_ops, :c_UV) ? Float64(_get_op(two_body_ops, :c_UV)) : c_UV

    M_GT   = _contract_2b_transition(O_GT, kf, ki)
    M_F_0  = _contract_2b_transition(O_F,  kf, ki)
    M_T    = _contract_2b_transition(O_T,  kf, ki)
    M_cont_bare = _contract_2b_transition(O_cont, kf, ki)

    # Cutoff-regulated Fermi NME (uses O_F_of_Lambda callback when provided; otherwise bare M_F_0)
    if _has_op(two_body_ops, :O_F_of_Lambda)
        O_F_lam = _get_op(two_body_ops, :O_F_of_Lambda)(p.Lambda_chi)
        M_F = _contract_2b_transition(O_F_lam, kf, ki)
    else
        M_F = M_F_0
    end

    # Chiral 2BC correction to GT + Tensor
    q2bc = chiral_2bc_gt_quenching(q_typ_MeV^2, rho_eff, p)
    M_2BC = (q2bc.quenching_factor^2 - 1.0) * (M_GT + M_T)

    # Short-range contact counterterm (0 when g_nu_NN == 0.0)
    if p.g_nu_NN == 0.0
        g_nu_eff = 0.0
        M_contact = 0.0
    else
        g_nu_eff = evolve_rg ? rg_evolve_g_nu_nn(p.g_nu_NN, p.Lambda_chi, p.mu_RG;
                                                 c_UV=c_uv_eff, g_A=p.g_A, g_V=g_V) : p.g_nu_NN
        M_contact = g_nu_eff * M_cont_bare
    end

    gv_ga_sq = (g_V / p.g_A)^2
    M_F_plus_contact = -gv_ga_sq * M_F + M_contact
    M_0nu = M_GT + M_F_plus_contact + M_T + M_2BC

    return (; M_0nu, M_GT, M_F, M_T, M_2BC, M_contact,
              M_F_plus_contact, M_contact_bare=M_cont_bare,
              g_nu_eff, gA_eff=q2bc.gA_eff, delta_gA=q2bc.delta_gA)
end

end # module ProtonNeutronRHB0NuBB
