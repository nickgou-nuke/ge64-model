#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
134Pr (Z=59, N=75) Stage 3: 3D Tilted-Axis Cranking + Robledo-Bertsch Pfaffian
+ Ozaki-II Coupled/Projected Newton-Schulz 3D AMP+GCM (I = 12^+ .. 16^+)
================================================================================

Exact Mathematical Formulation (Zero Ad Hoc Parameters):

1. Microscopic Parameters from Stage 1 (3D NL3+TMR RHB + Core Polarization):
   Reuses `derive_microscopic_pr134_params` from `pr134_chiral_doublet_gb10.jl` to obtain:
     - Triaxial deformation (beta_2, gamma) and Nilsson coupling kappa = 0.25*sqrt(5/(4*pi))*beta_2*hbar*omega_0
     - 3D NL3+TMR pairing gaps (Delta_p, Delta_n) calibrating exact J=0 pairing strengths (G_p, G_n)
     - Migdal/hydrodynamic core inertia J_k = 4 B beta_2^2 sin^2(gamma - 2*pi*k/3) (Axis 1 Intermediate)
       and rotational parameters A_k = 1 / (2 * J_k), intrinsic quadrupole Q_0
     - NL3 rho-meson residual proton-neutron coupling g_np, bare PDG g-factors (g_p, g_n), g_R = 59/134.

2. 3D Tilted-Axis Cranking (3D TAC) for pi 0h_{11/2} x nu 0h_{11/2}^{-1} + Triaxial Core:
   For cranking vector omega = omega_mag * (sin(theta)*cos(phi), sin(theta)*sin(phi), cos(theta)):
     - Minimize the total cranked Routhian E'(omega) = <H_core + H_val - omega . (R + j_p + j_n)>
       self-consistently with 1-quasiproton (N_p = N_p0, q_p = 1) and 1-quasineutron-hole
       (N_n = N_n0, q_n = 1) blocked HFB states in SO(24)/U(12) per species, preserving odd
       quasiparticle number parity across gapless crossings and locking <J> || omega with
       |<J>| = sqrt(I*(I+1)) for I in {12, 13, 14, 15, 16}.
     - Planar path (phi = 0, real H_HFB => <J_2> = 0 identically) vs chiral aplanar path
       (phi != 0 => <J_1>, <J_2>, <J_3> != 0 and E'_3D < E'_planar) and mirror partner
       (theta, -phi) with E_tot(-phi) = E_tot(+phi) and <J_2>(-phi) = -<J_2>(+phi).

3. Robledo-Bertsch Pfaffian Overlap & Generalized Wick Kernel Across Kato-Bruhat Horizons:
   Via Bloch-Messiah / Youla canonical decomposition of each 1qp Bogoliubov state R_tau:
     |Phi_a> = prod_{k=1}^{p_a} (u_k^(a) + v_k^(a) a_{2k-1}^dag a_{2k}^dag) prod_{r=1}^{q_a} b_{a,r}^dag |0>,
   empty orbitals (v_k = 0) are deflated prior to matrix assembly, and the skew-symmetric
   extended matrix (dimension (n_b + n_a) x (n_b + n_a), n = 2p + q) is:
     M_ab^ext(Omega) = [ X_b   -S_ab(Omega)^T ;
                         S_ab(Omega)  -X_a^* ],    S_ab(Omega) = D_a^dag R(Omega) D_b,
   with exact overlap evaluated directly via `amp_gcm_3d_engine.pfaffian`:
     <Phi_a | R(Omega) | Phi_b> = (-1)^{n_b(n_b+1)/2} (prod v_k^(a)*)(prod v_l^(b)) pf(M_ab^ext(Omega)).
   In the unpaired v_k in {0, 1} limit, X_a = X_b = 0 and pf(M_ab^ext) recovers det(S_ab) identically.
   Across a Kato-Bruhat zero-overlap crossing (ov > 0 -> 0 -> -ov), pf(M_ab^ext) tracks the
   exact continuous sign smoothly where Onishi +-sqrt(det) suffers pi branch-cut jumps.
   Generalized Wick contractions from M^{-1} = inv(M_ab^ext) yield exact transition densities:
     rho^(ab)  = D_b^rot * M^{-1}[1:n_b, n_b+1:n_b+n_a] * D_a^dag,
     kappa^(ba) = -D_b^rot * M^{-1}[1:n_b, 1:n_b] * (D_b^rot)^T,
     kappa^(ab)* = D_a^* * M^{-1}[n_b+1:end, n_b+1:end] * D_a^dag.

4. 3D AMP+GCM & GB10 Ozaki-II Newton-Schulz Hill-Wheeler Whitening:
   Integrate over Euler angles (alpha, beta, gamma) with core Wigner D^R_{K K'}(Omega) and valence
   Robledo Pfaffian kernels to construct N^{(I)}, H^{(I)}, M1int^{(I)}, Q2int^{(I)} for I = 12^+..16^+.
   Apply a 100% SVD/eigen-free Ozaki-II Halley matrix-sign spectral cutoff projector P_oz
   onto eigenvalues > norm_cut * lam_max (keeping norm_cut = 0.05 so single-sequence NS avoids
   ker(N) 1.5^m drift, while `Pr134Stage134QGTBridge.coupled_ns_projected_error_law` formalizes
   general P-projected coupled NS), form N_phys = P_oz N_dr P_oz, whiten via `gb10_singular_invsqrt`
   (num_moduli=16, tol=1e-15) plus P_oz-projected FP64 coupled polish, verify post-hoc against
   independent `independent_spectral_projector` P_ref and exact `eigen` W_ex baseline, and
   diagonalize P_oz H_tilde P_oz to obtain chiral doublet energies E_{1,2}(I), splitting Delta E(I),
   and B(M1)/B(E2) ratios via `amp_gcm_3d_engine.compute_BEL`.
=#

using CUDA
using LinearAlgebra
using Printf
using Random

if abspath(PROGRAM_FILE) == @__FILE__
    CUDA.allowscalar(false)
end

# Strict reuse order avoiding redundant Ozaki2CRT reloads
if !isdefined(Main, :pfaffian)
    include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))
end
if !isdefined(Main, :Br80ChiralTAC)
    include(joinpath(@__DIR__, "br80_3d_tac_chiral.jl"))
end
if !isdefined(Main, :gb10_singular_invsqrt)
    include(joinpath(@__DIR__, "gb10_gcm_whitening_invsqrt_ozaki2.jl"))
end
if !isdefined(Main, :derive_microscopic_pr134_params)
    include(joinpath(@__DIR__, "pr134_chiral_doublet_gb10.jl"))
end
if !isdefined(Main, :FiveGradedBMTransfer)
    include(joinpath(@__DIR__, "five_graded_bohr_mottelson_transfer_gb10.jl"))
end

using .FiveGradedBMTransfer

const PR134_TAC_REPORT_PATH = joinpath(@__DIR__, "runs", "pr134_3d_tac_amp_gcm_report.txt")

# ============================================================================
# 1. Microscopic 0h_{11/2} Valence Operators & Bloch-Messiah Canonicalization
# ============================================================================

"""
Builds the 12-orbital `0h_{11/2}` m-scheme descriptor ordered in time-reversed
`(+m, -m)` pairs for `Br80ChiralTAC.build_J_operators`, together with the
SO(3)-invariant J=0 pairing matrix `P_pair` and triaxial Nilsson matrix `h_def`.
"""
function build_0h112_valence_ops(p)
    j = p.j_val # 5.5
    morbs12 = [
        (idx = i, orbit = 1, tz = -1, j2 = 11, m2 = s * m2, eps = 0.0)
        for (i, (m2, s)) in enumerate((m2, s) for m2 in 11:-2:1 for s in (1, -1))
    ]
    Jops12 = Br80ChiralTAC.build_J_operators((morbs = morbs12,))

    gam = deg2rad(p.gamma_micro)
    kap = p.kappa_micro
    Jp = Jops12.Jx .+ 1.0im .* Jops12.Jy
    Jm = Jops12.Jx .- 1.0im .* Jops12.Jy
    h_def = kap .* (
        cos(gam) .* (3.0 .* (Jops12.Jz^2) .- (j * (j + 1)) .* Matrix{ComplexF64}(I, 12, 12)) .+
        (0.5 * sqrt(3.0) * sin(gam)) .* (Jp^2 .+ Jm^2)
    )
    h_def = 0.5 .* (h_def .+ h_def')

    # Cross-check against FiveGradedBMTransfer.nilsson_hdef eigenvalues
    Jreal = spin_ops_real(j)
    href = FiveGradedBMTransfer.nilsson_hdef(Jreal, j, p.gamma_micro, kap)
    @assert maximum(abs, eigvals(Hermitian(h_def)) .- eigvals(Symmetric(href))) < 1e-12

    # Condon-Shortley J=0 monopole pair matrix P_pair (P^T = -P, [J, P] via J P + P J^T = 0)
    P_pair = zeros(ComplexF64, 12, 12)
    for k in 1:6
        m_pos = 0.5 * morbs12[2k - 1].m2
        sgn = iseven(round(Int, j - m_pos)) ? 1.0 : -1.0
        P_pair[2k - 1, 2k] = sgn
        P_pair[2k, 2k - 1] = -sgn
    end
    so3_pair_err = max(
        norm(Jops12.Jx * P_pair .+ P_pair * transpose(Jops12.Jx)),
        norm(Jops12.Jy * P_pair .+ P_pair * transpose(Jops12.Jy)),
        norm(Jops12.Jz * P_pair .+ P_pair * transpose(Jops12.Jz)),
    )
    @assert so3_pair_err < 1e-13 "J=0 pairing scalar broken: $so3_pair_err"

    m_list = [0.5 * m.m2 for m in morbs12]
    # Rank-1 spherical spin operators j_{1, mu} for B(M1)
    j1_ops = [
        (Jops12.Jx .- 1.0im .* Jops12.Jy) ./ sqrt(2.0),   # mu = -1
        Jops12.Jz,                                         # mu =  0
        -(Jops12.Jx .+ 1.0im .* Jops12.Jy) ./ sqrt(2.0),  # mu = +1
    ]

    return (; morbs12, Jops12, h_def, P_pair, m_list, j1_ops)
end

"""
Counts blocked (unpaired, occupied) modes in the kernel of `kappa` to enforce exact
odd quasiparticle number parity (`q = 1`) across gapless cranking level crossings.
"""
function count_blocked_modes(R::Matrix{ComplexF64})
    N = size(R, 1) ÷ 2
    rho = 0.5 .* (R[1:N, 1:N] .+ R[1:N, 1:N]')
    kap = 0.5 .* (R[1:N, (N + 1):2N] .- transpose(R[1:N, (N + 1):2N]))
    K2 = 0.5 .* (kap * kap' .+ (kap * kap')')
    Fk = eigen(Hermitian(K2))
    ker_idx = findall(v -> v < 1e-12, Fk.values)
    isempty(ker_idx) && return 0
    Uker = Fk.vectors[:, ker_idx]
    n_ker = eigvals(Hermitian(0.5 .* (Uker' * rho * Uker .+ (Uker' * rho * Uker)')))
    return count(v -> v > 0.5, n_ker)
end

"""
Solves the 1-quasiparticle blocked Bogoliubov eigenproblem for one species
(`N = 12` orbitals, `24x24` Nambu space), preserving odd quasiparticle parity.
"""
function solve_1qp_hfb_species(h::Matrix{ComplexF64}, Delta::Matrix{ComplexF64}, mu::Float64)
    N = size(h, 1)
    hm = h .- mu .* Matrix{ComplexF64}(I, N, N)
    H_hfb = [hm Delta; -conj.(Delta) -conj.(hm)]
    H_hfb = 0.5 .* (H_hfb .+ H_hfb')
    F = eigen(Hermitian(H_hfb))
    W_neg = F.vectors[:, 1:N]
    R0 = 0.5 .* (W_neg * W_neg' .+ (W_neg * W_neg')')
    if isodd(count_blocked_modes(R0))
        return R0
    else
        SigX = [zeros(ComplexF64, N, N) Matrix{ComplexF64}(I, N, N);
                Matrix{ComplexF64}(I, N, N) zeros(ComplexF64, N, N)]
        wp = F.vectors[:, N + 1]
        wm = SigX * conj.(wp)
        R1 = R0 .- (wm * wm') .+ (wp * wp')
        return 0.5 .* (R1 .+ R1')
    end
end

function find_mu_for_1qp(h::Matrix{ComplexF64}, Delta::Matrix{ComplexF64},
                         N_target::Float64, mu_guess::Float64)
    N = size(h, 1)
    lo, hi = mu_guess - 6.0, mu_guess + 6.0
    for _ in 1:18
        mid = 0.5 * (lo + hi)
        n = real(tr(solve_1qp_hfb_species(h, Delta, mid)[1:N, 1:N]))
        if n < N_target
            lo = mid
        else
            hi = mid
        end
    end
    return 0.5 * (lo + hi)
end

"""
Exact Bloch-Messiah / Youla canonical decomposition of a Bogoliubov Nambu projector `R`,
deflating all empty modes (`n_k < occ_tol`, `v_k = 0`) and separating `p` active
canonical pairs `(u_k, v_k)` from `q` blocked unpaired occupied modes (`n_r > 1 - occ_tol`).
"""
function extract_bloch_messiah_canonical(R::Matrix{ComplexF64}; occ_tol::Float64 = 1e-10)
    N = size(R, 1) ÷ 2
    rho = 0.5 .* (R[1:N, 1:N] .+ R[1:N, 1:N]')
    kap = 0.5 .* (R[1:N, (N + 1):2N] .- transpose(R[1:N, (N + 1):2N]))

    Fe = eigen(Hermitian(rho))
    vals = Fe.values
    U0 = Fe.vectors

    idx_blk  = findall(v -> v > 1.0 - occ_tol, vals)
    idx_pair = findall(v -> occ_tol <= v <= 1.0 - occ_tol, vals)

    D_blk = U0[:, idx_blk]
    D_pair = Matrix{ComplexF64}(undef, N, length(idx_pair))
    u_vec = Float64[]
    v_vec = ComplexF64[]

    if !isempty(idx_pair)
        Up = U0[:, idx_pair]
        np_vec = vals[idx_pair]
        Kp = 0.5 .* (Up' * kap * conj.(Up) .- transpose(Up' * kap * conj.(Up)))

        out_col = 0
        i = 1
        while i <= length(idx_pair)
            j = i
            while j < length(idx_pair) && abs(np_vec[j + 1] - np_vec[i]) < 1e-7
                j += 1
            end
            cl = i:j
            m_cl = length(cl)
            @assert iseven(m_cl) "Paired canonical cluster must have even dimension, got $m_cl"
            K_cl = Kp[cl, cl]
            U_cl = Up[:, cl]
            v2_cl = clamp(sum(np_vec[cl]) / m_cl, 0.0, 1.0)
            vk = sqrt(v2_cl)
            uk = sqrt(max(0.0, 1.0 - v2_cl))

            Q_rem = Matrix{ComplexF64}(I, m_cl, m_cl)
            for _ in 1:(m_cl ÷ 2)
                w1 = Q_rem[:, 1]
                z = K_cl * conj.(w1)
                nz = norm(z)
                @assert nz > 1e-12 "Zero pairing norm in canonical Youla cluster: nz=$nz"
                w2 = -(z ./ nz)
                D_pair[:, out_col + 1] .= U_cl * w1
                D_pair[:, out_col + 2] .= U_cl * w2
                out_col += 2
                push!(u_vec, uk)
                push!(v_vec, ComplexF64(vk, 0.0))
                if size(Q_rem, 2) > 2
                    P_perp = Matrix{ComplexF64}(I, m_cl, m_cl) .- w1 * w1' .- w2 * w2'
                    Q_rem = svd(P_perp * Q_rem[:, 2:end]).U[:, 1:(size(Q_rem, 2) - 2)]
                end
            end
            i = j + 1
        end
    end

    D_act = hcat(D_pair, D_blk)
    n_act = size(D_act, 2)
    X = zeros(ComplexF64, n_act, n_act)
    for k in eachindex(u_vec)
        x = u_vec[k] / v_vec[k]
        X[2k - 1, 2k] = -x
        X[2k, 2k - 1] = x
    end
    return (; D_act, u = u_vec, v = v_vec, X, p = length(u_vec), q = length(idx_blk), n_act)
end

# ============================================================================
# 2. Robledo-Bertsch Pfaffian Overlap & Generalized Wick Kernel
# ============================================================================

"""
Builds the skew-symmetric Robledo-Bertsch extended matrix `M_ab^ext(Omega)` for
bra canonical state `ca` and rotated ket canonical state `Db_rot = R(Omega) * cb.D_act`,
evaluating the overlap directly via `amp_gcm_3d_engine.pfaffian(M)` and (optionally)
returning generalized Wick transition densities `(rho_ab, kap_ba, kap_ab_star)` from `inv(M)`.
"""
function robledo_pfaffian_kernel(ca, cb, Db_rot::Matrix{ComplexF64}; need_wick::Bool = true)
    S = ca.D_act' * Db_rot
    M = [cb.X -transpose(S); S -conj.(ca.X)]
    nb = cb.n_act
    sgn = iseven((nb * (nb + 1)) ÷ 2) ? 1.0 : -1.0
    pref = sgn * prod(conj.(ca.v); init = 1.0 + 0.0im) * prod(cb.v; init = 1.0 + 0.0im)
    ov = pref * pfaffian(M)
    if !need_wick || abs(ov) < 1e-13
        return (; ov, M, rho = nothing, kap_ba = nothing, kap_ab_star = nothing)
    end
    Minv = inv(M)
    na = ca.n_act
    rho = Db_rot * Minv[1:nb, (nb + 1):(nb + na)] * ca.D_act'
    kap_ba = -(Db_rot * Minv[1:nb, 1:nb] * transpose(Db_rot))
    kap_ab_star = conj.(ca.D_act) * Minv[(nb + 1):(nb + na), (nb + 1):(nb + na)] * ca.D_act'
    return (; ov, M, rho, kap_ba, kap_ab_star)
end

"""
Evaluates the self-consistent two-body pairing energy contraction
`-G * <a | P^dag P R(Omega) | b> / <a | R(Omega) | b>` via generalized Wick's theorem.
"""
@inline tr_prod(A::AbstractMatrix{ComplexF64}, B::AbstractMatrix{ComplexF64}) = dot(A', B)

@inline function wick_pairing_energy(G::Float64, P_pair::Matrix{ComplexF64},
                                     rho::Matrix{ComplexF64},
                                     kap_ba::Matrix{ComplexF64},
                                     kap_ab_star::Matrix{ComplexF64})::ComplexF64
    t_pair = (0.5 * tr_prod(P_pair, kap_ab_star)) * (0.5 * tr_prod(conj.(P_pair), kap_ba))
    t_hf = 0.5 * tr_prod(P_pair' * rho, P_pair * transpose(rho))
    return -G * (t_pair + t_hf)
end

# ============================================================================
# 3. 3D TAC Self-Consistent Cranking Solver (I = 12 .. 16)
# ============================================================================

function calibrate_pr134_tac_system(p, vops)
    evals_sp = eigvals(Hermitian(vops.h_def))
    mu_p0 = evals_sp[1]     # lowest 0h_{11/2} orbital (1 proton)
    mu_n0 = evals_sp[end]   # highest 0h_{11/2} orbital (1 neutron hole / 11 particles)

    Dp0 = p.sol_core.delta_p .* vops.P_pair
    Dn0 = p.sol_core.delta_n .* vops.P_pair

    Rp0 = solve_1qp_hfb_species(vops.h_def, Dp0, mu_p0)
    Rn0 = solve_1qp_hfb_species(vops.h_def, Dn0, mu_n0)
    Np0 = real(tr(Rp0[1:12, 1:12]))
    Nn0 = real(tr(Rn0[1:12, 1:12]))

    # Self-consistent monopole pairing strength G_tau matching Stage 1 Delta_tau at omega = 0
    kapp0 = Rp0[1:12, 13:24]
    kapn0 = Rn0[1:12, 13:24]
    G_p = p.sol_core.delta_p / max(abs(0.5 * tr(vops.P_pair' * kapp0)), 1e-8)
    G_n = p.sol_core.delta_n / max(abs(0.5 * tr(vops.P_pair' * kapn0)), 1e-8)

    return (; mu_p0, mu_n0, Dp0, Dn0, Np0, Nn0, G_p, G_n)
end

function solve_tac_point(wvec::NTuple{3, Float64}, p, vops, cal)
    wx, wy, wz = wvec
    Jx, Jy, Jz = vops.Jops12.Jx, vops.Jops12.Jy, vops.Jops12.Jz
    jp_exp = [0.0, 0.0, 0.0]
    jn_exp = [0.0, 0.0, 0.0]
    mup, mun = cal.mu_p0, cal.mu_n0
    Rp = zeros(ComplexF64, 24, 24)
    Rn = zeros(ComplexF64, 24, 24)

    converged_1qp = false
    for _ in 1:32
        hp = vops.h_def .- ((wx + p.g_np_micro * jn_exp[1]) .* Jx .+
                            (wy + p.g_np_micro * jn_exp[2]) .* Jy .+
                            (wz + p.g_np_micro * jn_exp[3]) .* Jz)
        hn = vops.h_def .- ((wx + p.g_np_micro * jp_exp[1]) .* Jx .+
                            (wy + p.g_np_micro * jp_exp[2]) .* Jy .+
                            (wz + p.g_np_micro * jp_exp[3]) .* Jz)
        mup = find_mu_for_1qp(hp, cal.Dp0, cal.Np0, mup)
        mun = find_mu_for_1qp(hn, cal.Dn0, cal.Nn0, mun)
        Rp = solve_1qp_hfb_species(hp, cal.Dp0, mup)
        Rn = solve_1qp_hfb_species(hn, cal.Dn0, mun)
        rhop = Rp[1:12, 1:12]
        rhon = Rn[1:12, 1:12]
        jp_new = [real(tr(Jx * rhop)), real(tr(Jy * rhop)), real(tr(Jz * rhop))]
        jn_new = [real(tr(Jx * rhon)), real(tr(Jy * rhon)), real(tr(Jz * rhon))]
        err = norm(jp_new .- jp_exp) + norm(jn_new .- jn_exp)
        jp_exp = 0.7 .* jp_new .+ 0.3 .* jp_exp
        jn_exp = 0.7 .* jn_new .+ 0.3 .* jn_exp
        if err < 1e-9
            converged_1qp = true
            break
        end
    end

    rhop = Rp[1:12, 1:12]; rhon = Rn[1:12, 1:12]
    kapp = Rp[1:12, 13:24]; kapn = Rn[1:12, 13:24]
    E_sp = real(tr(vops.h_def * rhop)) + real(tr(vops.h_def * rhon)) - p.g_np_micro * dot(jp_exp, jn_exp)
    # HFB pairing energy E_pair = (1/2) Re[Tr(Delta kappa^dagger)] < 0 (matches br80_3d_tac_chiral.jl:126)
    E_pair = 0.5 * real(tr(cal.Dp0 * kapp')) + 0.5 * real(tr(cal.Dn0 * kapn'))
    E_core = 0.5 * (p.J_hydro[1] * wx^2 + p.J_hydro[2] * wy^2 + p.J_hydro[3] * wz^2)
    R_vec = [p.J_hydro[1] * wx, p.J_hydro[2] * wy, p.J_hydro[3] * wz]
    J_tot = R_vec .+ jp_exp .+ jn_exp
    E_tot = E_core + E_sp + E_pair
    E_routh = E_tot - dot([wx, wy, wz], J_tot)
    chi_tac = dot(R_vec, cross(jp_exp, jn_exp))
    return (; wvec, Rp, Rn, R_vec, jp = jp_exp, jn = jn_exp, J_tot, E_core, E_pair, E_tot, E_routh, chi_tac, converged = converged_1qp)
end

function solve_sc_tac_for_spin(I_spin::Int, p, vops, cal; init_guess::Tuple{Float64, Float64, Float64} = (NaN, 55.0, 38.0))
    I_tgt = sqrt(Float64(I_spin * (I_spin + 1)))
    w_mag = isnan(init_guess[1]) ? (I_tgt / p.J_hydro[1]) * 0.70 : init_guess[1]
    th, ph = init_guess[2], init_guess[3]

    # Full 3D self-consistent chiral solution: minimize E_routh(w_mag, th, ph) <=> <J> || omega
    best_3d = solve_tac_point((w_mag * sind(th) * cosd(ph), w_mag * sind(th) * sind(ph), w_mag * cosd(th)), p, vops, cal)
    for (step, w_damp) in ((8.0, 0.75), (3.0, 0.80), (1.0, 0.85), (0.3, 0.90))
        improved = true
        while improved
            improved = false
            for (dth, dph) in ((step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step))
                th_t = clamp(th + dth, 0.0, 90.0)
                ph_t = clamp(ph + dph, 0.0, 90.0)
                rt = solve_tac_point((w_mag * sind(th_t) * cosd(ph_t), w_mag * sind(th_t) * sind(ph_t), w_mag * cosd(th_t)), p, vops, cal)
                if rt.E_routh < best_3d.E_routh - 1e-8
                    best_3d = rt; th = th_t; ph = ph_t; improved = true
                end
            end
        end
        w_mag = w_mag * (I_tgt / norm(best_3d.J_tot))^w_damp
        best_3d = solve_tac_point((w_mag * sind(th) * cosd(ph), w_mag * sind(th) * sind(ph), w_mag * cosd(th)), p, vops, cal)
    end
    ang_err = norm(cross(best_3d.J_tot, collect(best_3d.wvec))) / (norm(best_3d.J_tot) * w_mag)

    # Planar (phi = 0) optimal solution at the SAME cranking frequency w_mag
    best_pl = nothing
    for th_pl in 15.0:10.0:85.0
        r = solve_tac_point((w_mag * sind(th_pl), 0.0, w_mag * cosd(th_pl)), p, vops, cal)
        if best_pl === nothing || r.E_routh < best_pl.E_routh
            best_pl = (r..., th = th_pl, ph = 0.0)
        end
    end
    for step in (3.0, 1.0)
        improved = true
        while improved
            improved = false
            for dth in (-step, step)
                th_t = clamp(best_pl.th + dth, 5.0, 88.0)
                rt = solve_tac_point((w_mag * sind(th_t), 0.0, w_mag * cosd(th_t)), p, vops, cal)
                if rt.E_routh < best_pl.E_routh - 1e-8
                    best_pl = (rt..., th = th_t, ph = 0.0)
                    improved = true
                end
            end
        end
    end

    # Mirror chiral partner (theta, -phi)
    mir = solve_tac_point((w_mag * sind(th) * cosd(-ph), w_mag * sind(th) * sind(-ph), w_mag * cosd(th)), p, vops, cal)

    return (; I_spin, I_tgt, w_mag, th, ph, chiral = best_3d, mirror = mir, planar = best_pl, ang_err)
end

# ============================================================================
# 4. Core Rotor Space & Collective Multipole Operators
# ============================================================================

function build_triaxial_core_space(p; Rmax::Int = 16)
    R_list = collect(0:2:Rmax)
    off_R = Dict{Int, Int}()
    dim_c = 0
    for R in R_list
        off_R[R] = dim_c
        dim_c += 2 * R + 1
    end

    Rx = zeros(ComplexF64, dim_c, dim_c)
    Ry = zeros(ComplexF64, dim_c, dim_c)
    Rz = zeros(ComplexF64, dim_c, dim_c)
    for R in R_list
        o = off_R[R]
        for idx in 1:(2R)
            m = Float64(-R + idx - 1)
            val = sqrt(Float64(R * (R + 1)) - m * (m + 1.0))
            Rx[o + idx + 1, o + idx] += 0.5 * val
            Rx[o + idx, o + idx + 1] += 0.5 * val
            Ry[o + idx + 1, o + idx] += -0.5im * val
            Ry[o + idx, o + idx + 1] += +0.5im * val
        end
        for idx in 1:(2R + 1)
            Rz[o + idx, o + idx] = Float64(-R + idx - 1)
        end
    end
    H_core = p.A_hydro[1] .* (Rx^2) .+ p.A_hydro[2] .* (Ry^2) .+ p.A_hydro[3] .* (Rz^2)
    H_core = 0.5 .* (H_core .+ H_core')

    # Rank-1 core magnetic dipole tensor R_{1, mu} (mu in -1:1)
    R1_ops = [
        (Rx .- 1.0im .* Ry) ./ sqrt(2.0),
        Rz,
        -(Rx .+ 1.0im .* Ry) ./ sqrt(2.0),
    ]

    # Rank-2 collective E2 tensor Q_{2, mu} on core rotor space (Wigner-Eckart)
    Q2_core = [zeros(ComplexF64, dim_c, dim_c) for _ in 1:5]
    for Rp in R_list, R in R_list
        abs(R - Rp) > 2 && continue
        c0 = cg_int(R, 0, 2, 0, Rp, 0)
        abs(c0) < 1e-14 && continue
        rme = sqrt(5.0 / (16.0 * pi)) * p.Q0_micro * sqrt(Float64(2R + 1)) * c0
        oR = off_R[R]; oRp = off_R[Rp]
        for mu in -2:2, k in 1:(2R + 1)
            K = -R + k - 1; Kp = K + mu
            abs(Kp) > Rp && continue
            cg = cg_int(R, K, 2, mu, Rp, Kp)
            abs(cg) < 1e-14 && continue
            Q2_core[mu + 3][oRp + Kp + Rp + 1, oR + k] = (rme / sqrt(Float64(2Rp + 1))) * cg
        end
    end

    # Self-test SU(2) rank-2 tensor & Hermiticity
    Rp_op = Rx .+ 1.0im .* Ry
    max_q_err = 0.0
    for mu in -2:2
        max_q_err = max(max_q_err, norm((Rz * Q2_core[mu + 3] .- Q2_core[mu + 3] * Rz) .- mu .* Q2_core[mu + 3]))
        sgn = iseven(mu) ? 1.0 : -1.0
        max_q_err = max(max_q_err, norm(Q2_core[mu + 3]' .- sgn .* Q2_core[-mu + 3]))
        if mu < 2
            fac = sqrt(Float64((2 - mu) * (3 + mu)))
            max_q_err = max(max_q_err, norm((Rp_op * Q2_core[mu + 3] .- Q2_core[mu + 3] * Rp_op) .- fac .* Q2_core[mu + 4]))
        end
    end
    @assert max_q_err < 1e-10 "Core Q2 SU(2) tensor error: $max_q_err"

    return (; Rmax, R_list, off_R, dim_c, Rx, Ry, Rz, H_core, R1_ops, Q2_core)
end

function build_cranked_core_wavepacket(wvec::NTuple{3, Float64}, core, p)
    c = zeros(ComplexF64, core.dim_c)
    R_cl = norm([p.J_hydro[1] * wvec[1], p.J_hydro[2] * wvec[2], p.J_hydro[3] * wvec[3]])
    for R in core.R_list
        o = core.off_R[R]
        idx = (o + 1):(o + 2R + 1)
        H_sub = core.H_core[idx, idx] .- (wvec[1] .* core.Rx[idx, idx] .+
                                          wvec[2] .* core.Ry[idx, idx] .+
                                          wvec[3] .* core.Rz[idx, idx])
        vR = eigen(Hermitian(0.5 .* (H_sub .+ H_sub'))).vectors[:, 1]
        wR = sqrt(Float64(2R + 1)) * exp(-0.5 * ((R - R_cl) / 3.5)^2)
        c[idx] .= wR .* vR
    end
    c ./= norm(c)
    return c
end

# ============================================================================
# 5. Self-Tests: Robledo Pfaffian, Slater Limit, & Kato-Bruhat Horizon
# ============================================================================

function run_robledo_pfaffian_verifications(vops, tac_states, logln)
    logln("\n[Stage 3B] Robledo-Bertsch Pfaffian & Kato-Bruhat Horizon Verification:")

    # 1. Skew-symmetry ||M + M^T||_inf <= 1e-14 and self-overlap = 1
    can_p = [extract_bloch_messiah_canonical(s.Rp) for s in tac_states]
    can_n = [extract_bloch_messiah_canonical(s.Rn) for s in tac_states]
    max_skew = 0.0
    max_self_err = 0.0
    Ry_test = exp(-0.73im .* vops.Jops12.Jy)
    for (idx, cp) in enumerate(can_p)
        k_self = robledo_pfaffian_kernel(cp, cp, cp.D_act; need_wick = false)
        k_rot  = robledo_pfaffian_kernel(cp, can_p[min(idx + 1, end)], Ry_test * can_p[min(idx + 1, end)].D_act; need_wick = false)
        max_skew = max(max_skew, norm(k_self.M .+ transpose(k_self.M), Inf), norm(k_rot.M .+ transpose(k_rot.M), Inf))
        max_self_err = max(max_self_err, abs(k_self.ov - 1.0))
    end
    for (idx, cn) in enumerate(can_n)
        k_self = robledo_pfaffian_kernel(cn, cn, cn.D_act; need_wick = false)
        max_skew = max(max_skew, norm(k_self.M .+ transpose(k_self.M), Inf))
        max_self_err = max(max_self_err, abs(k_self.ov - 1.0))
    end
    @assert max_skew <= 1e-14 && max_self_err < 1e-13
    logln(@sprintf("  1. Skew-symmetry ||M + M^T||_inf = %.3e (<= 1e-14) | Self-overlap |ov - 1| = %.3e", max_skew, max_self_err))

    # 2. Unpaired v_k in {0, 1} limit (with empty v_k=0 modes deflated): exact agreement with det(S_ab)
    Dp_zero = zeros(ComplexF64, 12, 12)
    Rp_slater_a = solve_1qp_hfb_species(vops.h_def .- 0.2 .* vops.Jops12.Jx, Dp_zero, eigvals(Hermitian(vops.h_def))[1])
    Rp_slater_b = solve_1qp_hfb_species(vops.h_def .- 0.5 .* vops.Jops12.Jz, Dp_zero, eigvals(Hermitian(vops.h_def))[1])
    ca_sl = extract_bloch_messiah_canonical(Rp_slater_a)
    cb_sl = extract_bloch_messiah_canonical(Rp_slater_b)
    @assert ca_sl.p == 0 && ca_sl.q == 1 && cb_sl.p == 0 && cb_sl.q == 1 # 11 empty v_k=0 modes deflated!
    Db_rot_sl = Ry_test * cb_sl.D_act
    k_sl = robledo_pfaffian_kernel(ca_sl, cb_sl, Db_rot_sl; need_wick = false)
    det_sl = det(ca_sl.D_act' * Db_rot_sl)
    slater_err = abs(k_sl.ov - det_sl)
    @assert slater_err < 1e-14
    logln(@sprintf("  2. Unpaired v_k in {0,1} limit (11 empty v_k=0 deflated, q=1): |pf_ov - det(S_ab)| = %.3e", slater_err))

    # 3. Kato-Bruhat zero-overlap crossing across beta in [0, 2pi] on real planar 1qp+1qn state
    #    (where overlap is purely real and crosses 0 transversely: +ov -> 0 -> -ov)
    st_pl = tac_states[end] # planar state (phi = 0, real D_act)
    cp_pl = extract_bloch_messiah_canonical(st_pl.Rp)
    cn_pl = extract_bloch_messiah_canonical(st_pl.Rn)
    betas_kb = collect(range(0.0, 2.0 * pi; length = 121))
    ovs_kb = Float64[]
    dets_kb = Float64[]
    for b in betas_kb
        Rb = exp(-1.0im * b .* vops.Jops12.Jy)
        kp = robledo_pfaffian_kernel(cp_pl, cp_pl, Rb * cp_pl.D_act; need_wick = false)
        kn = robledo_pfaffian_kernel(cn_pl, cn_pl, Rb * cn_pl.D_act; need_wick = false)
        ov_b = kp.ov * kn.ov
        @assert abs(imag(ov_b)) < 1e-12 "Planar real-rotation overlap must remain real"
        push!(ovs_kb, real(ov_b))
        push!(dets_kb, real(det(kp.M) * det(kn.M)))
    end
    # Locate first transverse zero-crossing ov(i) > 0 -> ov(i+1) < 0
    cross_idx = findfirst(i -> ovs_kb[i] > 1e-4 && ovs_kb[i + 1] < -1e-4, 1:(length(betas_kb) - 1))
    @assert cross_idx !== nothing "Expected transverse Kato-Bruhat zero crossing"
    b_lo, b_hi = betas_kb[cross_idx], betas_kb[cross_idx + 1]
    ov_lo, ov_hi = ovs_kb[cross_idx], ovs_kb[cross_idx + 1]
    # Note: Onishi's principal sqrt(det) is non-negative across the crossing (pi phase discontinuity!)
    onishi_lo = sqrt(max(dets_kb[cross_idx], 0.0)) * real(prod(abs2.(cp_pl.v)) * prod(abs2.(cn_pl.v)))
    onishi_hi = sqrt(max(dets_kb[cross_idx + 1], 0.0)) * real(prod(abs2.(cp_pl.v)) * prod(abs2.(cn_pl.v)))
    @assert ov_lo > 0.0 && ov_hi < 0.0 && onishi_lo > 0.0 && onishi_hi > 0.0
    logln(@sprintf("  3. Kato-Bruhat crossing at beta in [%.4f, %.4f] rad: Pfaffian ov = %+.5f -> %+.5f (continuous sign!), Onishi +sqrt(det) = %+.5f -> %+.5f (fails sign!)",
                   b_lo, b_hi, ov_lo, ov_hi, onishi_lo, onishi_hi))
end

# ============================================================================
# 6. 3D AMP + GCM Kernels via Robledo Pfaffian & Core Wigner D
# ============================================================================

function compute_pr134_3d_amp_gcm_kernels(tac_states, p, vops, cal, core;
                                           J_list::Vector{Int} = [12, 13, 14, 15, 16],
                                           nA::Int = 46, nB::Int = 26, nG::Int = 46)
    Mst = length(tac_states)
    Jmax = maximum(J_list)
    Rmax = core.Rmax

    can_p = [extract_bloch_messiah_canonical(s.Rp) for s in tac_states]
    can_n = [extract_bloch_messiah_canonical(s.Rn) for s in tac_states]
    core_vecs = [build_cranked_core_wavepacket(s.wvec, core, p) for s in tac_states]
    H_core_vecs = [core.H_core * c for c in core_vecs]
    R1_core_vecs = [[core.R1_ops[nu] * c for c in core_vecs] for nu in 1:3]
    Q2_core_vecs = [[core.Q2_core[mu] * c for c in core_vecs] for mu in 1:5]

    alphas = [2.0 * pi * (a - 1) / nA for a in 1:nA]
    gammas = [2.0 * pi * (g - 1) / nG for g in 1:nG]
    cb, wb = gauss_legendre(nB)
    betas = acos.(cb)

    # Cross-check exp(beta * spin_ops_real(J).Jy_im) == amp_gcm_3d_engine.wigner_d for J <= 5
    for J_chk in (0, 2, 4)
        D_exp = exp(0.73 .* spin_ops_real(Float64(J_chk)).Jy_im)
        D_ref = [wigner_d(J_chk, M, K, 0.73) for M in -J_chk:J_chk, K in -J_chk:J_chk]
        @assert maximum(abs, D_exp .- D_ref) < 1e-14
    end

    Jy_im_tab = Dict(J => spin_ops_real(Float64(J)).Jy_im for J in union(core.R_list, J_list))

    expA_pos = [exp(1.0im * K * a) for K in -Jmax:Jmax, a in alphas]
    expG_pos = [exp(1.0im * K * g) for K in -Jmax:Jmax, g in gammas]
    expA_neg_c = [exp(-1.0im * K * a) for K in -Rmax:Rmax, a in alphas]
    expG_neg_c = [exp(-1.0im * K * g) for K in -Rmax:Rmax, g in gammas]

    Nmat  = Dict(J => zeros(ComplexF64, Mst * (2J + 1), Mst * (2J + 1)) for J in J_list)
    Hmat  = Dict(J => zeros(ComplexF64, Mst * (2J + 1), Mst * (2J + 1)) for J in J_list)
    M1int = Dict(J => zeros(ComplexF64, 3, Mst * (2J + 1), Mst * (2J + 1)) for J in J_list)
    Q2int = Dict(J => zeros(ComplexF64, 5, Mst * (2J + 1), Mst * (2J + 1)) for J in J_list)

    vol_f = (2.0 * pi / nA) * (2.0 * pi / nG) / (8.0 * pi^2)

    @inline function core_ag_matrix(va_full::Vector{ComplexF64}, vb_full::Vector{ComplexF64}, dR)
        Fc = zeros(ComplexF64, 2 * Rmax + 1, 2 * Rmax + 1)
        for R in core.R_list
            o = core.off_R[R]; offK = Rmax - R
            va = @view va_full[(o + 1):(o + 2R + 1)]
            vb = @view vb_full[(o + 1):(o + 2R + 1)]
            Fc[(offK + 1):(offK + 2R + 1), (offK + 1):(offK + 2R + 1)] .+= (conj.(va) * transpose(vb)) .* dR[R]
        end
        return transpose(expA_neg_c) * Fc * expG_neg_c
    end

    for ib in 1:nB
        beta = betas[ib]
        wb_vol = wb[ib] * vol_f
        Ry12 = exp(-1.0im * beta .* vops.Jops12.Jy)
        dR = Dict(R => exp(beta .* Jy_im_tab[R]) for R in core.R_list)
        dJ = Dict(J => exp(beta .* Jy_im_tab[J]) for J in J_list)

        ov_core_ag = Array{ComplexF64, 4}(undef, nA, nG, Mst, Mst)
        H_core_ag  = Array{ComplexF64, 4}(undef, nA, nG, Mst, Mst)
        R1_core_ag = Array{ComplexF64, 5}(undef, 3, nA, nG, Mst, Mst)
        Q2_core_ag = Array{ComplexF64, 5}(undef, 5, nA, nG, Mst, Mst)

        for b in 1:Mst, a in 1:Mst
            ov_core_ag[:, :, a, b] .= core_ag_matrix(core_vecs[a], core_vecs[b], dR)
            if a <= b
                H_core_ag[:, :, a, b] .= core_ag_matrix(H_core_vecs[a], core_vecs[b], dR)
            end
            for nu in 1:3
                R1_core_ag[nu, :, :, a, b] .= core_ag_matrix(R1_core_vecs[nu][a], core_vecs[b], dR)
            end
            for mu in 1:5
                Q2_core_ag[mu, :, :, a, b] .= core_ag_matrix(Q2_core_vecs[mu][a], core_vecs[b], dR)
            end
        end

        ON_ag  = zeros(ComplexF64, nA, nG, Mst, Mst)
        OH_ag  = zeros(ComplexF64, nA, nG, Mst, Mst)
        OM1_ag = zeros(ComplexF64, 3, nA, nG, Mst, Mst)
        OQ2_ag = zeros(ComplexF64, 5, nA, nG, Mst, Mst)

        for ia in 1:nA
            pA = [exp(-1.0im * alphas[ia] * m) for m in vops.m_list]
            RA = pA .* Ry12
            for ig in 1:nG
                pG = [exp(-1.0im * gammas[ig] * m) for m in vops.m_list]
                R12 = RA .* transpose(pG)
                Dp_rot = [R12 * can_p[b].D_act for b in 1:Mst]
                Dn_rot = [R12 * can_n[b].D_act for b in 1:Mst]

                for b in 1:Mst, a in 1:Mst
                    kp = robledo_pfaffian_kernel(can_p[a], can_p[b], Dp_rot[b]; need_wick = true)
                    abs(kp.ov) < 1e-13 && continue
                    kn = robledo_pfaffian_kernel(can_n[a], can_n[b], Dn_rot[b]; need_wick = true)
                    ov_val = kp.ov * kn.ov
                    abs(ov_val) < 1e-13 && continue

                    ov_c = ov_core_ag[ia, ig, a, b]
                    if a <= b
                        ON_ag[ia, ig, a, b] = ov_c * ov_val
                        e_sp_p = tr_prod(vops.h_def, kp.rho)
                        e_sp_n = tr_prod(vops.h_def, kn.rho)
                        jp_1 = tr_prod(vops.Jops12.Jx, kp.rho); jp_2 = tr_prod(vops.Jops12.Jy, kp.rho); jp_3 = tr_prod(vops.Jops12.Jz, kp.rho)
                        jn_1 = tr_prod(vops.Jops12.Jx, kn.rho); jn_2 = tr_prod(vops.Jops12.Jy, kn.rho); jn_3 = tr_prod(vops.Jops12.Jz, kn.rho)
                        e_np = -p.g_np_micro * (jp_1 * jn_1 + jp_2 * jn_2 + jp_3 * jn_3)
                        e_pair_p = wick_pairing_energy(cal.G_p, vops.P_pair, kp.rho, kp.kap_ba, kp.kap_ab_star)
                        e_pair_n = wick_pairing_energy(cal.G_n, vops.P_pair, kn.rho, kn.kap_ba, kn.kap_ab_star)
                        E_val_tr = e_sp_p + e_sp_n + e_np + e_pair_p + e_pair_n
                        OH_ag[ia, ig, a, b] = (H_core_ag[ia, ig, a, b] + ov_c * E_val_tr) * ov_val
                    end

                    for nu in 1:3
                        mu_p_tr = p.g_p_schmidt * tr_prod(vops.j1_ops[nu], kp.rho)
                        mu_n_tr = p.g_n_schmidt * tr_prod(vops.j1_ops[nu], kn.rho)
                        OM1_ag[nu, ia, ig, a, b] = (p.g_R_core * R1_core_ag[nu, ia, ig, a, b] + ov_c * (mu_p_tr + mu_n_tr)) * ov_val
                    end

                    for mu in 1:5
                        OQ2_ag[mu, ia, ig, a, b] = Q2_core_ag[mu, ia, ig, a, b] * ov_val
                    end
                end
            end
        end

        for b in 1:Mst, a in 1:Mst
            FN = a <= b ? expA_pos * (@view ON_ag[:, :, a, b]) * transpose(expG_pos) : nothing
            FH = a <= b ? expA_pos * (@view OH_ag[:, :, a, b]) * transpose(expG_pos) : nothing
            FM1 = [expA_pos * (@view OM1_ag[nu, :, :, a, b]) * transpose(expG_pos) for nu in 1:3]
            FQ2 = [expA_pos * (@view OQ2_ag[mu, :, :, a, b]) * transpose(expG_pos) for mu in 1:5]

            for J in J_list
                wJ = Float64(2J + 1) * wb_vol
                off = Jmax - J
                nK = 2J + 1
                row0 = (a - 1) * nK
                col0 = (b - 1) * nK
                NJ = Nmat[J]; HJ = Hmat[J]
                M1J = M1int[J]; Q2J = Q2int[J]
                dmat = dJ[J]

                @inbounds for kp in 1:nK, k in 1:nK
                    f = wJ * dmat[k, kp]
                    if a <= b
                        val_n = f * FN[off + k, off + kp]
                        val_h = f * FH[off + k, off + kp]
                        NJ[row0 + k, col0 + kp] += val_n
                        HJ[row0 + k, col0 + kp] += val_h
                        if a != b
                            NJ[col0 + kp, row0 + k] += conj(val_n)
                            HJ[col0 + kp, row0 + k] += conj(val_h)
                        end
                    end
                    for nu in 1:3
                        M1J[nu, row0 + k, col0 + kp] += f * FM1[nu][off + k, off + kp]
                    end
                    for mu in 1:5
                        Q2J[mu, row0 + k, col0 + kp] += f * FQ2[mu][off + k, off + kp]
                    end
                end
            end
        end
    end

    return (; Nmat, Hmat, M1int, Q2int, Mst)
end

# ============================================================================
# 7. Ozaki-II Coupled/Projected Newton-Schulz Hill-Wheeler Solver & Verification
# ============================================================================

@inline complex_to_doubled_real(Z::AbstractMatrix{ComplexF64}) = Float64[real.(Z) -imag.(Z); imag.(Z) real.(Z)]
@inline function doubled_real_to_complex(R::AbstractMatrix{Float64})
    n = size(R, 1) ÷ 2
    A = 0.5 .* (R[1:n, 1:n] .+ R[(n + 1):2n, (n + 1):2n])
    B = 0.5 .* (R[(n + 1):2n, 1:n] .- R[1:n, (n + 1):2n])
    return ComplexF64.(A, B)
end

"""
SVD/eigen-free spectral maximum estimator via seeded Rayleigh-quotient power iteration (`mul!` only).
"""
function ozaki2_power_spectral_max(A::CuMatrix{Float64}; n_iter::Int = 100)
    M, N = size(A)
    @assert M == N
    norm(A) == 0.0 && return 0.0
    Random.seed!(4321)
    v = CuVector{Float64}(randn(N))
    nv = norm(v)
    nv > 0.0 && (v ./= nv)
    w = CUDA.zeros(Float64, N)
    lam = 0.0
    for _ in 1:n_iter
        mul!(w, A, v)
        nw = norm(w)
        nw == 0.0 && return 0.0
        lam = abs(real(dot(v, w)))
        w ./= nw
        copyto!(v, w)
    end
    mul!(w, A, v)
    return max(lam, norm(w))
end

"""
100% SVD/eigen-free spectral cutoff projector `P_oz = 1/2 (I + sign(N / sigma_max - norm_cut * I))`
on GB10 GPU using Ozaki-II CRT `gb10_gemm!` Halley matrix-sign iteration (with pure-GEMM
Newton-Schulz inverse of well-conditioned `I + 3 S^2`, spectrum in `[1, 4]`), followed by
native FP64 Halley + McWeeny purification `3 P^2 - 2 P^3`.
"""
function ozaki2_spectral_cutoff_projector(N_gpu::CuMatrix{Float64};
                                          norm_cut::Float64 = 0.05,
                                          num_moduli::Int = 16,
                                          min_dim::Int = 256,
                                          max_halley::Int = 22)
    N = size(N_gpu, 1)
    @assert size(N_gpu, 2) == N
    lam_max = ozaki2_power_spectral_max(N_gpu; n_iter = 100)
    @assert lam_max > 0.0 "Zero spectral norm in ozaki2_spectral_cutoff_projector"

    Id = CuMatrix{Float64}(Matrix{Float64}(I, N, N))
    N_s = N_gpu ./ lam_max
    # Shift by norm_cut and scale slightly (< 1) so all eigenvalues lie strictly in (-1, 1)
    A = N_s .- norm_cut .* Id
    S = 0.99 .* 0.5 .* (A .+ transpose(A))

    S2 = CUDA.zeros(Float64, N, N)
    B = CUDA.zeros(Float64, N, N)
    X = CUDA.zeros(Float64, N, N)
    BX = CUDA.zeros(Float64, N, N)
    R = CUDA.zeros(Float64, N, N)
    X_next = CUDA.zeros(Float64, N, N)
    Num = CUDA.zeros(Float64, N, N)
    S_next = CUDA.zeros(Float64, N, N)
    T_num = CUDA.zeros(Float64, N, N)

    halley_iters = 0
    for k in 1:max_halley
        halley_iters = k
        gb10_gemm!(S2, S, S; use_crt = true, num_moduli = num_moduli, min_dim = min_dim)
        B .= Id .+ 3.0 .* S2
        # SPD matrix B has eigenvalues in [1, 4]: X_0 = 0.4 * I gives rho(I - X_0 B) <= 0.6
        X .= 0.4 .* Id
        for _ in 1:8
            gb10_gemm!(BX, B, X; use_crt = true, num_moduli = num_moduli, min_dim = min_dim)
            R .= 2.0 .* Id .- BX
            gb10_gemm!(X_next, X, R; use_crt = true, num_moduli = num_moduli, min_dim = min_dim)
            X .= 0.5 .* (X_next .+ transpose(X_next))
        end
        T_num .= 3.0 .* Id .+ S2
        gb10_gemm!(Num, S, T_num; use_crt = true, num_moduli = num_moduli, min_dim = min_dim)
        gb10_gemm!(S_next, Num, X; use_crt = true, num_moduli = num_moduli, min_dim = min_dim)
        S_next .= 0.5 .* (S_next .+ transpose(S_next))
        diff = norm(S_next .- S) / max(norm(S_next), 1.0)
        copyto!(S, S_next)
        diff <= 1e-14 && break
    end

    # Three native FP64 Halley polish steps + McWeeny purification 3 P^2 - 2 P^3
    for _ in 1:3
        mul!(S2, S, S)
        B .= Id .+ 3.0 .* S2
        X .= 0.4 .* Id
        for _ in 1:8
            mul!(BX, B, X)
            R .= 2.0 .* Id .- BX
            mul!(X_next, X, R)
            X .= 0.5 .* (X_next .+ transpose(X_next))
        end
        T_num .= 3.0 .* Id .+ S2
        mul!(Num, S, T_num)
        mul!(S_next, Num, X)
        S .= 0.5 .* (S_next .+ transpose(S_next))
    end

    P_oz = 0.5 .* (Id .+ S)
    P_oz .= 0.5 .* (P_oz .+ transpose(P_oz))
    P2 = CUDA.zeros(Float64, N, N)
    P3 = CUDA.zeros(Float64, N, N)
    for _ in 1:3
        mul!(P2, P_oz, P_oz)
        mul!(P3, P2, P_oz)
        P_oz .= 3.0 .* P2 .- 2.0 .* P3
        P_oz .= 0.5 .* (P_oz .+ transpose(P_oz))
    end
    return (; P_oz, lam_max, halley_iters)
end

"""
P_oz-projected FP64 coupled Newton-Schulz polish on GPU (`mul!` only, never using `P_ref`):
  W <- P_oz W P_oz,   W <- 0.5 * W * (3 P_oz - W N_phys W),  symmetrized.
"""
function project_polish_invsqrt(W_gpu::CuMatrix{Float64}, N_phys_gpu::CuMatrix{Float64},
                                P_oz_gpu::CuMatrix{Float64}; polish_iters::Int = 3)
    N = size(W_gpu, 1)
    tmp = CUDA.zeros(Float64, N, N)
    W = CUDA.zeros(Float64, N, N)
    mul!(tmp, P_oz_gpu, W_gpu)
    mul!(W, tmp, P_oz_gpu)
    W .= 0.5 .* (W .+ transpose(W))

    WN = CUDA.zeros(Float64, N, N)
    WNW = CUDA.zeros(Float64, N, N)
    T = CUDA.zeros(Float64, N, N)
    W_next = CUDA.zeros(Float64, N, N)
    for _ in 1:polish_iters
        mul!(WN, W, N_phys_gpu)
        mul!(WNW, WN, W)
        T .= 0.5 .* (3.0 .* P_oz_gpu .- WNW)
        mul!(W_next, W, T)
        mul!(tmp, P_oz_gpu, W_next)
        mul!(W, tmp, P_oz_gpu)
        W .= 0.5 .* (W .+ transpose(W))
    end
    return W
end

function solve_spin_ozaki2_hill_wheeler(J::Int, N_raw::Matrix{ComplexF64}, H_raw::Matrix{ComplexF64};
                                         norm_cut::Float64 = 0.05)
    n_c = size(N_raw, 1)
    Ns = 0.5 .* (N_raw .+ N_raw')
    Hs = 0.5 .* (H_raw .+ H_raw')
    herm_N_err = norm(N_raw .- N_raw') / max(norm(N_raw), 1e-30)
    herm_H_err = norm(H_raw .- H_raw') / max(norm(H_raw), 1e-30)

    # Doubled-real embedding of full raw norm matrix (ZERO eigen pre-truncation!)
    N_dr_raw = complex_to_doubled_real(Ns)
    N_dr_raw = 0.5 .* (N_dr_raw .+ transpose(N_dr_raw))
    n_dr = size(N_dr_raw, 1)
    @assert n_dr >= 256 "Expected n_dr >= 256 to trigger Ozaki-II CRT, got $n_dr"
    N_dr_raw_gpu = CuMatrix{Float64}(N_dr_raw)

    # 100% SVD/eigen-free spectral cutoff projector P_oz onto eigenvalues > norm_cut * lam_max
    proj = ozaki2_spectral_cutoff_projector(N_dr_raw_gpu; norm_cut = norm_cut, num_moduli = 16, min_dim = 256)
    P_oz_gpu = proj.P_oz
    lam_max_oz = proj.lam_max

    # Truncated collective norm operator N_phys = P_oz * N_dr_raw * P_oz (pure GPU GEMM, no eigen!)
    PN_gpu = CUDA.zeros(Float64, n_dr, n_dr)
    N_phys_gpu = CUDA.zeros(Float64, n_dr, n_dr)
    gb10_gemm!(PN_gpu, P_oz_gpu, N_dr_raw_gpu; use_crt = true, num_moduli = 16, min_dim = 256)
    gb10_gemm!(N_phys_gpu, PN_gpu, P_oz_gpu; use_crt = true, num_moduli = 16, min_dim = 256)
    N_phys_gpu .= 0.5 .* (N_phys_gpu .+ transpose(N_phys_gpu))
    N_phys_cpu = Array(N_phys_gpu)
    P_oz_cpu = Array(P_oz_gpu)

    # Call M3's gb10_singular_invsqrt without passing P_ref (strictly blind to eigen oracle!)
    res_oz = gb10_singular_invsqrt(N_phys_gpu; use_crt = true, num_moduli = 16, min_dim = 256,
                                   tol = 1e-15, max_iter = 80, polish_iters = 8)
    @assert res_oz.converged "gb10_singular_invsqrt failed to converge at I=$J+"

    # P_oz-projected FP64 coupled polish (using ONLY P_oz_gpu, never P_ref)
    W_pol_gpu = project_polish_invsqrt(res_oz.W, N_phys_gpu, P_oz_gpu; polish_iters = 3)
    W_dr_cpu = Array(W_pol_gpu)
    W_raw_cpu = Array(res_oz.W)

    # --- Independent post-hoc eigen verification oracle (NEVER fed into N_phys, W, H_w, or eigenvectors) ---
    F_raw_chk = eigen(Symmetric(N_dr_raw))
    lam_min_raw = minimum(F_raw_chk.values)
    lam_max_raw = maximum(F_raw_chk.values)
    @assert lam_min_raw >= -1e-8 "Raw AMP norm matrix N^($J) has negative eigenvalue: $lam_min_raw"

    P_ref_raw = independent_spectral_projector(N_dr_raw ./ max(lam_max_oz, 1e-30); norm_cut = norm_cut)
    p_oz_vs_ref = norm(P_oz_cpu .- P_ref_raw)
    p_oz_vs_ref_rel = p_oz_vs_ref / max(norm(P_ref_raw), 1.0)
    p_oz_vs_ref_op2 = opnorm(P_oz_cpu .- P_ref_raw, 2)
    p_oz_idem = norm(P_oz_cpu * P_oz_cpu .- P_oz_cpu)
    @assert p_oz_vs_ref <= 5e-14 && p_oz_vs_ref_rel <= 1e-14 && p_oz_vs_ref_op2 <= 1e-14 && p_oz_idem <= 5e-15 "SVD-free P_oz mismatch: frob=$p_oz_vs_ref, rel=$p_oz_vs_ref_rel, op2=$p_oz_vs_ref_op2, idem=$p_oz_idem"

    P_ref = independent_spectral_projector(N_phys_cpu; norm_cut = 1e-12)
    p_ref_idem = norm(P_ref * P_ref .- P_ref)
    p_ref_idem_rel = p_ref_idem / max(norm(P_ref), 1.0)
    p_ref_rec = norm(P_ref * N_phys_cpu .- N_phys_cpu) / max(norm(N_phys_cpu), 1e-30)
    @assert p_ref_idem <= 5e-15 && p_ref_idem_rel <= 1e-15 "||P_ref^2 - P_ref||_F = $p_ref_idem (rel=$p_ref_idem_rel)"
    @assert p_ref_rec <= 1e-14 "||P_ref N - N||_F / ||N||_F = $p_ref_rec > 1e-14"

    # Exact `eigen` W_ex baseline for IEEE 754 FP64 GEMM floor comparison
    F_dr = eigen(Symmetric(N_phys_cpu))
    keep_dr = F_dr.values .> 1e-12 * max(1.0, maximum(F_dr.values))
    rank_dr = count(keep_dr)
    @assert rank_dr >= 4 "Need >= 2 complex collective states (rank_dr >= 4) at I=$J+, got $rank_dr"
    U_dr = F_dr.vectors[:, keep_dr]
    W_ex = 0.5 .* (U_dr * Diagonal(1.0 ./ sqrt.(F_dr.values[keep_dr])) * U_dr' .+
                   transpose(U_dr * Diagonal(1.0 ./ sqrt.(F_dr.values[keep_dr])) * U_dr'))
    ex_frob_err = norm(Array(CuMatrix{Float64}(W_ex) * N_phys_gpu * CuMatrix{Float64}(W_ex)) .- P_ref)

    P_raw_oz = Array(res_oz.P)
    raw_ref_err = norm(P_raw_oz .- P_ref)
    P_pol_mat = Array(W_pol_gpu * N_phys_gpu * W_pol_gpu)
    ref_err = norm(P_pol_mat .- P_ref)
    ref_rel_err = ref_err / max(norm(P_ref), 1.0)
    opnorm_err = opnorm(P_pol_mat .- P_ref, 2)
    proj_idem_pol = norm(P_pol_mat * P_pol_mat .- P_pol_mat) / max(norm(P_pol_mat), 1.0)
    range_rec_pol = norm(P_pol_mat * N_phys_cpu .- N_phys_cpu) / max(norm(N_phys_cpu), 1e-30)

    # Verify ker(N_phys) annihilation invariance for P_oz-projected W (scale-invariant relative to ||W||_2)
    ker_dr = .!keep_dr
    V_ker = F_dr.vectors[:, ker_dr]
    w_norm2 = max(opnorm(W_dr_cpu, 2), 1.0)
    ker_annih_err = isempty(V_ker) ? 0.0 : maximum(norm(W_dr_cpu * V_ker[:, c]) for c in 1:size(V_ker, 2))
    ker_annih_rel = ker_annih_err / w_norm2
    ker_proj_err  = isempty(V_ker) ? 0.0 : maximum(norm(P_ref * (W_dr_cpu * V_ker[:, c])) for c in 1:size(V_ker, 2))
    ker_proj_rel  = ker_proj_err / w_norm2

    @assert ref_err <= 5e-14 "||W N W - P_ref||_F = $ref_err > 5e-14 at I=$J+"
    @assert ref_rel_err <= 1e-14 "rel ||W N W - P_ref||_F = $ref_rel_err > 1e-14 at I=$J+"
    @assert ker_annih_rel <= 1e-14 && ker_proj_rel <= 1e-14 && ker_annih_err <= 1e-13 "ker(N) annihilation failed: ||W v_ker|| = $ker_annih_err (rel=$ker_annih_rel), ||P_ref W v_ker|| = $ker_proj_err (rel=$ker_proj_rel)"

    # Diagonalize whitened Hamiltonian H_tilde = W H W using P_oz ONLY (no P_ref!)
    W_c = doubled_real_to_complex(W_dr_cpu)
    W_c = 0.5 .* (W_c .+ W_c')
    P_c = doubled_real_to_complex(P_oz_cpu)
    P_c = 0.5 .* (P_c .+ P_c')
    N_phys_c = doubled_real_to_complex(N_phys_cpu)
    N_phys_c = 0.5 .* (N_phys_c .+ N_phys_c')

    H_w = 0.5 .* (W_c' * Hs * W_c .+ (W_c' * Hs * W_c)')
    H_w_proj = 0.5 .* (P_c * H_w * P_c .+ (P_c * H_w * P_c)')
    shift = 5.0 * max(1.0, opnorm(H_w_proj, 2))
    H_shifted = Hermitian(H_w_proj .+ shift .* (Matrix{ComplexF64}(I, n_c, n_c) .- P_c))
    G_eig = eigen(H_shifted)

    phys_idx = findall(j -> real(G_eig.vectors[:, j]' * P_c * G_eig.vectors[:, j]) > 0.5, 1:n_c)
    sort!(phys_idx; by = j -> real(G_eig.values[j]))

    evals = Float64[]
    g_vecs = zeros(ComplexF64, n_c, length(phys_idx))
    max_hw_res = 0.0
    for (col_i, j) in enumerate(phys_idx)
        y = P_c * G_eig.vectors[:, j]
        y ./= norm(y)
        g = W_c * y
        nrm_g = real(g' * N_phys_c * g)
        g ./= sqrt(max(nrm_g, 1e-18))
        g_vecs[:, col_i] .= g
        E_val = real(g' * Hs * g)
        push!(evals, E_val)
        res_v = Hs * g .- E_val .* (N_phys_c * g)
        max_hw_res = max(max_hw_res, norm(W_c * res_v) / max(norm(Hs * g), 1e-30))
    end
    @assert max_hw_res < 1e-11 "Hill-Wheeler whitened residual too large: $max_hw_res"

    return (; J, n_c, n_dr, rank_c = rank_dr ÷ 2, rank_dr,
              herm_N_err, herm_H_err, lam_min_raw, lam_max_raw, lam_max_oz,
              halley_iters = proj.halley_iters, p_oz_vs_ref,
              iters = res_oz.iters, raw_ref_err, ref_err, ref_rel_err,
              opnorm_err, ex_frob_err, p_ref_idem, p_ref_rec, ker_annih_err,
              proj_idem = proj_idem_pol, range_rec = range_rec_pol,
              evals, g_vecs, max_hw_res)
end

# ============================================================================
# 8. Main Stage 3 Runner
# ============================================================================

function run_pr134_stage3_suite()
    t0 = time()
    mkpath(dirname(PR134_TAC_REPORT_PATH))
    io = IOBuffer()
    function logln(s::String = "")
        println(s)
        println(io, s)
    end

    logln("=== 134Pr (Z=59, N=75) Stage 3: 3D TAC + Robledo Pfaffian + Ozaki-II 3D AMP+GCM (I = 12^+..16^+) ===")
    logln("GPU: $(CUDA.name(CUDA.device()))")

    # Warm up CUDA + Ozaki-II 16-modulus CRT
    Aw = CUDA.randn(Float64, 256, 256)
    Cw = CUDA.zeros(Float64, 256, 256)
    gb10_gemm!(Cw, Aw, Aw; use_crt = true, num_moduli = 16, min_dim = 256)
    CUDA.synchronize()

    # --- Stage 1 Microscopic Inputs ---
    p = derive_microscopic_pr134_params()
    vops = build_0h112_valence_ops(p)
    cal = calibrate_pr134_tac_system(p, vops)
    core = build_triaxial_core_space(p; Rmax = 16)

    logln(@sprintf("\n[Stage 1 Inputs] beta=%.4f, gamma=%.2f deg, kappa=%.4f MeV, Q0=%.1f e fm^2",
                   p.beta_micro, p.gamma_micro, p.kappa_micro, p.Q0_micro))
    logln(@sprintf("  Pairing: Delta_p=%.4f MeV (G_p=%.4f MeV), Delta_n=%.4f MeV (G_n=%.4f MeV), g_np=%.4f MeV",
                   p.sol_core.delta_p, cal.G_p, p.sol_core.delta_n, cal.G_n, p.g_np_micro))
    logln(@sprintf("  Hydrodynamic Inertia: J=(%.3f, %.3f, %.3f) hbar^2/MeV, g_p=%.3f, g_n=%.3f, g_R=%.4f",
                   p.J_hydro[1], p.J_hydro[2], p.J_hydro[3], p.g_p_schmidt, p.g_n_schmidt, p.g_R_core))

    # Zero-rotation HFB vs generalized Wick pairing consistency check (negative attractive pairing energy)
    tac0 = solve_tac_point((0.0, 0.0, 0.0), p, vops, cal)
    cp0 = extract_bloch_messiah_canonical(tac0.Rp)
    cn0 = extract_bloch_messiah_canonical(tac0.Rn)
    kp0 = robledo_pfaffian_kernel(cp0, cp0, cp0.D_act; need_wick = true)
    kn0 = robledo_pfaffian_kernel(cn0, cn0, cn0.D_act; need_wick = true)
    ep_wick_pair0 = -cal.G_p * real((0.5 * tr_prod(vops.P_pair, kp0.kap_ab_star)) * (0.5 * tr_prod(conj.(vops.P_pair), kp0.kap_ba))) -
                     cal.G_n * real((0.5 * tr_prod(vops.P_pair, kn0.kap_ab_star)) * (0.5 * tr_prod(conj.(vops.P_pair), kn0.kap_ba)))
    @assert tac0.E_pair < 0.0 && abs(tac0.E_pair - ep_wick_pair0) < 1e-3 "HFB E_pair sign/norm mismatch: E_pair=$(tac0.E_pair) vs Wick=$(ep_wick_pair0)"
    logln(@sprintf("  [Pairing Check omega=0] HFB E_pair = %.6f MeV (< 0!) vs Wick(-G <P^dag><P>) = %.6f MeV (diff = %.2e)",
                   tac0.E_pair, ep_wick_pair0, abs(tac0.E_pair - ep_wick_pair0)))

    # --- Stage 3A: 3D TAC Sweep for I = 12^+ .. 16^+ ---
    logln("\n[Stage 3A] Self-Consistent 3D TAC Cranking (Planar phi=0 vs Chiral Aplanar phi!=0 & Mirror -phi):")
    logln(@sprintf("%-4s | %-6s | %-12s | %-9s | %-9s | %-18s | %-10s | %-9s | %-9s",
                   "Spin", "omega", "(th, ph)", "Er_planar", "Er_3D", "<J1, J2, J3>", "|J|/tgt", "chi_TAC", "ang_err"))
    logln("-"^110)

    spins = [12, 13, 14, 15, 16]
    tac_by_spin = NamedTuple[]
    guess = (NaN, 50.0, 43.0)
    for I_s in spins
        sc = solve_sc_tac_for_spin(I_s, p, vops, cal; init_guess = guess)
        guess = (sc.w_mag * 1.07, sc.th, sc.ph)
        push!(tac_by_spin, sc)

        # Verify planar (<J2> = 0), chiral (<J1>,<J2>,<J3> != 0, E'_3D < E'_planar), and mirror symmetry
        @assert sc.planar.E_pair < 0.0 && sc.chiral.E_pair < 0.0 && sc.mirror.E_pair < 0.0
        @assert abs(sc.planar.J_tot[2]) < 1e-11 "Planar phi=0 must have <J2>=0, got $(sc.planar.J_tot[2])"
        @assert sc.chiral.E_routh < sc.planar.E_routh - 0.5 "Expected chiral onset E'_3D < E'_planar"
        @assert all(abs.(sc.chiral.J_tot) .> 4.0) "Expected all 3 components non-zero: $(sc.chiral.J_tot)"
        @assert abs(sc.chiral.E_tot - sc.mirror.E_tot) < 1e-10 "Mirror E_tot mismatch"
        @assert abs(sc.chiral.J_tot[2] + sc.mirror.J_tot[2]) < 1e-10 "Mirror J2 flip mismatch"
        @assert abs(sc.chiral.chi_tac + sc.mirror.chi_tac) < 1e-10 "Mirror chi_TAC flip mismatch"
        @assert sc.ang_err < 1e-2 "Self-consistency <J> || omega error too large: $(sc.ang_err)"

        logln(@sprintf("%2d+  | %6.3f | (%4.1f,%5.1f) | %9.4f | %9.4f | (%5.2f,%5.2f,%5.2f) | %5.2f/%4.2f | %9.2f | %.2e",
                       I_s, sc.w_mag, sc.th, sc.ph, sc.planar.E_routh, sc.chiral.E_routh,
                       sc.chiral.J_tot[1], sc.chiral.J_tot[2], sc.chiral.J_tot[3],
                       norm(sc.chiral.J_tot), sc.I_tgt, sc.chiral.chi_tac, sc.ang_err))
    end

    # Generator coordinate states across planar-to-chiral path & mirror partners (M_st = 6 -> dim_dr >= 300)
    gcm_states = [
        tac_by_spin[1].chiral, # 12+ (+phi)
        tac_by_spin[1].mirror, # 12+ (-phi)
        tac_by_spin[4].chiral, # 15+ (+phi)
        tac_by_spin[4].mirror, # 15+ (-phi)
        tac_by_spin[1].planar, # 12+ planar barrier (phi=0)
        tac_by_spin[4].planar, # 15+ planar barrier (phi=0)
    ]

    # --- Stage 3B: Robledo Pfaffian & Kato-Bruhat Horizon Verification ---
    run_robledo_pfaffian_verifications(vops, gcm_states, logln)

    # --- Stage 3C: 3D AMP+GCM Kernels & Ozaki-II Whitening (I = 12^+ .. 16^+) ---
    t_ker = time()
    ker = compute_pr134_3d_amp_gcm_kernels(gcm_states, p, vops, cal, core; J_list = spins, nA = 46, nB = 26, nG = 46)
    logln(@sprintf("\n[Stage 3C] 3D AMP+GCM Kernels Built (M_st=%d, Euler=46x26x46) in %.2f s", ker.Mst, time() - t_ker))

    # Well-conditioned rank-2 AMP block check (8x8 real symmetric from N^(12), cond=1.25) using Ozaki-II CRT (`use_crt=true, min_dim=1`)
    F12_blk = eigen(Symmetric(0.5 .* (real.(ker.Nmat[12][1:8, 1:8]) .+ transpose(real.(ker.Nmat[12][1:8, 1:8])))))
    U_blk = F12_blk.vectors[:, (end - 1):end]
    N_blk_r = 0.5 .* (U_blk * Diagonal([1.0, 0.8]) * transpose(U_blk) .+ transpose(U_blk * Diagonal([1.0, 0.8]) * transpose(U_blk)))
    P_blk_ref = independent_spectral_projector(N_blk_r; norm_cut = 1e-12)
    res_blk = gb10_singular_invsqrt(CuMatrix{Float64}(N_blk_r); use_crt = true, num_moduli = 16, min_dim = 1,
                                    tol = 1e-15, polish_iters = 8, P_ref = CuMatrix{Float64}(P_blk_ref))
    @assert res_blk.ref_rel_err <= 1e-15 "Rank-2 AMP block rel ||WNW - P_ref||_F = $(res_blk.ref_rel_err) > 1e-15"
    @assert res_blk.ref_err <= 1e-15 "Rank-2 AMP block ||WNW - P_ref||_F = $(res_blk.ref_err) > 1e-15"
    logln(@sprintf("  Rank-2 AMP Block Check (8x8 CRT, cond=1.25): ||W N W - P_ref||_F = %.3e (<= 1e-15) | rel = %.3e (<= 1e-15)",
                   res_blk.ref_err, res_blk.ref_rel_err))

    logln("\n[Stage 3D] GB10 Ozaki-II CRT (num_moduli=16, SVD-free P_oz Halley + P_oz-polished W) Whitening & Spectrum:")
    logln(@sprintf("%-4s | %-7s | %-5s | %-5s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s",
                   "Spin", "N_dr", "Rank", "Hl/NS", "||Poz-Pr||", "Raw||WNW||", "||WNW-Pr||", "RelErr", "||WNW-Pr||2", "ExactEigen", "||Pref2-Pr||", "||W v_ker||", "HW_Res"))
    logln("-"^145)

    hw_sols = Dict{Int, Any}()
    for I_s in spins
        sol = solve_spin_ozaki2_hill_wheeler(I_s, ker.Nmat[I_s], ker.Hmat[I_s]; norm_cut = 0.05)
        hw_sols[I_s] = sol
        logln(@sprintf("%2d+  | %3dx%3d | %5d | %2d/%2d | %10.3e | %10.3e | %10.3e | %10.3e | %10.3e | %10.3e | %10.3e | %10.3e | %10.3e",
                       I_s, sol.n_dr, sol.n_dr, sol.rank_dr, sol.halley_iters, sol.iters,
                       sol.p_oz_vs_ref, sol.raw_ref_err, sol.ref_err, sol.ref_rel_err, sol.opnorm_err, sol.ex_frob_err,
                       sol.p_ref_idem, sol.ker_annih_err, sol.max_hw_res))
    end

    # --- Chiral Doublet Energies & Electromagnetic B(M1)/B(E2) Transitions ---
    logln("\n[Stage 3E] 3D AMP+GCM Chiral Doublet Energies & B(M1)/B(E2) Transitions (via compute_BEL):")
    logln(@sprintf("%-4s | %-10s | %-10s | %-9s | %-9s | %-9s | %-10s | %-10s | %-10s",
                   "Spin", "E1 (MeV)", "E2 (MeV)", "dE (keV)", "BM1_1", "BM1_2", "BE2_1(eb)", "BE2_2(eb)", "BM1/BE2_1"))
    logln("-"^102)

    E_ref_12 = hw_sols[12].evals[1]
    for (idx, I_s) in enumerate(spins)
        s = hw_sols[I_s]
        E1 = s.evals[1] - E_ref_12
        E2 = s.evals[2] - E_ref_12
        dE_keV = (E2 - E1) * 1000.0

        bm1_1 = NaN; bm1_2 = NaN; be2_1 = NaN; be2_2 = NaN; ratio_1 = NaN
        if idx >= 2
            sm1 = hw_sols[spins[idx - 1]]
            bm1_1 = (3.0 / (4.0 * pi)) * compute_BEL(1, I_s, s.g_vecs[:, 1], I_s - 1, sm1.g_vecs[:, 1], ker.M1int[I_s], ker.Mst).B_down
            bm1_2 = (3.0 / (4.0 * pi)) * compute_BEL(1, I_s, s.g_vecs[:, 2], I_s - 1, sm1.g_vecs[:, 2], ker.M1int[I_s], ker.Mst).B_down
        end
        if idx >= 3
            sm2 = hw_sols[spins[idx - 2]]
            # B(E2) in e^2 b^2 = 1e-4 * e^2 fm^4 for conventional B(M1)/B(E2) [mu_N^2 / (e b)^2]
            be2_1_efm4 = compute_BEL(2, I_s, s.g_vecs[:, 1], I_s - 2, sm2.g_vecs[:, 1], ker.Q2int[I_s], ker.Mst).B_down
            be2_2_efm4 = compute_BEL(2, I_s, s.g_vecs[:, 2], I_s - 2, sm2.g_vecs[:, 2], ker.Q2int[I_s], ker.Mst).B_down
            be2_1 = 1.0e-4 * be2_1_efm4
            be2_2 = 1.0e-4 * be2_2_efm4
            ratio_1 = bm1_1 / max(be2_1, 1e-12)
            @assert bm1_1 > 0.0 && bm1_2 > 0.0 && be2_1 > 0.0 && be2_2 > 0.0
        end

        fmt(x) = isnan(x) ? "   ---   " : @sprintf("%9.3f", x)
        logln(@sprintf("%2d+  | %10.4f | %10.4f | %9.1f | %s | %s | %10s | %10s | %10s",
                       I_s, E1, E2, dE_keV, fmt(bm1_1), fmt(bm1_2),
                       isnan(be2_1) ? "    ---   " : @sprintf("%10.4f", be2_1),
                       isnan(be2_2) ? "    ---   " : @sprintf("%10.4f", be2_2),
                       isnan(ratio_1) ? "    ---   " : @sprintf("%10.2f", ratio_1)))
    end

    logln(@sprintf("\nRuntime: %.2f s", time() - t0))
    logln("ALL_134PR_3D_TAC_AMP_GCM_CHECKS_PASSED")
    write(PR134_TAC_REPORT_PATH, String(take!(io)))
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_pr134_stage3_suite()
end
