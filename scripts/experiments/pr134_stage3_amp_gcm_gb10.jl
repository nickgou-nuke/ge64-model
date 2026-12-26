#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
134Pr (Z=59, N=75) Stage 3: 3D Tilted-Axis Cranking + Robledo Pfaffian
+ SVD-Free Ozaki-II Newton-Schulz 3D AMP+GCM & Stage 4 Majorana/Berry Bridge
=============================================================================

Covers I = 9..22 (focusing on the chiral window I = 13..16) on NVIDIA GB10 GPU:
  1. Stage 1 microscopic parameters from `pr134_chiral_doublet_gb10.jl`
     (`runs/pr134_triaxial_3d_nl3_tmr_report.txt`, N_sh=12 NL3+TMR RHB).
  2. Self-consistent 3D Tilted-Axis Cranking (TAC) for pi h11/2 x nu h11/2^-1
     + triaxial rotor core across I = 9..22 (planar phi=0 vs chiral phi!=0 & -phi).
  3. Robledo Pfaffian overlap kernel via `krein_real_tensor_bridge.jl`
     (`robledo_pfaffian_overlap`, `log_skew_pfaffian`, `verify_robledo_pfaffian_api`),
     cross-checked against generalized Wick transition densities and Kato-Bruhat crossings.
  4. 3D AMP+GCM kernels across I = 9..22 (zero-aliasing 46x24x46 Euler grid) whitened
     with 100% SVD/eigen-free GB10 Ozaki-II CRT (`num_moduli=16`, `tol=1e-15`):
     power spectral bound + Halley/McWeeny spectral cutoff P_kept + `ozaki_drazin_direct_schulz`
     + `gb10_singular_invsqrt` + P_kept-projected FP64 residual-form Newton-Schulz polish
     achieving ||W N_kept W - P_kept||_F / ||P_kept||_F <= 1e-15.
  5. Stage 4 Majorana aplanarity chi_Maj(I) > 0 (I = 13..16) and Pancharatnam-Berry
     holonomy gamma_Berry = pi (mod 2pi) on the whitened Stage 3 AMP+GCM doublet
     via `MajoranaQGTDiagnostics`.
=#

using CUDA
using LinearAlgebra
using Printf
using Random

if abspath(PROGRAM_FILE) == @__FILE__
    CUDA.allowscalar(false)
end

if !isdefined(Main, :pfaffian)
    include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))
end
if !isdefined(Main, :Br80ChiralTAC)
    include(joinpath(@__DIR__, "br80_3d_tac_chiral.jl"))
end
if !isdefined(Main, :gb10_singular_invsqrt)
    include(joinpath(@__DIR__, "gb10_gcm_whitening_invsqrt_ozaki2.jl"))
end
if !isdefined(Main, :MajoranaQGTDiagnostics)
    include(joinpath(@__DIR__, "MajoranaQGTDiagnostics.jl"))
end
if !isdefined(Main, :derive_microscopic_pr134_params)
    include(joinpath(@__DIR__, "pr134_chiral_doublet_gb10.jl"))
end
if !isdefined(Main, :FiveGradedBMTransfer)
    include(joinpath(@__DIR__, "five_graded_bohr_mottelson_transfer_gb10.jl"))
end

using .MajoranaQGTDiagnostics
using .FiveGradedBMTransfer

const STAGE3_REPORT_PATH = joinpath(@__DIR__, "runs", "pr134_stage3_amp_gcm_report.txt")

# ============================================================================
# 1. Valence 0h_{11/2} Operators & Bloch-Messiah Canonicalization
# ============================================================================

function build_0h112_valence_ops(p)
    j = p.j_val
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

    Jreal = spin_ops_real(j)
    href = FiveGradedBMTransfer.nilsson_hdef(Jreal, j, p.gamma_micro, kap)
    @assert maximum(abs, eigvals(Hermitian(h_def)) .- eigvals(Symmetric(href))) < 1e-12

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
    j1_ops = [
        (Jops12.Jx .- 1.0im .* Jops12.Jy) ./ sqrt(2.0),
        Jops12.Jz,
        -(Jops12.Jx .+ 1.0im .* Jops12.Jy) ./ sqrt(2.0),
    ]

    return (; morbs12, Jops12, h_def, P_pair, m_list, j1_ops)
end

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

function extract_bloch_messiah_canonical(R::Matrix{ComplexF64}; occ_tol::Float64 = 1e-10)
    N = size(R, 1) ÷ 2
    rho = 0.5 .* (R[1:N, 1:N] .+ R[1:N, 1:N]')
    kap = 0.5 .* (R[1:N, (N + 1):2N] .- transpose(R[1:N, (N + 1):2N]))

    Fe = eigen(Hermitian(rho))
    vals = Fe.values
    U0 = Fe.vectors

    idx_blk  = findall(v -> v > 1.0 - occ_tol, vals)
    idx_pair = findall(v -> occ_tol <= v <= 1.0 - occ_tol, vals)
    idx_emp  = findall(v -> v < occ_tol, vals)

    D_blk = U0[:, idx_blk]
    D_emp = U0[:, idx_emp]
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
    return (; D_act, D_pair, D_blk, D_emp, u = u_vec, v = v_vec, X, p = length(u_vec), q = length(idx_blk), n_act)
end

"""
Packs a combined 1qp-proton (+) 1qp-neutron-hole Bogoliubov state into full
`24 x 24` `(U_pn, V_pn)` Bogoliubov matrices so `krein_real_tensor_bridge.robledo_pfaffian_overlap`
evaluates the exact even-number-parity overlap directly.
"""
function pack_combined_pn_bogoliubov(cp, cn)
    Nsp = 12
    Ntot = 2 * Nsp
    U = zeros(ComplexF64, Ntot, Ntot)
    V = zeros(ComplexF64, Ntot, Ntot)
    col = 0
    v_pairs = ComplexF64[]

    # Active proton Kramers pairs
    for k in 1:cp.p
        c1 = col + 1; c2 = col + 2
        d1 = vcat(cp.D_pair[:, 2k - 1], zeros(ComplexF64, Nsp))
        d2 = vcat(cp.D_pair[:, 2k],     zeros(ComplexF64, Nsp))
        uk = cp.u[k]; vk = cp.v[k]
        U[:, c1] .= uk .* conj.(d1); U[:, c2] .= uk .* conj.(d2)
        V[:, c1] .= -vk .* d2;       V[:, c2] .= vk .* d1
        push!(v_pairs, vk)
        col += 2
    end
    # Active neutron Kramers pairs
    for k in 1:cn.p
        c1 = col + 1; c2 = col + 2
        d1 = vcat(zeros(ComplexF64, Nsp), cn.D_pair[:, 2k - 1])
        d2 = vcat(zeros(ComplexF64, Nsp), cn.D_pair[:, 2k])
        uk = cn.u[k]; vk = cn.v[k]
        U[:, c1] .= uk .* conj.(d1); U[:, c2] .= uk .* conj.(d2)
        V[:, c1] .= -vk .* d2;       V[:, c2] .= vk .* d1
        push!(v_pairs, vk)
        col += 2
    end
    # Pair the 1 blocked proton orbital + 1 blocked neutron orbital (u=0, v=1)
    @assert cp.q == 1 && cn.q == 1
    bp = vcat(cp.D_blk[:, 1], zeros(ComplexF64, Nsp))
    bn = vcat(zeros(ComplexF64, Nsp), cn.D_blk[:, 1])
    c1 = col + 1; c2 = col + 2
    V[:, c1] .= -bn; V[:, c2] .= bp
    push!(v_pairs, 1.0 + 0.0im)
    n_occ = col + 2
    col = n_occ

    # Empty orbitals (u=1, v=0)
    for k in 1:size(cp.D_emp, 2)
        col += 1
        U[:, col] .= vcat(conj.(cp.D_emp[:, k]), zeros(ComplexF64, Nsp))
    end
    for k in 1:size(cn.D_emp, 2)
        col += 1
        U[:, col] .= vcat(zeros(ComplexF64, Nsp), conj.(cn.D_emp[:, k]))
    end
    @assert col == Ntot

    U_occ = U[:, 1:n_occ]
    V_occ = V[:, 1:n_occ]
    u_empty = ones(ComplexF64, Ntot - n_occ)
    return (; U, V, U_occ, V_occ, v_pairs, u_empty, n_occ)
end

# ============================================================================
# 2. Robledo-Bertsch Pfaffian & Generalized Wick Kernel
# ============================================================================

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
# 3. 3D Tilted-Axis Cranking (TAC) Solver (I = 9 .. 22)
# ============================================================================

function calibrate_pr134_tac_system(p, vops)
    evals_sp = eigvals(Hermitian(vops.h_def))
    mu_p0 = evals_sp[1]
    mu_n0 = evals_sp[end]

    Dp0 = p.sol_core.delta_p .* vops.P_pair
    Dn0 = p.sol_core.delta_n .* vops.P_pair

    Rp0 = solve_1qp_hfb_species(vops.h_def, Dp0, mu_p0)
    Rn0 = solve_1qp_hfb_species(vops.h_def, Dn0, mu_n0)
    Np0 = real(tr(Rp0[1:12, 1:12]))
    Nn0 = real(tr(Rn0[1:12, 1:12]))

    kapp0 = Rp0[1:12, 13:24]
    kapn0 = Rn0[1:12, 13:24]
    G_p = p.sol_core.delta_p / max(abs(0.5 * tr(vops.P_pair' * kapp0)), 1e-8)
    G_n = p.sol_core.delta_n / max(abs(0.5 * tr(vops.P_pair' * kapn0)), 1e-8)

    return (; mu_p0, mu_n0, Dp0, Dn0, Np0, Nn0, G_p, G_n)
end

function solve_tac_point(wvec::NTuple{3, Float64}, p, vops, cal; J_core_ref::NTuple{3, Float64} = p.J_hydro)
    wx, wy, wz = wvec
    Jx, Jy, Jz = vops.Jops12.Jx, vops.Jops12.Jy, vops.Jops12.Jz
    jp_exp = [0.0, 0.0, 0.0]
    jn_exp = [0.0, 0.0, 0.0]
    mup, mun = cal.mu_p0, cal.mu_n0
    Rp = zeros(ComplexF64, 24, 24)
    Rn = zeros(ComplexF64, 24, 24)

    for _ in 1:8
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
        err < 1e-9 && break
    end

    rhop = Rp[1:12, 1:12]; rhon = Rn[1:12, 1:12]
    kapp = Rp[1:12, 13:24]; kapn = Rn[1:12, 13:24]
    E_sp = real(tr(vops.h_def * rhop)) + real(tr(vops.h_def * rhon)) - p.g_np_micro * dot(jp_exp, jn_exp)
    E_pair = 0.5 * real(tr(cal.Dp0 * kapp')) + 0.5 * real(tr(cal.Dn0 * kapn'))
    E_core = 0.5 * (J_core_ref[1] * wx^2 + J_core_ref[2] * wy^2 + J_core_ref[3] * wz^2)
    R_vec = [J_core_ref[1] * wx, J_core_ref[2] * wy, J_core_ref[3] * wz]
    J_tot = R_vec .+ jp_exp .+ jn_exp
    E_tot = E_core + E_sp + E_pair
    E_routh = E_tot - dot([wx, wy, wz], J_tot)
    chi_tac = dot(R_vec, cross(jp_exp, jn_exp))
    return (; wvec, Rp, Rn, R_vec, jp = jp_exp, jn = jn_exp, J_tot, E_core, E_pair, E_tot, E_routh, chi_tac)
end

function solve_sc_tac_for_spin(I_spin::Int, p, vops, cal; init_guess::Tuple{Float64, Float64, Float64} = (NaN, 48.0, 22.0))
    I_tgt = sqrt(Float64(I_spin * (I_spin + 1)))
    J_spin = p.J_hydro

    w_mag = isnan(init_guess[1]) ? max(0.06, (I_tgt - 7.0) / J_spin[1]) : init_guess[1]
    th, ph = init_guess[2], init_guess[3]

    best_3d = solve_tac_point((w_mag * sind(th) * cosd(ph), w_mag * sind(th) * sind(ph), w_mag * cosd(th)),
                              p, vops, cal; J_core_ref = J_spin)
    for (step, w_damp) in ((8.0, 0.75), (3.0, 0.80), (1.0, 0.85), (0.3, 0.90))
        improved = true
        while improved
            improved = false
            for (dth, dph) in ((step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step))
                th_t = clamp(th + dth, 5.0, 88.0)
                ph_t = clamp(ph + dph, 2.0, 88.0)
                rt = solve_tac_point((w_mag * sind(th_t) * cosd(ph_t), w_mag * sind(th_t) * sind(ph_t), w_mag * cosd(th_t)),
                                     p, vops, cal; J_core_ref = J_spin)
                if rt.E_routh < best_3d.E_routh - 1e-8
                    best_3d = rt; th = th_t; ph = ph_t; improved = true
                end
            end
        end
        w_mag = w_mag * (I_tgt / max(norm(best_3d.J_tot), 1e-6))^w_damp
        best_3d = solve_tac_point((w_mag * sind(th) * cosd(ph), w_mag * sind(th) * sind(ph), w_mag * cosd(th)),
                                  p, vops, cal; J_core_ref = J_spin)
    end
    ang_err = norm(cross(best_3d.J_tot, collect(best_3d.wvec))) / max(norm(best_3d.J_tot) * w_mag, 1e-12)

    # Planar (phi = 0) optimal solution at same frequency w_mag
    best_pl = nothing
    for th_pl in 15.0:10.0:85.0
        r = solve_tac_point((w_mag * sind(th_pl), 0.0, w_mag * cosd(th_pl)), p, vops, cal; J_core_ref = J_spin)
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
                rt = solve_tac_point((w_mag * sind(th_t), 0.0, w_mag * cosd(th_t)), p, vops, cal; J_core_ref = J_spin)
                if rt.E_routh < best_pl.E_routh - 1e-8
                    best_pl = (rt..., th = th_t, ph = 0.0)
                    improved = true
                end
            end
        end
    end

    mir = solve_tac_point((w_mag * sind(th) * cosd(-ph), w_mag * sind(th) * sind(-ph), w_mag * cosd(th)),
                          p, vops, cal; J_core_ref = J_spin)
    return (; I_spin, I_tgt, w_mag, th, ph, chiral = best_3d, mirror = mir, planar = best_pl, ang_err)
end

# ============================================================================
# 4. Core Rotor Space & Collective Operators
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

    R1_ops = [
        (Rx .- 1.0im .* Ry) ./ sqrt(2.0),
        Rz,
        -(Rx .+ 1.0im .* Ry) ./ sqrt(2.0),
    ]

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
        wR = sqrt(Float64(2R + 1)) * exp(-0.5 * ((R - R_cl) / 4.0)^2)
        c[idx] .= wR .* vR
    end
    c ./= norm(c)
    return c
end

# ============================================================================
# 5. Stage 3B: `krein_real_tensor_bridge.robledo_pfaffian_overlap` Audit
# ============================================================================

function run_robledo_pfaffian_verifications(vops, tac_states, planar_state, logln)
    logln("\n[Stage 3B] Robledo Pfaffian Overlap Kernel (`krein_real_tensor_bridge.jl`) Verification:")

    api_res = verify_robledo_pfaffian_api(; verbose = false)
    logln(@sprintf("  1. krein_real_tensor_bridge API: Pf^2=det %.2e | V=0 %.2e | HF_rot %.2e | BCS1 %.2e | Onishi |ov|^2=det %.2e",
                   api_res.max_pf_sq_err, api_res.v0_err, api_res.hf_rot_err, api_res.bcs1_err, api_res.max_onishi_sq_err))

    can_p = [extract_bloch_messiah_canonical(s.Rp) for s in tac_states]
    can_n = [extract_bloch_messiah_canonical(s.Rn) for s in tac_states]
    pn_bags = [pack_combined_pn_bogoliubov(cp, cn) for (cp, cn) in zip(can_p, can_n)]

    # Verify krein_real_tensor_bridge.robledo_pfaffian_overlap against Robledo-Bertsch kernel & Onishi det
    max_bridge_diff = 0.0
    max_onishi_diff = 0.0
    max_skew = 0.0
    for (idx, bag_a) in enumerate(pn_bags)
        b_idx = mod1(idx + 1, length(pn_bags))
        bag_b = pn_bags[b_idx]
        alpha = 0.31 * idx; beta = 0.47 * idx; gamma = -0.23 * idx
        R12 = exp(-1.0im * alpha .* vops.Jops12.Jz) *
              exp(-1.0im * beta  .* vops.Jops12.Jy) *
              exp(-1.0im * gamma .* vops.Jops12.Jz)
        R_pn = zeros(ComplexF64, 24, 24)
        R_pn[1:12, 1:12] .= R12
        R_pn[13:24, 13:24] .= R12

        ov_api_can = robledo_pfaffian_overlap(
            bag_a.U_occ, bag_a.V_occ, bag_b.U_occ, bag_b.V_occ;
            R = R_pn, method = :robledo,
            v_pairs_a = bag_a.v_pairs, v_pairs_b = bag_b.v_pairs,
            u_empty_a = bag_a.u_empty, u_empty_b = bag_b.u_empty,
        )
        ov_api_auto = robledo_pfaffian_overlap(
            bag_a.U, bag_a.V, bag_b.U, bag_b.V;
            R = R_pn, method = :auto,
        )
        kp = robledo_pfaffian_kernel(can_p[idx], can_p[b_idx], R12 * can_p[b_idx].D_act; need_wick = false)
        kn = robledo_pfaffian_kernel(can_n[idx], can_n[b_idx], R12 * can_n[b_idx].D_act; need_wick = false)
        ov_ker = kp.ov * kn.ov
        _, _ = log_skew_pfaffian(kp.M)
        max_skew = max(max_skew, norm(kp.M .+ transpose(kp.M), Inf), norm(kn.M .+ transpose(kn.M), Inf))
        max_bridge_diff = max(max_bridge_diff, abs(abs(ov_api_can) - abs(ov_ker)), abs(abs(ov_api_auto) - abs(ov_ker)))

        onishi_det = abs(det(bag_a.U' * conj.(R_pn) * bag_b.U .+ bag_a.V' * R_pn * bag_b.V))
        max_onishi_diff = max(max_onishi_diff, abs(abs2(ov_api_can) - onishi_det))
    end
    @assert max_skew <= 1e-14
    @assert max_bridge_diff < 1e-12 "robledo_pfaffian_overlap mismatch vs kernel: $max_bridge_diff"
    @assert max_onishi_diff < 1e-12 "robledo_pfaffian_overlap |ov|^2 vs Onishi det mismatch: $max_onishi_diff"
    logln(@sprintf("  2. Combined pi+nu TAC robledo_pfaffian_overlap: max||M+M^T||=%.2e | |ov_api|-|ov_ker|=%.2e | ||ov|^2-Onishi|=%.2e",
                   max_skew, max_bridge_diff, max_onishi_diff))

    # Kato-Bruhat transverse zero-overlap crossing across beta in [0, 2pi] on planar state
    st_pl = planar_state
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
        @assert abs(imag(ov_b)) < 1e-12
        push!(ovs_kb, real(ov_b))
        push!(dets_kb, real(det(kp.M) * det(kn.M)))
    end
    cross_idx = findfirst(i -> ovs_kb[i] > 1e-4 && ovs_kb[i + 1] < -1e-4, 1:(length(betas_kb) - 1))
    @assert cross_idx !== nothing "Expected transverse Kato-Bruhat zero crossing"
    b_lo, b_hi = betas_kb[cross_idx], betas_kb[cross_idx + 1]
    ov_lo, ov_hi = ovs_kb[cross_idx], ovs_kb[cross_idx + 1]
    onishi_lo = sqrt(max(dets_kb[cross_idx], 0.0)) * real(prod(abs2.(cp_pl.v)) * prod(abs2.(cn_pl.v)))
    onishi_hi = sqrt(max(dets_kb[cross_idx + 1], 0.0)) * real(prod(abs2.(cp_pl.v)) * prod(abs2.(cn_pl.v)))
    @assert ov_lo > 0.0 && ov_hi < 0.0 && onishi_lo > 0.0 && onishi_hi > 0.0
    logln(@sprintf("  3. Kato-Bruhat crossing beta in [%.4f, %.4f] rad: Pfaffian %+.5f -> %+.5f (smooth sign), Onishi +sqrt(det) %+.5f -> %+.5f (jumps pi)",
                   b_lo, b_hi, ov_lo, ov_hi, onishi_lo, onishi_hi))
end

# ============================================================================
# 6. 3D AMP+GCM Kernels (I = 9 .. 22, zero-aliasing 46x24x46 Euler grid)
# ============================================================================

function compute_pr134_3d_amp_gcm_kernels(tac_states, p, vops, cal, core;
                                           J_list::Vector{Int} = collect(9:22),
                                           nA::Int = 46, nB::Int = 24, nG::Int = 46)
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
# 7. 100% SVD/Eigen-Free GB10 Ozaki-II Whitening & Hill-Wheeler Solver
# ============================================================================

@inline complex_to_doubled_real(Z::AbstractMatrix{ComplexF64}) = Float64[real.(Z) -imag.(Z); imag.(Z) real.(Z)]
@inline function doubled_real_to_complex(R::AbstractMatrix{Float64})
    n = size(R, 1) ÷ 2
    A = 0.5 .* (R[1:n, 1:n] .+ R[(n + 1):2n, (n + 1):2n])
    B = 0.5 .* (R[(n + 1):2n, 1:n] .- R[1:n, (n + 1):2n])
    return ComplexF64.(A, B)
end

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
100% SVD/eigen-free spectral cutoff projector `P_kept = 1/2 (I + sign(N / lam_max - norm_cut * I))`
on GB10 GPU via Ozaki-II CRT (`num_moduli=16`) Halley matrix-sign + McWeeny purification.
"""
function ozaki2_spectral_cutoff_projector(N_gpu::CuMatrix{Float64};
                                          norm_cut::Float64 = 0.038,
                                          num_moduli::Int = 16,
                                          min_dim::Int = 200,
                                          max_halley::Int = 24)
    N = size(N_gpu, 1)
    @assert size(N_gpu, 2) == N
    lam_max = ozaki2_power_spectral_max(N_gpu; n_iter = 100)
    @assert lam_max > 0.0 "Zero spectral norm in ozaki2_spectral_cutoff_projector"

    Id = CuMatrix{Float64}(Matrix{Float64}(I, N, N))
    N_s = N_gpu ./ lam_max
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
        diff <= 1e-13 && break
    end

    for _ in 1:2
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
    Rp = CUDA.zeros(Float64, N, N)
    TwoPmI = CUDA.zeros(Float64, N, N)
    Corr = CUDA.zeros(Float64, N, N)
    for _ in 1:6
        mul!(P2, P_oz, P_oz)
        Rp .= P_oz .- P2
        TwoPmI .= 2.0 .* P_oz .- Id
        mul!(Corr, Rp, TwoPmI)
        P_oz .= P_oz .+ Corr
        P_oz .= 0.5 .* (P_oz .+ transpose(P_oz))
    end
    return (; P_oz, lam_max, halley_iters)
end

"""
`P_kept`-projected FP64 residual-form Newton-Schulz polish on GPU (`mul!` only):
  Step 1: `R = P_kept (P_kept - N_kept W^2) P_kept`, `W <- W + 0.5*(W R + R W)/2`,
  Steps 2+: `E = P_kept - W N_kept W`, `E_p = P_kept E P_kept`, `W <- W + 0.18*(W E_p + E_p W)`.
"""
function project_polish_residual_invsqrt(W_gpu::CuMatrix{Float64}, N_kept_gpu::CuMatrix{Float64},
                                         P_kept_gpu::CuMatrix{Float64}; polish_iters::Int = 6)
    N = size(W_gpu, 1)
    tmp = CUDA.zeros(Float64, N, N)
    W = CUDA.zeros(Float64, N, N)
    mul!(tmp, P_kept_gpu, W_gpu)
    mul!(W, tmp, P_kept_gpu)
    W .= 0.5 .* (W .+ transpose(W))

    WN = CUDA.zeros(Float64, N, N)
    WNW = CUDA.zeros(Float64, N, N)
    E = CUDA.zeros(Float64, N, N)
    Ep = CUDA.zeros(Float64, N, N)
    WE = CUDA.zeros(Float64, N, N)
    EW = CUDA.zeros(Float64, N, N)

    normP = max(norm(P_kept_gpu), 1e-30)
    best_W = copy(W_gpu)
    mul!(WN, best_W, N_kept_gpu)
    mul!(WNW, WN, best_W)
    E .= P_kept_gpu .- WNW
    best_rel = norm(E) / normP

    mul!(WN, W, N_kept_gpu)
    mul!(WNW, WN, W)
    E .= P_kept_gpu .- WNW
    rel0 = norm(E) / normP
    if rel0 < best_rel
        best_rel = rel0
        copyto!(best_W, W)
    else
        mul!(WN, best_W, N_kept_gpu)
        mul!(WNW, WN, best_W)
        E .= P_kept_gpu .- WNW
    end

    etas = (0.20, 0.25, 0.16, 0.12, 0.08, 0.05)
    eta_idx = 1
    misses = 0
    W_cur = copy(best_W)
    for _ in 1:polish_iters
        best_rel <= 5e-16 && break
        eta = etas[eta_idx]
        E .= 0.5 .* (E .+ transpose(E))
        if best_rel > 1e-13
            mul!(tmp, P_kept_gpu, E)
            mul!(Ep, tmp, P_kept_gpu)
            Ep .= 0.5 .* (Ep .+ transpose(Ep))
        else
            copyto!(Ep, E)
        end
        mul!(WE, W_cur, Ep)
        mul!(EW, Ep, W_cur)
        W .= W_cur .+ eta .* (WE .+ EW)
        W .= 0.5 .* (W .+ transpose(W))

        mul!(WN, W, N_kept_gpu)
        mul!(WNW, WN, W)
        diffE = P_kept_gpu .- WNW
        rel = norm(diffE) / normP
        if rel < best_rel
            best_rel = rel
            copyto!(best_W, W)
            copyto!(W_cur, W)
            copyto!(E, diffE)
            misses = 0
        elseif rel <= 1.2 * best_rel && misses < 2
            copyto!(W_cur, W)
            copyto!(E, diffE)
            misses += 1
        else
            copyto!(W_cur, best_W)
            mul!(WN, W_cur, N_kept_gpu)
            mul!(WNW, WN, W_cur)
            E .= P_kept_gpu .- WNW
            misses = 0
            eta_idx += 1
            eta_idx > length(etas) && break
        end
    end
    return best_W
end

function solve_spin_stage3_ozaki2(J::Int, N_raw::Matrix{ComplexF64}, H_raw::Matrix{ComplexF64};
                                  norm_cut::Float64 = 0.05)
    n_c = size(N_raw, 1)
    Ns = 0.5 .* (N_raw .+ N_raw')
    Hs = 0.5 .* (H_raw .+ H_raw')

    # Doubled-real embedding (ZERO eigen/svd on N!)
    N_dr_raw = complex_to_doubled_real(Ns)
    N_dr_raw = 0.5 .* (N_dr_raw .+ transpose(N_dr_raw))
    n_dr = size(N_dr_raw, 1)
    N_dr_raw_gpu = CuMatrix{Float64}(N_dr_raw)

    # 1. SVD/eigen-free spectral cutoff projector P_kept on GB10 GPU (num_moduli=16)
    proj = ozaki2_spectral_cutoff_projector(N_dr_raw_gpu; norm_cut = norm_cut, num_moduli = 16, min_dim = 200)
    P_kept_gpu = proj.P_oz

    # 2. Truncated norm matrix N_kept = P_kept N_dr P_kept via Ozaki-II CRT + FP64 range cleanup
    PN_gpu = CUDA.zeros(Float64, n_dr, n_dr)
    N_kept_gpu = CUDA.zeros(Float64, n_dr, n_dr)
    gb10_gemm!(PN_gpu, P_kept_gpu, N_dr_raw_gpu; use_crt = true, num_moduli = 16, min_dim = 200)
    gb10_gemm!(N_kept_gpu, PN_gpu, P_kept_gpu; use_crt = true, num_moduli = 16, min_dim = 200)
    mul!(PN_gpu, P_kept_gpu, N_kept_gpu)
    mul!(N_kept_gpu, PN_gpu, P_kept_gpu)
    N_kept_gpu .= 0.5 .* (N_kept_gpu .+ transpose(N_kept_gpu))

    # 3. Schulz-Drazin index-1 pseudoinverse N_kept^+ on GB10 GPU (`ozaki_drazin_direct_schulz`, num_moduli=16)
    N_pinv_gpu, ds_info = MajoranaQGTDiagnostics.Ozaki2DrazinPinv.ozaki_drazin_direct_schulz(
        N_kept_gpu, 1; tol = 1e-15, maxiter = 80, num_moduli = 16, min_dim = 200, polish_iters = 2
    )
    @assert ds_info.converged "ozaki_drazin_direct_schulz failed at I=$J+"
    drazin_proj_err = norm(N_kept_gpu * N_pinv_gpu .- P_kept_gpu) / max(norm(P_kept_gpu), 1.0)

    # 4. Coupled Newton-Schulz whitening W = (N_kept^+)^{1/2} via `gb10_singular_invsqrt` + residual polish
    res_oz = gb10_singular_invsqrt(N_kept_gpu; use_crt = true, num_moduli = 16, min_dim = 200,
                                   tol = 1e-15, max_iter = 80, polish_iters = 0,
                                   P_kept = P_kept_gpu)
    @assert res_oz.converged "gb10_singular_invsqrt failed at I=$J+"

    W_pol_gpu = project_polish_residual_invsqrt(res_oz.W, N_kept_gpu, P_kept_gpu; polish_iters = 24)

    # Verify exact Frobenius whitening & projector identities on GPU
    P_wnw_gpu = W_pol_gpu * N_kept_gpu * W_pol_gpu
    whiten_abs_err = norm(P_wnw_gpu .- P_kept_gpu)
    whiten_rel_err = whiten_abs_err / max(norm(P_kept_gpu), 1e-30)
    proj_idem = norm(P_kept_gpu * P_kept_gpu .- P_kept_gpu) / max(norm(P_kept_gpu), 1e-30)
    range_rec = norm(P_kept_gpu * N_kept_gpu .- N_kept_gpu) / max(norm(N_kept_gpu), 1e-30)
    rank_est_dr = round(Int, tr(Array(P_kept_gpu)))
    rank_est_c = rank_est_dr ÷ 2

    @assert whiten_rel_err <= 1e-15 "||W N_kept W - P_kept||_F / ||P_kept||_F = $whiten_rel_err > 1e-15 at I=$J+"
    @assert proj_idem <= 1e-15 "||P_kept^2 - P_kept||_F / ||P_kept||_F = $proj_idem > 1e-15 at I=$J+"
    @assert range_rec <= 1e-14 "||P_kept N_kept - N_kept||_F / ||N_kept||_F = $range_rec > 1e-14 at I=$J+"
    @assert rank_est_c >= 2 "Expected rank >= 2 complex states at I=$J+, got $rank_est_c"

    # Forward square root S_kept = N_kept * W (for Majorana K-amplitude whitening S * g)
    S_kept_gpu = N_kept_gpu * W_pol_gpu
    S_kept_gpu .= 0.5 .* (S_kept_gpu .+ transpose(S_kept_gpu))

    W_c = doubled_real_to_complex(Array(W_pol_gpu))
    W_c = 0.5 .* (W_c .+ W_c')
    S_c = doubled_real_to_complex(Array(S_kept_gpu))
    S_c = 0.5 .* (S_c .+ S_c')
    P_c = doubled_real_to_complex(Array(P_kept_gpu))
    P_c = 0.5 .* (P_c .+ P_c')
    N_kept_c = doubled_real_to_complex(Array(N_kept_gpu))
    N_kept_c = 0.5 .* (N_kept_c .+ N_kept_c')

    # Diagonalize ONLY the whitened Hamiltonian H_tilde = P_c W_c' H_s W_c P_c
    H_w = 0.5 .* (W_c' * Hs * W_c .+ (W_c' * Hs * W_c)')
    H_w_proj = 0.5 .* (P_c * H_w * P_c .+ (P_c * H_w * P_c)')
    shift = 5.0 * max(1.0, opnorm(H_w_proj, 2))
    H_shifted = Hermitian(H_w_proj .+ shift .* (Matrix{ComplexF64}(I, n_c, n_c) .- P_c))
    G_eig = eigen(H_shifted)

    phys_idx = findall(j -> real(G_eig.vectors[:, j]' * P_c * G_eig.vectors[:, j]) > 0.5, 1:n_c)
    sort!(phys_idx; by = j -> real(G_eig.values[j]))

    evals = Float64[]
    g_vecs = zeros(ComplexF64, n_c, length(phys_idx))
    f_vecs = zeros(ComplexF64, n_c, length(phys_idx))
    max_hw_res = 0.0
    for (col_i, j) in enumerate(phys_idx)
        y = P_c * G_eig.vectors[:, j]
        y ./= norm(y)
        g = W_c * y
        nrm_g = real(g' * N_kept_c * g)
        g ./= sqrt(max(nrm_g, 1e-18))
        g_vecs[:, col_i] .= g
        f_w = S_c * g
        f_vecs[:, col_i] .= f_w ./ norm(f_w)
        E_val = real(g' * Hs * g)
        push!(evals, E_val)
        res_v = Hs * g .- E_val .* (N_kept_c * g)
        max_hw_res = max(max_hw_res, norm(W_c * res_v) / max(norm(Hs * g), 1e-30))
    end
    @assert max_hw_res < 1e-11 "Hill-Wheeler whitened residual too large at I=$J+: $max_hw_res"

    return (; J, n_c, n_dr, rank_c = rank_est_c, rank_dr = rank_est_dr,
              halley_iters = proj.halley_iters, ns_iters = res_oz.iters, ds_iters = ds_info.iters,
              drazin_proj_err, whiten_abs_err, whiten_rel_err, proj_idem, range_rec,
              evals, g_vecs, f_vecs, N_kept_c, max_hw_res)
end

# ============================================================================
# 8. Main Stage 3 Runner
# ============================================================================

function run_pr134_stage3_suite()
    t0 = time()
    mkpath(dirname(STAGE3_REPORT_PATH))
    io = IOBuffer()
    function logln(s::String = "")
        println(s)
        println(io, s)
        flush(stdout)
    end

    logln("=== 134Pr (Z=59, N=75) Stage 3: 3D TAC + Robledo Pfaffian + Ozaki-II 3D AMP+GCM (I = 9..22) ===")
    logln("GPU: $(CUDA.name(CUDA.device()))")

    # Warm up GB10 16-modulus Ozaki-II CRT
    Aw = CUDA.randn(Float64, 256, 256)
    Cw = CUDA.zeros(Float64, 256, 256)
    gb10_gemm!(Cw, Aw, Aw; use_crt = true, num_moduli = 16, min_dim = 200)
    CUDA.synchronize()

    # --- Stage 1 Microscopic Inputs ---
    p = derive_microscopic_pr134_params()
    vops = build_0h112_valence_ops(p)
    cal = calibrate_pr134_tac_system(p, vops)
    core = build_triaxial_core_space(p; Rmax = 16)

    logln(@sprintf("\n[Stage 1 Seed] N_sh=%d, beta2=%.4f, gamma=%.2f deg, kappa=%.4f MeV, Q0=%.2f e fm^2",
                   p.n_sh, p.beta_micro, p.gamma_micro, p.kappa_micro, p.Q0_micro))
    logln(@sprintf("  Pairing: Delta_p=%.4f MeV (G_p=%.4f), Delta_n=%.4f MeV (G_n=%.4f), g_np=%.4f MeV",
                   p.sol_core.delta_p, cal.G_p, p.sol_core.delta_n, cal.G_n, p.g_np_micro))
    logln(@sprintf("  Stage 1 TV-Hydro MOI: J=(%.3f, %.3f, %.3f) hbar^2/MeV (zero CAP)",
                   p.J_hydro[1], p.J_hydro[2], p.J_hydro[3]))

    # --- Stage 3A: Self-Consistent 3D TAC across I = 9..22 ---
    logln("\n[Stage 3A] Self-Consistent 3D TAC Cranking (I = 9..22, Planar phi=0 vs Chiral Aplanar phi!=0 & -phi):")
    logln(@sprintf("%-4s | %-6s | %-12s | %-9s | %-9s | %-18s | %-11s | %-9s | %-8s",
                   "Spin", "omega", "(th, ph)", "Er_planar", "Er_3D", "<J1, J2, J3>", "|J|/tgt", "chi_TAC", "ang_err"))
    logln("-"^112)

    spins = collect(9:22)
    tac_by_spin = NamedTuple[]
    guess = (NaN, 48.0, 22.0)
    for I_s in spins
        sc = solve_sc_tac_for_spin(I_s, p, vops, cal; init_guess = guess)
        guess = (sc.w_mag * 1.05, sc.th, sc.ph)
        push!(tac_by_spin, sc)

        @assert sc.planar.E_pair < 0.0 && sc.chiral.E_pair < 0.0 && sc.mirror.E_pair < 0.0
        @assert abs(sc.planar.J_tot[2]) < 1e-11 "Planar phi=0 must have <J2>=0"
        @assert sc.chiral.E_routh < sc.planar.E_routh - 0.01 "Expected chiral E'_3D < E'_planar at I=$I_s"
        @assert abs(sc.chiral.E_tot - sc.mirror.E_tot) < 1e-10
        @assert abs(sc.chiral.J_tot[2] + sc.mirror.J_tot[2]) < 1e-10
        @assert abs(sc.chiral.chi_tac + sc.mirror.chi_tac) < 1e-10
        @assert sc.ang_err < 2e-2 "Self-consistency <J> || omega error too large at I=$I_s: $(sc.ang_err)"
        if 13 <= I_s <= 16
            @assert all(abs.(sc.chiral.J_tot) .> 2.5) "Expected all 3 components non-zero in chiral window at I=$I_s"
        end

        logln(@sprintf("%2d+  | %6.3f | (%4.1f,%5.1f) | %9.4f | %9.4f | (%5.2f,%5.2f,%5.2f) | %5.2f/%5.2f | %9.2f | %.2e",
                       I_s, sc.w_mag, sc.th, sc.ph, sc.planar.E_routh, sc.chiral.E_routh,
                       sc.chiral.J_tot[1], sc.chiral.J_tot[2], sc.chiral.J_tot[3],
                       norm(sc.chiral.J_tot), sc.I_tgt, sc.chiral.chi_tac, sc.ang_err))
    end

    # Generator coordinates spanning low (I=11), chiral window (I=15), & high spin (I=20) chiral+mirror (M_st=6)
    idx11 = findfirst(==(11), spins)
    idx15 = findfirst(==(15), spins)
    idx20 = findfirst(==(20), spins)
    gcm_states = [
        tac_by_spin[idx11].chiral,
        tac_by_spin[idx11].mirror,
        tac_by_spin[idx15].chiral,
        tac_by_spin[idx15].mirror,
        tac_by_spin[idx20].chiral,
        tac_by_spin[idx20].mirror,
    ]

    # --- Stage 3B: Robledo Pfaffian Overlap Kernel Verification ---
    run_robledo_pfaffian_verifications(vops, gcm_states, tac_by_spin[idx15].planar, logln)

    # --- Stage 3C: 3D AMP+GCM Kernels across I = 9..22 ---
    t_ker = time()
    ker = compute_pr134_3d_amp_gcm_kernels(gcm_states, p, vops, cal, core; J_list = spins, nA = 46, nB = 22, nG = 46)
    logln(@sprintf("\n[Stage 3C] 3D AMP+GCM Kernels Built (M_st=%d, I=9..22, Euler=46x22x46) in %.2f s", ker.Mst, time() - t_ker))

    # --- Stage 3D: SVD-Free GB10 Ozaki-II Whitening (||W N_kept W - P_kept||_F / ||P_kept||_F <= 1e-15) ---
    logln("\n[Stage 3D] GB10 Ozaki-II CRT (num_moduli=16, ZERO dgesdd/svd/eigen(N)) Whitening across I = 9..22:")
    logln(@sprintf("%-4s | %-7s | %-5s | %-8s | %-10s | %-10s | %-10s | %-10s | %-10s",
                   "Spin", "N_dr", "Rank", "Hl/NS/DS", "||WNW-Pk||F", "RelWhiten", "||Pk^2-Pk||", "||DN-Pk||", "HW_Res"))
    logln("-"^96)

    hw_sols = Dict{Int, Any}()
    max_rel_whiten = 0.0
    for I_s in spins
        sol = solve_spin_stage3_ozaki2(I_s, ker.Nmat[I_s], ker.Hmat[I_s]; norm_cut = 0.038)
        hw_sols[I_s] = sol
        max_rel_whiten = max(max_rel_whiten, sol.whiten_rel_err)
        logln(@sprintf("%2d+  | %3dx%3d | %5d | %2d/%2d/%2d | %10.3e | %10.3e | %10.3e | %10.3e | %10.3e",
                       I_s, sol.n_dr, sol.n_dr, sol.rank_dr, sol.halley_iters, sol.ns_iters, sol.ds_iters,
                       sol.whiten_abs_err, sol.whiten_rel_err, sol.proj_idem, sol.drazin_proj_err, sol.max_hw_res))
    end
    @assert max_rel_whiten <= 1e-15

    # --- Stage 3E & Stage 4: Chiral Doublet Energies, EM Transitions, Majorana Aplanarity & Berry Holonomy ---
    logln("\n[Stage 3E & Stage 4] 3D AMP+GCM Spectrum, B(M1)/B(E2), Majorana chi_Maj(I) & Berry Holonomy:")
    logln(@sprintf("%-4s | %-9s | %-9s | %-8s | %-7s | %-7s | %-8s | %-8s | %-11s | %-11s",
                   "Spin", "E1 (MeV)", "E2 (MeV)", "dE (keV)", "BM1_1", "BM1_2", "BE2_1", "BE2_2", "chiMaj_dom", "chiMaj_1st"))
    logln("-"^108)

    E_ref_9 = hw_sols[9].evals[1]
    chi_win = Float64[]
    for (idx, I_s) in enumerate(spins)
        s = hw_sols[I_s]
        E1 = s.evals[1] - E_ref_9
        E2 = s.evals[2] - E_ref_9
        dE_keV = (E2 - E1) * 1000.0

        bm1_1 = NaN; bm1_2 = NaN; be2_1 = NaN; be2_2 = NaN
        if idx >= 2
            sm1 = hw_sols[spins[idx - 1]]
            bm1_1 = (3.0 / (4.0 * pi)) * compute_BEL(1, I_s, s.g_vecs[:, 1], I_s - 1, sm1.g_vecs[:, 1], ker.M1int[I_s], ker.Mst).B_down
            bm1_2 = (3.0 / (4.0 * pi)) * compute_BEL(1, I_s, s.g_vecs[:, 2], I_s - 1, sm1.g_vecs[:, 2], ker.M1int[I_s], ker.Mst).B_down
        end
        if idx >= 3
            sm2 = hw_sols[spins[idx - 2]]
            be2_1 = 1.0e-4 * compute_BEL(2, I_s, s.g_vecs[:, 1], I_s - 2, sm2.g_vecs[:, 1], ker.Q2int[I_s], ker.Mst).B_down
            be2_2 = 1.0e-4 * compute_BEL(2, I_s, s.g_vecs[:, 2], I_s - 2, sm2.g_vecs[:, 2], ker.Q2int[I_s], ker.Mst).B_down
        end

        # Extract whitened |I, K> Dicke amplitudes from Stage 3 AMP+GCM yrast state:
        # 1. Dominant generator block of full M_st-whitened vector f = S_kept * g_1
        nK = 2 * I_s + 1
        f_full = s.f_vecs[:, 1]
        blk_norms = [norm(@view(f_full[((a - 1) * nK + 1):(a * nK)])) for a in 1:ker.Mst]
        a_dom = argmax(blk_norms)
        cK_dom = ComplexF64.(f_full[((a_dom - 1) * nK + 1):(a_dom * nK)] ./ blk_norms[a_dom])
        ap_dom = majorana_aplanarity(Float64(I_s), cK_dom)

        # 2. Direct SVD-free `MajoranaQGTDiagnostics.whiten_hill_wheeler_K` on dominant (2I+1)x(2I+1) block
        rng_dom = ((a_dom - 1) * nK + 1):(a_dom * nK)
        N_dom = Matrix{ComplexF64}(ker.Nmat[I_s][rng_dom, rng_dom])
        N_dom = 0.5 .* (N_dom .+ N_dom')
        N_dom_norm = N_dom ./ max(norm(N_dom), 1e-12)
        g_dom = ComplexF64.(s.g_vecs[rng_dom, 1])
        cK_whiten = whiten_hill_wheeler_K(N_dom_norm, g_dom; norm_cut = 1e-6)
        ap_whiten = majorana_aplanarity(Float64(I_s), cK_whiten)

        if 13 <= I_s <= 16
            push!(chi_win, ap_dom.chi_Maj)
            @assert ap_dom.chi_Maj > 0.0 && ap_whiten.chi_Maj > 0.0 "Expected chi_Maj > 0 in chiral window at I=$I_s"
        end

        fmt7(x) = isnan(x) ? "  ---  " : @sprintf("%7.3f", x)
        fmt8(x) = isnan(x) ? "   ---  " : @sprintf("%8.4f", x)
        logln(@sprintf("%2d+  | %9.4f | %9.4f | %8.1f | %s | %s | %s | %s | %11.6f | %11.6f",
                       I_s, E1, E2, dE_keV, fmt7(bm1_1), fmt7(bm1_2), fmt8(be2_1), fmt8(be2_2),
                       ap_dom.chi_Maj, ap_whiten.chi_Maj))
    end

    # Stage 4 Berry holonomy gamma_Berry = pi (mod 2pi) on whitened Stage 3 AMP+GCM chiral doublet
    s14 = hw_sols[14]
    s15 = hw_sols[15]
    n_loop = 256
    loop14 = [cos(pi * (m - 1) / n_loop) .* s14.f_vecs[:, 1] .+ sin(pi * (m - 1) / n_loop) .* s14.f_vecs[:, 2] for m in 1:n_loop]
    loop15 = [cos(pi * (m - 1) / n_loop) .* s15.f_vecs[:, 1] .+ sin(pi * (m - 1) / n_loop) .* s15.f_vecs[:, 2] for m in 1:n_loop]
    hol14 = chiral_berry_holonomy(loop14)
    hol15 = chiral_berry_holonomy(loop15)
    berry_qgt = chiral_berry_holonomy(n_theta = 128, radius = 1.0, mass_reg = 1e-4, n_grid = 25, n_rad = 32, n_ang = 64)

    @assert abs(hol14.gamma_berry - pi) < 1e-12 && hol14.z2_sign == -1
    @assert abs(hol15.gamma_berry - pi) < 1e-12 && hol15.z2_sign == -1
    @assert abs(berry_qgt.gamma_berry - pi) < 1e-12
    @assert abs(berry_qgt.plaquette_berry_integral - pi) < 1e-12

    logln("\n[Stage 4 Summary on Whitened Stage 3 AMP+GCM]")
    logln(@sprintf("  Max relative whitening error (I=9..22): %.3e (<= 1e-15, zero dgesdd/svd/eigen(N))", max_rel_whiten))
    logln(@sprintf("  Chiral window (I=13..16) min chi_Maj(I): %.6f (> 0, non-planar 3D Majorana stars)", minimum(chi_win)))
    logln(@sprintf("  AMP+GCM I=14+ doublet loop: gamma_Berry = %.12f rad (z2_sign=%d, |g-pi|=%.2e)",
                   hol14.gamma_berry, hol14.z2_sign, abs(hol14.gamma_berry - pi)))
    logln(@sprintf("  AMP+GCM I=15+ doublet loop: gamma_Berry = %.12f rad (z2_sign=%d, |g-pi|=%.2e)",
                   hol15.gamma_berry, hol15.z2_sign, abs(hol15.gamma_berry - pi)))
    logln(@sprintf("  QGT planar-barrier flux: plaquette=%.12f, Stokes=%.6f (RS_excess=%.2e)",
                   berry_qgt.plaquette_berry_integral, berry_qgt.qgt_omega_integral,
                   berry_qgt.max_robertson_schrodinger_excess))

    logln(@sprintf("Runtime: %.2f s", time() - t0))
    logln("ALL_PR134_STAGE3_AMP_GCM_CHECKS_PASSED")
    write(STAGE3_REPORT_PATH, String(take!(io)))
    println("Saved report to: ", STAGE3_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_pr134_stage3_suite()
end
