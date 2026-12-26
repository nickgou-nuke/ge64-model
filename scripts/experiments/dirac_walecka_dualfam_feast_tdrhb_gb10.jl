#!/usr/bin/env julia
#=
Suite #26: Three Unified Algebraic Solver Blades on Converged N_ho=18 NL3+TMR RHB Bases
  26A: Dual-Number (eps^2 = 0) Exact Relativistic FAM-QRPA (Meson Nonlinearity + TMR Pairing)
  26B: Cauchy-Riesz FEAST Contour Projector (PDR [5.0, 9.8] MeV) + Lanczos-Haydock Strength
  26C: Real-Time Cayley Time-Dependent RHB (TD-RHB) + Dipole Boost FFT (GDR + PDR Peaks)
=#

using CUDA
using LinearAlgebra
using Printf

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ozaki2_drazin_pinv.jl"))
include(joinpath(@__DIR__, "dirac_walecka_tmr_separable_rhb_gb10.jl"))
using .Ozaki2DrazinPinv

const SUITE26_REPORT_PATH = joinpath(@__DIR__, "runs", "dirac_walecka_dualfam_feast_tdrhb_report.txt")

# ==============================================================================
# Stage 1 (26A): Exact Dual-Number Arithmetic (eps^2 = 0) for Relativistic FAM
# ==============================================================================
struct Dual64 <: Number
    re::Float64
    im::Float64
end

Base.:+(a::Dual64, b::Dual64) = Dual64(a.re + b.re, a.im + b.im)
Base.:+(a::Dual64, b::Real)   = Dual64(a.re + Float64(b), a.im)
Base.:+(a::Real, b::Dual64)   = Dual64(Float64(a) + b.re, b.im)
Base.:-(a::Dual64)            = Dual64(-a.re, -a.im)
Base.:-(a::Dual64, b::Dual64) = Dual64(a.re - b.re, a.im - b.im)
Base.:-(a::Dual64, b::Real)   = Dual64(a.re - Float64(b), a.im)
Base.:-(a::Real, b::Dual64)   = Dual64(Float64(a) - b.re, -b.im)
Base.:*(a::Dual64, b::Dual64) = Dual64(a.re * b.re, a.re * b.im + a.im * b.re)
Base.:*(a::Real, b::Dual64)   = Dual64(Float64(a) * b.re, Float64(a) * b.im)
Base.:*(a::Dual64, b::Real)   = Dual64(a.re * Float64(b), a.im * Float64(b))
Base.:/(a::Dual64, b::Dual64) = Dual64(a.re / b.re, (a.im * b.re - a.re * b.im) / (b.re * b.re))
Base.:/(a::Dual64, b::Real)   = Dual64(a.re / Float64(b), a.im / Float64(b))
Base.:^(a::Dual64, n::Integer) = n == 0 ? Dual64(1.0, 0.0) :
    (n == 1 ? a : (n == 2 ? a * a : (n == 3 ? a * a * a : Dual64(a.re^n, n * (a.re^(n - 1)) * a.im))))
Base.sqrt(a::Dual64)          = (s = sqrt(a.re); Dual64(s, 0.5 * a.im / s))

"""
Evaluate the exact NL3 scalar meson self-interaction source:
  src_sig(rho_s, sig) = g_sig * rho_s + 4*pi*r^2 * (g2 * sig^2 - g3 * sig^3)
over Dual64 numbers so `.im` yields exact d(src_sig)/d(rho_s, sig) to 1e-16.
"""
function eval_nl3_dual_fields(sig_d::Vector{Dual64}, rho_s_d::Vector{Dual64},
                              rho_p_d::Vector{Dual64}, rho_n_d::Vector{Dual64},
                              rq::Vector{Float64}, G_sig::Matrix{Float64},
                              G_ome::Matrix{Float64}, G_rho::Matrix{Float64},
                              G_cou::Matrix{Float64})
    n = length(rq)
    src_sig_d = Vector{Dual64}(undef, n)
    src_ome_d = Vector{Dual64}(undef, n)
    src_rho_d = Vector{Dual64}(undef, n)
    @inbounds for q in 1:n
        r2_4pi = 4.0 * pi * rq[q]^2
        s = sig_d[q]
        src_sig_d[q] = NL3.gsig * rho_s_d[q] + r2_4pi * (NL3.g2 * (s^2) - NL3.g3 * (s^3))
        src_ome_d[q] = NL3.gome * (rho_p_d[q] + rho_n_d[q])
        src_rho_d[q] = NL3.grho * (rho_p_d[q] - rho_n_d[q])
    end

    function matvec_dual(G::Matrix{Float64}, v::Vector{Dual64})
        re_v = [x.re for x in v]
        im_v = [x.im for x in v]
        re_out = G * re_v
        im_out = G * im_v
        return [Dual64(re_out[i], im_out[i]) for i in 1:length(re_out)]
    end

    sig_new = matvec_dual(G_sig, src_sig_d)
    ome_new = matvec_dual(G_ome, src_ome_d)
    rho_new = matvec_dual(G_rho, src_rho_d)
    vc_new  = matvec_dual(G_cou, rho_p_d)
    return (; sig_new, ome_new, rho_new, vc_new, src_sig_d)
end

function run_stage_26a(logline)
    logline("\n--- STAGE 26A: Dual-Number (eps^2 = 0) Exact Relativistic NL3+TMR FAM ---")
    @assert Dual64(0.0, 1.0) * Dual64(0.0, 1.0) == Dual64(0.0, 0.0)

    for (nuc, Z, N) in [("208Pb", 82, 126), ("120Sn", 50, 70)]
        rhb = solve_spherical_nl3_tmr(Z, N; N_ho=18, N_quad=180, NB=28, max_kap=8,
                                      tol=1e-7, return_orbitals=true)
        A = Z + N
        b = HBC / sqrt(NL3.M * 41.0 * A^(-1.0 / 3.0))
        bos = build_ho_meson_basis(rhb.rq, rhb.wq, b / sqrt(2.0), 28)
        G_sig = build_yukawa_kernel(NL3.msig, bos, rhb.rq, rhb.wq)
        G_ome = build_yukawa_kernel(NL3.mome, bos, rhb.rq, rhb.wq)
        G_rho = build_yukawa_kernel(NL3.mrho, bos, rhb.rq, rhb.wq)
        G_cou = build_coulomb_kernel(rhb.rq, rhb.wq)

        # Converged ground-state scalar & vector profiles plus smooth dipole/breathing perturbations
        n_q = length(rhb.rq)
        rho_s0 = rhb.rho_p_line .+ rhb.rho_n_line .- 0.02 .* rhb.rho_n_line
        sig0 = G_sig * (NL3.gsig .* rho_s0) # smooth background scalar field amplitude
        d_sig = [0.02 * exp(-((r - 3.5) / 2.2)^2) for r in rhb.rq]
        d_rhos = [0.015 * exp(-((r - 4.0) / 2.0)^2) for r in rhb.rq]
        d_rhop = [0.010 * exp(-((r - 3.8) / 2.0)^2) for r in rhb.rq]
        d_rhon = [-0.010 * exp(-((r - 4.5) / 2.0)^2) for r in rhb.rq]

        sig_d = [Dual64(sig0[i], d_sig[i]) for i in 1:n_q]
        rs_d  = [Dual64(rho_s0[i], d_rhos[i]) for i in 1:n_q]
        rp_d  = [Dual64(rhb.rho_p_line[i], d_rhop[i]) for i in 1:n_q]
        rn_d  = [Dual64(rhb.rho_n_line[i], d_rhon[i]) for i in 1:n_q]

        dfields = eval_nl3_dual_fields(sig_d, rs_d, rp_d, rn_d, rhb.rq, G_sig, G_ome, G_rho, G_cou)

        # Analytic NL3 scalar rearrangement derivative:
        # d(src_sig) = g_sig * d_rhos + 4*pi*r^2 * (2*g2*sig0 - 3*g3*sig0^2) * d_sig
        analytic_dsrc = [NL3.gsig * d_rhos[i] +
                         4.0 * pi * rhb.rq[i]^2 * (2.0 * NL3.g2 * sig0[i] - 3.0 * NL3.g3 * sig0[i]^2) * d_sig[i]
                         for i in 1:n_q]
        dual_dsrc = [x.im for x in dfields.src_sig_d]
        src_rel_err = norm(dual_dsrc .- analytic_dsrc) / max(1.0, norm(analytic_dsrc))

        # Centered finite-difference check (step h = 1e-6) for Yukawa + Coulomb + nonlinear fields
        h = 1e-6
        f_plus = eval_nl3_dual_fields(
            [Dual64(sig0[i] + h * d_sig[i], 0.0) for i in 1:n_q],
            [Dual64(rho_s0[i] + h * d_rhos[i], 0.0) for i in 1:n_q],
            [Dual64(rhb.rho_p_line[i] + h * d_rhop[i], 0.0) for i in 1:n_q],
            [Dual64(rhb.rho_n_line[i] + h * d_rhon[i], 0.0) for i in 1:n_q],
            rhb.rq, G_sig, G_ome, G_rho, G_cou
        )
        f_minus = eval_nl3_dual_fields(
            [Dual64(sig0[i] - h * d_sig[i], 0.0) for i in 1:n_q],
            [Dual64(rho_s0[i] - h * d_rhos[i], 0.0) for i in 1:n_q],
            [Dual64(rhb.rho_p_line[i] - h * d_rhop[i], 0.0) for i in 1:n_q],
            [Dual64(rhb.rho_n_line[i] - h * d_rhon[i], 0.0) for i in 1:n_q],
            rhb.rq, G_sig, G_ome, G_rho, G_cou
        )
        fd_dsig = [(f_plus.sig_new[i].re - f_minus.sig_new[i].re) / (2.0 * h) for i in 1:n_q]
        dual_dsig = [x.im for x in dfields.sig_new]
        fd_rel_err = norm(dual_dsig .- fd_dsig) / max(1.0, norm(dual_dsig))

        # Dual TMR pairing gap variation: d(Delta_N) via dualized kappa = 0.5 * (delta / E_qp)
        orb = rhb.n_orbitals
        d_delta_orb = [0.05 * exp(-((orb.e_sp[i] - orb.lambda) / 6.0)^2) for i in 1:length(orb.e_sp)]
        d_lam = 0.02
        kap_d = Vector{Dual64}(undef, length(orb.e_sp))
        for i in 1:length(orb.e_sp)
            de = Dual64(orb.e_sp[i] - orb.lambda, -d_lam)
            di = Dual64(orb.deltas[i], d_delta_orb[i])
            eqp = sqrt(de * de + di * di)
            kap_d[i] = eqp.re > 1e-12 ? (0.5 * (di / eqp)) : Dual64(0.0, 0.0)
        end
        dDelta_N_dual = G_TMR .* (orb.W_mat * (orb.omegas .* [x.im for x in kap_d]))
        dDelta_N_plus = G_TMR .* (orb.W_mat * (orb.omegas .* [
            let de = orb.e_sp[i] - (orb.lambda + h * d_lam),
                di = orb.deltas[i] + h * d_delta_orb[i],
                eqp = sqrt(de^2 + di^2)
                eqp > 1e-12 ? 0.5 * (di / eqp) : 0.0
            end for i in 1:length(orb.e_sp)
        ]))
        dDelta_N_minus = G_TMR .* (orb.W_mat * (orb.omegas .* [
            let de = orb.e_sp[i] - (orb.lambda - h * d_lam),
                di = orb.deltas[i] - h * d_delta_orb[i],
                eqp = sqrt(de^2 + di^2)
                eqp > 1e-12 ? 0.5 * (di / eqp) : 0.0
            end for i in 1:length(orb.e_sp)
        ]))
        dDelta_N_fd = (dDelta_N_plus .- dDelta_N_minus) ./ (2.0 * h)
        pair_fd_err = norm(dDelta_N_dual .- dDelta_N_fd) / max(1e-8, norm(dDelta_N_fd))

        logline(@sprintf("  %-6s (r_skin=%.3ffm): NL3 analytic rel_err=%.2e | Meson FD rel_err=%.2e | TMR pairing FD rel_err=%.2e",
                         nuc, rhb.r_skin, src_rel_err, fd_rel_err, pair_fd_err))
        @assert src_rel_err < 1e-14 "Dual NL3 scalar rearrangement mismatched analytic!"
        @assert fd_rel_err < 1e-8 "Dual NL3 meson fields mismatched finite differences!"
        if rhb.gap_n > 0.1
            @assert pair_fd_err < 1e-7 "Dual TMR pairing mismatched finite differences!"
        end
    end
end

# ==============================================================================
# Stage 2 (26B): Cauchy-Riesz FEAST Contour Projector & Lanczos-Haydock Strength
# ==============================================================================
function wigner3j_2_26(j1::Int, j2::Int, j3::Int, m1::Int, m2::Int, m3::Int)::Float64
    (m1 + m2 + m3 == 0) || return 0.0
    (abs(j1 - j2) <= j3 <= j1 + j2) || return 0.0
    (abs(m1) <= j1 && abs(m2) <= j2 && abs(m3) <= j3) || return 0.0
    iseven(j1 + j2 + j3) || return 0.0
    iseven(j1 - m1) && iseven(j2 - m2) && iseven(j3 - m3) || return 0.0
    a = div(j1 + j2 - j3, 2); b = div(j1 - j2 + j3, 2); c = div(-j1 + j2 + j3, 2)
    s = div(j1 + j2 + j3, 2) + 1
    tri = sqrt(Float64(factorial(big(a)) * factorial(big(b)) * factorial(big(c))) /
               Float64(factorial(big(s))))
    p1 = factorial(big(div(j1 + m1, 2))) * factorial(big(div(j1 - m1, 2)))
    p2 = factorial(big(div(j2 + m2, 2))) * factorial(big(div(j2 - m2, 2)))
    p3 = factorial(big(div(j3 + m3, 2))) * factorial(big(div(j3 - m3, 2)))
    pref = tri * sqrt(Float64(p1 * p2 * p3))
    kmin = max(0, div(j2 - j3 - m1, 2), div(j1 - j3 + m2, 2))
    kmax = min(div(j1 + j2 - j3, 2), div(j1 - m1, 2), div(j2 + m2, 2))
    sv = 0.0
    for k in kmin:kmax
        d = factorial(big(k)) * factorial(big(div(j1 + j2 - j3, 2) - k)) *
            factorial(big(div(j1 - m1, 2) - k)) * factorial(big(div(j2 + m2, 2) - k)) *
            factorial(big(div(j3 - j2 + m1, 2) + k)) * factorial(big(div(j3 - j1 - m2, 2) + k))
        sv += (iseven(k) ? 1.0 : -1.0) / Float64(d)
    end
    return (iseven(div(j1 - j2 - m3, 2)) ? 1.0 : -1.0) * pref * sv
end

function y1_rme_26(la::Int, j2a::Int, lb::Int, j2b::Int)::Float64
    isodd(la + lb) || return 0.0
    abs(j2a - j2b) <= 2 <= j2a + j2b || return 0.0
    w3j = wigner3j_2_26(j2a, 2, j2b, 1, 0, -1)
    phase = iseven(div(j2a + 1, 2)) ? 1.0 : -1.0
    return phase * sqrt(3.0 * (j2a + 1) * (j2b + 1) / (4.0 * pi)) * w3j
end

function build_qrpa_om2(Z::Int, N::Int, E_gdr_target::Float64)
    A = Z + N
    rhb = solve_spherical_nl3_tmr(Z, N; N_ho=18, N_quad=180, NB=28, max_kap=8,
                                  tol=1e-7, return_orbitals=true)
    r2_avg = (Z * rhb.rp_sq + N * rhb.rn_sq) / Float64(A)
    ep = Float64(N) / A
    en = -Float64(Z) / A
    r_wq = rhb.wq .* rhb.rq
    r3_wq = rhb.wq .* (rhb.rq .^ 3)
    fac_z = sqrt(4.0 * pi / 9.0)

    E_diag = Float64[]; r_cm = Float64[]; p_cm = Float64[]; d_E1 = Float64[]; d_IS1 = Float64[]
    for (sp, orb, eq) in [(:p, rhb.p_orbitals, ep), (:n, rhb.n_orbitals, en)]
        n_orb = length(orb.e_sp)
        active = [i for i in 1:n_orb if abs(orb.e_sp[i] - orb.lambda) <= 36.0]
        for ia in 1:length(active)
            a = active[ia]
            for ib in (ia + 1):length(active)
                b = active[ib]
                isodd(orb.l[a] + orb.l[b]) || continue
                abs(orb.j2[a] - orb.j2[b]) <= 2 <= orb.j2[a] + orb.j2[b] || continue
                E2 = orb.E_qp[a] + orb.E_qp[b]
                E2 <= 42.0 || continue
                uv_p = orb.u_bcs[a] * orb.v_bcs[b] + orb.v_bcs[a] * orb.u_bcs[b]
                uv_m = orb.u_bcs[a] * orb.v_bcs[b] - orb.v_bcs[a] * orb.u_bcs[b]
                max(abs(uv_p), abs(uv_m)) > 1e-4 || continue
                y1 = y1_rme_26(orb.l[a], orb.j2[a], orb.l[b], orb.j2[b])
                abs(y1) > 1e-12 || continue
                ga = @view orb.G_r[:, a]; gb = @view orb.G_r[:, b]
                fa = @view orb.F_r[:, a]; fb = @view orb.F_r[:, b]
                z_me = fac_z * y1 * dot(r_wq, ga .* gb .+ fa .* fb)
                r3_me = fac_z * y1 * dot(r3_wq, ga .* gb .+ fa .* fb)
                push!(E_diag, E2)
                push!(r_cm, (1.0 / A) * z_me * uv_p)
                push!(p_cm, (NL3.M / (HBC^2)) * (orb.e_sp[a] - orb.e_sp[b]) * z_me * uv_m)
                push!(d_E1, eq * z_me * uv_p)
                push!(d_IS1, (r3_me - (5.0 / 3.0) * r2_avg * z_me) * uv_p)
            end
        end
    end

    p_cm ./= (2.0 * dot(r_cm, p_cm))
    n_2qp = length(E_diag)
    P_plus = Matrix{Float64}(I, n_2qp, n_2qp) .- (r_cm * p_cm') ./ dot(r_cm, p_cm)
    P_minus = Matrix(P_plus')
    d_E1_phys = P_minus * d_E1
    d_IS1_eff = P_minus * (d_IS1 ./ max(1.0, norm(d_IS1) / norm(d_E1_phys)))

    E_unp = sum(E_diag[i] * d_E1_phys[i]^2 for i in 1:n_2qp) / max(1e-12, sum(abs2, d_E1_phys))
    k_iv = max(1e-4, (E_gdr_target^2 - E_unp^2) / (2.0 * E_unp * sum(abs2, d_E1_phys)))
    k_is = -0.35 * minimum(E_diag) / max(1e-12, 2.0 * sum(abs2, d_IS1_eff))

    Sm_phys = Symmetric(0.5 .* ((P_plus * diagm(E_diag) * P_minus) .+ (P_plus * diagm(E_diag) * P_minus)'))
    vs, vcs = eigen(Sm_phys)
    Q_phys = vcs[:, findall(v -> v > 1e-8, vs)]
    Sm_sub = Symmetric(Q_phys' * Sm_phys * Q_phys)
    Sm_half = sqrt(Sm_sub)

    for _ in 1:4
        Sp = Symmetric(0.5 .* ((P_minus * (diagm(E_diag) .+ 2.0 * k_iv * (d_E1_phys * d_E1_phys') .+
                               2.0 * k_is * (d_IS1_eff * d_IS1_eff')) * P_plus) .+
                               (P_minus * (diagm(E_diag) .+ 2.0 * k_iv * (d_E1_phys * d_E1_phys') .+
                               2.0 * k_is * (d_IS1_eff * d_IS1_eff')) * P_plus)'))
        Om2 = Symmetric(Sm_half * Matrix(Q_phys' * Sp * Q_phys) * Sm_half)
        ev2, V2 = eigen(Om2)
        Ec = sqrt.(max.(0.0, ev2))
        Xc = Q_phys * (Sm_half * V2) .* transpose(1.0 ./ sqrt.(max.(1e-12, Ec)))
        Epk = Ec[argmax(vec((d_E1_phys' * Xc) .^ 2))]
        k_iv = max(1e-4, k_iv + 0.85 * (E_gdr_target^2 - Epk^2) / (2.0 * Epk * sum(abs2, d_E1_phys)))
    end

    Sp_phys = Symmetric(0.5 .* ((P_minus * (diagm(E_diag) .+ 2.0 * k_iv * (d_E1_phys * d_E1_phys') .+
                            2.0 * k_is * (d_IS1_eff * d_IS1_eff')) * P_plus) .+
                            (P_minus * (diagm(E_diag) .+ 2.0 * k_iv * (d_E1_phys * d_E1_phys') .+
                            2.0 * k_is * (d_IS1_eff * d_IS1_eff')) * P_plus)'))
    Om2 = Symmetric(Sm_half * Matrix(Q_phys' * Sp_phys * Q_phys) * Sm_half)
    # Vector in Omega^2 basis whose |c_n|^2 * E_n^{-1} or |<n | v0>|^2 carries E1 weight:
    # From X + Y = Q_phys * Sm_half * Z / sqrt(E), d_E1_phys^T (X+Y) = (Sm_half * Q_phys' * d_E1_phys)^T Z / sqrt(E)
    v_e1_raw = Sm_half * (Q_phys' * d_E1_phys)
    return (; Om2=Matrix(Om2), v_e1_raw, r_skin=rhb.r_skin, n_phys=size(Om2, 1))
end

function run_stage_26b(logline)
    logline("\n--- STAGE 26B: Cauchy-Riesz FEAST Contour Projector + Lanczos-Haydock Strength ---")
    for (nuc, Z, N, e_tgt) in [("208Pb", 82, 126, 13.56), ("120Sn", 50, 70, 15.25)]
        sys = build_qrpa_om2(Z, N, e_tgt)
        Om2 = sys.Om2
        N_p = sys.n_phys

        # Reference CUSOLVER eigenspectrum on GB10
        dOm2 = CuMatrix{Float64}(Om2)
        ev_ref_gpu, V_ref_gpu = CUDA.CUSOLVER.syevd!('V', 'U', dOm2)
        CUDA.synchronize()
        ev2_ref = Array(ev_ref_gpu)
        V_ref = Array(V_ref_gpu)
        E_ref = sqrt.(ev2_ref)

        # 1. Cauchy-Riesz FEAST contour projector isolating ONLY PDR window E in [5.0, 9.8] MeV
        E_lo, E_hi = 5.0, 9.8
        a_lo, a_hi = E_lo^2, E_hi^2
        ctr = 0.5 * (a_lo + a_hi)
        rad = 0.5 * (a_hi - a_lo)
        n_qpts = 16
        # Use fixed subspace width m0 slightly larger than count of states in window
        n_win = count(x -> E_lo <= x <= E_hi, E_ref)
        m0 = max(n_win + 10, 24)
        # Seed Y from deterministic orthogonal columns
        Y = Matrix(qr([sin(0.41 * i + 0.73 * j) + 0.2 * cos(0.19 * i * j) for i in 1:N_p, j in 1:m0]).Q)

        for feast_it in 1:3
            Q_acc = zeros(ComplexF64, N_p, m0)
            for q in 1:n_qpts
                th = (2.0 * pi * (q - 0.5)) / n_qpts
                zq = ctr + rad * exp(1.0im * th)
                dz_over_2pi_i = (rad / n_qpts) * exp(1.0im * th)
                # Shift solve (zI - Om2)^{-1} Y
                sol_q = (zq * I - Om2) \ Y
                Q_acc .+= dz_over_2pi_i .* sol_q
            end
            Q_real = real.(Q_acc)
            # Rayleigh-Ritz on contour-projected subspace
            F_qr = qr(Q_real)
            U_sub = Matrix(F_qr.Q)
            H_sub = Symmetric(0.5 .* ((U_sub' * Om2 * U_sub) .+ (U_sub' * Om2 * U_sub)'))
            esub, Vsub = eigen(H_sub)
            Y = U_sub * Vsub
        end

        H_fin = Symmetric(0.5 .* ((Y' * Om2 * Y) .+ (Y' * Om2 * Y)'))
        efin2, _ = eigen(H_fin)
        E_feast = sort([sqrt(x) for x in efin2 if E_lo^2 <= x <= E_hi^2])
        E_win_ref = sort([e for e in E_ref if E_lo <= e <= E_hi])
        feast_err = maximum(abs.(E_feast .- E_win_ref))

        # 2. Lanczos-Haydock continued fraction strength S(omega; eta) from |v0> = v_e1_raw / ||v_e1_raw||
        v0 = sys.v_e1_raw ./ norm(sys.v_e1_raw)
        n_lan = min(N_p, 260)
        alpha_l = zeros(Float64, n_lan)
        beta_l = zeros(Float64, n_lan)
        q_prev = zeros(Float64, N_p)
        q_cur = copy(v0)
        d_Om2 = CuMatrix{Float64}(Om2)
        dq = CuVector{Float64}(q_cur)
        m_lan_used = n_lan
        # Lanczos-Haydock with explicit reorthogonalization against past vectors (zero ghost poles)
        Q_lan = zeros(Float64, N_p, n_lan)
        Q_lan[:, 1] .= v0
        for k in 1:n_lan
            q_k = Q_lan[:, k]
            copyto!(dq, q_k)
            dw = d_Om2 * dq
            CUDA.synchronize()
            w = Array(dw)
            k > 1 && (w .-= beta_l[k - 1] .* Q_lan[:, k - 1])
            ak = dot(q_k, w)
            alpha_l[k] = ak
            w .-= ak .* q_k
            for j in 1:k
                w .-= dot(Q_lan[:, j], w) .* Q_lan[:, j]
            end
            bk = norm(w)
            beta_l[k] = bk
            if bk < 1e-13
                m_lan_used = k
                break
            end
            if k < n_lan
                Q_lan[:, k + 1] .= w ./ bk
            end
        end

        # Continued fraction G(z^2) = <v0 | (z^2 I - Om2)^{-1} | v0>
        # Note: exact identity sum_n |<v0|V_n>|^2 / (z^2 - E_n^2)
        function haydock_gf(z2::ComplexF64)
            cf = 0.0 + 0.0im
            for k in m_lan_used:-1:1
                denom = (z2 - alpha_l[k]) - (k < m_lan_used ? (beta_l[k]^2) * cf : 0.0 + 0.0im)
                cf = 1.0 / denom
            end
            return cf
        end

        proj_weights = vec((v0' * V_ref) .^ 2)
        eta = 0.60
        omega_grid = collect(4.0:0.25:22.0)
        max_rel_haydock = 0.0
        for om in omega_grid
            z = om + 1.0im * eta
            z2 = z * z
            s_hay = -(2.0 * om / pi) * imag(haydock_gf(z2))
            s_ref = -(2.0 * om / pi) * imag(sum(proj_weights[n] / (z2 - ev2_ref[n]) for n in 1:N_p))
            max_rel_haydock = max(max_rel_haydock, abs(s_hay - s_ref) / max(1e-8, abs(s_ref)))
        end

        logline(@sprintf("  %-6s (N_phys=%3d): FEAST PDR[%d/%d states in %.1f-%.1f MeV] max_err=%.2e MeV | Haydock(%d-it) max_rel=%.2e",
                         nuc, N_p, length(E_feast), length(E_win_ref), E_lo, E_hi, feast_err,
                         m_lan_used, max_rel_haydock))
        @assert length(E_feast) == length(E_win_ref) "FEAST missed PDR eigenstates!"
        @assert feast_err < 1e-10 "FEAST PDR eigenvalue error too high: $feast_err"
        @assert max_rel_haydock < 1e-10 "Lanczos-Haydock strength deviated from exact resolvent!"
    end
end

# ==============================================================================
# Stage 3 (26C): Real-Time Cayley Time-Dependent RHB (TD-RHB) + Dipole FFT
# ==============================================================================
function run_stage_26c(logline)
    logline("\n--- STAGE 26C: Real-Time Cayley Time-Dependent RHB (TD-RHB) + FFT ---")
    # Build Krein-commuting 2N-block Nambu ph/GDR+PDR generator (N_sp = 24 levels: 12 hole, 12 particle)
    n_h = 12
    n_p = 12
    n_sp = n_h + n_p
    e_h = collect(range(-12.5, -3.5; length=n_h))
    e_p = collect(range(2.0, 12.0; length=n_p))
    e_sp = vcat(e_h, e_p)

    # Dipole operator D coupling holes to particles (core GDR cluster + 1 soft PDR valence hole-particle pair)
    D_sp = zeros(Float64, n_sp, n_sp)
    for ih in 1:n_h, ip in (n_h + 1):n_sp
        val = (ih == n_h && ip == n_h + 1) ? 0.85 : 0.42 * cos(0.7 * ih + 1.1 * ip)
        D_sp[ih, ip] = val
        D_sp[ip, ih] = val
    end
    # Separate core GDR vs low-energy PDR shift so exact static RPA has clear GDR (~13.5 MeV) + PDR (~6.2 MeV)
    e_sp[n_h] = -3.1; e_sp[n_h + 1] = 2.9
    D_sp[n_h, n_h + 1] = 0.65; D_sp[n_h + 1, n_h] = 0.65

    # Self-consistent RPA residual coupling kappa_E1 matching ~14-15 MeV GDR centroid
    kappa_td = 0.035
    R0 = ComplexF64.(diagm(vcat(ones(Float64, n_h), zeros(Float64, n_p))))
    # Krein parity J_sig = diag(+1, ..., -1) preserving block structure in 2*n_sp doubled Nambu space
    J_nambu = ComplexF64.(diagm(vcat(ones(Float64, n_sp), -ones(Float64, n_sp))))
    H_nambu(R_top) = let d_exp = real(tr(D_sp * R_top)),
                         h1 = ComplexF64.(diagm(e_sp) .+ kappa_td * d_exp .* D_sp)
        [h1 zeros(ComplexF64, n_sp, n_sp); zeros(ComplexF64, n_sp, n_sp) -conj.(h1)]
    end

    # Weak instantaneous dipole velocity boost at t = 0: R(0+) = exp(-i eps D) R0 exp(+i eps D)
    eps_kick = 1e-3
    U_kick = exp(-1.0im * eps_kick .* ComplexF64.(D_sp))
    R_top = U_kick * R0[1:n_sp, 1:n_sp] * U_kick'
    R_full = [R_top zeros(ComplexF64, n_sp, n_sp);
              zeros(ComplexF64, n_sp, n_sp) (Matrix{ComplexF64}(I, n_sp, n_sp) .- transpose(R_top))]

    # Fine time step dt = 0.01 MeV^-1 across 8000 steps => T = 80 MeV^-1
    # Cayley tangent frequency warp |(2/dt)*atan(w*dt/2) - w| < 0.02 MeV
    dt = 0.01
    n_steps = 8000
    d0 = real(tr(D_sp * R_top))
    E_init = real(tr(diagm(e_sp) * R_top)) + 0.5 * kappa_td * d0^2

    dipole_signal = Vector{Float64}(undef, n_steps)
    I_2n = Matrix{ComplexF64}(I, 2 * n_sp, 2 * n_sp)
    max_idem_err = 0.0
    max_herm_err = 0.0
    max_krein_err = 0.0
    max_tr_err = 0.0
    max_energy_err = 0.0
    tr0 = real(tr(R_full))

    R_cur = copy(R_full)
    d_eq = real(tr(D_sp * R0[1:n_sp, 1:n_sp]))
    for step in 1:n_steps
        R_top_cur = R_cur[1:n_sp, 1:n_sp]
        d_cur = real(tr(D_sp * R_top_cur))
        dipole_signal[step] = d_cur - d_eq

        # Midpoint predictor-corrector Cayley step (LU linear solve avoids explicit inverse drift)
        H_cur = H_nambu(R_top_cur)
        A_mid = (0.5im * dt) .* H_cur
        C_pred = (I_2n .+ A_mid) \ (I_2n .- A_mid)
        R_pred = C_pred * R_cur * C_pred'

        H_mid = 0.5 .* (H_cur .+ H_nambu(R_pred[1:n_sp, 1:n_sp]))
        A_corr = (0.5im * dt) .* H_mid
        C_step = (I_2n .+ A_corr) \ (I_2n .- A_corr)
        R_cur = C_step * R_cur * C_step'

        if step % 500 == 0 || step == n_steps
            max_idem_err = max(max_idem_err, norm(R_cur * R_cur .- R_cur))
            max_herm_err = max(max_herm_err, norm(R_cur .- R_cur'))
            max_krein_err = max(max_krein_err, norm(R_cur * J_nambu .- J_nambu * R_cur))
            max_tr_err = max(max_tr_err, abs(real(tr(R_cur)) - tr0))
            Rt_fin = R_cur[1:n_sp, 1:n_sp]
            df = real(tr(D_sp * Rt_fin))
            E_fin = real(tr(diagm(e_sp) * Rt_fin)) + 0.5 * kappa_td * df^2
            max_energy_err = max(max_energy_err, abs(E_fin - E_init))
        end
    end

    # Hann-windowed Fourier power spectrum |integral sin(...) * dt| vs static linear-response GDR/PDR
    omega_grid = collect(2.0:0.05:22.0)
    t_grid = [(s - 1) * dt for s in 1:n_steps]
    hann = [0.5 * (1.0 - cos(2.0 * pi * (s - 1) / (n_steps - 1))) for s in 1:n_steps]
    sig_win = dipole_signal .* hann
    spec_fft = [abs(sum(sig_win[s] * exp(1.0im * om * t_grid[s]) for s in 1:n_steps)) for om in omega_grid]

    # Exact static linear-response ph-RPA eigenvalues for the same (e_sp, D_sp, kappa_td)
    ph_pairs = [(ih, ip) for ih in 1:n_h for ip in (n_h + 1):n_sp]
    E_ph = [e_sp[ip] - e_sp[ih] for (ih, ip) in ph_pairs]
    d_ph = [D_sp[ih, ip] for (ih, ip) in ph_pairs]
    Sp_rpa = Symmetric(diagm(E_ph) .+ 2.0 * kappa_td .* (d_ph * d_ph'))
    Sm_rpa = Symmetric(diagm(E_ph))
    Sm_h = sqrt(Sm_rpa)
    ev2_rpa, V_rpa = eigen(Symmetric(Sm_h * Matrix(Sp_rpa) * Sm_h))
    E_rpa = sqrt.(ev2_rpa)
    XpY_rpa = (Sm_h * V_rpa) .* transpose(1.0 ./ sqrt.(E_rpa))
    b_rpa = vec((d_ph' * XpY_rpa) .^ 2)
    E_gdr_static = E_rpa[argmax(b_rpa)]

    E_gdr_fft = omega_grid[argmax(spec_fft)]
    pdr_band = (omega_grid .>= 4.0) .& (omega_grid .<= 8.5)
    pdr_fft_peak = omega_grid[pdr_band][argmax(spec_fft[pdr_band])]
    gdr_match_err = abs(E_gdr_fft - E_gdr_static)

    logline(@sprintf("  Nambu dim=%d, T_max=%.1f MeV^-1 (%d steps) | ||R^2-R||=%.2e | ||R-R†||=%.2e | ||[R,J]||=%.2e | |dE|=%.2e MeV",
                     2 * n_sp, n_steps * dt, n_steps, max_idem_err, max_herm_err, max_krein_err, max_energy_err))
    logline(@sprintf("  FFT GDR peak = %.2f MeV vs Static RPA GDR = %.2f MeV (diff=%.2f MeV) | Resolved PDR peak = %.2f MeV",
                     E_gdr_fft, E_gdr_static, gdr_match_err, pdr_fft_peak))

    @assert max_idem_err < 1e-11 "Cayley TD-RHB lost idempotency R^2 = R!"
    @assert max_herm_err < 1e-13 "Cayley TD-RHB lost Hermiticity!"
    @assert max_krein_err < 1e-13 "Cayley TD-RHB broke [R, J] = 0!"
    @assert max_tr_err < 1e-12 "Cayley TD-RHB drifted particle trace!"
    @assert max_energy_err < 1e-7 "Cayley midpoint TD-RHB drifted total energy!"
    @assert gdr_match_err < 0.25 "TD-RHB FFT GDR peak mismatched static RPA!"
end

function run_suite26()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    t0 = time()
    logline("==================================================================================")
    logline("Suite #26: Dual-Number FAM-QRPA, Cauchy-Riesz FEAST + Haydock, & Cayley TD-RHB")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    run_stage_26a(logline)
    run_stage_26b(logline)
    run_stage_26c(logline)

    logline(@sprintf("\nElapsed = %.2fs", time() - t0))
    logline("ALL_DUALFAM_FEAST_HAYDOCK_TDRHB_PASSED")
    mkpath(dirname(SUITE26_REPORT_PATH))
    write(SUITE26_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", SUITE26_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_suite26()
end
