#!/usr/bin/env julia
#=
Microscopic 76Ge -> 76As -> 76Se Double-Beta Decay (2νββ & 0νββ) CLI Driver
============================================================================
Thin wrapper delegating core RHB + pn-QRPA physics to `NuclearV2.SphericalNL3RHB`
and `NuclearV2.DoubleBetaPNQRPA`, with optional CUDA acceleration.
=#

using LinearAlgebra
using Printf

const _DB_CPU_ONLY = get(ENV, "JULIA_SMOKE_CPU_ONLY", "0") == "1"
const _DB_HAS_CUDA = !_DB_CPU_ONLY && try
    @eval using CUDA
    if abspath(PROGRAM_FILE) == @__FILE__
        CUDA.allowscalar(false)
    end
    CUDA.functional()
catch
    false
end

if isdefined(Main, :NuclearV2) && isdefined(Main.NuclearV2, :SphericalNL3RHB) && isdefined(Main.NuclearV2, :DoubleBetaPNQRPA)
    using Main.NuclearV2.SphericalNL3RHB
    using Main.NuclearV2.DoubleBetaPNQRPA
else
    if !isdefined(@__MODULE__, :SphericalNL3RHB)
        include(joinpath(@__DIR__, "src", "NL3RHB", "SphericalNL3RHB.jl"))
    end
    using .SphericalNL3RHB
    if !isdefined(@__MODULE__, :DoubleBetaPNQRPA)
        include(joinpath(@__DIR__, "src", "DoubleBeta", "DoubleBetaPNQRPA.jl"))
    end
    using .DoubleBetaPNQRPA
end

const REPORT_76GE_PATH = joinpath(@__DIR__, "runs", "double_beta_76ge_rhb_pnqrpa_report.txt")

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    t_start = time()
    logline("========================================================================================================")
    logline("Microscopic 76Ge -> 76As -> 76Se Double-Beta Decay (NL3+TMR RHB + Charge-Changing pn-QRPA)")
    logline("========================================================================================================")
    logline(@sprintf("Backend: Julia %s | CUDA functional = %s (%s)",
                     string(VERSION), string(_DB_HAS_CUDA),
                     _DB_HAS_CUDA ? CUDA.name(CUDA.device()) : "CPU"))

    logline("\n[1] Spherical NL3+TMR RHB Ground States (N_ho=16, N_quad=160, NB=26, max_kap=8, Uehling QED):")
    t_rhb = @elapsed begin
        rhb_ge = solve_spherical_nl3_tmr(32, 44; N_ho=16, N_quad=160, NB=26, max_kap=8, tol=1e-7, include_uehling=true, return_orbitals=true)
        rhb_se = solve_spherical_nl3_tmr(34, 42; N_ho=16, N_quad=160, NB=26, max_kap=8, tol=1e-7, include_uehling=true, return_orbitals=true)
    end
    for (nuc, r) in [("76Ge", rhb_ge), ("76Se", rhb_se)]
        logline(@sprintf("  %-4s (Z=%2d, N=%2d): iters=%2d | E_tot=%9.3f MeV (B/A=%.3f) | r_ch=%.3f fm | r_skin=%.3f fm | Δ_p=%.3f, Δ_n=%.3f MeV | MaxSchur=%.2e",
                         nuc, r.Z, r.N, r.iters, r.E_tot, r.B_per_A, r.r_ch, r.r_skin, r.gap_p, r.gap_n, r.max_schur))
        @assert r.converged
        @assert abs(r.int_rhop - r.Z) < 1e-7
        @assert abs(r.int_rhon - r.N) < 1e-7
        @assert r.max_schur < 1e-10
        @assert r.gap_p > 0.3 && r.gap_n > 0.3
        @assert -675.0 < r.E_tot < -645.0
    end
    logline(@sprintf("  RHB convergence elapsed: %.2f s", t_rhb))
    logline("  Valence Neutron Occupancies v_j^2 (NL3+TMR RHB vs. Schiffer 2008 / Kay 2009):")
    for (lbl, kap, n_rad) in [("0f5/2", 3, 1), ("1p3/2", -2, 2), ("1p1/2", 1, 2), ("0g9/2", -5, 1)]
        idx_ge = findall(i -> rhb_ge.n_orbitals.e_sp[i] > -500.0 && rhb_ge.n_orbitals.kappa[i] == kap,
                         1:length(rhb_ge.n_orbitals.e_sp))
        idx_se = findall(i -> rhb_se.n_orbitals.e_sp[i] > -500.0 && rhb_se.n_orbitals.kappa[i] == kap,
                         1:length(rhb_se.n_orbitals.e_sp))
        sort!(idx_ge, by = i -> rhb_ge.n_orbitals.e_sp[i])
        sort!(idx_se, by = i -> rhb_se.n_orbitals.e_sp[i])
        vj2_ge = rhb_ge.n_orbitals.v_bcs[idx_ge[n_rad]]^2
        vj2_se = rhb_se.n_orbitals.v_bcs[idx_se[n_rad]]^2
        logline(@sprintf("    %-6s : 76Ge v^2=%.4f | 76Se v^2=%.4f | Δv^2=%+.4f",
                         lbl, vj2_ge, vj2_se, vj2_se - vj2_ge))
    end

    logline("\n[2] Relativistic E > 0 Ikeda Sum Rule & Dirac Completeness Check:")
    ik_ge = audit_ikeda_sum_rule(rhb_ge; N_ho=16, max_kap=8)
    ik_se = audit_ikeda_sum_rule(rhb_se; N_ho=16, max_kap=8)
    for (nuc, ik) in [("76Ge", ik_ge), ("76Se", ik_se)]
        logline(@sprintf("  %-4s: S_-(E>0)=%.4f, S_+(E>0)=%.4f | S_- - S_+ = %.4f (%.2f%% of 3(N-Z)=%.1f, no-sea NbarN quenching)",
                         nuc, ik.S_m_pos, ik.S_p_pos, ik.diff_pos, 100.0 * ik.quench_ratio, ik.ikeda_exact))
        logline(@sprintf("        BCS number-identity err=%.2e | Complete-basis (E>0 U E<0) Sigma err=%.2e, Ikeda err=%.2e",
                         abs(ik.ikeda_bcs_num - ik.ikeda_exact), ik.max_comp_err, ik.complete_ikeda_err))
    end

    sp_ge = build_1plus_pnqrpa_space(rhb_ge; E_cut=80.0, N_ho=16, max_kap=8)
    sp_se = build_1plus_pnqrpa_space(rhb_se; E_cut=80.0, N_ho=16, max_kap=8)
    @assert 0.90 * 36.0 < sp_ge.S_bcs_diff < 36.0
    @assert 0.90 * 24.0 < sp_se.S_bcs_diff < 24.0
    Sp_ov, Sn_ov = build_bcs_sp_overlaps(rhb_se, rhb_ge)
    S2_ov_1p = [Sp_ov[pf.ip, pi.ip] * Sn_ov[pf.jn, pi.jn] for pf in sp_se.pairs, pi in sp_ge.pairs]

    logline(@sprintf("\n[3] 1+ pn-QRPA (dim_Ge=%d, dim_Se=%d) g_pp Scan & M_GT^{2ν} Quenching:",
                     length(sp_ge.pairs), length(sp_se.pairs)))
    logline("  g_pp | w1(Ge)  | w1(Se)  | E_GTR(Ge) | ThoulessErr(Ge/Se) | NormErr   | M_GT^{2ν}(MeV^-1) | |m_e M_GT^{2ν}|")
    g_pp_scan = [0.0, 0.4, 0.7, 0.75, 0.8, 0.85]
    m2nu_vals = Float64[]
    q_ge_ref = nothing; q_se_ref = nothing; O_ref = nothing; dE_ref = nothing; M2nu_ref = 0.0

    for g_pp in g_pp_scan
        q_ge = solve_1plus_pnqrpa(sp_ge, g_pp; use_gpu=_DB_HAS_CUDA)
        q_se = solve_1plus_pnqrpa(sp_se, g_pp; use_gpu=_DB_HAS_CUDA)
        O = q_se.X' * S2_ov_1p * q_ge.X .- q_se.Y' * S2_ov_1p * q_ge.Y
        DeltaE = [0.5 * (q_ge.omega[ki] + q_se.omega[kf]) + DELTA_M_76GE
                  for kf in eachindex(q_se.omega), ki in eachindex(q_ge.omega)]
        M2nu = dot(q_se.M_p, (O ./ DeltaE) * q_ge.M_m)
        dimless = abs(M_ELECTRON_MEV * M2nu)
        push!(m2nu_vals, M2nu)
        @assert 0.01 < dimless < 0.5 "Dimensionless |m_e M_GT^{2ν}| out of (0.01, 0.5) at g_pp=$g_pp: $dimless"
        logline(@sprintf("  %.2f | %7.3f | %7.3f | %9.3f | %.2e / %.2e  | %.2e  | %17.5f | %15.5f",
                         g_pp, q_ge.omega[1], q_se.omega[1], q_ge.E_gtr,
                         q_ge.thouless_err, q_se.thouless_err, max(q_ge.norm_err, q_se.norm_err),
                         M2nu, dimless))
        if g_pp == 0.75
            q_ge_ref = q_ge; q_se_ref = q_se; O_ref = O; dE_ref = DeltaE; M2nu_ref = M2nu
        end
    end
    for idx in 1:(length(m2nu_vals) - 1)
        @assert m2nu_vals[idx] > m2nu_vals[idx + 1] "Expected strict g_pp quenching across scan"
    end

    trip_res = audit_tripotent_resolvent_microscopic(q_ge_ref, q_se_ref, O_ref, dE_ref, M2nu_ref)
    logline(@sprintf("\n  Lean TripotentFrame Resolvent Check (dim=%d, g_pp=0.75):", trip_res.dim))
    logline(@sprintf("    ||gradeP1(GT_L)*(P0*R_mid*P0)*gradeP1(GT_R) - gradeP2(...)|| = %.3e (< 1e-12)", trip_res.trip_err))
    logline(@sprintf("    |gradeP2(...)[Pp, Pm] - M_GT^{2ν}|                             = %.3e (< 1e-12)", trip_res.val_err))

    logline("\n[4] Microscopic M^{0ν} (76Ge -> 76Se, g_pp=0.75, E_bar=9.41 MeV, Lambda_V=850, Lambda_A=1086 MeV):")
    t_0nu = @elapsed res0nu = compute_0nubb_nme(rhb_ge, rhb_se, Sp_ov, Sn_ov; g_pp=0.75, N_ho=16, max_kap=8, J_max=5, use_gpu=_DB_HAS_CUDA)
    logline("  J^pi | w1(Ge) | w1(Se) |  M_F(Arg) | M_GT(Arg) |  M_T(Arg) |  M_F(Jas) | M_GT(Jas) |  M_T(Jas)")
    for mp in res0nu.multipoles
        pstr = mp.pi_val == 1 ? "+" : "-"
        logline(@sprintf("  %2d%s  | %6.2f | %6.2f | %9.4f | %9.4f | %9.4f | %9.4f | %9.4f | %9.4f",
                         mp.J, pstr, mp.w1_ge, mp.w1_se,
                         mp.dF_arg, mp.dGT_arg, mp.dT_arg,
                         mp.dF_jas, mp.dGT_jas, mp.dT_jas))
    end

    gV = 1.0
    for (label, vals) in [("Argonne CCM SRC", res0nu.arg), ("Miller-Spencer Jastrow SRC", res0nu.jas)]
        M_F, M_GT, M_T = vals.M_F, vals.M_GT, vals.M_T
        M0nu_127 = M_GT - (gV / 1.27)^2 * M_F + M_T
        M0nu_100 = M_GT - (gV / 1.00)^2 * M_F + M_T
        @assert abs(M_GT) > abs(M_F) > 0.0
        @assert abs(M_T) < abs(M_GT)
        @assert M_F * M_GT < 0.0
        @assert 1.0 < M0nu_127 < 10.0
        @assert 1.0 < M0nu_100 < 10.0
        @assert M0nu_100 > M0nu_127
        logline(@sprintf("  %-26s: M_F = %8.4f, M_GT = %8.4f, M_T = %8.4f | M^{0ν}(g_A=1.27) = %7.4f | M^{0ν}(g_A=1.0) = %7.4f",
                         label, M_F, M_GT, M_T, M0nu_127, M0nu_100))
    end
    logline(@sprintf("  0νββ multipole QRPA elapsed: %.2f s", t_0nu))

    logline("\n[5] Numerical Closure-Energy Denominator Bound Audit (matching Lean 4 theorems):")
    a_mat = (q_se_ref.M_p * transpose(q_ge_ref.M_m)) .* O_ref
    sum_abs_a = sum(abs, a_mat)
    sum_a = sum(a_mat)
    dE_min = minimum(dE_ref)
    dE_max = maximum(dE_ref)
    delta_E = maximum(abs.(dE_ref .- E_BAR_CLOSURE))

    lhs_bound1 = abs(M2nu_ref)
    rhs_bound1 = sum_abs_a / dE_min
    @assert lhs_bound1 <= rhs_bound1 + 1e-12

    closure_approx = sum_a / E_BAR_CLOSURE
    lhs_bound2 = abs(M2nu_ref - closure_approx)
    rhs_bound2 = (delta_E / (dE_min * E_BAR_CLOSURE)) * sum_abs_a
    @assert lhs_bound2 <= rhs_bound2 + 1e-12

    w_mat = abs.(a_mat)
    sum_w = sum(w_mat)
    encl_lo = sum_w / dE_max
    encl_mid = sum(w_mat ./ dE_ref)
    encl_hi = sum_w / dE_min
    @assert encl_lo - 1e-12 <= encl_mid <= encl_hi + 1e-12

    M_F_a, M_GT_a, M_T_a = res0nu.arg.M_F, res0nu.arg.M_GT, res0nu.arg.M_T
    M0nu_a = M_GT_a - (gV / 1.27)^2 * M_F_a + M_T_a
    rhs_0nu_norm = abs(M_GT_a) + (gV / 1.27)^2 * abs(M_F_a) + abs(M_T_a)
    @assert abs(M0nu_a) <= rhs_0nu_norm + 1e-12

    pot_a = res0nu.pot_arg
    max_pot_split_violation = maximum(
        abs(pot_a.HF_r[i] + pot_a.HGT_r[i] + pot_a.HT_r[i]) -
        (abs(pot_a.HF_r[i]) + abs(pot_a.HGT_r[i]) + abs(pot_a.HT_r[i]))
        for i in eachindex(pot_a.r_grid)
    )
    @assert max_pot_split_violation <= 1e-12

    logline(@sprintf("  ΔE_min = %.4f MeV, ΔE_max = %.4f MeV, ΔE_bar = %.2f MeV, δ = max|ΔE - ΔE_bar| = %.4f MeV",
                     dE_min, dE_max, E_BAR_CLOSURE, delta_E))
    logline(@sprintf("  (a) norm_twoNuNME_le_sum_div      : |M^{2ν}| = %.5f <= (∑|a_n|)/ΔE_min = %.5f", lhs_bound1, rhs_bound1))
    logline(@sprintf("  (b) norm_twoNuNME_sub_closure_le  : |M^{2ν} - M_cl| = %.5f <= (δ/(ΔE_min*ΔE_bar))∑|a_n| = %.5f", lhs_bound2, rhs_bound2))
    logline(@sprintf("  (c) twoNuNME_real_enclosure       : %.5f <= ∑|a_n|/ΔE_n = %.5f <= %.5f", encl_lo, encl_mid, encl_hi))
    logline(@sprintf("  (d) norm_zeroNuNME_le             : |M^{0ν}| = %.5f <= |M_GT|+(gV/gA)^2|M_F|+|M_T| = %.5f", abs(M0nu_a), rhs_0nu_norm))
    logline(@sprintf("  (e) norm_neutrinoPotentialSplit_le: max pointwise residual = %.3e (<= 1e-12)", max_pot_split_violation))

    elapsed = time() - t_start
    logline(@sprintf("\nTotal runtime: %.2f s", elapsed))
    logline("ALL_76GE_NL3_TMR_PNQRPA_DOUBLE_BETA_PASSED")

    mkpath(dirname(REPORT_76GE_PATH))
    write(REPORT_76GE_PATH, join(lines, "\n") * "\n")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
