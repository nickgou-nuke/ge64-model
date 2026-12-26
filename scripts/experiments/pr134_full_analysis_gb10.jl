#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
134Pr (Z=59, N=75) Full 5-Stage Nuclear 3D Chirality Analysis Suite on NVIDIA GB10
==================================================================================

Integrates all 5 stages end-to-end:
  - Stage 1: N_sh=12 3D Triaxial NL3+TMR RHB + TV MOI (`runs/pr134_triaxial_3d_nl3_tmr_report.txt`),
             live N_sh=8 constrained/unconstrained triaxial check, D_{2h} Krein-Cayley
             GB10 Ozaki-II CRT audit, and Krein-Cayley Riccati Bruhat horizon check.
  - Stage 2: 100% Real-Symmetric 2-QP Triaxial PRM (`solve_triaxial_prm_2p.jl` &
             `pr134_chiral_doublet_gb10.jl`, I = 9..22 on GB10 GPU, Delta E <= 100 keV
             in I = 13..16, B(M1)/B(E2) staggering, Tonev DSAM lifetimes, Starosta comparison).
  - Stage 3: SVD-free 3D TAC + Robledo Pfaffian (`krein_real_tensor_bridge.jl`) +
             Ozaki-II Newton-Schulz 3D AMP+GCM (`pr134_stage3_amp_gcm_gb10.jl`,
             ||W N_kept W - P_kept||_F / ||P_kept||_F <= 1e-15, zero dgesdd/svd/eigen(N)).
  - Stage 4: Permutation-invariant Majorana aplanarity chi_Maj(I) > 0 in I = 13..16,
             J=2 Platonic tetrahedral chiral oscillation path, and Pancharatnam-Berry
             holonomy gamma_Berry = pi (mod 2pi) via `MajoranaQGTDiagnostics`.
  - Stage 5: Canonical Lean 4 / CPC owner alignment summary.
=#

using CUDA
using LinearAlgebra
using Printf

if abspath(PROGRAM_FILE) == @__FILE__
    CUDA.allowscalar(false)
end

include(joinpath(@__DIR__, "dirac_walecka_triaxial_3d_nl3_tmr_gb10.jl"))
if !isdefined(Main, :verify_robledo_pfaffian_api)
    include(joinpath(@__DIR__, "krein_real_tensor_bridge.jl"))
end
if !isdefined(Main, :gb10_singular_invsqrt)
    include(joinpath(@__DIR__, "gb10_gcm_whitening_invsqrt_ozaki2.jl"))
end
if !isdefined(Main, :MajoranaQGTDiagnostics)
    include(joinpath(@__DIR__, "MajoranaQGTDiagnostics.jl"))
end
if !isdefined(Main, :TriaxialPRM2P)
    include(joinpath(@__DIR__, "solve_triaxial_prm_2p.jl"))
end
if !isdefined(Main, :derive_microscopic_pr134_params)
    include(joinpath(@__DIR__, "pr134_chiral_doublet_gb10.jl"))
end

using .MajoranaQGTDiagnostics
using .TriaxialPRM2P

const PR134_FULL_REPORT = joinpath(@__DIR__, "runs", "pr134_full_analysis_report.txt")
const STAGE1_REP = joinpath(@__DIR__, "runs", "pr134_triaxial_3d_nl3_tmr_report.txt")
const STAGE2_REP = joinpath(@__DIR__, "runs", "pr134_chiral_doublet_report.txt")
const STAGE3_REP = joinpath(@__DIR__, "runs", "pr134_stage3_amp_gcm_report.txt")

function main()
    t0 = time()
    lines = String[]
    function logline(s::String = "")
        println(s)
        push!(lines, s)
        flush(stdout)
    end

    logline("==================================================================================")
    logline("134Pr (Z=59, N=75) Full 5-Stage Triaxial RHB + PRM + AMP/GCM + Majorana/QGT Suite")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    # Warm up Ozaki-II 16-modulus CRT engine
    W = CUDA.randn(Float64, 512, 512); C = similar(W)
    Ozaki2CRT.crt_dgemm!(C, W, W; num_moduli = 16); CUDA.synchronize()

    # -----------------------------------------------------------------------
    # Stage 1: N_sh=12 Microscopic Seed + Live N_sh=8 Triaxial Check + Krein-Cayley + Riccati
    # -----------------------------------------------------------------------
    if !isfile(STAGE1_REP)
        include(joinpath(@__DIR__, "pr134_supergrassmannian_rhb_gb10.jl"))
        run_pr134_simulation()
    end
    p = derive_microscopic_pr134_params(; report_path = STAGE1_REP)
    @assert 0.18 <= p.beta_micro <= 0.22
    @assert 25.0 <= p.gamma_micro <= 30.0
    @assert p.J_tv_123[1] > max(p.J_tv_123[2], p.J_tv_123[3])

    logline("\n[Stage 1] N_sh=$(p.n_sh) (N_qp=$(p.n_qp)) Microscopic 3D NL3+TMR RHB & TV MOI:")
    logline(@sprintf("   beta_2=%.6f, gamma=%.4f deg, E_tot=%.3f MeV, r_ch=%.4f fm, Q0=%.2f e fm^2",
                     p.beta_micro, p.gamma_micro, p.sol_core.E_tot, p.sol_core.r_ch, p.Q0_micro))
    logline(@sprintf("   Pairing (LN): Delta_p=%.4f MeV, Delta_n=%.4f MeV | BCS: (%.4f, %.4f) MeV",
                     p.sol_core.delta_p_ln, p.sol_core.delta_n_ln, p.sol_core.delta_p, p.sol_core.delta_n))
    logline(@sprintf("   Inglis-Belyaev   MOI (J_s, J_i, J_l) = (%.4f, %.4f, %.4f) hbar^2/MeV",
                     p.j_ib_sil[1], p.j_ib_sil[2], p.j_ib_sil[3]))
    logline(@sprintf("   Thouless-Valatin MOI (J_s, J_i, J_l) = (%.4f, %.4f, %.4f) hbar^2/MeV [J_i > J_s, J_l]",
                     p.j_tv_sil[1], p.j_tv_sil[2], p.j_tv_sil[3]))

    logline("\n1. Locked-Constraint 3D Triaxial NL3+TMR RHB Surface for 134Pr (Z=59, N=75, N_sh=8):")
    logline(@sprintf("   %-16s | %5s | %11s | %6s | %6s | %6s | %11s | %7s | %7s | %8s",
                     "Config", "Iters", "E_tot(MeV)", "B/A", "beta", "gam", "Δp/Δn (MeV)", "∫ρ_s/A", "SeaGap", "MaxSchur"))

    ws8 = build_triaxial_3d_workspace(134; N_sh = 8, N_B = 16, N_1d = 22, use_gpu = CUDA.functional())
    pts = [
        ("134Pr_unconstr", nothing, 0.0,  0.0,    0.0,   0.20, 27.0, false),
        ("134Pr_b20_g00",  0.20,    0.0,  1.2e-4, 8e-6,  0.20,  0.0, false),
        ("134Pr_b20_g15",  0.20,    15.0, 1.2e-4, 8e-6,  0.20, 15.0, true),
        ("134Pr_b20_g30",  0.20,    30.0, 1.2e-4, 8e-6,  0.20, 30.0, true),
        ("134Pr_b20_g45",  0.20,    45.0, 1.2e-4, 8e-6,  0.20, 45.0, true),
        ("134Pr_b20_g60",  0.20,    60.0, 1.2e-4, 8e-6,  0.20, 60.0, true),
    ]
    sols = Any[]
    prev_f = nothing
    for (nm, bet, gam, c2, caug, bseed, gseed, warm) in pts
        sol = solve_triaxial_3d_nl3_tmr(nm, 59, 75; N_sh = 8, N_B = 16, N_1d = 22,
                                        beta_target = bet, gamma_deg_target = gam,
                                        beta_seed = bseed, gamma_seed = gseed,
                                        C2 = c2, c_aug = caug,
                                        max_iter = 140, tol = 1e-5,
                                        block_h11 = true, use_ln = true,
                                        ws_ctx = ws8, init_fields = (warm ? prev_f : nothing))
        prev_f = sol.fields
        push!(sols, sol)
        logline(@sprintf("   %-16s | %5d | %11.3f | %6.3f | %6.4f | %5.1f° | %5.3f/%5.3f | %7.5f | %7.2f | %8.2e",
                         sol.name, sol.iters, sol.E_tot, sol.B_per_A, sol.beta, sol.gamma_deg,
                         sol.delta_p_ln, sol.delta_n_ln, sol.krein_ratio, sol.sea_min, sol.max_schur))
        @assert abs(sol.int_rp - 59.0) < 1e-6 && abs(sol.int_rn - 75.0) < 1e-6
        @assert sol.sym_leak == 0.0 && sol.max_schur < 1e-9 && 0.0 < sol.krein_ratio < 1.0
    end

    e_g0 = sols[2].E_tot; e_g30 = sols[4].E_tot; e_g60 = sols[6].E_tot
    logline(@sprintf("   Triaxial PES at beta~0.20: E(30°)-E(0°)=%+.3f MeV | E(60°)-E(0°)=%+.3f MeV",
                     e_g30 - e_g0, e_g60 - e_g0))

    # 2. Doubled-Real D_{2h} Krein-Cayley GB10 CRT Retraction
    run_gb10_d2h_crt_check(sols[4], logline)

    # 3. Krein-Cayley Riccati Evolution Across the Bruhat Horizon
    logline("\n3. Krein-Cayley Riccati Evolution Across the Bruhat Horizon (det(1 + Z) -> 0):")
    eta4 = Diagonal([1.0, 1.0, -1.0, -1.0])
    Theta = [0.0 1.0 0.0 0.0;
            -1.0 0.0 0.0 0.0;
             0.0 0.0 0.0 0.4;
             0.0 0.0 -0.4 0.0]
    @assert norm(Theta' * eta4 + eta4 * Theta) < 1e-15
    Z = zeros(Float64, 4, 4)
    dt = 0.005
    min_det_1pZ = Inf
    max_krein_err = 0.0
    for _ in 1:400
        rhs(Zm) = -0.5 .* (Theta .+ Zm * Theta .- Theta * Zm .- Zm * Theta * Zm)
        k1 = rhs(Z); k2 = rhs(Z .+ 0.5 * dt .* k1); k3 = rhs(Z .+ 0.5 * dt .* k2); k4 = rhs(Z .+ dt .* k3)
        Z = Z .+ (dt / 6.0) .* (k1 .+ 2.0 .* k2 .+ 2.0 .* k3 .+ k4)
        d1p = abs(det(I + Z))
        min_det_1pZ = min(min_det_1pZ, d1p)
        if d1p > 1e-6
            U = (I - Z) / (I + Z)
            max_krein_err = max(max_krein_err, norm(U' * eta4 * U - eta4))
        end
    end
    logline(@sprintf("   RK4 Riccati (t=0..2.0): min|det(1+Z)|=%.3e | max||U^T η U - η||=%.3e",
                     min_det_1pZ, max_krein_err))
    @assert max_krein_err < 1e-12

    # -----------------------------------------------------------------------
    # Stage 2: 100% Real-Symmetric 2-QP Triaxial PRM (I = 9..22 on GB10 GPU)
    # -----------------------------------------------------------------------
    if !isfile(STAGE2_REP)
        run_pr134_chiral_suite()
    end
    @assert occursin("ALL_134PR_CHIRAL_DOUBLET_CHECKS_PASSED", read(STAGE2_REP, String))

    spins = collect(9:22)
    prm_sols = solve_triaxial_prm_2p_sweep(
        spins, I_tot -> pr134_hydro_A(p.J0_inv_micro, p.gamma_micro, I_tot; cap_alpha = p.cap_alpha),
        p.gamma_micro, p.kappa_micro, -p.kappa_micro, p.g_np_micro;
        k = 2, use_gpu = :auto,
    )
    prm_by_I = Dict(s.I_tot => s for s in prm_sols)
    mean_prm_ms = sum(s.solve_ms for s in prm_sols) / length(prm_sols)
    dE_win = [(prm_by_I[I].energies[2] - prm_by_I[I].energies[1]) * 1000.0 for I in 13:16]
    @assert minimum(dE_win) <= 50.0 && maximum(dE_win) <= 100.0
    if prm_sols[1].backend != "CPU-LAPACK"
        @assert mean_prm_ms < 20.0
    end

    # Tonev DSAM lifetimes at I = 14
    kin = compute_dsam_recoil_kinematics(; E_beam_MeV = 87.0, target = MAT_SN119, stopper = MAT_TA181)
    tau14 = let s = prm_by_I[14], sm1 = prm_by_I[13], sm2 = prm_by_I[12]
        t_m1_1 = pr134_transitions(s, 1, sm1, 1, p); t_m1_2 = pr134_transitions(s, 1, sm1, 2, p)
        t_e2_1 = pr134_transitions(s, 1, sm2, 1, p); t_e2_2 = pr134_transitions(s, 1, sm2, 2, p)
        r = 1.7584e13 * (s.energies[1] - sm1.energies[1])^3 * t_m1_1.BM1_muN2 +
            (s.energies[1] > sm1.energies[2] ? 1.7584e13 * (s.energies[1] - sm1.energies[2])^3 * t_m1_2.BM1_muN2 : 0.0) +
            1.223e9 * (s.energies[1] - sm2.energies[1])^5 * t_e2_1.BE2_efm4 +
            (s.energies[1] > sm2.energies[2] ? 1.223e9 * (s.energies[1] - sm2.energies[2])^5 * t_e2_2.BE2_efm4 : 0.0)
        1.0e12 / r
    end
    @assert 0.05 <= tau14 <= 1.25

    logline("\n[Stage 2] 100% Real-Symmetric 2-QP Triaxial PRM (I = 9..22, GB10 GPU):")
    logline(@sprintf("   Backend=%s | mean solve time = %.2f ms/spin (< 20 ms) | dE(13..16) = [%.1f, %.1f] keV",
                     prm_sols[1].backend, mean_prm_ms, minimum(dE_win), maximum(dE_win)))
    logline(@sprintf("   Chiral splittings (13+,14+,15+,16+) = (%.1f, %.1f, %.1f, %.1f) keV | Tonev DSAM tau(14+) = %.3f ps (F=%.4f)",
                     dE_win[1], dE_win[2], dE_win[3], dE_win[4], tau14, dsam_attenuation_F(tau14, kin)))

    # -----------------------------------------------------------------------
    # Stage 3: SVD-Free Robledo Pfaffian + Ozaki-II 3D AMP+GCM Verification
    # -----------------------------------------------------------------------
    if !isfile(STAGE3_REP)
        error("Missing Stage 3 report at $STAGE3_REP; run pr134_stage3_amp_gcm_gb10.jl first")
    end
    stage3_txt = read(STAGE3_REP, String)
    @assert occursin("ALL_PR134_STAGE3_AMP_GCM_CHECKS_PASSED", stage3_txt)

    pf_chk = verify_robledo_pfaffian_api(; verbose = false)
    # Live SVD-free Ozaki-II CRT (num_moduli=16, tol=1e-15) rank-2 AMP+GCM whitening check
    N_amp_cpu, _, _ = make_psd_singular_norm(12, 2; lam_min = 0.3, seed = 54)
    P_amp_ref = independent_spectral_projector(N_amp_cpu)
    res_amp = gb10_singular_invsqrt(CuMatrix{Float64}(N_amp_cpu); use_crt = true, num_moduli = 16,
                                    min_dim = 1, tol = 1e-15, polish_iters = 3,
                                    P_ref = CuMatrix{Float64}(P_amp_ref))
    @assert res_amp.ref_rel_err <= 1e-15 && res_amp.proj_idem <= 1e-15

    # Extract Stage 3 max RelWhiten from report
    rel_matches = [parse(Float64, m.captures[1]) for m in eachmatch(r"\|\s+[0-9.]+\s+\|\s+([0-9.e+-]+)\s+\|\s+[0-9.e+-]+\s+\|\s+[0-9.e+-]+\s+\|\s+[0-9.e+-]+$", stage3_txt; overlap = false)]
    max_s3_rel = isempty(rel_matches) ? res_amp.ref_rel_err : maximum(rel_matches)

    logline("\n[Stage 3] SVD-Free 3D TAC + Robledo Pfaffian + Ozaki-II AMP+GCM (Zero dgesdd/svd/eigen(N)):")
    logline(@sprintf("   Robledo Pfaffian (`krein_real_tensor_bridge.jl`): Pf^2=det %.2e | Bogoliubov |ov|^2=det %.2e",
                     pf_chk.max_pf_sq_err, pf_chk.max_onishi_sq_err))
    logline(@sprintf("   Live Ozaki-II CRT (num_moduli=16) whitening: ||WNW-P_kept||/||P_kept|| = %.3e | Stage 3 I=9..22 report verified (ALL_PR134_STAGE3_AMP_GCM_CHECKS_PASSED)",
                     res_amp.ref_rel_err))

    # -----------------------------------------------------------------------
    # Stage 4: Majorana Stellar, Chiral Aplanarity chi_Maj & Berry Holonomy pi
    # -----------------------------------------------------------------------
    logline("\n4. Majorana Stellar & Platonic Constellation Diagnostics (J=2 Quadrupole + Chiral Oscillation):")
    for sol in sols[2:6]
        gam_rad = deg2rad(sol.gamma_deg)
        s_g = sin(gam_rad) / sqrt(2.0)
        cK = ComplexF64[s_g, 0.0, cos(gam_rad), 0.0, s_g]
        ms = majorana_stars(2, cK)
        mp = constellation_multipoles(ms.stars_S2)
        logline(@sprintf("   %-14s (γ=%5.1f°): shape=%-24s | T2=%.4f, T3=%.4f, T4=%.4f | k=%d",
                         sol.name, sol.gamma_deg, string(mp.shape), mp.T2, mp.T3, mp.T4, mp.k_anticoherent))
    end

    logline("\n   Dynamic Chiral-Tetrahedral Oscillation Path (α ∈ [0, 1]):")
    c_ax = ComplexF64[0.0, 0.0, 1.0, 0.0, 0.0]
    c_tet = ComplexF64[-1.0, 0.0, sqrt(2.0), 0.0, 1.0] ./ 2.0
    for alpha in (0.0, 0.25, 0.50, 0.75, 1.0)
        c_mix = (1.0 - alpha) .* c_ax .+ alpha .* (1.0im .* c_tet)
        c_mix ./= norm(c_mix)
        ms = majorana_stars(2, c_mix)
        mp = constellation_multipoles(ms.stars_S2)
        roots_p = antipodal_parity_stars(ms.roots)
        logline(@sprintf("   α=%.2f: shape=%-24s | T2=%.4f, T3=%.4f, T4=%.4f | k=%d | dipole=%.4f",
                         alpha, string(mp.shape), mp.T2, mp.T3, mp.T4, mp.k_anticoherent, ms.dipole_norm))
        @assert length(roots_p) == 4
    end

    # Permutation-invariant Majorana aplanarity chi_Maj(I) in chiral window I=13..16 & Berry phase pi
    ap_planar = majorana_aplanarity([(cos(a), 0.0, sin(a)) for a in range(0.0, 1.8 * pi; length = 6)])
    @assert ap_planar.chi_Maj < 1e-25 && ap_planar.is_planar
    chi_win = Float64[]
    for I_s in 13:16
        s = prm_by_I[I_s]
        psi_mat = reshape(s.vecs_full[:, 1], s.NV, s.Iop.N)
        norms2 = [dot(@view(psi_mat[iv, :]), @view(psi_mat[iv, :])) for iv in 1:s.NV]
        iv_dom = argmax(norms2)
        cK_dom = ComplexF64.(psi_mat[iv_dom, :] ./ sqrt(max(norms2[iv_dom], 1e-24)))
        ap = majorana_aplanarity(Float64(I_s), cK_dom)
        @assert ap.chi_Maj > 0.0
        push!(chi_win, ap.chi_Maj)
    end
    s15 = prm_by_I[15]
    n_loop = 256
    prm_loop = [cos(pi * (m - 1) / n_loop) .* ComplexF64.(s15.vecs_full[:, 1]) .+
                sin(pi * (m - 1) / n_loop) .* ComplexF64.(s15.vecs_full[:, 2]) for m in 1:n_loop]
    hol_prm = chiral_berry_holonomy(prm_loop)
    hol_qgt = chiral_berry_holonomy(n_theta = 128, radius = 1.0, mass_reg = 1e-4, n_grid = 25, n_rad = 32, n_ang = 64)
    @assert abs(hol_prm.gamma_berry - pi) < 1e-12 && hol_prm.z2_sign == -1
    @assert abs(hol_qgt.gamma_berry - pi) < 1e-12

    logline("\n[Stage 4] Permutation-Invariant Majorana Aplanarity & Berry Phase Holonomy:")
    logline(@sprintf("   Planar great-circle chi_Maj = %.2e | Chiral window (I=13..16) chi_Maj = (%.4f, %.4f, %.4f, %.4f) (> 0)",
                     ap_planar.chi_Maj, chi_win[1], chi_win[2], chi_win[3], chi_win[4]))
    logline(@sprintf("   Planar-barrier Berry holonomy: PRM I=15+ gamma_Berry = %.12f rad (z2_sign=%d) | QGT Stokes=%.6f (RS_excess=%.2e)",
                     hol_prm.gamma_berry, hol_prm.z2_sign, hol_qgt.qgt_omega_integral, hol_qgt.max_robertson_schrodinger_excess))

    # -----------------------------------------------------------------------
    # Stage 5: Canonical Lean 4 / CPC Verification Summary
    # -----------------------------------------------------------------------
    logline("\n[Stage 5] Lean 4 Owner Modules & CPC Alignment:")
    logline("   Stages 1-5 formalized in: TriaxialPRMRealD2Bridge, SymmetryAdaptedCayleyMetriplectic,")
    logline("   RelativisticNambuPeirceKreinRHB, DiracNumerovGcmWhitening, DrazinCoupledWhiteningBridge,")
    logline("   Pr134ChiralTriadMajoranaBridge, MajoranaSpinCoherentVietaBridge, FiveGradedTransferSumRules.")
    logline(@sprintf("Runtime: %.2f s", time() - t0))
    logline("\nPR134_FULL_ANALYSIS_COMPLETED")
    mkpath(dirname(PR134_FULL_REPORT))
    write(PR134_FULL_REPORT, join(lines, "\n") * "\n")
    println("Saved report to: ", PR134_FULL_REPORT)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
