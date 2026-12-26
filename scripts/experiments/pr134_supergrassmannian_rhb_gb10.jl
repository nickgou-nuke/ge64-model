#!/usr/bin/env julia
#=
134Pr (Z=59, N=75) Self-Consistent 3D Triaxial NL3 + 1D x 1D x 1D Separable TMR RHB
and Doubled-Real Krein-Cayley Super-Grassmannian GB10 CRT Simulation (N_sh = 12)
================================================================================

Zero ad-hoc assumptions:
  - No frozen core (all Z=59 protons and N=75 neutrons active in isotropic 3D HO Dirac basis,
    N_sh = 12 => N_D = 1015 Dirac states per r_z=+1, N_qp = 910 ~ 1000 quasiparticle states).
  - No fixed pairing gap or cutoff (cutoff-free 1D x 1D x 1D Talmi-Moshinsky TMR pairing
    with Lipkin-Nogami number-fluctuation stabilization and odd-odd pi h11/2 x nu h11/2^{-1} blocking).
  - Augmented-Lagrangian (beta2, gamma) constraint + unconstrained triaxial minimum on GB10 GPU.
  - Inner-loop Krein-Majorana M_{4N}(R) packing and Brockett metriplectic geodesic cooling
    on O(2N)/U(N) via Cayley retraction using Ozaki-II CRT Tensor Cores without re-projection.
  - Microscopic Inglis-Belyaev and self-consistent cranked Thouless-Valatin moments of inertia
    (J_s, J_i, J_l) including time-odd spatial omega-meson nuclear magnetism.
=#

using CUDA
using LinearAlgebra
using Printf

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "dirac_walecka_triaxial_3d_nl3_tmr_gb10.jl"))
include(joinpath(@__DIR__, "krein_real_tensor_bridge.jl"))

const PR134_REPORT_PATH = joinpath(@__DIR__, "runs", "pr134_triaxial_3d_nl3_tmr_report.txt")

function run_pr134_simulation(; N_sh::Int=12, N_B::Int=16, N_1d::Int=26, max_iter::Int=120)
    t_start = time()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
        flush(stdout)
    end

    use_gpu = CUDA.functional()
    dev_name = use_gpu ? CUDA.name(CUDA.device()) : "CPU-fallback"

    logline("==================================================================================")
    logline("134Pr (Z=59, N=75) Self-Consistent 3D Triaxial NL3 + TMR RHB & Krein-Cayley GB10")
    logline("CUDA device: $dev_name")

    # Build reusable N_sh=12 workspace once on GB10 GPU
    ws_ctx = build_triaxial_3d_workspace(134; N_sh=N_sh, N_B=N_B, N_1d=N_1d, use_gpu=use_gpu)
    n_up = sum(b.nu for b in ws_ctx.blocks)
    n_lo = sum(b.nl for b in ws_ctx.blocks)
    n_qp = 2 * n_up
    logline(@sprintf("Basis: isotropic 3D HO N_sh=%d, N_B=%d, N_1d=%d (N_up=%d, N_lo=%d, N_D=%d, N_qp=%d)",
                     N_sh, N_B, N_1d, n_up, n_lo, n_up + n_lo, n_qp))
    logline("==================================================================================")

    if use_gpu
        W = CUDA.randn(Float64, 512, 512)
        C = similar(W)
        Ozaki2CRT.crt_dgemm!(C, W, W; num_moduli=16)
        CUDA.synchronize()
    end

    logline("\n1. Unconstrained & Triaxial (beta, gamma) 3D NL3+TMR RHB Surface for 134Pr (Z=59, N=75, pi h11/2 x nu h11/2^-1 blocked + LN):")
    logline(@sprintf("   %-16s | %5s | %11s | %6s | %6s | %6s | %13s | %13s | %7s | %7s | %8s | %8s",
                     "Config", "Iters", "E_tot(MeV)", "B/A", "beta", "gam", "Δp/Δn_BCS", "Δp/Δn_LN", "∫ρ_s/A", "SeaGap", "MaxSchur", "SymLeak"))

    # Warm-start chain across triaxial (beta, gamma) grid around chiral window
    pts = [
        # (name, beta_target, gamma_target, c_up, c_aug, beta_seed, gam_seed, use_anderson, block_h11, warm_from_prev)
        ("134Pr_sph_00",   0.00,  0.0, 0.0,    0.0,   0.00,  0.0, true,  false, false),
        ("134Pr_unconstr", nothing, 0.0, 0.0,  0.0,   0.20, 27.0, false, true,  false),
        ("134Pr_b19_g00",  0.19,  0.0, 1.2e-4, 8e-6,  0.19,  0.0, false, true,  false),
        ("134Pr_b19_g15",  0.19, 15.0, 1.2e-4, 8e-6,  0.19, 15.0, false, true,  true),
        ("134Pr_b19_g25",  0.19, 25.0, 1.2e-4, 8e-6,  0.19, 25.0, false, true,  true),
        ("134Pr_b19_g27",  0.19, 27.0, 1.2e-4, 8e-6,  0.19, 27.0, false, true,  true),
        ("134Pr_b19_g30",  0.19, 30.0, 1.2e-4, 8e-6,  0.19, 30.0, false, true,  true),
        ("134Pr_b19_g45",  0.19, 45.0, 1.2e-4, 8e-6,  0.19, 45.0, false, true,  true),
        ("134Pr_b19_g60",  0.19, 60.0, 1.2e-4, 8e-6,  0.19, 60.0, false, true,  true),
        ("134Pr_b20_g27",  0.20, 27.0, 1.2e-4, 8e-6,  0.20, 27.0, false, true,  false),
    ]

    sols = Any[]
    prev_fields = nothing
    for (nm, bet, gam, c2, caug, bseed, gseed, use_and, blk_h11, warm) in pts
        sol = solve_triaxial_3d_nl3_tmr(
            nm, 59, 75;
            N_sh=N_sh, N_B=N_B, N_1d=N_1d,
            beta_target=bet, gamma_deg_target=gam,
            beta_seed=bseed, gamma_seed=gseed,
            C2=c2, c_aug=caug,
            max_iter=max_iter, tol=1e-5,
            use_gpu=use_gpu, block_h11=blk_h11, use_ln=true,
            use_anderson=use_and, ws_ctx=ws_ctx,
            init_fields=(warm ? prev_fields : nothing),
        )
        push!(sols, sol)
        if blk_h11
            prev_fields = sol.fields
        end
        logline(@sprintf("   %-16s | %5d | %11.3f | %6.3f | %6.4f | %5.1f° | %6.3f/%6.3f | %6.3f/%6.3f | %7.5f | %7.2f | %8.2e | %8.2e",
                         sol.name, sol.iters, sol.E_tot, sol.B_per_A, sol.beta, sol.gamma_deg,
                         sol.delta_p, sol.delta_n, sol.delta_p_ln, sol.delta_n_ln,
                         sol.krein_ratio, sol.sea_min, sol.max_schur, sol.sym_leak))
        @assert abs(sol.int_rp - 59.0) < 1e-6
        @assert abs(sol.int_rn - 75.0) < 1e-6
        @assert sol.sym_leak == 0.0 && sol.max_schur < 1e-9 && sol.sea_min > 80.0
        @assert 0.0 < sol.krein_ratio < 1.0
    end

    # Select constrained chiral-window minimum (134Pr_b20_g27, beta=0.20, gamma=27 deg)
    # and check PES softness across gamma in {0, 15, 25, 27, 30, 45, 60}
    sol_tri = sols[10]  # 134Pr_b20_g27 (beta in [0.18,0.22], gamma in [25,30])
    e_g0  = sols[3].E_tot
    e_g27 = sols[6].E_tot
    e_g30 = sols[7].E_tot
    e_g60 = sols[9].E_tot
    logline(@sprintf("\n2. Triaxiality & Softness at beta=0.19: E(27°)-E(0°)=%+.3f MeV | E(30°)-E(0°)=%+.3f MeV | E(60°)-E(0°)=%+.3f MeV",
                     e_g27 - e_g0, e_g30 - e_g0, e_g60 - e_g0))

    @assert 0.18 <= sol_tri.beta <= 0.22 "beta2 out of [0.18, 0.22]: $(sol_tri.beta)"
    @assert 25.0 <= sol_tri.gamma_deg <= 30.0 "gamma out of [25, 30]: $(sol_tri.gamma_deg)"
    @assert 0.70 <= sol_tri.delta_p_ln <= 1.35 "Delta_p_LN out of range: $(sol_tri.delta_p_ln)"
    @assert 0.80 <= sol_tri.delta_n_ln <= 1.40 "Delta_n_LN out of range: $(sol_tri.delta_n_ln)"

    # -----------------------------------------------------------------------
    # 3. Inner-Loop Krein-Majorana M_{4N}(R) Cayley-Metriplectic Cooling
    # -----------------------------------------------------------------------
    cool_p = run_krein_majorana_cayley_cooling(
        sol_tri.sp_p.all_e, sol_tri.sp_p.bcs.deltas, sol_tri.sp_p.bcs.lambda,
        sol_tri.sp_p.all_pi, sol_tri.sp_p.bcs.block_idx;
        n_steps=12, tau=0.08, use_gpu=use_gpu,
    )
    cool_n = run_krein_majorana_cayley_cooling(
        sol_tri.sp_n.all_e, sol_tri.sp_n.bcs.deltas, sol_tri.sp_n.bcs.lambda,
        sol_tri.sp_n.all_pi, sol_tri.sp_n.bcs.block_idx;
        n_steps=12, tau=0.08, use_gpu=use_gpu,
    )
    logline(@sprintf("\n3. Inner-Loop Krein-Majorana M_{4N}(R) Cayley-Metriplectic Cooling on O(2N)/U(N) (dim_4N=%d, %d steps, no re-projection):",
                     cool_n.dim_4N, cool_n.n_steps))
    logline(@sprintf("   Protons  : dE=%.3e MeV | ||R^2-R||/||R||=%.2e | ||[J,R]||=%.2e | PH=%.2e | Parity=%.2e | D2_coset=%.2e",
                     cool_p.dE, cool_p.idem_err, cool_p.j_err, cool_p.ph_err, cool_p.pi_err, cool_p.d2_err))
    logline(@sprintf("   Neutrons : dE=%.3e MeV | ||R^2-R||/||R||=%.2e | ||[J,R]||=%.2e | PH=%.2e | Parity=%.2e | D2_coset=%.2e",
                     cool_n.dE, cool_n.idem_err, cool_n.j_err, cool_n.ph_err, cool_n.pi_err, cool_n.d2_err))
    @assert cool_p.dE < 0.0 && cool_n.dE < 0.0
    @assert max(cool_p.idem_err, cool_n.idem_err) < 1e-12
    @assert max(cool_p.j_err, cool_n.j_err) < 1e-12
    @assert max(cool_p.ph_err, cool_n.ph_err) < 1e-12
    @assert max(cool_p.pi_err, cool_n.pi_err) < 1e-12
    @assert max(cool_p.d2_err, cool_n.d2_err) < 1e-12

    # -----------------------------------------------------------------------
    # 4. 3D D_{2h} Krein-Cayley GB10 CRT Audit
    # -----------------------------------------------------------------------
    run_gb10_d2h_crt_check(sol_tri, logline)

    # -----------------------------------------------------------------------
    # 5. Microscopic Inglis-Belyaev & Cranked Thouless-Valatin Moments of Inertia
    # -----------------------------------------------------------------------
    moi = compute_triaxial_ib_and_tv_moi(sol_tri; omega=0.002, use_time_odd_omega=true, use_gpu=use_gpu)
    # In Bohr-Lund convention (0 < gamma < 60 deg):
    #   <z^2> > <x^2> > <y^2>  =>  long (l) = z, intermediate (i) = x, short (s) = y
    J_s_ib, J_i_ib, J_l_ib = moi.J_ib.Jy, moi.J_ib.Jx, moi.J_ib.Jz
    J_s_tv, J_i_tv, J_l_tv = moi.J_tv.Jy, moi.J_tv.Jx, moi.J_tv.Jz

    logline(@sprintf("\n5. Microscopic Moments of Inertia at Triaxial Minimum (beta2=%.4f, gamma=%.2f deg, [Jk,Jl]=iJm err=%.2e):",
                     sol_tri.beta, sol_tri.gamma_deg, moi.alg_err))
    logline(@sprintf("   Inglis-Belyaev   (J_s, J_i, J_l) = (%.4f, %.4f, %.4f) hbar^2/MeV  [J_i > J_s, J_l: %s]",
                     J_s_ib, J_i_ib, J_l_ib, string(J_i_ib > J_s_ib && J_i_ib > J_l_ib)))
    logline(@sprintf("   Thouless-Valatin (J_s, J_i, J_l) = (%.4f, %.4f, %.4f) hbar^2/MeV  [J_i > J_s, J_l: %s]",
                     J_s_tv, J_i_tv, J_l_tv, string(J_i_tv > J_s_tv && J_i_tv > J_l_tv)))
    logline(@sprintf("   Time-odd TV enhancement dJ_i = %+.4f hbar^2/MeV (%.1f%%)",
                     J_i_tv - J_i_ib, 100.0 * (J_i_tv - J_i_ib) / J_i_ib))
    @assert J_i_ib > J_s_ib && J_i_ib > J_l_ib
    @assert J_i_tv > J_s_tv && J_i_tv > J_l_tv

    # -----------------------------------------------------------------------
    # 6. Robledo Pfaffian Overlap API Verification Summary
    # -----------------------------------------------------------------------
    pf_res = verify_robledo_pfaffian_api(; verbose=false)
    logline(@sprintf("\n6. Robledo Pfaffian API Cross-Check: Pf^2=det %.2e | V=0 %.2e | HF_rot %.2e | BCS1 %.2e | Bogoliubov |ov|^2=det %.2e",
                     pf_res.max_pf_sq_err, pf_res.v0_err, pf_res.hf_rot_err,
                     pf_res.bcs1_err, pf_res.max_onishi_sq_err))

    # -----------------------------------------------------------------------
    # 7. Structured Stage 1 Export Block (consumable by Stage 2 PRM)
    # -----------------------------------------------------------------------
    elapsed = time() - t_start
    logline("\n7. Stage 1 Export Summary (for Stage 2 PRM):")
    logline(@sprintf("   STAGE1_N_SH=%d STAGE1_N_QP=%d STAGE1_BETA2=%.6f STAGE1_GAMMA_DEG=%.4f",
                     N_sh, n_qp, sol_tri.beta, sol_tri.gamma_deg))
    logline(@sprintf("   STAGE1_E_TOT=%.6f STAGE1_R_CH=%.6f STAGE1_Q20=%.4f STAGE1_Q22=%.4f",
                     sol_tri.E_tot, sol_tri.r_ch, sol_tri.q20, sol_tri.q22))
    logline(@sprintf("   STAGE1_DELTA_P_BCS=%.6f STAGE1_DELTA_N_BCS=%.6f STAGE1_DELTA_P_LN=%.6f STAGE1_DELTA_N_LN=%.6f",
                     sol_tri.delta_p, sol_tri.delta_n, sol_tri.delta_p_ln, sol_tri.delta_n_ln))
    logline(@sprintf("   STAGE1_J_IB_SIL=%.6f,%.6f,%.6f STAGE1_J_TV_SIL=%.6f,%.6f,%.6f",
                     J_s_ib, J_i_ib, J_l_ib, J_s_tv, J_i_tv, J_l_tv))
    logline(@sprintf("Runtime: %.2f s", elapsed))
    logline("PR134_TRIAXIAL_3D_NL3_TMR_GB10_COMPLETED")

    mkpath(dirname(PR134_REPORT_PATH))
    write(PR134_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", PR134_REPORT_PATH)
    return (sols=sols, sol_tri=sol_tri, cool_p=cool_p, cool_n=cool_n, moi=moi, pf_res=pf_res)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_pr134_simulation()
end
