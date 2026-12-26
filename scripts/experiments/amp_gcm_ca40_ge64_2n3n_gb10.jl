#!/usr/bin/env julia
#=
Live 64Ge (40Ca core, fp+0g9/2, N=60, A_val=24) Chiral NN+2n3n 3D AMP + Octupole GCM:
Comparing NN+2n3n (`Ge64_Ca40core_chiEFT_2n3n.snt`) against NN-only (`Ge64_Ca40core_chiEFT.snt`)
across SVD/Eigen Hill-Wheeler vs GB10 Ozaki-II INT8 CRT Whitening and GPU FP64.
=#

using CUDA
using LinearAlgebra
using Printf
using Serialization

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

const REPORT_PATH = joinpath(@__DIR__, "runs", "ca40_ge64_2n3n_amp_gcm_report.txt")

function solve_constrained_octupole_grassmann(H::SparseH, Q30::Matrix{Float64},
                                              C_start::Matrix{ComplexF64}, lam3::Float64;
                                              n_iter::Int=220, step::Float64=0.02)
    C = copy(C_start)
    for _ in 1:n_iter
        rho = C * C'
        F = ComplexF64.(slater_fock_matrix(H, real.(rho)) .- lam3 .* Q30)
        G = (I - rho) * (F * C)
        C_new = Matrix(qr(C .- step .* G).Q)
        if norm(G) < 1e-7
            C = C_new
            break
        end
        C = C_new
    end
    return C
end

function compare_channel(logline, label::String, Nmat::Matrix{ComplexF64}, Hmat::Matrix{ComplexF64};
                         norm_cut::Float64=1e-5)
    s_svd = solve_hill_wheeler(Nmat, Hmat; norm_cut=norm_cut)
    s_crt = solve_hill_wheeler_ozaki(Nmat, Hmat; norm_cut=norm_cut, tol=1e-12,
                                     use_gpu=true, use_crt=true, num_moduli=16, min_dim=1)
    s_fp  = solve_hill_wheeler_ozaki(Nmat, Hmat; norm_cut=norm_cut, tol=1e-12,
                                     use_gpu=true, use_crt=false)

    n = size(Nmat, 1)
    E_svd = s_svd.evals[1]
    E_crt = s_crt.evals[1]
    E_fp  = s_fp.evals[1]
    dE_crt = abs(E_crt - E_svd)
    dE_fp  = abs(E_fp - E_svd)

    c_crt = s_crt.vecs[:, 1]
    hw_res = norm(s_crt.W * (Hmat * c_crt - E_crt * (Nmat * c_crt))) / max(1.0, abs(E_crt) * norm(c_crt))

    logline(@sprintf("  %-12s (dim=%2d, kept=%2d/%2d) | E_svd=%11.5f | E_crt=%11.5f (|dE|=%.2e) | |dE_fp64|=%.2e | WNW-P=%.2e P^2-P=%.2e HWres=%.2e",
                     label, n, length(s_crt.evals), length(s_svd.evals),
                     E_svd, E_crt, dE_crt, dE_fp, s_crt.wnw_p_err, s_crt.proj_idem, hw_res))
    return s_svd, s_crt, s_fp, dE_crt, hw_res
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    t0 = time()
    logline("==================================================================================")
    logline("Live 64Ge (40Ca core, fp+0g9/2, N=60, A_val=24) Chiral NN+2n3n 3D AMP+GCM")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    snt_2n3n = "/home/goutev/ge64-model/Ge64_Ca40core_chiEFT_2n3n.snt"
    rho_3n = real.(deserialize("/home/goutev/ge64-model/runs/64Ge/hfb_ca40_3n_rho.jls"))
    data = load_snt_mscheme(snt_2n3n; A_target=64)
    H = build_sparse_H(data)
    Jops = build_J_operators(data)
    Pi_op = build_parity_operator(data)
    grid = build_euler_grid(data, Jops; n_alpha=12, n_beta=14, n_gamma=12)

    C_seed = solve_constrained_octupole_slater(H, zeros(60, 60), extract_slater_orbitals(rho_3n, 24), 0.0; n_iter=150)
    C0 = solve_constrained_octupole_grassmann(H, zeros(60, 60), C_seed, 0.0; n_iter=240)
    rho0 = real.(C0 * C0')
    E_hf0 = real(slater_two_body_energy(H, C0 * C0'))

    occ_p_f7 = sum(rho0[m, m] for m in data.orb_to_morbs[1])
    occ_n_f7 = sum(rho0[m, m] for m in data.orb_to_morbs[6])
    occ_p_g9 = sum(rho0[m, m] for m in data.orb_to_morbs[5])
    occ_n_g9 = sum(rho0[m, m] for m in data.orb_to_morbs[10])

    logline(@sprintf("  Interaction = %s | Sparse H TBMEs = %d | E_HF = %.5f MeV", basename(snt_2n3n), length(H.v), E_hf0))
    logline(@sprintf("  Static HF occ: <n_p(0f7/2)>=%.4f, <n_n(0f7/2)>=%.4f | <n_p(0g9/2)>=%.4f, <n_n(0g9/2)>=%.4f",
                     occ_p_f7, occ_n_f7, occ_p_g9, occ_n_g9))

    Q2_p = build_multipole_operators(data, 2, 64; e_p=1.0, e_n=0.0)
    Q2_n = build_multipole_operators(data, 2, 64; e_p=0.0, e_n=1.0)
    Q3_p = build_multipole_operators(data, 3, 64; e_p=1.0, e_n=0.0)
    Q3_n = build_multipole_operators(data, 3, 64; e_p=0.0, e_n=1.0)
    Q3_is = [Q3_p[m] .+ Q3_n[m] for m in 1:7]
    Q30_op = real.(0.5 .* (Q3_is[4] .+ Q3_is[4]'))

    ker_pos_p = compute_amp_gcm_kernels([C0], H, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_p)
    ker_pos_n = compute_amp_gcm_kernels([C0], H, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_n)

    C_oct1 = solve_constrained_octupole_grassmann(H, Q30_op, C0, 0.035; n_iter=200)
    C_oct2 = solve_constrained_octupole_grassmann(H, Q30_op, C_oct1, 0.075; n_iter=200)
    basis3 = [C0, C_oct1, C_oct2]

    ker_gp = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [0, 3]; parity=+1, need_parity_mix=true, Q3=Q3_p, pi_Q_source=+1)
    ker_gn = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [0, 3]; parity=+1, need_parity_mix=true, Q3=Q3_n, pi_Q_source=+1)
    ker_gm = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [3]; parity=-1, need_parity_mix=true)

    logline("\n--- Projected Hill-Wheeler Channels: SVD vs GB10 Ozaki-II CRT vs GPU FP64 ---")
    s0_svd, s0_crt, _, de0, hw0 = compare_channel(logline, "AMP 0+_1", ker_pos_p.Nmat[0], ker_pos_p.Hmat[0]; norm_cut=1e-5)
    s2_svd, s2_crt, _, de2, hw2 = compare_channel(logline, "AMP 2+_1", ker_pos_p.Nmat[2], ker_pos_p.Hmat[2]; norm_cut=1e-5)
    s4_svd, s4_crt, _, de4, hw4 = compare_channel(logline, "AMP 4+_1", ker_pos_p.Nmat[4], ker_pos_p.Hmat[4]; norm_cut=1e-5)
    g0_svd, g0_crt, _, deg0, hwg0 = compare_channel(logline, "GCM 0+_1", ker_gp.Nmat[0], ker_gp.Hmat[0]; norm_cut=1e-6)
    g3_svd, g3_crt, _, deg3, hwg3 = compare_channel(logline, "GCM 3-_1", ker_gm.Nmat[3], ker_gm.Hmat[3]; norm_cut=1e-6)

    max_dE = max(de0, de2, de4, deg0, deg3)
    max_hw = max(hw0, hw2, hw4, hwg0, hwg3)

    wu2 = weisskopf_EL(2, 64)
    wu3 = weisskopf_EL(3, 64)
    mp20_s = compute_BEL(2, 2, s2_svd.vecs[:, 1], 0, s0_svd.vecs[:, 1], ker_pos_p.Q2int[2], 1).rme
    mn20_s = compute_BEL(2, 2, s2_svd.vecs[:, 1], 0, s0_svd.vecs[:, 1], ker_pos_n.Q2int[2], 1).rme
    mp20_c = compute_BEL(2, 2, s2_crt.vecs[:, 1], 0, s0_crt.vecs[:, 1], ker_pos_p.Q2int[2], 1).rme
    mn20_c = compute_BEL(2, 2, s2_crt.vecs[:, 1], 0, s0_crt.vecs[:, 1], ker_pos_n.Q2int[2], 1).rme

    mp42_s = compute_BEL(2, 4, s4_svd.vecs[:, 1], 2, s2_svd.vecs[:, 1], ker_pos_p.Q2int[4], 1).rme
    mn42_s = compute_BEL(2, 4, s4_svd.vecs[:, 1], 2, s2_svd.vecs[:, 1], ker_pos_n.Q2int[4], 1).rme
    mp42_c = compute_BEL(2, 4, s4_crt.vecs[:, 1], 2, s2_crt.vecs[:, 1], ker_pos_p.Q2int[4], 1).rme
    mn42_c = compute_BEL(2, 4, s4_crt.vecs[:, 1], 2, s2_crt.vecs[:, 1], ker_pos_n.Q2int[4], 1).rme

    mp30_s = compute_BEL(3, 0, g0_svd.vecs[:, 1], 3, g3_svd.vecs[:, 1], ker_gp.Q3int[0], 3).rme
    mn30_s = compute_BEL(3, 0, g0_svd.vecs[:, 1], 3, g3_svd.vecs[:, 1], ker_gn.Q3int[0], 3).rme
    mp30_c = compute_BEL(3, 0, g0_crt.vecs[:, 1], 3, g3_crt.vecs[:, 1], ker_gp.Q3int[0], 3).rme
    mn30_c = compute_BEL(3, 0, g0_crt.vecs[:, 1], 3, g3_crt.vecs[:, 1], ker_gn.Q3int[0], 3).rme

    Ex2_crt = s2_crt.evals[1] - s0_crt.evals[1]
    Ex4_crt = s4_crt.evals[1] - s0_crt.evals[1]
    Ex3_svd = g3_svd.evals[1] - g0_svd.evals[1]
    Ex3_crt = g3_crt.evals[1] - g0_crt.evals[1]
    logline("\n--- Spectroscopy & 3N Monopole Shift Comparison (NN+2n3n vs NN-only Baseline) ---")
    logline(@sprintf("  E_x(2+_1): NN+2n3n = %.5f MeV (NN-only ref = 0.89239 MeV | Δ = %+.5f MeV)", Ex2_crt, Ex2_crt - 0.89239))
    logline(@sprintf("  E_x(4+_1): NN+2n3n = %.5f MeV (NN-only ref = 3.11592 MeV | Δ = %+.5f MeV) | R42 = %.3f",
                     Ex4_crt, Ex4_crt - 3.11592, Ex4_crt / Ex2_crt))
    logline(@sprintf("  E_x(3-_1): SVD = %.5f MeV | CRT = %.5f MeV | |dE_x| = %.2e MeV (NN-only ref = 22.21418 MeV | Δ = %+.5f MeV)",
                     Ex3_svd, Ex3_crt, abs(Ex3_crt - Ex3_svd), Ex3_crt - 22.21418))

    max_rel_b = 0.0
    for (lbl, ep, en) in (("bare (1.0,0.0)", 1.0, 0.0), ("std (1.5,0.5)", 1.5, 0.5), ("LOI (1.7,0.7)", 1.7, 0.7))
        b20_s = abs2(ep * mp20_s + en * mn20_s) / 5.0
        b20_c = abs2(ep * mp20_c + en * mn20_c) / 5.0
        b42_s = abs2(ep * mp42_s + en * mn42_s) / 9.0
        b42_c = abs2(ep * mp42_c + en * mn42_c) / 9.0
        b30_s = abs2(ep * mp30_s + en * mn30_s) / 7.0
        b30_c = abs2(ep * mp30_c + en * mn30_c) / 7.0

        r20 = abs(b20_c - b20_s) / b20_s
        r42 = abs(b42_c - b42_s) / b42_s
        r30 = abs(b30_c - b30_s) / b30_s
        max_rel_b = max(max_rel_b, r20, r42, r30)

        logline(@sprintf("  [%-14s] B(E2;2+->0+)=%7.2f (%.2f Wu, rel=%.2e) | B(E2;4+->2+)=%7.2f (%.2f Wu, rel=%.2e) | B(E3;3-->0+)=%7.2f (%.2f Wu, rel=%.2e)",
                         lbl, b20_c, b20_c / wu2, r20, b42_c, b42_c / wu2, r42, b30_c, b30_c / wu3, r30))
    end

    @printf("\nSummary: max |dE_crt| = %.2e MeV | max HWres = %.2e | max rel_err B(E2/E3) = %.2e | elapsed = %.1fs\n",
            max_dE, max_hw, max_rel_b, time() - t0)
    push!(lines, @sprintf("\nTotal runtime: %.2f s | max |dE_crt| = %.2e | max rel_err = %.2e",
                          time() - t0, max_dE, max_rel_b))

    @assert max_dE < 1e-8 "max |dE_crt|=$max_dE exceeded 1e-8"
    @assert max_rel_b < 1e-7 "max rel_err B(E2/E3)=$max_rel_b exceeded 1e-7"
    logline("ALL_CA40_GE64_2N3N_AMP_GCM_CHECKS_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", REPORT_PATH)
end

main()
