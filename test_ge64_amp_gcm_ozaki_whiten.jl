#!/usr/bin/env julia
#=
Live 64Ge 3D AMP + Parity-Projected Octupole GCM Cross-Check:
Reference SVD/Eigen Hill-Wheeler vs. GB10 Ozaki-II INT8 CRT Whitening (`solve_hill_wheeler_ozaki`)
=#

using CUDA
using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

function compare_channel(label::String, Nmat::Matrix{ComplexF64}, Hmat::Matrix{ComplexF64};
                         norm_cut::Float64=1e-4)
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

    # Check kept-basis HW residual on Ozaki-II eigenstate
    c_crt = s_crt.vecs[:, 1]
    P_c = s_crt.P
    hw_res = norm(s_crt.W * (Hmat * c_crt - E_crt * (Nmat * c_crt))) / max(1.0, abs(E_crt) * norm(c_crt))

    @printf("  %-14s (dim=%2d, kept=%2d/%2d) | E_svd=%10.5f | E_crt=%10.5f (|dE|=%.2e) | |dE_fp64|=%.2e | WNW-P=%.2e P^2-P=%.2e HWres=%.2e\n",
            label, n, length(s_crt.evals), length(s_svd.evals),
            E_svd, E_crt, dE_crt, dE_fp, s_crt.wnw_p_err, s_crt.proj_idem, hw_res)
    return s_svd, s_crt, s_fp, dE_crt
end

function main()
    println("==========================================================================")
    println("Live 64Ge (56Ni core) 3D AMP+GCM: Exact SVD vs. GB10 Ozaki-II CRT Whitening")
    println("CUDA device: ", CUDA.name(CUDA.device()))
    println("==========================================================================")

    snt64 = "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt"
    d64 = deserialize("/home/goutev/ge64-model/runs/64Ge/64Ge_56Ni_gs_w0.00.jls")
    data = load_snt_mscheme(snt64; A_target=64)
    H = build_sparse_H(data)
    Jops = build_J_operators(data)
    Pi_op = build_parity_operator(data)
    grid = build_euler_grid(data, Jops; n_alpha=12, n_beta=16, n_gamma=12)

    C0 = extract_slater_orbitals(real.(d64[:rho]), 8)
    Q2_std = build_multipole_operators(data, 2, 64; e_p=1.5, e_n=0.5)
    Q3_std = build_multipole_operators(data, 3, 64; e_p=1.5, e_n=0.5)
    Q30_op = real.(0.5 .* (Q3_std[4] .+ Q3_std[4]'))

    ker_pos = compute_amp_gcm_kernels([C0], H, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_std)

    C_oct1 = solve_constrained_octupole_slater(H, Q30_op, C0, 0.025)
    C_oct2 = solve_constrained_octupole_slater(H, Q30_op, C0, 0.055)
    basis3 = [C0, C_oct1, C_oct2]

    ker_gcm_p = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [0, 3]; parity=+1, need_parity_mix=true, Q3=Q3_std, pi_Q_source=+1)
    ker_gcm_m = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [3]; parity=-1, need_parity_mix=true)

    println("\n--- Eigenproblem Comparison Across All Projected 64Ge Channels ---")
    s0_svd, s0_crt, _, de0 = compare_channel("AMP 0+_1", ker_pos.Nmat[0], ker_pos.Hmat[0]; norm_cut=1e-5)
    s2_svd, s2_crt, _, de2 = compare_channel("AMP 2+_1", ker_pos.Nmat[2], ker_pos.Hmat[2]; norm_cut=1e-5)
    s4_svd, s4_crt, _, de4 = compare_channel("AMP 4+_1", ker_pos.Nmat[4], ker_pos.Hmat[4]; norm_cut=1e-5)
    g0_svd, g0_crt, _, deg0 = compare_channel("GCM 0+_1", ker_gcm_p.Nmat[0], ker_gcm_p.Hmat[0]; norm_cut=1e-4)
    g3_svd, g3_crt, _, deg3 = compare_channel("GCM 3-_1", ker_gcm_m.Nmat[3], ker_gcm_m.Hmat[3]; norm_cut=1e-4)

    wu2 = weisskopf_EL(2, 64)
    wu3 = weisskopf_EL(3, 64)
    b2_svd = compute_BEL(2, 2, s2_svd.vecs[:, 1], 0, s0_svd.vecs[:, 1], ker_pos.Q2int[2], 1).B_down
    b2_crt = compute_BEL(2, 2, s2_crt.vecs[:, 1], 0, s0_crt.vecs[:, 1], ker_pos.Q2int[2], 1).B_down
    b3_svd = abs2(compute_BEL(3, 0, g0_svd.vecs[:, 1], 3, g3_svd.vecs[:, 1], ker_gcm_p.Q3int[0], 3).rme) / 7.0
    b3_crt = abs2(compute_BEL(3, 0, g0_crt.vecs[:, 1], 3, g3_crt.vecs[:, 1], ker_gcm_p.Q3int[0], 3).rme) / 7.0

    rel_b2 = abs(b2_crt - b2_svd) / b2_svd
    rel_b3 = abs(b3_crt - b3_svd) / b3_svd
    Ex3_svd = g3_svd.evals[1] - g0_svd.evals[1]
    Ex3_crt = g3_crt.evals[1] - g0_crt.evals[1]

    @printf("\n--- Transition & Excitation Agreement (SVD vs. GB10 Ozaki-II CRT) ---\n")
    @printf("  E_x(3-_1):         SVD = %.6f MeV | Ozaki-II CRT = %.6f MeV | |dE_x| = %.2e MeV\n",
            Ex3_svd, Ex3_crt, abs(Ex3_crt - Ex3_svd))
    @printf("  B(E2; 2+_1->0+_1): SVD = %.4f (%.3f W.u.) | Ozaki-II CRT = %.4f (%.3f W.u.) | rel_err = %.2e\n",
            b2_svd, b2_svd / wu2, b2_crt, b2_crt / wu2, rel_b2)
    @printf("  B(E3; 3-_1->0+_1): SVD = %.4f (%.3f W.u.) | Ozaki-II CRT = %.4f (%.3f W.u.) | rel_err = %.2e\n",
            b3_svd, b3_svd / wu3, b3_crt, b3_crt / wu3, rel_b3)

    @assert max(de0, de2, de4, deg0, deg3) < 1e-8
    @assert rel_b2 < 1e-7 && rel_b3 < 1e-7
    println("\nALL_64GE_AMP_GCM_OZAKI_CROSSCHECKS_PASSED")
end

main()
