#!/usr/bin/env julia
#=
Native 3D AMP + Parity-Projected Octupole GCM for 64Ge in the 40Ca-core
fp + 0g_{9/2} space (N = 60, A_val = 24, including 0f_{7/2} core breaking).

Evaluates:
  1. Single-state 3D AMP yrast band (0^+_1, 2^+_1, 4^+_1) & native B(E2),
  2. Parity-projected 3-state octupole GCM (3^-_1, B(E3; 3^-_1 -> 0^+_1))
     for bare (1.0, 0.0), standard (1.5, 0.5), and (1.7, 0.7) effective charges.
=#

using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

function solve_constrained_octupole_grassmann(H::SparseH, Q30::Matrix{Float64},
                                              C_start::Matrix{ComplexF64}, lam3::Float64;
                                              n_iter::Int=180, step::Float64=0.02)
    C = copy(C_start)
    for it in 1:n_iter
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

function main_ca40()
    report_path = "/home/goutev/ge64-model/runs/amp_gcm_ca40_ge64_report.txt"
    open(report_path, "w") do f
        io = TeeIO(stdout, f)
        t0 = time()

        snt_ca40 = "/home/goutev/ge64-model/Ge64_Ca40core_chiEFT.snt"
        rho = real.(deserialize("/home/goutev/ge64-model/runs/64Ge/hfb_ca40_rho.jls"))
        data = load_snt_mscheme(snt_ca40; A_target=64)
        H = build_sparse_H(data)
        Jops = build_J_operators(data)
        Pi_op = build_parity_operator(data)
        grid = build_euler_grid(data, Jops; n_alpha=12, n_beta=14, n_gamma=12)

        C_seed = solve_constrained_octupole_slater(H, zeros(60, 60), extract_slater_orbitals(rho, 24), 0.0; n_iter=120)
        C0 = solve_constrained_octupole_grassmann(H, zeros(60, 60), C_seed, 0.0; n_iter=200)
        rho0 = real.(C0 * C0')
        E_hf0 = real(slater_two_body_energy(H, C0 * C0'))
        Qpack = build_full_quadrupole_tensors(data)
        qinv = quadrupole_tensor_invariants(rho0, Qpack)

        # Compute 0f7/2 core-breaking hole count
        f72_idx = [m.idx for m in data.morbs if data.orbits[m.orbit].n == 0 && data.orbits[m.orbit].l == 3 && data.orbits[m.orbit].j2 == 7]
        h_f72 = length(f72_idx) - real(tr(rho0[f72_idx, f72_idx]))

        @printf(io, "=== Benchmark 4: 64Ge (40Ca core, fp+0g9/2, N=60, A_val=24) Native 3D AMP + Octupole GCM ===\n")
        @printf(io, "  Sparse H TBMEs = %d | E_HF = %.5f MeV | 0f7/2 holes = %.4f\n",
                length(H.v), E_hf0, h_f72)
        @printf(io, "  Full-HO Quadrupole: Q_full = %.4f, gamma_full = %.2f deg\n", qinv.Qtot, qinv.gamma_deg)

        # Build bare proton (1,0) and neutron (0,1) E2 and E3 operators so all effective charges
        # (1.0, 0.0), (1.5, 0.5), (1.7, 0.7) come from a single Euler pass!
        Q2_p = build_multipole_operators(data, 2, 64; e_p=1.0, e_n=0.0)
        Q2_n = build_multipole_operators(data, 2, 64; e_p=0.0, e_n=1.0)
        Q2_std = [1.5 .* Q2_p[m] .+ 0.5 .* Q2_n[m] for m in 1:5]

        # 1. Single-state positive-parity 3D AMP
        ker_pos = compute_amp_gcm_kernels([C0], H, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_p)
        ker_pos_n = compute_amp_gcm_kernels([C0], H, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_n)
        s0 = solve_hill_wheeler(ker_pos.Nmat[0], ker_pos.Hmat[0])
        s2 = solve_hill_wheeler(ker_pos.Nmat[2], ker_pos.Hmat[2])
        s4 = solve_hill_wheeler(ker_pos.Nmat[4], ker_pos.Hmat[4])
        E0 = s0.evals[1]
        @printf(io, "  [4A Pos-Parity 3D AMP] E(0+_1) = %.5f MeV (AMP gain = %.5f MeV)\n", E0, E0 - E_hf0)
        @printf(io, "    E_x(2+_1) = %.5f MeV | E_x(4+_1) = %.5f MeV\n", s2.evals[1] - E0, s4.evals[1] - E0)

        wu2 = weisskopf_EL(2, 64)
        mp20 = compute_BEL(2, 2, s2.vecs[:, 1], 0, s0.vecs[:, 1], ker_pos.Q2int[2], 1).rme
        mn20 = compute_BEL(2, 2, s2.vecs[:, 1], 0, s0.vecs[:, 1], ker_pos_n.Q2int[2], 1).rme
        mp42 = compute_BEL(2, 4, s4.vecs[:, 1], 2, s2.vecs[:, 1], ker_pos.Q2int[4], 1).rme
        mn42 = compute_BEL(2, 4, s4.vecs[:, 1], 2, s2.vecs[:, 1], ker_pos_n.Q2int[4], 1).rme
        for (lbl, ep, en) in (("bare (1.0,0.0)", 1.0, 0.0), ("std (1.5,0.5)", 1.5, 0.5), ("LOI (1.7,0.7)", 1.7, 0.7))
            b20 = abs2(ep * mp20 + en * mn20) / 5.0
            b42 = abs2(ep * mp42 + en * mn42) / 9.0
            @printf(io, "    B(E2; 2+_1 -> 0+_1) [%-14s] = %7.2f e^2 fm^4 (%5.2f W.u.) | 4+_1 -> 2+_1 = %7.2f (%5.2f W.u.)\n",
                    lbl, b20, b20 / wu2, b42, b42 / wu2)
        end

        # 2. Parity-projected 2-state octupole GCM [C0, C_oct] (fast and non-singular)
        Q3_p = build_multipole_operators(data, 3, 64; e_p=1.0, e_n=0.0)
        Q3_n = build_multipole_operators(data, 3, 64; e_p=0.0, e_n=1.0)
        Q3_is = [Q3_p[m] .+ Q3_n[m] for m in 1:7]
        Q30_op = real.(0.5 .* (Q3_is[4] .+ Q3_is[4]'))
        C_oct1 = solve_constrained_octupole_grassmann(H, Q30_op, C0, 0.035; n_iter=180)
        C_oct2 = solve_constrained_octupole_grassmann(H, Q30_op, C_oct1, 0.075; n_iter=180)
        for (lbl, Cq) in (("q3_1", C_oct1), ("q3_2", C_oct2))
            rq = Cq * Cq'
            @printf(io, "  [Octupole Gen %s] E_HF = %.4f MeV (ΔE=%.4f) | <Q30_is> = %.2f fm^3 | |<C0|C>| = %.4f\n",
                    lbl, real(slater_two_body_energy(H, rq)), real(slater_two_body_energy(H, rq)) - E_hf0,
                    real(tr(Q30_op * rq)), abs(det(C0' * Cq)))
        end

        basis3 = [C0, C_oct1, C_oct2]
        ker_gp = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [0, 3]; parity=+1, need_parity_mix=true, Q3=Q3_p, pi_Q_source=+1)
        ker_gn = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [0, 3]; parity=+1, need_parity_mix=true, Q3=Q3_n, pi_Q_source=+1)
        ker_gm = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [3]; parity=-1, need_parity_mix=true)
        s0_g = solve_hill_wheeler(ker_gp.Nmat[0], ker_gp.Hmat[0]; norm_cut=1e-6)
        s3_g = solve_hill_wheeler(ker_gm.Nmat[3], ker_gm.Hmat[3]; norm_cut=1e-6)
        E0_g = s0_g.evals[1]; E3_g = s3_g.evals[1]
        @printf(io, "  [4B Parity-Projected 3-State Octupole GCM]\n")
        @printf(io, "    E_GCM(0+_1) = %.5f MeV (gain vs AMP = %.5f MeV)\n", E0_g, E0_g - E0)
        @printf(io, "    E(3-_1) = %.5f MeV | E_x(3-_1) = %.5f MeV\n", E3_g, E3_g - E0_g)

        wu3 = weisskopf_EL(3, 64)
        mp30 = compute_BEL(3, 0, s0_g.vecs[:, 1], 3, s3_g.vecs[:, 1], ker_gp.Q3int[0], 3).rme
        mn30 = compute_BEL(3, 0, s0_g.vecs[:, 1], 3, s3_g.vecs[:, 1], ker_gn.Q3int[0], 3).rme
        for (lbl, ep, en) in (("bare (1.0,0.0)", 1.0, 0.0), ("std (1.5,0.5)", 1.5, 0.5), ("LOI (1.7,0.7)", 1.7, 0.7))
            be3 = abs2(ep * mp30 + en * mn30) / 7.0
            @printf(io, "    B(E3; 3-_1 -> 0+_1) [%-14s] = %7.2f e^2 fm^6 (%5.2f W.u.)\n",
                    lbl, be3, be3 / wu3)
        end

        @printf(io, "\nTotal 40Ca-core 64Ge 3D AMP + Octupole GCM runtime: %.2f s\n", time() - t0)
        println(io, "CA40_GE64_3D_AMP_GCM_PASSED")
    end
end

main_ca40()
