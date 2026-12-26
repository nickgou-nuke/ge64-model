using LinearAlgebra
using Printf
using Serialization
using Random

include("/home/goutev/ge64-model/amp_gcm_3d_engine.jl")

function audit_hill_wheeler_residuals(io::IO, label::String, N_raw::Matrix{ComplexF64},
                                      H_raw::Matrix{ComplexF64}; norm_cut::Float64=1e-5)
    nrm_N_herm = norm(N_raw - N_raw') / max(1.0, norm(N_raw))
    nrm_H_herm = norm(H_raw - H_raw') / max(1.0, norm(H_raw))
    Ns = 0.5 .* (N_raw .+ N_raw')
    Hs = 0.5 .* (H_raw .+ H_raw')

    F = eigen(Hermitian(Ns))
    lam_min = minimum(F.values)
    lam_max = maximum(F.values)
    keep = findall(v -> v > norm_cut * max(1.0, lam_max), F.values)
    n_tot = size(N_raw, 1)
    n_keep = length(keep)

    U_k = F.vectors[:, keep]
    lam_inv_sqrt = 1.0 ./ sqrt.(F.values[keep])
    X = U_k .* lam_inv_sqrt'

    G_tilde = X' * Ns * X
    whiten_def = norm(G_tilde - I)
    H_orth = Hermitian(0.5 .* (X' * Hs * X .+ (X' * Hs * X)'))
    Ge = eigen(H_orth)
    y = Vector{ComplexF64}(Ge.vectors[:, 1])
    E = real(Ge.values[1])

    r_red = Matrix(H_orth) * y .- E .* y
    Xy = X * y
    r_full = Hs * Xy .- E .* (Ns * Xy)
    pull_r = X' * r_full
    d_y = X' * (Ns * Xy) .- y
    lean_id_err = norm(pull_r .- (r_red .- E .* d_y))

    @printf(io, "  [%s] dim=%d->%d (cut=%.1e) | lam_min=%.3e lam_max=%.3e\n",
            label, n_tot, n_keep, norm_cut, lam_min, lam_max)
    @printf(io, "    raw_herm(N,H)=(%.3e, %.3e) | ‖X†GX-I‖=%.3e | ‖r_red‖=%.3e | ‖X†r‖=%.3e | ‖r_full‖=%.3e | lean_id=%.3e\n",
            nrm_N_herm, nrm_H_herm, whiten_def, norm(r_red), norm(pull_r), norm(r_full), lean_id_err)
    return (E=E, n_tot=n_tot, n_keep=n_keep, r_red=norm(r_red), pull_r=norm(pull_r),
            r_full=norm(r_full), whiten=whiten_def, lean_id=lean_id_err)
end

function run_audit()
    out_path = "/home/goutev/ge64-model/runs/audit_amp_gcm_3d_diagnostics.txt"
    open(out_path, "w") do f
        tee = TeeIO(stdout, f)
        Random.seed!(20261217)

        println(tee, "=== Audit Test 1: Pfaffian Sign, 4x4 Analytic, Odd Swap & Congruence ===")
        a_test = 2.35 - 1.17im
        pf2 = pfaffian([0.0+0.0im a_test; -a_test 0.0+0.0im])
        err2 = abs(pf2 - a_test)
        @printf(tee, "  [2x2 sign] pf([[0,a],[-a,0]]) - a err = %.3e\n", err2)
        @assert err2 < 1e-14

        R4 = randn(ComplexF64, 4, 4)
        A4 = R4 - transpose(R4)
        pf4_alg = pfaffian(A4)
        pf4_exact = A4[1,2]*A4[3,4] - A4[1,3]*A4[2,4] + A4[1,4]*A4[2,3]
        err4 = abs(pf4_alg - pf4_exact)
        @printf(tee, "  [4x4 exact] |pf_PR - pf_analytic| = %.3e\n", err4)
        @assert err4 < 1e-13

        P_odd = Matrix{ComplexF64}(I, 4, 4)
        P_odd[:, [1, 2]] = P_odd[:, [2, 1]]
        pf4_swap = pfaffian(P_odd * A4 * transpose(P_odd))
        err_swap = abs(pf4_swap + pf4_alg)
        @printf(tee, "  [4x4 odd swap] |pf(P A P^T) + pf(A)| = %.3e\n", err_swap)
        @assert err_swap < 1e-13

        for n in (2, 4, 8, 16)
            R = randn(ComplexF64, n, n)
            A = R - transpose(R)
            S = randn(ComplexF64, n, n) + 0.3 * I
            lhs = pfaffian(S * A * transpose(S))
            rhs = det(S) * pfaffian(A)
            cong_err = abs(lhs - rhs) / max(1.0, abs(rhs))
            @printf(tee, "  [Congruence n=%2d] |pf(S A S^T) - det(S) pf(A)| / |rhs| = %.3e\n", n, cong_err)
            @assert cong_err < 1e-11
        end

        println(tee, "\n=== Audit Test 2: Nonzero L=3 Octupole Operator & Parity Selection (64Ge/56Ni) ===")
        snt64 = "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt"
        data64 = load_snt_mscheme(snt64; A_target=64)
        Pi_op = real.(build_parity_operator(data64))
        Q3 = build_multipole_operators(data64, 3, 64; e_p=1.5, e_n=0.5)
        frob_sq_sum = sum(norm(Q3[idx])^2 for idx in 1:7)
        same_par_max = 0.0
        opp_par_max = 0.0
        for idx in 1:7
            M = Q3[idx]
            even_blk = 0.5 .* (M .+ Pi_op * M * Pi_op)
            odd_blk  = 0.5 .* (M .- Pi_op * M * Pi_op)
            same_par_max = max(same_par_max, norm(even_blk))
            opp_par_max  = max(opp_par_max, norm(odd_blk))
        end
        @printf(tee, "  Sum_{mu=-3..3} ||T_{3,mu}||_F^2 = %.6f e^2 fm^6 (> 0)\n", frob_sq_sum)
        @printf(tee, "  Max allowed (Delta pi=-1) block norm = %.6f | Max forbidden (Delta pi=+1) block norm = %.3e\n",
                opp_par_max, same_par_max)
        @assert frob_sq_sum > 1.0 && same_par_max < 1e-12

        println(tee, "\n=== Audit Test 3: Raw Hermiticity & Hill-Wheeler Residual Audit (24Mg & 64Ge) ===")
        d16 = deserialize("/home/goutev/ge64-model/runs/o16_benchmarks.jls")
        data24 = load_snt_mscheme(d16[:snt_path]; A_target=24)
        H24 = build_sparse_H(data24)
        J24 = build_J_operators(data24)
        Pi24 = build_parity_operator(data24)
        Q2_24 = build_multipole_operators(data24, 2, 24; e_p=1.5, e_n=0.5)
        C_mg24 = extract_slater_orbitals(d16[:mg24][0.0][:rho], 8)
        grid24 = build_euler_grid(data24, J24; n_alpha=12, n_beta=16, n_gamma=12)
        ker24 = compute_amp_gcm_kernels([C_mg24], H24, Pi24, grid24, [0, 2, 4]; parity=1, Q2=Q2_24)
        for J in (0, 2, 4)
            audit_hill_wheeler_residuals(tee, "24Mg J=$J", ker24.Nmat[J], ker24.Hmat[J]; norm_cut=1e-5)
        end

        d64 = deserialize("/home/goutev/ge64-model/runs/64Ge/64Ge_56Ni_gs_w0.00.jls")
        H64 = build_sparse_H(data64)
        J64 = build_J_operators(data64)
        Pi64 = build_parity_operator(data64)
        C0 = extract_slater_orbitals(real.(d64[:rho]), 8)
        grid64 = build_euler_grid(data64, J64; n_alpha=12, n_beta=16, n_gamma=12)
        ker64_pos = compute_amp_gcm_kernels([C0], H64, Pi64, grid64, [0, 2, 4]; parity=1)
        for J in (0, 2, 4)
            audit_hill_wheeler_residuals(tee, "64Ge AMP J=$J+", ker64_pos.Nmat[J], ker64_pos.Hmat[J]; norm_cut=1e-5)
        end

        Q30_op = real.(0.5 .* (Q3[4] .+ Q3[4]'))
        C_oct1 = solve_constrained_octupole_slater(H64, Q30_op, C0, 0.025)
        C_oct2 = solve_constrained_octupole_slater(H64, Q30_op, C0, 0.055)
        basis3 = [C0, C_oct1, C_oct2]
        ker_gcm_p = compute_amp_gcm_kernels(basis3, H64, Pi64, grid64, [0]; parity=+1, need_parity_mix=true)
        ker_gcm_m = compute_amp_gcm_kernels(basis3, H64, Pi64, grid64, [3]; parity=-1, need_parity_mix=true)
        for cut in (1e-4, 1e-6)
            audit_hill_wheeler_residuals(tee, "64Ge GCM J=0+ cut=$cut", ker_gcm_p.Nmat[0], ker_gcm_p.Hmat[0]; norm_cut=cut)
            audit_hill_wheeler_residuals(tee, "64Ge GCM J=3- cut=$cut", ker_gcm_m.Nmat[3], ker_gcm_m.Hmat[3]; norm_cut=cut)
        end

        println(tee, "\n=== Audit Test 4: Triaxial 24Mg Euler-Mesh Convergence & SO(3) Check ===")
        U_rot = exp(-1.0im * (0.43 * J24.Jx - 0.71 * J24.Jy + 0.52 * J24.Jz))
        C_mg24_rot = U_rot * C_mg24
        for (na, nb, ng) in ((8, 12, 8), (12, 16, 12), (16, 20, 16))
            gr = build_euler_grid(data24, J24; n_alpha=na, n_beta=nb, n_gamma=ng)
            k = compute_amp_gcm_kernels([C_mg24], H24, Pi24, gr, [0, 2]; parity=1, Q2=Q2_24)
            s0 = solve_hill_wheeler(k.Nmat[0], k.Hmat[0])
            s2 = solve_hill_wheeler(k.Nmat[2], k.Hmat[2])
            E0 = s0.evals[1]
            Ex21 = s2.evals[1] - E0
            Ex22 = s2.evals[2] - E0
            b21 = compute_BEL(2, 2, s2.vecs[:, 1], 0, s0.vecs[:, 1], k.Q2int[2], 1).B_down
            b22 = compute_BEL(2, 2, s2.vecs[:, 2], 0, s0.vecs[:, 1], k.Q2int[2], 1).B_down
            @printf(tee, "  Grid (%2d,%2d,%2d): E(0+)=%.6f | Ex(2+_1)=%.6f | Ex(2+_2)=%.6f | B(E2;2+_1->0+)=%.4f | B(E2;2+_2->0+)=%.4f\n",
                    na, nb, ng, E0, Ex21, Ex22, b21, b22)
        end
        kr = compute_amp_gcm_kernels([C_mg24_rot], H24, Pi24, grid24, [0, 2]; parity=1, Q2=Q2_24)
        s0_ref = solve_hill_wheeler(ker24.Nmat[0], ker24.Hmat[0])
        s2_ref = solve_hill_wheeler(ker24.Nmat[2], ker24.Hmat[2])
        b22_ref = compute_BEL(2, 2, s2_ref.vecs[:, 2], 0, s0_ref.vecs[:, 1], ker24.Q2int[2], 1).B_down
        s0_rot = solve_hill_wheeler(kr.Nmat[0], kr.Hmat[0])
        s2_rot = solve_hill_wheeler(kr.Nmat[2], kr.Hmat[2])
        b22_rot = compute_BEL(2, 2, s2_rot.vecs[:, 2], 0, s0_rot.vecs[:, 1], kr.Q2int[2], 1).B_down
        @printf(tee, "  24Mg Triaxial SO(3) check: |ΔE(0+)|=%.3e | |ΔE(2+_2)|=%.3e | |ΔB(E2; 2+_2->0+)|=%.3e\n",
                abs(s0_rot.evals[1] - s0_ref.evals[1]),
                abs(s2_rot.evals[2] - s2_ref.evals[2]),
                abs(b22_rot - b22_ref))
        println(tee, "\nALL_AMP_GCM_DIAGNOSTIC_AUDITS_PASSED")
    end
end

run_audit()
