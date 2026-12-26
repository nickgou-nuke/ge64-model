#!/usr/bin/env julia
using LinearAlgebra, Printf, Random, Serialization

include("/home/goutev/ge64-model/amp_gcm_3d_engine.jl")

function audit_pfaffian_sign_and_congruence(io::IO)
    println(io, "=== 1. Pfaffian Sign, 4x4 Formula, & Congruence Audit ===")
    a = 2.5 - 1.3im
    for sgn_val in (a, -a)
        A2 = ComplexF64[0.0 sgn_val; -sgn_val 0.0]
        pf2 = pfaffian(A2)
        err2 = abs(pf2 - sgn_val)
        @printf(io, "  2x2 Pfaffian (a=%.2f%+.2fi): pf=%.6f%+.6fi | err=%.3e\n",
                real(sgn_val), imag(sgn_val), real(pf2), imag(pf2), err2)
        @assert err2 < 1e-14
    end

    A4 = ComplexF64[
        0.0      1.2+0.4im  -0.7+0.9im  0.5-1.1im;
       -1.2-0.4im 0.0        2.1-0.3im -0.8+0.6im;
        0.7-0.9im -2.1+0.3im 0.0        1.4+0.2im;
       -0.5+1.1im  0.8-0.6im -1.4-0.2im 0.0
    ]
    pf4_analytic = A4[1, 2]*A4[3, 4] - A4[1, 3]*A4[2, 4] + A4[1, 4]*A4[2, 3]
    pf4_pr = pfaffian(A4)
    err4 = abs(pf4_pr - pf4_analytic)
    @printf(io, "  4x4 analytic vs Parlett-Reid err = %.3e\n", err4)
    @assert err4 < 1e-14

    rng = MersenneTwister(20261217)
    R6 = randn(rng, ComplexF64, 6, 6)
    A6 = R6 - transpose(R6)
    P_odd = Matrix{ComplexF64}(I, 6, 6)
    P_odd[[1, 2], :] = P_odd[[2, 1], :] # det = -1 odd permutation
    err_odd = abs(pfaffian(P_odd * A6 * transpose(P_odd)) - det(P_odd) * pfaffian(A6))
    S6 = randn(rng, ComplexF64, 6, 6)
    err_cong = abs(pfaffian(S6 * A6 * transpose(S6)) - det(S6) * pfaffian(A6)) / max(1.0, abs(det(S6) * pfaffian(A6)))
    @printf(io, "  6x6 congruence: odd-perm (det=-1) err=%.3e | dense complex S rel err=%.3e\n", err_odd, err_cong)
    @assert err_odd < 1e-13 && err_cong < 1e-12
end

function audit_octupole_content(io::IO, Q3, Pi_op)
    println(io, "\n=== 2. 64Ge L=3 Octupole Operator Nonzero & Parity-Selection Audit ===")
    sum_frob2 = sum(norm(Q3[m])^2 for m in 1:7)
    pi_diag = real.(diag(Pi_op))
    pos_idx = findall(x -> x > 0.5, pi_diag)
    neg_idx = findall(x -> x < -0.5, pi_diag)
    same_pp = maximum(norm(Q3[m][pos_idx, pos_idx]) for m in 1:7)
    same_nn = maximum(norm(Q3[m][neg_idx, neg_idx]) for m in 1:7)
    opp_pn  = sum(norm(Q3[m][pos_idx, neg_idx])^2 + norm(Q3[m][neg_idx, pos_idx])^2 for m in 1:7)
    @printf(io, "  fp(+1) states=%d, 0g9/2(-1) states=%d\n", length(pos_idx), length(neg_idx))
    @printf(io, "  sum_{mu=-3}^3 ||T_{3,mu}||_F^2 = %.4f (> 0)\n", sum_frob2)
    @printf(io, "  same-parity max norm: (++ )=%.3e, (--)=%.3e | opp-parity (+-,-+) ||.||_F^2=%.4f\n",
            same_pp, same_nn, opp_pn)
    @assert sum_frob2 > 100.0 && same_pp < 1e-14 && same_nn < 1e-14 && opp_pn > 100.0
end

function inspect_hw_solve(io::IO, label::String, N_raw::Matrix{ComplexF64}, H_raw::Matrix{ComplexF64}; norm_cut::Float64)
    herm_N = norm(N_raw - N_raw') / max(1.0, norm(N_raw))
    herm_H = norm(H_raw - H_raw') / max(1.0, norm(H_raw))
    Ns = 0.5 .* (N_raw .+ N_raw')
    Hs = 0.5 .* (H_raw .+ H_raw')
    F = eigen(Hermitian(Ns))
    max_n = maximum(F.values)
    keep = findall(v -> v > norm_cut * max(1.0, max_n), F.values)
    U_k = F.vectors[:, keep]
    X = U_k .* (1.0 ./ sqrt.(F.values[keep]))'
    H_tilde = Matrix(Hermitian(X' * Hs * X))
    G_eig = eigen(Hermitian(H_tilde))
    E = real(G_eig.values[1])
    y = G_eig.vectors[:, 1]
    x_coord = X * y

    # Check exact Lean identity: X' r = (H_tilde y - E y) - E * (X' G X y - y)
    r = Hs * x_coord - E * (Ns * x_coord)
    d = X' * (Ns * x_coord) - y
    whiten_def = norm(X' * Ns * X - I)
    res_red = norm(H_tilde * y - E * y)
    res_pull = norm(X' * r)
    res_full = norm(r)
    lean_id_err = norm(X' * r - ((H_tilde * y - E * y) - E * d))

    @printf(io, "  [%s] dim=%d->%d | eig(N) range=[%.3e, %.3e]\n",
            label, size(N_raw, 1), length(keep), minimum(F.values), maximum(F.values))
    @printf(io, "    raw herm defect: N=%.3e, H=%.3e | ||X'GX-I||_F=%.3e\n",
            herm_N, herm_H, whiten_def)
    @printf(io, "    E=%.5f | ||H_tilde y - E y||=%.3e | ||X'r||=%.3e | ||r_full||=%.3e | Lean id err=%.3e\n",
            E, res_red, res_pull, res_full, lean_id_err)
    @assert lean_id_err < 1e-12
    return (E=E, res_red=res_red, res_full=res_full, n_ret=length(keep))
end

function main()
    out_path = "/home/goutev/ge64-model/runs/amp_gcm_3d_residual_audit.txt"
    open(out_path, "w") do io
        t0 = time()
        audit_pfaffian_sign_and_congruence(io)

        snt64 = "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt"
        d64 = deserialize("/home/goutev/ge64-model/runs/64Ge/64Ge_56Ni_gs_w0.00.jls")
        data = load_snt_mscheme(snt64; A_target=64)
        H = build_sparse_H(data)
        Jops = build_J_operators(data)
        Pi_op = build_parity_operator(data)
        Q2_std = build_multipole_operators(data, 2, 64; e_p=1.5, e_n=0.5)
        Q3_std = build_multipole_operators(data, 3, 64; e_p=1.5, e_n=0.5)

        audit_octupole_content(io, Q3_std, Pi_op)

        C0 = extract_slater_orbitals(real.(d64[:rho]), 8)
        Q30_op = real.(0.5 .* (Q3_std[4] .+ Q3_std[4]'))
        C_oct1 = solve_constrained_octupole_slater(H, Q30_op, C0, 0.025)
        C_oct2 = solve_constrained_octupole_slater(H, Q30_op, C0, 0.055)
        basis3 = [C0, C_oct1, C_oct2]

        println(io, "\n=== 3. Triaxial 64Ge Retained-Space HW Residual & Raw Hermiticity Audit ===")
        grid12 = build_euler_grid(data, Jops; n_alpha=12, n_beta=16, n_gamma=12)
        ker_pos = compute_amp_gcm_kernels([C0], H, Pi_op, grid12, [0, 2, 4]; parity=1, Q2=Q2_std)
        for J in (0, 2, 4)
            inspect_hw_solve(io, "3A single-state J=$J+", ker_pos.Nmat[J], ker_pos.Hmat[J]; norm_cut=1e-5)
        end

        ker_gcm_p = compute_amp_gcm_kernels(basis3, H, Pi_op, grid12, [0]; parity=+1, need_parity_mix=true)
        ker_gcm_m = compute_amp_gcm_kernels(basis3, H, Pi_op, grid12, [3]; parity=-1, need_parity_mix=true)
        inspect_hw_solve(io, "3B 3-state GCM J=0+", ker_gcm_p.Nmat[0], ker_gcm_p.Hmat[0]; norm_cut=1e-4)
        inspect_hw_solve(io, "3B 3-state GCM J=3-", ker_gcm_m.Nmat[3], ker_gcm_m.Hmat[3]; norm_cut=1e-4)

        println(io, "\n=== 4. Independent Euler-Mesh & Norm-Cutoff Scan (64Ge 3A) ===")
        wu2 = weisskopf_EL(2, 64)
        for (na, nb, ng) in ((12, 16, 12), (16, 22, 16))
            gr = build_euler_grid(data, Jops; n_alpha=na, n_beta=nb, n_gamma=ng)
            kscan = compute_amp_gcm_kernels([C0], H, Pi_op, gr, [0, 2]; parity=1, Q2=Q2_std)
            for ncut in (1e-3, 1e-5, 1e-7)
                s0 = solve_hill_wheeler(kscan.Nmat[0], kscan.Hmat[0]; norm_cut=ncut)
                s2 = solve_hill_wheeler(kscan.Nmat[2], kscan.Hmat[2]; norm_cut=ncut)
                b21 = compute_BEL(2, 2, s2.vecs[:, 1], 0, s0.vecs[:, 1], kscan.Q2int[2], 1).B_down
                b22 = compute_BEL(2, 2, s2.vecs[:, 2], 0, s0.vecs[:, 1], kscan.Q2int[2], 1).B_down
                @printf(io, "  mesh=(%2d,%2d,%2d) cut=%.0e | E(0+)=%.5f Ex(2+1)=%.5f Ex(2+2)=%.5f | B(E2;2+1->0+)=%.2f W.u. B(E2;2+2->0+)=%.2f W.u.\n",
                        na, nb, ng, ncut, s0.evals[1], s2.evals[1] - s0.evals[1], s2.evals[2] - s0.evals[1],
                        b21 / wu2, b22 / wu2)
            end
        end
        @printf(io, "\nRuntime: %.2f s\nAUDIT_3D_AMP_GCM_PASSED\n", time() - t0)
    end
    println(read(out_path, String))
end

main()
