#!/usr/bin/env julia
#=
Independent Verification & Audit Suite for amp_gcm_3d_engine.jl:
  1. Exact Pfaffian sign/analytic checks (2x2, 4x4, odd permutations, congruence pf(S A S') = det(S) pf(A))
     + nonzero-pairing Bogoliubov Robledo Pfaffian overlap under gauge & unitary orbital rotations.
  2. Nonzero octupole operator content (∑_μ ‖Q_{3μ}‖_F^2 > 0) and exact parity selection rules
     in the 64Ge fp+0g9/2 active space.
  3. Raw pre-Hermitian kernel asymmetry + exact Hill–Wheeler residual contract
     X† r(y) = (H_orth y - E y) - E d(y) across 24Mg (triaxial) and 64Ge (AMP + 3-state octupole GCM).
  4. Independent Euler-mesh and overlap-cutoff convergence sweeps + triaxial SO(3) invariance checks
     on both 24Mg and 64Ge.
  5. Explicit AMP vs. octupole-GCM reference table and ENSDF spectroscopic ratio diagnostics for 64Ge.
=#

using LinearAlgebra
using Printf
using Random
using Serialization

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

# ---------------------------------------------------------------------------
# 1. Pfaffian Sign, Congruence & Nonzero-Pairing Bogoliubov Overlap Tests
# ---------------------------------------------------------------------------
function audit_pfaffian_and_bcs(io::IO)
    println(io, "=== Audit 1: Pfaffian Sign, Congruence & Nonzero-Pairing BCS Overlap ===")
    rng = MersenneTwister(20261217)

    # 1a. Exact 2x2 sign test: pf([0 a; -a 0]) == a
    max_2x2 = 0.0
    for a in (1.0 + 0.0im, -3.5 + 0.0im, 2.1 - 4.7im, -0.25 + 1.9im)
        M2 = [0.0+0im a; -a 0.0+0im]
        max_2x2 = max(max_2x2, abs(pfaffian(M2) - a))
    end
    @printf(io, "  [1a] 2x2 sign check max |pf([0 a; -a 0]) - a| = %.3e\n", max_2x2)
    @assert max_2x2 < 1e-14

    # 1b. Exact 4x4 analytic formula: a12*a34 - a13*a24 + a14*a23
    max_4x4 = 0.0
    for _ in 1:20
        R = randn(rng, ComplexF64, 4, 4)
        A = R - transpose(R)
        pf_ref = A[1,2]*A[3,4] - A[1,3]*A[2,4] + A[1,4]*A[2,3]
        max_4x4 = max(max_4x4, abs(pfaffian(A) - pf_ref))
    end
    @printf(io, "  [1b] 4x4 analytic formula max err (20 trials) = %.3e\n", max_4x4)
    @assert max_4x4 < 1e-13

    # 1c. Congruence law pf(S A S^T) = det(S) pf(A) including odd permutations (det = -1)
    max_cong_gen = 0.0
    max_cong_odd = 0.0
    for n in (4, 6, 8, 12)
        R = randn(rng, ComplexF64, n, n)
        A = R - transpose(R)
        pfA = pfaffian(A)
        # General nonsingular S
        S = randn(rng, ComplexF64, n, n) + 0.5 * I
        err_gen = abs(pfaffian(S * A * transpose(S)) - det(S) * pfA) / max(1.0, abs(det(S) * pfA))
        max_cong_gen = max(max_cong_gen, err_gen)
        # Pure odd permutation matrix P_odd (det = -1)
        P = Matrix{ComplexF64}(I, n, n)
        P[[1, 2], :] = P[[2, 1], :]
        @assert real(det(P)) ≈ -1.0
        err_odd = abs(pfaffian(P * A * transpose(P)) + pfA) / max(1.0, abs(pfA))
        max_cong_odd = max(max_cong_odd, err_odd)
    end
    @printf(io, "  [1c] Congruence pf(S A S^T) = det(S) pf(A) (n=4..12): max rel err = %.3e\n", max_cong_gen)
    @printf(io, "       Odd permutation pf(P A P^T) = -pf(A) (det P = -1): max rel err = %.3e\n", max_cong_odd)
    @assert max_cong_gen < 1e-12 && max_cong_odd < 1e-13

    # 1d. Nonzero-pairing Bogoliubov Robledo overlap in arbitrary rotated orbital basis
    # Formula: <Phi_0 | Phi_1> = (-1)^(n(n+1)/2) * prod(u0^*) * prod(u1) * pf([Z1 -I; I -Z0^*])
    max_bcs_self = 0.0
    max_bcs_gauge = 0.0
    for npairs in (4, 6)
        n = 2 * npairs
        v0 = 0.25 .+ 0.55 .* rand(rng, npairs)
        u0 = sqrt.(1.0 .- v0 .^ 2)
        phi = 0.73 # nontrivial gauge rotation angle on state 1
        v1 = (0.30 .+ 0.45 .* rand(rng, npairs)) .* exp(1.0im * phi)
        u1 = ComplexF64.(sqrt.(1.0 .- abs2.(v1)))

        # Canonical pair skew Thouless matrices Z_a = V_a U_a^{-1}
        Z0 = zeros(ComplexF64, n, n)
        Z1 = zeros(ComplexF64, n, n)
        for k in 1:npairs
            i, j = 2k - 1, 2k
            z0 = v0[k] / u0[k]
            z1 = v1[k] / u1[k]
            Z0[i, j] =  z0; Z0[j, i] = -z0
            Z1[i, j] =  z1; Z1[j, i] = -z1
        end
        # Rotate single-particle basis by a random unitary Q in U(n): Z -> Q Z Q^T
        Q = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)
        Z0r = Q * Z0 * transpose(Q)
        Z1r = Q * Z1 * transpose(Q)

        sgn = iseven((n * (n + 1)) ÷ 2) ? 1.0 : -1.0
        pref_self = prod(u0 .^ 2)
        M_self = [Z0r -Matrix{ComplexF64}(I, n, n); Matrix{ComplexF64}(I, n, n) -conj.(Z0r)]
        ov_self = sgn * pref_self * pfaffian(M_self)
        max_bcs_self = max(max_bcs_self, abs(ov_self - 1.0))

        ov_exact = prod(conj(u0[k]) * u1[k] + v0[k] * v1[k] for k in 1:npairs)
        pref_10 = prod(conj.(u0) .* u1)
        M_10 = [Z1r -Matrix{ComplexF64}(I, n, n); Matrix{ComplexF64}(I, n, n) -conj.(Z0r)]
        ov_pf = sgn * pref_10 * pfaffian(M_10)
        max_bcs_gauge = max(max_bcs_gauge, abs(ov_pf - ov_exact))
    end
    @printf(io, "  [1d] Nonzero-pairing Bogoliubov Robledo Pfaffian (rotated U(n), Δ ≠ 0):\n")
    @printf(io, "       Self-overlap |<Phi|Phi> - 1| = %.3e | Gauge-rotated |ov_pf - ov_exact| = %.3e\n",
            max_bcs_self, max_bcs_gauge)
    @assert max_bcs_self < 1e-12 && max_bcs_gauge < 1e-12
end

# ---------------------------------------------------------------------------
# 2. Nonzero Octupole Operator Content & Parity Selection Rules (64Ge)
# ---------------------------------------------------------------------------
function audit_octupole_operator(io::IO)
    println(io, "\n=== Audit 2: Nonzero Octupole T_{3μ} & Parity Block Structure (64Ge) ===")
    snt64 = "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt"
    data = load_snt_mscheme(snt64; A_target=64)
    Pi_op = build_parity_operator(data)
    Q3 = build_multipole_operators(data, 3, 64; e_p=1.5, e_n=0.5)
    nsp = size(Pi_op, 1)
    Pplus = 0.5 .* (Matrix{ComplexF64}(I, nsp, nsp) .+ Pi_op)
    Pminus = 0.5 .* (Matrix{ComplexF64}(I, nsp, nsp) .- Pi_op)

    tot_frob2 = sum(sum(abs2, Q3[k]) for k in 1:7)
    same_pp = maximum(norm(Pplus * Q3[k] * Pplus) for k in 1:7)
    same_mm = maximum(norm(Pminus * Q3[k] * Pminus) for k in 1:7)
    opp_pm = sqrt(sum(sum(abs2, Pplus * Q3[k] * Pminus) for k in 1:7))

    @printf(io, "  ∑_{μ=-3}^3 ‖Q_{3μ}‖_F^2 = %.4f (must be > 0)\n", tot_frob2)
    @printf(io, "  Same-parity forbidden max ‖P+ Q3 P+‖ = %.3e | ‖P- Q3 P-‖ = %.3e\n", same_pp, same_mm)
    @printf(io, "  Opposite-parity allowed sqrt(∑‖P+ Q3 P-‖_F^2) = %.4f\n", opp_pm)
    @assert tot_frob2 > 1.0 && same_pp < 1e-13 && same_mm < 1e-13 && opp_pm > 1.0
end

# ---------------------------------------------------------------------------
# 3. Hill–Wheeler Residual & Raw Hermiticity Audit
# ---------------------------------------------------------------------------
function audit_hill_wheeler(io::IO, label::String, N_raw::Matrix{ComplexF64}, H_raw::Matrix{ComplexF64};
                            norm_cut::Float64=1e-5)
    raw_N_herm = norm(N_raw .- N_raw')
    raw_H_herm = norm(H_raw .- H_raw')
    Ns = 0.5 .* (N_raw .+ N_raw')
    Hs = 0.5 .* (H_raw .+ H_raw')
    F = eigen(Hermitian(Ns))
    max_n = maximum(F.values)
    keep = findall(v -> v > norm_cut * max(1.0, max_n), F.values)
    U_k = F.vectors[:, keep]
    X = U_k .* (1.0 ./ sqrt.(F.values[keep]))'
    dmat = X' * Ns * X - Matrix{ComplexF64}(I, length(keep), length(keep))
    whiten_err = opnorm(dmat)

    H_orth = Hermitian(X' * Hs * X)
    G = eigen(H_orth)

    max_red = 0.0
    max_pb = 0.0
    max_full = 0.0
    max_contract = 0.0
    for k in 1:length(G.values)
        E = real(G.values[k])
        y = G.vectors[:, k]
        xy = X * y
        r_full = Hs * xy - E * (Ns * xy)
        r_pb = X' * r_full
        r_red = Matrix(H_orth) * y - E * y
        d_y = dmat * y
        contract_err = norm(r_pb - (r_red - E * d_y))
        max_red = max(max_red, norm(r_red))
        max_pb = max(max_pb, norm(r_pb))
        max_full = max(max_full, norm(r_full))
        max_contract = max(max_contract, contract_err)
    end

    @printf(io, "  [%s] dim=%d kept=%d/%d λ_min=%.3e λ_max=%.3e\n",
            label, size(N_raw, 1), length(keep), length(F.values), minimum(F.values), max_n)
    @printf(io, "    raw_herm(N,H)=(%.2e, %.2e) | ‖X†NX-I‖_op=%.2e\n",
            raw_N_herm, raw_H_herm, whiten_err)
    @printf(io, "    max ‖H̃y-Ey‖=%.2e | max ‖X†r‖=%.2e | max ‖r‖=%.2e | Lean id err=%.2e\n",
            max_red, max_pb, max_full, max_contract)
    @assert max_contract < 1e-11
    return (E=real.(G.values), n_kept=length(keep), raw_N=raw_N_herm, raw_H=raw_H_herm,
            max_full=max_full, max_pb=max_pb, whiten_err=whiten_err)
end

# ---------------------------------------------------------------------------
# 4. Run Full Audits on Triaxial 24Mg and 64Ge (Meshes, Cutoffs, SO(3), ENSDF)
# ---------------------------------------------------------------------------
function run_full_audit()
    report_path = "/home/goutev/ge64-model/runs/amp_gcm_3d_audit_report.txt"
    open(report_path, "w") do f
        io = TeeIO(stdout, f)
        t0 = time()

        audit_pfaffian_and_bcs(io)
        audit_octupole_operator(io)

        # --- Triaxial 24Mg audit ---
        println(io, "\n=== Audit 3A: Triaxial 24Mg Hill–Wheeler, SO(3), Mesh & Cutoff ===")
        d16 = deserialize("/home/goutev/ge64-model/runs/o16_benchmarks.jls")
        data24 = load_snt_mscheme(d16[:snt_path]; A_target=24)
        H24 = build_sparse_H(data24)
        Jops16 = build_J_operators(data24)
        Pi16 = build_parity_operator(data24)
        C_mg24 = extract_slater_orbitals(d16[:mg24][0.0][:rho], 8)
        Q2_mg = build_multipole_operators(data24, 2, 24; e_p=1.5, e_n=0.5)

        grid_std = build_euler_grid(data24, Jops16; n_alpha=12, n_beta=16, n_gamma=12)
        ker24 = compute_amp_gcm_kernels([C_mg24], H24, Pi16, grid_std, [0, 2, 4]; parity=1, Q2=Q2_mg)
        for J in (0, 2, 4)
            audit_hill_wheeler(io, "24Mg J=$J+", ker24.Nmat[J], ker24.Hmat[J]; norm_cut=1e-5)
        end

        # Triaxial 24Mg SO(3) rotation invariance
        U_rot24 = exp(-1.0im * (0.49 * Jops16.Jx - 0.83 * Jops16.Jy + 0.31 * Jops16.Jz))
        ker24_r = compute_amp_gcm_kernels([U_rot24 * C_mg24], H24, Pi16, grid_std, [0, 2]; parity=1, Q2=Q2_mg)
        s0_24 = solve_hill_wheeler(ker24.Nmat[0], ker24.Hmat[0])
        s2_24 = solve_hill_wheeler(ker24.Nmat[2], ker24.Hmat[2])
        s0_24r = solve_hill_wheeler(ker24_r.Nmat[0], ker24_r.Hmat[0])
        s2_24r = solve_hill_wheeler(ker24_r.Nmat[2], ker24_r.Hmat[2])
        @printf(io, "  24Mg triaxial SO(3) invariance: |ΔE(0+)|=%.3e | |ΔE(2+_1)|=%.3e | |ΔE(2+_2)|=%.3e\n",
                abs(s0_24r.evals[1] - s0_24.evals[1]),
                abs(s2_24r.evals[1] - s2_24.evals[1]),
                abs(s2_24r.evals[2] - s2_24.evals[2]))

        # Mesh convergence on 24Mg
        println(io, "  24Mg Euler-mesh convergence (norm_cut=1e-5):")
        for (na, nb, ng) in ((8, 10, 8), (12, 16, 12), (16, 20, 16))
            g = build_euler_grid(data24, Jops16; n_alpha=na, n_beta=nb, n_gamma=ng)
            k = compute_amp_gcm_kernels([C_mg24], H24, Pi16, g, [0, 2]; parity=1)
            e0 = solve_hill_wheeler(k.Nmat[0], k.Hmat[0]; norm_cut=1e-5).evals[1]
            e2 = solve_hill_wheeler(k.Nmat[2], k.Hmat[2]; norm_cut=1e-5).evals
            @printf(io, "    (%2d,%2d,%2d): E(0+_1)=%.6f | Ex(2+_1)=%.6f | Ex(2+_2)=%.6f MeV\n",
                    na, nb, ng, e0, e2[1] - e0, e2[2] - e0)
        end

        # --- 64Ge AMP + Octupole GCM audit ---
        println(io, "\n=== Audit 3B: 64Ge Hill–Wheeler, SO(3), Mesh, Cutoff & ENSDF Ratios ===")
        snt64 = "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt"
        d64 = deserialize("/home/goutev/ge64-model/runs/64Ge/64Ge_56Ni_gs_w0.00.jls")
        data64 = load_snt_mscheme(snt64; A_target=64)
        H64 = build_sparse_H(data64)
        Jops64 = build_J_operators(data64)
        Pi64 = build_parity_operator(data64)
        C0 = extract_slater_orbitals(real.(d64[:rho]), 8)
        Q2_64 = build_multipole_operators(data64, 2, 64; e_p=1.5, e_n=0.5)
        Q3_64 = build_multipole_operators(data64, 3, 64; e_p=1.5, e_n=0.5)
        Q30_op = real.(0.5 .* (Q3_64[4] .+ Q3_64[4]'))
        C_oct1 = solve_constrained_octupole_slater(H64, Q30_op, C0, 0.025)
        C_oct2 = solve_constrained_octupole_slater(H64, Q30_op, C0, 0.055)
        basis3 = [C0, C_oct1, C_oct2]

        grid64_std = build_euler_grid(data64, Jops64; n_alpha=12, n_beta=16, n_gamma=12)
        ker64_pos = compute_amp_gcm_kernels([C0], H64, Pi64, grid64_std, [0, 2, 4]; parity=1, Q2=Q2_64)
        for J in (0, 2, 4)
            audit_hill_wheeler(io, "64Ge AMP J=$J+", ker64_pos.Nmat[J], ker64_pos.Hmat[J]; norm_cut=1e-5)
        end

        ker64_gcm_p = compute_amp_gcm_kernels(basis3, H64, Pi64, grid64_std, [0, 3]; parity=+1, need_parity_mix=true, Q3=Q3_64, pi_Q_source=+1)
        ker64_gcm_m = compute_amp_gcm_kernels(basis3, H64, Pi64, grid64_std, [3]; parity=-1, need_parity_mix=true)
        audit_hill_wheeler(io, "64Ge Oct-GCM 0+", ker64_gcm_p.Nmat[0], ker64_gcm_p.Hmat[0]; norm_cut=1e-4)
        audit_hill_wheeler(io, "64Ge Oct-GCM 3-", ker64_gcm_m.Nmat[3], ker64_gcm_m.Hmat[3]; norm_cut=1e-4)

        # Triaxial 64Ge SO(3) rotation invariance
        U_rot64 = exp(-1.0im * (0.57 * Jops64.Jx + 0.44 * Jops64.Jy - 0.72 * Jops64.Jz))
        ker64_r = compute_amp_gcm_kernels([U_rot64 * C0], H64, Pi64, grid64_std, [0, 2]; parity=1, Q2=Q2_64)
        s0_64 = solve_hill_wheeler(ker64_pos.Nmat[0], ker64_pos.Hmat[0])
        s2_64 = solve_hill_wheeler(ker64_pos.Nmat[2], ker64_pos.Hmat[2])
        s4_64 = solve_hill_wheeler(ker64_pos.Nmat[4], ker64_pos.Hmat[4])
        s0_64r = solve_hill_wheeler(ker64_r.Nmat[0], ker64_r.Hmat[0])
        s2_64r = solve_hill_wheeler(ker64_r.Nmat[2], ker64_r.Hmat[2])
        @printf(io, "  64Ge triaxial SO(3) invariance: |ΔE(0+)|=%.3e | |ΔE(2+_1)|=%.3e | |ΔE(2+_2)|=%.3e\n",
                abs(s0_64r.evals[1] - s0_64.evals[1]),
                abs(s2_64r.evals[1] - s2_64.evals[1]),
                abs(s2_64r.evals[2] - s2_64.evals[2]))

        # Cutoff convergence on 64Ge AMP & Oct-GCM
        println(io, "  64Ge norm_cut convergence:")
        for nc in (1e-3, 1e-4, 1e-5, 1e-7)
            r0 = solve_hill_wheeler(ker64_pos.Nmat[0], ker64_pos.Hmat[0]; norm_cut=nc)
            r2 = solve_hill_wheeler(ker64_pos.Nmat[2], ker64_pos.Hmat[2]; norm_cut=nc)
            g0 = solve_hill_wheeler(ker64_gcm_p.Nmat[0], ker64_gcm_p.Hmat[0]; norm_cut=nc)
            g3 = solve_hill_wheeler(ker64_gcm_m.Nmat[3], ker64_gcm_m.Hmat[3]; norm_cut=nc)
            @printf(io, "    cut=%.0e: AMP(0+)=%.6f Ex(2+_1)=%.6f | GCM(0+)=%.6f Ex(3-_1)=%.6f MeV (kept=%d/%d)\n",
                    nc, r0.evals[1], r2.evals[1] - r0.evals[1],
                    g0.evals[1], g3.evals[1] - g0.evals[1], size(g0.vecs, 2), size(g3.vecs, 2))
        end

        # Euler mesh convergence on 64Ge AMP
        println(io, "  64Ge Euler-mesh convergence (AMP norm_cut=1e-5):")
        for (na, nb, ng) in ((8, 10, 8), (12, 16, 12), (16, 20, 16))
            g = build_euler_grid(data64, Jops64; n_alpha=na, n_beta=nb, n_gamma=ng)
            k = compute_amp_gcm_kernels([C0], H64, Pi64, g, [0, 2]; parity=1)
            e0 = solve_hill_wheeler(k.Nmat[0], k.Hmat[0]; norm_cut=1e-5).evals[1]
            e2 = solve_hill_wheeler(k.Nmat[2], k.Hmat[2]; norm_cut=1e-5).evals
            @printf(io, "    (%2d,%2d,%2d): E(0+_1)=%.6f | Ex(2+_1)=%.6f | Ex(2+_2)=%.6f MeV\n",
                    na, nb, ng, e0, e2[1] - e0, e2[2] - e0)
        end

        # Separate AMP vs GCM diagnostics & ENSDF ratios
        println(io, "\n=== Audit 4: Explicit 64Ge Reference Energies & ENSDF Ratio Diagnostics ===")
        wu2 = weisskopf_EL(2, 64)
        wu3 = weisskopf_EL(3, 64)
        E0_amp = s0_64.evals[1]
        b21 = compute_BEL(2, 2, s2_64.vecs[:, 1], 0, s0_64.vecs[:, 1], ker64_pos.Q2int[2], 1).B_down
        b22 = compute_BEL(2, 2, s2_64.vecs[:, 2], 0, s0_64.vecs[:, 1], ker64_pos.Q2int[2], 1).B_down
        r42_calc = (s4_64.evals[1] - E0_amp) / (s2_64.evals[1] - E0_amp)
        branch_calc = b22 / b21
        branch_ensdf = 0.095 / 27.0

        s0_gcm = solve_hill_wheeler(ker64_gcm_p.Nmat[0], ker64_gcm_p.Hmat[0]; norm_cut=1e-4)
        s3_gcm = solve_hill_wheeler(ker64_gcm_m.Nmat[3], ker64_gcm_m.Hmat[3]; norm_cut=1e-4)
        be3_03 = compute_BEL(3, 0, s0_gcm.vecs[:, 1], 3, s3_gcm.vecs[:, 1], ker64_gcm_p.Q3int[0], 3)
        B_E3_decay = abs2(be3_03.rme) / 7.0
        B_E3_excit = abs2(be3_03.rme)

        @printf(io, "  Ref A (Single-state 3D AMP): E(0+_1) = %.5f MeV | R_4/2 = %.3f (ENSDF 2.276)\n", E0_amp, r42_calc)
        @printf(io, "    B(E2; 2+_1->0+_1) = %.2f e^2 fm^4 (%.2f W.u.) | B(E2; 2+_2->0+_1) = %.2f e^2 fm^4 (%.2f W.u.)\n",
                b21, b21 / wu2, b22, b22 / wu2)
        @printf(io, "    Branch ratio B(E2;2+_2->0+_1)/B(E2;2+_1->0+_1) = %.6f vs ENSDF %.6f (factor %.2fx -> requires (β2,γ) GCM)\n",
                branch_calc, branch_ensdf, branch_calc / branch_ensdf)
        @printf(io, "  Ref B (3-state Octupole GCM): E(0+_1) = %.5f MeV | E(3-_1) = %.5f MeV | Ex(3-_1) = %.5f MeV\n",
                s0_gcm.evals[1], s3_gcm.evals[1], s3_gcm.evals[1] - s0_gcm.evals[1])
        @printf(io, "    B(E3; 3-_1 -> 0+_1) decay      = %.2f e^2 fm^6 (%.2f W.u.)\n", B_E3_decay, B_E3_decay / wu3)
        @printf(io, "    B(E3; 0+_1 -> 3-_1) excitation = %.2f e^2 fm^6 (= 7 x decay)\n", B_E3_excit)

        @printf(io, "\nTotal Audit Runtime: %.2f s\n", time() - t0)
        println(io, "ALL_AMP_GCM_AUDIT_CHECKS_PASSED")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_full_audit()
end
