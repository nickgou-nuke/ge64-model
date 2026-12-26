#!/usr/bin/env julia
#=
Native 3D Angular-Momentum & Parity Projection + Hill-Wheeler GCM CLI Driver
==============================================================================
Thin wrapper delegating core projection and Hill-Wheeler physics to `NuclearV2.AMPGCM3D`.
=#

using LinearAlgebra
using Printf
using Serialization

if isdefined(Main, :NuclearV2) && isdefined(Main.NuclearV2, :AMPGCM3D)
    using Main.NuclearV2.AMPGCM3D
else
    if !isdefined(@__MODULE__, :AMPGCM3D)
        include(joinpath(@__DIR__, "src", "AMPGCM", "AMPGCM3D.jl"))
    end
    using .AMPGCM3D
end

# ---------------------------------------------------------------------------
# Independent Algebra & Projection Self-Tests
# ---------------------------------------------------------------------------

function run_internal_self_tests(data, H::SparseH, Jops, Q2, Q3, grid::EulerGrid)
    println("=== Internal Engine Self-Tests ===")
    for n in (8, 12)
        R = randn(ComplexF64, n, n)
        A = R - transpose(R)
        pf = pfaffian(A)
        d = det(A)
        err = abs(pf^2 - d) / max(1.0, abs(d))
        @printf("  [Self-Test 1] Pfaffian n=%2d: |pf(A)^2 - det(A)|/|det(A)| = %.3e\n", n, err)
        @assert err < 1e-12
    end

    Jp = Jops.Jx + 1.0im * Jops.Jy
    Jm = Jops.Jx - 1.0im * Jops.Jy
    for (L, QL) in ((2, Q2), (3, Q3))
        max_comm = 0.0
        max_herm = 0.0
        for mu in -L:L
            Op = QL[mu + L + 1]
            Op_neg = QL[-mu + L + 1]
            sgn = iseven(mu) ? 1.0 : -1.0
            max_herm = max(max_herm, norm(Op' - sgn * Op_neg) / max(1.0, norm(Op)))
            cz = norm((Jops.Jz * Op - Op * Jops.Jz) - mu * Op) / max(1.0, norm(Op))
            max_comm = max(max_comm, cz)
            if mu < L
                Op_p = QL[mu + 1 + L + 1]
                fac = sqrt(Float64(L * (L + 1) - mu * (mu + 1)))
                cp = norm((Jp * Op - Op * Jp) - fac * Op_p) / max(1.0, norm(Op))
                max_comm = max(max_comm, cp)
            end
            if mu > -L
                Op_m = QL[mu - 1 + L + 1]
                fac = sqrt(Float64(L * (L + 1) - mu * (mu - 1)))
                cm = norm((Jm * Op - Op * Jm) - fac * Op_m) / max(1.0, norm(Op))
                max_comm = max(max_comm, cm)
            end
        end
        @printf("  [Self-Test 2] SU(2) tensor L=%d: max comm err = %.3e | conj err = %.3e\n", L, max_comm, max_herm)
        @assert max_comm < 1e-12 && max_herm < 1e-12
    end

    cb, wb = gauss_legendre(length(grid.betas))
    max_orth = 0.0
    for J1 in 0:4, J2 in 0:4, M in -min(J1, J2):min(J1, J2), K in -min(J1, J2):min(J1, J2)
        val = sum(wb[i] * wigner_d(J1, M, K, acos(cb[i])) * wigner_d(J2, M, K, acos(cb[i])) for i in eachindex(cb))
        tgt = (J1 == J2) ? 2.0 / (2 * J1 + 1) : 0.0
        max_orth = max(max_orth, abs(val - tgt))
    end
    @printf("  [Self-Test 3] Wigner d-matrix Gauss-Legendre orth err (J<=4): %.3e\n", max_orth)
    @assert max_orth < 1e-13
end

# ---------------------------------------------------------------------------
# Benchmark Runner
# ---------------------------------------------------------------------------

function run_benchmark_o16(io::IO, d16)
    data = load_snt_mscheme(d16[:snt_path]; A_target=20)
    H = build_sparse_H(data)
    Jops = build_J_operators(data)
    Pi_op = build_parity_operator(data)

    C_ne20 = extract_slater_orbitals(d16[:ne20][:rho], 4)
    E_ne20_chk = real(slater_two_body_energy(H, C_ne20 * C_ne20'))
    @printf(io, "\n=== Benchmark 1: 20Ne (16O core, sd-shell) Native 3D AMP ===\n")
    @printf(io, "  Slater energy check: |E_AMP(0) - E_HFB| = %.3e MeV\n", abs(E_ne20_chk - d16[:ne20][:E_hfb]))
    @assert abs(E_ne20_chk - d16[:ne20][:E_hfb]) < 1e-9

    grid = build_euler_grid(data, Jops; n_alpha=12, n_beta=16, n_gamma=12)
    Q2_ne = build_multipole_operators(data, 2, 20; e_p=1.5, e_n=0.5)
    Q3_ne = build_multipole_operators(data, 3, 20; e_p=1.5, e_n=0.5)
    run_internal_self_tests(data, H, Jops, Q2_ne, Q3_ne, grid)

    ker = compute_amp_gcm_kernels([C_ne20], H, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_ne)
    norm_sum = sum(real(tr(ker.Nmat[J])) for J in (0, 2, 4))
    sol0 = solve_hill_wheeler(ker.Nmat[0], ker.Hmat[0])
    sol2 = solve_hill_wheeler(ker.Nmat[2], ker.Hmat[2])
    sol4 = solve_hill_wheeler(ker.Nmat[4], ker.Hmat[4])
    E0 = sol0.evals[1]
    @printf(io, "  Norm trace sum (J=0,2,4) = %.6f (<= 1.0)\n", norm_sum)
    @printf(io, "  E(0+_1) = %.5f MeV (AMP gain = %.5f MeV below HFB)\n", E0, E0 - d16[:ne20][:E_hfb])
    @printf(io, "  E_x(2+_1) = %.5f MeV | E_x(4+_1) = %.5f MeV (R_4/2 = %.3f)\n",
            sol2.evals[1] - E0, sol4.evals[1] - E0, (sol4.evals[1] - E0) / (sol2.evals[1] - E0))

    be2_20 = compute_BEL(2, 2, sol2.vecs[:, 1], 0, sol0.vecs[:, 1], ker.Q2int[2], 1)
    be2_42 = compute_BEL(2, 4, sol4.vecs[:, 1], 2, sol2.vecs[:, 1], ker.Q2int[4], 1)
    be2_02 = compute_BEL(2, 0, sol0.vecs[:, 1], 2, sol2.vecs[:, 1], ker.Q2int[0], 1)
    recip_err = abs(5.0 * be2_20.B_down - be2_02.B_down) / max(1e-12, 5.0 * be2_20.B_down)
    wu20 = weisskopf_EL(2, 20)
    @printf(io, "  Native B(E2; 2+_1 -> 0+_1) = %.3f e^2 fm^4 (%.2f W.u.) [reciprocity err = %.3e]\n",
            be2_20.B_down, be2_20.B_down / wu20, recip_err)
    @printf(io, "  Native B(E2; 4+_1 -> 2+_1) = %.3f e^2 fm^4 (%.2f W.u.)\n",
            be2_42.B_down, be2_42.B_down / wu20)
    @assert recip_err < 1e-10

    U_rot = exp(-1.0im * (0.61 * Jops.Jx - 0.37 * Jops.Jy + 0.88 * Jops.Jz))
    C_rot = U_rot * C_ne20
    ker_rot = compute_amp_gcm_kernels([C_rot], H, Pi_op, grid, [0, 2]; parity=1, Q2=Q2_ne)
    s0r = solve_hill_wheeler(ker_rot.Nmat[0], ker_rot.Hmat[0])
    s2r = solve_hill_wheeler(ker_rot.Nmat[2], ker_rot.Hmat[2])
    be2_20_r = compute_BEL(2, 2, s2r.vecs[:, 1], 0, s0r.vecs[:, 1], ker_rot.Q2int[2], 1)
    @printf(io, "  SO(3) invariance check: |ΔE(0+)|=%.3e MeV | |ΔE(2+)|=%.3e MeV | |ΔB(E2)|=%.3e\n",
            abs(s0r.evals[1] - E0), abs(s2r.evals[1] - sol2.evals[1]), abs(be2_20_r.B_down - be2_20.B_down))
    @assert abs(s0r.evals[1] - E0) < 1e-10 && abs(s2r.evals[1] - sol2.evals[1]) < 1e-10 && abs(be2_20_r.B_down - be2_20.B_down) < 1e-9

    data24 = load_snt_mscheme(d16[:snt_path]; A_target=24)
    H24 = build_sparse_H(data24)
    C_mg24 = extract_slater_orbitals(d16[:mg24][0.0][:rho], 8)
    E_mg24_chk = real(slater_two_body_energy(H24, C_mg24 * C_mg24'))
    @printf(io, "\n=== Benchmark 2: 24Mg Triaxial (γ_full = %.2f°) Native 3D K-Mixed AMP ===\n", d16[:mg24][0.0][:gamma_full])
    @printf(io, "  Slater energy check: |E_AMP(0) - E_HFB| = %.3e MeV\n", abs(E_mg24_chk - d16[:mg24][0.0][:E_hfb]))
    @assert abs(E_mg24_chk - d16[:mg24][0.0][:E_hfb]) < 1e-9

    Q2_mg = build_multipole_operators(data24, 2, 24; e_p=1.5, e_n=0.5)
    ker24 = compute_amp_gcm_kernels([C_mg24], H24, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_mg)
    s0_24 = solve_hill_wheeler(ker24.Nmat[0], ker24.Hmat[0])
    s2_24 = solve_hill_wheeler(ker24.Nmat[2], ker24.Hmat[2])
    s4_24 = solve_hill_wheeler(ker24.Nmat[4], ker24.Hmat[4])
    E0_24 = s0_24.evals[1]
    @printf(io, "  E(0+_1) = %.5f MeV (AMP gain = %.5f MeV)\n", E0_24, E0_24 - d16[:mg24][0.0][:E_hfb])
    @printf(io, "  E_x(2+_1) = %.5f MeV | E_x(2+_2, γ-band) = %.5f MeV | E_x(4+_1) = %.5f MeV\n",
            s2_24.evals[1] - E0_24, s2_24.evals[2] - E0_24, s4_24.evals[1] - E0_24)
    wu24 = weisskopf_EL(2, 24)
    b21_01 = compute_BEL(2, 2, s2_24.vecs[:, 1], 0, s0_24.vecs[:, 1], ker24.Q2int[2], 1).B_down
    b22_01 = compute_BEL(2, 2, s2_24.vecs[:, 2], 0, s0_24.vecs[:, 1], ker24.Q2int[2], 1).B_down
    b22_21 = compute_BEL(2, 2, s2_24.vecs[:, 2], 2, s2_24.vecs[:, 1], ker24.Q2int[2], 1).B_down
    b41_21 = compute_BEL(2, 4, s4_24.vecs[:, 1], 2, s2_24.vecs[:, 1], ker24.Q2int[4], 1).B_down
    @printf(io, "  Native B(E2; 2+_1 -> 0+_1) = %.3f e^2 fm^4 (%.2f W.u.)\n", b21_01, b21_01 / wu24)
    @printf(io, "  Native B(E2; 2+_2 -> 0+_1) = %.3f e^2 fm^4 (%.2f W.u.) | 2+_2 -> 2+_1 = %.3f e^2 fm^4 (%.2f W.u.)\n",
            b22_01, b22_01 / wu24, b22_21, b22_21 / wu24)
    @printf(io, "  Native B(E2; 4+_1 -> 2+_1) = %.3f e^2 fm^4 (%.2f W.u.)\n", b41_21, b41_21 / wu24)
end

function run_benchmark_64ge(io::IO)
    snt64 = joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt")
    d64 = deserialize(joinpath(@__DIR__, "runs", "64Ge", "64Ge_56Ni_gs_w0.00.jls"))
    data = load_snt_mscheme(snt64; A_target=64)
    H = build_sparse_H(data)
    Jops = build_J_operators(data)
    Pi_op = build_parity_operator(data)
    grid = build_euler_grid(data, Jops; n_alpha=12, n_beta=16, n_gamma=12)

    C0 = extract_slater_orbitals(real.(d64[:rho]), 8)
    E0_chk = real(slater_two_body_energy(H, C0 * C0'))
    @printf(io, "\n=== Benchmark 3: 64Ge (56Ni core, γ_full = 19.72°) Native 3D AMP + Parity-Projected Octupole GCM ===\n")
    @printf(io, "  Sparse H TBMEs = %d | Slater energy check: |E_AMP(0) - E_HFB| = %.3e MeV\n",
            length(H.v), abs(E0_chk - real(d64[:E_hfb])))
    @assert abs(E0_chk - real(d64[:E_hfb])) < 1e-9

    Q2_std = build_multipole_operators(data, 2, 64; e_p=1.5, e_n=0.5)
    ker_pos = compute_amp_gcm_kernels([C0], H, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_std)
    s0 = solve_hill_wheeler(ker_pos.Nmat[0], ker_pos.Hmat[0])
    s2 = solve_hill_wheeler(ker_pos.Nmat[2], ker_pos.Hmat[2])
    s4 = solve_hill_wheeler(ker_pos.Nmat[4], ker_pos.Hmat[4])
    E0_amp = s0.evals[1]
    @printf(io, "  [3A Pos-Parity 3D AMP] E(0+_1) = %.5f MeV (AMP gain = %.5f MeV)\n",
            E0_amp, E0_amp - real(d64[:E_hfb]))
    @printf(io, "    E_x(2+_1) = %.5f MeV | E_x(2+_2) = %.5f MeV | E_x(4+_1) = %.5f MeV\n",
            s2.evals[1] - E0_amp, s2.evals[2] - E0_amp, s4.evals[1] - E0_amp)
    wu2 = weisskopf_EL(2, 64)
    b2_std = compute_BEL(2, 2, s2.vecs[:, 1], 0, s0.vecs[:, 1], ker_pos.Q2int[2], 1).B_down
    @printf(io, "    Native B(E2; 2+_1 -> 0+_1) [(1.5,0.5)] = %.2f e^2 fm^4 (%.2f W.u.)\n", b2_std, b2_std / wu2)
    b2_22_01 = compute_BEL(2, 2, s2.vecs[:, 2], 0, s0.vecs[:, 1], ker_pos.Q2int[2], 1).B_down
    b2_41_21 = compute_BEL(2, 4, s4.vecs[:, 1], 2, s2.vecs[:, 1], ker_pos.Q2int[4], 1).B_down
    @printf(io, "    Native B(E2; 2+_2 -> 0+_1) = %.2f e^2 fm^4 (%.2f W.u.) | 4+_1 -> 2+_1 = %.2f e^2 fm^4 (%.2f W.u.)\n",
            b2_22_01, b2_22_01 / wu2, b2_41_21, b2_41_21 / wu2)

    Q3_std = build_multipole_operators(data, 3, 64; e_p=1.5, e_n=0.5)
    Q30_op = real.(0.5 .* (Q3_std[4] .+ Q3_std[4]'))
    C_oct1 = solve_constrained_octupole_slater(H, Q30_op, C0, 0.025)
    C_oct2 = solve_constrained_octupole_slater(H, Q30_op, C0, 0.055)
    for (lbl, Cq) in (("q3_1", C_oct1), ("q3_2", C_oct2))
        rho_q = Cq * Cq'
        pi_exp = real(tr(Pi_op * rho_q)) / 8.0
        q30_val = real(tr(Q30_op * rho_q))
        E_q = real(slater_two_body_energy(H, rho_q))
        @printf(io, "  [Octupole Generator %s] E_HF = %.4f MeV | <Q_30> = %.2f e fm^3 | <Pi>_sp = %.4f\n",
                lbl, E_q, q30_val, pi_exp)
    end

    basis3 = [C0, C_oct1, C_oct2]
    ker_gcm_p = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [0, 3]; parity=+1, need_parity_mix=true, Q3=Q3_std, pi_Q_source=+1)
    ker_gcm_m = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [3]; parity=-1, need_parity_mix=true)
    s0_gcm = solve_hill_wheeler(ker_gcm_p.Nmat[0], ker_gcm_p.Hmat[0]; norm_cut=1e-4)
    s3_gcm = solve_hill_wheeler(ker_gcm_m.Nmat[3], ker_gcm_m.Hmat[3]; norm_cut=1e-4)
    E0_gcm = s0_gcm.evals[1]
    E3_gcm = s3_gcm.evals[1]
    @printf(io, "  [3B Parity-Projected 3-State Octupole GCM]\n")
    @printf(io, "    E_GCM(0+_1) = %.5f MeV (gain vs single-state AMP = %.5f MeV)\n", E0_gcm, E0_gcm - E0_amp)
    @printf(io, "    E(3-_1) = %.5f MeV | E_x(3-_1) = %.5f MeV (vs Exp 2.970 MeV)\n", E3_gcm, E3_gcm - E0_gcm)

    be3_03 = compute_BEL(3, 0, s0_gcm.vecs[:, 1], 3, s3_gcm.vecs[:, 1], ker_gcm_p.Q3int[0], 3)
    B_E3_down = abs2(be3_03.rme) / 7.0
    wu3 = weisskopf_EL(3, 64)
    @printf(io, "    Native GCM B(E3; 3-_1 -> 0+_1) [(1.5,0.5)] = %.2f e^2 fm^6 (%.2f W.u.)\n",
            B_E3_down, B_E3_down / wu3)
    @printf(io, "    Note: in fp+0g9/2 (single Delta l=3 orbital pair 1p3/2 <-> 0g9/2), B(E3) scales as (e_p+e_n)^2;\n")
    @printf(io, "      0f7/2/sd cross-shell core breaking (40Ca core) adds the remaining collectivity up to ~9.3 W.u.\n")
end

struct TeeIO <: IO
    a::IO
    b::IO
end
Base.write(t::TeeIO, x::UInt8) = (write(t.a, x); write(t.b, x); 1)
Base.unsafe_write(t::TeeIO, p::Ptr{UInt8}, n::UInt) = (unsafe_write(t.a, p, n); unsafe_write(t.b, p, n))
Base.flush(t::TeeIO) = (flush(t.a); flush(t.b))

function main()
    report_path = joinpath(@__DIR__, "runs", "amp_gcm_3d_report.txt")
    open(report_path, "w") do f
        tee = TeeIO(stdout, f)
        t0 = time()
        d16 = deserialize(joinpath(@__DIR__, "runs", "o16_benchmarks.jls"))
        run_benchmark_o16(tee, d16)
        run_benchmark_64ge(tee)
        @printf(tee, "\nTotal 3D AMP + Octupole GCM runtime: %.2f s\n", time() - t0)
        println(tee, "ALL_3D_AMP_GCM_BENCHMARKS_PASSED")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
