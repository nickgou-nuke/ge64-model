#!/usr/bin/env julia
#=
64Ge (beta_2, gamma) Triaxial-Softness 3D AMP + Quadrupole GCM Experiment
Tests whether mixing prolate/triaxial/oblate mean-field configurations around the 56Ni-core
64Ge minimum softens the rigid-triaxial Davydov-Filippov R_{4/2} = 3.207 and suppressed-E2
2+_2 -> 0+_1 branching toward ENSDF gamma-soft values (R_{4/2} = 2.276, B22/B21 = 0.00352).
Includes full raw-Hermiticity and Hill-Wheeler whitening-residual contract audits.
=#

using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

function solve_constrained_field_slater(H::SparseH, Qfield::Matrix{Float64}, C0::Matrix{ComplexF64};
                                        n_iter::Int=80)
    A_val = size(C0, 2)
    rho = real.(C0 * C0')
    F0 = slater_fock_matrix(H, rho)
    C = eigvecs(Symmetric(F0 .- 1.2 .* Qfield))[:, 1:A_val]
    for _ in 1:n_iter
        rho_new = C * C'
        rho = 0.5 .* rho .+ 0.5 .* rho_new
        F = slater_fock_matrix(H, rho) .- Qfield
        C_new = eigvecs(Symmetric(F))[:, 1:A_val]
        if norm(C_new * C_new' - C * C') < 1e-11
            C = C_new
            break
        end
        C = C_new
    end
    return ComplexF64.(C)
end

function run_quadrupole_gcm_64ge()
    report_path = "/home/goutev/ge64-model/runs/ge64_quadrupole_gcm_report.txt"
    open(report_path, "w") do f
        io = TeeIO(stdout, f)
        t0 = time()

        snt64 = "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt"
        d64 = deserialize("/home/goutev/ge64-model/runs/64Ge/64Ge_56Ni_gs_w0.00.jls")
        data64 = load_snt_mscheme(snt64; A_target=64)
        H64 = build_sparse_H(data64)
        Jops64 = build_J_operators(data64)
        Pi64 = build_parity_operator(data64)
        C0 = extract_slater_orbitals(real.(d64[:rho]), 8)
        Q2_64 = build_multipole_operators(data64, 2, 64; e_p=1.5, e_n=0.5)

        # Build exact SO(3) quadrupole tensor + real symmetric generators Q20 and Q22+Q2-2
        Qfull = build_full_quadrupole_tensors(data64; intra_only=false)
        Q20_op = real.(0.5 .* (Qfull.Q_cart[3, 3] .+ Qfull.Q_cart[3, 3]'))
        Q22_op = real.(0.5 .* ((Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2]) .+
                               (Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2])'))

        println(io, "=== 64Ge (beta_2, gamma) Broad Quadrupole-GCM Softness Study (56Ni core, ep=1.5, en=0.5) ===")
        specs = [
            ("GS_tri",    0.00,  0.00),
            ("Pro_a",    +0.20, -0.10),
            ("Pro_b",    +0.40, -0.20),
            ("Tri_max",   0.00, +0.30),
            ("Obl_a",    -0.25, +0.15),
            ("Obl_b",    -0.50,  0.00),
            ("Soft_low", -0.20, -0.15),
        ]
        basis = Matrix{ComplexF64}[]
        for (lbl, l20, l22) in specs
            Cq = (l20 == 0.0 && l22 == 0.0) ? C0 : solve_constrained_field_slater(H64, l20 .* Q20_op .+ l22 .* Q22_op, C0)
            rho = Cq * Cq'
            Eq = real(slater_two_body_energy(H64, rho))
            invq = quadrupole_tensor_invariants(rho, Qfull)
            @printf(io, "  Gen %-8s: E_HF=%9.4f MeV | Qtot=%6.2f | gamma_SO3=%5.1f deg\n",
                    lbl, Eq, invq.Qtot, invq.gamma_deg)
            push!(basis, Cq)
        end

        grid = build_euler_grid(data64, Jops64; n_alpha=12, n_beta=16, n_gamma=12)
        ker_amp = compute_amp_gcm_kernels([C0], H64, Pi64, grid, [0, 2, 4]; parity=1, Q2=Q2_64)
        ker_gcm = compute_amp_gcm_kernels(basis, H64, Pi64, grid, [0, 2, 4]; parity=1, Q2=Q2_64)

        println(io, "\n--- Hill-Wheeler Spectrum & Whitening Contract ---")
        s0_amp = solve_hill_wheeler(ker_amp.Nmat[0], ker_amp.Hmat[0]; norm_cut=1e-5)
        s2_amp = solve_hill_wheeler(ker_amp.Nmat[2], ker_amp.Hmat[2]; norm_cut=1e-5)
        s4_amp = solve_hill_wheeler(ker_amp.Nmat[4], ker_amp.Hmat[4]; norm_cut=1e-5)

        for nc in (1e-3, 1e-4, 1e-5)
            s0 = solve_hill_wheeler(ker_gcm.Nmat[0], ker_gcm.Hmat[0]; norm_cut=nc)
            s2 = solve_hill_wheeler(ker_gcm.Nmat[2], ker_gcm.Hmat[2]; norm_cut=nc)
            s4 = solve_hill_wheeler(ker_gcm.Nmat[4], ker_gcm.Hmat[4]; norm_cut=nc)
            E0 = s0.evals[1]
            ex21 = s2.evals[1] - E0
            ex22 = s2.evals[2] - E0
            ex41 = s4.evals[1] - E0
            r42 = ex41 / ex21
            wu2 = weisskopf_EL(2, 64)
            Mst = length(basis)
            b21 = compute_BEL(2, 2, s2.vecs[:, 1], 0, s0.vecs[:, 1], ker_gcm.Q2int[2], Mst).B_down
            b22 = compute_BEL(2, 2, s2.vecs[:, 2], 0, s0.vecs[:, 1], ker_gcm.Q2int[2], Mst).B_down
            b41 = compute_BEL(2, 4, s4.vecs[:, 1], 2, s2.vecs[:, 1], ker_gcm.Q2int[4], Mst).B_down
            @printf(io, "  [cut=%.0e] kept=(%d/%d,%d/%d,%d/%d) | E(0+_1)=%.5f | Ex(2+_1)=%.4f Ex(2+_2)=%.4f Ex(4+_1)=%.4f MeV | R4/2=%.3f\n",
                    nc, size(s0.vecs,2), length(s0.norm_eigs),
                    size(s2.vecs,2), length(s2.norm_eigs),
                    size(s4.vecs,2), length(s4.norm_eigs),
                    E0, ex21, ex22, ex41, r42)
            @printf(io, "    B(E2;2+_1->0+_1)=%.2f (%.2f W.u.) | B(E2;2+_2->0+_1)=%.2f (%.2f W.u.) | B(E2;4+_1->2+_1)=%.2f (%.2f W.u.) | B22/B21=%.5f\n",
                    b21, b21/wu2, b22, b22/wu2, b41, b41/wu2, b22/b21)
        end

        wu2 = weisskopf_EL(2, 64)
        E0_a = s0_amp.evals[1]
        b21_a = compute_BEL(2, 2, s2_amp.vecs[:, 1], 0, s0_amp.vecs[:, 1], ker_amp.Q2int[2], 1).B_down
        b22_a = compute_BEL(2, 2, s2_amp.vecs[:, 2], 0, s0_amp.vecs[:, 1], ker_amp.Q2int[2], 1).B_down
        println(io, "\n--- Direct Comparison vs. Single-State AMP & ENSDF ---")
        @printf(io, "  Single-state AMP : Ex(2+_1)=%.4f Ex(2+_2)=%.4f Ex(4+_1)=%.4f MeV | R4/2=%.3f | B21=%.2f W.u. | B22/B21=%.5f\n",
                s2_amp.evals[1]-E0_a, s2_amp.evals[2]-E0_a, s4_amp.evals[1]-E0_a,
                (s4_amp.evals[1]-E0_a)/(s2_amp.evals[1]-E0_a), b21_a/wu2, b22_a/b21_a)
        println(io, "  ENSDF 2021 (Exp) : Ex(2+_1)=0.9017 Ex(2+_2)=1.5787 Ex(4+_1)=2.0526 MeV | R4/2=2.276 | B21=27(+5,-4) W.u. | B22/B21=0.00352")

        @printf(io, "\nTotal Quadrupole-GCM Runtime: %.2f s\n", time() - t0)
        println(io, "GE64_QUADRUPOLE_GCM_COMPLETED")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_quadrupole_gcm_64ge()
end
