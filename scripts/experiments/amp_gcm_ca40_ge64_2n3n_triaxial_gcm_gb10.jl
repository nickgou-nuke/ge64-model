#!/usr/bin/env julia
#=
Live 64Ge (40Ca core, fp+0g9/2, N=60, A_val=24) Chiral NN+2n3n 5-State (beta, gamma)
Triaxial Quadrupole GCM + 3D AMP Cross-Check: SVD vs GB10 Ozaki-II CRT Whitening.
=#

using CUDA
using LinearAlgebra
using Printf
using Serialization

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

const REPORT_PATH = joinpath(@__DIR__, "runs", "ca40_ge64_2n3n_triaxial_gcm_report.txt")

function solve_constrained_field_slater(H::SparseH, Qfield::Matrix{Float64}, C0::Matrix{ComplexF64};
                                        n_iter::Int=120)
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

function solve_unconstrained_grassmann_hf(H::SparseH, C_start::Matrix{ComplexF64};
                                          n_iter::Int=220, step::Float64=0.02)
    C = copy(C_start)
    for _ in 1:n_iter
        rho = C * C'
        F = ComplexF64.(slater_fock_matrix(H, real.(rho)))
        G = (I - rho) * (F * C)
        C = Matrix(qr(C .- step .* G).Q)
        norm(G) < 1e-7 && break
    end
    return C
end

function solve_pair_svd_crt(Nmat::Matrix{ComplexF64}, Hmat::Matrix{ComplexF64}; norm_cut::Float64)
    s_svd = solve_hill_wheeler(Nmat, Hmat; norm_cut=norm_cut)
    s_crt = solve_hill_wheeler_ozaki(Nmat, Hmat; norm_cut=norm_cut, tol=1e-12,
                                     use_gpu=true, use_crt=true, num_moduli=16, min_dim=1)
    dE = abs(s_crt.evals[1] - s_svd.evals[1])
    c1 = s_crt.vecs[:, 1]
    hw_res = norm(s_crt.W * (Hmat * c1 - s_crt.evals[1] * (Nmat * c1))) /
             max(1.0, abs(s_crt.evals[1]) * norm(c1))
    return s_svd, s_crt, dE, hw_res
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    t0 = time()
    logline("==================================================================================")
    logline("Live 64Ge (40Ca core, fp+0g9/2, N=60, A_val=24) Chiral NN+2n3n Triaxial (beta,gamma) GCM")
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
    C0 = solve_unconstrained_grassmann_hf(H, C_seed; n_iter=240)

    Q2_p = build_multipole_operators(data, 2, 64; e_p=1.0, e_n=0.0)
    Q2_n = build_multipole_operators(data, 2, 64; e_p=0.0, e_n=1.0)
    Qfull = build_full_quadrupole_tensors(data; intra_only=false)
    Q20_op = real.(0.5 .* (Qfull.Q_cart[3, 3] .+ Qfull.Q_cart[3, 3]'))
    Q22_op = real.(0.5 .* ((Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2]) .+
                           (Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2])'))

    specs = [
        ("GS_tri",   0.00,  0.00),
        ("Pro",     +0.18, -0.09),
        ("Tri_max",  0.00, +0.25),
        ("Obl",     -0.22, +0.12),
        ("Soft",    -0.15, -0.10),
    ]

    logline("\n--- 5-State (beta, gamma) Triaxial Generator Manifold (NN+2n3n) ---")
    basis5 = Matrix{ComplexF64}[]
    for (lbl, l20, l22) in specs
        Cq = (l20 == 0.0 && l22 == 0.0) ? C0 :
             solve_constrained_field_slater(H, l20 .* Q20_op .+ l22 .* Q22_op, C0; n_iter=120)
        rho = Cq * Cq'
        Eq = real(slater_two_body_energy(H, rho))
        invq = quadrupole_tensor_invariants(rho, Qfull)
        logline(@sprintf("  Gen %-8s (λ20=%+5.2f, λ22=%+5.2f): E_HF=%10.5f MeV | Qtot=%6.2f | gamma_SO3=%5.1f deg",
                         lbl, l20, l22, Eq, invq.Qtot, invq.gamma_deg))
        push!(basis5, Cq)
    end

    ker_amp_p = compute_amp_gcm_kernels([C0], H, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_p)
    ker_gcm_p = compute_amp_gcm_kernels(basis5, H, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_p)
    ker_gcm_n = compute_amp_gcm_kernels(basis5, H, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_n)

    s0_amp_s, s0_amp_c, _, _ = solve_pair_svd_crt(ker_amp_p.Nmat[0], ker_amp_p.Hmat[0]; norm_cut=1e-5)
    s2_amp_s, s2_amp_c, _, _ = solve_pair_svd_crt(ker_amp_p.Nmat[2], ker_amp_p.Hmat[2]; norm_cut=1e-5)
    s4_amp_s, s4_amp_c, _, _ = solve_pair_svd_crt(ker_amp_p.Nmat[4], ker_amp_p.Hmat[4]; norm_cut=1e-5)
    E0_amp = s0_amp_c.evals[1]

    logline("\n--- 3D AMP (1-State) vs 5-State Triaxial Quadrupole GCM: SVD vs GB10 Ozaki-II CRT ---")
    logline(@sprintf("  Single-ref AMP : E(0+_1)=%10.5f | Ex(2+_1)=%+9.5f | Ex(4+_1)=%+9.5f MeV",
                     E0_amp, s2_amp_c.evals[1] - E0_amp, s4_amp_c.evals[1] - E0_amp))

    wu2 = weisskopf_EL(2, 64)
    Mst = length(basis5)
    max_dE = 0.0
    max_rel_b = 0.0
    gcm_E0_1e5 = Inf

    for nc in (1e-4, 1e-5)
        s0_s, s0_c, de0, hw0 = solve_pair_svd_crt(ker_gcm_p.Nmat[0], ker_gcm_p.Hmat[0]; norm_cut=nc)
        s2_s, s2_c, de2, hw2 = solve_pair_svd_crt(ker_gcm_p.Nmat[2], ker_gcm_p.Hmat[2]; norm_cut=nc)
        s4_s, s4_c, de4, hw4 = solve_pair_svd_crt(ker_gcm_p.Nmat[4], ker_gcm_p.Hmat[4]; norm_cut=nc)
        max_dE = max(max_dE, de0, de2, de4)

        E0 = s0_c.evals[1]
        ex2 = s2_c.evals[1] - E0
        ex4 = s4_c.evals[1] - E0
        r42 = abs(ex2) > 1e-9 ? ex4 / ex2 : NaN
        if nc == 1e-5
            gcm_E0_1e5 = E0
        end

        logline(@sprintf("  [cut=%.0e] kept=(%2d/%2d, %2d/%2d, %2d/%2d) | E(0+_1)=%10.5f (ΔE_corr=%+.5f) | Ex(2+_1)=%+9.5f | Ex(4+_1)=%+9.5f | R42=%.3f | max|dE_crt|=%.2e | maxHW=%.2e",
                         nc, length(s0_c.evals), length(s0_s.norm_eigs),
                         length(s2_c.evals), length(s2_s.norm_eigs),
                         length(s4_c.evals), length(s4_s.norm_eigs),
                         E0, E0 - E0_amp, ex2, ex4, r42, max(de0, de2, de4), max(hw0, hw2, hw4)))

        mp20_s = compute_BEL(2, 2, s2_s.vecs[:, 1], 0, s0_s.vecs[:, 1], ker_gcm_p.Q2int[2], Mst).rme
        mn20_s = compute_BEL(2, 2, s2_s.vecs[:, 1], 0, s0_s.vecs[:, 1], ker_gcm_n.Q2int[2], Mst).rme
        mp20_c = compute_BEL(2, 2, s2_c.vecs[:, 1], 0, s0_c.vecs[:, 1], ker_gcm_p.Q2int[2], Mst).rme
        mn20_c = compute_BEL(2, 2, s2_c.vecs[:, 1], 0, s0_c.vecs[:, 1], ker_gcm_n.Q2int[2], Mst).rme

        mp42_s = compute_BEL(2, 4, s4_s.vecs[:, 1], 2, s2_s.vecs[:, 1], ker_gcm_p.Q2int[4], Mst).rme
        mn42_s = compute_BEL(2, 4, s4_s.vecs[:, 1], 2, s2_s.vecs[:, 1], ker_gcm_n.Q2int[4], Mst).rme
        mp42_c = compute_BEL(2, 4, s4_c.vecs[:, 1], 2, s2_c.vecs[:, 1], ker_gcm_p.Q2int[4], Mst).rme
        mn42_c = compute_BEL(2, 4, s4_c.vecs[:, 1], 2, s2_c.vecs[:, 1], ker_gcm_n.Q2int[4], Mst).rme

        for (lbl, ep, en) in (("bare (1.0,0.0)", 1.0, 0.0), ("std (1.5,0.5)", 1.5, 0.5), ("LOI (1.7,0.7)", 1.7, 0.7))
            b20_s = abs2(ep * mp20_s + en * mn20_s) / 5.0
            b20_c = abs2(ep * mp20_c + en * mn20_c) / 5.0
            b42_s = abs2(ep * mp42_s + en * mn42_s) / 9.0
            b42_c = abs2(ep * mp42_c + en * mn42_c) / 9.0
            r20 = abs(b20_c - b20_s) / b20_s
            r42_b = abs(b42_c - b42_s) / b42_s
            max_rel_b = max(max_rel_b, r20, r42_b)
            logline(@sprintf("    [%-14s] B(E2;2+->0+)=%7.2f (%.2f Wu, rel=%.2e) | B(E2;4+->2+)=%7.2f (%.2f Wu, rel=%.2e)",
                             lbl, b20_c, b20_c / wu2, r20, b42_c, b42_c / wu2, r42_b))
        end
    end

    logline(@sprintf("\nSummary: max |dE_crt| = %.2e MeV | max rel_err B(E2) = %.2e | elapsed = %.1fs",
                     max_dE, max_rel_b, time() - t0))
    @assert max_dE < 1e-8 "max |dE_crt|=$max_dE exceeded 1e-8"
    @assert max_rel_b < 1e-7 "max rel_err B(E2)=$max_rel_b exceeded 1e-7"
    @assert gcm_E0_1e5 <= E0_amp + 1e-6 "Variational GCM E0=$gcm_E0_1e5 exceeded AMP E0=$E0_amp"

    logline("ALL_CA40_GE64_2N3N_TRIAXIAL_GCM_CHECKS_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", REPORT_PATH)
end

main()
