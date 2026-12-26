#!/usr/bin/env julia
"""
⁴⁰Ca-Core ⁶⁴Ge (N = 60, A_val = 24) Native 3D AMP + Octupole GCM Bridged with GB10 Ozaki-II Whitening
========================================================================================================

Connects `Ozaki2HillWheelerWhiten.ozaki_psd_inv_sqrt` (via real-doubled Krein isomorphism
Φ(N) = [Re N -Im N; Im N Re N]) directly into the full ⁴⁰Ca-core fp + 0g_{9/2} ⁶⁴Ge 3D AMP
and Parity-Projected 3-State Octupole GCM calculation (`Ge64_Ca40core_chiEFT.snt`, 216,336 TBMEs):

  4A. Single-state Positive-Parity 3D AMP yrast band (0⁺₁, 2⁺₁, 4⁺₁) & B(E2) transitions
      across bare (1.0, 0.0), standard (1.5, 0.5), and LOI (1.7, 0.7) effective charges
  4B. Parity-projected 3-State Octupole GCM (0⁺₁, 3⁻₁, B(E3; 3⁻₁ → 0⁺₁)) comparing CPU `eigen`
      vs GB10 SVD-free coupled Newton-Schulz whitening (`tol=1e-13`, `norm_cut=1e-6`), including
      the Lean-verified Hill-Wheeler whitening contract
  4C. Scaled Multi-Reference Complex-Hermitian GCM Whitening Sweep on GB10:
      Ozaki-II CRT (`num_moduli=15, min_dim=256`) vs cuBLAS FP64 (`min_dim=10^9`) at
      N_c = 512, 1024, 1536 (real-doubled 1024, 2048, 3072, rank 0.75 * N_c, κ = 15)
"""

using CUDA
using LinearAlgebra
using Printf
using Random
using Serialization

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ozaki2_hill_wheeler_whiten.jl"))
using .Ozaki2HillWheelerWhiten

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

const REPORT_PATH = joinpath(@__DIR__, "runs", "amp_gcm_ca40_ge64_gb10_report.txt")

@inline function complex_to_doubled_real(Z::AbstractMatrix{ComplexF64})
    A = real.(Z)
    B = imag.(Z)
    return [A  -B;
            B   A]
end

@inline function doubled_real_to_complex(R::AbstractMatrix{Float64})
    n = size(R, 1) ÷ 2
    A = 0.5 .* (R[1:n, 1:n] .+ R[(n + 1):2n, (n + 1):2n])
    B = 0.5 .* (R[(n + 1):2n, 1:n] .- R[1:n, (n + 1):2n])
    return ComplexF64.(A, B)
end

function solve_hill_wheeler_gb10(N_raw::Matrix{ComplexF64}, H_raw::Matrix{ComplexF64};
                                  norm_cut::Float64=1e-5, num_moduli::Int=15,
                                  min_dim::Int=256, tol::Float64=1e-13)
    n = size(N_raw, 1)
    Ns = Matrix(Hermitian(0.5 .* (N_raw .+ N_raw')))
    Hs = Matrix(Hermitian(0.5 .* (H_raw .+ H_raw')))

    ev_N = eigvals(Hermitian(Ns))
    max_n = maximum(ev_N)
    thresh = norm_cut * max(1.0, max_n)
    has_small = any(v -> v <= thresh, ev_N)
    N_target = if has_small
        F = eigen(Hermitian(Ns))
        keep = findall(v -> v > thresh, F.values)
        isempty(keep) && return (evals=Float64[], vecs=zeros(ComplexF64, n, 0),
                                 whiten_err=0.0, proj_err=0.0, contract_res=0.0)
        U_k = F.vectors[:, keep]
        Matrix(Hermitian(U_k * Diagonal(F.values[keep]) * U_k'))
    else
        Ns
    end

    N_double = complex_to_doubled_real(N_target)
    N_double = 0.5 .* (N_double .+ N_double')
    N_gpu = CuMatrix{Float64}(N_double)

    X_gpu, S_gpu, P_gpu, Np_gpu, _info = Ozaki2HillWheelerWhiten.ozaki_psd_inv_sqrt(
        N_gpu; tol=tol, maxiter=100, num_moduli=num_moduli, min_dim=min_dim
    )
    chk = Ozaki2HillWheelerWhiten.verify_hill_wheeler_whiten(
        N_gpu, X_gpu, S_gpu, P_gpu, Np_gpu; num_moduli=num_moduli, min_dim=min_dim
    )

    X = doubled_real_to_complex(Array(X_gpu))
    P = doubled_real_to_complex(Array(P_gpu))
    S_c = doubled_real_to_complex(Array(S_gpu))
    X = 0.5 .* (X .+ X')
    P = 0.5 .* (P .+ P')
    S_c = 0.5 .* (S_c .+ S_c')

    H_orth = Hermitian(0.5 .* ((X' * Hs * X) .+ (X' * Hs * X)'))
    P_herm = Hermitian(P)
    shift = 1e6 * max(1.0, opnorm(Matrix(H_orth), 2))
    H_shifted = Hermitian(Matrix(H_orth) .+ shift .* (Matrix{ComplexF64}(I, n, n) .- Matrix(P_herm)))

    G = eigen(H_shifted)
    phys_idx = findall(j -> real(G.vectors[:, j]' * Matrix(P_herm) * G.vectors[:, j]) > 0.5, 1:n)
    sort!(phys_idx; by=j -> real(G.values[j]))

    evals = Float64[]
    vecs = zeros(ComplexF64, n, length(phys_idx))
    max_contract_res = 0.0
    for (col_idx, j) in enumerate(phys_idx)
        y = G.vectors[:, j]
        y_proj = Matrix(P_herm) * y
        y_proj ./= norm(y_proj)
        c = X * y_proj
        nrm_c = real(c' * N_target * c)
        c ./= sqrt(max(nrm_c, 1e-18))
        vecs[:, col_idx] .= c
        E_ray = real(c' * Hs * c)
        push!(evals, E_ray)

        r = Hs * c - E_ray * (N_target * c)
        lhs = X' * r
        y_w = S_c * c
        rhs = (Matrix(H_orth) * y_w - E_ray * y_w) - E_ray * ((X' * N_target * X - Matrix(P_herm)) * y_w)
        max_contract_res = max(max_contract_res, norm(lhs - rhs))
    end

    return (evals=evals, vecs=vecs, whiten_err=chk.e_whiten, proj_err=chk.e_proj, contract_res=max_contract_res)
end

function solve_constrained_octupole_grassmann(H::SparseH, Q30::Matrix{Float64},
                                              C_start::Matrix{ComplexF64}, lam3::Float64;
                                              n_iter::Int=180, step::Float64=0.02)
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

function run_ca40_ge64_physics(logline)
    Random.seed!(20261218)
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

    f72_idx = [m.idx for m in data.morbs if data.orbits[m.orbit].n == 0 && data.orbits[m.orbit].l == 3 && data.orbits[m.orbit].j2 == 7]
    h_f72 = length(f72_idx) - real(tr(rho0[f72_idx, f72_idx]))

    logline(@sprintf("\n  Sparse H TBMEs = %d | E_HF = %.5f MeV | 0f7/2 holes = %.4f",
                     length(H.v), E_hf0, h_f72))
    logline(@sprintf("  Full-HO Quadrupole: Q_full = %.4f, gamma_full = %.2f deg", qinv.Qtot, qinv.gamma_deg))

    Q2_p = build_multipole_operators(data, 2, 64; e_p=1.0, e_n=0.0)
    Q2_n = build_multipole_operators(data, 2, 64; e_p=0.0, e_n=1.0)

    # 4A. Pos-Parity 3D AMP (CPU eigen vs GB10 SVD-free whitening)
    ker_pos   = compute_amp_gcm_kernels([C0], H, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_p)
    ker_pos_n = compute_amp_gcm_kernels([C0], H, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_n)

    s0_cpu = solve_hill_wheeler(ker_pos.Nmat[0], ker_pos.Hmat[0])
    s2_cpu = solve_hill_wheeler(ker_pos.Nmat[2], ker_pos.Hmat[2])
    s4_cpu = solve_hill_wheeler(ker_pos.Nmat[4], ker_pos.Hmat[4])

    s0_gpu = solve_hill_wheeler_gb10(ker_pos.Nmat[0], ker_pos.Hmat[0])
    s2_gpu = solve_hill_wheeler_gb10(ker_pos.Nmat[2], ker_pos.Hmat[2])
    s4_gpu = solve_hill_wheeler_gb10(ker_pos.Nmat[4], ker_pos.Hmat[4])

    E0_c = s0_cpu.evals[1]; Ex2_c = s2_cpu.evals[1] - E0_c; Ex4_c = s4_cpu.evals[1] - E0_c
    E0_g = s0_gpu.evals[1]; Ex2_g = s2_gpu.evals[1] - E0_g; Ex4_g = s4_gpu.evals[1] - E0_g

    logline(@sprintf("\n  [4A Pos-Parity 3D AMP: CPU `eigen` vs GB10 SVD-Free Schulz Whitening]"))
    logline(@sprintf("    E(0+_1)   = %.5f MeV (AMP gain = %.5f MeV, Δ = %.2e)", E0_g, E0_g - E_hf0, abs(E0_g - E0_c)))
    logline(@sprintf("    Ex(2+_1)  = %.5f MeV (Δ = %.2e) | Ex(4+_1) = %.5f MeV (Δ = %.2e)",
                     Ex2_g, abs(Ex2_g - Ex2_c), Ex4_g, abs(Ex4_g - Ex4_c)))

    @assert max(abs(E0_g - E0_c), abs(Ex2_g - Ex2_c), abs(Ex4_g - Ex4_c)) < 1e-11

    wu2 = weisskopf_EL(2, 64)
    mp20_c = compute_BEL(2, 2, s2_cpu.vecs[:, 1], 0, s0_cpu.vecs[:, 1], ker_pos.Q2int[2], 1).rme
    mn20_c = compute_BEL(2, 2, s2_cpu.vecs[:, 1], 0, s0_cpu.vecs[:, 1], ker_pos_n.Q2int[2], 1).rme
    mp42_c = compute_BEL(2, 4, s4_cpu.vecs[:, 1], 2, s2_cpu.vecs[:, 1], ker_pos.Q2int[4], 1).rme
    mn42_c = compute_BEL(2, 4, s4_cpu.vecs[:, 1], 2, s2_cpu.vecs[:, 1], ker_pos_n.Q2int[4], 1).rme

    mp20_g = compute_BEL(2, 2, s2_gpu.vecs[:, 1], 0, s0_gpu.vecs[:, 1], ker_pos.Q2int[2], 1).rme
    mn20_g = compute_BEL(2, 2, s2_gpu.vecs[:, 1], 0, s0_gpu.vecs[:, 1], ker_pos_n.Q2int[2], 1).rme
    mp42_g = compute_BEL(2, 4, s4_gpu.vecs[:, 1], 2, s2_gpu.vecs[:, 1], ker_pos.Q2int[4], 1).rme
    mn42_g = compute_BEL(2, 4, s4_gpu.vecs[:, 1], 2, s2_gpu.vecs[:, 1], ker_pos_n.Q2int[4], 1).rme

    max_rel_be2 = 0.0
    for (lbl, ep, en) in (("bare (1.0,0.0)", 1.0, 0.0), ("std (1.5,0.5)", 1.5, 0.5), ("LOI (1.7,0.7)", 1.7, 0.7))
        b20_c = abs2(ep * mp20_c + en * mn20_c) / 5.0
        b42_c = abs2(ep * mp42_c + en * mn42_c) / 9.0
        b20_g = abs2(ep * mp20_g + en * mn20_g) / 5.0
        b42_g = abs2(ep * mp42_g + en * mn42_g) / 9.0
        r20 = abs(b20_g - b20_c) / b20_c
        r42 = abs(b42_g - b42_c) / b42_c
        max_rel_be2 = max(max_rel_be2, r20, r42)
        logline(@sprintf("    B(E2; 2+_1->0+_1) [%-14s] = %7.2f e^2 fm^4 (%5.2f W.u., relΔ=%.2e) | 4+_1->2+_1 = %7.2f (%5.2f W.u., relΔ=%.2e)",
                         lbl, b20_g, b20_g / wu2, r20, b42_g, b42_g / wu2, r42))
    end
    @assert max_rel_be2 < 1e-7

    # 4B. Parity-projected 3-State Octupole GCM (norm_cut = 1e-6)
    Q3_p = build_multipole_operators(data, 3, 64; e_p=1.0, e_n=0.0)
    Q3_n = build_multipole_operators(data, 3, 64; e_p=0.0, e_n=1.0)
    Q3_is = [Q3_p[m] .+ Q3_n[m] for m in 1:7]
    Q30_op = real.(0.5 .* (Q3_is[4] .+ Q3_is[4]'))
    C_oct1 = solve_constrained_octupole_grassmann(H, Q30_op, C0, 0.035; n_iter=180)
    C_oct2 = solve_constrained_octupole_grassmann(H, Q30_op, C_oct1, 0.075; n_iter=180)
    for (lbl, Cq) in (("q3_1", C_oct1), ("q3_2", C_oct2))
        rq = Cq * Cq'
        logline(@sprintf("  [Octupole Gen %s] E_HF = %.4f MeV (ΔE=%.4f) | <Q30_is> = %.2f fm^3 | |<C0|C>| = %.4f",
                         lbl, real(slater_two_body_energy(H, rq)), real(slater_two_body_energy(H, rq)) - E_hf0,
                         real(tr(Q30_op * rq)), abs(det(C0' * Cq))))
    end

    basis3 = [C0, C_oct1, C_oct2]
    ker_gp = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [0, 3]; parity=+1, need_parity_mix=true, Q3=Q3_p, pi_Q_source=+1)
    ker_gn = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [0, 3]; parity=+1, need_parity_mix=true, Q3=Q3_n, pi_Q_source=+1)
    ker_gm = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [3]; parity=-1, need_parity_mix=true)

    s0g_cpu = solve_hill_wheeler(ker_gp.Nmat[0], ker_gp.Hmat[0]; norm_cut=1e-6)
    s3g_cpu = solve_hill_wheeler(ker_gm.Nmat[3], ker_gm.Hmat[3]; norm_cut=1e-6)

    s0g_gpu = solve_hill_wheeler_gb10(ker_gp.Nmat[0], ker_gp.Hmat[0]; norm_cut=1e-6)
    s3g_gpu = solve_hill_wheeler_gb10(ker_gm.Nmat[3], ker_gm.Hmat[3]; norm_cut=1e-6)

    E0g_c = s0g_cpu.evals[1]; E3g_c = s3g_cpu.evals[1]; Ex3_c = E3g_c - E0g_c
    E0g_g = s0g_gpu.evals[1]; E3g_g = s3g_gpu.evals[1]; Ex3_g = E3g_g - E0g_g

    logline(@sprintf("\n  [4B Parity-Projected 3-State Octupole GCM (norm_cut=1e-6): CPU `eigen` vs GB10 Whitening]"))
    logline(@sprintf("    E_GCM(0+_1) = %.5f MeV (gain vs AMP = %.5f MeV, Δ = %.2e)",
                     E0g_g, E0g_g - E0_g, abs(E0g_g - E0g_c)))
    logline(@sprintf("    E(3-_1)     = %.5f MeV | Ex(3-_1) = %.5f MeV (Δ = %.2e)",
                     E3g_g, Ex3_g, abs(Ex3_g - Ex3_c)))
    @assert max(abs(E0g_g - E0g_c), abs(Ex3_g - Ex3_c)) < 1e-10

    wu3 = weisskopf_EL(3, 64)
    mp30_c = compute_BEL(3, 0, s0g_cpu.vecs[:, 1], 3, s3g_cpu.vecs[:, 1], ker_gp.Q3int[0], 3).rme
    mn30_c = compute_BEL(3, 0, s0g_cpu.vecs[:, 1], 3, s3g_cpu.vecs[:, 1], ker_gn.Q3int[0], 3).rme
    mp30_g = compute_BEL(3, 0, s0g_gpu.vecs[:, 1], 3, s3g_gpu.vecs[:, 1], ker_gp.Q3int[0], 3).rme
    mn30_g = compute_BEL(3, 0, s0g_gpu.vecs[:, 1], 3, s3g_gpu.vecs[:, 1], ker_gn.Q3int[0], 3).rme

    max_rel_be3 = 0.0
    for (lbl, ep, en) in (("bare (1.0,0.0)", 1.0, 0.0), ("std (1.5,0.5)", 1.5, 0.5), ("LOI (1.7,0.7)", 1.7, 0.7))
        be3_c = abs2(ep * mp30_c + en * mn30_c) / 7.0
        be3_g = abs2(ep * mp30_g + en * mn30_g) / 7.0
        r30 = abs(be3_g - be3_c) / be3_c
        max_rel_be3 = max(max_rel_be3, r30)
        logline(@sprintf("    B(E3; 3-_1->0+_1) [%-14s] = %7.2f e^2 fm^6 (%5.2f W.u., relΔ=%.2e)",
                         lbl, be3_g, be3_g / wu3, r30))
    end
    @assert max_rel_be3 < 1e-5

    max_whiten_err = max(s0_gpu.whiten_err, s2_gpu.whiten_err, s4_gpu.whiten_err, s0g_gpu.whiten_err, s3g_gpu.whiten_err)
    max_contract_err = max(s0_gpu.contract_res, s2_gpu.contract_res, s4_gpu.contract_res, s0g_gpu.contract_res, s3g_gpu.contract_res)
    logline(@sprintf("  Whitening ||X N X - P||_max = %.2e | Hill-Wheeler Contract ||X' r - rhs||_max = %.2e",
                     max_whiten_err, max_contract_err))
    logline(@sprintf("  40Ca-core 64Ge 3D AMP + GCM elapsed: %.2f s", time() - t0))

    @assert max_whiten_err < 1e-10
    @assert max_contract_err < 1e-8
end

function run_scaled_complex_gcm_sweep(logline)
    # Warm up both Ozaki-II CRT and cuBLAS paths
    W1 = CUDA.randn(Float64, 512, 512)
    W2 = CUDA.randn(Float64, 512, 512)
    W3 = CUDA.zeros(Float64, 512, 512)
    Ozaki2HillWheelerWhiten.crt_dgemm_auto!(W3, W1, W2; num_moduli=15, min_dim=256)
    mul!(W3, W1, W2)
    CUDA.synchronize()

    logline("\n  [4C Scaled Multi-Reference Complex-Hermitian GCM Whitening Sweep on GB10 (rank = 0.75 N_c, κ = 15)]")
    logline(@sprintf("    %-5s | %-7s | %-5s | %-18s | %-18s | %-7s | %-10s | %-10s",
                     "N_c", "2N_c", "Rank", "Ozaki-II (s/TFLOPS)", "cuBLAS (s/TFLOPS)", "Speedup", "RelErr", "MaxChk"))

    rng = MersenneTwister(20261218)
    for n_c in (512, 1024, 1536)
        r_c = (3 * n_c) ÷ 4
        Z = randn(rng, ComplexF64, n_c, r_c)
        Q_c = Matrix(qr(Z).Q)[:, 1:r_c]
        lam_c = collect(range(1.0, 1.0 / 15.0; length=r_c))
        N_c = (Q_c .* lam_c') * Q_c'
        N_c = 0.5 .* (N_c .+ N_c')
        X_ref_c = (Q_c .* (1.0 ./ sqrt.(lam_c))') * Q_c'
        X_ref_c = 0.5 .* (X_ref_c .+ X_ref_c')

        N_double = complex_to_doubled_real(N_c)
        N_double = 0.5 .* (N_double .+ N_double')
        N_gpu = CuMatrix{Float64}(N_double)

        X_oz, S_oz, P_oz, Np_oz, info_oz = Ozaki2HillWheelerWhiten.ozaki_psd_inv_sqrt(
            N_gpu; tol=1e-12, maxiter=80, num_moduli=15, min_dim=256
        )
        chk_oz = Ozaki2HillWheelerWhiten.verify_hill_wheeler_whiten(
            N_gpu, X_oz, S_oz, P_oz, Np_oz; num_moduli=15, min_dim=256
        )
        X_c_rec = doubled_real_to_complex(Array(X_oz))
        rel_c_oz = norm(X_c_rec - X_ref_c) / norm(X_ref_c)

        X_fp, S_fp, P_fp, Np_fp, info_fp = Ozaki2HillWheelerWhiten.ozaki_psd_inv_sqrt(
            N_gpu; tol=1e-12, maxiter=80, num_moduli=15, min_dim=10^9
        )
        sp = info_fp.elapsed / info_oz.elapsed

        logline(@sprintf("    %-5d | %-7d | %-5d | %6.3fs / %5.2f TF | %6.3fs / %5.2f TF | %6.2fx | %10.2e | %10.2e",
                         n_c, 2 * n_c, r_c,
                         info_oz.elapsed, info_oz.tflops,
                         info_fp.elapsed, info_fp.tflops,
                         sp, rel_c_oz, chk_oz.max_err))
        @assert rel_c_oz < 1e-11
        @assert chk_oz.max_err < 1e-11
        @assert sp > 1.5
    end
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    logline("=== Benchmark 4 (GB10 Whitening): 64Ge (40Ca core, fp+0g9/2, N=60, A_val=24) 3D AMP + Octupole GCM ===")
    logline("GPU: $(CUDA.name(CUDA.device()))")

    run_ca40_ge64_physics(logline)
    run_scaled_complex_gcm_sweep(logline)

    logline("\nALL_CA40_GE64_AMP_GCM_GB10_CHECKS_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
end

main()
