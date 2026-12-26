#!/usr/bin/env julia
"""
SVD-Free GB10 Ozaki-II Whitening Bridge into Native 3D AMP + Parity + Octupole GCM
===================================================================================

Connects `Ozaki2HillWheelerWhiten.ozaki_psd_inv_sqrt` (via real-doubled Krein
isomorphism Φ(N) = [Re N -Im N; Im N Re N]) directly into the ⁶⁴Ge 3D AMP +
Parity-Projected Octupole GCM kernels from `amp_gcm_3d_engine.jl`:

  1. Solves ⁶⁴Ge 0⁺₁, 2⁺₁, 2⁺₂, 4⁺₁, and parity-projected 3⁻₁ + 0⁺₁ GCM spectra
     and B(E2)/B(E3) transitions using GPU SVD-free coupled Newton-Schulz whitening
     and verifies exact agreement against CPU `eigen` whitening (|ΔE| < 1e-10 MeV).
  2. Verifies the Hill-Wheeler whitening residual contract on every GCM channel:
       X' r = (H̃ y - E y) - E (X' N X - P) y.
  3. Benchmarks large-scale complex-Hermitian GCM norm whitening (N_c = 1024,
     real-doubled 2048x2048, rank 768 complex) on GB10 Ozaki-II CRT vs cuBLAS FP64.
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

const REPORT_PATH = joinpath(@__DIR__, "runs", "amp_gcm_3d_gb10_whiten_report.txt")

@inline function complex_to_doubled_real(Z::AbstractMatrix{ComplexF64})
    A = real.(Z)
    B = imag.(Z)
    R = [A  -B;
         B   A]
    return R
end

@inline function doubled_real_to_complex(R::AbstractMatrix{Float64})
    n = size(R, 1) ÷ 2
    A = 0.5 .* (R[1:n, 1:n] .+ R[(n + 1):2n, (n + 1):2n])
    B = 0.5 .* (R[(n + 1):2n, 1:n] .- R[1:n, (n + 1):2n])
    return ComplexF64.(A, B)
end

function _power_spectral_bound_complex(Ns::Matrix{ComplexF64}; n_iter::Int=35)::Tuple{Float64,Float64}
    n = size(Ns, 1)
    n == 0 && return (0.0, 0.0)
    diag_re = [real(Ns[i, i]) for i in 1:n]
    i0 = argmax(diag_re)
    v = ComplexF64[0.1 * (cos(0.37 * i) + im * sin(0.61 * i)) for i in 1:n]
    v[i0] += 1.0 + 0.0im
    nv0 = norm(v)
    nv0 > 0.0 && (v ./= nv0)
    lmax_raw = 0.0
    for _ in 1:n_iter
        w = Ns * v
        nw = norm(w)
        nw == 0.0 && return (0.0, 0.0)
        v = w ./ nw
        lmax_raw = real(dot(v, Ns * v))
    end
    w_fin = Ns * v
    lmax_est = max(lmax_raw, norm(w_fin), 0.0)
    return (lmax_est, lmax_est * 1.02)
end

function _svd_free_spectral_cutoff_projector(
    Ns::Matrix{ComplexF64},
    norm_cut::Float64;
    num_moduli::Int=16,
    min_dim::Int=256,
)::Matrix{ComplexF64}
    n = size(Ns, 1)
    In = Matrix{ComplexF64}(I, n, n)
    norm_cut <= 0.0 && return In

    lmax_raw, lmax = _power_spectral_bound_complex(Ns; n_iter=35)
    lmax <= 0.0 && return zeros(ComplexF64, n, n)
    cut = norm_cut * max(1.0, lmax_raw)
    tau = cut / max(lmax, 1e-30)
    tau >= 1.0 && return zeros(ComplexF64, n, n)

    if 2 * n >= min_dim && CUDA.functional()
        R_ns = complex_to_doubled_real(Ns)
        R_ns = 0.5 .* (R_ns .+ transpose(R_ns))
        n2 = 2 * n
        dN = CuMatrix{Float64}(R_ns)
        I2 = CuMatrix{Float64}(I, n2, n2)
        dS = (1.0 / lmax) .* dN .- tau .* I2
        dS2 = similar(dS)
        dS4 = similar(dS)
        dPoly = similar(dS)
        dS_next = similar(dS)
        dDiff = similar(dS)
        for k in 1:75
            Ozaki2HillWheelerWhiten.Ozaki2CRT.crt_dgemm_auto!(dS2, dS, dS; num_moduli=num_moduli, min_dim=min_dim)
            Ozaki2HillWheelerWhiten.Ozaki2CRT.crt_dgemm_auto!(dS4, dS2, dS2; num_moduli=num_moduli, min_dim=min_dim)
            @. dPoly = 15.0 * I2 - 10.0 * dS2 + 3.0 * dS4
            Ozaki2HillWheelerWhiten.Ozaki2CRT.crt_dgemm_auto!(dS_next, dS, dPoly; num_moduli=num_moduli, min_dim=min_dim)
            @. dS_next = 0.125 * dS_next
            if k >= 8
                @. dDiff = dS_next - dS
                rel = norm(dDiff) / max(1.0, norm(dS_next))
                dS, dS_next = dS_next, dS
                rel <= 1e-14 && break
            else
                dS, dS_next = dS_next, dS
            end
        end
        dP = similar(dS)
        @. dP = 0.5 * (I2 + dS)
        dP2 = similar(dS)
        for _ in 1:2
            Ozaki2HillWheelerWhiten.Ozaki2CRT.crt_dgemm_auto!(dP2, dP, dP; num_moduli=num_moduli, min_dim=min_dim)
            @. dPoly = 3.0 * I2 - 2.0 * dP
            Ozaki2HillWheelerWhiten.Ozaki2CRT.crt_dgemm_auto!(dS_next, dP2, dPoly; num_moduli=num_moduli, min_dim=min_dim)
            dP, dS_next = dS_next, dP
        end
        P_cut = doubled_real_to_complex(Array(dP))
        return 0.5 .* (P_cut .+ P_cut')
    end

    # Pure matrix-multiply order-5 Newton-Schulz sign filter on S = Ns/lmax - tau*I (zero SVD/eigen)
    S = (1.0 / lmax) .* Ns .- tau .* In
    for k in 1:75
        S2 = S * S
        S4 = S2 * S2
        S_next = 0.125 .* (S * (15.0 .* In .- 10.0 .* S2 .+ 3.0 .* S4))
        S_next = 0.5 .* (S_next .+ S_next')
        if k >= 8 && norm(S_next - S) / max(1.0, norm(S_next)) <= 1e-14
            S = S_next
            break
        end
        S = S_next
    end
    P = 0.5 .* (In .+ S)
    P = 0.5 .* (P .+ P')
    for _ in 1:2
        P2 = P * P
        P = P2 * (3.0 .* In .- 2.0 .* P)
        P = 0.5 .* (P .+ P')
    end
    return P
end

"""
Solve the complex Hill-Wheeler generalized eigenproblem `H c = E N c` on GPU using
`Ozaki2HillWheelerWhiten.ozaki_psd_inv_sqrt` over the real-doubled matrix Φ(N).
If `norm_cut > 0` truncates spurious small norm eigenvalues below threshold, it applies an
SVD/eigen-free order-5 Newton-Schulz spectral cutoff projector `P_cut` first and runs
full SVD-free GPU whitening on `N_kept = P_cut N P_cut`.
"""
function solve_hill_wheeler_gb10(N_raw::Matrix{ComplexF64}, H_raw::Matrix{ComplexF64};
                                  norm_cut::Float64=1e-4, num_moduli::Int=16,
                                  min_dim::Int=256, tol::Float64=1e-13)
    n = size(N_raw, 1)
    Ns = Matrix(Hermitian(0.5 .* (N_raw .+ N_raw')))
    Hs = Matrix(Hermitian(0.5 .* (H_raw .+ H_raw')))

    # SVD/eigen-free spectral cutoff onto eigenvalues > norm_cut * max(1, lambda_max)
    P_cut = _svd_free_spectral_cutoff_projector(Ns, norm_cut; num_moduli=num_moduli, min_dim=min_dim)
    if norm(P_cut) < 1e-12
        return (evals=Float64[], vecs=zeros(ComplexF64, n, 0),
                whiten_err=0.0, proj_err=0.0, contract_res=0.0)
    end
    PNsP = P_cut * Ns * P_cut
    N_target = Matrix(Hermitian(0.5 .* (PNsP .+ PNsP')))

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
    X = 0.5 .* (X .+ X')
    P = 0.5 .* (P .+ P')

    # Restrict Hamiltonian cleanly to Range(P): H̃ = X' H X
    # Null space vectors have P y = 0; shift null space far above physical spectrum so kept states sort first
    H_orth = Hermitian(0.5 .* ((X' * Hs * X) .+ (X' * Hs * X)'))
    P_herm = Hermitian(P)
    shift = 1e6 * max(1.0, opnorm(Matrix(H_orth), 2))
    H_shifted = Hermitian(Matrix(H_orth) .+ shift .* (Matrix{ComplexF64}(I, n, n) .- Matrix(P_herm)))

    G = eigen(H_shifted)
    # Keep eigenstates residing inside Range(P)
    phys_idx = findall(j -> real(G.vectors[:, j]' * Matrix(P_herm) * G.vectors[:, j]) > 0.5, 1:n)
    sort!(phys_idx; by=j -> real(G.values[j]))

    y_mat = G.vectors[:, phys_idx]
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

        # Verify Lean-verified Hill-Wheeler whitening contract:
        # X' r = (H̃ y_w - E y_w) - E (X' N_target X - P) y_w  (with y_w = S c, c = X y_w)
        r = Hs * c - E_ray * (N_target * c)
        lhs = X' * r
        S_c = doubled_real_to_complex(Array(S_gpu))
        S_c = 0.5 .* (S_c .+ S_c')
        y_w = S_c * c
        rhs = (Matrix(H_orth) * y_w - E_ray * y_w) - E_ray * ((X' * N_target * X - Matrix(P_herm)) * y_w)
        max_contract_res = max(max_contract_res, norm(lhs - rhs))
    end

    return (evals=evals, vecs=vecs, whiten_err=chk.e_whiten, proj_err=chk.e_proj, contract_res=max_contract_res)
end

function run_ge64_cpu_vs_gb10_bridge(logline)
    Random.seed!(20261218)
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

    C_oct1 = solve_constrained_octupole_slater(H, Q30_op, C0, 0.025)
    C_oct2 = solve_constrained_octupole_slater(H, Q30_op, C0, 0.055)
    basis3 = [C0, C_oct1, C_oct2]

    ker_pos = compute_amp_gcm_kernels([C0], H, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_std)
    ker_gcm_p = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [0, 3]; parity=+1, need_parity_mix=true, Q3=Q3_std, pi_Q_source=+1)
    ker_gcm_m = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [3]; parity=-1, need_parity_mix=true)

    # CPU reference whitening (`eigen`)
    s0_cpu = solve_hill_wheeler(ker_pos.Nmat[0], ker_pos.Hmat[0])
    s2_cpu = solve_hill_wheeler(ker_pos.Nmat[2], ker_pos.Hmat[2])
    s4_cpu = solve_hill_wheeler(ker_pos.Nmat[4], ker_pos.Hmat[4])
    s0g_cpu = solve_hill_wheeler(ker_gcm_p.Nmat[0], ker_gcm_p.Hmat[0]; norm_cut=1e-4)
    s3g_cpu = solve_hill_wheeler(ker_gcm_m.Nmat[3], ker_gcm_m.Hmat[3]; norm_cut=1e-4)

    # GB10 SVD-free Ozaki-II whitening
    s0_gpu = solve_hill_wheeler_gb10(ker_pos.Nmat[0], ker_pos.Hmat[0])
    s2_gpu = solve_hill_wheeler_gb10(ker_pos.Nmat[2], ker_pos.Hmat[2])
    s4_gpu = solve_hill_wheeler_gb10(ker_pos.Nmat[4], ker_pos.Hmat[4])
    s0g_gpu = solve_hill_wheeler_gb10(ker_gcm_p.Nmat[0], ker_gcm_p.Hmat[0]; norm_cut=1e-4)
    s3g_gpu = solve_hill_wheeler_gb10(ker_gcm_m.Nmat[3], ker_gcm_m.Hmat[3]; norm_cut=1e-4)

    wu2 = weisskopf_EL(2, 64)
    wu3 = weisskopf_EL(3, 64)
    be2_cpu = compute_BEL(2, 2, s2_cpu.vecs[:, 1], 0, s0_cpu.vecs[:, 1], ker_pos.Q2int[2], 1).B_down
    be2_gpu = compute_BEL(2, 2, s2_gpu.vecs[:, 1], 0, s0_gpu.vecs[:, 1], ker_pos.Q2int[2], 1).B_down
    be3_cpu = abs2(compute_BEL(3, 0, s0g_cpu.vecs[:, 1], 3, s3g_cpu.vecs[:, 1], ker_gcm_p.Q3int[0], 3).rme) / 7.0
    be3_gpu = abs2(compute_BEL(3, 0, s0g_gpu.vecs[:, 1], 3, s3g_gpu.vecs[:, 1], ker_gcm_p.Q3int[0], 3).rme) / 7.0

    dE0  = abs(s0_gpu.evals[1] - s0_cpu.evals[1])
    dE2  = abs((s2_gpu.evals[1] - s0_gpu.evals[1]) - (s2_cpu.evals[1] - s0_cpu.evals[1]))
    dE4  = abs((s4_gpu.evals[1] - s0_gpu.evals[1]) - (s4_cpu.evals[1] - s0_cpu.evals[1]))
    dE0g = abs(s0g_gpu.evals[1] - s0g_cpu.evals[1])
    dEx3 = abs((s3g_gpu.evals[1] - s0g_gpu.evals[1]) - (s3g_cpu.evals[1] - s0g_cpu.evals[1]))
    dB2  = abs(be2_gpu - be2_cpu) / be2_cpu
    dB3  = abs(be3_gpu - be3_cpu) / be3_cpu
    max_whiten_err = max(s0_gpu.whiten_err, s2_gpu.whiten_err, s4_gpu.whiten_err, s0g_gpu.whiten_err, s3g_gpu.whiten_err)
    max_contract_err = max(s0_gpu.contract_res, s2_gpu.contract_res, s4_gpu.contract_res, s0g_gpu.contract_res, s3g_gpu.contract_res)

    logline("\n1. ⁶⁴Ge 3D AMP + Parity-Projected Octupole GCM (CPU `eigen` vs GB10 SVD-Free Schulz Whitening):")
    logline(@sprintf("   3A Single-State AMP: E(0⁺₁)=%.5f MeV (Δ=%.2e) | Ex(2⁺₁)=%.5f (Δ=%.2e) | Ex(4⁺₁)=%.5f (Δ=%.2e)",
                     s0_gpu.evals[1], dE0, s2_gpu.evals[1] - s0_gpu.evals[1], dE2,
                     s4_gpu.evals[1] - s0_gpu.evals[1], dE4))
    logline(@sprintf("   3A B(E2; 2⁺₁→0⁺₁)  = %.2f e²fm⁴ (%.2f W.u.) | rel ΔB(E2) = %.2e",
                     be2_gpu, be2_gpu / wu2, dB2))
    logline(@sprintf("   3B 3-State Oct GCM : E(0⁺₁)=%.5f MeV (Δ=%.2e) | Ex(3⁻₁)=%.5f MeV (Δ=%.2e)",
                     s0g_gpu.evals[1], dE0g, s3g_gpu.evals[1] - s0g_gpu.evals[1], dEx3))
    logline(@sprintf("   3B B(E3; 3⁻₁→0⁺₁)  = %.2f e²fm⁶ (%.2f W.u.) | rel ΔB(E3) = %.2e",
                     be3_gpu, be3_gpu / wu3, dB3))
    logline(@sprintf("   Whitening ||X N X - P||_max = %.2e | Hill-Wheeler Contract ||X'r - ...||_max = %.2e",
                     max_whiten_err, max_contract_err))

    @assert max(dE0, dE2, dE4, dE0g, dEx3) < 1e-12
    @assert max(dB2, dB3) < 1e-7
    @assert max_whiten_err < 1e-12
    @assert max_contract_err < 1e-12
end

function run_scaled_complex_gcm_benchmark(logline)
    # Warm-up 1024x1024 Ozaki-II + cuBLAS paths
    W1 = CUDA.randn(Float64, 512, 512)
    W2 = CUDA.randn(Float64, 512, 512)
    W3 = CUDA.zeros(Float64, 512, 512)
    Ozaki2HillWheelerWhiten.crt_dgemm_auto!(W3, W1, W2; num_moduli=15, min_dim=256)
    mul!(W3, W1, W2)
    CUDA.synchronize()

    rng = MersenneTwister(20261218)
    n_c = 1024
    r_c = 768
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
    chk_fp = Ozaki2HillWheelerWhiten.verify_hill_wheeler_whiten(
        N_gpu, X_fp, S_fp, P_fp, Np_fp; num_moduli=15, min_dim=10^9
    )
    sp = info_fp.elapsed / info_oz.elapsed

    logline("\n2. Large Complex-Hermitian Doubled-Real GCM Kernel Whitening (N_c=1024 -> 2048x2048 real, rank=768/1536, κ=15):")
    logline(@sprintf("   Ozaki-II CRT : %.3fs (pinv=%d, ns=%d iters, %.2f TFLOPS) | ||X_c - X_ref||/||X_ref|| = %.2e | max_chk = %.2e",
                     info_oz.elapsed, info_oz.pinv_iters, info_oz.ns_iters, info_oz.tflops, rel_c_oz, chk_oz.max_err))
    logline(@sprintf("   cuBLAS FP64  : %.3fs (%.2f TFLOPS, max_chk = %.2e) | Speedup = %.2fx",
                     info_fp.elapsed, info_fp.tflops, chk_fp.max_err, sp))

    @assert rel_c_oz < 1e-11
    @assert chk_oz.max_err < 1e-11
    @assert sp > 1.5
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("=== Native 3D AMP + Octupole GCM Bridged with GB10 SVD-Free Ozaki-II Whitening ===")
    logline("GPU: $(CUDA.name(CUDA.device()))")

    run_ge64_cpu_vs_gb10_bridge(logline)
    run_scaled_complex_gcm_benchmark(logline)

    logline("\nALL_AMP_GCM_GB10_WHITEN_CHECKS_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
end

main()
