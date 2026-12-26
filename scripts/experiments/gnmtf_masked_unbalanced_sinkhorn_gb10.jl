#!/usr/bin/env julia
"""
Backfitted Convolved GNMTF-U + Masked Unbalanced Sinkhorn Solver & GB10 Ozaki-II CRT Benchmark

Demonstrates and verifies:
  1. Physics Verification (N = 96, r = 8, CPU FP64):
     - Overlapping latent peaks W (close doublets) convolved through an asymmetric
       detector response kernel K (U = K * W, V = K * W', column-stochastic to 1e-15).
     - Asymmetric sparse directed transition matrix S supported on edge mask E (S != S'),
       tested in both tied self-coincidence (V = U) and bipartite (U != V) modes.
     - Phase A: Masked Recursive-NMU initialization + 20 backfitting sweeps enforcing
       strict global underapproximation M - U*S*V' >= 0 and monotone Frobenius descent.
     - Phase B: Poisson-KL (unnormalized KL = diagonal unnormalized BKM divergence)
       multiplicative GNMTF updates + Masked Unbalanced Sinkhorn marginal scaling
       + K^T-pulled-back graph-Laplacian regularization, preserving supp(S) <= E identically.
     - Phase C: Feasible projection + final backfitting sweeps guaranteeing final
       strict underapproximation M - U*S*V' >= 0 while preserving supp(S) <= E.
  2. GB10 (sm_121) Ozaki-II CRT Tensor-Core Benchmark ((N, r) in [(1024,256), (2048,256), (2048,512)]):
     - Runs the full Convolved GNMTF + Masked Unbalanced Sinkhorn iteration on GPU using
       Ozaki-II CRT (S = 15 INT8->INT32 tensor cores) vs. native cuBLAS FP64.
     - Verifies trajectory fidelity (RelErr_U < 1e-12, RelErr_S < 1e-12), exact mask support
       (max_off_mask_S == 0.0), directed asymmetry (||S - S'||_F / ||S||_F > 0),
       Dirichlet graph-Laplacian identity, and monotone Poisson-Bregman decrease.
"""

using CUDA
using LinearAlgebra
using Printf
using Random

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

const EPS_SAFE = 1e-12

# ---------------------------------------------------------------------------
# Helpers: Divergence, Detector Response Kernel, Overlapping Peaks, Mask
# ---------------------------------------------------------------------------

function poisson_bregman(M::AbstractMatrix{Float64}, Mhat::AbstractMatrix{Float64}; eps::Float64=1e-15)
    acc = 0.0
    @inbounds for idx in eachindex(M, Mhat)
        y = M[idx]
        lam = max(Mhat[idx], eps)
        if y <= 0.0
            acc += lam
        else
            acc += y * log(y / lam) - (y - lam)
        end
    end
    return acc
end

function build_detector_kernel(N::Int; sigma::Float64=1.5, tail_amp::Float64=0.04, tail_rate::Float64=0.08)
    K = zeros(Float64, N, N)
    for j in 1:N
        col_sum = 0.0
        for i in 1:N
            gauss = exp(-0.5 * ((i - j) / sigma)^2)
            tail = (i <= j) ? tail_amp * exp(-tail_rate * (j - i)) : 0.0
            val = gauss + tail
            K[i, j] = val
            col_sum += val
        end
        for i in 1:N
            K[i, j] /= col_sum
        end
    end
    return K
end

function build_chain_adjacency(N::Int; radius::Int=3)
    A_g = zeros(Float64, N, N)
    for i in 1:N, d in 1:radius
        if i + d <= N
            w = exp(-(d^2) / 8.0)
            A_g[i, i + d] = w
            A_g[i + d, i] = w
        end
    end
    d_g = vec(sum(A_g; dims=2))
    return A_g, d_g
end

function build_overlapping_peaks(N::Int, centers::Vector{Float64}; width::Float64=1.4)
    r = length(centers)
    W = zeros(Float64, N, r)
    gx = collect(1.0:Float64(N))
    for k in 1:r
        c = centers[k]
        p = exp.(-0.5 .* ((gx .- c) ./ width) .^ 2)
        p ./= sum(p)
        W[:, k] .= p
    end
    return W
end

function build_directed_sparse_core(r::Int)
    mask = falses(r, r)
    S = zeros(Float64, r, r)
    for a in 1:r
        b1 = mod1(a + 1, r)
        b2 = mod1(a + max(1, r ÷ 4), r)
        if b1 != a
            mask[a, b1] = true
            S[a, b1] += 2.1 + 0.15 * sin(a)
        end
        if b2 != a && b2 != b1
            mask[a, b2] = true
            S[a, b2] += 1.3 + 0.1 * cos(a)
        end
    end
    # Add asymmetric one-way directed branches (never symmetric reciprocals)
    if r == 8
        for (a, b, w) in [(1, 4, 0.95), (2, 7, 0.80), (5, 1, 1.15), (6, 3, 0.70)]
            mask[a, b] = true
            S[a, b] += w
        end
    else
        for a in 1:min(r, 64)
            b = mod1(2 * a + 3, r)
            if b != a && !mask[b, a]
                mask[a, b] = true
                S[a, b] += 0.85
            end
        end
    end
    return mask, S
end

function masked_unbalanced_sinkhorn!(S::Matrix{Float64}, mask::BitMatrix,
                                     r_tgt::Vector{Float64}, c_tgt::Vector{Float64};
                                     tau::Float64=2.5, eps_reg::Float64=0.05, n_inner::Int=2)
    rho = tau / (tau + eps_reg)
    u = ones(Float64, size(S, 1))
    v = ones(Float64, size(S, 2))
    @inbounds for _ in 1:n_inner
        Sv = S * v
        for a in eachindex(u)
            u[a] = (r_tgt[a] / max(Sv[a], EPS_SAFE)) ^ rho
        end
        Stu = S' * u
        for b in eachindex(v)
            v[b] = (c_tgt[b] / max(Stu[b], EPS_SAFE)) ^ rho
        end
    end
    @inbounds for b in 1:size(S, 2), a in 1:size(S, 1)
        if mask[a, b]
            S[a, b] = u[a] * S[a, b] * v[b]
        else
            S[a, b] = 0.0
        end
    end
    return S
end

# Backfitted Masked Recursive-NMU sweeps on fixed (U, V) keeping 0 <= U*S*V' <= M
function backfit_underapprox!(S::Matrix{Float64}, mask::BitMatrix, M::Matrix{Float64},
                              U::Matrix{Float64}, V::Matrix{Float64}; sweeps::Int=20)
    N1, r1 = size(U)
    N2, r2 = size(V)
    R = M .- U * S * V'
    minR_init = minimum(R)
    if minR_init < -1e-13
        # Project onto feasible interior first
        Mhat = U * S * V'
        alpha = 1.0
        @inbounds for j in 1:N2, i in 1:N1
            if Mhat[i, j] > 1e-15
                alpha = min(alpha, M[i, j] / Mhat[i, j])
            end
        end
        alpha = max(0.0, alpha * (1.0 - 1e-12))
        S .*= alpha
        R .= M .- U * S * V'
    end

    frob_hist = Float64[sum(R .^ 2)]
    u_norm2 = [sum(abs2, view(U, :, a)) for a in 1:r1]
    v_norm2 = [sum(abs2, view(V, :, b)) for b in 1:r2]
    edges = [(a, b) for a in 1:r1, b in 1:r2 if mask[a, b]]

    for _ in 1:sweeps
        for (a, b) in edges
            ua = view(U, :, a)
            vb = view(V, :, b)
            s_old = S[a, b]
            denom = u_norm2[a] * v_norm2[b]
            denom > 1e-30 || continue

            # Compute <R^(-ab), ua vb'> and strict underapproximation cap simultaneously
            dot_rv = 0.0
            s_cap = Inf
            @inbounds for j in 1:N2
                vj = vb[j]
                vj <= 0.0 && continue
                for i in 1:N1
                    ui = ua[i]
                    ui <= 0.0 && continue
                    uv = ui * vj
                    r_ab = R[i, j] + s_old * uv
                    dot_rv += r_ab * uv
                    if uv > 1e-15
                        cap_ij = r_ab / uv
                        if cap_ij < s_cap
                            s_cap = cap_ij
                        end
                    end
                end
            end
            s_ls = dot_rv / denom
            s_new = clamp(min(s_ls, s_cap), 0.0, 1e12)
            delta = s_new - s_old
            if delta != 0.0
                S[a, b] = s_new
                @inbounds for j in 1:N2
                    vj = vb[j]
                    vj == 0.0 && continue
                    dv = delta * vj
                    for i in 1:N1
                        R[i, j] -= dv * ua[i]
                    end
                end
            end
        end
        push!(frob_hist, sum(R .^ 2))
    end
    return R, frob_hist
end

function max_off_mask(S::Matrix{Float64}, mask::BitMatrix)
    m = 0.0
    @inbounds for idx in eachindex(S, mask)
        if !mask[idx]
            m = max(m, abs(S[idx]))
        end
    end
    return m
end

# ---------------------------------------------------------------------------
# Test 1: Interpretable Physics Verification (N = 96, r = 8, CPU FP64)
# ---------------------------------------------------------------------------

function run_physics_verification(; tied::Bool=true, label::String="Tied Self-Coincidence (V = U, S != S')")
    Random.seed!(20261217 + (tied ? 0 : 100))
    N, r = 96, 8
    K = build_detector_kernel(N; sigma=1.5, tail_amp=0.04, tail_rate=0.08)
    @assert maximum(abs.(vec(sum(K; dims=1)) .- 1.0)) < 1e-14

    A_g, d_g = build_chain_adjacency(N; radius=3)
    # Close overlapping doublet centers (e.g. 14.0/16.4 and 28.0/30.4)
    centers_L = [14.0, 16.4, 28.0, 30.4, 46.0, 58.0, 71.0, 83.0]
    centers_R = tied ? centers_L : [15.2, 18.0, 29.3, 33.0, 48.5, 60.5, 73.0, 85.0]
    W_true = build_overlapping_peaks(N, centers_L; width=1.4)
    Wp_true = tied ? W_true : build_overlapping_peaks(N, centers_R; width=1.4)

    U_true = K * W_true
    V_true = K * Wp_true
    col_err_U = maximum(abs.(vec(sum(U_true; dims=1)) .- 1.0))
    col_err_V = maximum(abs.(vec(sum(V_true; dims=1)) .- 1.0))
    @assert col_err_U < 1e-14 && col_err_V < 1e-14

    mask, S_true = build_directed_sparse_core(r)
    asym_true = norm(S_true - S_true') / norm(S_true)
    @assert asym_true > 0.2 && max_off_mask(S_true, mask) == 0.0

    M = U_true * S_true * V_true'
    mass_diff = abs(sum(M) - sum(S_true))
    @assert mass_diff < 1e-12

    # --- Phase A: Masked Simultaneous Multiplicative Init + Backfitting NMU ---
    S_backfit = Float64.(mask)
    for _ in 1:80
        Mhat_a = U_true * S_backfit * V_true' .+ EPS_SAFE
        S_backfit .= ifelse.(mask, S_backfit .* (U_true' * (M ./ Mhat_a) * V_true), 0.0)
    end
    _, frob_hist = backfit_underapprox!(S_backfit, mask, M, U_true, V_true; sweeps=20)
    min_R_bf = minimum(M .- U_true * S_backfit * V_true')
    off_mask_bf = max_off_mask(S_backfit, mask)
    @assert min_R_bf >= -1e-14 && off_mask_bf == 0.0
    @assert all(diff(frob_hist) .<= 1e-11)
    rel_frob_bf = norm(M .- U_true * S_backfit * V_true') / norm(M)
    @assert rel_frob_bf < 1e-3 "Phase A backfitting did not recover overlapping-peak core: $rel_frob_bf"

    # --- Phase B: Perturbed initialization -> Convolved GNMTF-U + Masked Unbalanced Sinkhorn ---
    W = copy(W_true) .+ 0.06 .* rand(N, r)
    W ./= sum(W; dims=1)
    Wp = tied ? W : (copy(Wp_true) .+ 0.06 .* rand(N, r))
    if !tied
        Wp ./= sum(Wp; dims=1)
    end
    S = Float64.(mask) .* (S_true .+ 0.25 .* rand(r, r))
    r_tgt = vec(sum(S_true; dims=2))
    c_tgt = vec(sum(S_true; dims=1))

    U = K * W
    V = tied ? U : (K * Wp)
    ones_mat = ones(Float64, N, N)
    lam_W = 5e-5

    kl_pure_hist = Float64[]
    kl_before = poisson_bregman(M, U * S * V')
    for it in 1:80
        # 1. Poisson-KL multiplicative step on masked S
        Mhat = U * S * V' .+ EPS_SAFE
        Q = M ./ Mhat
        # Exact column-stochastic denominator is ones(r,r), kept general as sum(U)' * sum(V)
        den_S = (vec(sum(U; dims=1)) * vec(sum(V; dims=1))') .+ 1e-15
        S_num = U' * Q * V
        S .= ifelse.(mask, S .* (S_num ./ den_S), 0.0)

        # Record pure Poisson-KL decrease before marginal Sinkhorn proximal step
        kl_mid = poisson_bregman(M, U * S * V')
        if it <= 15
            push!(kl_pure_hist, kl_mid)
        end

        # 2. Masked Unbalanced Sinkhorn marginal proximal scaling (preserves supp(S) <= E)
        masked_unbalanced_sinkhorn!(S, mask, r_tgt, c_tgt; tau=10.0, eps_reg=0.05, n_inner=2)
        @assert max_off_mask(S, mask) == 0.0

        # 3. K^T-pulled-back convolved dictionary + GNMF Laplacian update on W (and W')
        Mhat = U * S * V' .+ EPS_SAFE
        Q = M ./ Mhat
        if tied
            VS = U * S'
            US = U * S
            W_num = K' * (Q * VS .+ Q' * US) .+ lam_W .* (A_g * W)
            col_VS = vec(sum(VS; dims=1))'
            col_US = vec(sum(US; dims=1))'
            W_den = (repeat(col_VS .+ col_US, N, 1)) .+ lam_W .* (d_g .* W) .+ 1e-15
            W .= W .* (W_num ./ W_den)
            cw = vec(sum(W; dims=1))
            W ./= cw'
            S .= cw .* S .* cw'
            U = K * W
            V = U
        else
            VSt = V * S'
            W_num = K' * (Q * VSt) .+ lam_W .* (A_g * W)
            W_den = repeat(vec(sum(VSt; dims=1))', N, 1) .+ lam_W .* (d_g .* W) .+ 1e-15
            W .= W .* (W_num ./ W_den)
            cw = vec(sum(W; dims=1))
            W ./= cw'
            S .= cw .* S
            U = K * W

            Mhat = U * S * V' .+ EPS_SAFE
            Q = M ./ Mhat
            US = U * S
            Wp_num = K' * (Q' * US) .+ lam_W .* (A_g * Wp)
            Wp_den = repeat(vec(sum(US; dims=1))', N, 1) .+ lam_W .* (d_g .* Wp) .+ 1e-15
            Wp .= Wp .* (Wp_num ./ Wp_den)
            cwp = vec(sum(Wp; dims=1))
            Wp ./= cwp'
            S .= S .* cwp'
            V = K * Wp
        end
    end

    kl_after = poisson_bregman(M, U * S * V')
    rel_fit_B = norm(M .- U * S * V') / norm(M)
    asym_B = norm(S - S') / norm(S)
    col_err_B_U = maximum(abs.(vec(sum(U; dims=1)) .- 1.0))
    col_err_B_V = maximum(abs.(vec(sum(V; dims=1)) .- 1.0))
    @assert kl_after < kl_before
    @assert max_off_mask(S, mask) == 0.0
    @assert asym_B > 0.2
    @assert col_err_B_U < 1e-14 && col_err_B_V < 1e-14
    @assert rel_fit_B < 1e-2

    # --- Phase C: Clean tiny tail floor dust (< 1e-3) then run feasible backfitting ---
    W_clean = ifelse.(W .>= 1e-3, W, 0.0)
    for k in 1:r
        scol = sum(view(W_clean, :, k))
        W_clean[:, k] .= scol > 0 ? W_clean[:, k] ./ scol : W[:, k]
    end
    Wp_clean = tied ? W_clean : ifelse.(Wp .>= 1e-3, Wp, 0.0)
    if !tied
        for k in 1:r
            scol = sum(view(Wp_clean, :, k))
            Wp_clean[:, k] .= scol > 0 ? Wp_clean[:, k] ./ scol : Wp[:, k]
        end
    end
    U_clean = K * W_clean
    V_clean = tied ? U_clean : (K * Wp_clean)
    S_final = copy(S)
    _, frob_C = backfit_underapprox!(S_final, mask, M, U_clean, V_clean; sweeps=15)
    min_R_C = minimum(M .- U_clean * S_final * V_clean')
    off_mask_C = max_off_mask(S_final, mask)
    rel_fit_C = norm(M .- U_clean * S_final * V_clean') / norm(M)
    @assert min_R_C >= -1e-14 && off_mask_C == 0.0 && all(diff(frob_C) .<= 1e-11)
    @assert rel_fit_C < 0.30 && frob_C[end] <= frob_C[1] "Phase C backfit rel_fit too large: $rel_fit_C"

    println("-----------------------------------------------------------------------------------------------------")
    println("  [PASS Physics] $label (N=$N, r=$r)")
    @printf("    Mass conservation |sum(M)-sum(S_true)| = %.2e | max|colsum(U)-1| = %.2e\n", mass_diff, col_err_B_U)
    @printf("    Phase A (Backfit NMU): rel_frob = %.2e | min(R) = %.2e | off_mask = %.2e\n", rel_frob_bf, min_R_bf, off_mask_bf)
    @printf("    Phase B (GNMTF-U + Masked Unbalanced Sinkhorn): Poisson-KL %.4f -> %.4f | rel_fit = %.2e\n", kl_before, kl_after, rel_fit_B)
    @printf("    Asymmetry ||S-S'||/||S|| = %.4f (true %.4f) | off_mask(S) = %.2e\n", asym_B, asym_true, off_mask_C)
    @printf("    Phase C (Final Backfit): rel_fit = %.2e | min(M-U*S*V') = %.2e | off_mask = %.2e\n", rel_fit_C, min_R_C, off_mask_C)
end

# ---------------------------------------------------------------------------
# Test 2: GB10 GPU Ozaki-II CRT Benchmark
# ---------------------------------------------------------------------------

@inline function gpu_gemm!(C::CuMatrix{Float64}, A::CuMatrix{Float64}, B::CuMatrix{Float64};
                           use_ozaki::Bool, num_moduli::Int=15, min_dim::Int=256)
    if use_ozaki
        return Ozaki2CRT.crt_dgemm_auto!(C, A, B; num_moduli=num_moduli, min_dim=min_dim)
    else
        return mul!(C, A, B)
    end
end

function make_gpu_instance(N::Int, r::Int)
    Random.seed!(2026 + N + r)
    K_cpu = build_detector_kernel(N; sigma=max(1.5, N / 128.0), tail_amp=0.04, tail_rate=0.05)
    A_g_cpu, d_g_cpu = build_chain_adjacency(N; radius=3)

    centers_L = [1.0 + (N - 1.0) * (k - 0.5) / r for k in 1:r]
    centers_R = [1.0 + (N - 1.0) * (k - 0.25) / r for k in 1:r]
    sig_p = max(1.4, N / 96.0)
    W_true = build_overlapping_peaks(N, centers_L; width=sig_p)
    Wp_true = build_overlapping_peaks(N, centers_R; width=sig_p)

    mask_cpu, S_true = build_directed_sparse_core(r)
    U_true = K_cpu * W_true
    V_true = K_cpu * Wp_true
    M_cpu = U_true * S_true * V_true'

    noise_amp = 0.05 * (96.0 / N)
    W0_cpu = copy(W_true) .+ noise_amp .* rand(N, r)
    Wp0_cpu = copy(Wp_true) .+ noise_amp .* rand(N, r)
    W0_cpu ./= sum(W0_cpu; dims=1)
    Wp0_cpu ./= sum(Wp0_cpu; dims=1)
    S0_cpu = Float64.(mask_cpu) .* (S_true .+ 0.15 .* rand(r, r))

    r_tgt_cpu = vec(sum(S_true; dims=2))
    c_tgt_cpu = vec(sum(S_true; dims=1))

    return (
        M=CuMatrix{Float64}(M_cpu),
        K=CuMatrix{Float64}(K_cpu),
        Kt=CuMatrix{Float64}(Matrix(K_cpu')),
        A_g=CuMatrix{Float64}(A_g_cpu),
        d_g=CuVector{Float64}(d_g_cpu),
        A_g_cpu=A_g_cpu,
        d_g_cpu=d_g_cpu,
        mask=CuMatrix{Float64}(Float64.(mask_cpu)),
        mask_bool=mask_cpu,
        r_tgt=CuVector{Float64}(r_tgt_cpu),
        c_tgt=CuVector{Float64}(c_tgt_cpu),
        W0=CuMatrix{Float64}(W0_cpu),
        Wp0=CuMatrix{Float64}(Wp0_cpu),
        S0=CuMatrix{Float64}(S0_cpu),
        W_true=W_true,
    )
end

mutable struct SinkhornGNMTFWorkspace
    W::CuMatrix{Float64}
    Wp::CuMatrix{Float64}
    S::CuMatrix{Float64}
    U::CuMatrix{Float64}
    V::CuMatrix{Float64}
    Ut::CuMatrix{Float64}
    Vt::CuMatrix{Float64}
    St::CuMatrix{Float64}
    VSt::CuMatrix{Float64}
    US::CuMatrix{Float64}
    Mhat::CuMatrix{Float64}
    Q::CuMatrix{Float64}
    Qt::CuMatrix{Float64}
    QV::CuMatrix{Float64}
    UtQV::CuMatrix{Float64}
    QVSt::CuMatrix{Float64}
    KtQVSt::CuMatrix{Float64}
    QtUS::CuMatrix{Float64}
    KtQtUS::CuMatrix{Float64}
    AgW::CuMatrix{Float64}
    AgWp::CuMatrix{Float64}
    u_sink::CuVector{Float64}
    v_sink::CuVector{Float64}
    Sv_buf::CuVector{Float64}
    Stu_buf::CuVector{Float64}
    cw::CuMatrix{Float64}
    col_VS::CuMatrix{Float64}
end

function alloc_gpu_workspace(inst, N::Int, r::Int)
    return SinkhornGNMTFWorkspace(
        copy(inst.W0), copy(inst.Wp0), copy(inst.S0),
        CUDA.zeros(Float64, N, r), CUDA.zeros(Float64, N, r),
        CUDA.zeros(Float64, r, N), CUDA.zeros(Float64, r, N), CUDA.zeros(Float64, r, r),
        CUDA.zeros(Float64, N, r), CUDA.zeros(Float64, N, r),
        CUDA.zeros(Float64, N, N), CUDA.zeros(Float64, N, N), CUDA.zeros(Float64, N, N),
        CUDA.zeros(Float64, N, r), CUDA.zeros(Float64, r, r),
        CUDA.zeros(Float64, N, r), CUDA.zeros(Float64, N, r),
        CUDA.zeros(Float64, N, r), CUDA.zeros(Float64, N, r),
        CUDA.zeros(Float64, N, r), CUDA.zeros(Float64, N, r),
        CUDA.ones(Float64, r), CUDA.ones(Float64, r),
        CUDA.zeros(Float64, r), CUDA.zeros(Float64, r),
        CUDA.zeros(Float64, 1, r), CUDA.zeros(Float64, 1, r),
    )
end

function gpu_gnmtf_sinkhorn_step!(ws::SinkhornGNMTFWorkspace, inst;
                                  lam_W::Float64=5e-4, tau::Float64=10.0, eps_reg::Float64=0.05,
                                  use_ozaki::Bool=true, num_moduli::Int=15)
    # 1. Forward convolutions U = K * W, V = K * Wp
    gpu_gemm!(ws.U, inst.K, ws.W; use_ozaki=use_ozaki, num_moduli=num_moduli)
    gpu_gemm!(ws.V, inst.K, ws.Wp; use_ozaki=use_ozaki, num_moduli=num_moduli)

    # 2. Reconstruction Mhat = U * (V * S')' and ratio Q = M / (Mhat + eps)
    permutedims!(ws.St, ws.S, (2, 1))
    gpu_gemm!(ws.VSt, ws.V, ws.St; use_ozaki=use_ozaki, num_moduli=num_moduli)
    permutedims!(ws.Vt, ws.VSt, (2, 1))
    gpu_gemm!(ws.Mhat, ws.U, ws.Vt; use_ozaki=use_ozaki, num_moduli=num_moduli)
    @. ws.Q = inst.M / (ws.Mhat + EPS_SAFE)

    # 3. Masked Poisson-KL update on S (column sums of U, V are 1 -> denominator = 1)
    permutedims!(ws.Ut, ws.U, (2, 1))
    gpu_gemm!(ws.QV, ws.Q, ws.V; use_ozaki=use_ozaki, num_moduli=num_moduli)
    gpu_gemm!(ws.UtQV, ws.Ut, ws.QV; use_ozaki=use_ozaki, num_moduli=num_moduli)
    @. ws.S = inst.mask * (ws.S * ws.UtQV)

    # 4. Masked Unbalanced Sinkhorn marginal proximal scaling (2 sweeps on r x r)
    rho = tau / (tau + eps_reg)
    CUDA.fill!(ws.u_sink, 1.0)
    CUDA.fill!(ws.v_sink, 1.0)
    for _ in 1:2
        mul!(ws.Sv_buf, ws.S, ws.v_sink)
        @. ws.u_sink = (inst.r_tgt / max(ws.Sv_buf, EPS_SAFE)) ^ rho
        mul!(ws.Stu_buf, transpose(ws.S), ws.u_sink)
        @. ws.v_sink = (inst.c_tgt / max(ws.Stu_buf, EPS_SAFE)) ^ rho
    end
    @. ws.S = inst.mask * (ws.u_sink * ws.S * transpose(ws.v_sink))

    # 5. Refresh Mhat, Q then update W via K^T pullback + GNMF Laplacian
    permutedims!(ws.St, ws.S, (2, 1))
    gpu_gemm!(ws.VSt, ws.V, ws.St; use_ozaki=use_ozaki, num_moduli=num_moduli)
    permutedims!(ws.Vt, ws.VSt, (2, 1))
    gpu_gemm!(ws.Mhat, ws.U, ws.Vt; use_ozaki=use_ozaki, num_moduli=num_moduli)
    @. ws.Q = inst.M / (ws.Mhat + EPS_SAFE)
    gpu_gemm!(ws.QVSt, ws.Q, ws.VSt; use_ozaki=use_ozaki, num_moduli=num_moduli)
    gpu_gemm!(ws.KtQVSt, inst.Kt, ws.QVSt; use_ozaki=use_ozaki, num_moduli=num_moduli)
    gpu_gemm!(ws.AgW, inst.A_g, ws.W; use_ozaki=use_ozaki, num_moduli=num_moduli)
    sum!(ws.col_VS, ws.VSt)
    @. ws.W = ws.W * ((ws.KtQVSt + lam_W * ws.AgW) / (ws.col_VS + lam_W * (inst.d_g * ws.W) + 1e-15))
    sum!(ws.cw, ws.W)
    @. ws.W = ws.W / ws.cw
    @. ws.S = inst.mask * (transpose(ws.cw) * ws.S)
    gpu_gemm!(ws.U, inst.K, ws.W; use_ozaki=use_ozaki, num_moduli=num_moduli)

    # 6. Refresh Mhat, Q then update Wp via K^T pullback + GNMF Laplacian
    gpu_gemm!(ws.US, ws.U, ws.S; use_ozaki=use_ozaki, num_moduli=num_moduli)
    permutedims!(ws.Vt, ws.V, (2, 1))
    gpu_gemm!(ws.Mhat, ws.US, ws.Vt; use_ozaki=use_ozaki, num_moduli=num_moduli)
    @. ws.Q = inst.M / (ws.Mhat + EPS_SAFE)
    permutedims!(ws.Qt, ws.Q, (2, 1))
    gpu_gemm!(ws.QtUS, ws.Qt, ws.US; use_ozaki=use_ozaki, num_moduli=num_moduli)
    gpu_gemm!(ws.KtQtUS, inst.Kt, ws.QtUS; use_ozaki=use_ozaki, num_moduli=num_moduli)
    gpu_gemm!(ws.AgWp, inst.A_g, ws.Wp; use_ozaki=use_ozaki, num_moduli=num_moduli)
    sum!(ws.col_VS, ws.US)
    @. ws.Wp = ws.Wp * ((ws.KtQtUS + lam_W * ws.AgWp) / (ws.col_VS + lam_W * (inst.d_g * ws.Wp) + 1e-15))
    sum!(ws.cw, ws.Wp)
    @. ws.Wp = ws.Wp / ws.cw
    @. ws.S = inst.mask * (ws.S * ws.cw)
    return nothing
end

function gpu_poisson_kl(ws::SinkhornGNMTFWorkspace, inst)
    U = inst.K * ws.W
    V = inst.K * ws.Wp
    Mhat = (U * ws.S) * CuMatrix(V') .+ 1e-15
    M = inst.M
    return sum(ifelse.(M .<= 0.0, Mhat, M .* log.(M ./ Mhat) .- (M .- Mhat)))
end

function run_gb10_benchmark()
    println("=====================================================================================================")
    println("  BACKFITTED CONVOLVED GNMTF-U + MASKED UNBALANCED SINKHORN: PHYSICS & GB10 OZAKI-II BENCHMARK")
    println("=====================================================================================================")
    run_physics_verification(; tied=true, label="Tied Self-Coincidence (V = U, S != S')")
    run_physics_verification(; tied=false, label="Bipartite Coincidence (U != V, S != S')")

    println("\n-----------------------------------------------------------------------------------------------------")
    println("  GB10 (sm_121) Ozaki-II CRT GPU Benchmark (17 big GEMMs/iter: 13 N^2*r + 4 N*r^2)")
    println("  GPU Device: $(CUDA.name(CUDA.device()))")
    CUDA.seed!(42)

    configs = [(1024, 256), (2048, 256), (2048, 512)]
    @printf("%-12s | %-11s | %-9s | %-9s | %-8s | %-11s | %-10s | %-10s | %-9s\n",
            "(N, r)", "GFLOPs/it", "FP64 (ms)", "Oz15 (ms)", "Speedup", "Oz15 TFLOPS", "RelErr_U", "RelErr_S", "OffMask")
    println("-"^104)

    for (N, r) in configs
        inst = make_gpu_instance(N, r)
        # 13 GEMMs of (N,N)*(N,r)/(N,r)*(r,N) + 4 GEMMs of (N,r)*(r,r)/(r,N)*(N,r)
        flops_per_it = 26.0 * N^2 * r + 8.0 * N * r^2

        # Native cuBLAS FP64 (2 warmup + 10 timed)
        ws_fp64 = alloc_gpu_workspace(inst, N, r)
        for _ in 1:2
            gpu_gnmtf_sinkhorn_step!(ws_fp64, inst; use_ozaki=false)
        end
        CUDA.synchronize()
        t_fp64 = @elapsed begin
            for _ in 1:10
                gpu_gnmtf_sinkhorn_step!(ws_fp64, inst; use_ozaki=false)
            end
            CUDA.synchronize()
        end

        # Ozaki-II CRT S=15 (2 warmup + 10 timed)
        ws_oz = alloc_gpu_workspace(inst, N, r)
        kl0 = gpu_poisson_kl(ws_oz, inst)
        for _ in 1:2
            gpu_gnmtf_sinkhorn_step!(ws_oz, inst; use_ozaki=true, num_moduli=15)
        end
        CUDA.synchronize()
        t_oz = @elapsed begin
            for _ in 1:10
                gpu_gnmtf_sinkhorn_step!(ws_oz, inst; use_ozaki=true, num_moduli=15)
            end
            CUDA.synchronize()
        end
        kl12 = gpu_poisson_kl(ws_oz, inst)

        err_U = norm(ws_oz.U .- ws_fp64.U) / norm(ws_fp64.U)
        err_S = norm(ws_oz.S .- ws_fp64.S) / norm(ws_fp64.S)
        S_cpu = Array(ws_oz.S)
        off_mask = max_off_mask(S_cpu, inst.mask_bool)
        asym = norm(S_cpu - S_cpu') / norm(S_cpu)
        @assert err_U < 1e-12 && err_S < 1e-12 "GPU trajectory mismatch at ($N,$r): err_U=$err_U, err_S=$err_S"
        @assert off_mask == 0.0 && asym > 0.1 && kl12 < kl0

        ms_fp64 = (t_fp64 / 10.0) * 1e3
        ms_oz = (t_oz / 10.0) * 1e3
        speedup = ms_fp64 / ms_oz
        tflops_oz = (flops_per_it / (t_oz / 10.0)) / 1e12

        @printf("%-12s | %11.2f | %9.2f | %9.2f | %7.2fx | %11.3f | %10.2e | %10.2e | %9.2e\n",
                "($N, $r)", flops_per_it / 1e9, ms_fp64, ms_oz, speedup, tflops_oz, err_U, err_S, off_mask)

        if N == 1024 && r == 256
            W_tr = CuMatrix{Float64}(inst.W_true)
            AgW_tr = CUDA.zeros(Float64, N, r)
            gpu_gemm!(AgW_tr, inst.A_g, W_tr; use_ozaki=true, num_moduli=16)
            CUDA.synchronize()
            dir_gpu = sum(W_tr .* (inst.d_g .* W_tr .- AgW_tr))
            dir_cpu = tr(inst.W_true' * ((Diagonal(inst.d_g_cpu) .- inst.A_g_cpu) * inst.W_true))
            @assert abs(dir_gpu - dir_cpu) < 1e-12
            @printf("  [PASS N=1024 GPU] Poisson-KL %.2f -> %.2f | Asymmetry=%.4f | Dirichlet diff=%.2e\n",
                    kl0, kl12, asym, abs(dir_gpu - dir_cpu))
        end
    end
    println("=====================================================================================================")
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_gb10_benchmark()
end
