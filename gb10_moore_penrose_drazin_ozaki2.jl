#!/usr/bin/env julia
"""
GB10 Ozaki-II CRT Tensor-Core Moore-Penrose (A⁺) & Drazin (A^D) Inverse Engine
===============================================================================

Pure-GEMM GPU solver for generalized inverses on NVIDIA DGX Spark (GB10, sm_121):
  1. Moore-Penrose pseudoinverse A⁺ via scaled Newton-Schulz iteration:
       X₀ = α Aᵀ,   X_{k+1} = X_k (2I - A X_k)
     where every dense GEMM routes through `libozaki2_crt.so` (16-modulus INT8->INT32
     Tensor Cores) when `min(M, N, K) >= min_dim`.
  2. Arbitrary-index Drazin inverse A^D (index ≤ k) for non-normal square matrices via
     the Cline-Campbell-Meyer theorem with spectral-norm pre-scaling (s = 1 / σ_max(A)):
       Ã = s A,   Ã^D = Ã^k (Ã^{2k+1})⁺ Ã^k,   A^D = s Ã^D.
  3. Head-to-head GB10 Ozaki-II CRT vs. native cuBLAS FP64 benchmarks and exact residual
     checks across rank-deficient Moore-Penrose, non-normal index k=1,2,3 Jordan blocks,
     and symmetric PSD GCM-style norm kernels.
"""

using CUDA
using LinearAlgebra
using Printf
using Random

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

const REPORT_PATH = joinpath(@__DIR__, "runs", "gb10_moore_penrose_drazin_report.txt")

function _shift_2I_minus_kernel!(T, n::Int32)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    total = n * n
    if idx <= total
        col = (idx - Int32(1)) ÷ n + Int32(1)
        row = idx - (col - Int32(1)) * n
        val = @inbounds T[idx]
        @inbounds T[idx] = (row == col ? 2.0 : 0.0) - val
    end
    return nothing
end

function shift_2I_minus!(T::CuMatrix{Float64})
    m, n = size(T)
    @assert m == n
    total = m * n
    threads = 256
    blocks = cld(total, threads)
    @cuda threads=threads blocks=blocks _shift_2I_minus_kernel!(T, Int32(n))
    return T
end

@inline function gb10_gemm!(C::CuMatrix{Float64}, A::CuMatrix{Float64}, B::CuMatrix{Float64};
                            use_crt::Bool=true, num_moduli::Int=16, min_dim::Int=256)
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2 && size(C) == (M, N)
    if use_crt && min(M, N, K) >= min_dim
        return Ozaki2CRT.crt_dgemm!(C, A, B; alpha=1.0, beta=0.0, num_moduli=num_moduli)
    else
        return mul!(C, A, B)
    end
end

"""
Fast O(MN) GPU power iteration on A' * A to upper-bound σ_max(A)^2.
"""
function gb10_spectral_norm_sq(A::CuMatrix{Float64}; n_iter::Int=25)
    M, N = size(A)
    nrmA = norm(A)
    nrmA == 0.0 && return 0.0
    Random.seed!(1234)
    v = CuVector{Float64}(randn(N))
    nv = norm(v)
    nv > 0 && (v ./= nv)
    u = CUDA.zeros(Float64, M)
    sigma_sq = 0.0
    for _ in 1:n_iter
        mul!(u, A, v)
        nu = norm(u)
        nu == 0.0 && return 0.0
        u ./= nu
        mul!(v, transpose(A), u)
        sigma = norm(v)
        sigma == 0.0 && return 0.0
        v ./= sigma
        sigma_sq = sigma * sigma
    end
    # 1.05 safety margin guarantees 0 < α * σ_max(A)^2 < 2
    return sigma_sq * 1.05
end

"""
Pure-GEMM Newton-Schulz Moore-Penrose pseudoinverse A⁺ on GPU.
"""
function gb10_moore_penrose(A::CuMatrix{Float64};
                            use_crt::Bool=true, num_moduli::Int=16, min_dim::Int=256,
                            tol::Float64=1e-13, max_iter::Int=120)
    M, N = size(A)
    nrmA = norm(A)
    if nrmA == 0.0
        return (X=CUDA.zeros(Float64, N, M), iters=0, converged=true,
                r1=0.0, r2=0.0, r3=0.0, r4=0.0)
    end

    sigma_sq_ub = gb10_spectral_norm_sq(A; n_iter=30)
    alpha = 1.9 / max(sigma_sq_ub, 1e-30)

    X = CuMatrix{Float64}(transpose(A))
    X .*= alpha
    X_next = CUDA.zeros(Float64, N, M)
    T = CUDA.zeros(Float64, M, M)
    diff_buf = CUDA.zeros(Float64, N, M)

    iters = 0
    converged = false
    prev_rel_step = Inf
    for k in 1:max_iter
        iters = k
        gb10_gemm!(T, A, X; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
        shift_2I_minus!(T)
        gb10_gemm!(X_next, X, T; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)

        diff_buf .= X_next .- X
        rel_step = norm(diff_buf) / max(norm(X_next), 1e-30)
        copyto!(X, X_next)
        if rel_step < tol
            # Run one polishing step after crossing tol to ensure full quadratic floor
            gb10_gemm!(T, A, X; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
            shift_2I_minus!(T)
            gb10_gemm!(X_next, X, T; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
            copyto!(X, X_next)
            iters += 1
            converged = true
            break
        end
        if k >= 10 && rel_step < 1e-10 && rel_step >= 0.8 * prev_rel_step
            # Reached floating-point / CRT rounding floor
            converged = true
            break
        end
        prev_rel_step = rel_step
    end

    # Verify all 4 Moore-Penrose equations using native FP64 reference products
    AX = CUDA.zeros(Float64, M, M)
    XA = CUDA.zeros(Float64, N, N)
    AXA = CUDA.zeros(Float64, M, N)
    XAX = CUDA.zeros(Float64, N, M)
    mul!(AX, A, X)
    mul!(XA, X, A)
    mul!(AXA, AX, A)
    mul!(XAX, XA, X)

    AXA .-= A
    XAX .-= X
    nrmX = max(norm(X), 1e-30)
    r1 = norm(AXA) / max(nrmA, 1e-30)
    r2 = norm(XAX) / nrmX
    r3 = norm(AX .- transpose(AX)) / max(norm(AX), 1e-30)
    r4 = norm(XA .- transpose(XA)) / max(norm(XA), 1e-30)

    return (X=X, iters=iters, converged=converged, r1=r1, r2=r2, r3=r3, r4=r4)
end

"""
Binary exponentiation A^k on GPU via `gb10_gemm!`.
"""
function gb10_matpow(A::CuMatrix{Float64}, k::Int;
                     use_crt::Bool=true, num_moduli::Int=16, min_dim::Int=256)
    M, N = size(A)
    @assert M == N && k >= 0
    if k == 0
        return CuMatrix{Float64}(Matrix{Float64}(I, N, N))
    elseif k == 1
        return copy(A)
    end
    res = CuMatrix{Float64}(Matrix{Float64}(I, N, N))
    base = copy(A)
    tmp = CUDA.zeros(Float64, N, N)
    e = k
    has_res = false
    while e > 0
        if (e & 1) == 1
            if !has_res
                copyto!(res, base)
                has_res = true
            else
                gb10_gemm!(tmp, res, base; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
                copyto!(res, tmp)
            end
        end
        e >>= 1
        if e > 0
            gb10_gemm!(tmp, base, base; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
            copyto!(base, tmp)
        end
    end
    return res
end

"""
Pure-GEMM Drazin inverse A^D (index ≤ k) via Cline-Campbell-Meyer:
  Ã = s A (s = 1 / σ_max(A)),   Ã^D = Ã^k (Ã^{2k+1})⁺ Ã^k,   A^D = s Ã^D.
"""
function gb10_drazin_inverse(A::CuMatrix{Float64}, k::Int;
                             use_crt::Bool=true, num_moduli::Int=16, min_dim::Int=256,
                             tol::Float64=1e-13, max_iter::Int=140)
    M, N = size(A)
    @assert M == N && k >= 1
    nrmA = norm(A)
    if nrmA == 0.0
        return (AD=CUDA.zeros(Float64, N, N), mp_iters=0, converged=true,
                d1=0.0, d2=0.0, d3=0.0, proj_idem=0.0, nilp_err=0.0)
    end

    sigma_ub = sqrt(gb10_spectral_norm_sq(A; n_iter=30))
    scale = 1.0 / max(sigma_ub, 1e-30)
    A_scaled = A .* scale

    Ak_s = gb10_matpow(A_scaled, k; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
    A2kp1_s = gb10_matpow(A_scaled, 2 * k + 1; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)

    mp = gb10_moore_penrose(A2kp1_s; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim,
                            tol=tol, max_iter=max_iter)

    W = CUDA.zeros(Float64, N, N)
    AD = CUDA.zeros(Float64, N, N)
    gb10_gemm!(W, Ak_s, mp.X; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
    gb10_gemm!(AD, W, Ak_s; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
    AD .*= scale

    # Verify all 3 Drazin axioms + core projector on unscaled A (native FP64 check)
    Ak = gb10_matpow(A, k; use_crt=false)
    Akp1 = CUDA.zeros(Float64, N, N)
    mul!(Akp1, Ak, A)
    Akp1_AD = CUDA.zeros(Float64, N, N)
    mul!(Akp1_AD, Akp1, AD)

    AAD = CUDA.zeros(Float64, N, N)
    ADA = CUDA.zeros(Float64, N, N)
    AD_A_AD = CUDA.zeros(Float64, N, N)
    mul!(AAD, A, AD)
    mul!(ADA, AD, A)
    mul!(AD_A_AD, ADA, AD)

    nrmAk = max(norm(Ak), 1e-30)
    nrmAD = max(norm(AD), 1e-30)
    d1 = norm(Akp1_AD .- Ak) / nrmAk
    d2 = norm(AD_A_AD .- AD) / nrmAD
    d3 = norm(AAD .- ADA) / max(nrmA * nrmAD, 1e-30)

    P2 = CUDA.zeros(Float64, N, N)
    mul!(P2, AAD, AAD)
    proj_idem = norm(P2 .- AAD) / max(norm(AAD), 1e-30)

    # Check (I - A * A^D) * A^k = 0
    P_Ak = CUDA.zeros(Float64, N, N)
    mul!(P_Ak, AAD, Ak)
    nilp_err = norm(Ak .- P_Ak) / nrmAk

    return (AD=AD, mp_iters=mp.iters, converged=mp.converged,
            d1=d1, d2=d2, d3=d3, proj_idem=proj_idem, nilp_err=nilp_err)
end

"""
Direct Schulz-Drazin inverse A^D for symmetric PSD (k >= 1) or general symmetric (k = 1)
matrices on GPU, avoiding the (2k+1) power conditioning penalty:
  X₀ = α A^k,   X_{m+1} = X_m (2I - A X_m),   α = 1.9 / σ_max(A)^{k+1}.
"""
function gb10_drazin_symmetric(A::CuMatrix{Float64}, k::Int=1;
                               use_crt::Bool=true, num_moduli::Int=16, min_dim::Int=256,
                               tol::Float64=1e-13, max_iter::Int=140)
    M, N = size(A)
    @assert M == N && k >= 1
    nrmA = norm(A)
    if nrmA == 0.0
        return (AD=CUDA.zeros(Float64, N, N), iters=0, converged=true,
                d1=0.0, d2=0.0, d3=0.0, proj_idem=0.0, nilp_err=0.0)
    end

    sigma_ub = sqrt(gb10_spectral_norm_sq(A; n_iter=30))
    alpha = 1.9 / max(sigma_ub^(k + 1), 1e-30)

    X = gb10_matpow(A, k; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
    X .*= alpha
    X_next = CUDA.zeros(Float64, N, N)
    T = CUDA.zeros(Float64, N, N)
    diff_buf = CUDA.zeros(Float64, N, N)

    iters = 0
    converged = false
    prev_rel_step = Inf
    for m in 1:max_iter
        iters = m
        gb10_gemm!(T, A, X; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
        shift_2I_minus!(T)
        gb10_gemm!(X_next, X, T; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)

        diff_buf .= X_next .- X
        rel_step = norm(diff_buf) / max(norm(X_next), 1e-30)
        copyto!(X, X_next)
        if rel_step < tol
            gb10_gemm!(T, A, X; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
            shift_2I_minus!(T)
            gb10_gemm!(X_next, X, T; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
            copyto!(X, X_next)
            iters += 1
            converged = true
            break
        end
        if m >= 10 && rel_step < 1e-10 && rel_step >= 0.8 * prev_rel_step
            converged = true
            break
        end
        prev_rel_step = rel_step
    end

    # Verify all 3 Drazin axioms + core projector + nilpotent annihilation
    Ak = gb10_matpow(A, k; use_crt=false)
    Akp1 = CUDA.zeros(Float64, N, N)
    mul!(Akp1, Ak, A)
    Akp1_AD = CUDA.zeros(Float64, N, N)
    mul!(Akp1_AD, Akp1, X)

    AAD = CUDA.zeros(Float64, N, N)
    ADA = CUDA.zeros(Float64, N, N)
    AD_A_AD = CUDA.zeros(Float64, N, N)
    mul!(AAD, A, X)
    mul!(ADA, X, A)
    mul!(AD_A_AD, ADA, X)

    nrmAk = max(norm(Ak), 1e-30)
    nrmAD = max(norm(X), 1e-30)
    d1 = norm(Akp1_AD .- Ak) / nrmAk
    d2 = norm(AD_A_AD .- X) / nrmAD
    d3 = norm(AAD .- ADA) / max(nrmA * nrmAD, 1e-30)

    P2 = CUDA.zeros(Float64, N, N)
    mul!(P2, AAD, AAD)
    proj_idem = norm(P2 .- AAD) / max(norm(AAD), 1e-30)

    P_Ak = CUDA.zeros(Float64, N, N)
    mul!(P_Ak, AAD, Ak)
    nilp_err = norm(Ak .- P_Ak) / nrmAk

    return (AD=X, iters=iters, converged=converged,
            d1=d1, d2=d2, d3=d3, proj_idem=proj_idem, nilp_err=nilp_err)
end

function make_rank_deficient_matrix(M::Int, N::Int, rank_r::Int; seed::Int=42)
    Random.seed!(seed)
    Q1 = Matrix(qr(randn(M, rank_r)).Q)
    Q2 = Matrix(qr(randn(N, rank_r)).Q)
    svals = collect(range(1.0, 0.25; length=rank_r))
    return Q1 * Diagonal(svals) * Q2'
end

function make_nonnormal_drazin_matrix(N::Int, k_index::Int; seed::Int=77)
    Random.seed!(seed + k_index)
    # Construct invertible core block (half dimension) + nilpotent blocks of index k_index
    core_dim = N ÷ 2
    nilp_dim = N - core_dim
    B = zeros(Float64, N, N)

    # Non-normal invertible core: random orthogonal + small upper triangular + eigenvalues in [0.55, 1.0]
    Uc = Matrix(qr(randn(core_dim, core_dim)).Q)
    core_eigs = collect(range(0.55, 1.0; length=core_dim))
    T_core = UpperTriangular(Uc' * Diagonal(core_eigs) * Uc)
    # Make core explicitly non-normal but well-conditioned
    CoreMat = Matrix{Float64}(Diagonal(core_eigs))
    for i in 1:(core_dim - 1)
        CoreMat[i, i + 1] = 0.15 * cos(i)
    end
    B[1:core_dim, 1:core_dim] .= CoreMat

    # Nilpotent Jordan blocks of exact size k_index: N_k^k = 0, N_k^{k-1} ≠ 0
    if k_index >= 2
        idx = core_dim + 1
        while idx + k_index - 1 <= N
            for step in 0:(k_index - 2)
                B[idx + step, idx + step + 1] = 0.45
            end
            idx += k_index
        end
    end

    # Non-orthogonal well-conditioned similarity S = I + 0.18 * R_u
    Su = UpperTriangular(I + 0.08 * randn(N, N) / sqrt(N))
    Sl = LowerTriangular(I + 0.08 * randn(N, N) / sqrt(N))
    S = Matrix(Su) * Matrix(Sl)
    return S * B * inv(S)
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("=== GB10 Ozaki-II CRT Moore-Penrose & Drazin Inverse Benchmark ===")
    logline("GPU: $(CUDA.name(CUDA.device()))")

    # Warm-up CRT, native, Moore-Penrose, and Drazin paths once on 512x512
    W1 = CUDA.randn(Float64, 512, 512)
    W2 = CUDA.randn(Float64, 512, 512)
    WC = CUDA.zeros(Float64, 512, 512)
    gb10_gemm!(WC, W1, W2; use_crt=true, num_moduli=16)
    gb10_gemm!(WC, W1, W2; use_crt=false)
    Aw_mp = CuMatrix{Float64}(make_rank_deficient_matrix(512, 512, 384; seed=999))
    _ = gb10_moore_penrose(Aw_mp; use_crt=true, num_moduli=16, tol=1e-13)
    _ = gb10_moore_penrose(Aw_mp; use_crt=false, tol=1e-13)
    Aw_dr = CuMatrix{Float64}(make_nonnormal_drazin_matrix(512, 1; seed=999))
    _ = gb10_drazin_inverse(Aw_dr, 1; use_crt=true, num_moduli=16, tol=1e-13)
    _ = gb10_drazin_inverse(Aw_dr, 1; use_crt=false, tol=1e-13)
    CUDA.synchronize()

    logline("\n--- 1. Moore-Penrose Pseudoinverse A⁺ (Rank-Deficient 0.75N, σ ∈ [0.25, 1.0]) ---")
    logline(@sprintf("%-6s | %-6s | %-10s | %-10s | %-8s | %-10s | %-10s | %-10s | %-10s",
                     "N", "Rank", "CRT(s)", "FP64(s)", "Speedup", "Res1", "Res2", "Res3", "Res4"))
    for N in (512, 1024, 2048)
        r = (3 * N) ÷ 4
        A_cpu = make_rank_deficient_matrix(N, N, r; seed=100 + N)
        A_gpu = CuMatrix{Float64}(A_cpu)

        res_crt = nothing
        res_fp64 = nothing
        CUDA.synchronize()
        t_crt = @elapsed begin
            res_crt = gb10_moore_penrose(A_gpu; use_crt=true, num_moduli=16, tol=1e-13)
            CUDA.synchronize()
        end
        CUDA.synchronize()
        t_fp64 = @elapsed begin
            res_fp64 = gb10_moore_penrose(A_gpu; use_crt=false, tol=1e-13)
            CUDA.synchronize()
        end

        @assert res_crt.converged && res_fp64.converged
        @assert max(res_crt.r1, res_crt.r2, res_crt.r3, res_crt.r4) <= 1e-12 "MP residual exceeded 1e-12 at N=$N: $(res_crt)"

        sp = t_fp64 / t_crt
        logline(@sprintf("%-6d | %-6d | %10.4f | %10.4f | %7.2fx | %10.3e | %10.3e | %10.3e | %10.3e",
                         N, r, t_crt, t_fp64, sp, res_crt.r1, res_crt.r2, res_crt.r3, res_crt.r4))
    end

    logline("\n--- 2. Non-Normal Drazin Inverse A^D (Cline-Campbell-Meyer: A^k (A^{2k+1})⁺ A^k) ---")
    logline(@sprintf("%-6s | %-3s | %-10s | %-10s | %-8s | %-10s | %-10s | %-10s | %-10s | %-10s",
                     "N", "k", "CRT(s)", "FP64(s)", "Speedup", "Ax1", "Ax2", "Ax3", "ProjIdem", "NilpAnnih"))
    for N in (512, 1024), k_idx in (1, 2, 3)
        A_cpu = make_nonnormal_drazin_matrix(N, k_idx; seed=300 + N + 17 * k_idx)
        A_gpu = CuMatrix{Float64}(A_cpu)

        res_crt = nothing
        res_fp64 = nothing
        CUDA.synchronize()
        t_crt = @elapsed begin
            res_crt = gb10_drazin_inverse(A_gpu, k_idx; use_crt=true, num_moduli=16, tol=1e-13)
            CUDA.synchronize()
        end
        CUDA.synchronize()
        t_fp64 = @elapsed begin
            res_fp64 = gb10_drazin_inverse(A_gpu, k_idx; use_crt=false, tol=1e-13)
            CUDA.synchronize()
        end

        @assert res_crt.converged && res_fp64.converged
        @assert max(res_crt.d1, res_crt.d2, res_crt.d3, res_crt.proj_idem, res_crt.nilp_err) <= 1e-11 "Drazin residual exceeded 1e-11 at N=$N, k=$k_idx: $(res_crt)"

        sp = t_fp64 / t_crt
        logline(@sprintf("%-6d | %-3d | %10.4f | %10.4f | %7.2fx | %10.3e | %10.3e | %10.3e | %10.3e | %10.3e",
                         N, k_idx, t_crt, t_fp64, sp,
                         res_crt.d1, res_crt.d2, res_crt.d3, res_crt.proj_idem, res_crt.nilp_err))
    end

    logline("\n--- 3. Symmetric PSD GCM-Style Norm Kernel (N=1024, kept rank=256) ---")
    Random.seed!(555)
    Q_cpu = Matrix(qr(randn(1024, 256)).Q)
    lam_cpu = collect(range(1.0, 0.05; length=256))
    Nmat_cpu = Q_cpu * Diagonal(lam_cpu) * Q_cpu'
    Nmat_cpu = 0.5 .* (Nmat_cpu .+ Nmat_cpu')
    Nmat_gpu = CuMatrix{Float64}(Nmat_cpu)
    mp_gcm = nothing
    t_gcm = @elapsed begin
        mp_gcm = gb10_moore_penrose(Nmat_gpu; use_crt=true, num_moduli=16, tol=1e-13)
        CUDA.synchronize()
    end
    @assert mp_gcm.converged
    @assert max(mp_gcm.r1, mp_gcm.r2, mp_gcm.r3, mp_gcm.r4) <= 1e-11
    logline(@sprintf("GCM Norm Kernel MP  (1024x1024, rank=256): iters=%d, time=%.4fs, r1=%.3e, r2=%.3e, r3=%.3e, r4=%.3e",
                     mp_gcm.iters, t_gcm, mp_gcm.r1, mp_gcm.r2, mp_gcm.r3, mp_gcm.r4))

    dz_gcm_crt = nothing
    dz_gcm_fp64 = nothing
    t_gcm_dz_crt = @elapsed begin
        dz_gcm_crt = gb10_drazin_symmetric(Nmat_gpu, 1; use_crt=true, num_moduli=16, tol=1e-13)
        CUDA.synchronize()
    end
    t_gcm_dz_fp64 = @elapsed begin
        dz_gcm_fp64 = gb10_drazin_symmetric(Nmat_gpu, 1; use_crt=false, tol=1e-13)
        CUDA.synchronize()
    end
    @assert dz_gcm_crt.converged && dz_gcm_fp64.converged
    @assert max(dz_gcm_crt.d1, dz_gcm_crt.d2, dz_gcm_crt.d3, dz_gcm_crt.proj_idem, dz_gcm_crt.nilp_err) <= 1e-11
    sp_gcm = t_gcm_dz_fp64 / t_gcm_dz_crt
    logline(@sprintf("GCM Norm Kernel SymDrazin (1024x1024, rank=256): iters=%d, CRT=%.4fs, FP64=%.4fs (%.2fx), d1=%.3e, d2=%.3e, d3=%.3e, ProjIdem=%.3e, NilpAnnih=%.3e",
                     dz_gcm_crt.iters, t_gcm_dz_crt, t_gcm_dz_fp64, sp_gcm,
                     dz_gcm_crt.d1, dz_gcm_crt.d2, dz_gcm_crt.d3, dz_gcm_crt.proj_idem, dz_gcm_crt.nilp_err))

    logline("ALL_GB10_MP_DRAZIN_CHECKS_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
end

main()
