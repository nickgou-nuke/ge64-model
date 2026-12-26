#!/usr/bin/env julia
"""
GB10 Ozaki-II CRT Tensor-Core SVD-Free GCM Whitening Engine: W = (N⁺)^{1/2}
===========================================================================

Pure-GEMM GPU solver for singular / rank-deficient inverse square roots on
NVIDIA DGX Spark (GB10, sm_121), eliminating `gesvd` / `syevd` bottlenecks in
Hill-Wheeler Generator Coordinate Method (GCM) calculations:

  1. Scale nonzero spectrum into (0, 1): α = 1 / (1.02 * σ_max(N)), N_s = α N.
  2. Kernel-safe Newton-Schulz inverse square root (coupled polynomial):
       Y₀ = N_s,   Y_{m+1} = (1/2) Y_m (3I - N_s Y_m^2)
     Zero vectors of N stay identically zero (Y_m v = 0), while nonzero
     eigenvalues λ_s ∈ (0, 1) satisfy 1 - λ_s y_{m+1}^2 = (1/4)(1 - λ_s y_m^2)^2 (4 - λ_s y_m^2).
  3. Scale back: W = √α Y_m ≈ (N⁺)^{1/2}.
  4. Verify on GPU:
     - Symmetry ‖W - Wᵀ‖_F / ‖W‖_F
     - Range projector P = W N W: idempotency ‖P² - P‖_F / ‖P‖_F and ‖P N - N‖_F / ‖N‖_F
     - Moore-Penrose consistency for W² = N⁺
     - Full Hill-Wheeler generalized eigenproblem H c = E N c via H̃ = W H W.
"""

using CUDA
using LinearAlgebra
using Printf
using Random

if abspath(PROGRAM_FILE) == @__FILE__
    CUDA.allowscalar(false)
end

if !isdefined(Main, :Ozaki2CRT)
    include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
end
using .Ozaki2CRT

const REPORT_PATH = joinpath(@__DIR__, "runs", "gb10_gcm_whitening_invsqrt_report.txt")

function _half_3I_minus_kernel!(T, n::Int32)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    total = n * n
    if idx <= total
        col = (idx - Int32(1)) ÷ n + Int32(1)
        row = idx - (col - Int32(1)) * n
        val = @inbounds T[idx]
        @inbounds T[idx] = 0.5 * ((row == col ? 3.0 : 0.0) - val)
    end
    return nothing
end

function half_3I_minus!(T::CuMatrix{Float64})
    m, n = size(T)
    @assert m == n
    total = m * n
    threads = 256
    blocks = cld(total, threads)
    @cuda threads=threads blocks=blocks _half_3I_minus_kernel!(T, Int32(n))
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

function gb10_spectral_norm_sym(A::CuMatrix{Float64}; n_iter::Int=30)
    M, N = size(A)
    @assert M == N
    nrmA = norm(A)
    nrmA == 0.0 && return 0.0
    Random.seed!(4321)
    v = CuVector{Float64}(randn(N))
    nv = norm(v)
    nv > 0 && (v ./= nv)
    w = CUDA.zeros(Float64, N)
    sigma = 0.0
    for _ in 1:n_iter
        mul!(w, A, v)
        nw = norm(w)
        nw == 0.0 && return 0.0
        w ./= nw
        sigma = abs(dot(v, A * w))
        copyto!(v, w)
    end
    return max(sigma, norm(A * v)) * 1.02
end

"""
Pure-GEMM SVD-free singular inverse square root W = (N_kept^+)^{1/2} for symmetric PSD N.
Uses an SVD/eigen-free power-squaring + McWeeny spectral projector P_kept (separating
kept modes from null/spurious modes below `norm_cut`), followed by range-projected
coupled Newton-Schulz on Range(P_kept):
  Y_0 = c N_kept, Z_0 = P_kept, R_k = P_kept - Z_k Y_k,
  Y_{k+1} = Y_k + 0.5 Y_k R_k, Z_{k+1} = Z_k + 0.5 R_k Z_k,
with periodic P_kept-projection and monotonic FP64 residual-form polish.
"""
function gb10_singular_invsqrt(Nmat::CuMatrix{Float64};
                               use_crt::Bool=true, num_moduli::Int=16, min_dim::Int=256,
                               tol::Float64=1e-15, max_iter::Int=80, polish_iters::Int=6,
                               norm_cut::Float64=1e-8,
                               P_kept::Union{Nothing, CuMatrix{Float64}}=nothing,
                               P_ref::Union{Nothing, CuMatrix{Float64}}=nothing)
    M, N = size(Nmat)
    @assert M == N
    nrmN = norm(Nmat)
    if nrmN == 0.0
        return (W=CUDA.zeros(Float64, N, N), P=CUDA.zeros(Float64, N, N), iters=0, converged=true,
                sym_err=0.0, proj_idem=0.0, range_rec=0.0, mp1=0.0, mp2=0.0,
                ref_err=(P_ref === nothing ? NaN : norm(P_ref)),
                ref_rel_err=(P_ref === nothing ? NaN : norm(P_ref) / max(norm(P_ref), 1.0)))
    end

    sigma_ub = gb10_spectral_norm_sym(Nmat; n_iter=35)
    alpha0 = 1.0 / max(sigma_ub, 1e-30)

    diff_buf = CUDA.zeros(Float64, N, N)
    Id_gpu = CuMatrix{Float64}(I, N, N)
    P2 = CUDA.zeros(Float64, N, N)
    Rp = CUDA.zeros(Float64, N, N)
    TwoPmI = CUDA.zeros(Float64, N, N)
    Corr = CUDA.zeros(Float64, N, N)

    # 1. SVD/eigen-free kept-range projector P_kept via bounded squaring + McWeeny polish
    if P_kept === nothing
        P = Nmat .* alpha0
        P .= 0.5 .* (P .+ transpose(P))

        m_cut = clamp(round(Int, log2(log(2.0) / max(norm_cut, 1e-12))), 8, 28)
        for m in 1:m_cut
            gb10_gemm!(P2, P, P; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
            P .= 2.0 .* P .- P2
            P .= 0.5 .* (P .+ transpose(P))
            if m >= 10
                mul!(P2, P, P)
                diff_buf .= P .- P2
                idel = norm(diff_buf) / max(norm(P), 1e-30)
                if idel <= 1e-8
                    break
                end
            end
        end

        # Native FP64 residual-form McWeeny purification: P <- P + (P - P^2)(2P - I)
        for _ in 1:6
            mul!(P2, P, P)
            Rp .= P .- P2
            if norm(Rp) / max(norm(P), 1e-30) <= 1e-15
                break
            end
            TwoPmI .= 2.0 .* P .- Id_gpu
            mul!(Corr, Rp, TwoPmI)
            P .+= Corr
            P .= 0.5 .* (P .+ transpose(P))
        end
    else
        P = copy(P_kept)
        P .= 0.5 .* (P .+ transpose(P))
    end

    if norm(P) <= 1e-14
        return (W=CUDA.zeros(Float64, N, N), P=CUDA.zeros(Float64, N, N), iters=0, converged=true,
                sym_err=0.0, proj_idem=0.0, range_rec=1.0, mp1=1.0, mp2=0.0,
                ref_err=(P_ref === nothing ? NaN : norm(P_ref)),
                ref_rel_err=(P_ref === nothing ? NaN : norm(P_ref) / max(norm(P_ref), 1.0)))
    end

    # 2. Range-restricted N_kept = P N P (unless caller supplied P_kept for an already-projected Nmat)
    tmp = CUDA.zeros(Float64, N, N)
    N_kept = CUDA.zeros(Float64, N, N)
    if P_kept === nothing
        mul!(tmp, P, Nmat)
        mul!(N_kept, tmp, P)
    else
        copyto!(N_kept, Nmat)
    end
    N_kept .= 0.5 .* (N_kept .+ transpose(N_kept))

    sigma_kept = gb10_spectral_norm_sym(N_kept; n_iter=35)
    alpha = 1.0 / max(sigma_kept, 1e-30)
    N_s = N_kept .* alpha

    # 3. Range-projected coupled Newton-Schulz on Range(P):
    #    Y_0 = N_s, Z_0 = P, R_k = P - Z_k Y_k, Y_{k+1} = Y_k + 0.5 Y_k R_k, Z_{k+1} = Z_k + 0.5 R_k Z_k
    Y = copy(N_s)
    Z = copy(P)
    ZY = CUDA.zeros(Float64, N, N)
    R = CUDA.zeros(Float64, N, N)
    Y_next = CUDA.zeros(Float64, N, N)
    Z_next = CUDA.zeros(Float64, N, N)

    iters = 0
    converged = false
    prev_rel_step = Inf
    for m in 1:max_iter
        iters = m
        gb10_gemm!(ZY, Z, Y; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
        R .= P .- ZY

        gb10_gemm!(tmp, Y, R; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
        Y_next .= Y .+ 0.5 .* tmp

        gb10_gemm!(tmp, R, Z; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
        Z_next .= Z .+ 0.5 .* tmp

        if m % 4 == 0
            mul!(tmp, P, Y_next); mul!(Y_next, tmp, P)
            mul!(tmp, P, Z_next); mul!(Z_next, tmp, P)
        end
        Y_next .= 0.5 .* (Y_next .+ transpose(Y_next))
        Z_next .= 0.5 .* (Z_next .+ transpose(Z_next))

        diff_buf .= Z_next .- Z
        rel_step = norm(diff_buf) / max(norm(Z_next), 1e-30)
        if m >= 6 && rel_step <= tol
            copyto!(Y, Y_next)
            copyto!(Z, Z_next)
            converged = true
            break
        end
        if m >= 8 && rel_step < 1e-10 && rel_step >= 0.85 * prev_rel_step
            # Hand off at CRT floor turnaround to native FP64 polish
            copyto!(Y, Y_next)
            copyto!(Z, Z_next)
            converged = true
            break
        end
        copyto!(Y, Y_next)
        copyto!(Z, Z_next)
        prev_rel_step = rel_step
    end

    # 4. Native FP64 coupled polish (cleans CRT residual without ill-conditioned Z drift)
    for _ in 1:2
        mul!(ZY, Z, Y)
        R .= P .- ZY
        mul!(tmp, Y, R); Y_next .= Y .+ 0.5 .* tmp
        mul!(tmp, R, Z); Z_next .= Z .+ 0.5 .* tmp
        mul!(tmp, P, Y_next); mul!(Y_next, tmp, P)
        mul!(tmp, P, Z_next); mul!(Z_next, tmp, P)
        Y_next .= 0.5 .* (Y_next .+ transpose(Y_next))
        Z_next .= 0.5 .* (Z_next .+ transpose(Z_next))
        diff_buf .= Z_next .- Z
        p_rel = norm(diff_buf) / max(norm(Z_next), 1e-30)
        copyto!(Y, Y_next)
        copyto!(Z, Z_next)
        iters += 1
        if p_rel <= min(tol, 1e-15)
            converged = true
            break
        end
    end

    W = Z .* sqrt(alpha)
    mul!(tmp, P, W); mul!(W, tmp, P)
    W .= 0.5 .* (W .+ transpose(W))

    # 5. Monotonic P-projected FP64 residual-form polish on W:
    #    E = P - W N_kept W, W <- P (W + eta (W E_p + E_p W)) P with adaptive step size
    if polish_iters > 0
        E = CUDA.zeros(Float64, N, N)
        Ep = CUDA.zeros(Float64, N, N)
        W_try = CUDA.zeros(Float64, N, N)
        WE = CUDA.zeros(Float64, N, N)
        EW = CUDA.zeros(Float64, N, N)
        normP = max(norm(P), 1e-30)

        best_W = copy(W)
        mul!(tmp, W, N_kept); mul!(ZY, tmp, W)
        E .= P .- ZY
        best_rel = norm(E) / normP
        if best_rel <= min(tol, 1e-14)
            converged = true
        end

        eta = 0.25
        misses = 0
        for _ in 1:polish_iters
            if best_rel <= min(0.5 * tol, 5e-16)
                converged = true
                break
            end
            E .= 0.5 .* (E .+ transpose(E))
            if best_rel > 1e-13
                mul!(tmp, P, E); mul!(Ep, tmp, P)
                Ep .= 0.5 .* (Ep .+ transpose(Ep))
            else
                copyto!(Ep, E)
            end
            mul!(WE, W, Ep); mul!(EW, Ep, W)
            W_try .= W .+ eta .* (WE .+ EW)
            W_try .= 0.5 .* (W_try .+ transpose(W_try))

            mul!(tmp, W_try, N_kept); mul!(ZY, tmp, W_try)
            diff_buf .= P .- ZY
            rel_try = norm(diff_buf) / normP
            if rel_try < best_rel
                copyto!(best_W, W_try)
                copyto!(W, W_try)
                copyto!(E, diff_buf)
                best_rel = rel_try
                misses = 0
                iters += 1
            elseif rel_try <= 1.2 * best_rel && misses == 0
                # Allow 1 small rounding jitter step before resetting to best_W and halving eta
                copyto!(W, W_try)
                copyto!(E, diff_buf)
                misses = 1
                iters += 1
            else
                copyto!(W, best_W)
                mul!(tmp, W, N_kept); mul!(ZY, tmp, W)
                E .= P .- ZY
                eta *= 0.5
                misses = 0
                eta < 0.01 && break
            end
        end
        copyto!(W, best_W)
        converged = converged || (best_rel <= 1e-12)
    end

    # Native FP64 verification of all whitening & Moore-Penrose square identities
    sym_err = norm(W .- transpose(W)) / max(norm(W), 1e-30)

    WN = CUDA.zeros(Float64, N, N)
    P = CUDA.zeros(Float64, N, N)
    P2 = CUDA.zeros(Float64, N, N)
    PN = CUDA.zeros(Float64, N, N)
    mul!(WN, W, Nmat)
    mul!(P, WN, W)
    mul!(P2, P, P)
    mul!(PN, P, Nmat)

    proj_idem = norm(P2 .- P) / max(norm(P), 1e-30)
    range_rec = norm(PN .- Nmat) / max(nrmN, 1e-30)

    W2 = CUDA.zeros(Float64, N, N)
    NW2 = CUDA.zeros(Float64, N, N)
    NW2N = CUDA.zeros(Float64, N, N)
    W2N = CUDA.zeros(Float64, N, N)
    W2NW2 = CUDA.zeros(Float64, N, N)
    mul!(W2, W, W)
    mul!(NW2, Nmat, W2)
    mul!(NW2N, NW2, Nmat)
    mul!(W2N, W2, Nmat)
    mul!(W2NW2, W2N, W2)

    mp1 = norm(NW2N .- Nmat) / max(nrmN, 1e-30)
    mp2 = norm(W2NW2 .- W2) / max(norm(W2), 1e-30)

    ref_err = NaN
    ref_rel_err = NaN
    if P_ref !== nothing
        diff_buf .= P .- P_ref
        ref_err = norm(diff_buf)
        ref_rel_err = ref_err / max(norm(P_ref), 1.0)
    end

    return (W=W, P=P, iters=iters, converged=converged,
            sym_err=sym_err, proj_idem=proj_idem, range_rec=range_rec, mp1=mp1, mp2=mp2,
            ref_err=ref_err, ref_rel_err=ref_rel_err)
end

function make_psd_singular_norm(N::Int, rank_r::Int; lam_min::Float64=0.1, seed::Int=101)
    Random.seed!(seed)
    Q = Matrix(qr(randn(N, rank_r)).Q)
    lams = collect(range(1.0, lam_min; length=rank_r))
    Nmat = Q * Diagonal(lams) * Q'
    return 0.5 .* (Nmat .+ Nmat'), Q, lams
end

function independent_spectral_projector(Nmat_cpu::AbstractMatrix{Float64}; norm_cut::Float64=1e-12)
    Nsym = 0.5 .* (Nmat_cpu .+ Nmat_cpu')
    F = eigen(Symmetric(Nsym))
    lam_max = isempty(F.values) ? 0.0 : maximum(F.values)
    keep = F.values .> norm_cut * max(1.0, lam_max)
    any(keep) || return zeros(Float64, size(Nmat_cpu))
    U_keep = Matrix(qr(F.vectors[:, keep]).Q)
    P_ref = U_keep * U_keep'
    return 0.5 .* (P_ref .+ P_ref')
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("=== GB10 Ozaki-II CRT SVD-Free GCM Whitening W = (N⁺)^{1/2} Benchmark ===")
    logline("GPU: $(CUDA.name(CUDA.device()))")

    # Warm-up CRT and native paths
    Aw = CuMatrix{Float64}(make_psd_singular_norm(512, 384; lam_min=0.1, seed=99)[1])
    _ = gb10_singular_invsqrt(Aw; use_crt=true, num_moduli=16, tol=1e-15)
    _ = gb10_singular_invsqrt(Aw; use_crt=false, tol=1e-15)
    CUDA.synchronize()

    logline("\n--- 1. Singular PSD Whitening W = (N⁺)^{1/2} (Rank 0.75N, λ ∈ [0.1, 1.0]) ---")
    logline(@sprintf("%-6s | %-5s | %-4s | %-9s | %-9s | %-7s | %-9s | %-9s | %-9s | %-9s | %-9s | %-11s",
                     "N", "Rank", "It", "CRT(s)", "FP64(s)", "Speedup", "SymErr", "ProjIdem", "RangeRec", "MP1", "MP2", "RelPrefErr"))
    for N in (512, 1024, 2048)
        r = (3 * N) ÷ 4
        Nmat_cpu, _, _ = make_psd_singular_norm(N, r; lam_min=0.1, seed=200 + N)
        Nmat_gpu = CuMatrix{Float64}(Nmat_cpu)
        P_ref_cpu = independent_spectral_projector(Nmat_cpu)
        P_ref_gpu = CuMatrix{Float64}(P_ref_cpu)

        res_crt = nothing
        res_fp64 = nothing
        CUDA.synchronize()
        t_crt = @elapsed begin
            res_crt = gb10_singular_invsqrt(Nmat_gpu; use_crt=true, num_moduli=16, tol=1e-15, P_ref=P_ref_gpu)
            CUDA.synchronize()
        end
        CUDA.synchronize()
        t_fp64 = @elapsed begin
            res_fp64 = gb10_singular_invsqrt(Nmat_gpu; use_crt=false, tol=1e-15, P_ref=P_ref_gpu)
            CUDA.synchronize()
        end

        @assert res_crt.converged && res_fp64.converged
        @assert max(res_crt.sym_err, res_crt.proj_idem, res_crt.range_rec, res_crt.mp1, res_crt.mp2, res_crt.ref_rel_err) <= 1e-13 "Residual exceeded 1e-13 at N=$N: $(res_crt)"

        sp = t_fp64 / t_crt
        logline(@sprintf("%-6d | %-5d | %-4d | %9.4f | %9.4f | %6.2fx | %9.3e | %9.3e | %9.3e | %9.3e | %9.3e | %11.3e",
                         N, r, res_crt.iters, t_crt, t_fp64, sp,
                         res_crt.sym_err, res_crt.proj_idem, res_crt.range_rec, res_crt.mp1, res_crt.mp2, res_crt.ref_rel_err))
    end

    logline("\n--- 2. Hill-Wheeler Generalized Eigenproblem H c = E N c (N=1024, Rank=256, λ ∈ [0.05, 1.0]) ---")
    N_hw = 1024
    r_hw = 256
    Nmat_cpu, Q_hw, _ = make_psd_singular_norm(N_hw, r_hw; lam_min=0.05, seed=777)
    Nmat_gpu = CuMatrix{Float64}(Nmat_cpu)
    P_hw_ref = independent_spectral_projector(Nmat_cpu)
    P_hw_ref_gpu = CuMatrix{Float64}(P_hw_ref)

    hw_crt = nothing
    hw_fp64 = nothing
    CUDA.synchronize()
    t_hw_crt = @elapsed begin
        hw_crt = gb10_singular_invsqrt(Nmat_gpu; use_crt=true, num_moduli=16, tol=1e-15, P_ref=P_hw_ref_gpu)
        CUDA.synchronize()
    end
    CUDA.synchronize()
    t_hw_fp64 = @elapsed begin
        hw_fp64 = gb10_singular_invsqrt(Nmat_gpu; use_crt=false, tol=1e-15, P_ref=P_hw_ref_gpu)
        CUDA.synchronize()
    end
    @assert hw_crt.converged && hw_fp64.converged
    @assert max(hw_crt.sym_err, hw_crt.proj_idem, hw_crt.range_rec, hw_crt.mp1, hw_crt.mp2, hw_crt.ref_rel_err) <= 1e-13
    sp_hw = t_hw_fp64 / t_hw_crt
    logline(@sprintf("GCM Kernel Whitening (1024x1024, rank=256): iters=%d, CRT=%.4fs, FP64=%.4fs (%.2fx), ProjIdem=%.3e, RangeRec=%.3e, RelPref=%.3e",
                     hw_crt.iters, t_hw_crt, t_hw_fp64, sp_hw, hw_crt.proj_idem, hw_crt.range_rec, hw_crt.ref_rel_err))

    # Build negative-definite nuclear-style symmetric Hamiltonian H = N*M*N or full symmetric negative spectrum
    Random.seed!(888)
    U_H = Matrix(qr(randn(N_hw, N_hw)).Q)
    h_spec = -collect(range(30.0, 2.0; length=N_hw))
    H_cpu = 0.5 .* (U_H * Diagonal(h_spec) * U_H' .+ (U_H * Diagonal(h_spec) * U_H')')
    H_gpu = CuMatrix{Float64}(H_cpu)

    # Whitened Hamiltonian H_tilde = W * H * W via CRT GEMM
    WH_gpu = CUDA.zeros(Float64, N_hw, N_hw)
    Htilde_gpu = CUDA.zeros(Float64, N_hw, N_hw)
    gb10_gemm!(WH_gpu, hw_crt.W, H_gpu; use_crt=true, num_moduli=16)
    gb10_gemm!(Htilde_gpu, WH_gpu, hw_crt.W; use_crt=true, num_moduli=16)
    Htilde_cpu = Array(Htilde_gpu)
    Htilde_cpu = 0.5 .* (Htilde_cpu .+ Htilde_cpu')

    eig_ht = eigen(Symmetric(Htilde_cpu))
    E0 = eig_ht.values[1]
    y0 = eig_ht.vectors[:, 1]
    W_cpu = Array(hw_crt.W)
    P_cpu = Array(hw_crt.P)

    range_leak = norm(P_cpu * y0 .- y0) / norm(y0)
    c0 = W_cpu * y0
    norm_cNc = abs(dot(c0, Nmat_cpu * c0) - 1.0)
    r_full = H_cpu * c0 .- E0 .* (Nmat_cpu * c0)
    whitened_res = norm(Htilde_cpu * y0 .- E0 .* y0) / max(abs(E0) * norm(y0), 1e-30)
    projected_hw_res = norm(W_cpu * r_full) / max(norm(H_cpu * c0), 1e-30)

    # Exact reference on orthonormal kept basis Q_hw
    H_q = Q_hw' * H_cpu * Q_hw
    N_q = Q_hw' * Nmat_cpu * Q_hw
    E_exact = minimum(eigen(Symmetric(0.5 .* (H_q .+ H_q')), Symmetric(0.5 .* (N_q .+ N_q'))).values)
    rel_E_err = abs(E0 - E_exact) / abs(E_exact)

    @assert range_leak <= 1e-11
    @assert norm_cNc <= 1e-11
    @assert whitened_res <= 1e-12
    @assert projected_hw_res <= 1e-12
    @assert rel_E_err <= 1e-11

    logline(@sprintf("Hill-Wheeler Ground State: E_whitened = %.12f, E_exact_basis = %.12f, |ΔE/E| = %.3e",
                     E0, E_exact, rel_E_err))
    logline(@sprintf("Hill-Wheeler Contract: RangeLeak=%.3e, |cᵀNc-1|=%.3e, WhitenedRes=%.3e, ProjectedHWRes=%.3e",
                     range_leak, norm_cNc, whitened_res, projected_hw_res))

    logline("\n--- 3. Independent Spectral/Drazin Projector Precision Contract (||W N W - P_ref||_F <= 1e-15) ---")
    N_dr_cpu, _, _ = make_psd_singular_norm(12, 2; lam_min=0.3, seed=42 + 12)
    P_dr_ref = independent_spectral_projector(N_dr_cpu)
    N_dr_gpu = CuMatrix{Float64}(N_dr_cpu)
    P_dr_ref_gpu = CuMatrix{Float64}(P_dr_ref)
    res_dr_crt = gb10_singular_invsqrt(N_dr_gpu; use_crt=true, num_moduli=16, min_dim=1, tol=1e-15, P_ref=P_dr_ref_gpu)
    res_dr_fp64 = gb10_singular_invsqrt(N_dr_gpu; use_crt=false, tol=1e-15, P_ref=P_dr_ref_gpu)
    p_dr_idem = norm(P_dr_ref * P_dr_ref - P_dr_ref)
    p_dr_rec = norm(P_dr_ref * N_dr_cpu - N_dr_cpu) / norm(N_dr_cpu)
    logline(@sprintf("Rank-2 AMP+GCM Kernel (12x12, CRT+polish): ||W N W - P_ref||_F=%.3e | rel=%.3e | ||P_ref^2-P_ref||_F=%.3e | ||P_ref N - N||/||N||=%.3e",
                     res_dr_crt.ref_err, res_dr_crt.ref_rel_err, p_dr_idem, p_dr_rec))
    logline(@sprintf("Rank-2 AMP+GCM Kernel (12x12, FP64):       ||W N W - P_ref||_F=%.3e | rel=%.3e",
                     res_dr_fp64.ref_err, res_dr_fp64.ref_rel_err))
    @assert res_dr_crt.ref_err <= 1e-15 "CRT ||W N W - P_ref||_F=$(res_dr_crt.ref_err) > 1e-15"
    @assert res_dr_crt.ref_rel_err <= 1e-15 "CRT ||W N W - P_ref||_F/||P_ref||_F=$(res_dr_crt.ref_rel_err) > 1e-15"
    @assert res_dr_fp64.ref_err <= 1e-15 "FP64 ||W N W - P_ref||_F=$(res_dr_fp64.ref_err) > 1e-15"
    @assert res_dr_fp64.ref_rel_err <= 1e-15 "FP64 ||W N W - P_ref||_F/||P_ref||_F=$(res_dr_fp64.ref_rel_err) > 1e-15"
    @assert p_dr_idem <= 1e-15 "||P_ref^2 - P_ref||_F=$p_dr_idem > 1e-15"
    @assert p_dr_rec <= 1e-15 "||P_ref N - N||/||N||=$p_dr_rec > 1e-15"

    logline("ALL_GB10_WHITENING_CHECKS_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
