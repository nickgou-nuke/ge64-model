module Ozaki2DrazinPinv

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

using CUDA
using LinearAlgebra
using Printf
using Random

export estimate_spectral_norm_sq,
       ozaki_pinv,
       verify_penrose_axioms,
       ozaki_matpow,
       ozaki_drazin_cline_greville,
       ozaki_drazin_direct_schulz,
       verify_drazin_axioms

"""
    estimate_spectral_norm_sq(A::CuMatrix{Float64}; power_iters::Int=10) -> Float64

Estimates `sigma_max(A)^2 = ||A||_2^2` on GPU via power iteration on `A^T (A v)`.
Falls back to `1.0` if `||A||_F == 0`.
"""
function estimate_spectral_norm_sq(A::CuMatrix{Float64}; power_iters::Int=10)::Float64
    normF = norm(A)
    normF == 0.0 && return 1.0
    m, n = size(A)
    v = CUDA.randn(Float64, n)
    vn = norm(v)
    vn == 0.0 && CUDA.fill!(v, 1.0 / sqrt(Float64(n)))
    vn > 0.0 && (v ./= vn)
    w = CUDA.zeros(Float64, m)
    u = CUDA.zeros(Float64, n)
    At = transpose(A)
    sigma2 = 0.0
    for _ in 1:power_iters
        mul!(w, A, v)
        mul!(u, At, w)
        un = norm(u)
        if un == 0.0
            return normF * normF
        end
        sigma2 = un
        v .= u ./ un
    end
    mul!(w, A, v)
    wn = norm(w)
    return max(sigma2, wn * wn, 1e-30)
end

"""
    estimate_psd_spectral_norm(M::CuMatrix{Float64}; power_iters::Int=12) -> Float64

Estimates `lambda_max(M)` on GPU for a symmetric positive semidefinite matrix `M`
via power iteration `v <- M v / ||M v||`.
"""
function estimate_psd_spectral_norm(M::CuMatrix{Float64}; power_iters::Int=12)::Float64
    normF = norm(M)
    normF == 0.0 && return 1.0
    n = size(M, 1)
    v = CUDA.randn(Float64, n)
    vn = norm(v)
    vn == 0.0 && CUDA.fill!(v, 1.0 / sqrt(Float64(n)))
    vn > 0.0 && (v ./= vn)
    w = CUDA.zeros(Float64, n)
    lam = 0.0
    for _ in 1:power_iters
        mul!(w, M, v)
        wn = norm(w)
        wn == 0.0 && return normF
        lam = wn
        v .= w ./ wn
    end
    return max(lam, 1e-30)
end

"""
    ozaki_pinv(A::CuMatrix{Float64}; tol=1e-12, maxiter=80, order=2,
               num_moduli=15, min_dim=256)

Computes the Moore-Penrose pseudoinverse `A^+` purely via dense GPU matrix
multiplications (`Ozaki2CRT.crt_dgemm_auto!`), using either 2nd-order Newton-Schulz
(`order=2`: `X_{k+1} = X_k (2I - A X_k)`) or 3rd-order hyperpower
(`order=3`: `X_{k+1} = X_k (3I - 3 A X_k + (A X_k)^2)`).
"""
function ozaki_pinv(A::CuMatrix{Float64};
                    tol::Float64=1e-12,
                    maxiter::Int=80,
                    order::Int=2,
                    num_moduli::Int=16,
                    min_dim::Int=256,
                    polish_iters::Int=2)
    (order == 2 || order == 3) || error("order must be 2 or 3, got $order")
    m, n = size(A)
    normA = norm(A)
    if normA == 0.0
        return CUDA.zeros(Float64, n, m), (
            iters=0, n_gemms=0, elapsed=0.0, tflops=0.0, rel_diff=0.0, converged=true
        )
    end

    CUDA.synchronize()
    t0 = time_ns()

    sigma2 = estimate_spectral_norm_sq(A; power_iters=10)
    alpha = 1.0 / (1.05 * sigma2)

    A_T = CuMatrix{Float64}(transpose(A))
    X = alpha .* A_T
    X_next = similar(X)
    Y = CUDA.zeros(Float64, m, m)
    R = CUDA.zeros(Float64, m, m)
    Y2 = order == 3 ? CUDA.zeros(Float64, m, m) : CUDA.zeros(Float64, 0, 0)
    I_m = CuMatrix{Float64}(I, m, m)

    n_gemms = 0
    total_flops = 0.0
    rel_diff = Inf
    best_rel_diff = Inf
    iters = 0
    converged = false

    for it in 1:maxiter
        iters = it
        crt_dgemm_auto!(Y, A, X; num_moduli=num_moduli, min_dim=min_dim)
        n_gemms += 1
        total_flops += 2.0 * m * m * n

        if order == 2
            @. R = 2.0 * I_m - Y
        else
            crt_dgemm_auto!(Y2, Y, Y; num_moduli=num_moduli, min_dim=min_dim)
            n_gemms += 1
            total_flops += 2.0 * m * m * m
            @. R = 3.0 * I_m - 3.0 * Y + Y2
        end

        crt_dgemm_auto!(X_next, X, R; num_moduli=num_moduli, min_dim=min_dim)
        n_gemms += 1
        total_flops += 2.0 * n * m * m

        if it >= 2
            # Compute ||X_next - X||_F / max(1, ||X_next||_F) without extra big allocs via Y? Size is (n, m), reuse A_T buffer!
            @. A_T = X_next - X
            diff_n = norm(A_T)
            x_n = norm(X_next)
            rel_diff = diff_n / max(1.0, x_n)
            if best_rel_diff < 1e-8 && rel_diff > 1.5 * best_rel_diff
                converged = true
                break
            end
            if rel_diff < best_rel_diff
                best_rel_diff = rel_diff
            end
            X, X_next = X_next, X
            if rel_diff <= tol
                converged = true
                break
            end
        else
            X, X_next = X_next, X
        end
    end

    # Native FP64 residual-form Newton-Schulz polish (R = I - A*X, X <- X + X*R)
    if polish_iters > 0
        for _ in 1:polish_iters
            mul!(Y, A, X)
            @. R = I_m - Y
            mul!(A_T, X, R)
            @. X_next = X + A_T
            p_rel = norm(A_T) / max(1.0, norm(X_next))
            copyto!(X, X_next)
            iters += 1
            n_gemms += 2
            total_flops += 2.0 * m * m * n + 2.0 * n * m * m
            rel_diff = p_rel
            if p_rel <= min(tol, 1e-15)
                converged = true
                break
            end
        end
    end

    CUDA.synchronize()
    elapsed = (time_ns() - t0) * 1e-9
    tflops = elapsed > 0.0 ? (total_flops / elapsed) * 1e-12 : 0.0

    return X, (
        iters=iters,
        n_gemms=n_gemms,
        elapsed=elapsed,
        tflops=tflops,
        rel_diff=rel_diff,
        converged=converged,
    )
end

"""
    verify_penrose_axioms(A, Ap; num_moduli=16, min_dim=256)

Checks all four Moore-Penrose equations on GPU using `crt_dgemm_auto!`:
1. `||A A^+ A - A||_F / max(1, ||A||_F)`
2. `||A^+ A A^+ - A^+||_F / max(1, ||A^+||_F)`
3. `||(A A^+) - (A A^+)^T||_F / max(1, ||A A^+||_F)`
4. `||(A^+ A) - (A^+ A)^T||_F / max(1, ||A^+ A||_F)`
"""
function verify_penrose_axioms(A::CuMatrix{Float64}, Ap::CuMatrix{Float64};
                               num_moduli::Int=16, min_dim::Int=256)
    m, n = size(A)
    normA = max(1.0, norm(A))
    normAp = max(1.0, norm(Ap))

    P_left = CUDA.zeros(Float64, m, m)
    P_right = CUDA.zeros(Float64, n, n)
    crt_dgemm_auto!(P_left, A, Ap; num_moduli=num_moduli, min_dim=min_dim)
    crt_dgemm_auto!(P_right, Ap, A; num_moduli=num_moduli, min_dim=min_dim)

    T1 = CUDA.zeros(Float64, m, n)
    crt_dgemm_auto!(T1, P_left, A; num_moduli=num_moduli, min_dim=min_dim)
    T1 .-= A
    e1 = norm(T1) / normA

    T2 = CUDA.zeros(Float64, n, m)
    crt_dgemm_auto!(T2, P_right, Ap; num_moduli=num_moduli, min_dim=min_dim)
    T2 .-= Ap
    e2 = norm(T2) / normAp

    P_left_T = CuMatrix{Float64}(transpose(P_left))
    P_left_T .-= P_left
    e3 = norm(P_left_T) / max(1.0, norm(P_left))

    P_right_T = CuMatrix{Float64}(transpose(P_right))
    P_right_T .-= P_right
    e4 = norm(P_right_T) / max(1.0, norm(P_right))

    return (e1=e1, e2=e2, e3=e3, e4=e4, max_err=max(e1, e2, e3, e4))
end

"""
    ozaki_matpow(A::CuMatrix{Float64}, p::Int; num_moduli=15, min_dim=256)

Computes `A^p` (`p >= 0`) on GPU via binary squaring with `crt_dgemm_auto!`.
"""
function ozaki_matpow(A::CuMatrix{Float64}, p::Int;
                      num_moduli::Int=16, min_dim::Int=256)::CuMatrix{Float64}
    m, n = size(A)
    m == n || error("ozaki_matpow requires a square matrix, got ($m, $n)")
    p >= 0 || error("ozaki_matpow requires p >= 0, got $p")
    res = CuMatrix{Float64}(I, n, n)
    p == 0 && return res
    p == 1 && return copy(A)

    base = copy(A)
    tmp = similar(A)
    first_set = false
    e = p
    while e > 0
        if (e & 1) == 1
            if !first_set
                copyto!(res, base)
                first_set = true
            else
                crt_dgemm_auto!(tmp, res, base; num_moduli=num_moduli, min_dim=min_dim)
                res, tmp = tmp, res
            end
        end
        e >>= 1
        if e > 0
            crt_dgemm_auto!(tmp, base, base; num_moduli=num_moduli, min_dim=min_dim)
            base, tmp = tmp, base
        end
    end
    return res
end

"""
    ozaki_drazin_cline_greville(A::CuMatrix{Float64}, k::Int;
                                tol=1e-12, maxiter=100, order=2,
                                num_moduli=15, min_dim=256)

Computes the general (possibly non-normal / non-orthogonal Range(A^k) vs ker(A^k))
Drazin inverse `A^D` of index `k` via the exact Cline-Greville formula:
`A^D = A^k (A^(2k+1))^+ A^k`.
"""
function ozaki_drazin_cline_greville(A::CuMatrix{Float64}, k::Int;
                                     tol::Float64=1e-12,
                                     maxiter::Int=100,
                                     order::Int=2,
                                     num_moduli::Int=16,
                                     min_dim::Int=256)
    m, n = size(A)
    m == n || error("Drazin inverse requires square matrix, got ($m, $n)")
    k >= 0 || error("Drazin index k must be >= 0, got $k")

    CUDA.synchronize()
    t0 = time_ns()

    if k == 0
        G, pinfo = ozaki_pinv(A; tol=tol, maxiter=maxiter, order=order,
                              num_moduli=num_moduli, min_dim=min_dim)
        return G, (iters=pinfo.iters, n_gemms=pinfo.n_gemms, elapsed=pinfo.elapsed,
                   tflops=pinfo.tflops, converged=pinfo.converged, rel_diff=pinfo.rel_diff)
    end

    Ak = ozaki_matpow(A, k; num_moduli=num_moduli, min_dim=min_dim)
    Ak2 = similar(A)
    A2k1 = similar(A)
    crt_dgemm_auto!(Ak2, Ak, Ak; num_moduli=num_moduli, min_dim=min_dim)
    crt_dgemm_auto!(A2k1, Ak2, A; num_moduli=num_moduli, min_dim=min_dim)

    G, pinfo = ozaki_pinv(A2k1; tol=tol, maxiter=maxiter, order=order,
                          num_moduli=num_moduli, min_dim=min_dim)

    T = similar(A)
    AD = similar(A)
    crt_dgemm_auto!(T, Ak, G; num_moduli=num_moduli, min_dim=min_dim)
    crt_dgemm_auto!(AD, T, Ak; num_moduli=num_moduli, min_dim=min_dim)

    CUDA.synchronize()
    elapsed = (time_ns() - t0) * 1e-9
    extra_gemms = (count_ones(k) - 1 + floor(Int, log2(k))) + 4 # approximate lower bound of setup GEMMs
    # Track exact GEMM work in inner pinv + final lifts:
    total_flops = (pinfo.tflops * pinfo.elapsed * 1e12) + 4.0 * 2.0 * n * n * n
    tflops = elapsed > 0.0 ? (total_flops / elapsed) * 1e-12 : 0.0

    return AD, (
        iters=pinfo.iters,
        n_gemms=pinfo.n_gemms + 4,
        elapsed=elapsed,
        tflops=tflops,
        rel_diff=pinfo.rel_diff,
        converged=pinfo.converged,
    )
end

"""
    ozaki_drazin_direct_schulz(A::CuMatrix{Float64}, k::Int;
                               tol=1e-12, maxiter=80,
                               num_moduli=15, min_dim=256)

Computes the Drazin inverse `A^D` for symmetric / normal / PSD-power-aligned matrices
via direct Schulz-Drazin iteration `X_{m+1} = X_m (2I - A X_m)` initialized from
`X_0 = alpha * A^l` with odd `l = isodd(k) ? k : k + 1` (so `A * A^l = A^(l+1) >= 0`).
Avoids the `(2k + 1)`-th power conditioning penalty.
"""
function ozaki_drazin_direct_schulz(A::CuMatrix{Float64}, k::Int;
                                    tol::Float64=1e-12,
                                    maxiter::Int=80,
                                    num_moduli::Int=16,
                                    min_dim::Int=256,
                                    polish_iters::Int=2)
    m, n = size(A)
    m == n || error("Drazin inverse requires square matrix, got ($m, $n)")
    k >= 1 || error("Direct Schulz-Drazin requires k >= 1, got $k")

    CUDA.synchronize()
    t0 = time_ns()

    l = isodd(k) ? k : k + 1
    Al = ozaki_matpow(A, l; num_moduli=num_moduli, min_dim=min_dim)
    A_Al = similar(A)
    crt_dgemm_auto!(A_Al, A, Al; num_moduli=num_moduli, min_dim=min_dim)

    sigma_max = estimate_psd_spectral_norm(A_Al; power_iters=12)
    alpha = 1.0 / (1.05 * sigma_max)

    X = alpha .* Al
    X_next = similar(A)
    Y = similar(A)
    R = similar(A)
    Diff = similar(A)
    I_n = CuMatrix{Float64}(I, n, n)

    n_gemms = 1
    total_flops = 2.0 * n * n * n
    rel_diff = Inf
    best_rel_diff = Inf
    iters = 0
    converged = false

    for it in 1:maxiter
        iters = it
        crt_dgemm_auto!(Y, A, X; num_moduli=num_moduli, min_dim=min_dim)
        n_gemms += 1
        total_flops += 2.0 * n * n * n

        @. R = 2.0 * I_n - Y

        crt_dgemm_auto!(X_next, X, R; num_moduli=num_moduli, min_dim=min_dim)
        n_gemms += 1
        total_flops += 2.0 * n * n * n

        if it >= 2
            @. Diff = X_next - X
            rel_diff = norm(Diff) / max(1.0, norm(X_next))
            if best_rel_diff < 1e-8 && rel_diff > 1.5 * best_rel_diff
                converged = true
                break
            end
            if rel_diff < best_rel_diff
                best_rel_diff = rel_diff
            end
            X, X_next = X_next, X
            if rel_diff <= tol
                converged = true
                break
            end
        else
            X, X_next = X_next, X
        end
    end

    # Native FP64 residual-form Newton-Schulz polish (R = I - A*X, X <- X + X*R)
    if polish_iters > 0
        for _ in 1:polish_iters
            mul!(Y, A, X)
            @. R = I_n - Y
            mul!(Diff, X, R)
            @. X_next = X + Diff
            p_rel = norm(Diff) / max(1.0, norm(X_next))
            copyto!(X, X_next)
            iters += 1
            n_gemms += 2
            total_flops += 4.0 * n * n * n
            rel_diff = p_rel
            if p_rel <= min(tol, 1e-15)
                converged = true
                break
            end
        end
    end

    CUDA.synchronize()
    elapsed = (time_ns() - t0) * 1e-9
    tflops = elapsed > 0.0 ? (total_flops / elapsed) * 1e-12 : 0.0

    return X, (
        iters=iters,
        n_gemms=n_gemms,
        elapsed=elapsed,
        tflops=tflops,
        rel_diff=rel_diff,
        converged=converged,
    )
end

"""
    verify_drazin_axioms(A, AD, k; num_moduli=16, min_dim=256)

Verifies all three Drazin axioms and the Core-Nilpotent Split on GPU via `crt_dgemm_auto!`:
1. `d1 = ||A^(k+1) A^D - A^k||_F / max(1, ||A^k||_F)`
2. `d2 = ||A^D A A^D - A^D||_F / max(1, ||A^D||_F)`
3. `d3 = ||A A^D - A^D A||_F / max(1, ||A A^D||_F)`
4. `cn_orth = ||A_C A_N||_F / max(1, ||A||_F^2)` where `A_C = A^2 A^D`, `A_N = A - A_C`
5. `nilp_k = ||A_N^k||_F / max(1, ||A||_F^k)`
"""
function verify_drazin_axioms(A::CuMatrix{Float64}, AD::CuMatrix{Float64}, k::Int;
                              num_moduli::Int=16, min_dim::Int=256)
    n = size(A, 1)
    normA = max(1.0, norm(A))
    normAD = max(1.0, norm(AD))

    Ak = ozaki_matpow(A, k; num_moduli=num_moduli, min_dim=min_dim)
    Ak1 = similar(A)
    crt_dgemm_auto!(Ak1, Ak, A; num_moduli=num_moduli, min_dim=min_dim)

    T1 = similar(A)
    crt_dgemm_auto!(T1, Ak1, AD; num_moduli=num_moduli, min_dim=min_dim)
    T1 .-= Ak
    d1 = norm(T1) / max(1.0, norm(Ak))

    AAD = similar(A)
    ADA = similar(A)
    crt_dgemm_auto!(AAD, A, AD; num_moduli=num_moduli, min_dim=min_dim)
    crt_dgemm_auto!(ADA, AD, A; num_moduli=num_moduli, min_dim=min_dim)

    T2 = similar(A)
    crt_dgemm_auto!(T2, ADA, AD; num_moduli=num_moduli, min_dim=min_dim)
    T2 .-= AD
    d2 = norm(T2) / normAD

    T3 = similar(A)
    @. T3 = AAD - ADA
    d3 = norm(T3) / max(1.0, norm(AAD))

    # Core-nilpotent split: A_C = A^2 * A^D, A_N = A - A_C
    AC = similar(A)
    crt_dgemm_auto!(AC, A, AAD; num_moduli=num_moduli, min_dim=min_dim)
    AN = similar(A)
    @. AN = A - AC

    AC_AN = similar(A)
    crt_dgemm_auto!(AC_AN, AC, AN; num_moduli=num_moduli, min_dim=min_dim)
    cn_orth = norm(AC_AN) / (normA * normA)

    ANk = ozaki_matpow(AN, k; num_moduli=num_moduli, min_dim=min_dim)
    nilp_k = norm(ANk) / (normA ^ k)

    return (
        d1=d1, d2=d2, d3=d3,
        cn_orth=cn_orth, nilp_k=nilp_k,
        max_drazin=max(d1, d2, d3),
        max_all=max(d1, d2, d3, cn_orth, nilp_k),
    )
end

# ----------------------------------------------------------------------------
# Synthetic Matrix Generators & GB10 Benchmark Suite
# ----------------------------------------------------------------------------

function make_rank_deficient_matrix(rng::AbstractRNG, m::Int, n::Int, r::Int, kappa::Float64)
    U = Matrix(qr(randn(rng, m, r)).Q)
    V = Matrix(qr(randn(rng, n, r)).Q)
    sigmas = exp.(range(log(1.0), log(1.0 / kappa); length=r))
    return (U .* sigmas') * V'
end

function make_nonnormal_drazin_matrix(rng::AbstractRNG, n::Int, r::Int)
    # r = core rank (even), (n - r) even nilpotent index-2 part
    @assert iseven(n - r)
    n_nilp_blocks = div(n - r, 2)

    # Well-conditioned non-orthogonal core block: D + upper skew perturbation
    Qcore = Matrix(qr(randn(rng, r, r)).Q)
    lam = exp.(range(log(1.30), log(0.75); length=r))
    Core = Qcore * Diagonal(lam) * Qcore'
    # Add controlled upper-triangular non-normality in the core
    Ucore = zeros(Float64, r, r)
    for j in 2:r, i in 1:(j-1)
        Ucore[i, j] = 0.05 / sqrt(Float64(r))
    end
    Core = Core + Qcore * Ucore * Qcore'

    B = zeros(Float64, n, n)
    B[1:r, 1:r] .= Core
    for b in 1:n_nilp_blocks
        idx = r + 2 * (b - 1) + 1
        B[idx, idx + 1] = 1.0
    end

    # Similarity transform S mixing Range(A^2) and ker(A^2) so they are NOT orthogonal
    Q = Matrix(qr(randn(rng, n, n)).Q)
    M = randn(rng, n, n) ./ sqrt(Float64(n))
    S = I + 0.18 * (Q * M)
    S_inv = inv(S)

    A_cpu = S * B * S_inv

    # Exact CPU reference Drazin inverse in similarity basis
    Core_inv = inv(Core)
    BD = zeros(Float64, n, n)
    BD[1:r, 1:r] .= Core_inv
    AD_ref = S * BD * S_inv

    return A_cpu, AD_ref
end

function make_symmetric_singular_matrix(rng::AbstractRNG, n::Int, r::Int, kappa::Float64)
    Q = Matrix(qr(randn(rng, n, r)).Q)
    lam = exp.(range(log(1.0), log(1.0 / kappa); length=r))
    # Alternate signs so it's symmetric indefinite (still index-1 Drazin, AD == A^+)
    signs = [isodd(i) ? 1.0 : -1.0 for i in 1:r]
    A_cpu = (Q .* (lam .* signs)') * Q'
    A_cpu = 0.5 * (A_cpu + A_cpu')
    AD_ref = (Q .* ((1.0 ./ lam) .* signs)') * Q'
    AD_ref = 0.5 * (AD_ref + AD_ref')
    return A_cpu, AD_ref
end

function main()
    rng = MersenneTwister(20261217)
    println("==========================================================================")
    println("GB10 Ozaki-II CRT Moore-Penrose (A+) & Drazin (A^D) Solver Benchmark")
    println("CUDA device: ", CUDA.name(CUDA.device()))
    println("==========================================================================")

    # Warm-up Ozaki-II CRT kernel & cuBLAS at N=512
    W1 = CUDA.randn(Float64, 512, 512)
    W2 = CUDA.randn(Float64, 512, 512)
    W3 = similar(W1)
    crt_dgemm_auto!(W3, W1, W2; num_moduli=15, min_dim=256)
    mul!(W3, W1, W2)
    CUDA.synchronize()

    # ------------------------------------------------------------------------
    # Test 1: Rank-Deficient Moore-Penrose (order=2 vs order=3)
    # ------------------------------------------------------------------------
    println("\n--- Test 1: Rank-Deficient Moore-Penrose A+ (kappa=20, tol=1e-12) ---")
    for (n, r) in ((512, 384), (1024, 768))
        A_cpu = make_rank_deficient_matrix(rng, n, n, r, 20.0)
        A_gpu = CuMatrix{Float64}(A_cpu)
        Ap_ref = n == 512 ? pinv(A_cpu; rtol=1e-8) : nothing

        for ord in (2, 3)
            Ap, info = ozaki_pinv(A_gpu; tol=1e-12, maxiter=80, order=ord, num_moduli=15, min_dim=256)
            ax = verify_penrose_axioms(A_gpu, Ap)
            cpu_err = if Ap_ref !== nothing
                Ap_host = Array(Ap)
                norm(Ap_host - Ap_ref) / norm(Ap_ref)
            else
                NaN
            end
            @printf("  N=%4d r=%3d order=%d | it=%2d gemms=%3d time=%.4fs | TFLOPS=%.2f | P1=%.2e P2=%.2e P3=%.2e P4=%.2e",
                    n, r, ord, info.iters, info.n_gemms, info.elapsed, info.tflops,
                    ax.e1, ax.e2, ax.e3, ax.e4)
            if !isnan(cpu_err)
                @printf(" | rel_pinv_err=%.2e\n", cpu_err)
            else
                println()
            end
        end
    end

    # ------------------------------------------------------------------------
    # Test 2: General Non-Normal Index k=2 Drazin (Cline-Greville)
    # ------------------------------------------------------------------------
    println("\n--- Test 2: General Non-Normal Index k=2 Drazin (Cline-Greville A^k (A^(2k+1))^+ A^k) ---")
    for (n, r) in ((512, 384), (1024, 768))
        A_cpu, AD_ref = make_nonnormal_drazin_matrix(rng, n, r)
        A_gpu = CuMatrix{Float64}(A_cpu)

        AD, dinfo = ozaki_drazin_cline_greville(A_gpu, 2; tol=1e-12, maxiter=100, order=2,
                                                num_moduli=15, min_dim=256)
        dx = verify_drazin_axioms(A_gpu, AD, 2)
        AD_host = Array(AD)
        rel_ref = norm(AD_host - AD_ref) / norm(AD_ref)
        @printf("  N=%4d r=%3d k=2 | it=%2d gemms=%3d time=%.4fs | D1=%.2e D2=%.2e D3=%.2e | AC*AN=%.2e AN^2=%.2e | rel_ref=%.2e\n",
                n, r, dinfo.iters, dinfo.n_gemms, dinfo.elapsed,
                dx.d1, dx.d2, dx.d3, dx.cn_orth, dx.nilp_k, rel_ref)
    end

    # ------------------------------------------------------------------------
    # Test 3: Symmetric Singular Index k=1 Drazin (Direct Schulz vs Cline-Greville)
    # ------------------------------------------------------------------------
    println("\n--- Test 3: Symmetric Indefinite Singular k=1 Drazin (kappa=20) ---")
    for (n, r) in ((512, 384), (1024, 768))
        A_cpu, AD_ref = make_symmetric_singular_matrix(rng, n, r, 20.0)
        A_gpu = CuMatrix{Float64}(A_cpu)

        AD_ds, ds_info = ozaki_drazin_direct_schulz(A_gpu, 1; tol=1e-12, maxiter=80,
                                                    num_moduli=15, min_dim=256)
        dx_ds = verify_drazin_axioms(A_gpu, AD_ds, 1)
        rel_ds = norm(Array(AD_ds) - AD_ref) / norm(AD_ref)
        @printf("  [Direct Schulz ] N=%4d r=%3d | it=%2d time=%.4fs TFLOPS=%.2f | D1=%.2e D2=%.2e D3=%.2e CN=%.2e N1=%.2e | rel_ref=%.2e\n",
                n, r, ds_info.iters, ds_info.elapsed, ds_info.tflops,
                dx_ds.d1, dx_ds.d2, dx_ds.d3, dx_ds.cn_orth, dx_ds.nilp_k, rel_ds)

        AD_cg, cg_info = ozaki_drazin_cline_greville(A_gpu, 1; tol=1e-12, maxiter=100, order=2,
                                                     num_moduli=15, min_dim=256)
        dx_cg = verify_drazin_axioms(A_gpu, AD_cg, 1)
        rel_cg = norm(Array(AD_cg) - AD_ref) / norm(AD_ref)
        @printf("  [Cline-Greville] N=%4d r=%3d | it=%2d time=%.4fs TFLOPS=%.2f | D1=%.2e D2=%.2e D3=%.2e CN=%.2e N1=%.2e | rel_ref=%.2e\n",
                n, r, cg_info.iters, cg_info.elapsed, cg_info.tflops,
                dx_cg.d1, dx_cg.d2, dx_cg.d3, dx_cg.cn_orth, dx_cg.nilp_k, rel_cg)
    end

    # ------------------------------------------------------------------------
    # Test 4: GB10 Throughput Scaling Sweep (Ozaki-II CRT vs Native cuBLAS FP64)
    # ------------------------------------------------------------------------
    println("\n--- Test 4: GB10 Throughput Scaling Sweep (ozaki_pinv order=2, kappa=10, tol=1e-12) ---")
    for n in (512, 1024, 2048, 4096)
        r = div(3 * n, 4)
        A_cpu = make_rank_deficient_matrix(rng, n, n, r, 10.0)
        A_gpu = CuMatrix{Float64}(A_cpu)

        Ap_oz, oz_info = ozaki_pinv(A_gpu; tol=1e-12, maxiter=80, order=2, num_moduli=15, min_dim=256)
        ax_oz = verify_penrose_axioms(A_gpu, Ap_oz; num_moduli=15, min_dim=256)

        Ap_fp, fp_info = ozaki_pinv(A_gpu; tol=1e-12, maxiter=80, order=2, num_moduli=15, min_dim=10^9)
        ax_fp = verify_penrose_axioms(A_gpu, Ap_fp; num_moduli=15, min_dim=10^9)

        speedup = fp_info.elapsed / oz_info.elapsed
        @printf("  N=%4d r=%4d | Ozaki-II: %6.3fs %2d it %5.2f TFLOPS (maxP=%.2e) | cuBLAS FP64: %6.3fs %2d it %5.2f TFLOPS (maxP=%.2e) | Speedup=%.2fx\n",
                n, r,
                oz_info.elapsed, oz_info.iters, oz_info.tflops, ax_oz.max_err,
                fp_info.elapsed, fp_info.iters, fp_info.tflops, ax_fp.max_err,
                speedup)
    end
end

end # module Ozaki2DrazinPinv

if abspath(PROGRAM_FILE) == @__FILE__
    Ozaki2DrazinPinv.main()
end
