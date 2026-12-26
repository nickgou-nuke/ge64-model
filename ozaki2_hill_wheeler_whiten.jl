module Ozaki2HillWheelerWhiten

include(joinpath(@__DIR__, "ozaki2_drazin_pinv.jl"))
using .Ozaki2DrazinPinv
using .Ozaki2DrazinPinv.Ozaki2CRT

using CUDA
using LinearAlgebra
using Printf
using Random

export ozaki_psd_inv_sqrt, verify_hill_wheeler_whiten

"""
    ozaki_psd_inv_sqrt(N::CuMatrix{Float64}; tol=1e-12, maxiter=80,
                       num_moduli=15, min_dim=256)

Computes the symmetric positive-semidefinite Hill-Wheeler whitening operator
`X = N^{+1/2}`, its forward square root `S = N^{1/2}`, the range projector
`P = N N^+`, and the pseudoinverse `N^+` purely via dense GPU GEMMs
(`crt_dgemm_auto!`, zero SVD):
1. `N^+` via `ozaki_drazin_direct_schulz(N, 1; ...)` and `P = N * N^+`.
2. Coupled Newton-Schulz iteration restricted to `Range(N)`:
   `Y_0 = c * N`, `Z_0 = P`, with `c = 1 / (1.05 * lam_max(N))`,
   `T = 0.5 * (3 * P - Z * Y)`, `Y <- Y * T`, `Z <- T * Z`.
3. Returns `X = sqrt(c) * Z = N^{+1/2}`, `S = (1 / sqrt(c)) * Y = N^{1/2}`.
"""
function ozaki_psd_inv_sqrt(N::CuMatrix{Float64};
                            tol::Float64=1e-12,
                            maxiter::Int=80,
                            num_moduli::Int=15,
                            min_dim::Int=256)
    m, n = size(N)
    m == n || error("Hill-Wheeler norm matrix must be square, got ($m, $n)")

    CUDA.synchronize()
    t0 = time_ns()

    N_pinv, ds_info = Ozaki2DrazinPinv.ozaki_drazin_direct_schulz(
        N, 1; tol=tol, maxiter=maxiter, num_moduli=num_moduli, min_dim=min_dim
    )

    P = CUDA.zeros(Float64, n, n)
    crt_dgemm_auto!(P, N, N_pinv; num_moduli=num_moduli, min_dim=min_dim)

    lam_max = Ozaki2DrazinPinv.estimate_psd_spectral_norm(N; power_iters=12)
    c = 1.0 / (1.05 * lam_max)

    Y = c .* N
    Z = copy(P)
    Y_next = similar(N)
    Z_next = similar(N)
    ZY = similar(N)
    T = similar(N)
    Diff = similar(N)

    ns_gemms = 1
    total_flops = ds_info.tflops * ds_info.elapsed * 1e12 + 2.0 * n * n * n
    rel_diff = Inf
    ns_iters = 0
    converged = false

    for it in 1:maxiter
        ns_iters = it
        crt_dgemm_auto!(ZY, Z, Y; num_moduli=num_moduli, min_dim=min_dim)
        @. T = 0.5 * (3.0 * P - ZY)
        crt_dgemm_auto!(Y_next, Y, T; num_moduli=num_moduli, min_dim=min_dim)
        crt_dgemm_auto!(Z_next, T, Z; num_moduli=num_moduli, min_dim=min_dim)

        ns_gemms += 3
        total_flops += 3.0 * 2.0 * n * n * n

        if it >= 2
            @. Diff = Z_next - Z
            rel_diff = norm(Diff) / max(1.0, norm(Z_next))
            Y, Y_next = Y_next, Y
            Z, Z_next = Z_next, Z
            if rel_diff <= tol
                converged = true
                break
            end
        else
            Y, Y_next = Y_next, Y
            Z, Z_next = Z_next, Z
        end
    end

    inv_sqrt_c = 1.0 / sqrt(c)
    sqrt_c = sqrt(c)
    @. Y = inv_sqrt_c * Y
    @. Z = sqrt_c * Z

    CUDA.synchronize()
    elapsed = (time_ns() - t0) * 1e-9
    tflops = elapsed > 0.0 ? (total_flops / elapsed) * 1e-12 : 0.0

    return Z, Y, P, N_pinv, (
        pinv_iters=ds_info.iters,
        ns_iters=ns_iters,
        n_gemms=ds_info.n_gemms + ns_gemms,
        elapsed=elapsed,
        tflops=tflops,
        rel_diff=rel_diff,
        converged=converged && ds_info.converged,
    )
end

"""
    verify_hill_wheeler_whiten(N, X, S, P, N_pinv; num_moduli=15, min_dim=256)

Checks the four Hill-Wheeler whitening identities on GPU via `crt_dgemm_auto!`:
1. `e_whiten = ||X * N * X - P||_F / max(1, ||P||_F)`
2. `e_sq_inv = ||X * X - N_pinv||_F / max(1, ||N_pinv||_F)`
3. `e_sq_fwd = ||S * S - N||_F / max(1, ||N||_F)`
4. `e_proj   = ||P * P - P||_F / max(1, ||P||_F)`
"""
function verify_hill_wheeler_whiten(N::CuMatrix{Float64},
                                    X::CuMatrix{Float64},
                                    S::CuMatrix{Float64},
                                    P::CuMatrix{Float64},
                                    N_pinv::CuMatrix{Float64};
                                    num_moduli::Int=15,
                                    min_dim::Int=256)
    normN = max(1.0, norm(N))
    normP = max(1.0, norm(P))
    normNp = max(1.0, norm(N_pinv))

    T = similar(N)
    U = similar(N)

    crt_dgemm_auto!(T, X, N; num_moduli=num_moduli, min_dim=min_dim)
    crt_dgemm_auto!(U, T, X; num_moduli=num_moduli, min_dim=min_dim)
    U .-= P
    e_whiten = norm(U) / normP

    crt_dgemm_auto!(U, X, X; num_moduli=num_moduli, min_dim=min_dim)
    U .-= N_pinv
    e_sq_inv = norm(U) / normNp

    crt_dgemm_auto!(U, S, S; num_moduli=num_moduli, min_dim=min_dim)
    U .-= N
    e_sq_fwd = norm(U) / normN

    crt_dgemm_auto!(U, P, P; num_moduli=num_moduli, min_dim=min_dim)
    U .-= P
    e_proj = norm(U) / normP

    return (
        e_whiten=e_whiten,
        e_sq_inv=e_sq_inv,
        e_sq_fwd=e_sq_fwd,
        e_proj=e_proj,
        max_err=max(e_whiten, e_sq_inv, e_sq_fwd, e_proj),
    )
end

function make_gcm_norm_matrix(rng::AbstractRNG, n::Int, r::Int, kappa::Float64)
    Q = Matrix(qr(randn(rng, n, r)).Q)
    lam = exp.(range(log(1.0), log(1.0 / kappa); length=r))
    N_cpu = (Q .* lam') * Q'
    N_cpu = 0.5 * (N_cpu + N_cpu')
    X_ref = (Q .* (1.0 ./ sqrt.(lam))') * Q'
    X_ref = 0.5 * (X_ref + X_ref')
    return N_cpu, X_ref
end

function main()
    rng = MersenneTwister(20261217)
    println("==========================================================================")
    println("GB10 Ozaki-II CRT SVD-Free Hill-Wheeler Whitening (N^{+1/2}) Benchmark")
    println("CUDA device: ", CUDA.name(CUDA.device()))
    println("==========================================================================")

    # Warm-up Ozaki-II & cuBLAS at N=512
    W1 = CUDA.randn(Float64, 512, 512)
    W2 = CUDA.randn(Float64, 512, 512)
    W3 = similar(W1)
    crt_dgemm_auto!(W3, W1, W2; num_moduli=15, min_dim=256)
    mul!(W3, W1, W2)
    CUDA.synchronize()

    for kappa in (10.0, 20.0)
        println(@sprintf("\n--- Hill-Wheeler PSD Overlap Whitening (rank = 3N/4, kappa = %.0f, tol = 1e-12) ---", kappa))
        for n in (512, 1024, 2048)
            r = div(3 * n, 4)
            N_cpu, X_ref = make_gcm_norm_matrix(rng, n, r, kappa)
            N_gpu = CuMatrix{Float64}(N_cpu)

            X_oz, S_oz, P_oz, Np_oz, info_oz = ozaki_psd_inv_sqrt(
                N_gpu; tol=1e-12, maxiter=80, num_moduli=15, min_dim=256
            )
            chk_oz = verify_hill_wheeler_whiten(
                N_gpu, X_oz, S_oz, P_oz, Np_oz; num_moduli=15, min_dim=256
            )
            rel_oz = norm(Array(X_oz) - X_ref) / norm(X_ref)

            X_fp, S_fp, P_fp, Np_fp, info_fp = ozaki_psd_inv_sqrt(
                N_gpu; tol=1e-12, maxiter=80, num_moduli=15, min_dim=10^9
            )
            chk_fp = verify_hill_wheeler_whiten(
                N_gpu, X_fp, S_fp, P_fp, Np_fp; num_moduli=15, min_dim=10^9
            )

            speedup = info_fp.elapsed / info_oz.elapsed
            @printf("  N=%4d r=%4d | Ozaki-II: %6.3fs (pinv=%2d, ns=%2d it, %5.2f TFLOPS) | XNX-P=%.2e X^2-N+=%.2e S^2-N=%.2e P^2-P=%.2e ref=%.2e | cuBLAS FP64: %6.3fs (%5.2f TFLOPS, max=%.2e) | Speedup=%.2fx\n",
                    n, r,
                    info_oz.elapsed, info_oz.pinv_iters, info_oz.ns_iters, info_oz.tflops,
                    chk_oz.e_whiten, chk_oz.e_sq_inv, chk_oz.e_sq_fwd, chk_oz.e_proj, rel_oz,
                    info_fp.elapsed, info_fp.tflops, chk_fp.max_err,
                    speedup)
        end
    end
end

end # module Ozaki2HillWheelerWhiten

if abspath(PROGRAM_FILE) == @__FILE__
    Ozaki2HillWheelerWhiten.main()
end
