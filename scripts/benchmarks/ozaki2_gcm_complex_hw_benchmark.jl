module Ozaki2GcmComplexHWBenchmark

include(joinpath(@__DIR__, "ozaki2_hill_wheeler_whiten.jl"))
using .Ozaki2HillWheelerWhiten
using .Ozaki2HillWheelerWhiten.Ozaki2DrazinPinv
using .Ozaki2HillWheelerWhiten.Ozaki2DrazinPinv.Ozaki2CRT

using CUDA
using LinearAlgebra
using Printf
using Random

export embed_real, unembed_real, solve_hw_ozaki_complex

"""
    embed_real(M::AbstractMatrix{ComplexF64}) -> Matrix{Float64}

Realified doubled-real embedding `Phi(M) = [Re(M) -Im(M); Im(M) Re(M)]`,
mapping Complex-Hermitian operators into real symmetric matrices suitable
for real Ozaki-II INT8 CRT Tensor-Core GEMM.
"""
function embed_real(M::AbstractMatrix{ComplexF64})::Matrix{Float64}
    A = real.(M)
    B = imag.(M)
    return [A -B; B A]
end

"""
    unembed_real(R::AbstractMatrix{Float64}) -> Matrix{ComplexF64}

Inverts `embed_real` with skew-block averaging:
`0.5 * ((R11 + R22) + im * (R21 - R12))`.
"""
function unembed_real(R::AbstractMatrix{Float64})::Matrix{ComplexF64}
    n2 = size(R, 1)
    n = div(n2, 2)
    R11 = @view R[1:n, 1:n]
    R12 = @view R[1:n, (n+1):n2]
    R21 = @view R[(n+1):n2, 1:n]
    R22 = @view R[(n+1):n2, (n+1):n2]
    return ComplexF64.(0.5 .* (R11 .+ R22), 0.5 .* (R21 .- R12))
end

"""
    solve_hw_ozaki_complex(N_raw::Matrix{ComplexF64}, H_raw::Matrix{ComplexF64};
                           tol=1e-12, maxiter=80, num_moduli=15, min_dim=256)

Solves the rank-deficient Complex-Hermitian Hill-Wheeler generalized eigenproblem
`H_raw c = E N_raw c` via the doubled-real Ozaki-II CRT GPU whitening solver
(`ozaki_psd_inv_sqrt`), returning the kept eigenpairs, GPU timing/TFLOPS,
and the Lean-contract projected residual `||X (H c - E N c)||`.
"""
function solve_hw_ozaki_complex(N_raw::Matrix{ComplexF64},
                                H_raw::Matrix{ComplexF64};
                                tol::Float64=1e-12,
                                maxiter::Int=80,
                                num_moduli::Int=15,
                                min_dim::Int=256)
    n = size(N_raw, 1)
    N_r = CuMatrix{Float64}(embed_real(N_raw))
    H_r = CuMatrix{Float64}(embed_real(H_raw))

    X_r, _, P_r, _, winfo = ozaki_psd_inv_sqrt(
        N_r; tol=tol, maxiter=maxiter, num_moduli=num_moduli, min_dim=min_dim
    )

    T_r = similar(N_r)
    H_tilde_r = similar(N_r)
    crt_dgemm_auto!(T_r, X_r, H_r; num_moduli=num_moduli, min_dim=min_dim)
    crt_dgemm_auto!(H_tilde_r, T_r, X_r; num_moduli=num_moduli, min_dim=min_dim)

    W_check_r = similar(N_r)
    crt_dgemm_auto!(T_r, X_r, N_r; num_moduli=num_moduli, min_dim=min_dim)
    crt_dgemm_auto!(W_check_r, T_r, X_r; num_moduli=num_moduli, min_dim=min_dim)
    CUDA.synchronize()

    X_c = unembed_real(Array(X_r))
    P_c = unembed_real(Array(P_r))
    P_c = 0.5 * (P_c + P_c')
    whiten_err = norm(unembed_real(Array(W_check_r)) - P_c) / max(1.0, norm(P_c))

    H_tilde_c = unembed_real(Array(H_tilde_r))
    H_tilde_c = 0.5 * (H_tilde_c + H_tilde_c')

    # Shift ker(P_c) cleanly out of the physical spectrum without disturbing Range(P_c)
    Q_shift = H_tilde_c + 1.0e6 * (Matrix{ComplexF64}(I, n, n) - P_c)
    eig = eigen(Hermitian(0.5 * (Q_shift + Q_shift')))

    keep = [j for j in 1:n if norm(P_c * eig.vectors[:, j]) > 0.5]
    evals = eig.values[keep]
    vecs_y = eig.vectors[:, keep]
    vecs_c = X_c * vecs_y

    # Verify the Lean DrazinCoupledWhiteningBridge.whitened_hill_wheeler_residual_zero contract
    # on the lowest (ground-state) eigenmode:
    E0 = evals[1]
    c0 = vecs_c[:, 1]
    hw_res0 = norm(X_c * (H_raw * c0 - E0 * (N_raw * c0))) / max(1.0, abs(E0) * norm(c0))
    norm_c0 = real(dot(c0, N_raw * c0))

    return (
        evals=evals,
        vecs_c=vecs_c,
        n_kept=length(keep),
        whiten_err=whiten_err,
        hw_res0=hw_res0,
        norm_c0=norm_c0,
        info=winfo,
    )
end

function make_complex_gcm_pair(rng::AbstractRNG, n::Int, r::Int, kappa::Float64)
    Z = randn(rng, ComplexF64, n, r)
    Q = Matrix(qr(Z).Q)
    lam = exp.(range(log(1.0), log(1.0 / kappa); length=r))
    N_raw = (Q .* lam') * Q'
    N_raw = 0.5 * (N_raw + N_raw')

    # Physical Hamiltonian: eigenvalues inside Range(N) span [-32.0, +8.0] MeV
    spec_phys = collect(range(-32.0, 8.0; length=r))
    A_phys = (Q .* (lam .* spec_phys)') * Q'
    # Add null-space coupling that vanishes under P_Q H P_Q or exercises whitening
    N_null_vec = randn(rng, ComplexF64, n, n - r)
    # Keep H genuinely Hermitian with physical spectrum determined on Range(N)
    H_raw = 0.5 * (A_phys + A_phys')

    # Exact reference on Q subspace: E_0 = -32.0 MeV (when Q*H*Q is diagonal in Q!)
    # Add random off-diagonal unitary mixing inside Q so Q and H do not share eigenvectors:
    U_mix = Matrix(qr(randn(rng, ComplexF64, r, r)).Q)
    H_sub = U_mix * Diagonal(spec_phys) * U_mix'
    S_sqrt = Q * Diagonal(sqrt.(lam))
    H_raw = S_sqrt * H_sub * S_sqrt'
    H_raw = 0.5 * (H_raw + H_raw')

    return N_raw, H_raw, spec_phys[1]
end

function main()
    rng = MersenneTwister(20261218)
    println("==========================================================================")
    println("GB10 Doubled-Real Ozaki-II CRT Complex-Hermitian Hill-Wheeler GCM Benchmark")
    println("CUDA device: ", CUDA.name(CUDA.device()))
    println("==========================================================================")

    # Warm-up doubled-real size 512
    W1 = CUDA.randn(Float64, 512, 512)
    W2 = CUDA.randn(Float64, 512, 512)
    W3 = similar(W1)
    crt_dgemm_auto!(W3, W1, W2; num_moduli=15, min_dim=256)
    mul!(W3, W1, W2)
    CUDA.synchronize()

    for (n, kappa) in ((256, 10.0), (512, 10.0), (1024, 10.0), (512, 20.0), (1024, 20.0))
        r = div(3 * n, 4)
        N_raw, H_raw, E0_exact = make_complex_gcm_pair(rng, n, r, kappa)

        res_oz = solve_hw_ozaki_complex(
            N_raw, H_raw; tol=1e-12, maxiter=80, num_moduli=15, min_dim=256
        )
        res_fp = solve_hw_ozaki_complex(
            N_raw, H_raw; tol=1e-12, maxiter=80, num_moduli=15, min_dim=10^9
        )

        err_E0_oz = abs(res_oz.evals[1] - E0_exact)
        err_E0_fp = abs(res_fp.evals[1] - E0_exact)
        speedup = res_fp.info.elapsed / res_oz.info.elapsed

        @printf("  n=%4d (2n=%4d) r=%4d kappa=%2.0f | kept=%4d | Ozaki-II: %6.3fs (%5.2f TFLOPS) |dE0|=%.2e ||XNX-P||=%.2e ||X(Hc-ENc)||=%.2e | FP64: %6.3fs (%5.2f TFLOPS) |dE0|=%.2e | Speedup=%.2fx\n",
                n, 2 * n, r, kappa, res_oz.n_kept,
                res_oz.info.elapsed, res_oz.info.tflops, err_E0_oz, res_oz.whiten_err, res_oz.hw_res0,
                res_fp.info.elapsed, res_fp.info.tflops, err_E0_fp,
                speedup)
    end
end

end # module Ozaki2GcmComplexHWBenchmark

if abspath(PROGRAM_FILE) == @__FILE__
    Ozaki2GcmComplexHWBenchmark.main()
end
