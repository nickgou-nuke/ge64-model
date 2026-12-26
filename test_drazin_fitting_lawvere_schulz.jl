#!/usr/bin/env julia
"""
Construction 1 Verification Suite:
Drazin Fitting Colimit/Limit, Lawvere Metric Schulz omega-Chains,
Two-Stage Range-Projection Retraction, and Finite-vs-Metric Separation.

Matches Lean 4.36.0 module:
  InfoGeometry.Singular.DrazinFittingLawvereSchulzBridge
Uses Ozaki2CRT (libozaki2_crt.so) on GPU alongside exact/high-precision CPU checks.
"""

using LinearAlgebra
BLAS.set_num_threads(2)

using CUDA
CUDA.allowscalar(false)

using Printf
using Random

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

const REPORT_PATH = joinpath(@__DIR__, "runs", "drazin_fitting_lawvere_schulz_report.txt")

# ---------------------------------------------------------------------------
# Subspace & Fitting Decomposition Helpers
# ---------------------------------------------------------------------------

function ortho_kernel_basis(M::AbstractMatrix{Float64}; tol::Float64=1e-10)
    F = svd(M; full=true)
    r = count(s -> s > tol * max(1.0, F.S[1]), F.S)
    return F.Vt[(r + 1):end, :]' |> Matrix
end

function ortho_range_basis(M::AbstractMatrix{Float64}; tol::Float64=1e-10)
    F = svd(M; full=true)
    r = count(s -> s > tol * max(1.0, F.S[1]), F.S)
    return F.U[:, 1:r]
end

function subspace_proj_diff(Q1::AbstractMatrix{Float64}, Q2::AbstractMatrix{Float64})
    P1 = isempty(Q1) ? zeros(size(Q1, 1), size(Q1, 1)) : Q1 * Q1'
    P2 = isempty(Q2) ? zeros(size(Q2, 1), size(Q2, 1)) : Q2 * Q2'
    return norm(P1 - P2)
end

function make_block_drazin_matrix(n::Int, core_dim::Int, nilp_sizes::Vector{Int};
                                  skew_s::Float64=0.18, seed::Int=2026)
    @assert core_dim + sum(nilp_sizes) == n
    rng = MersenneTwister(seed)
    B = zeros(Float64, n, n)
    # Invertible non-normal core with eigenvalues in [0.65, 1.05]
    core_eigs = collect(range(0.65, 1.05; length=core_dim))
    Core = Matrix{Float64}(Diagonal(core_eigs))
    for i in 1:(core_dim - 1)
        Core[i, i + 1] = 0.08 * sin(1.3 * i)
    end
    B[1:core_dim, 1:core_dim] .= Core

    pos = core_dim + 1
    for sz in nilp_sizes
        for j in 1:(sz - 1)
            B[pos + j - 1, pos + j] = 1.0
        end
        pos += sz
    end

    if skew_s == 0.0
        S = Matrix{Float64}(I, n, n)
    else
        Su = UpperTriangular(I + skew_s * randn(rng, n, n) / sqrt(Float64(n)))
        Sl = LowerTriangular(I + skew_s * randn(rng, n, n) / sqrt(Float64(n)))
        S = Matrix(Su) * Matrix(Sl)
    end
    Sinv = inv(S)
    A = S * B * Sinv

    BD = zeros(Float64, n, n)
    BD[1:core_dim, 1:core_dim] .= inv(Core)
    AD_exact = S * BD * Sinv

    QC_exact = S[:, 1:core_dim]
    QN_exact = S[:, (core_dim + 1):n]
    return (A=A, AD_exact=AD_exact, S=S, Sinv=Sinv, B=B,
            QC_exact=QC_exact, QN_exact=QN_exact, k=maximum(nilp_sizes))
end

function schulz_step_cpu(A::Matrix{Float64}, X::Matrix{Float64})
    m = size(A, 1)
    Im = Matrix{Float64}(I, m, m)
    return X * (2.0 * Im - A * X)
end

function schulz_step_gpu!(X_next::CuMatrix{Float64}, A::CuMatrix{Float64}, X::CuMatrix{Float64},
                          Y::CuMatrix{Float64}, R::CuMatrix{Float64}, Im::CuMatrix{Float64};
                          num_moduli::Int=16, min_dim::Int=256)
    Ozaki2CRT.crt_dgemm_auto!(Y, A, X; num_moduli=num_moduli, min_dim=min_dim)
    @. R = 2.0 * Im - Y
    Ozaki2CRT.crt_dgemm_auto!(X_next, X, R; num_moduli=num_moduli, min_dim=min_dim)
    return X_next
end

function run_tests()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("=== Construction 1: Drazin Fitting Colimit, Lawvere Schulz & Retraction Suite ===")
    @assert CUDA.functional() "CUDA must be functional on host"
    logline("CUDA device: $(CUDA.name(CUDA.device()))")

    # Warm up Ozaki2CRT GPU kernel on 256x256
    W1 = CUDA.randn(Float64, 256, 256)
    W2 = CUDA.randn(Float64, 256, 256)
    W3 = similar(W1)
    Ozaki2CRT.crt_dgemm!(W3, W1, W2; num_moduli=16)
    CUDA.synchronize()

    # -----------------------------------------------------------------------
    # 1. Ascending Kernel / Descending Range Stabilization & Fitting Split
    # -----------------------------------------------------------------------
    logline("\n--- 1. Ascending Kernel / Descending Range Stabilization & Fitting Split ---")
    cases = [
        ("Block_n8_k3", make_block_drazin_matrix(8, 4, [3, 1]; skew_s=0.0, seed=11)),
        ("NonNormal_n12_k4", make_block_drazin_matrix(12, 5, [4, 3]; skew_s=0.28, seed=29)),
    ]

    for (label, data) in cases
        A = data.A
        AD = data.AD_exact
        k = data.k
        n = size(A, 1)
        r_pow = ceil(Int, log2(k))
        two_r = 1 << r_pow

        ker_dims = Int[]
        im_dims = Int[]
        ker_bases = Matrix{Float64}[]
        im_bases = Matrix{Float64}[]
        for m in 0:(k + 3)
            Am = A^m
            push!(ker_bases, ortho_kernel_basis(Am))
            push!(im_bases, ortho_range_basis(Am))
            push!(ker_dims, size(ker_bases[end], 2))
            push!(im_dims, size(im_bases[end], 2))
        end

        # Verify strict ascent/descent up to k, then exact stabilization for m >= k and at 2^r
        for m in 1:k
            @assert ker_dims[m] < ker_dims[m + 1] "Kernel did not strictly ascend at m=$m for $label"
            @assert im_dims[m] > im_dims[m + 1] "Range did not strictly descend at m=$m for $label"
        end
        for m in (k + 1):(k + 3)
            @assert ker_dims[m + 1] == ker_dims[k + 1]
            @assert im_dims[m + 1] == im_dims[k + 1]
            @assert subspace_proj_diff(ker_bases[m + 1], ker_bases[k + 1]) < 1e-11
            @assert subspace_proj_diff(im_bases[m + 1], im_bases[k + 1]) < 1e-11
        end

        ker_2r = ortho_kernel_basis(A^two_r)
        im_2r = ortho_range_basis(A^two_r)
        @assert subspace_proj_diff(ker_2r, ker_bases[k + 1]) < 1e-11
        @assert subspace_proj_diff(im_2r, im_bases[k + 1]) < 1e-11

        QC = im_bases[k + 1]
        QN = ker_bases[k + 1]
        @assert size(QC, 2) + size(QN, 2) == n
        split_svals = svdvals(hcat(QC, QN))
        @assert split_svals[end] > 0.1 "Fitting split is not complementary for $label"

        # Exact Drazin axioms & Fitting subspace action
        d1 = norm(A^(k + 1) * AD - A^k) / norm(A^k)
        d2 = norm(AD * A * AD - AD) / norm(AD)
        d3 = norm(A * AD - AD * A) / norm(A * AD)
        nilp_act = norm(AD * QN)
        core_act = norm((AD * A - I) * QC)
        P = A * AD
        proj_c = norm((P - I) * QC)
        proj_n = norm(P * QN)
        @assert max(d1, d2, d3, nilp_act, core_act, proj_c, proj_n) < 1e-11

        logline(@sprintf("  %-18s | ind=%d 2^r=%d | ker_dims=%s | im_dims=%s | sigma_min(C+N)=%.3f | max_Drazin_err=%.2e",
                         label, k, two_r, string(ker_dims), string(im_dims), split_svals[end],
                         max(d1, d2, d3, nilp_act, core_act, proj_c, proj_n)))
    end

    # -----------------------------------------------------------------------
    # 2. Lawvere Metric & Schulz omega-Chain Convergence (MP vs Drazin)
    # -----------------------------------------------------------------------
    logline("\n--- 2. Lawvere Metric & Schulz omega-Chain Convergence (MP vs Drazin) ---")
    # Lawvere metric axioms for d(X, Y) = ||X - Y||_F
    X_a = [1.0 0.3; -0.2 0.7]
    X_b = [0.5 0.8; 0.1 -0.4]
    X_c = [-0.3 0.2; 0.9 1.1]
    @assert norm(X_a - X_a) == 0.0
    @assert norm(X_a - X_c) <= norm(X_a - X_b) + norm(X_b - X_c) + 1e-15

    # Explicit 2x2 non-normal witness M = [1 1; 0 0]
    M2 = [1.0 1.0; 0.0 0.0]
    MD_exact = M2
    MP_exact = [0.5 0.0; 0.5 0.0]
    sep_norm = norm(MD_exact - MP_exact)
    @assert abs(sep_norm - sqrt(1.5)) < 1e-14

    alpha2 = 0.4
    # MP subcategory: X_0 = alpha * M^T
    X_mp = alpha2 * transpose(M2) |> Matrix
    eps_mp = norm(M2 * MP_exact - M2 * X_mp)
    @assert eps_mp < 1.0
    max_ratio_mp = 0.0
    for m in 0:6
        err_m = norm(MP_exact - X_mp)
        bound_m = norm(MP_exact) * eps_mp^(2^m)
        @assert err_m <= bound_m + 1e-14
        max_ratio_mp = max(max_ratio_mp, err_m / max(bound_m, 1e-16))
        X_mp = schulz_step_cpu(M2, X_mp)
    end
    @assert norm(X_mp - MP_exact) < 1e-14

    # Fitting-core Drazin subcategory: X_0 = alpha * M^1
    X_dr = alpha2 * M2
    eps_dr = norm(M2 * MD_exact - M2 * X_dr)
    @assert eps_dr < 1.0
    for m in 0:6
        err_m = norm(MD_exact - X_dr)
        bound_m = norm(MD_exact) * eps_dr^(2^m)
        @assert err_m <= bound_m + 1e-14
        @assert norm(M2 * X_dr - X_dr * M2) < 1e-14
        X_dr = schulz_step_cpu(M2, X_dr)
    end
    @assert norm(X_dr - MD_exact) < 1e-14
    logline(@sprintf("  2x2 Witness M=[1 1;0 0]: ||M^D - M^+||_F=%.4f | MP_err=%.2e (eps=%.3f) | Drazin_err=%.2e (eps=%.3f)",
                     sep_norm, norm(X_mp - MP_exact), eps_mp, norm(X_dr - MD_exact), eps_dr))

    # GPU Ozaki2CRT Schulz verification on N=256 (MP and Fitting-core Drazin)
    N_gpu = 256
    rng_gpu = MersenneTwister(202605)
    # 2a. Rank-deficient MP on GPU via Ozaki2CRT.crt_dgemm!
    U_mp = Matrix(qr(randn(rng_gpu, N_gpu, 192)).Q)
    V_mp = Matrix(qr(randn(rng_gpu, N_gpu, 192)).Q)
    s_mp = exp.(range(log(1.0), log(0.25); length=192))
    A_mp_cpu = (U_mp .* s_mp') * V_mp'
    Ap_ref_cpu = (V_mp .* (1.0 ./ s_mp)') * U_mp'

    A_mp_gpu = CuMatrix{Float64}(A_mp_cpu)
    Ap_ref_gpu = CuMatrix{Float64}(Ap_ref_cpu)
    alpha_mp = 1.0 / (1.05 * opnorm(A_mp_cpu)^2)
    X_gpu = CuMatrix{Float64}(alpha_mp * transpose(A_mp_cpu))
    X_next_gpu = similar(X_gpu)
    Y_gpu = similar(X_gpu)
    R_gpu = similar(X_gpu)
    I_gpu = CuMatrix{Float64}(I, N_gpu, N_gpu)

    # Initial Lawvere error epsilon = ||A A^+ - A X_0||_2
    eps_gpu_mp = opnorm(A_mp_cpu * Ap_ref_cpu - A_mp_cpu * (alpha_mp * transpose(A_mp_cpu)))
    @assert eps_gpu_mp < 1.0
    norm_Ap_op = opnorm(Ap_ref_cpu)
    for m in 0:8
        err_op = opnorm(Ap_ref_cpu - Array(X_gpu))
        bound_op = norm_Ap_op * eps_gpu_mp^(2^m)
        @assert err_op <= bound_op + 1e-11 "Lawvere contraction violated at m=$m"
        schulz_step_gpu!(X_next_gpu, A_mp_gpu, X_gpu, Y_gpu, R_gpu, I_gpu; num_moduli=16, min_dim=256)
        X_gpu, X_next_gpu = X_next_gpu, X_gpu
    end
    CUDA.synchronize()
    rel_mp_gpu = norm(Array(X_gpu) - Ap_ref_cpu) / norm(Ap_ref_cpu)
    @assert rel_mp_gpu < 1e-11
    logline(@sprintf("  GPU Ozaki2CRT MP (N=%d, r=192): eps=%.4f | Lawvere 2^m bound satisfied | rel_err=%.2e",
                     N_gpu, eps_gpu_mp, rel_mp_gpu))

    # 2b. Non-normal index k=2 Fitting-core Drazin on GPU via Ozaki2CRT.crt_dgemm!
    # Build non-normal index k=2 matrix with positive core spectrum in [0.65, 1.0] and skew S
    d_gpu = make_block_drazin_matrix(N_gpu, 192, fill(2, 32); skew_s=0.14, seed=404)
    A_dr_cpu = d_gpu.A
    AD_dr_ref = d_gpu.AD_exact
    A_dr_gpu = CuMatrix{Float64}(A_dr_cpu)
    A2_gpu = similar(A_dr_gpu)
    A3_gpu = similar(A_dr_gpu)
    Ozaki2CRT.crt_dgemm!(A2_gpu, A_dr_gpu, A_dr_gpu; num_moduli=16)
    Ozaki2CRT.crt_dgemm!(A3_gpu, A2_gpu, A_dr_gpu; num_moduli=16)
    CUDA.synchronize()
    # Direct Fitting-core seed X_0 = alpha * A^2 (annihilates N_inf immediately!)
    alpha_dr = 1.0 / (1.05 * opnorm(Array(A3_gpu)))
    X_dr_gpu = alpha_dr .* A2_gpu
    for m in 1:10
        schulz_step_gpu!(X_next_gpu, A_dr_gpu, X_dr_gpu, Y_gpu, R_gpu, I_gpu; num_moduli=16, min_dim=256)
        X_dr_gpu, X_next_gpu = X_next_gpu, X_dr_gpu
    end
    CUDA.synchronize()
    AD_dr_host = Array(X_dr_gpu)
    rel_dr_gpu = norm(AD_dr_host - AD_dr_ref) / norm(AD_dr_ref)
    d1_gpu = norm(A_dr_cpu^3 * AD_dr_host - A_dr_cpu^2) / norm(A_dr_cpu^2)
    d2_gpu = norm(AD_dr_host * A_dr_cpu * AD_dr_host - AD_dr_host) / norm(AD_dr_host)
    d3_gpu = norm(A_dr_cpu * AD_dr_host - AD_dr_host * A_dr_cpu) / norm(A_dr_cpu * AD_dr_host)
    @assert max(rel_dr_gpu, d1_gpu, d2_gpu, d3_gpu) < 1e-11
    logline(@sprintf("  GPU Ozaki2CRT Fitting-Core Drazin (N=%d, k=2): rel_err=%.2e | D1=%.2e D2=%.2e D3=%.2e",
                     N_gpu, rel_dr_gpu, d1_gpu, d2_gpu, d3_gpu))

    # -----------------------------------------------------------------------
    # 3. Two-Stage Idempotent Range-Projection Retraction (Countering N_inf Leakage)
    # -----------------------------------------------------------------------
    logline("\n--- 3. Two-Stage Idempotent Range-Projection Retraction (N_inf Leakage) ---")
    # 3a. CPU exact test on NonNormal_n12_k4
    d_ret = cases[2][2]
    A_r = d_ret.A
    AD_r = d_ret.AD_exact
    P_r = A_r * AD_r
    I_r = Matrix{Float64}(I, 12, 12)
    # Construct pure N_inf leakage Z_N = (I - P_r) * R_rand * (I - P_r) with non-zero ker(A) component
    QN_r = d_ret.QN_exact
    Z_leak = QN_r * [1.0 0.0 0.0 0.0 0.0 0.0 0.0;
                     zeros(6, 7)] * pinv(d_ret.S)[(6):12, :]
    # Specifically, QN_r[:, 1] is in ker(A) (the start of the size-4 Jordan block!)
    @assert norm(A_r * QN_r[:, 1]) < 1e-13
    X_near = AD_r + 1e-4 * (P_r * randn(MersenneTwister(7), 12, 12) * P_r)
    delta_leak = 1e-3
    X_tilde = X_near + delta_leak * Z_leak

    # Without retraction: ker(A) leakage doubles every step: X -> X(2I - AX)
    X_noret = copy(X_tilde)
    leak_noret_0 = norm((I_r - P_r) * X_noret)
    for _ in 1:10
        X_noret = schulz_step_cpu(A_r, X_noret)
    end
    leak_noret_10 = norm((I_r - P_r) * X_noret)
    @assert leak_noret_10 > 500.0 * leak_noret_0 "Expected exponential growth of N_inf leakage without retraction"

    # With two-stage idempotent range-projection retraction: Pi(X_tilde) = P * X_tilde * P
    X_retract = P_r * X_tilde * P_r
    @assert norm((I_r - P_r) * X_retract) < 1e-14
    @assert norm(X_retract * (I_r - P_r)) < 1e-14
    @assert norm(X_retract - AD_r) <= (opnorm(P_r)^2) * norm(X_tilde - AD_r) + 1e-14
    X_rec = copy(X_retract)
    for _ in 1:4
        X_rec = schulz_step_cpu(A_r, X_rec)
    end
    err_rec_cpu = norm(X_rec - AD_r) / norm(AD_r)
    @assert err_rec_cpu < 1e-13

    # Approximate projector perturbation bound: ||P_tilde X_tilde P_tilde - P X_tilde P||
    eta = 1e-6
    rng_p = MersenneTwister(91)
    dP = eta * (randn(rng_p, 12, 12) |> x -> x / norm(x))
    P_tilde = P_r + dP
    ret_diff = norm(P_tilde * X_tilde * P_tilde - P_r * X_tilde * P_r)
    ret_bound = (2.0 * norm(P_r) + norm(dP)) * norm(dP) * norm(X_tilde)
    @assert ret_diff <= ret_bound + 1e-15

    # 3b. GPU Ozaki2CRT retraction verification at N=256
    P_gpu = similar(A_dr_gpu)
    Ozaki2CRT.crt_dgemm!(P_gpu, A_dr_gpu, X_dr_gpu; num_moduli=16)
    # Inject N_inf leakage along first column of QN (in ker(A))
    QN_gpu_v = d_gpu.QN_exact[:, 1]
    leak_mat = 1e-2 * (QN_gpu_v * QN_gpu_v')
    X_tilde_gpu = CuMatrix{Float64}(AD_dr_ref + leak_mat)
    err_leak0_gpu = norm(leak_mat) / norm(AD_dr_ref)
    # Without retraction on GPU (10 steps)
    X_gpu_noret = copy(X_tilde_gpu)
    for _ in 1:10
        schulz_step_gpu!(X_next_gpu, A_dr_gpu, X_gpu_noret, Y_gpu, R_gpu, I_gpu; num_moduli=16, min_dim=256)
        X_gpu_noret, X_next_gpu = X_next_gpu, X_gpu_noret
    end
    CUDA.synchronize()
    err_noret_gpu = norm(Array(X_gpu_noret) - AD_dr_ref) / norm(AD_dr_ref)
    @assert err_noret_gpu > 500.0 * err_leak0_gpu && err_noret_gpu > 0.2 "Expected N_inf drift/amplification on GPU without retraction"

    # With GPU two-stage retraction P * X_tilde * P via Ozaki2CRT.crt_dgemm!
    Tmp_gpu = similar(A_dr_gpu)
    X_gpu_ret = similar(A_dr_gpu)
    Ozaki2CRT.crt_dgemm!(Tmp_gpu, P_gpu, X_tilde_gpu; num_moduli=16)
    Ozaki2CRT.crt_dgemm!(X_gpu_ret, Tmp_gpu, P_gpu; num_moduli=16)
    for _ in 1:3
        schulz_step_gpu!(X_next_gpu, A_dr_gpu, X_gpu_ret, Y_gpu, R_gpu, I_gpu; num_moduli=16, min_dim=256)
        X_gpu_ret, X_next_gpu = X_next_gpu, X_gpu_ret
    end
    CUDA.synchronize()
    err_ret_gpu = norm(Array(X_gpu_ret) - AD_dr_ref) / norm(AD_dr_ref)
    @assert err_ret_gpu < 1e-11
    logline(@sprintf("  CPU Retraction (n=12, k=4): no-ret leak %.2e -> %.2e | retracted recovery rel_err=%.2e",
                     leak_noret_0, leak_noret_10, err_rec_cpu))
    logline(@sprintf("  GPU Ozaki2CRT Retraction (N=%d, k=2): no-ret rel_err=%.2e | retracted recovery rel_err=%.2e",
                     N_gpu, err_noret_gpu, err_ret_gpu))

    # -----------------------------------------------------------------------
    # 4. Explicit Separation: Finite-Step Stabilization vs Non-Terminating Cauchy
    # -----------------------------------------------------------------------
    logline("\n--- 4. Separation: Finite-Step ker(A^m) Colimit vs Non-Terminating Schulz ---")
    d_sep = make_block_drazin_matrix(10, 4, [3, 3]; skew_s=0.20, seed=777)
    A_s = d_sep.A
    AD_s = d_sep.AD_exact
    k_s = 3
    Q_N_inf = ortho_kernel_basis(A_s^k_s)
    alpha_s = 0.25
    X_s = alpha_s * (A_s^k_s)
    R0 = A_s * AD_s - A_s * X_s
    @assert opnorm(R0) < 1.0 && opnorm(R0) > 0.1

    for m in 0:5
        ker_m = ortho_kernel_basis(A_s^(k_s + m))
        ker_stabilized_err = subspace_proj_diff(ker_m, Q_N_inf)
        @assert ker_stabilized_err < 1e-11

        res_exact = A_s * (AD_s - X_s)
        res_pow = R0^(2^m)
        @assert norm(res_exact - res_pow) < 1e-12
        # For m = 0..4, iterate has strictly non-zero distance from A^D (non-terminating!)
        if m <= 4
            @assert norm(X_s - AD_s) > 1e-12 "Schulz iterate should not terminate at finite step m=$m"
        end
        logline(@sprintf("  step m=%d | ker(A^(%d+%d))==N_inf err=%.2e | ||A^D - X_m||_F=%.3e | ||R0^(2^m)||_F=%.3e",
                         m, k_s, m, ker_stabilized_err, norm(AD_s - X_s), norm(res_pow)))
        X_s = schulz_step_cpu(A_s, X_s)
    end

    logline("\nALL_DRAZIN_FITTING_LAWVERE_SCHULZ_CHECKS_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
    logline("Report written to: $REPORT_PATH")
end

run_tests()
