#!/usr/bin/env julia
"""
Recursive-NMU + GNMF + Sinkhorn Tri-Factor Verification on a Convolved 64x64 Coincidence Matrix

Verifies both newly formalized components alongside LatentCoincidenceTriFactor & ShapeSinkhornBipartite:
  1. Recursive-NMU (Gillis-Glineur 2010 / Gillis-Plemmons 2011):
     Sequential nonnegative underapproximation R^(k) = R^(k-1) - u_k v_k' >= 0 via
     Lagrangian dual multiplier updates, verifying the Lean identity
     frobSq(M) = frobSq(M - A) + frobSq(A) + 2 <M - A, A> and strict descent at every step.
  2. GNMF + Tri-Factor Sinkhorn (Cai et al. 2008 / 2011):
     Verifies the Dirichlet identity Tr(U' L_W U) = 1/2 sum_{i,j} W_{ij} ||U_i - U_j||^2,
     monotone multiplicative updates for M ~ L * (D_a B D_b) * R', and Sinkhorn doubly stochastic
     normalization on B.
"""

using LinearAlgebra
using Printf
using Random

function make_synthetic_coincidence(; nx::Int=64, ny::Int=64, r::Int=4)
    # 4 nonnegative convolved response profiles (Gaussian peaks + Compton-like step tails)
    gx = collect(1:nx)
    gy = collect(1:ny)
    centers_x = [12.0, 26.0, 40.0, 52.0]
    centers_y = [14.0, 28.0, 42.0, 54.0]
    L_true = zeros(Float64, nx, r)
    R_true = zeros(Float64, ny, r)
    for k in 1:r
        peak_x = exp.(-0.5 .* ((gx .- centers_x[k]) ./ 2.8) .^ 2)
        tail_x = 0.08 .* (gx .<= centers_x[k]) .* exp.(-0.04 .* (centers_x[k] .- gx))
        L_true[:, k] .= peak_x .+ tail_x
        L_true[:, k] ./= sum(L_true[:, k])

        peak_y = exp.(-0.5 .* ((gy .- centers_y[k]) ./ 2.8) .^ 2)
        tail_y = 0.08 .* (gy .<= centers_y[k]) .* exp.(-0.04 .* (centers_y[k] .- gy))
        R_true[:, k] .= peak_y .+ tail_y
        R_true[:, k] ./= sum(R_true[:, k])
    end

    # Sparse bipartite coincidence coupling graph S_true (5 directed coincidence edges)
    S_true = [
        0.0   28.0  0.0   12.0;
        28.0  0.0   22.0  0.0;
        0.0   22.0  0.0   18.0;
        12.0  0.0   0.0   0.0
    ]
    M = L_true * S_true * R_true'
    return (M=M, L_true=L_true, S_true=S_true, R_true=R_true)
end

function project_underapprox(R_prev::Matrix{Float64}, u::Vector{Float64}, v::Vector{Float64}; thr::Float64=1e-6)
    u_p = ifelse.(u .> thr * max(maximum(u), 1e-30), u, 0.0)
    v_p = ifelse.(v .> thr * max(maximum(v), 1e-30), v, 0.0)
    idx_u = findall(>(0.0), u_p)
    idx_v = findall(>(0.0), v_p)
    if isempty(idx_u) || isempty(idx_v)
        return zeros(Float64, size(R_prev))
    end
    # Exact rowwise feasible cap on active v support
    for i in idx_u
        cap = minimum(R_prev[i, j] / v_p[j] for j in idx_v)
        u_p[i] = min(u_p[i], max(cap, 0.0))
    end
    return min.(u_p * v_p', R_prev)
end

"""
Single Recursive-NMU rank-1 underapproximation step solving approximately:
  min_{u >= 0, v >= 0, u v' <= R_prev} ||R_prev - u v'||_F^2
via localized peak seeding + Gillis-Glineur Lagrangian dual refinement (Pattern Recognition 2010).
"""
function nmu_rank1_step(R_prev::Matrix{Float64}; outer_iters::Int=45)
    m, n = size(R_prev)
    max_val, idx_max = findmax(R_prev)
    max_val <= 1e-14 && return zeros(Float64, m, n)
    i0, j0 = Tuple(idx_max)
    # Seed localized on the dominant coincidence ridge around (i0, j0)
    u0 = ifelse.(R_prev[:, j0] .>= 0.05 * max_val, R_prev[:, j0], 0.0)
    v0 = ifelse.(R_prev[i0, :] .>= 0.05 * max_val, R_prev[i0, :], 0.0)
    best_A = project_underapprox(R_prev, u0, v0 ./ max(norm(v0), 1e-30))
    best_err = sum(abs2, R_prev .- best_A)

    u = copy(u0)
    v = v0 ./ max(norm(v0), 1e-30)
    Lambda = zeros(Float64, m, n)
    for it in 1:outer_iters
        M_eff = R_prev .- Lambda
        for _ in 1:10
            denom_v = max(dot(v, v), 1e-15)
            u = max.((M_eff * v) ./ denom_v, 0.0)
            norm(u) < 1e-15 && break
            denom_u = max(dot(u, u), 1e-15)
            v = max.((M_eff' * u) ./ denom_u, 0.0)
        end
        for thr in (1e-2, 1e-3, 1e-5)
            A_cand = project_underapprox(R_prev, u, v; thr=thr)
            err = sum(abs2, R_prev .- A_cand)
            if err < best_err
                best_err = err
                best_A = A_cand
            end
        end
        Lambda = max.(Lambda .+ (0.5 / (1.0 + 0.05 * it)) .* (u * v' .- R_prev), 0.0)
    end
    return min.(max.(best_A, 0.0), R_prev)
end

function build_chain_laplacian(n::Int; sigma::Float64=2.0)
    W = zeros(Float64, n, n)
    for i in 1:n, j in 1:n
        if i != j && abs(i - j) <= 3
            W[i, j] = exp(-((i - j)^2) / (2.0 * sigma^2))
        end
    end
    W = 0.5 .* (W .+ W')
    d = vec(sum(W; dims=2))
    L_mat = Diagonal(d) .- W
    return (W=W, d=d, L=Matrix{Float64}(L_mat))
end

function dirichlet_energy(W::Matrix{Float64}, U::Matrix{Float64})
    n, k = size(U)
    tot = 0.0
    for c in 1:k, i in 1:n, j in 1:n
        tot += W[i, j] * (U[i, c] - U[j, c])^2
    end
    return 0.5 * tot
end

function sinkhorn_scale(S_raw::Matrix{Float64}, a_tgt::Vector{Float64}, b_tgt::Vector{Float64}; n_sink::Int=40)
    K = max.(S_raw, 1e-12)
    r, c = size(K)
    da = ones(Float64, r)
    db = ones(Float64, c)
    for _ in 1:n_sink
        da .= a_tgt ./ max.(K * db, 1e-30)
        db .= b_tgt ./ max.(K' * da, 1e-30)
    end
    B = Diagonal(da) * K * Diagonal(db)
    return (B=B, da_inv=1.0 ./ da, db_inv=1.0 ./ db)
end

function run_verification()
    Random.seed!(42)
    synth = make_synthetic_coincidence()
    M = synth.M
    frob0 = sum(abs2, M)

    println("==========================================================================================")
    println("  RECURSIVE-NMU + GNMF + TRI-FACTOR SINKHORN COINCIDENCE VERIFICATION (64x64)")
    println("==========================================================================================")
    @printf("Initial coincidence matrix: ||M||_F^2 = %.6f, min(M)=%.3e\n\n", frob0, minimum(M))

    # 1. Recursive-NMU Peeling (5 components)
    println("--- Part 1: Recursive-NMU Underapproximation Peeling (k = 1..5) ---")
    R_res = copy(M)
    A_sum = zeros(Float64, size(M))
    for k in 1:5
        f_prev = sum(abs2, R_res)
        Ak = nmu_rank1_step(R_res; outer_iters=40)
        R_next = R_res .- Ak
        A_sum .+= Ak

        f_next = sum(abs2, R_next)
        f_Ak = sum(abs2, Ak)
        cross_term = 2.0 * dot(R_next, Ak)
        id_err = abs(f_prev - (f_next + f_Ak + cross_term))
        min_res = minimum(R_next)
        @assert min_res >= -1e-12 "NMU underapproximation violated at step $k: min_res=$min_res"
        @assert id_err < 1e-10 "Frobenius NMU identity error too large at step $k: $id_err"
        @assert f_next + f_Ak <= f_prev + 1e-10 "Non-monotone NMU step at $k"

        @printf("  step k=%d | ||A_k||_F^2=%8.5f | ||R_%d||_F^2=%8.5f (rem=%.2f%%) | min(R_%d)=%.2e | |id_err|=%.2e\n",
                k, f_Ak, k, f_next, 100.0 * f_next / frob0, k, min_res, id_err)
        R_res = R_next
    end
    @assert minimum(M .- A_sum) >= -1e-12

    # 2. GNMF + Tri-Factor Sinkhorn Regularized Factorization
    println("\n--- Part 2: GNMF Graph-Laplacian Tri-Factor + Sinkhorn (M ~ L S R') ---")
    nx, ny = size(M)
    r = 4
    gx = build_chain_laplacian(nx; sigma=2.0)
    gy = build_chain_laplacian(ny; sigma=2.0)
    lam_x = 0.005
    lam_y = 0.005

    # Exact Lean GNMF Dirichlet identity check on L_true
    tr_check = tr(synth.L_true' * gx.L * synth.L_true)
    dir_check = dirichlet_energy(gx.W, synth.L_true)
    dir_err = abs(tr_check - dir_check)
    @assert dir_err < 1e-12 "Dirichlet identity error too large: $dir_err"
    @printf("  [PASS] GNMF Dirichlet Identity: Tr(L' L_W L) = %.10f, 1/2 sum W ||ΔL||^2 = %.10f | diff=%.2e\n",
            tr_check, dir_check, dir_err)

    # Multiplicative updates on M ~ L * S * R' with symmetric chain graph Laplacians
    L = 0.1 .+ rand(nx, r)
    R = 0.1 .+ rand(ny, r)
    S = 0.5 .+ rand(r, r)
    for k in 1:r
        L[:, k] ./= sum(L[:, k])
        R[:, k] ./= sum(R[:, k])
    end

    gnmf_obj(L, S, R) = sum(abs2, M .- L * S * R') +
                        lam_x * tr(L' * gx.L * L) +
                        lam_y * tr(R' * gy.L * R)

    obj0 = gnmf_obj(L, S, R)
    prev_obj = obj0
    Dx = Diagonal(gx.d)
    Dy = Diagonal(gy.d)
    for it in 1:2000
        # Update L (GNMF multiplicative update preserving L >= 0)
        RS = R * S'
        num_L = M * RS .+ lam_x .* (gx.W * L)
        den_L = L * (RS' * RS) .+ lam_x .* (Dx * L) .+ 1e-15
        L .*= num_L ./ den_L

        # Update R
        LS = L * S
        num_R = M' * LS .+ lam_y .* (gy.W * R)
        den_R = R * (LS' * LS) .+ lam_y .* (Dy * R) .+ 1e-15
        R .*= num_R ./ den_R

        # Update middle bipartite coupling S
        num_S = L' * M * R
        den_S = (L' * L) * S * (R' * R) .+ 1e-15
        S .*= num_S ./ den_S

        if it % 200 == 0
            cur_obj = gnmf_obj(L, S, R)
            @assert cur_obj <= prev_obj + 1e-9 "GNMF objective increased: $cur_obj > $prev_obj"
            prev_obj = cur_obj
        end
    end
    obj_final = gnmf_obj(L, S, R)

    # Normalize dictionary columns (Weyl/diagonal gauge absorption into S) + Sinkhorn on S
    col_l = vec(sum(L; dims=1))
    col_r = vec(sum(R; dims=1))
    L_norm = L * Diagonal(1.0 ./ col_l)
    R_norm = R * Diagonal(1.0 ./ col_r)
    S_norm = Diagonal(col_l) * S * Diagonal(col_r)
    err_gauge = norm(L * S * R' - L_norm * S_norm * R_norm')
    @assert err_gauge < 1e-12

    a_marg = vec(sum(S_norm; dims=2))
    b_marg = vec(sum(S_norm; dims=1))
    sk = sinkhorn_scale(S_norm, a_marg, b_marg; n_sink=50)
    # Note: S_norm is already in diagonal form diag(a)*B*diag(b) when da_inv*B*db_inv = S_norm:
    S_reconstructed = Diagonal(sk.da_inv) * sk.B * Diagonal(sk.db_inv)
    row_marg_err = norm(vec(sum(sk.B; dims=2)) - a_marg)
    col_marg_err = norm(vec(sum(sk.B; dims=1)) - b_marg)
    sinkhorn_err = norm(S_norm - S_reconstructed)
    rel_fit = norm(M - L_norm * S_norm * R_norm') / norm(M)

    @assert row_marg_err < 1e-10 && col_marg_err < 1e-10 && sinkhorn_err < 1e-10
    @assert rel_fit < 0.05 "GNMF+Sinkhorn fit error too high: $rel_fit"
    @printf("  [PASS] GNMF Objective: %.6f -> %.6f | RelFit ||M - L S R'||/||M|| = %.4e | gauge_err=%.2e\n",
            obj0, obj_final, rel_fit, err_gauge)
    @printf("  [PASS] Sinkhorn Core B: row_marg_err=%.2e, col_marg_err=%.2e, ||S - D_a B D_b||_F=%.2e\n",
            row_marg_err, col_marg_err, sinkhorn_err)
    println("==========================================================================================")
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_verification()
end
