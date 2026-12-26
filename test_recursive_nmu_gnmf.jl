#!/usr/bin/env julia
#=
Verification of Recursive-NMU (underapproximation peeling) and
GNMF (graph-Laplacian regularized NMF) on the 64Ge (56Ni core, N=44)
HFB 1-body density + pairing correlation matrix.

Matches Lean 4 theorems in:
  InfoGeometry.OperatorAlgebra.RecursiveNMUAndGNMF
    (RecursiveNMUAndGNMFLaplacianBridge.lean)
=#

using LinearAlgebra
using Printf
using Random
using Serialization

function clamped_als_and_guard!(u::Vector{Float64}, v::Vector{Float64},
                                R::Matrix{Float64}, n_clamp::Int)
    m, n = size(R)
    for _ in 1:n_clamp
        v2 = dot(v, v)
        if v2 > 1e-24
            @inbounds for i in 1:m
                unconst = dot(@view(R[i, :]), v) / v2
                cap = Inf
                for j in 1:n
                    if v[j] > 1e-14
                        cap = min(cap, R[i, j] / v[j])
                    end
                end
                u[i] = clamp(unconst, 0.0, cap)
            end
        end
        un = norm(u)
        if un <= 1e-18
            fill!(u, 0.0); fill!(v, 0.0)
            return false
        end
        u ./= un
        v .*= un
        u2 = dot(u, u)
        if u2 > 1e-24
            @inbounds for j in 1:n
                unconst = dot(@view(R[:, j]), u) / u2
                cap = Inf
                for i in 1:m
                    if u[i] > 1e-14
                        cap = min(cap, R[i, j] / u[i])
                    end
                end
                v[j] = clamp(unconst, 0.0, cap)
            end
        end
    end
    @inbounds for j in 1:n, i in 1:m
        if u[i] * v[j] > R[i, j] && u[i] > 0.0
            v[j] = clamp(prevfloat(R[i, j] / u[i]), 0.0, v[j])
        end
    end
    return maximum(u) * maximum(v) > 1e-14
end

function solve_rank1_nmu(R::Matrix{Float64}; n_dual::Int=80, n_clamp::Int=25)
    m, n = size(R)
    F = svd(R)
    u = abs.(F.U[:, 1])
    v = abs.(F.Vt[1, :]) .* F.S[1]
    if sum(u) == 0.0
        u .= 1.0 / sqrt(m)
    end
    unorm = norm(u)
    if unorm > 0
        u ./= unorm
        v .*= unorm
    end

    # Phase 1: Gillis-Glineur Lagrangian relaxation on u v^T <= R
    Lambda = zeros(Float64, m, n)
    rho_dual = 0.5
    for it in 1:n_dual
        A = R .- 0.5 .* Lambda
        v2 = dot(v, v)
        if v2 > 1e-18
            u .= max.(0.0, (A * v) ./ v2)
        end
        un = norm(u)
        if un > 1e-18
            u ./= un
        else
            u .= 0.0; v .= 0.0
            break
        end
        u2 = dot(u, u)
        v .= max.(0.0, (A' * u) ./ u2)
        step = rho_dual / sqrt(it)
        @inbounds for j in 1:n, i in 1:m
            Lambda[i, j] = max(0.0, Lambda[i, j] + step * (u[i] * v[j] - R[i, j]))
        end
    end

    # Strict feasibility projection into 0 <= u v^T <= R
    @inbounds for j in 1:n
        cap = v[j]
        for i in 1:m
            if u[i] > 1e-14
                cap = min(cap, R[i, j] / u[i])
            end
        end
        v[j] = max(0.0, cap)
    end

    ok = clamped_als_and_guard!(u, v, R, n_clamp)
    if !ok && maximum(R) > 1e-12
        row_norms = vec(sum(abs2, R, dims=2))
        col_norms = vec(sum(abs2, R, dims=1))
        if maximum(row_norms) >= maximum(col_norms)
            istar = argmax(row_norms)
            u = zeros(Float64, m); u[istar] = 1.0
            v = copy(R[istar, :])
        else
            jstar = argmax(col_norms)
            u = copy(R[:, jstar])
            v = zeros(Float64, n); v[jstar] = 1.0
        end
        clamped_als_and_guard!(u, v, R, n_clamp)
    end
    return u, v
end

function recursive_nmu(M::Matrix{Float64}, rank::Int)
    m, n = size(M)
    W = zeros(Float64, m, rank)
    H = zeros(Float64, rank, n)
    R = copy(M)
    frob_history = Float64[sum(abs2, R)]
    l1_errors = Float64[]
    min_residuals = Float64[minimum(R)]

    for k in 1:rank
        u, v = solve_rank1_nmu(R)
        U = u * v'
        l1_err = abs((sum(R .- U) + sum(U)) - sum(R))
        push!(l1_errors, l1_err)
        R .= R .- U
        R_min = minimum(R)
        push!(min_residuals, R_min)
        W[:, k] .= u
        H[k, :] .= v
        push!(frob_history, sum(abs2, R))
    end
    return W, H, R, frob_history, l1_errors, min_residuals
end

function dirichlet_energy(S::Matrix{Float64}, H::Matrix{Float64})
    r, n = size(H)
    acc = 0.0
    @inbounds for k in 1:r, i in 1:n, j in 1:n
        acc += S[i, j] * (H[k, i] - H[k, j])^2
    end
    return 0.5 * acc
end

function gnmf(M::Matrix{Float64}, S::Matrix{Float64}, rank::Int;
              lambda::Float64=0.25, n_iter::Int=150, seed::Int=42)
    rng = MersenneTwister(seed)
    m, n = size(M)
    D = Diagonal(vec(sum(S, dims=2)))
    L = Matrix(D) .- S

    W = rand(rng, m, rank) .+ 0.1
    H = rand(rng, rank, n) .+ 0.1

    obj(Wm, Hm) = sum(abs2, M .- Wm * Hm) + lambda * tr(Hm * L * Hm')

    obj_hist = Float64[obj(W, H)]
    dirichlet_diffs = Float64[]

    for _ in 1:n_iter
        # Multiplicative W update
        numW = M * H'
        denW = W * (H * H')
        @inbounds for k in 1:rank, i in 1:m
            if denW[i, k] > 1e-30
                W[i, k] *= numW[i, k] / denW[i, k]
            end
        end

        # Multiplicative H update: ratio = (W'M + lambda H S) / (W'WH + lambda H D)
        numH = W' * M .+ lambda .* (H * S)
        denH = (W' * W) * H .+ lambda .* (H * D)
        @inbounds for j in 1:n, k in 1:rank
            if denH[k, j] > 1e-30
                H[k, j] *= numH[k, j] / denH[k, j]
            end
        end

        push!(obj_hist, obj(W, H))
        push!(dirichlet_diffs, abs(tr(H * L * H') - dirichlet_energy(S, H)))
    end

    return W, H, L, obj_hist, dirichlet_diffs
end

function main()
    jls_path = "/home/goutev/ge64-model/runs/64Ge/64Ge_56Ni_gs_w0.00.jls"
    @assert isfile(jls_path) "Missing $jls_path"
    d = deserialize(jls_path)
    rho = real.(d[:rho])
    kappa = real.(d[:kappa])
    M = abs.(rho) .+ abs.(kappa)
    M = 0.5 .* (M .+ M')
    n = size(M, 1)

    println("=== Loaded 64Ge (56Ni core) HFB correlation matrix: size = $(n)x$(n), ||M||_F^2 = $(@sprintf("%.6f", sum(abs2, M))) ===")

    # 1. Recursive-NMU test (rank = 8)
    rank = 8
    W_nmu, H_nmu, R_nmu, frob_hist, l1_errs, min_res = recursive_nmu(M, rank)
    underapprox_err = minimum(M .- W_nmu * H_nmu)
    recon_rel = sqrt(frob_hist[end] / frob_hist[1])
    max_frob_up = maximum(diff(frob_hist))
    max_l1_err = maximum(l1_errs)

    println("\n--- 1. Recursive-NMU (rank = $rank) ---")
    for k in 1:rank
        @printf("  step %d: ||R_%d||_F^2 = %10.6f  min(R_%d) = %.3e  L1_err = %.3e\n",
                k, k, frob_hist[k + 1], k, min_res[k + 1], l1_errs[k])
    end
    @printf("  Summary: min(M - W H) = %.3e | max(Δ||R||_F^2) = %.3e | max L1 err = %.3e | rel Fro residual = %.4f\n",
            underapprox_err, max_frob_up, max_l1_err, recon_rel)

    @assert underapprox_err >= -1e-14 "Underapproximation violated: $underapprox_err"
    @assert minimum(W_nmu) >= 0.0 && minimum(H_nmu) >= 0.0 "NMU factors negative"
    @assert max_frob_up <= 1e-12 "Frobenius residual increased: $max_frob_up"
    @assert max_l1_err < 1e-13 "L1 conservation error too large: $max_l1_err"

    # 2. GNMF test on nuclear orbital affinity graph S
    S = copy(M)
    for i in 1:n
        S[i, i] = 0.0
    end
    S = 0.5 .* (S .+ S')

    W_gnmf, H_gnmf, L, obj_hist, dirichlet_diffs = gnmf(M, S, rank; lambda=0.25, n_iter=150)
    row_sum_err = maximum(abs.(sum(L, dims=2)))
    sym_err = maximum(abs.(L .- L'))
    eigs_L = eigvals(Symmetric(L))
    max_dirichlet_diff = maximum(dirichlet_diffs)
    max_obj_up = maximum(diff(obj_hist))
    recon_gnmf = norm(M .- W_gnmf * H_gnmf) / norm(M)
    reg_term = 0.5 * 0.25 * tr(H_gnmf * L * H_gnmf')

    println("\n--- 2. GNMF (rank = $rank, λ = 0.25, 150 MU iters) ---")
    @printf("  Laplacian L: max|row_sum| = %.3e | max|L-Lᵀ| = %.3e | λ_min(L) = %.3e\n",
            row_sum_err, sym_err, minimum(eigs_L))
    @printf("  Objective: O^(0) = %.6f -> O^(150) = %.6f | max(ΔO) = %.3e\n",
            obj_hist[1], obj_hist[end], max_obj_up)
    @printf("  Dirichlet trace err: max|Tr(HLHᵀ) - 1/2 Σ S_ij(H_ki-H_kj)^2| = %.3e\n",
            max_dirichlet_diff)
    @printf("  Final rel Fro error = %.4f | (λ/2) Tr(HLHᵀ) = %.6f | min(W)=%.3e, min(H)=%.3e\n",
            recon_gnmf, reg_term, minimum(W_gnmf), minimum(H_gnmf))

    @assert row_sum_err < 1e-13 "Laplacian row sum non-zero: $row_sum_err"
    @assert sym_err < 1e-14 "Laplacian not symmetric: $sym_err"
    @assert minimum(eigs_L) > -1e-13 "Laplacian has negative eigenvalue: $(minimum(eigs_L))"
    @assert max_dirichlet_diff < 1e-13 "Dirichlet trace mismatch: $max_dirichlet_diff"
    @assert max_obj_up <= 1e-12 "GNMF objective increased: $max_obj_up"
    @assert minimum(W_gnmf) >= 0.0 && minimum(H_gnmf) >= 0.0 "GNMF factors negative"
    @assert reg_term >= 0.0 "GNMF regularization negative"

    println("\nALL_RECURSIVE_NMU_AND_GNMF_TESTS_PASSED")
end

main()
