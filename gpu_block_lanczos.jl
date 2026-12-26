#!/usr/bin/env julia
using CUDA
using LinearAlgebra

# Allocate NxN CuArray: use rand*0 for zeros, rand for random
alloc_N(N) = CuArray{Float64}(undef, N, N) .* 0.0
alloc_rand(N) = CuArray{Float64}(undef, N, N) .* 1.0

# CPU QR helper
function cpu_qr_ortho(V::Matrix{Float64})
    F = qr(V)
    return F.Q[:, 1:size(V,2)]
end

function gpu_block_lanczos(H_gpu::CuMatrix{Float64}; b::Int=4, k_eigs::Int=8,
                           max_blocks::Int=35, tol::Float64=1e-11)
    N = size(H_gpu, 1)
    n_blk_max = min(max_blocks, fld(N, b))

    Q_all = alloc_N(N)
    T_band = zeros(Float64, n_blk_max * b, n_blk_max * b)

    # Initial block: random on GPU -> CPU QR -> back to GPU as orthogonal block
    V_init_gpu = alloc_rand(N)  # rand then scale to fill, but we need Nxb
    # Actually allocate N x b properly
    V_init_full = alloc_rand(N)  # N x N then we take first b columns
    # Better: just do the initial orthogonalization on CPU
    H_cpu = Array(H_gpu)
    H_sym = 0.5 .* (H_cpu .+ H_cpu')
    copyto!(H_gpu, H_sym)

    # Initial random block on CPU, QR, back to GPU
    V_init_cpu = randn(N, b)
    Q_init_cpu = cpu_qr_ortho(V_init_cpu)
    Q_all[:, 1:b] .= CuArray(Q_init_cpu)

    prev_eigs = fill(Inf, k_eigs)
    converged_blocks = n_blk_max

    for j in 1:n_blk_max
        idx_j = ((j - 1) * b + 1):(j * b)
        Vj = CuMatrix(view(Q_all, :, idx_j))

        W = H_gpu * Vj

        Aj_copy = Array(Vj' * W)
        Aj = 0.5 .* (Aj_copy .+ Aj_copy')
        T_band[idx_j, idx_j] .= Aj

        W .-= Vj * CuArray(Aj)

        if j > 1
            idx_prev = ((j - 2) * b + 1):((j - 1) * b)
            V_prev = view(Q_all, :, idx_prev)
            Bj_prev = T_band[idx_j, idx_prev]
            W .-= V_prev * CuArray(Bj_prev')
        end

        Q_prev_all = view(Q_all, :, 1:(j * b))
        for _ in 1:2
            overlaps = Q_prev_all' * W
            W .-= Q_prev_all * overlaps
        end

        dim_cur = j * b
        if dim_cur >= k_eigs + 2 * b
            T_sub = Symmetric(T_band[1:dim_cur, 1:dim_cur])
            ritz_vals = Array(eigvals(T_sub))[1:k_eigs]
            max_diff = maximum(abs.(ritz_vals .- prev_eigs))
            if max_diff < tol
                converged_blocks = j
                break
            end
            prev_eigs .= ritz_vals
        end

        if j < n_blk_max
            W_cpu = Array(W)
            V_next_cpu = cpu_qr_ortho(W_cpu)
            Bj = Array(transpose(V_next_cpu) * W_cpu)
            if minimum(abs.(diag(Bj))) < 1e-13
                converged_blocks = j
                break
            end
            idx_next = (j * b + 1):((j + 1) * b)
            Q_all[:, idx_next] .= CuArray(V_next_cpu)
            T_band[idx_next, idx_j] .= Bj
            T_band[idx_j, idx_next] .= Bj'
        end
    end

    dim_final = converged_blocks * b
    T_sub = Symmetric(T_band[1:dim_final, 1:dim_final])
    evals = Array(eigvals(T_sub))[1:k_eigs]

    # Build eigenvectors
    T_cpu = Array(T_band[1:dim_final, 1:dim_final])
    F_final = eigen!(Symmetric(T_cpu))
    ritz_vecs_cpu = F_final.vectors[:, 1:k_eigs]
    q_sub = Array(view(Q_all, :, 1:dim_final))
    evecs_gpu = CuArray(q_sub * ritz_vecs_cpu)

    return evals, evecs_gpu, converged_blocks
end

if abspath(PROGRAM_FILE) == @__FILE__
    N = 128
    println("Testing block Lanczos (N=$N, b=4)...")
    H_cpu_orig = zeros(Float64, N, N)
    for i in 1:N
        H_cpu_orig[i,i] = Float64(i-1) * 1.0
        if i < N
            H_cpu_orig[i,i+1] = 0.1
            H_cpu_orig[i+1,i] = 0.1
        end
    end
    H_cpu = 0.5 .* (H_cpu_orig .+ H_cpu_orig')

    H_gpu = alloc_N(N)
    copyto!(H_gpu, H_cpu)

    CUDA.synchronize()
    t0 = time()
    evals, evecs, n_blks = gpu_block_lanczos(H_gpu; b=4, k_eigs=6, max_blocks=35, tol=1e-11)
    CUDA.synchronize()
    dt = time() - t0

    evals_ref = eigvals(Symmetric(H_cpu))[1:6]
    max_err_keV = maximum(abs.(evals .- evals_ref)) * 1000.0

    println("Converged in $n_blks blocks ($(round(dt, digits=3)) s):")
    for i in 1:6
        println("  State $i: BL=$(round(evals[i]*1000, digits=4)) keV | LAPACK=$(round(evals_ref[i]*1000, digits=4)) keV")
    end
    println("Max error vs. Float64 LAPACK: $(round(max_err_keV, sigdigits=3)) keV")
end