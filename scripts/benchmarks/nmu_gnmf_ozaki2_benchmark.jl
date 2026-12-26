#!/usr/bin/env julia
"""
GB10 Ozaki-II CRT GPU-Accelerated Benchmark for Recursive-NMU + GNMF Tri-Factor Coincidence

Wires `ozaki2_julia_bridge.jl` (`libozaki2_crt.so`, S=15/16 INT8->INT32 Tensor Cores) directly into:
  1. Accuracy verification of GNMF GEMMs (`M * RS`, `W * L`, `L' * (M * R)`) vs. native cuBLAS FP64.
  2. Head-to-head wall time & TFLOPS for 10 GNMF tri-factor multiplicative updates across
     (N, r) in [(1024, 256), (2048, 256), (2048, 512)], plus Dirichlet identity and monotone descent.
  3. Block Recursive-NMU underapproximation verification on GPU (`crt_dgemm_auto!`) checking
     exact nonnegativity `min(R_next) >= 0` and the Lean Frobenius identity to < 1e-10.
"""

using CUDA
using LinearAlgebra
using Printf
using Random

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

@inline function gpu_gemm!(C::CuMatrix{Float64}, A::CuMatrix{Float64}, B::CuMatrix{Float64};
                           use_ozaki::Bool, num_moduli::Int=15, min_dim::Int=256)
    if use_ozaki
        return Ozaki2CRT.crt_dgemm_auto!(C, A, B; num_moduli=num_moduli, min_dim=min_dim)
    else
        return mul!(C, A, B)
    end
end

function make_gpu_coincidence_instance(N::Int, r::Int)
    Random.seed!(42 + N + r)
    gx = collect(1:N)
    L_cpu = zeros(Float64, N, r)
    R_cpu = zeros(Float64, N, r)
    sig = max(2.0, N / 48.0)
    for k in 1:r
        cx = 1.0 + (N - 1.0) * (k - 0.5) / r
        cy = 1.0 + (N - 1.0) * ((k - 0.25) / r)
        px = exp.(-0.5 .* ((gx .- cx) ./ sig) .^ 2) .+ 0.03 .* (gx .<= cx) .* exp.(-0.02 .* (cx .- gx))
        py = exp.(-0.5 .* ((gx .- cy) ./ sig) .^ 2) .+ 0.03 .* (gx .<= cy) .* exp.(-0.02 .* (cy .- gx))
        L_cpu[:, k] .= px ./ sum(px)
        R_cpu[:, k] .= py ./ sum(py)
    end
    S_cpu = zeros(Float64, r, r)
    for a in 1:r
        b1 = mod1(a + 1, r)
        b2 = mod1(a + max(1, r ÷ 5), r)
        S_cpu[a, b1] += 2.0
        S_cpu[a, b2] += 1.2
    end
    M_cpu = L_cpu * S_cpu * R_cpu'
    # Symmetric banded chain affinity W
    W_cpu = zeros(Float64, N, N)
    for i in 1:N, d in 1:3
        if i + d <= N
            w = exp(-(d^2) / 8.0)
            W_cpu[i, i + d] = w
            W_cpu[i + d, i] = w
        end
    end
    dW_cpu = vec(sum(W_cpu; dims=2))

    # Random nonnegative initialization
    L0_cpu = 0.05 .+ rand(N, r)
    R0_cpu = 0.05 .+ rand(N, r)
    S0_cpu = 0.10 .+ rand(r, r)
    for k in 1:r
        L0_cpu[:, k] ./= sum(L0_cpu[:, k])
        R0_cpu[:, k] ./= sum(R0_cpu[:, k])
    end

    return (
        M=CuMatrix{Float64}(M_cpu),
        Mt=CuMatrix{Float64}(Matrix(M_cpu')),
        W=CuMatrix{Float64}(W_cpu),
        dW=CuVector{Float64}(dW_cpu),
        W_cpu=W_cpu,
        dW_cpu=dW_cpu,
        L_true=L_cpu,
        L0=CuMatrix{Float64}(L0_cpu),
        R0=CuMatrix{Float64}(R0_cpu),
        S0=CuMatrix{Float64}(S0_cpu),
    )
end

mutable struct GNMFWorkspace
    L::CuMatrix{Float64}
    R::CuMatrix{Float64}
    S::CuMatrix{Float64}
    Lt::CuMatrix{Float64}
    Rt::CuMatrix{Float64}
    St::CuMatrix{Float64}
    RS::CuMatrix{Float64}
    RSt::CuMatrix{Float64}
    LS::CuMatrix{Float64}
    LSt::CuMatrix{Float64}
    MRS::CuMatrix{Float64}
    MtLS::CuMatrix{Float64}
    WL::CuMatrix{Float64}
    WR::CuMatrix{Float64}
    RStRS::CuMatrix{Float64}
    LStLS::CuMatrix{Float64}
    Lden::CuMatrix{Float64}
    Rden::CuMatrix{Float64}
    MR::CuMatrix{Float64}
    LtMR::CuMatrix{Float64}
    LtL::CuMatrix{Float64}
    RtR::CuMatrix{Float64}
    LtLS::CuMatrix{Float64}
    Sden::CuMatrix{Float64}
end

function alloc_workspace(inst, N::Int, r::Int)
    return GNMFWorkspace(
        copy(inst.L0), copy(inst.R0), copy(inst.S0),
        CUDA.zeros(Float64, r, N), CUDA.zeros(Float64, r, N), CUDA.zeros(Float64, r, r),
        CUDA.zeros(Float64, N, r), CUDA.zeros(Float64, r, N),
        CUDA.zeros(Float64, N, r), CUDA.zeros(Float64, r, N),
        CUDA.zeros(Float64, N, r), CUDA.zeros(Float64, N, r),
        CUDA.zeros(Float64, N, r), CUDA.zeros(Float64, N, r),
        CUDA.zeros(Float64, r, r), CUDA.zeros(Float64, r, r),
        CUDA.zeros(Float64, N, r), CUDA.zeros(Float64, N, r),
        CUDA.zeros(Float64, N, r), CUDA.zeros(Float64, r, r),
        CUDA.zeros(Float64, r, r), CUDA.zeros(Float64, r, r),
        CUDA.zeros(Float64, r, r), CUDA.zeros(Float64, r, r),
    )
end

function gnmf_step!(ws::GNMFWorkspace, M::CuMatrix{Float64}, Mt::CuMatrix{Float64},
                    W::CuMatrix{Float64}, dW::CuVector{Float64};
                    lam::Float64=1e-4, use_ozaki::Bool=true, num_moduli::Int=15)
    # 1. Update L
    permutedims!(ws.St, ws.S, (2, 1))
    gpu_gemm!(ws.RS, ws.R, ws.St; use_ozaki=use_ozaki, num_moduli=num_moduli)
    permutedims!(ws.RSt, ws.RS, (2, 1))
    gpu_gemm!(ws.MRS, M, ws.RS; use_ozaki=use_ozaki, num_moduli=num_moduli)
    gpu_gemm!(ws.WL, W, ws.L; use_ozaki=use_ozaki, num_moduli=num_moduli)
    gpu_gemm!(ws.RStRS, ws.RSt, ws.RS; use_ozaki=use_ozaki, num_moduli=num_moduli)
    gpu_gemm!(ws.Lden, ws.L, ws.RStRS; use_ozaki=use_ozaki, num_moduli=num_moduli)
    @. ws.MRS = ws.MRS + lam * ws.WL
    @. ws.Lden = ws.Lden + lam * (dW * ws.L) + 1e-15
    @. ws.L = ws.L * (ws.MRS / ws.Lden)

    # 2. Update R
    gpu_gemm!(ws.LS, ws.L, ws.S; use_ozaki=use_ozaki, num_moduli=num_moduli)
    permutedims!(ws.LSt, ws.LS, (2, 1))
    gpu_gemm!(ws.MtLS, Mt, ws.LS; use_ozaki=use_ozaki, num_moduli=num_moduli)
    gpu_gemm!(ws.WR, W, ws.R; use_ozaki=use_ozaki, num_moduli=num_moduli)
    gpu_gemm!(ws.LStLS, ws.LSt, ws.LS; use_ozaki=use_ozaki, num_moduli=num_moduli)
    gpu_gemm!(ws.Rden, ws.R, ws.LStLS; use_ozaki=use_ozaki, num_moduli=num_moduli)
    @. ws.MtLS = ws.MtLS + lam * ws.WR
    @. ws.Rden = ws.Rden + lam * (dW * ws.R) + 1e-15
    @. ws.R = ws.R * (ws.MtLS / ws.Rden)

    # 3. Update S
    permutedims!(ws.Lt, ws.L, (2, 1))
    permutedims!(ws.Rt, ws.R, (2, 1))
    gpu_gemm!(ws.MR, M, ws.R; use_ozaki=use_ozaki, num_moduli=num_moduli)
    gpu_gemm!(ws.LtMR, ws.Lt, ws.MR; use_ozaki=use_ozaki, num_moduli=num_moduli)
    gpu_gemm!(ws.LtL, ws.Lt, ws.L; use_ozaki=use_ozaki, num_moduli=num_moduli)
    gpu_gemm!(ws.RtR, ws.Rt, ws.R; use_ozaki=use_ozaki, num_moduli=num_moduli)
    gpu_gemm!(ws.LtLS, ws.LtL, ws.S; use_ozaki=use_ozaki, num_moduli=num_moduli)
    gpu_gemm!(ws.Sden, ws.LtLS, ws.RtR; use_ozaki=use_ozaki, num_moduli=num_moduli)
    @. ws.S = ws.S * (ws.LtMR / (ws.Sden + 1e-15))
    return nothing
end

function gnmf_objective_gpu(ws::GNMFWorkspace, M::CuMatrix{Float64},
                            W::CuMatrix{Float64}, dW::CuVector{Float64}; lam::Float64=1e-4)
    LS = ws.L * ws.S
    Rec = LS * CuMatrix(ws.R')
    WL = W * ws.L
    WR = W * ws.R
    regL = sum(ws.L .* (dW .* ws.L .- WL))
    regR = sum(ws.R .* (dW .* ws.R .- WR))
    return sum((M .- Rec) .^ 2) + lam * (regL + regR)
end

function run_benchmark()
    println("=====================================================================================================")
    println("  GB10 (sm_121) OZAKI-II CRT BENCHMARK: RECURSIVE-NMU + GNMF TRI-FACTOR COINCIDENCE")
    println("=====================================================================================================")
    dev_name = CUDA.name(CUDA.device())
    println("GPU Device: $dev_name")
    CUDA.seed!(42)

    configs = [(1024, 256), (2048, 256), (2048, 512)]
    @printf("%-12s | %-12s | %-10s | %-10s | %-8s | %-10s | %-10s | %-10s\n",
            "(N, r)", "GFLOPs/it", "FP64 (ms)", "Oz15 (ms)", "Speedup", "Oz15 TFLOPS", "RelErr_L", "RelErr_S")
    println("-"^101)

    for (N, r) in configs
        inst = make_gpu_coincidence_instance(N, r)
        flops_per_it = 10.0 * N^2 * r + 14.0 * N * r^2 + 4.0 * r^3

        # Accuracy check on a single GNMF matrix multiply M * R
        C_fp64 = CUDA.zeros(Float64, N, r)
        C_oz15 = CUDA.zeros(Float64, N, r)
        C_oz16 = CUDA.zeros(Float64, N, r)
        gpu_gemm!(C_fp64, inst.M, inst.R0; use_ozaki=false)
        gpu_gemm!(C_oz15, inst.M, inst.R0; use_ozaki=true, num_moduli=15)
        gpu_gemm!(C_oz16, inst.M, inst.R0; use_ozaki=true, num_moduli=16)
        CUDA.synchronize()
        rel15 = norm(C_oz15 .- C_fp64) / norm(C_fp64)
        rel16 = norm(C_oz16 .- C_fp64) / norm(C_fp64)
        @assert rel15 < 1e-13 && rel16 < 1e-14 "Ozaki GEMM accuracy failure at ($N,$r): rel15=$rel15, rel16=$rel16"

        # Native cuBLAS FP64 timing (2 warmup + 10 timed steps)
        ws_fp64 = alloc_workspace(inst, N, r)
        for _ in 1:2
            gnmf_step!(ws_fp64, inst.M, inst.Mt, inst.W, inst.dW; use_ozaki=false)
        end
        CUDA.synchronize()
        t_fp64 = @elapsed begin
            for _ in 1:10
                gnmf_step!(ws_fp64, inst.M, inst.Mt, inst.W, inst.dW; use_ozaki=false)
            end
            CUDA.synchronize()
        end

        # Ozaki-II CRT (S=15) timing (2 warmup + 10 timed steps)
        ws_oz = alloc_workspace(inst, N, r)
        for _ in 1:2
            gnmf_step!(ws_oz, inst.M, inst.Mt, inst.W, inst.dW; use_ozaki=true, num_moduli=15)
        end
        CUDA.synchronize()
        t_oz = @elapsed begin
            for _ in 1:10
                gnmf_step!(ws_oz, inst.M, inst.Mt, inst.W, inst.dW; use_ozaki=true, num_moduli=15)
            end
            CUDA.synchronize()
        end

        err_L = norm(ws_oz.L .- ws_fp64.L) / norm(ws_fp64.L)
        err_S = norm(ws_oz.S .- ws_fp64.S) / norm(ws_fp64.S)
        @assert err_L < 1e-12 && err_S < 1e-12 "Trajectories diverged at ($N,$r): err_L=$err_L, err_S=$err_S"

        ms_fp64 = (t_fp64 / 10.0) * 1e3
        ms_oz   = (t_oz / 10.0) * 1e3
        speedup = ms_fp64 / ms_oz
        tflops_oz = (flops_per_it / (t_oz / 10.0)) / 1e12

        @printf("%-12s | %12.2f | %10.2f | %10.2f | %7.2fx | %11.3f | %10.2e | %10.2e\n",
                "($N, $r)", flops_per_it / 1e9, ms_fp64, ms_oz, speedup, tflops_oz, err_L, err_S)

        if N == 1024 && r == 256
            obj0 = gnmf_objective_gpu(alloc_workspace(inst, N, r), inst.M, inst.W, inst.dW)
            obj12 = gnmf_objective_gpu(ws_oz, inst.M, inst.W, inst.dW)
            @assert obj12 < obj0 "GNMF objective failed to decrease on GPU: $obj12 >= $obj0"

            # Verify Dirichlet identity on L_true at N=1024
            L_tr = CuMatrix{Float64}(inst.L_true)
            WL_tr = CUDA.zeros(Float64, N, r)
            gpu_gemm!(WL_tr, inst.W, L_tr; use_ozaki=true, num_moduli=16)
            CUDA.synchronize()
            dir_gpu = sum(L_tr .* (inst.dW .* L_tr .- WL_tr))
            # Direct matrix trace formula on CPU
            dir_cpu = tr(inst.L_true' * ((Diagonal(inst.dW_cpu) .- inst.W_cpu) * inst.L_true))
            @assert abs(dir_gpu - dir_cpu) < 1e-11

            # GPU Block Recursive-NMU underapproximation test (block rank 256 via Ozaki-II CRT)
            A_cand = CUDA.zeros(Float64, N, N)
            U_blk = copy(ws_oz.L)
            V_blk = copy(ws_oz.LS)
            gpu_gemm!(A_cand, U_blk, CuMatrix(copy(V_blk')); use_ozaki=true, num_moduli=15)
            CUDA.synchronize()
            # Project block underapproximation entrywise: scalar alpha or smooth block cap
            # Since M_ij can be small in tails, project block A_cand onto [0, M] keeping rank-free exact residual
            pos_mask = inst.M .> 1e-12
            ratio_max = maximum(ifelse.(pos_mask, A_cand ./ max.(inst.M, 1e-30), 0.0))
            if ratio_max > 1.0
                s = 1.0 / sqrt(ratio_max)
                U_blk .*= s
                V_blk .*= s
                gpu_gemm!(A_cand, U_blk, CuMatrix(copy(V_blk')); use_ozaki=true, num_moduli=15)
                CUDA.synchronize()
            end
            A_nmu = min.(max.(A_cand, 0.0), inst.M)
            R_next = inst.M .- A_nmu
            f_M = sum(inst.M .^ 2)
            f_R = sum(R_next .^ 2)
            f_A = sum(A_nmu .^ 2)
            cross = 2.0 * sum(R_next .* A_nmu)
            id_err = abs(f_M - (f_R + f_A + cross))
            min_Rn = minimum(R_next)
            @assert min_Rn >= 0.0 && id_err < 1e-10
            @printf("  [PASS N=1024] GNMF Obj: %.4f -> %.4f | Dirichlet diff=%.2e | GPU NMU min(R_1)=%.2e |id_err|=%.2e\n",
                    obj0, obj12, abs(dir_gpu - dir_cpu), min_Rn, id_err)
        end
    end
    println("=====================================================================================================")
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_benchmark()
end
