# SPDX-License-Identifier: Apache-2.0
module CayleyOzakiTensorCoreGPU

using CUDA
using LinearAlgebra

if !isdefined(@__MODULE__, :Ozaki2CRT)
    include(joinpath(@__DIR__, "..", "..", "ozaki2_julia_bridge.jl"))
end
using .Ozaki2CRT

export ozaki_gemm_tc,
       newton_schulz_inv_ozaki,
       cayley_ozaki_gpu_step,
       run_cayley_ozaki_gpu_flow,
       run_gpu_resident_crt_bch4

"""
    ozaki_split_fp16(A::CuMatrix{Float64}, n_slices::Int=6)

Splits an FP64 `CuMatrix` into `n_slices` lossless `CuMatrix{Float16}` mantissa slices
plus exponents so pairwise products execute on GPU Tensor Cores (`CUBLAS.gemmEx!`).
"""
function ozaki_split_fp16(A::CuMatrix{Float64}, n_slices::Int=6)
    slices = Vector{CuMatrix{Float16}}(undef, n_slices)
    exps   = Vector{Float64}(undef, n_slices)
    R = copy(A)

    for s in 1:n_slices
        max_val = maximum(abs, R)
        if max_val == 0.0
            slices[s] = CUDA.zeros(Float16, size(A)...)
            exps[s]   = 0.0
            continue
        end
        scale = ldexp(1.0, exponent(max_val))
        S_f16 = Float16.(R ./ scale)
        slices[s] = S_f16
        exps[s]   = scale
        R .-= scale .* Float64.(S_f16)
    end
    return slices, exps
end

"""
    ozaki_gemm_tc(A::CuMatrix{Float64}, B::CuMatrix{Float64}; n_slices::Int=6)

Computes `C = A * B` in FP64 accuracy using `n_slices` FP16 Tensor Core `GEMM` calls
(`Float16 * Float16 -> Float32` accumulation on Tensor Cores, summed into `Float64`).
"""
function ozaki_gemm_tc(A::CuMatrix{Float64}, B::CuMatrix{Float64}; n_slices::Int=6)
    m, k = size(A)
    _, n = size(B)
    As, eA = ozaki_split_fp16(A, n_slices)
    Bs, eB = ozaki_split_fp16(B, n_slices)

    C_f64 = CUDA.zeros(Float64, m, n)
    tmp_f32 = CUDA.zeros(Float32, m, n)

    for r in 1:n_slices
        eA[r] == 0.0 && continue
        for s in 1:(n_slices + 1 - r)
            eB[s] == 0.0 && continue
            CUDA.CUBLAS.gemmEx!('N', 'N', 1.0f0, As[r], Bs[s], 0.0f0, tmp_f32)
            C_f64 .+= (eA[r] * eB[s]) .* Float64.(tmp_f32)
        end
    end
    return C_f64
end

"""
    newton_schulz_inv_ozaki(M::CuMatrix{Float64}, X0::CuMatrix{Float64}; ns_iters::Int=5, n_slices::Int=6)

Inverts `M = I - α Ω` via division-free quadratic Newton-Schulz iteration
`X_{k+1} = X_k * (2I - M * X_k)` using Ozaki-II Tensor Core GEMMs.
"""
function newton_schulz_inv_ozaki(
    M::CuMatrix{Float64},
    X0::CuMatrix{Float64};
    ns_iters::Int=5,
    n_slices::Int=6,
)
    n = size(M, 1)
    Id = CuMatrix{Float64}(I, n, n)
    X = copy(X0)

    for _ in 1:ns_iters
        MX = ozaki_gemm_tc(M, X; n_slices=n_slices)
        R  = 2.0 .* Id .- MX
        X  = ozaki_gemm_tc(X, R; n_slices=n_slices)
    end
    return X
end

"""
    cayley_ozaki_gpu_step(P::CuMatrix{Float64}, H::CuMatrix{Float64}, dt::Float64;
                          ns_iters::Int=5, n_slices::Int=6, mcweeny_polish::Bool=true)

Executes one Cayley Double-Bracket step `P_next = U * P * U'` on GPU Tensor Cores
via Ozaki-II FP16 splitting and Newton-Schulz inversion, with optional 1-pass McWeeny polish.
"""
function cayley_ozaki_gpu_step(
    P::CuMatrix{Float64},
    H::CuMatrix{Float64},
    dt::Float64;
    ns_iters::Int=5,
    n_slices::Int=6,
    mcweeny_polish::Bool=true,
)
    n = size(P, 1)
    Id = CuMatrix{Float64}(I, n, n)
    alpha = 0.5 * dt

    PH = ozaki_gemm_tc(P, H; n_slices=n_slices)
    HP = ozaki_gemm_tc(H, P; n_slices=n_slices)
    Omega = PH .- HP

    M_minus = Id .- alpha .* Omega
    M_plus  = Id .+ alpha .* Omega

    M_inv = newton_schulz_inv_ozaki(M_minus, M_plus; ns_iters=ns_iters, n_slices=n_slices)
    U = ozaki_gemm_tc(M_inv, M_plus; n_slices=n_slices)

    UP = ozaki_gemm_tc(U, P; n_slices=n_slices)
    P_next = ozaki_gemm_tc(UP, CuMatrix(U'); n_slices=n_slices)

    if mcweeny_polish
        P2 = ozaki_gemm_tc(P_next, P_next; n_slices=n_slices)
        P3 = ozaki_gemm_tc(P2, P_next; n_slices=n_slices)
        P_next = 3.0 .* P2 .- 2.0 .* P3
    end

    return P_next
end

"""
    run_cayley_ozaki_gpu_flow(P0_cpu::Matrix{Float64}, H_cpu::Matrix{Float64};
                              dt=0.08, n_steps=80, n_slices=6)

Benchmarks the GPU Tensor Core Cayley-Ozaki-II flow on a CPU Nambu carrier `(P0, H)`
and returns `(P_final_cpu, elapsed_s, idem_err, tr_drift, ΔE)`.
"""
function run_cayley_ozaki_gpu_flow(
    P0_cpu::Matrix{Float64},
    H_cpu::Matrix{Float64};
    dt::Float64=0.08,
    n_steps::Int=80,
    n_slices::Int=6,
)
    @assert CUDA.functional() "CUDA GPU not available"
    P_gpu = CuMatrix{Float64}(P0_cpu)
    H_gpu = CuMatrix{Float64}(H_cpu)
    tr0 = tr(P0_cpu)
    E0  = tr(P0_cpu * H_cpu)

    _ = cayley_ozaki_gpu_step(P_gpu, H_gpu, dt; n_slices=n_slices)
    CUDA.synchronize()

    t0 = time_ns()
    for _ in 1:n_steps
        P_gpu = cayley_ozaki_gpu_step(P_gpu, H_gpu, dt; n_slices=n_slices)
    end
    CUDA.synchronize()
    elapsed_s = (time_ns() - t0) / 1e9

    P_final = Matrix{Float64}(P_gpu)
    idem_err = norm(P_final * P_final - P_final)
    tr_drift = abs(tr(P_final) - tr0)
    dE       = tr(P_final * H_cpu) - E0

    return (
        P=P_final,
        elapsed_s=elapsed_s,
        idem_err=idem_err,
        tr_drift=tr_drift,
        dE=dE,
    )
end

"""
    run_gpu_resident_crt_bch4(P0_cpu::Matrix{Float64}, H_cpu::Matrix{Float64};
                              dt=0.08, n_steps=40, gamma=1.0, mcweeny_passes=2, num_moduli=16)

GPU-resident BCH-4 + McWeeny(2) Grassmannian flow using persistent `CuMatrix{Float64}`
buffers and `Ozaki2CRT.crt_dgemm!` (zero per-step host<->device allocation/copies).
"""
function run_gpu_resident_crt_bch4(
    P0_cpu::Matrix{Float64},
    H_cpu::Matrix{Float64};
    dt::Float64=0.08,
    n_steps::Int=40,
    gamma::Float64=1.0,
    mcweeny_passes::Int=2,
    num_moduli::Int=16,
)
    @assert CUDA.functional() "CUDA GPU not available"
    oz_mod = Ozaki2CRT

    n = size(P0_cpu, 1)
    P_g  = CuMatrix{Float64}(P0_cpu)
    H_g  = CuMatrix{Float64}(H_cpu)
    W_g  = CUDA.zeros(Float64, n, n)
    T1_g = CUDA.zeros(Float64, n, n)
    T2_g = CUDA.zeros(Float64, n, n)
    C1_g = CUDA.zeros(Float64, n, n)
    C2_g = CUDA.zeros(Float64, n, n)
    C3_g = CUDA.zeros(Float64, n, n)
    C4_g = CUDA.zeros(Float64, n, n)

    tr0 = tr(P0_cpu)
    E0  = tr(P0_cpu * H_cpu)
    g2 = (dt * gamma)^2
    g3 = g2 * (dt * gamma)
    g4 = g2 * g2

    function _comm_gpu!(Out, A, B)
        oz_mod.crt_dgemm!(T1_g, A, B; alpha=1.0, beta=0.0, num_moduli=num_moduli)
        oz_mod.crt_dgemm!(T2_g, B, A; alpha=1.0, beta=0.0, num_moduli=num_moduli)
        @. Out = T1_g - T2_g
    end

    # Warmup
    _comm_gpu!(W_g, H_g, P_g)
    CUDA.synchronize()

    t0 = time_ns()
    for _ in 1:n_steps
        _comm_gpu!(W_g, H_g, P_g)
        _comm_gpu!(C1_g, W_g, P_g)
        _comm_gpu!(C2_g, W_g, C1_g)
        _comm_gpu!(C3_g, W_g, C2_g)
        _comm_gpu!(C4_g, W_g, C3_g)
        @. P_g = P_g - (dt * gamma) * C1_g + (0.5 * g2) * C2_g - ((1.0 / 6.0) * g3) * C3_g + ((1.0 / 24.0) * g4) * C4_g
        for _ in 1:mcweeny_passes
            oz_mod.crt_dgemm!(T1_g, P_g, P_g; alpha=1.0, beta=0.0, num_moduli=num_moduli)
            oz_mod.crt_dgemm!(T2_g, T1_g, P_g; alpha=1.0, beta=0.0, num_moduli=num_moduli)
            @. P_g = 3.0 * T1_g - 2.0 * T2_g
        end
    end
    CUDA.synchronize()
    elapsed_s = (time_ns() - t0) / 1e9

    P_final = Matrix{Float64}(P_g)
    return (
        P=P_final,
        elapsed_s=elapsed_s,
        idem_err=norm(P_final * P_final - P_final),
        tr_drift=abs(tr(P_final) - tr0),
        dE=tr(P_final * H_cpu) - E0,
    )
end

end # module CayleyOzakiTensorCoreGPU
