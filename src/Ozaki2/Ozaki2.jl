module Ozaki2

# Load the original bridge module verbatim (Ozaki2CRT). The bridge is
# stdlib-only + optional CUDA; when included in a session where CUDA.jl
# is available (e.g. --project=dmrg_env), its GPU methods are defined.
const _BRIDGE_PATH = joinpath(@__DIR__, "..", "..", "ozaki2_julia_bridge.jl")
include(_BRIDGE_PATH)

using .Ozaki2CRT
import .Ozaki2CRT: crt_dgemm!, crt_dgemm_auto!

export Ozaki2CRT,
       Backend, CPUBackend, GPUBackend, AutoBackend,
       crt_dgemm!, crt_dgemm_auto!,
       has_gb10_ozaki2, gpu_available,
       GB10_MODULI_32,
       ozaki1_cantor_slice,
       crt_dgemm_cpu!, crt_dgemm_double64_cpu!, crt_dgemm_dd_cpu!, ozaki2_gemm!,
       doubled_real_embed, doubled_real_extract, ozaki2_complex_gemm!

abstract type Backend end

"""
    CPUBackend(; num_moduli=16)

CPU backend: exact INT8-channel + Garner CRT GEMM emulator
(`Ozaki2CRT.crt_dgemm_cpu!`), stdlib-only.
"""
struct CPUBackend <: Backend
    num_moduli::Int
end
CPUBackend(; num_moduli::Int=16) = CPUBackend(num_moduli)

"""
    GPUBackend(; num_moduli=16)

GB10 GPU backend: Ozaki-II CRT tensor-core GEMM (`libozaki2_crt.so`) via
`Ozaki2CRT.crt_dgemm!`. Requires CUDA.jl in the active environment
(e.g. `--project=dmrg_env`) and `C::CuMatrix{Float64}` arguments.
Defaults to 16 coprime moduli for guaranteed FP64 machine-`eps` accuracy.
"""
struct GPUBackend <: Backend
    num_moduli::Int
end
GPUBackend(; num_moduli::Int=16) = GPUBackend(num_moduli)

"""
    AutoBackend(; num_moduli=16, min_dim=64)

Automatic Ozaki-II CRT backend with guaranteed FP64 `eps` accuracy (`num_moduli=16`):
- Dispatches to GB10 INT8 TensorCore CRT (`libozaki2_crt.so`) when `has_gb10_ozaki2()`
  and `min(M, N, K) >= min_dim`.
- Falls back to exact CPU Ozaki-II CRT (`crt_dgemm_cpu!`) below crossover or on CPU-only sessions.
"""
struct AutoBackend <: Backend
    num_moduli::Int
    min_dim::Int
end
AutoBackend(; num_moduli::Int=16, min_dim::Int=64) = AutoBackend(num_moduli, min_dim)

"""
    gpu_available() -> Bool

`true` iff CUDA.jl is loaded and a functional GPU + Ozaki-II CRT library is available.
"""
gpu_available() = Ozaki2CRT.has_gb10_ozaki2()

function crt_dgemm!(b::CPUBackend, C::AbstractMatrix{Float64}, A::AbstractMatrix{Float64},
                    B::AbstractMatrix{Float64};
                    alpha::Float64=1.0, beta::Float64=0.0, num_moduli::Int=b.num_moduli)
    return Ozaki2CRT.crt_dgemm_cpu!(C, A, B; alpha=alpha, beta=beta, num_moduli=num_moduli)
end

function crt_dgemm!(b::GPUBackend, C::AbstractMatrix{Float64}, A::AbstractMatrix{Float64},
                    B::AbstractMatrix{Float64};
                    alpha::Float64=1.0, beta::Float64=0.0, num_moduli::Int=b.num_moduli)
    # Delegate to the unified dispatcher with backend=:gpu_ozaki2; it
    # converts A, B to CuMatrix{Float64}, runs the tensor-core kernel,
    # synchronizes, and copies the result back into C.
    return Ozaki2CRT.ozaki2_gemm!(C, A, B;
                                  alpha=alpha, beta=beta,
                                  num_moduli=num_moduli,
                                  backend=:gpu_ozaki2)
end

function crt_dgemm!(b::AutoBackend, C::AbstractMatrix{Float64}, A::AbstractMatrix{Float64},
                    B::AbstractMatrix{Float64};
                    alpha::Float64=1.0, beta::Float64=0.0, num_moduli::Int=b.num_moduli)
    return Ozaki2CRT.ozaki2_gemm!(C, A, B;
                                  alpha=alpha, beta=beta,
                                  num_moduli=num_moduli,
                                  min_dim=b.min_dim,
                                  backend=:auto,
                                  force_ozaki=true)
end

end # module Ozaki2
