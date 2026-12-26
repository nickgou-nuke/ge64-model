# SPDX-License-Identifier: Apache-2.0
module NuclearV2CUDAExt

using CUDA
using LinearAlgebra
using NuclearV2

const _CRT = NuclearV2.Ozaki2.Ozaki2CRT

function __init__()
    nothing
end

"""
    crt_dgemm!(C::CuMatrix{Float64}, A::CuMatrix{Float64}, B::CuMatrix{Float64};
               alpha::Float64=1.0, beta::Float64=0.0, num_moduli::Int=16)

Calls the 15/16-modulus INT8->INT32 Ozaki-II CRT Tensor-Core GEMM
(`ozaki2::run_dgemm_strided_batched`) directly on GPU device pointers on `CUDA.stream()`.
"""
function _CRT.crt_dgemm!(C::CuMatrix{Float64}, A::CuMatrix{Float64}, B::CuMatrix{Float64};
                         alpha::Float64=1.0, beta::Float64=0.0, num_moduli::Int=16)
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2 "Dimension mismatch: size(A)=$(size(A)), size(B)=$(size(B))"
    @assert size(C) == (M, N) "Output size mismatch: size(C)=$(size(C)), expected ($M, $N)"
    _CRT.has_gb10_ozaki2() || error("crt_dgemm! GPU: GB10 Ozaki-II CUDA library unavailable")
    status = ccall(
        (:ozaki2_crt_dgemm_device, _CRT.LIB_OZAKI2),
        Cint,
        (Ptr{Cvoid}, Cint, Cint, Cint, Cint,
         Cdouble, CuPtr{Cdouble}, Cint, CuPtr{Cdouble}, Cint,
         Cdouble, CuPtr{Cdouble}, Cint),
        Ptr{Cvoid}(CUDA.stream().handle),
        Cint(num_moduli),
        Cint(M), Cint(N), Cint(K),
        Cdouble(alpha),
        pointer(A), Cint(max(1, stride(A, 2))),
        pointer(B), Cint(max(1, stride(B, 2))),
        Cdouble(beta),
        pointer(C), Cint(max(1, stride(C, 2))),
    )
    status == 0 || error("ozaki2_crt_dgemm_device failed with cuBLAS status $status")
    return C
end

"""
    crt_dgemm_auto!(C::CuMatrix{Float64}, A::CuMatrix{Float64}, B::CuMatrix{Float64};
                    alpha::Float64=1.0, beta::Float64=0.0,
                    num_moduli::Int=15, min_dim::Int=256)

Adaptive GB10 dispatcher: uses Ozaki-II CRT Tensor-Core GEMM when `min(M, N, K) >= min_dim`
and falls back to native `CUDA.CUBLAS` FP64 for small or tall-skinny (`b = 4`) blocks.
"""
function _CRT.crt_dgemm_auto!(C::CuMatrix{Float64}, A::CuMatrix{Float64}, B::CuMatrix{Float64};
                              alpha::Float64=1.0, beta::Float64=0.0,
                              num_moduli::Int=15, min_dim::Int=256)
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2 && size(C) == (M, N)
    if min(M, N, K) >= min_dim
        return _CRT.crt_dgemm!(C, A, B; alpha=alpha, beta=beta, num_moduli=num_moduli)
    else
        return mul!(C, A, B, alpha, beta)
    end
end

function _CRT.ozaki2_gemm!(C::CuMatrix{Float64}, A::CuMatrix{Float64}, B::CuMatrix{Float64};
                           alpha::Float64=1.0, beta::Float64=0.0,
                           num_moduli::Int=16, min_dim::Int=256,
                           backend::Symbol=:auto, force_ozaki::Bool=false)
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2 && size(C) == (M, N)
    if backend == :gpu_ozaki2
        _CRT.has_gb10_ozaki2() || error("backend=:gpu_ozaki2 requested but GB10 Ozaki-II CUDA library is unavailable")
        return _CRT.crt_dgemm!(C, A, B; alpha=alpha, beta=beta, num_moduli=num_moduli)
    elseif backend == :cpu_ozaki2
        Ch = beta == 0.0 ? Matrix{Float64}(undef, M, N) : Array(C)
        _CRT.crt_dgemm_cpu!(Ch, Array(A), Array(B); alpha=alpha, beta=beta, num_moduli=num_moduli)
        copyto!(C, Ch)
        return C
    elseif backend == :blas
        return mul!(C, A, B, alpha, beta)
    elseif backend == :auto
        if _CRT.has_gb10_ozaki2() && min(M, N, K) >= min_dim
            return _CRT.crt_dgemm!(C, A, B; alpha=alpha, beta=beta, num_moduli=num_moduli)
        elseif force_ozaki || !_CRT.has_gb10_ozaki2()
            Ch = beta == 0.0 ? Matrix{Float64}(undef, M, N) : Array(C)
            _CRT.crt_dgemm_cpu!(Ch, Array(A), Array(B); alpha=alpha, beta=beta, num_moduli=num_moduli)
            copyto!(C, Ch)
            return C
        else
            return mul!(C, A, B, alpha, beta)
        end
    else
        error("Unknown Ozaki2 backend: $backend (expected :auto, :gpu_ozaki2, :cpu_ozaki2, or :blas)")
    end
end

function _CRT.ozaki2_complex_gemm!(C::CuMatrix{ComplexF64},
                                   A::CuMatrix{ComplexF64},
                                   B::CuMatrix{ComplexF64};
                                   alpha::Number=1.0, beta::Number=0.0,
                                   num_moduli::Int=16, min_dim::Int=256,
                                   backend::Symbol=:gpu_ozaki2, force_ozaki::Bool=false)
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2 "Dimension mismatch: size(A)=$(size(A)), size(B)=$(size(B))"
    @assert size(C) == (M, N) "Output size mismatch: size(C)=($M,$N), expected ($M,$N)"
    _CRT.has_gb10_ozaki2() || error("ozaki2_complex_gemm! GPU: GB10 Ozaki-II CUDA library unavailable")

    a_c = ComplexF64(alpha)
    b_c = ComplexF64(beta)
    Zr = CUDA.reshape(real.(A), M, K)
    Zi = CUDA.reshape(imag.(A), M, K)
    Ar = CUDA.zeros(Float64, 2M, 2K)
    Ar[1:M, 1:K] .= Zr
    Ar[1:M, K+1:2K] .= .-Zi
    Ar[M+1:2M, 1:K] .= Zi
    Ar[M+1:2M, K+1:2K] .= Zr
    Zr_b = CUDA.reshape(real.(B), K, N)
    Zi_b = CUDA.reshape(imag.(B), K, N)
    Br = CUDA.zeros(Float64, 2K, 2N)
    Br[1:K, 1:N] .= Zr_b
    Br[1:K, N+1:2N] .= .-Zi_b
    Br[K+1:2K, 1:N] .= Zi_b
    Br[K+1:2K, N+1:2N] .= Zr_b
    Cr = CUDA.zeros(Float64, 2M, 2N)
    _CRT.crt_dgemm!(Cr, Ar, Br; num_moduli=num_moduli)
    Cr_r = @view Cr[1:M, 1:N]
    Cr_i = @view Cr[M+1:2M, 1:N]
    P = Cr_r .+ im .* Cr_i
    if b_c == ComplexF64(0.0)
        C .= a_c .* P
    else
        C .= a_c .* P .+ b_c .* C
    end
    return C
end

end # module NuclearV2CUDAExt
