# SPDX-License-Identifier: Apache-2.0
# Julia interface to the aarch64 i8mm SMMLA assembly micro-kernel
# (src/Native/ozaki2_smmla_aarch64.S + ozaki2_smmla_driver.c).

module Ozaki2SMMLA

using LinearAlgebra

export smmla_int8_gemm, smmla_int8_gemm!, ozaki2_smmla_gemm, smmla_available

const _LIB_PATH = normpath(joinpath(@__DIR__, "..", "Native", "libozaki2_smmla.so"))
const _LIB_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)

function _ensure_lib()
    if _LIB_HANDLE[] == C_NULL
        isfile(_LIB_PATH) || error("Missing compiled aarch64 SMMLA library: $_LIB_PATH")
        _LIB_HANDLE[] = Base.Libc.Libdl.dlopen(_LIB_PATH)
    end
    return _LIB_HANDLE[]
end

smmla_available() = isfile(_LIB_PATH)

"""
    smmla_int8_gemm!(C::Matrix{Int32}, A::Matrix{Int8}, B::Matrix{Int8})

Computes `C .= Int32.(A) * Int32.(B)` using the hand-written `aarch64` `i8mm`
`SMMLA` 8x8 assembly micro-kernel. Since Julia matrices are column-major and the
C/assembly driver is row-major, `(A * B)^T = B^T * A^T` executes directly on
the in-memory column-major buffers with zero transpose copies.
"""
function smmla_int8_gemm!(C::Matrix{Int32}, A::Matrix{Int8}, B::Matrix{Int8})
    M, K = size(A)
    KB, N = size(B)
    K == KB || throw(DimensionMismatch("A is $(size(A)) but B is $(size(B))"))
    size(C) == (M, N) || throw(DimensionMismatch("C is $(size(C)), expected ($M, $N)"))
    lib = _ensure_lib()
    sym = Base.Libc.Libdl.dlsym(lib, :ozaki2_smmla_int8_gemm)
    # Row-major(B^T) is (N x K) = col-major(B), row-major(A^T) is (K x M) = col-major(A),
    # row-major(C^T) is (N x M) = col-major(C).
    ccall(sym, Cvoid,
          (Ptr{Int8}, Ptr{Int8}, Ptr{Int32}, Int64, Int64, Int64),
          B, A, C, Int64(N), Int64(M), Int64(K))
    return C
end

function smmla_int8_gemm(A::Matrix{Int8}, B::Matrix{Int8})
    C = Matrix{Int32}(undef, size(A, 1), size(B, 2))
    return smmla_int8_gemm!(C, A, B)
end

# 16 pairwise-coprime centered moduli <= 255 (product ~ 2^125.0 > 2 * K * 2^106)
const SMMLA_MODULI_16 = Int32[
    255, 253, 251, 247, 241, 239, 233, 229,
    227, 223, 211, 199, 197, 193, 191, 181,
]

struct SmmlaGarnerConsts
    moduli::Vector{Int32}
    inv::Vector{Int128}
    pref::Vector{BigInt}
end

function _build_garner_16()
    m = SMMLA_MODULI_16
    s = length(m)
    inv_v = Vector{Int128}(undef, s)
    pref_v = Vector{BigInt}(undef, s)
    pref_v[1] = BigInt(1)
    inv_v[1] = 1
    for t in 2:s
        pref_v[t] = pref_v[t - 1] * BigInt(m[t - 1])
        mt = Int128(m[t])
        pm = Int128(mod(pref_v[t], BigInt(mt)))
        inv_v[t] = invmod(pm, mt)
    end
    return SmmlaGarnerConsts(m, inv_v, pref_v)
end

const _GARNER_16 = _build_garner_16()

@inline function _smod_i128(a::Int128, m::Int128)::Int128
    r = mod(a, m)
    return 2 * r >= m ? r - m : r
end

@inline function _smod_big(a::BigInt, m::BigInt)::BigInt
    r = mod(a, m)
    return 2 * r >= m ? r - m : r
end

"""
    ozaki2_smmla_gemm(A::Matrix{Float64}, B::Matrix{Float64}; t_bits::Int=53)

Ozaki Scheme II matrix multiplication in `Float64` using shared row/column
exponents (Kouya Sec. 4.2), centered residues mod `SMMLA_MODULI_16` (`|r| ≤ 127`),
our `aarch64` `SMMLA` INT8 assembly GEMM, and Garner CRT reconstruction.
"""
function ozaki2_smmla_gemm(A::Matrix{Float64}, B::Matrix{Float64}; t_bits::Int=53)
    M, K = size(A)
    KB, N = size(B)
    K == KB || throw(DimensionMismatch("A is $(size(A)) but B is $(size(B))"))
    K <= 133144 || throw(ArgumentError("K=$K exceeds exact INT32 accumulation bound 133144"))

    # Shared row exponents for A, column exponents for B (Kouya Eq. 1)
    row_max = [maximum(abs, @view A[i, :]) for i in 1:M]
    col_max = [maximum(abs, @view B[:, j]) for j in 1:N]
    eA = [m == 0.0 ? 0 : Int(floor(log2(m))) + 1 for m in row_max]
    fB = [m == 0.0 ? 0 : Int(floor(log2(m))) + 1 for m in col_max]

    Ahat = Matrix{Int128}(undef, M, K)
    Bhat = Matrix{Int128}(undef, K, N)
    @inbounds for j in 1:K, i in 1:M
        Ahat[i, j] = round(Int128, ldexp(A[i, j], t_bits - eA[i]))
    end
    @inbounds for j in 1:N, i in 1:K
        Bhat[i, j] = round(Int128, ldexp(B[i, j], t_bits - fB[j]))
    end

    g = _GARNER_16
    s = length(g.moduli)
    A_res = Matrix{Int8}(undef, M, K)
    B_res = Matrix{Int8}(undef, K, N)
    C_res = Matrix{Int32}(undef, M, N)
    C_planes = Vector{Matrix{Int32}}(undef, s)

    for t in 1:s
        mt = Int128(g.moduli[t])
        @inbounds for j in 1:K, i in 1:M
            A_res[i, j] = Int8(_smod_i128(Ahat[i, j], mt))
        end
        @inbounds for j in 1:N, i in 1:K
            B_res[i, j] = Int8(_smod_i128(Bhat[i, j], mt))
        end
        C_planes[t] = smmla_int8_gemm(A_res, B_res)
    end

    # Garner CRT reconstruction
    P_tot = prod(BigInt.(g.moduli))
    half_P = P_tot >> 1
    C_out = Matrix{Float64}(undef, M, N)
    @inbounds for j in 1:N, i in 1:M
        # Mixed-radix Garner digits x_1..x_s
        x_acc = BigInt(0)
        for t in 1:s
            mt = Int128(g.moduli[t])
            rt = Int128(C_planes[t][i, j])
            x_mod = Int128(mod(x_acc, BigInt(mt)))
            xt = _smod_i128((rt - x_mod) * g.inv[t], mt)
            x_acc += BigInt(xt) * g.pref[t]
        end
        c_int = _smod_big(x_acc, P_tot)
        C_out[i, j] = ldexp(Float64(c_int), eA[i] + fB[j] - 2 * t_bits)
    end
    return C_out
end

end # module Ozaki2SMMLA
