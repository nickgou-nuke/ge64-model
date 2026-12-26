# SPDX-License-Identifier: Apache-2.0
module Ozaki2Double64GPU

using LinearAlgebra
using CUDA

const GB10_MODULI_32_GPU = Int[
    256, 255, 253, 251, 247, 241, 239, 233,
    229, 227, 223, 211, 199, 197, 193, 191,
    181, 179, 173, 167, 163, 157, 151, 149,
    139, 137, 131, 127, 113, 109, 107, 103,
]

@inline function _bigint_to_u64x4(x::BigInt)::NTuple{4, UInt64}
    m = (BigInt(1) << 64) - 1
    l0 = UInt64(x & m)
    l1 = UInt64((x >> 64) & m)
    l2 = UInt64((x >> 128) & m)
    l3 = UInt64((x >> 192) & m)
    return (l0, l1, l2, l3)
end

function _build_gpu_garner32_tables()
    L = 32
    ms = Int32.(GB10_MODULI_32_GPU)
    pow53 = Int32[Int32(mod(BigInt(1) << 53, BigInt(m))) for m in GB10_MODULI_32_GPU]
    r64_1 = UInt32[UInt32(mod(BigInt(1) << 64, BigInt(m))) for m in GB10_MODULI_32_GPU]
    r64_2 = UInt32[UInt32(mod(BigInt(1) << 128, BigInt(m))) for m in GB10_MODULI_32_GPU]
    r64_3 = UInt32[UInt32(mod(BigInt(1) << 192, BigInt(m))) for m in GB10_MODULI_32_GPU]
    invP = Vector{Int32}(undef, L)
    P_vec = Matrix{UInt64}(undef, 4, L)
    P = BigInt(1)
    for k in 1:L
        m = GB10_MODULI_32_GPU[k]
        t = _bigint_to_u64x4(P)
        P_vec[1, k] = t[1]
        P_vec[2, k] = t[2]
        P_vec[3, k] = t[3]
        P_vec[4, k] = t[4]
        invP[k] = Int32(invmod(Int64(mod(P, BigInt(m))), Int64(m)))
        P *= BigInt(m)
    end
    return (
        dms = CuVector{Int32}(ms),
        dpow53 = CuVector{Int32}(pow53),
        dr64_1 = CuVector{UInt32}(r64_1),
        dr64_2 = CuVector{UInt32}(r64_2),
        dr64_3 = CuVector{UInt32}(r64_3),
        dinvP = CuVector{Int32}(invP),
        dP_vec = CuMatrix{UInt64}(P_vec),
        P_tot = _bigint_to_u64x4(P),
        half_P = _bigint_to_u64x4(P >> 1),
    )
end

"""
    Ozaki2DDGPUWorkspace(M, K, N)

Pre-allocated pure-Julia GB10 GPU workspace for 32-modulus INT8→INT32 Tensor Core
`Double64 × Double64 → Double64` CRT GEMM (`P > 2^239`).
"""
mutable struct Ozaki2DDGPUWorkspace
    M::Int
    K::Int
    N::Int
    s_bits::Int
    dA_i8::CuArray{Int8, 3}
    dB_i8::CuArray{Int8, 3}
    dC_i32::CuArray{Int32, 3}
    deA::CuVector{Int32}
    deB::CuVector{Int32}
    dms::CuVector{Int32}
    dpow53::CuVector{Int32}
    dr64_1::CuVector{UInt32}
    dr64_2::CuVector{UInt32}
    dr64_3::CuVector{UInt32}
    dinvP::CuVector{Int32}
    dP_vec::CuMatrix{UInt64}
    P_tot::NTuple{4, UInt64}
    half_P::NTuple{4, UInt64}
end

function Ozaki2DDGPUWorkspace(M::Int, K::Int, N::Int)
    @assert M % 4 == 0 && K % 4 == 0 && N % 4 == 0 "cuBLAS INT8 Tensor Core requires M, K, N to be multiples of 4, got ($M, $K, $N)"
    @assert K <= 133144 "INT8->INT32 Tensor Core accumulator requires K <= 133144, got K=$K"
    k_bits = K <= 1 ? 0 : ceil(Int, log2(K))
    s_bits = min(105, fld(239 - k_bits - 3, 2))
    @assert s_bits >= 1 "K=$K too large for 32-modulus CRT"
    tbl = _build_gpu_garner32_tables()
    return Ozaki2DDGPUWorkspace(
        M, K, N, s_bits,
        CUDA.zeros(Int8, M, K, 32),
        CUDA.zeros(Int8, K, N, 32),
        CUDA.zeros(Int32, M, N, 32),
        CUDA.zeros(Int32, M),
        CUDA.zeros(Int32, N),
        tbl.dms, tbl.dpow53, tbl.dr64_1, tbl.dr64_2, tbl.dr64_3, tbl.dinvP, tbl.dP_vec,
        tbl.P_tot, tbl.half_P,
    )
end

# ── Kernel 1: Row / Column Exponent Extraction ───────────────────────────────

function _row_exp_kernel!(eA, A_hi, A_lo, M::Int32, K::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if i <= M
        max_abs = 0.0
        @inbounds for k in Int32(1):K
            v = abs(A_hi[i, k]) + abs(A_lo[i, k])
            if v > max_abs
                max_abs = v
            end
        end
        @inbounds eA[i] = max_abs == 0.0 ? Int32(0) : Int32(floor(log2(max_abs)))
    end
    return nothing
end

function _col_exp_kernel!(eB, B_hi, B_lo, K::Int32, N::Int32)
    j = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if j <= N
        max_abs = 0.0
        @inbounds for k in Int32(1):K
            v = abs(B_hi[k, j]) + abs(B_lo[k, j])
            if v > max_abs
                max_abs = v
            end
        end
        @inbounds eB[j] = max_abs == 0.0 ? Int32(0) : Int32(floor(log2(max_abs)))
    end
    return nothing
end

# ── Kernel 2: Exact 106-bit (hi, lo) → 32 Signed Int8 Residue Slabs ──────────

@inline function _mod_pos_i64(x::Int64, m::Int64)::Int64
    r = x % m
    return r < 0 ? r + m : r
end

@inline function _quantize_entry_limbs(hi::Float64, lo::Float64, e::Int32, s_bits::Int32)
    sh_hi = s_bits - Int32(53) - e
    sh_lo = s_bits - e
    v_hi = ldexp(hi, sh_hi)
    t_hi = trunc(v_hi)
    hi_int = unsafe_trunc(Int64, t_hi)
    rem_hi = v_hi - t_hi
    v_lo = ldexp(rem_hi, Int32(53)) + ldexp(lo, sh_lo)
    lo_int = unsafe_trunc(Int64, round(v_lo))
    return hi_int, lo_int
end

function _quantize_dd_to_i8_rows!(dA_i8, A_hi, A_lo, eA, ms, pow53, s_bits::Int32, M::Int32, K::Int32)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    total = M * K
    if idx <= total
        i = ((idx - Int32(1)) % M) + Int32(1)
        k = ((idx - Int32(1)) ÷ M) + Int32(1)
        @inbounds begin
            hi_int, lo_int = _quantize_entry_limbs(A_hi[i, k], A_lo[i, k], eA[i], s_bits)
            for m_idx in Int32(1):Int32(32)
                m = Int64(ms[m_idx])
                p53 = Int64(pow53[m_idx])
                r = (_mod_pos_i64(hi_int, m) * p53 + _mod_pos_i64(lo_int, m)) % m
                rs = r >= (m >> 1) ? r - m : r
                dA_i8[i, k, m_idx] = Int8(rs)
            end
        end
    end
    return nothing
end

function _quantize_dd_to_i8_cols!(dB_i8, B_hi, B_lo, eB, ms, pow53, s_bits::Int32, K::Int32, N::Int32)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    total = K * N
    if idx <= total
        k = ((idx - Int32(1)) % K) + Int32(1)
        j = ((idx - Int32(1)) ÷ K) + Int32(1)
        @inbounds begin
            hi_int, lo_int = _quantize_entry_limbs(B_hi[k, j], B_lo[k, j], eB[j], s_bits)
            for m_idx in Int32(1):Int32(32)
                m = Int64(ms[m_idx])
                p53 = Int64(pow53[m_idx])
                r = (_mod_pos_i64(hi_int, m) * p53 + _mod_pos_i64(lo_int, m)) % m
                rs = r >= (m >> 1) ? r - m : r
                dB_i8[k, j, m_idx] = Int8(rs)
            end
        end
    end
    return nothing
end

# ── Kernel 3: Exact 4-Limb UInt64 (256-bit) Garner CRT → (C_hi, C_lo) ────────

@inline function _muladd_u64_small(a::UInt64, p::UInt64, u::UInt64, add_carry::UInt64)
    # Computes a + u*p + add_carry for u < 256 without UInt128.
    p_lo = p & 0x00000000ffffffff
    p_hi = p >> 32
    t0 = u * p_lo
    t1 = u * p_hi + (t0 >> 32)
    prod_limb = (t0 & 0x00000000ffffffff) | (t1 << 32)
    mul_carry = t1 >> 32
    s1 = a + prod_limb
    c1 = s1 < a ? UInt64(1) : UInt64(0)
    s2 = s1 + add_carry
    c2 = s2 < s1 ? UInt64(1) : UInt64(0)
    return s2, mul_carry + c1 + c2
end

@inline function _sub_borrow_u64(a::UInt64, b::UInt64, borrow::UInt64)
    d1 = a - b
    bw1 = a < b ? UInt64(1) : UInt64(0)
    d2 = d1 - borrow
    bw2 = d1 < borrow ? UInt64(1) : UInt64(0)
    return d2, bw1 + bw2
end

@inline function _gt_u64x4(a0::UInt64, a1::UInt64, a2::UInt64, a3::UInt64,
                           b0::UInt64, b1::UInt64, b2::UInt64, b3::UInt64)::Bool
    a3 != b3 && return a3 > b3
    a2 != b2 && return a2 > b2
    a1 != b1 && return a1 > b1
    return a0 > b0
end

@inline function _two_sum(a::Float64, b::Float64)
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e
end

@inline function _accum_dd(hi::Float64, lo::Float64, term::Float64)
    s, e = _two_sum(hi, term)
    return _two_sum(s, lo + e)
end

function _garner32_to_dd_kernel!(
    C_hi, C_lo, dC_i32, eA, eB,
    ms, dr64_1, dr64_2, dr64_3, dinvP, dP_vec,
    P0::UInt64, P1::UInt64, P2::UInt64, P3::UInt64,
    H0::UInt64, H1::UInt64, H2::UInt64, H3::UInt64,
    shift_base::Int32, M::Int32, N::Int32,
)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    total = M * N
    if idx <= total
        i = ((idx - Int32(1)) % M) + Int32(1)
        j = ((idx - Int32(1)) ÷ M) + Int32(1)
        @inbounds begin
            m1 = Int32(ms[1])
            r1 = dC_i32[i, j, 1] % m1
            if r1 < Int32(0)
                r1 += m1
            end
            a0 = UInt64(r1)
            a1 = UInt64(0)
            a2 = UInt64(0)
            a3 = UInt64(0)

            for k in Int32(2):Int32(32)
                m = UInt64(ms[k])
                r_raw = dC_i32[i, j, k] % Int32(ms[k])
                if r_raw < Int32(0)
                    r_raw += ms[k]
                end
                r_u = UInt64(r_raw)

                acc_m = (
                    (a0 % m) +
                    (a1 % m) * UInt64(dr64_1[k]) +
                    (a2 % m) * UInt64(dr64_2[k]) +
                    (a3 % m) * UInt64(dr64_3[k])
                ) % m

                diff = r_u >= acc_m ? (r_u - acc_m) : (r_u + m - acc_m)
                u = (diff * UInt64(dinvP[k])) % m

                c = UInt64(0)
                a0, c = _muladd_u64_small(a0, dP_vec[1, k], u, c)
                a1, c = _muladd_u64_small(a1, dP_vec[2, k], u, c)
                a2, c = _muladd_u64_small(a2, dP_vec[3, k], u, c)
                a3, _ = _muladd_u64_small(a3, dP_vec[4, k], u, c)
            end

            neg = _gt_u64x4(a0, a1, a2, a3, H0, H1, H2, H3)
            if neg
                bw = UInt64(0)
                a0, bw = _sub_borrow_u64(P0, a0, bw)
                a1, bw = _sub_borrow_u64(P1, a1, bw)
                a2, bw = _sub_borrow_u64(P2, a2, bw)
                a3, _  = _sub_borrow_u64(P3, a3, bw)
            end

            # Exact 8 × 32-bit MSB→LSB TwoSum accumulation into Double64 (hi, lo)
            hi = ldexp(Float64(a3 >> 32), Int32(224))
            lo = 0.0
            hi, lo = _accum_dd(hi, lo, ldexp(Float64(a3 & 0x00000000ffffffff), Int32(192)))
            hi, lo = _accum_dd(hi, lo, ldexp(Float64(a2 >> 32), Int32(160)))
            hi, lo = _accum_dd(hi, lo, ldexp(Float64(a2 & 0x00000000ffffffff), Int32(128)))
            hi, lo = _accum_dd(hi, lo, ldexp(Float64(a1 >> 32), Int32(96)))
            hi, lo = _accum_dd(hi, lo, ldexp(Float64(a1 & 0x00000000ffffffff), Int32(64)))
            hi, lo = _accum_dd(hi, lo, ldexp(Float64(a0 >> 32), Int32(32)))
            hi, lo = _accum_dd(hi, lo, Float64(a0 & 0x00000000ffffffff))

            if neg
                hi = -hi
                lo = -lo
            end

            sh = eA[i] + eB[j] + shift_base
            C_hi[i, j] = ldexp(hi, sh)
            C_lo[i, j] = ldexp(lo, sh)
        end
    end
    return nothing
end

"""
    crt_dgemm_dd_gpu!(ws, C_hi, C_lo, A_hi, A_lo, B_hi, B_lo; synchronize=false)

Pure-Julia GB10 INT8→INT32 Tensor Core 32-modulus `Double64 × Double64 → Double64`
CRT matrix multiplication using a pre-allocated `Ozaki2DDGPUWorkspace`.
All inputs/outputs are GPU-resident `CuMatrix{Float64}`.
"""
function crt_dgemm_dd_gpu!(
    ws::Ozaki2DDGPUWorkspace,
    C_hi::CuMatrix{Float64},
    C_lo::CuMatrix{Float64},
    A_hi::CuMatrix{Float64},
    A_lo::CuMatrix{Float64},
    B_hi::CuMatrix{Float64},
    B_lo::CuMatrix{Float64};
    synchronize::Bool=false,
)
    M, K, N = ws.M, ws.K, ws.N
    @assert size(A_hi) == (M, K) && size(A_lo) == (M, K)
    @assert size(B_hi) == (K, N) && size(B_lo) == (K, N)
    @assert size(C_hi) == (M, N) && size(C_lo) == (M, N)

    M32, K32, N32 = Int32(M), Int32(K), Int32(N)
    s32 = Int32(ws.s_bits)
    t_exp = 128

    @cuda threads=t_exp blocks=cld(M, t_exp) _row_exp_kernel!(ws.deA, A_hi, A_lo, M32, K32)
    @cuda threads=t_exp blocks=cld(N, t_exp) _col_exp_kernel!(ws.deB, B_hi, B_lo, K32, N32)

    t_q = 256
    @cuda threads=t_q blocks=cld(M * K, t_q) _quantize_dd_to_i8_rows!(
        ws.dA_i8, A_hi, A_lo, ws.deA, ws.dms, ws.dpow53, s32, M32, K32
    )
    @cuda threads=t_q blocks=cld(K * N, t_q) _quantize_dd_to_i8_cols!(
        ws.dB_i8, B_hi, B_lo, ws.deB, ws.dms, ws.dpow53, s32, K32, N32
    )

    CUDA.CUBLAS.cublasGemmStridedBatchedEx(
        CUDA.CUBLAS.handle(),
        CUDA.CUBLAS.CUBLAS_OP_N, CUDA.CUBLAS.CUBLAS_OP_N,
        M, N, K,
        Ref(Int32(1)),
        ws.dA_i8, Int8, M, Int64(M * K),
        ws.dB_i8, Int8, K, Int64(K * N),
        Ref(Int32(0)),
        ws.dC_i32, Int32, M, Int64(M * N),
        32,
        CUDA.CUBLAS.CUBLAS_COMPUTE_32I,
        CUDA.CUBLAS.CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    )

    @cuda threads=t_q blocks=cld(M * N, t_q) _garner32_to_dd_kernel!(
        C_hi, C_lo, ws.dC_i32, ws.deA, ws.deB,
        ws.dms, ws.dr64_1, ws.dr64_2, ws.dr64_3, ws.dinvP, ws.dP_vec,
        ws.P_tot[1], ws.P_tot[2], ws.P_tot[3], ws.P_tot[4],
        ws.half_P[1], ws.half_P[2], ws.half_P[3], ws.half_P[4],
        Int32(-2 * ws.s_bits), M32, N32,
    )

    synchronize && CUDA.synchronize()
    return (C_hi, C_lo)
end

# ── Kernel 4: GPU-Resident Double64 Elementwise Add & McWeeny Combine ────────

function _dd_axpy_kernel!(Sh, Sl, Ah, Al, Bh, Bl, sign_b::Float64, pow2_b::Int32, len::Int32)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if idx <= len
        @inbounds begin
            ah = Ah[idx]; al = Al[idx]
            bh = sign_b * ldexp(Bh[idx], pow2_b)
            bl = sign_b * ldexp(Bl[idx], pow2_b)
            s, e = _two_sum(ah, bh)
            t = e + (al + bl)
            h, l = _two_sum(s, t)
            Sh[idx] = h
            Sl[idx] = l
        end
    end
    return nothing
end

function _dd_mcweeny_combine_kernel!(Ph, Pl, P2h, P2l, P3h, P3l, len::Int32)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if idx <= len
        @inbounds begin
            p2h = P2h[idx]; p2l = P2l[idx]
            # Exact Double64 3*P2 = (2*P2) + P2 (power-of-2 shift is exact)
            s3, e3 = _two_sum(ldexp(p2h, Int32(1)), p2h)
            t3h, t3l = _two_sum(s3, e3 + (ldexp(p2l, Int32(1)) + p2l))
            # Exact Double64 (3*P2) - (2*P3)
            m2p3h = -ldexp(P3h[idx], Int32(1))
            m2p3l = -ldexp(P3l[idx], Int32(1))
            sf, ef = _two_sum(t3h, m2p3h)
            fh, fl = _two_sum(sf, ef + (t3l + m2p3l))
            Ph[idx] = fh
            Pl[idx] = fl
        end
    end
    return nothing
end

"""
    dd_add_gpu!(Sh, Sl, Ah, Al, Bh, Bl; sign_b=1.0, pow2_b=0)

GPU-resident exact `Double64` elementwise update: `S = A + sign_b * 2^pow2_b * B`.
"""
function dd_add_gpu!(
    Sh::CuMatrix{Float64}, Sl::CuMatrix{Float64},
    Ah::CuMatrix{Float64}, Al::CuMatrix{Float64},
    Bh::CuMatrix{Float64}, Bl::CuMatrix{Float64};
    sign_b::Float64=1.0, pow2_b::Int=0,
)
    len = Int32(length(Sh))
    t = 256
    @cuda threads=t blocks=cld(Int(len), t) _dd_axpy_kernel!(
        Sh, Sl, Ah, Al, Bh, Bl, sign_b, Int32(pow2_b), len
    )
    return (Sh, Sl)
end

"""
    dd_mcweeny_combine_gpu!(Ph, Pl, P2h, P2l, P3h, P3l)

GPU-resident exact `Double64` McWeeny combination: `P = (2*P2 + P2) - 2*P3`.
"""
function dd_mcweeny_combine_gpu!(
    Ph::CuMatrix{Float64}, Pl::CuMatrix{Float64},
    P2h::CuMatrix{Float64}, P2l::CuMatrix{Float64},
    P3h::CuMatrix{Float64}, P3l::CuMatrix{Float64},
)
    len = Int32(length(Ph))
    t = 256
    @cuda threads=t blocks=cld(Int(len), t) _dd_mcweeny_combine_kernel!(
        Ph, Pl, P2h, P2l, P3h, P3l, len
    )
    return (Ph, Pl)
end

export GB10_MODULI_32_GPU, Ozaki2DDGPUWorkspace, crt_dgemm_dd_gpu!,
       dd_add_gpu!, dd_mcweeny_combine_gpu!

end # module Ozaki2Double64GPU
