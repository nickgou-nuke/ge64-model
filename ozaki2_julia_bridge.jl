module Ozaki2CRT

using LinearAlgebra

const _CUDA_PKGID = Base.PkgId(Base.UUID("052768ef-5323-5732-b1bb-66c8b64840ba"), "CUDA")

@inline function _find_loaded_cuda()
    cmod = get(Base.loaded_modules, _CUDA_PKGID, nothing)
    if cmod === nothing && isdefined(Main, :CUDA)
        cmod = getfield(Main, :CUDA)
    end
    return cmod
end

@inline function _resolve_cuda()
    get(ENV, "JULIA_SMOKE_CPU_ONLY", "0") == "1" && return nothing
    cmod = _find_loaded_cuda()
    cmod === nothing && return nothing
    try
        return Base.invokelatest(cmod.functional) ? cmod : nothing
    catch
        return nothing
    end
end

const LIB_OZAKI2 = joinpath(@__DIR__, "libozaki2_crt.so")

const GB10_MODULI_15 = Int[256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193]
const GB10_MODULI_16 = vcat(GB10_MODULI_15, [191])
const GB10_MODULI_32 = vcat(GB10_MODULI_16, [181, 179, 173, 167, 163, 157, 151, 149, 139, 137, 131, 127, 113, 109, 107, 103])

function _precompute_garner_tables(ms::Vector{Int})
    L = length(ms)
    invP = Vector{Int64}(undef, L)
    P_vec = Vector{UInt128}(undef, L)
    P = UInt128(1)
    for k in 1:L
        m = Int64(ms[k])
        P_vec[k] = P
        invP[k] = invmod(Int64(P % UInt128(m)), m)
        P *= UInt128(m)
    end
    return (ms=Tuple(Int64.(ms)), invP=Tuple(invP), P_vec=Tuple(P_vec), P_tot=P, half_P=(P >> 1))
end

function _precompute_garner_tables_bigint(ms::Vector{Int})
    L = length(ms)
    invP = Vector{Int64}(undef, L)
    P_vec = Vector{BigInt}(undef, L)
    P = BigInt(1)
    for k in 1:L
        m = Int64(ms[k])
        P_vec[k] = P
        invP[k] = invmod(Int64(mod(P, BigInt(m))), m)
        P *= BigInt(m)
    end
    return (ms=Int64.(ms), invP=invP, P_vec=P_vec, P_tot=P, half_P=(P >> 1))
end

const _GARNER_TABLE_15 = _precompute_garner_tables(GB10_MODULI_15)
const _GARNER_TABLE_16 = _precompute_garner_tables(GB10_MODULI_16)
const _GARNER_TABLE_32 = _precompute_garner_tables_bigint(GB10_MODULI_32)

"""
    has_gb10_ozaki2()::Bool

Returns `true` iff `CUDA.jl` is loaded, a CUDA GPU is functional, and `libozaki2_crt.so` exists.
Safe on CPU-only hosts without CUDA.
"""
function has_gb10_ozaki2()::Bool
    _resolve_cuda() !== nothing && isfile(LIB_OZAKI2)
end

function crt_dgemm! end
function crt_dgemm_auto! end

function _install_cuda_methods!(cuda_mod)
    CuMat64 = cuda_mod.CuMatrix{Float64}
    hasmethod(crt_dgemm!, Tuple{CuMat64, CuMat64, CuMat64}) && return nothing
    @eval begin
        function crt_dgemm!(C::$cuda_mod.CuMatrix{Float64},
                            A::$cuda_mod.CuMatrix{Float64},
                            B::$cuda_mod.CuMatrix{Float64};
                            alpha::Float64=1.0, beta::Float64=0.0, num_moduli::Int=16)
            M, K = size(A)
            K2, N = size(B)
            @assert K == K2 "Dimension mismatch: size(A)=$(size(A)), size(B)=$(size(B))"
            @assert size(C) == (M, N) "Output size mismatch: size(C)=$(size(C)), expected ($M, $N)"
            has_gb10_ozaki2() || error("crt_dgemm! GPU: GB10 Ozaki-II CUDA library unavailable")
            status = ccall(
                (:ozaki2_crt_dgemm_device, LIB_OZAKI2),
                Cint,
                (Ptr{Cvoid}, Cint, Cint, Cint, Cint,
                 Cdouble, $cuda_mod.CuPtr{Cdouble}, Cint, $cuda_mod.CuPtr{Cdouble}, Cint,
                 Cdouble, $cuda_mod.CuPtr{Cdouble}, Cint),
                Ptr{Cvoid}($cuda_mod.stream().handle),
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

        function crt_dgemm_auto!(C::$cuda_mod.CuMatrix{Float64},
                                 A::$cuda_mod.CuMatrix{Float64},
                                 B::$cuda_mod.CuMatrix{Float64};
                                 alpha::Float64=1.0, beta::Float64=0.0,
                                 num_moduli::Int=15, min_dim::Int=64)
            M, K = size(A)
            K2, N = size(B)
            @assert K == K2 && size(C) == (M, N)
            if min(M, N, K) >= min_dim
                return crt_dgemm!(C, A, B; alpha=alpha, beta=beta, num_moduli=num_moduli)
            else
                return mul!(C, A, B, alpha, beta)
            end
        end

        function ozaki2_gemm!(C::$cuda_mod.CuMatrix{Float64},
                              A::$cuda_mod.CuMatrix{Float64},
                              B::$cuda_mod.CuMatrix{Float64};
                              alpha::Float64=1.0, beta::Float64=0.0,
                              num_moduli::Int=16, min_dim::Int=64,
                              backend::Symbol=:auto, force_ozaki::Bool=false)
            M, K = size(A)
            K2, N = size(B)
            @assert K == K2 && size(C) == (M, N)
            if backend == :gpu_ozaki2
                has_gb10_ozaki2() || error("backend=:gpu_ozaki2 requested but GB10 Ozaki-II CUDA library is unavailable")
                return crt_dgemm!(C, A, B; alpha=alpha, beta=beta, num_moduli=num_moduli)
            elseif backend == :cpu_ozaki2
                Ch = beta == 0.0 ? Matrix{Float64}(undef, M, N) : Array(C)
                crt_dgemm_cpu!(Ch, Array(A), Array(B); alpha=alpha, beta=beta, num_moduli=num_moduli)
                copyto!(C, Ch)
                return C
            elseif backend == :blas
                return mul!(C, A, B, alpha, beta)
            elseif backend == :auto
                if has_gb10_ozaki2() && min(M, N, K) >= min_dim
                    return crt_dgemm!(C, A, B; alpha=alpha, beta=beta, num_moduli=num_moduli)
                elseif force_ozaki || !has_gb10_ozaki2()
                    Ch = beta == 0.0 ? Matrix{Float64}(undef, M, N) : Array(C)
                    crt_dgemm_cpu!(Ch, Array(A), Array(B); alpha=alpha, beta=beta, num_moduli=num_moduli)
                    copyto!(C, Ch)
                    return C
                else
                    return mul!(C, A, B, alpha, beta)
                end
            else
                error("Unknown Ozaki2 backend: $backend (expected :auto, :gpu_ozaki2, :cpu_ozaki2, or :blas)")
            end
        end

        function ozaki2_complex_gemm!(C::$cuda_mod.CuMatrix{ComplexF64},
                                      A::$cuda_mod.CuMatrix{ComplexF64},
                                      B::$cuda_mod.CuMatrix{ComplexF64};
                                      alpha::Number=1.0, beta::Number=0.0,
                                      num_moduli::Int=16, min_dim::Int=64,
                                      backend::Symbol=:gpu_ozaki2, force_ozaki::Bool=false)
            M, K = size(A)
            K2, N = size(B)
            @assert K == K2 "Dimension mismatch: size(A)=$(size(A)), size(B)=$(size(B))"
            @assert size(C) == (M, N) "Output size mismatch: size(C)=($M,$N), expected ($M,$N)"
            has_gb10_ozaki2() || error("ozaki2_complex_gemm! GPU: GB10 Ozaki-II CUDA library unavailable")

            a_c = ComplexF64(alpha)
            b_c = ComplexF64(beta)
            Zr = $cuda_mod.reshape(real.(A), M, K)
            Zi = $cuda_mod.reshape(imag.(A), M, K)
            Ar = $cuda_mod.zeros(Float64, 2M, 2K)
            Ar[1:M, 1:K] .= Zr
            Ar[1:M, K+1:2K] .= .-Zi
            Ar[M+1:2M, 1:K] .= Zi
            Ar[M+1:2M, K+1:2K] .= Zr
            Zr_b = $cuda_mod.reshape(real.(B), K, N)
            Zi_b = $cuda_mod.reshape(imag.(B), K, N)
            Br = $cuda_mod.zeros(Float64, 2K, 2N)
            Br[1:K, 1:N] .= Zr_b
            Br[1:K, N+1:2N] .= .-Zi_b
            Br[K+1:2K, 1:N] .= Zi_b
            Br[K+1:2K, N+1:2N] .= Zr_b
            Cr = $cuda_mod.zeros(Float64, 2M, 2N)
            crt_dgemm!(Cr, Ar, Br; num_moduli=num_moduli)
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
    end
    return nothing
end

"""
    ozaki1_cantor_slice(A::AbstractMatrix{Float64}, beta::Int=7, M::Int=8)

Dyadic Ozaki-I non-overlapping `beta`-bit mantissa slicing into `M` slices.
Returns `(slices=slices, q_slices=q_slices, scales=scales, remainder=R)`.
"""
function ozaki1_cantor_slice(A::AbstractMatrix{Float64}, beta::Int=7, M::Int=8)
    @assert 1 <= beta <= 52 "beta must be in 1..52, got $beta"
    @assert M >= 1 "M must be >= 1, got $M"
    m, n = size(A)
    R = Matrix{Float64}(A)
    slices = Vector{Matrix{Float64}}(undef, M)
    q_slices = Vector{Matrix{Int64}}(undef, M)
    scales = Vector{Float64}(undef, M)
    B_limit = (Int64(1) << beta) - 1

    for s in 1:M
        max_abs = isempty(R) ? 0.0 : maximum(abs, R)
        if max_abs == 0.0
            slices[s] = zeros(Float64, m, n)
            q_slices[s] = zeros(Int64, m, n)
            scales[s] = 0.0
            continue
        end
        e = floor(Int, log2(max_abs))
        delta = ldexp(1.0, e - (beta - 1))
        Q = trunc.(Int64, R ./ delta)
        @assert maximum(abs, Q) <= B_limit "Slice $s exceeded beta=$beta bound"
        S = Float64.(Q) .* delta
        slices[s] = S
        q_slices[s] = Q
        scales[s] = delta
        R .-= S
    end
    return (slices=slices, q_slices=q_slices, scales=scales, remainder=R)
end

@inline function _garner_table_reconstruct(table, rs::AbstractVector{<:Integer})::Int128
    ms = table.ms
    invP = table.invP
    P_vec = table.P_vec
    acc = UInt128(0)
    @inbounds for k in eachindex(ms)
        m = ms[k]
        r = Int64(mod(rs[k], m))
        acc_m = Int64(acc % UInt128(m))
        u = mod((r - acc_m) * invP[k], m)
        acc += UInt128(u) * P_vec[k]
    end
    P = table.P_tot
    return acc > table.half_P ? -Int128(P - acc) : Int128(acc)
end

"""
    garner_reconstruct_u128(ms::AbstractVector{Int}, rs::AbstractVector{<:Integer}) -> Int128

Fast Garner CRT reconstruction with symmetric-centering into `[-⌊P/2⌋, ⌊P/2⌋]`
avoiding `UInt128` subtraction underflow and `2 * acc` overflow.
"""
function garner_reconstruct_u128(ms::AbstractVector{Int}, rs::AbstractVector{<:Integer})::Int128
    @assert length(ms) == length(rs) "Moduli and residue lengths must match"
    if length(ms) == 15 && ms == GB10_MODULI_15
        return _garner_table_reconstruct(_GARNER_TABLE_15, rs)
    elseif length(ms) == 16 && ms == GB10_MODULI_16
        return _garner_table_reconstruct(_GARNER_TABLE_16, rs)
    end
    P = UInt128(1)
    acc = UInt128(0)
    @inbounds for k in eachindex(ms)
        m = Int64(ms[k])
        r = Int64(mod(rs[k], m))
        acc_m = Int64(acc % UInt128(m))
        P_m = Int64(P % UInt128(m))
        invP = invmod(P_m, m)
        u = Int64(mod(Int128(r - acc_m) * Int128(invP), Int128(m)))
        acc += UInt128(u) * P
        P *= UInt128(m)
    end
    return acc > (P >> 1) ? -Int128(P - acc) : Int128(acc)
end

@inline function _sym_mod(x::Int64, m::Int64)::Int64
    r = mod(x, m)
    half = m >> 1
    return (r > half || (iseven(m) && r == half)) ? r - m : r
end

@inline function _garner_col_reconstruct(table, rem_mat::Array{UInt8, 3}, i::Int, j::Int)::Int128
    ms = table.ms
    invP = table.invP
    P_vec = table.P_vec
    acc = UInt128(0)
    @inbounds for k in eachindex(ms)
        m = ms[k]
        r = rem_mat[k, i, j]
        acc_m = Int64(acc % UInt128(m))
        u = mod((r - acc_m) * invP[k], m)
        acc += UInt128(u) * P_vec[k]
    end
    P = table.P_tot
    return acc > table.half_P ? -Int128(P - acc) : Int128(acc)
end

"""
    crt_dgemm_cpu!(C::Matrix{Float64}, A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64};
                    alpha::Float64=1.0, beta::Float64=0.0, num_moduli::Int=16)

CPU Ozaki-II INT8-channel + Garner CRT GEMM emulator (`num_moduli in (15, 16)`):
- Row/column power-of-2 exponent scaling (zero-row/zero-column safe).
- Adaptive fixed-point quantization `s_bits <= 52`.
- Signed INT8-channel symmetric-modulo reduction (`[-128, 128]`) with bit-exact
  OpenBLAS `Float64` `mul!` accumulation (`K <= 2^38`).
- Fast `UInt128` Garner CRT reconstruction with precomputed `invP` tables and `ldexp` rescaling.
"""
function crt_dgemm_cpu!(C::Matrix{Float64}, A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64};
                        alpha::Float64=1.0, beta::Float64=0.0, num_moduli::Int=16)
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2 "Dimension mismatch: size(A)=$(size(A)), size(B)=$(size(B))"
    @assert size(C) == (M, N) "Output size mismatch: size(C)=$(size(C)), expected ($M, $N)"
    num_moduli in (15, 16) || error("crt_dgemm_cpu! supports num_moduli=15 or 16, got $num_moduli")
    K <= (1 << 38) || error("crt_dgemm_cpu! requires K <= 2^38 for bit-exact Float64 INT8 accumulation, got K=$K")

    if M == 0 || N == 0
        return C
    end
    if K == 0 || alpha == 0.0
        if beta == 0.0
            fill!(C, 0.0)
        else
            C .*= beta
        end
        return C
    end

    table = num_moduli == 16 ? _GARNER_TABLE_16 : _GARNER_TABLE_15
    ms = table.ms
    L = num_moduli

    max_bits = num_moduli == 16 ? 124 : 113
    k_bits = K <= 1 ? 0 : ceil(Int, log2(K))
    s_bits = min(52, fld(max_bits - k_bits - 3, 2))
    @assert s_bits >= 1 "K=$K too large for $num_moduli-modulus CRT"

    eA = Vector{Int}(undef, M)
    @inbounds for i in 1:M
        max_abs = 0.0
        for k in 1:K
            v = abs(A[i, k])
            isfinite(v) || error("crt_dgemm_cpu! encountered non-finite entry in A")
            if v > max_abs
                max_abs = v
            end
        end
        eA[i] = max_abs == 0.0 ? 0 : floor(Int, log2(max_abs))
    end

    eB = Vector{Int}(undef, N)
    @inbounds for j in 1:N
        max_abs = 0.0
        for k in 1:K
            v = abs(B[k, j])
            isfinite(v) || error("crt_dgemm_cpu! encountered non-finite entry in B")
            if v > max_abs
                max_abs = v
            end
        end
        eB[j] = max_abs == 0.0 ? 0 : floor(Int, log2(max_abs))
    end

    qA = Matrix{Int64}(undef, M, K)
    @inbounds for k in 1:K, i in 1:M
        qA[i, k] = round(Int64, ldexp(A[i, k], s_bits - eA[i]))
    end

    qB = Matrix{Int64}(undef, K, N)
    @inbounds for j in 1:N, k in 1:K
        qB[k, j] = round(Int64, ldexp(B[k, j], s_bits - eB[j]))
    end

    rA_f64 = Matrix{Float64}(undef, M, K)
    rB_f64 = Matrix{Float64}(undef, K, N)
    acc_f64 = Matrix{Float64}(undef, M, N)
    # Compression: store residues in UInt8 (all CRT moduli are <= 256) to keep
    # the O(num_moduli * M * N) residue tensor 8x smaller than Int64.
    rem_mat = Array{UInt8, 3}(undef, L, M, N)

    @inbounds for m_idx in 1:L
        m = ms[m_idx]
        for k in 1:K, i in 1:M
            rA_f64[i, k] = Float64(_sym_mod(qA[i, k], m))
        end
        for j in 1:N, k in 1:K
            rB_f64[k, j] = Float64(_sym_mod(qB[k, j], m))
        end
        mul!(acc_f64, rA_f64, rB_f64)
        for j in 1:N, i in 1:M
            rem_mat[m_idx, i, j] = UInt8(mod(round(Int64, acc_f64[i, j]), m))
        end
    end

    shift_base = -2 * s_bits
    if beta == 0.0
        @inbounds for j in 1:N
            eb = eB[j] + shift_base
            for i in 1:M
                val = _garner_col_reconstruct(table, rem_mat, i, j)
                C[i, j] = alpha * ldexp(Float64(val), eA[i] + eb)
            end
        end
    else
        @inbounds for j in 1:N
            eb = eB[j] + shift_base
            for i in 1:M
                val = _garner_col_reconstruct(table, rem_mat, i, j)
                C[i, j] = alpha * ldexp(Float64(val), eA[i] + eb) + beta * C[i, j]
            end
        end
    end
    return C
end

"""
    crt_dgemm_double64_cpu!(C_hi, C_lo, A, B; num_moduli=16)

Exact CPU Ozaki-II CRT matrix multiplication returning a compensated 106-bit
`Double64` pair `(C_hi, C_lo)` extracted directly from the 124-bit `Int128`
Garner CRT reconstruction without intermediate FP64 truncation.
"""
function crt_dgemm_double64_cpu!(
    C_hi::Matrix{Float64},
    C_lo::Matrix{Float64},
    A::AbstractMatrix{Float64},
    B::AbstractMatrix{Float64};
    num_moduli::Int=16,
)
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2 "Dimension mismatch: size(A)=$(size(A)), size(B)=$(size(B))"
    @assert size(C_hi) == (M, N) && size(C_lo) == (M, N)
    @assert num_moduli == 15 || num_moduli == 16 "num_moduli must be 15 or 16, got $num_moduli"

    table = num_moduli == 16 ? _GARNER_TABLE_16 : _GARNER_TABLE_15
    ms = table.ms
    L = num_moduli

    max_bits = num_moduli == 16 ? 124 : 113
    k_bits = K <= 1 ? 0 : ceil(Int, log2(K))
    s_bits = min(52, fld(max_bits - k_bits - 3, 2))
    @assert s_bits >= 1 "K=$K too large for $num_moduli-modulus CRT"

    eA = Vector{Int}(undef, M)
    @inbounds for i in 1:M
        max_abs = 0.0
        for k in 1:K
            v = abs(A[i, k])
            isfinite(v) || error("crt_dgemm_double64_cpu! encountered non-finite entry in A")
            v > max_abs && (max_abs = v)
        end
        eA[i] = max_abs == 0.0 ? 0 : floor(Int, log2(max_abs))
    end

    eB = Vector{Int}(undef, N)
    @inbounds for j in 1:N
        max_abs = 0.0
        for k in 1:K
            v = abs(B[k, j])
            isfinite(v) || error("crt_dgemm_double64_cpu! encountered non-finite entry in B")
            v > max_abs && (max_abs = v)
        end
        eB[j] = max_abs == 0.0 ? 0 : floor(Int, log2(max_abs))
    end

    qA = Matrix{Int64}(undef, M, K)
    @inbounds for k in 1:K, i in 1:M
        qA[i, k] = round(Int64, ldexp(A[i, k], s_bits - eA[i]))
    end
    qB = Matrix{Int64}(undef, K, N)
    @inbounds for j in 1:N, k in 1:K
        qB[k, j] = round(Int64, ldexp(B[k, j], s_bits - eB[j]))
    end

    rA_f64 = Matrix{Float64}(undef, M, K)
    rB_f64 = Matrix{Float64}(undef, K, N)
    acc_f64 = Matrix{Float64}(undef, M, N)
    rem_mat = Array{UInt8, 3}(undef, L, M, N)

    @inbounds for m_idx in 1:L
        m = ms[m_idx]
        for k in 1:K, i in 1:M
            rA_f64[i, k] = Float64(_sym_mod(qA[i, k], m))
        end
        for j in 1:N, k in 1:K
            rB_f64[k, j] = Float64(_sym_mod(qB[k, j], m))
        end
        mul!(acc_f64, rA_f64, rB_f64)
        for j in 1:N, i in 1:M
            rem_mat[m_idx, i, j] = UInt8(mod(round(Int64, acc_f64[i, j]), m))
        end
    end

    shift_base = -2 * s_bits
    @inbounds for j in 1:N
        eb = eB[j] + shift_base
        for i in 1:M
            val = _garner_col_reconstruct(table, rem_mat, i, j)
            hi_i = Float64(val)
            lo_i = Float64(val - Int128(hi_i))
            sh = eA[i] + eb
            C_hi[i, j] = ldexp(hi_i, sh)
            C_lo[i, j] = ldexp(lo_i, sh)
        end
    end
    return (C_hi, C_lo)
end

@inline function _sym_mod_i128(x::Int128, m::Int64)::Int64
    r = Int64(mod(x, Int128(m)))
    return r >= (m >> 1) ? r - m : r
end

function _garner_col_reconstruct_bigint(table, rem_mat::Array{UInt8, 3}, i::Int, j::Int)::BigInt
    ms = table.ms
    invP = table.invP
    P_vec = table.P_vec
    acc = BigInt(rem_mat[1, i, j])
    @inbounds for k in 2:length(ms)
        m = ms[k]
        r = Int64(rem_mat[k, i, j])
        acc_m = Int64(mod(acc, BigInt(m)))
        u = mod((r - acc_m) * invP[k], m)
        acc += BigInt(u) * P_vec[k]
    end
    P = table.P_tot
    return acc > table.half_P ? acc - P : acc
end

"""
    crt_dgemm_dd_cpu!(C_hi, C_lo, A_hi, A_lo, B_hi, B_lo; num_moduli=32)

Exact CPU Ozaki-II 32-modulus CRT matrix multiplication for true 106-bit
`Double64 × Double64 → Double64` inputs `(A_hi + A_lo) * (B_hi + B_lo)`.
Uses `GB10_MODULI_32` (`P > 2^239`), 105-bit row/column fixed-point quantization
onto `Int128`, 32 exact INT8-channel BLAS `dgemm` calls, and `BigInt` Garner CRT
reconstruction back into compensated `(C_hi, C_lo)`.
"""
function crt_dgemm_dd_cpu!(
    C_hi::Matrix{Float64},
    C_lo::Matrix{Float64},
    A_hi::AbstractMatrix{Float64},
    A_lo::AbstractMatrix{Float64},
    B_hi::AbstractMatrix{Float64},
    B_lo::AbstractMatrix{Float64};
    num_moduli::Int=32,
)
    M, K = size(A_hi)
    K2, N = size(B_hi)
    @assert K == K2 "Dimension mismatch: size(A_hi)=$(size(A_hi)), size(B_hi)=$(size(B_hi))"
    @assert size(A_lo) == (M, K) && size(B_lo) == (K, N)
    @assert size(C_hi) == (M, N) && size(C_lo) == (M, N)
    @assert num_moduli == 32 "crt_dgemm_dd_cpu! requires num_moduli=32, got $num_moduli"
    K <= (1 << 26) || error("crt_dgemm_dd_cpu! requires K <= 2^26, got K=$K")

    if M == 0 || N == 0
        return (C_hi, C_lo)
    end
    if K == 0
        fill!(C_hi, 0.0)
        fill!(C_lo, 0.0)
        return (C_hi, C_lo)
    end

    table = _GARNER_TABLE_32
    ms = table.ms
    L = 32

    max_bits = 239
    k_bits = K <= 1 ? 0 : ceil(Int, log2(K))
    s_bits = min(105, fld(max_bits - k_bits - 3, 2))
    @assert s_bits >= 1 "K=$K too large for 32-modulus CRT"

    eA = Vector{Int}(undef, M)
    @inbounds for i in 1:M
        max_abs = 0.0
        for k in 1:K
            v = abs(A_hi[i, k]) + abs(A_lo[i, k])
            isfinite(v) || error("crt_dgemm_dd_cpu! encountered non-finite entry in A")
            v > max_abs && (max_abs = v)
        end
        eA[i] = max_abs == 0.0 ? 0 : floor(Int, log2(max_abs))
    end

    eB = Vector{Int}(undef, N)
    @inbounds for j in 1:N
        max_abs = 0.0
        for k in 1:K
            v = abs(B_hi[k, j]) + abs(B_lo[k, j])
            isfinite(v) || error("crt_dgemm_dd_cpu! encountered non-finite entry in B")
            v > max_abs && (max_abs = v)
        end
        eB[j] = max_abs == 0.0 ? 0 : floor(Int, log2(max_abs))
    end

    qA = Matrix{Int128}(undef, M, K)
    @inbounds for k in 1:K, i in 1:M
        sh = s_bits - eA[i]
        qA[i, k] = round(Int128, ldexp(A_hi[i, k], sh)) + round(Int128, ldexp(A_lo[i, k], sh))
    end
    qB = Matrix{Int128}(undef, K, N)
    @inbounds for j in 1:N, k in 1:K
        sh = s_bits - eB[j]
        qB[k, j] = round(Int128, ldexp(B_hi[k, j], sh)) + round(Int128, ldexp(B_lo[k, j], sh))
    end

    rA_f64 = Matrix{Float64}(undef, M, K)
    rB_f64 = Matrix{Float64}(undef, K, N)
    acc_f64 = Matrix{Float64}(undef, M, N)
    rem_mat = Array{UInt8, 3}(undef, L, M, N)

    @inbounds for m_idx in 1:L
        m = ms[m_idx]
        for k in 1:K, i in 1:M
            rA_f64[i, k] = Float64(_sym_mod_i128(qA[i, k], m))
        end
        for j in 1:N, k in 1:K
            rB_f64[k, j] = Float64(_sym_mod_i128(qB[k, j], m))
        end
        mul!(acc_f64, rA_f64, rB_f64)
        for j in 1:N, i in 1:M
            rem_mat[m_idx, i, j] = UInt8(mod(round(Int64, acc_f64[i, j]), m))
        end
    end

    shift_base = -2 * s_bits
    @inbounds for j in 1:N
        eb = eB[j] + shift_base
        for i in 1:M
            val = _garner_col_reconstruct_bigint(table, rem_mat, i, j)
            hi_i = Float64(val)
            lo_i = Float64(val - BigInt(hi_i))
            sh = eA[i] + eb
            C_hi[i, j] = ldexp(hi_i, sh)
            C_lo[i, j] = ldexp(lo_i, sh)
        end
    end
    return (C_hi, C_lo)
end

"""
    ozaki2_gemm!(C, A, B; alpha=1.0, beta=0.0, num_moduli=16, min_dim=64,
                 backend=:auto, force_ozaki=false)

Unified Ozaki-II GEMM dispatcher supporting `backend in (:auto, :gpu_ozaki2, :cpu_ozaki2, :blas)`.
When `force_ozaki=true` and `backend == :auto`, always routes through Ozaki-II CRT
(GPU for `min(M, N, K) >= min_dim` when `has_gb10_ozaki2()`, CPU `crt_dgemm_cpu!` otherwise).
"""
const _GPU_BUF_LOCK = ReentrantLock()
const _GPU_BUF_CACHE = Dict{Tuple{Int,Int,Int}, Tuple{Any,Any,Any}}()

function _get_gpu_buffers(cuda, M::Int, K::Int, N::Int)
    key = (M, K, N)
    lock(_GPU_BUF_LOCK) do
        buf = get(_GPU_BUF_CACHE, key, nothing)
        if buf === nothing
            dA = Base.invokelatest(cuda.CuMatrix{Float64}, undef, M, K)
            dB = Base.invokelatest(cuda.CuMatrix{Float64}, undef, K, N)
            dC = Base.invokelatest(cuda.CuMatrix{Float64}, undef, M, N)
            buf = (dA, dB, dC)
            _GPU_BUF_CACHE[key] = buf
        end
        return buf
    end
end

function ozaki2_gemm!(C::Matrix{Float64}, A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64};
                      alpha::Float64=1.0, beta::Float64=0.0,
                      num_moduli::Int=16, min_dim::Int=64,
                      backend::Symbol=:auto, force_ozaki::Bool=false)
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2 "Dimension mismatch: size(A)=$(size(A)), size(B)=$(size(B))"
    @assert size(C) == (M, N) "Output size mismatch: size(C)=$(size(C)), expected ($M, $N)"

    if backend == :gpu_ozaki2
        has_gb10_ozaki2() || error("backend=:gpu_ozaki2 requested but GB10 Ozaki-II CUDA library is unavailable")
        cuda = _resolve_cuda()
        nameof(parentmodule(@__MODULE__)) != :Ozaki2 && _install_cuda_methods!(cuda)
        dA, dB, dC = _get_gpu_buffers(cuda, M, K, N)
        Base.invokelatest(copyto!, dA, A)
        Base.invokelatest(copyto!, dB, B)
        beta != 0.0 && Base.invokelatest(copyto!, dC, C)
        Base.invokelatest(crt_dgemm!, dC, dA, dB; alpha=alpha, beta=beta, num_moduli=num_moduli)
        Base.invokelatest(cuda.synchronize)
        Base.invokelatest(copyto!, C, dC)
        return C
    elseif backend == :cpu_ozaki2
        return crt_dgemm_cpu!(C, A, B; alpha=alpha, beta=beta, num_moduli=num_moduli)
    elseif backend == :blas
        return mul!(C, A, B, alpha, beta)
    elseif backend == :auto
        if has_gb10_ozaki2() && min(M, N, K) >= min_dim
            cuda = _resolve_cuda()
            nameof(parentmodule(@__MODULE__)) != :Ozaki2 && _install_cuda_methods!(cuda)
            dA, dB, dC = _get_gpu_buffers(cuda, M, K, N)
            Base.invokelatest(copyto!, dA, A)
            Base.invokelatest(copyto!, dB, B)
            beta != 0.0 && Base.invokelatest(copyto!, dC, C)
            Base.invokelatest(crt_dgemm!, dC, dA, dB; alpha=alpha, beta=beta, num_moduli=num_moduli)
            Base.invokelatest(cuda.synchronize)
            Base.invokelatest(copyto!, C, dC)
            return C
        elseif force_ozaki
            return crt_dgemm_cpu!(C, A, B; alpha=alpha, beta=beta, num_moduli=num_moduli)
        else
            return mul!(C, A, B, alpha, beta)
        end
    else
        error("Unknown Ozaki2 backend: $backend (expected :auto, :gpu_ozaki2, :cpu_ozaki2, or :blas)")
    end
end

"""
    doubled_real_embed(Z::AbstractMatrix{<:Number}) -> Matrix{Float64}

Doubled-real embedding `Φ(Z) = [Re(Z) -Im(Z); Im(Z) Re(Z)]` from `ℂ^{m × n}` into `ℝ^{2m × 2n}`.
"""
function doubled_real_embed(Z::AbstractMatrix{<:Number})::Matrix{Float64}
    m, n = size(Z)
    out = Matrix{Float64}(undef, 2 * m, 2 * n)
    @inbounds for j in 1:n, i in 1:m
        z = Z[i, j]
        re = Float64(real(z))
        im = Float64(imag(z))
        out[i, j] = re
        out[i, n + j] = -im
        out[m + i, j] = im
        out[m + i, n + j] = re
    end
    return out
end

"""
    doubled_real_extract(M_R::AbstractMatrix{Float64}) -> Matrix{ComplexF64}

Extracts the complex matrix `M_R[1:m, 1:n] + im * M_R[(m+1):(2m), 1:n]` from a
`2m × 2n` doubled-real block matrix.
"""
function doubled_real_extract(M_R::AbstractMatrix{Float64})::Matrix{ComplexF64}
    m2, n2 = size(M_R)
    @assert iseven(m2) && iseven(n2) "Expected even dimensions for doubled_real_extract, got $(size(M_R))"
    m = m2 ÷ 2
    n = n2 ÷ 2
    return ComplexF64.(view(M_R, 1:m, 1:n), view(M_R, (m + 1):m2, 1:n))
end

"""
    ozaki2_complex_gemm!(C::Matrix{ComplexF64}, A::AbstractMatrix{ComplexF64}, B::AbstractMatrix{ComplexF64};
                         alpha=1.0, beta=0.0, num_moduli=16, min_dim=64,
                         backend=:auto, force_ozaki=false)

Complex GEMM `C = alpha * A * B + beta * C` via doubled-real `2M × 2N` embedding and `ozaki2_gemm!`.
"""
function ozaki2_complex_gemm!(C::Matrix{ComplexF64}, A::AbstractMatrix{ComplexF64}, B::AbstractMatrix{ComplexF64};
                              alpha::Number=1.0, beta::Number=0.0,
                              num_moduli::Int=16, min_dim::Int=64,
                              backend::Symbol=:auto, force_ozaki::Bool=false)
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2 "Dimension mismatch: size(A)=$(size(A)), size(B)=$(size(B))"
    @assert size(C) == (M, N) "Output size mismatch: size(C)=$(size(C)), expected ($M, $N)"

    A_r = doubled_real_embed(A)
    B_r = doubled_real_embed(B)
    C_r = Matrix{Float64}(undef, 2 * M, 2 * N)
    ozaki2_gemm!(C_r, A_r, B_r;
                 alpha=1.0, beta=0.0,
                 num_moduli=num_moduli, min_dim=min_dim,
                 backend=backend, force_ozaki=force_ozaki)
    P = doubled_real_extract(C_r)
    a_c = ComplexF64(alpha)
    b_c = ComplexF64(beta)
    if b_c == ComplexF64(0.0)
        if a_c == ComplexF64(1.0)
            copyto!(C, P)
        else
            C .= a_c .* P
        end
    else
        C .= a_c .* P .+ b_c .* C
    end
    return C
end

# For standalone `include("ozaki2_julia_bridge.jl")` after `using CUDA`,
# install the CuMatrix methods immediately (when inside `NuclearV2.Ozaki2`,
# `NuclearV2CUDAExt` handles extension method registration).
if nameof(parentmodule(@__MODULE__)) != :Ozaki2
    let cuda_loaded = _find_loaded_cuda()
        if cuda_loaded !== nothing
            _install_cuda_methods!(cuda_loaded)
        end
    end
end

export crt_dgemm!, crt_dgemm_auto!,
       has_gb10_ozaki2,
       GB10_MODULI_15, GB10_MODULI_16, GB10_MODULI_32,
       ozaki1_cantor_slice, garner_reconstruct_u128,
       crt_dgemm_cpu!, crt_dgemm_double64_cpu!, crt_dgemm_dd_cpu!, ozaki2_gemm!,
       doubled_real_embed, doubled_real_extract, ozaki2_complex_gemm!

end # module Ozaki2CRT
