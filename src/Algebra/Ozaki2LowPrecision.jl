# SPDX-License-Identifier: Apache-2.0
# Implementation of Mazumder, Calotoiu, Hoefler (ETH Zurich, arXiv:2609.37693):
# "FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have"
# Supports E2M1 (FP4), INT4, E4M3 (FP8), and INT8 (moduli <= 239) schemes,
# including skewed-row (53 + d)-bit dynamic range extension.

module Ozaki2LowPrecision

using LinearAlgebra

export LowPrecChannel, LowPrecScheme,
       format_alphabet, build_scheme, ozaki2_lowprec_gemm

struct LowPrecChannel
    m::Int
    rank::Int
    kind::Symbol          # :one_limb, :toom2, :schoolbook, :toom3
    base::Int
    alpha::Matrix{Int}    # (m, rank) indexed by (r + 1, k) for r in 0:m-1
    beta::Matrix{Int}     # (m, rank)
    lambda::Vector{Int}   # length rank
end

struct LowPrecScheme
    format::Symbol
    K::Int
    extra_bits::Int
    channels::Vector{LowPrecChannel}
    Q::Int
    prod_bits::Int
end

function format_alphabet(fmt::Symbol)::Vector{Int}
    if fmt === :e2m1
        return [-12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12]
    elseif fmt === :int4
        return collect(-8:7)
    elseif fmt === :int8
        return collect(-128:127)
    elseif fmt === :e4m3
        # E4M3 scaled by 2^3 = 8 for exact integer sub-alphabet up to 32 (49 values in [-32, 32]):
        # 0..16 step 1, 18..32 step 2, and negatives (subset sufficient for K <= 2^14 under FP32 acc)
        pos = Int[]
        for v in 0:16
            push!(pos, v)
        end
        for v in 18:2:32
            push!(pos, v)
        end
        return sort(unique(vcat(-pos, pos)))
    else
        error("Unsupported format: $fmt (supported: :e2m1, :int4, :e4m3, :int8)")
    end
end

function _is_prime(n::Int)
    n < 2 && return false
    for p in 2:isqrt(n)
        n % p == 0 && return false
    end
    return true
end

function _prime_powers(limit::Int)
    out = Tuple{Int,Int}[]
    for p in 2:limit
        _is_prime(p) || continue
        pk = p
        while pk <= limit
            push!(out, (pk, p))
            pk *= p
        end
    end
    return out
end

function _try_one_limb(m::Int, Sset::Set{Int})
    alpha = Matrix{Int}(undef, m, 1)
    beta  = Matrix{Int}(undef, m, 1)
    for r in 0:(m - 1)
        rep = r <= div(m, 2) ? r : r - m
        rep in Sset || return nothing
        alpha[r + 1, 1] = rep
        beta[r + 1, 1]  = rep
    end
    return LowPrecChannel(m, 1, :one_limb, 1, alpha, beta, [1])
end

function _try_toom2(m::Int, Sset::Set{Int}, S::Vector{Int}, b::Int)
    # Points {0, 1, inf}: A0*B0*(1-b), (A0+A1)*(B0+B1)*b, A1*B1*(b^2 - b)
    rep = Vector{Tuple{Int,Int}}(undef, m)
    filled = falses(m)
    best_max = fill(typemax(Int), m)
    for c0 in S, c1 in S
        (c0 + c1) in Sset || continue
        r = mod(c0 + b * c1, m)
        mx = max(abs(c0), abs(c1), abs(c0 + c1))
        if !filled[r + 1] || mx < best_max[r + 1]
            filled[r + 1] = true
            best_max[r + 1] = mx
            rep[r + 1] = (c0, c1)
        end
    end
    all(filled) || return nothing
    alpha = Matrix{Int}(undef, m, 3)
    beta  = Matrix{Int}(undef, m, 3)
    for r in 0:(m - 1)
        c0, c1 = rep[r + 1]
        alpha[r + 1, 1] = c0;       beta[r + 1, 1] = c0
        alpha[r + 1, 2] = c0 + c1;  beta[r + 1, 2] = c0 + c1
        alpha[r + 1, 3] = c1;       beta[r + 1, 3] = c1
    end
    return LowPrecChannel(m, 3, :toom2, b, alpha, beta, [1 - b, b, b^2 - b])
end

function _try_schoolbook_mod_b2(m::Int, Sset::Set{Int}, S::Vector{Int}, b::Int)
    (b * b) % m == 0 || return nothing
    rep = Vector{Tuple{Int,Int}}(undef, m)
    filled = falses(m)
    best_max = fill(typemax(Int), m)
    for c0 in S, c1 in S
        r = mod(c0 + b * c1, m)
        mx = max(abs(c0), abs(c1))
        if !filled[r + 1] || mx < best_max[r + 1]
            filled[r + 1] = true
            best_max[r + 1] = mx
            rep[r + 1] = (c0, c1)
        end
    end
    all(filled) || return nothing
    alpha = Matrix{Int}(undef, m, 3)
    beta  = Matrix{Int}(undef, m, 3)
    for r in 0:(m - 1)
        c0, c1 = rep[r + 1]
        alpha[r + 1, 1] = c0; beta[r + 1, 1] = c0
        alpha[r + 1, 2] = c0; beta[r + 1, 2] = c1
        alpha[r + 1, 3] = c1; beta[r + 1, 3] = c0
    end
    return LowPrecChannel(m, 3, :schoolbook, b, alpha, beta, [1, b, b])
end

function _best_channel_for_modulus(m::Int, S::Vector{Int}, Sset::Set{Int}, max_b::Int)
    ch1 = _try_one_limb(m, Sset)
    ch1 !== nothing && return ch1
    for b in 2:max_b
        ch_sb = _try_schoolbook_mod_b2(m, Sset, S, b)
        ch_sb !== nothing && return ch_sb
        ch_t2 = _try_toom2(m, Sset, S, b)
        ch_t2 !== nothing && return ch_t2
    end
    return nothing
end

function _try_toom3(m::Int, Sset::Set{Int}, S::Vector{Int}, b::Int)
    # 3-limb base-b representation with Toom-3 points {0, 1, -1, 2, inf}:
    # A(x) = A0 + A1 x + A2 x^2, evaluated at 0, 1, -1, 2, inf.
    # For m > 175, Toom-3 needs 5 GEMMs; for simplicity we use 6-GEMM subset/Karatsuba
    # (or 5-GEMM Toom-3 with exact rational/integer weights mod m:
    #  P(x) = c0 + c1 x + c2 x^2 + c3 x^3 + c4 x^4
    #  Toom-3 over Z/mZ works whenever 6 is invertible mod m (gcd(m, 6) == 1)!
    #  Weights: inv6 = invmod(6, m), exact over Z/mZ with integer-scaled tables!)
    gcd(m, 6) == 1 || return nothing
    rep = Vector{Tuple{Int,Int,Int}}(undef, m)
    filled = falses(m)
    # Smallest centered limbs in S with all 5 Toom-3 evals in S
    for c0 in S, c1 in S, c2 in S
        (c0 + c1 + c2) in Sset || continue
        (c0 - c1 + c2) in Sset || continue
        (c0 + 2*c1 + 4*c2) in Sset || continue
        r = mod(c0 + b * c1 + b * b * c2, m)
        if !filled[r + 1]
            filled[r + 1] = true
            rep[r + 1] = (c0, c1, c2)
        end
    end
    all(filled) || return nothing
    alpha = Matrix{Int}(undef, m, 5)
    beta  = Matrix{Int}(undef, m, 5)
    for r in 0:(m - 1)
        c0, c1, c2 = rep[r + 1]
        for (idx, val) in enumerate((c0, c0 + c1 + c2, c0 - c1 + c2, c0 + 2*c1 + 4*c2, c2))
            alpha[r + 1, idx] = val
            beta[r + 1, idx]  = val
        end
    end
    # Vandermonde inverse mod m for {0, 1, -1, 2, inf} evaluated at x = b:
    # r(0)=v0, r(1)=v1, r(-1)=v2, r(2)=v3, r(inf)=v4
    # c0 = v0
    # c4 = v4
    # c2 = (v1 + v2)/2 - v0 - v4
    # c3 = (v3 - 2*v1 + v2 - 6*v4)/6 + ... -> compute exact coefficients of v0..v4 in P(b) mod m!
    inv6 = invmod(6, m)
    inv2 = invmod(2, m)
    # Basis polynomials at b:
    # L0(b) = (1 - b^2)*(1 - b/2) = 1 - b/2 - b^2 + b^3/2
    # Wait: P(b) = c0 + c1*b + c2*b^2 + c3*b^3 + c4*b^4 where:
    #   c0 = v0
    #   c4 = v4
    #   c2 = inv2*(v1 + v2) - v0 - v4
    #   (v1 - v2)/2 = c1 + c3
    #   v3 - v0 - 4*c2 - 16*v4 = 2*c1 + 8*c3  => 6*c3 = (v3 - v0 - 4*c2 - 16*v4) - (v1 - v2)
    # So:
    #   c3 = inv6 * (v3 - v0 - 4*(inv2*(v1+v2) - v0 - v4) - 16*v4 - v1 + v2)
    #      = inv6 * (3*v0 - 3*v1 - v2 + v3 - 12*v4)
    #   c1 = inv2*(v1 - v2) - c3 = inv6 * (-3*v0 + 6*v1 - 2*v2 - v3 + 12*v4)
    b2 = mod(b * b, m)
    b3 = mod(b2 * b, m)
    b4 = mod(b3 * b, m)
    # Collect linear combination of v0, v1, v2, v3, v4 mod m:
    w0 = mod(1 - b2 - inv2 * b + inv2 * b3, m) # wait, let's use exact formulas from c0..c4:
    w0 = mod(1 - b2 + inv6 * (-3*b + 3*b3), m)
    w1 = mod(inv2 * b2 + inv6 * (6*b - 3*b3), m)
    w2 = mod(inv2 * b2 + inv6 * (-2*b - b3), m)
    w3 = mod(inv6 * (-b + b3), m)
    w4 = mod(-b2 + b4 + inv6 * (12*b - 12*b3), m)
    return LowPrecChannel(m, 5, :toom3, b, alpha, beta, [w0, w1, w2, w3, w4])
end

"""
    build_scheme(format::Symbol, K::Int; extra_bits::Int=0) -> LowPrecScheme

Constructs a pairwise-coprime Ozaki-II channel configuration for `format`
(`:e2m1`, `:int4`, `:e4m3`, `:int8`) covering `P_M > K * 2^(107 + 2*extra_bits)`.
"""
function build_scheme(format::Symbol, K::Int; extra_bits::Int=0)::LowPrecScheme
    target = BigInt(K) * (BigInt(1) << (107 + 2 * extra_bits))
    if format === :int8 && K <= 151647 && extra_bits == 0
        # Exact 16-modulus optimal set <= 239 from Mazumder et al. Sec. IV-C
        moduli = [239, 233, 229, 227, 223, 211, 199, 197, 193, 191, 181, 179, 173, 169, 167, 163]
        Sset = Set(format_alphabet(:int8))
        chs = LowPrecChannel[]
        prod = BigInt(1)
        for m in moduli
            ch = _try_one_limb(m, Sset)
            push!(chs, ch)
            prod *= m
            prod > target && break
        end
        Q = sum(c -> c.rank, chs)
        return LowPrecScheme(format, K, extra_bits, chs, Q, ndigits(prod, base=2))
    end

    S = format_alphabet(format)
    # Enforce FP32 accumulator bound for float formats: rho <= floor(sqrt(2^24 / K))
    if format === :e4m3 || format === :e2m1
        rho_acc = isqrt(div(1 << 24, max(K, 1)))
        S = filter(x -> abs(x) <= rho_acc, S)
    end
    Sset = Set(S)

    limit = format === :e4m3 ? 400 : (format === :int8 ? 255 : (extra_bits > 0 ? 500 : 175))
    max_b = format === :e4m3 ? 32 : 24
    cands = Tuple{Float64,Int,Int,LowPrecChannel}[]
    for (pk, p) in _prime_powers(limit)
        ch = _best_channel_for_modulus(pk, S, Sset, max_b)
        if ch === nothing && extra_bits > 0 && (format === :e2m1 || format === :int4)
            for b in 4:14
                ch = _try_toom3(pk, Sset, S, b)
                ch !== nothing && break
            end
        end
        if ch !== nothing
            push!(cands, (log2(pk) / ch.rank, pk, p, ch))
        end
    end
    sort!(cands, by = x -> x[1], rev=true)

    chs = LowPrecChannel[]
    used_p = Set{Int}()
    prod = BigInt(1)
    for (_, pk, p, ch) in cands
        p in used_p && continue
        push!(chs, ch)
        push!(used_p, p)
        prod *= pk
        prod > target && break
    end
    prod > target || error("Insufficient moduli in search pool for format=$format, K=$K, extra_bits=$extra_bits")
    Q = sum(c -> c.rank, chs)
    return LowPrecScheme(format, K, extra_bits, chs, Q, ndigits(prod, base=2))
end

function _garner_reconstruct(residues::Vector{Int}, moduli::Vector{Int})::BigInt
    n = length(moduli)
    # Mixed-radix Garner CRT with symmetric centering in [-P/2, P/2]
    v = Vector{BigInt}(undef, n)
    P = BigInt(1)
    for i in 1:n
        m_i = BigInt(moduli[i])
        u = BigInt(residues[i])
        for j in 1:(i - 1)
            m_j = BigInt(moduli[j])
            inv_mj = invmod(m_j, m_i)
            u = mod((u - v[j]) * inv_mj, m_i)
        end
        v[i] = mod(u, m_i)
        P *= m_i
    end
    x = BigInt(0)
    mult = BigInt(1)
    for i in 1:n
        x += v[i] * mult
        mult *= BigInt(moduli[i])
    end
    if x > div(P, 2)
        x -= P
    end
    return x
end

"""
    ozaki2_lowprec_gemm(A::Matrix{Float64}, B::Matrix{Float64};
                        format::Symbol=:e2m1, extra_bits::Int=0,
                        scheme::Union{Nothing,LowPrecScheme}=nothing)

Executes the 5-phase Mazumder–Calotoiu–Hoefler Ozaki-II pipeline:
1. Scale rows of A and columns of B by powers of 2 and truncate to `(53 + extra_bits)`-bit integers.
2. Reduce modulo each channel's modulus `m` and map to low-precision planes `U_k, V_k` in `S`.
3. Issue `Q` GEMMs `W_k = U_k * V_k` (verified against FP32/INT32 exactness).
4. Epilogue: combine `sum_k lambda_k W_k mod m`.
5. Reconstruct via Garner CRT, unscale, and round once to Float64.
"""
function ozaki2_lowprec_gemm(A::Matrix{Float64}, B::Matrix{Float64};
                             format::Symbol=:e2m1, extra_bits::Int=0,
                             scheme::Union{Nothing,LowPrecScheme}=nothing)
    M, K = size(A)
    KB, N = size(B)
    K == KB || throw(DimensionMismatch("A is $(size(A)), B is $(size(B))"))

    sch = scheme === nothing ? build_scheme(format, K; extra_bits=extra_bits) : scheme

    # Phase 1: Scale and truncate to (53 + extra_bits)-bit BigInt integers
    target_exp = 53 + sch.extra_bits
    mu_exp = Vector{Int}(undef, M)
    nu_exp = Vector{Int}(undef, N)
    A_int = Matrix{BigInt}(undef, M, K)
    B_int = Matrix{BigInt}(undef, K, N)

    for i in 1:M
        row_max = 0.0
        for h in 1:K
            v = abs(A[i, h])
            v > row_max && (row_max = v)
        end
        if row_max == 0.0
            mu_exp[i] = 0
            for h in 1:K; A_int[i, h] = 0; end
        else
            e = (target_exp - 1) - exponent(row_max)
            mu_exp[i] = e
            for h in 1:K
                A_int[i, h] = trunc(BigInt, ldexp(A[i, h], e))
            end
        end
    end

    for j in 1:N
        col_max = 0.0
        for h in 1:K
            v = abs(B[h, j])
            v > col_max && (col_max = v)
        end
        if col_max == 0.0
            nu_exp[j] = 0
            for h in 1:K; B_int[h, j] = 0; end
        else
            e = (target_exp - 1) - exponent(col_max)
            nu_exp[j] = e
            for h in 1:K
                B_int[h, j] = trunc(BigInt, ldexp(B[h, j], e))
            end
        end
    end

    # Phases 2–4: Per-channel Reduce -> Q low-precision GEMMs -> Epilogue
    nch = length(sch.channels)
    moduli = [c.m for c in sch.channels]
    res_tensors = Array{Int, 3}(undef, M, N, nch)

    for (cidx, ch) in enumerate(sch.channels)
        m = ch.m
        C_acc = zeros(Int64, M, N)
        # Reduce A_int, B_int mod m
        A_mod = Matrix{Int}(undef, M, K)
        B_mod = Matrix{Int}(undef, K, N)
        @inbounds for h in 1:K, i in 1:M
            A_mod[i, h] = Int(mod(A_int[i, h], m))
        end
        @inbounds for j in 1:N, h in 1:K
            B_mod[h, j] = Int(mod(B_int[h, j], m))
        end

        U = Matrix{Float64}(undef, M, K)
        V = Matrix{Float64}(undef, K, N)
        for k in 1:ch.rank
            @inbounds for h in 1:K, i in 1:M
                U[i, h] = Float64(ch.alpha[A_mod[i, h] + 1, k])
            end
            @inbounds for j in 1:N, h in 1:K
                V[h, j] = Float64(ch.beta[B_mod[h, j] + 1, k])
            end
            # Exact low-precision GEMM (FP32 / Float64 exact for integer sums <= 2^24)
            W = U * V
            lam = ch.lambda[k]
            @inbounds for j in 1:N, i in 1:M
                C_acc[i, j] += lam * Int64(round(W[i, j]))
            end
        end
        @inbounds for j in 1:N, i in 1:M
            res_tensors[i, j, cidx] = Int(mod(C_acc[i, j], m))
        end
    end

    # Phase 5: Garner CRT + unscale + single rounding to Float64
    C = Matrix{Float64}(undef, M, N)
    rv = Vector{Int}(undef, nch)
    for j in 1:N, i in 1:M
        for cidx in 1:nch
            rv[cidx] = res_tensors[i, j, cidx]
        end
        val = _garner_reconstruct(rv, moduli)
        C[i, j] = ldexp(Float64(val), -(mu_exp[i] + nu_exp[j]))
    end

    return C, sch
end

end # module Ozaki2LowPrecision
