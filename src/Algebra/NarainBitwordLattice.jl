module NarainBitwordLattice

export NarainWordSpec,
       make_narain_spec,
       pack_narain,
       unpack_narain,
       witt_quad,
       hop_n_plus,
       hop_n_minus,
       hop_w_plus,
       hop_w_minus,
       global_sheet_swap,
       axis_sheet_swap,
       elementary_b_shear,
       narain_shell_census,
       verify_narain_bitword_invariants

"""
    NarainWordSpec{U<:Unsigned}

Bit-interleaved Witt-basis packing of Γ^{d,d} into a single unsigned word `U`
(`2 * d * b ≤ 8 * sizeof(U)`).
- Even lane `2r`   (0-based) holds signed two's-complement `n_r ∈ [-2^(b-1), 2^(b-1)-1]`.
- Odd  lane `2r+1` (0-based) holds signed two's-complement `w_r ∈ [-2^(b-1), 2^(b-1)-1]`.
"""
struct NarainWordSpec{U<:Unsigned}
    d::Int
    b::Int
    full_mask::U
    lane_masks::Vector{U}     # length 2d
    comp_masks::Vector{U}     # length 2d
    even_mask::U              # all n lanes
    odd_mask::U               # all w lanes
end

function make_narain_spec(::Type{U}, d::Int, b::Int) where {U<:Unsigned}
    D = 2 * d
    bits = D * b
    @assert d ≥ 1 && b ≥ 2 && bits ≤ 8 * sizeof(U)
    full_mask = (bits == 8 * sizeof(U)) ? typemax(U) : ((U(1) << bits) - U(1))
    base0 = zero(U)
    for k in 0:(b-1)
        base0 |= (U(1) << (D * k))
    end
    lane_masks = [base0 << r for r in 0:(D-1)]
    comp_masks = [full_mask & ~m for m in lane_masks]
    even_mask = reduce(|, (lane_masks[2r - 1] for r in 1:d); init = zero(U))
    odd_mask  = reduce(|, (lane_masks[2r]     for r in 1:d); init = zero(U))
    return NarainWordSpec{U}(d, b, full_mask, lane_masks, comp_masks, even_mask, odd_mask)
end

@inline function _encode_signed(::Type{U}, x::Int, b::Int)::U where {U<:Unsigned}
    mask_b = (U(1) << b) - U(1)
    return reinterpret(U, convert(signed(U), x)) & mask_b
end

@inline function _decode_signed(u::U, b::Int)::Int where {U<:Unsigned}
    shift = 8 * sizeof(Int) - b
    return (reinterpret(Int, u % UInt) << shift) >> shift
end

function pack_narain(spec::NarainWordSpec{U}, n::AbstractVector{<:Integer},
                     w::AbstractVector{<:Integer})::U where {U<:Unsigned}
    @assert length(n) == spec.d && length(w) == spec.d
    D = 2 * spec.d
    word = zero(U)
    for r in 0:(spec.d-1)
        un = _encode_signed(U, Int(n[r + 1]), spec.b)
        uw = _encode_signed(U, Int(w[r + 1]), spec.b)
        for k in 0:(spec.b-1)
            if ((un >> k) & U(1)) != 0
                word |= (U(1) << (D * k + 2r))
            end
            if ((uw >> k) & U(1)) != 0
                word |= (U(1) << (D * k + 2r + 1))
            end
        end
    end
    return word
end

function unpack_narain(spec::NarainWordSpec{U}, word::U) where {U<:Unsigned}
    D = 2 * spec.d
    n = zeros(Int, spec.d)
    w = zeros(Int, spec.d)
    for r in 0:(spec.d-1)
        un = zero(U)
        uw = zero(U)
        for k in 0:(spec.b-1)
            if ((word >> (D * k + 2r)) & U(1)) != 0
                un |= (U(1) << k)
            end
            if ((word >> (D * k + 2r + 1)) & U(1)) != 0
                uw |= (U(1) << k)
            end
        end
        n[r + 1] = _decode_signed(un, spec.b)
        w[r + 1] = _decode_signed(uw, spec.b)
    end
    return n, w
end

function witt_quad(spec::NarainWordSpec{U}, word::U)::Int where {U<:Unsigned}
    n, w = unpack_narain(spec, word)
    return sum(n[r] * w[r] for r in 1:spec.d)
end

"""O(1) dilated hop on lane `idx` (1-based in 1:2d)."""
@inline function _hop_lane_plus(spec::NarainWordSpec{U}, word::U, idx::Int)::U where {U<:Unsigned}
    m = spec.lane_masks[idx]
    c = spec.comp_masks[idx]
    return (((word | c) + (U(1) << (idx - 1))) & m) | (word & c)
end

@inline function _hop_lane_minus(spec::NarainWordSpec{U}, word::U, idx::Int)::U where {U<:Unsigned}
    m = spec.lane_masks[idx]
    c = spec.comp_masks[idx]
    return (((word & m) - (U(1) << (idx - 1))) & m) | (word & c)
end

@inline hop_n_plus(spec::NarainWordSpec{U}, word::U, r::Int) where {U}  = _hop_lane_plus(spec, word, 2r - 1)
@inline hop_n_minus(spec::NarainWordSpec{U}, word::U, r::Int) where {U} = _hop_lane_minus(spec, word, 2r - 1)
@inline hop_w_plus(spec::NarainWordSpec{U}, word::U, r::Int) where {U}  = _hop_lane_plus(spec, word, 2r)
@inline hop_w_minus(spec::NarainWordSpec{U}, word::U, r::Int) where {U} = _hop_lane_minus(spec, word, 2r)

"""O(1) global O(d,d;ℤ) sheet swap `(n, w) ↦ (w, n)` directly on the packed word."""
@inline function global_sheet_swap(spec::NarainWordSpec{U}, word::U)::U where {U<:Unsigned}
    return ((word & spec.even_mask) << 1) | ((word & spec.odd_mask) >> 1)
end

"""O(1) single-axis O(d,d;ℤ) swap `(n_r, w_r) ↦ (w_r, n_r)` directly on the packed word."""
@inline function axis_sheet_swap(spec::NarainWordSpec{U}, word::U, r::Int)::U where {U<:Unsigned}
    mn = spec.lane_masks[2r - 1]
    mw = spec.lane_masks[2r]
    keep = word & ~(mn | mw)
    return keep | ((word & mn) << 1) | ((word & mw) >> 1)
end

@inline function _dilated_add_lane(spec::NarainWordSpec{U}, word::U,
                                   dst_idx::Int, src_idx::Int, sign::Int)::U where {U<:Unsigned}
    m_dst = spec.lane_masks[dst_idx]
    c_dst = spec.comp_masks[dst_idx]
    m_src = spec.lane_masks[src_idx]
    src_aligned = dst_idx ≥ src_idx ? ((word & m_src) << (dst_idx - src_idx)) :
                                      ((word & m_src) >> (src_idx - dst_idx))
    if sign > 0
        updated = (((word | c_dst) + src_aligned) & m_dst)
    else
        updated = (((word & m_dst) - src_aligned) & m_dst)
    end
    return updated | (word & c_dst)
end

"""
    elementary_b_shear(spec, word, i, j)

Exact O(d,d;ℤ) skew-symmetric B-shear `(n_i, n_j) ↦ (n_i + w_j, n_j - w_i)` (i ≠ j)
executed directly on the packed Morton bitword via dilated arithmetic.
"""
function elementary_b_shear(spec::NarainWordSpec{U}, word::U, i::Int, j::Int)::U where {U<:Unsigned}
    @assert i ≠ j && 1 ≤ i ≤ spec.d && 1 ≤ j ≤ spec.d
    w1 = _dilated_add_lane(spec, word, 2i - 1, 2j, +1)
    w2 = _dilated_add_lane(spec, w1,   2j - 1, 2i, -1)
    return w2
end

"""Count lattice points by Witt quadratic shell `Q(n, w)` inside `[-R, R]^d × [-R, R]^d`."""
function narain_shell_census(spec::NarainWordSpec{U}, R::Int) where {U<:Unsigned}
    @assert R < (1 << (spec.b - 1))
    counts = Dict{Int, Int}()
    rng = -R:R
    for n_tup in Iterators.product(ntuple(_ -> rng, spec.d)...),
        w_tup in Iterators.product(ntuple(_ -> rng, spec.d)...)
        W = pack_narain(spec, collect(n_tup), collect(w_tup))
        q = witt_quad(spec, W)
        counts[q] = get(counts, q, 0) + 1
    end
    return counts
end

"""Certify all Lean-proved Narain bitword invariants on a concrete lattice point."""
function verify_narain_bitword_invariants(spec::NarainWordSpec{U}, n::Vector{Int}, w::Vector{Int}) where {U<:Unsigned}
    W = pack_narain(spec, n, w)
    q0 = witt_quad(spec, W)
    W_swap = global_sheet_swap(spec, W)
    pL, pR = n .+ w, n .- w
    return (
        roundtrip_ok       = unpack_narain(spec, W) == (n, w),
        swap_involutive    = global_sheet_swap(spec, W_swap) == W,
        swap_preserves_Q   = witt_quad(spec, W_swap) == q0,
        axis1_preserves_Q  = witt_quad(spec, axis_sheet_swap(spec, W, 1)) == q0,
        bshear_preserves_Q = spec.d ≥ 2 ? (witt_quad(spec, elementary_b_shear(spec, W, 1, 2)) == q0) : true,
        hop_n1_delta_ok    = witt_quad(spec, hop_n_plus(spec, W, 1)) == q0 + w[1],
        split_sig_ok       = sum(pL .^ 2) - sum(pR .^ 2) == 4 * q0,
    )
end

end # module
