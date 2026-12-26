module CantorBitwordLattice

export MortonWordSpec,
       make_morton_spec,
       pack_morton,
       unpack_morton,
       hop_plus,
       hop_minus,
       sheet_swap,
       row_hop_plus,
       row_hop_minus,
       swar_torus_add,
       lattice_laplacian_apply!

"""
    MortonWordSpec

Bit-interleaved packing of `d` axes of `b` bits each into a single `UInt64`
(`d * b ≤ 64`). Axis `r` (0-based) occupies bit positions `r, r+d, ..., r+(b-1)d`.
"""
struct MortonWordSpec
    d::Int
    b::Int
    full_mask::UInt64
    lane_masks::Vector{UInt64}
    comp_masks::Vector{UInt64}
    even_mask::UInt64
    odd_mask::UInt64
end

function make_morton_spec(d::Int, b::Int)
    @assert d ≥ 1 && b ≥ 1 && d * b ≤ 64
    full_mask = (d * b == 64) ? typemax(UInt64) : ((UInt64(1) << (d * b)) - UInt64(1))
    base0 = UInt64(0)
    for k in 0:(b-1)
        base0 |= (UInt64(1) << (d * k))
    end
    lane_masks = [base0 << r for r in 0:(d-1)]
    comp_masks = [full_mask & ~m for m in lane_masks]
    even_mask = reduce(|, (lane_masks[r] for r in 1:2:d); init = UInt64(0))
    odd_mask  = reduce(|, (lane_masks[r] for r in 2:2:d); init = UInt64(0))
    return MortonWordSpec(d, b, full_mask, lane_masks, comp_masks, even_mask, odd_mask)
end

function pack_morton(spec::MortonWordSpec, coords::AbstractVector{<:Integer})::UInt64
    @assert length(coords) == spec.d
    w = UInt64(0)
    mask_b = (UInt64(1) << spec.b) - UInt64(1)
    for r in 0:(spec.d-1)
        x = UInt64(coords[r + 1]) & mask_b
        for k in 0:(spec.b-1)
            if ((x >> k) & UInt64(1)) != 0
                w |= (UInt64(1) << (spec.d * k + r))
            end
        end
    end
    return w
end

function unpack_morton(spec::MortonWordSpec, w::UInt64)::Vector{Int}
    coords = zeros(Int, spec.d)
    for r in 0:(spec.d-1)
        x = 0
        for k in 0:(spec.b-1)
            if ((w >> (spec.d * k + r)) & UInt64(1)) != 0
                x |= (1 << k)
            end
        end
        coords[r + 1] = x
    end
    return coords
end

"""O(1) forward hop along axis `r` (1-based) on the packed word—zero unpacking."""
@inline function hop_plus(spec::MortonWordSpec, w::UInt64, r::Int)::UInt64
    mr = spec.lane_masks[r]
    cr = spec.comp_masks[r]
    step = UInt64(1) << (r - 1)
    return (((w | cr) + step) & mr) | (w & cr)
end

"""O(1) backward hop along axis `r` (1-based) on the packed word—zero unpacking."""
@inline function hop_minus(spec::MortonWordSpec, w::UInt64, r::Int)::UInt64
    mr = spec.lane_masks[r]
    cr = spec.comp_masks[r]
    step = UInt64(1) << (r - 1)
    return (((w & mr) - step) & mr) | (w & cr)
end

"""O(1) symmetric sheet-swap involution on an even-`d` split word: (x_even, x_odd) ↔ (x_odd, x_even)."""
@inline function sheet_swap(spec::MortonWordSpec, w::UInt64)::UInt64
    @assert iseven(spec.d)
    return ((w & spec.even_mask) << 1) | ((w & spec.odd_mask) >> 1)
end

"""Row-of-bitwords hop for dimension D = spec.d * length(row), axis `ax` (1-based)."""
function row_hop_plus(spec::MortonWordSpec, row::NTuple{K, UInt64}, ax::Int) where {K}
    blk, r = divrem(ax - 1, spec.d)
    w_new = hop_plus(spec, row[blk + 1], r + 1)
    return ntuple(i -> i == blk + 1 ? w_new : row[i], Val(K))
end

function row_hop_minus(spec::MortonWordSpec, row::NTuple{K, UInt64}, ax::Int) where {K}
    blk, r = divrem(ax - 1, spec.d)
    w_new = hop_minus(spec, row[blk + 1], r + 1)
    return ntuple(i -> i == blk + 1 ? w_new : row[i], Val(K))
end

"""
    swar_torus_add(d, b, w, v) -> UInt64

Simultaneous SWAR torus addition `(x + v) mod 2^b` across all `d` contiguous
`b`-bit lanes packed into a single `UInt64` (`d * b ≤ 64`) with zero inter-lane carry aliasing.
"""
@inline function swar_torus_add(d::Int, b::Int, w::UInt64, v::UInt64)::UInt64
    @assert d ≥ 1 && b ≥ 1 && d * b ≤ 64
    full_mask = (d * b == 64) ? typemax(UInt64) : ((UInt64(1) << (d * b)) - UInt64(1))
    m_hi = UInt64(0)
    for r in 0:(d - 1)
        m_hi |= UInt64(1) << (r * b + b - 1)
    end
    m_lo = full_mask & ~m_hi
    return (((w & m_lo) + (v & m_lo)) ⊻ ((w ⊻ v) & m_hi)) & full_mask
end

"""
    lattice_laplacian_apply!(y, spec, x)

Apply the discrete hopping / graph Laplacian `(Δx)(w) = ∑_{r=1}^d (x[hop⁺_r(w)] + x[hop⁻_r(w)] - 2 x[w])`
directly on Morton-packed latent addresses `w ∈ 0:(2^(d*b)-1)` with zero coordinate unpacking.
"""
function lattice_laplacian_apply!(y::AbstractVector{T}, spec::MortonWordSpec,
                                  x::AbstractVector{T}) where {T}
    @assert spec.d * spec.b < Sys.WORD_SIZE - 1 "State vector size 2^(d*b) must fit in Int"
    N = length(x)
    @assert length(y) == N && N == (1 << (spec.d * spec.b))
    @inbounds for idx in 0:(N-1)
        w = UInt64(idx)
        acc = -T(2 * spec.d) * x[idx + 1]
        for r in 1:spec.d
            wp = Int(hop_plus(spec, w, r)) + 1
            wm = Int(hop_minus(spec, w, r)) + 1
            acc += x[wp] + x[wm]
        end
        y[idx + 1] = acc
    end
    return y
end

end # module
