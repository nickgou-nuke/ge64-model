module LeechGolayNarain

using LinearAlgebra
using ..NarainBitwordLattice

export CONWAY_WEYL_26,
       Leech24Point,
       is_weyl_null,
       encode_golay,
       is_in_golay,
       is_in_leech,
       null_shear_project,
       test_leech_conway_roundtrip

const CONWAY_WEYL_26 = vcat(collect(0:24), [70])

function is_weyl_null()::Bool
    spatial_sum = sum(CONWAY_WEYL_26[1:25] .^ 2)
    time_sq = CONWAY_WEYL_26[26]^2
    return spatial_sum == time_sq && spatial_sum == 4900
end

# Extended Binary Golay Code G₂₄ Generator Matrix (I₁₂ | B₁₂)
const GOLAY_B12 = UInt32[
    0x08eb, 0x01d7, 0x03af, 0x075e, 0x0ebd, 0x0d7b,
    0x0af7, 0x05ef, 0x0bde, 0x07bd, 0x0f7a, 0x0ef5
]

"""Pack a 12-bit message into a 24-bit Golay codeword in a single UInt32."""
function encode_golay(msg12::UInt16)::UInt32
    @assert msg12 < 0x1000
    codeword = UInt32(msg12)
    parity = UInt32(0)
    for i in 0:11
        if ((msg12 >> i) & 1) != 0
            parity ⊻= GOLAY_B12[i + 1]
        end
    end
    return codeword | (parity << 12)
end

"""Check if a 24-bit word is a valid Golay codeword."""
function is_in_golay(word24::UInt32)::Bool
    msg12 = UInt16(word24 & 0x0fff)
    return encode_golay(msg12) == (word24 & 0x00ffffff)
end

struct Leech24Point
    packed::UInt128
end

"""
    is_in_leech(coords::Vector{Int}) -> Bool

Exact Conway–Sloane Construction B check for `coords ∈ √8 · Λ₂₄`:
- All coordinates have the same parity `m ∈ {0, 1}`,
- `(coords .- m) .÷ 2 mod 2 ∈ G₂₄`, and
- `sum(coords) ≡ 4 * m (mod 8)`.
Under this scaling, the minimal non-zero squared norm is `32 = 8 * 4` (no roots).
"""
function is_in_leech(coords::Vector{Int})::Bool
    @assert length(coords) == 24
    m = mod(coords[1], 2)
    all(c -> mod(c, 2) == m, coords) || return false

    mod2_word = UInt32(0)
    for i in 0:23
        q = div(coords[i + 1] - m, 2)
        if mod(q, 2) != 0
            mod2_word |= (UInt32(1) << i)
        end
    end
    is_in_golay(mod2_word) || return false
    return mod(sum(coords), 8) == 4 * m
end

"""Projects a 26D vector `v ∈ II_{25,1}` via `N_w(v) = ⟨w, v⟩ w` (`N_w² = 0`)."""
function null_shear_project(v::Vector{Int})
    @assert length(v) == 26
    dot_w = sum(CONWAY_WEYL_26[1:25] .* v[1:25]) - CONWAY_WEYL_26[26] * v[26]
    N_w_v = dot_w .* CONWAY_WEYL_26
    return N_w_v, dot_w
end

function test_leech_conway_roundtrip()
    @assert is_weyl_null() "Conway vector failed nullity check"
    @assert is_in_golay(UInt32(0))
    octad = encode_golay(UInt16(1))
    @assert count_ones(octad) == 8
    @assert is_in_golay(octad)

    # Reject root-like (2, 2, 0^22) of norm^2 = 8 (sum=4 != 0 mod 8, y mod 2 not in G24)
    v_root = zeros(Int, 24); v_root[1] = 2; v_root[2] = 2
    @assert !is_in_leech(v_root)

    # Accept true minimal Leech vectors (norm^2 = 32 = 8 * 4):
    # 1. (4, 4, 0^22)
    v_44 = zeros(Int, 24); v_44[1] = 4; v_44[2] = 4
    @assert is_in_leech(v_44) && sum(v_44 .^ 2) == 32
    # 2. (2^8, 0^16) on an octad
    v_oct = [((octad >> i) & 1) == 1 ? 2 : 0 for i in 0:23]
    @assert is_in_leech(v_oct) && sum(v_oct .^ 2) == 32
    # 3. (-3, 1^23)
    v_odd = ones(Int, 24); v_odd[1] = -3
    @assert is_in_leech(v_odd) && sum(v_odd .^ 2) == 32

    # Null shear index-2 check: N_w^2 == 0
    shear1, _ = null_shear_project(collect(1:26))
    shear2, _ = null_shear_project(shear1)
    @assert all(shear2 .== 0) "Drazin radical failed index-2 nilpotency"
    return true
end

end # module
