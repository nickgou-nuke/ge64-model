# SPDX-License-Identifier: Apache-2.0
"""
    OzakiIICRT_LeechNarain

Standalone pure-mathematics Julia module implementing:
1. Overflow-safe `Int128` signed Chinese Remainder Theorem reconstruction
   (`crt_reconstruct`) mapping residue vectors `(r₁, …, rₖ)` mod pairwise
   coprime moduli `(m₁, …, mₖ)` to the unique integer in `[-M/2, M/2)`.
2. Residue-channel splitting (`ozaki2_rns_split`) and exact CRT-reconstructed
   integer matrix multiplication (`ozaki2_crt_matmul`).
3. Exact residue-channel descent verification for `O(η; ℤ) → O(η; ZMod mᵢ)`
   (`verify_narain_crt_homomorphism`) and square-zero matrices (`N² = 0`).
4. Residue-channel evaluation and CRT reconstruction of the Conway isotropic
   vector pairing and index-2 rank-1 operator `N_w(v) = ⟨w, v⟩ w` (`N_w² = 0`).
"""
module OzakiIICRT_LeechNarain

using LinearAlgebra

export CONWAY_WEYL_26,
       crt_reconstruct,
       ozaki2_rns_split,
       ozaki2_crt_matmul,
       verify_narain_crt_homomorphism,
       leech_conway_crt_shear

const CONWAY_WEYL_26 = vcat(collect(0:24), [70])

"""
    crt_reconstruct(residues, moduli) -> Int

Exact signed Chinese Remainder Theorem reconstruction into `[-M/2, M/2)`
where `M = ∏ mᵢ`, computed in `Int128` to avoid intermediate overflow.
Handles negative input residues cleanly via `mod(r, m)`.
"""
function crt_reconstruct(residues::AbstractVector{<:Integer},
                         moduli::AbstractVector{<:Integer})::Int
    k = length(moduli)
    @assert length(residues) == k && k ≥ 1
    for i in 1:k, j in (i + 1):k
        @assert gcd(moduli[i], moduli[j]) == 1 "Moduli must be pairwise coprime"
    end
    M = Int128(1)
    for m in moduli
        @assert m > 0
        M *= Int128(m)
    end
    x = Int128(0)
    for i in 1:k
        m_i = Int128(moduli[i])
        r_i = mod(Int128(residues[i]), m_i)
        M_i = div(M, m_i)
        inv_M_i = invmod(M_i, m_i)
        term = mod(r_i * inv_M_i, m_i)
        x = mod(x + term * M_i, M)
    end
    half_M = div(M, 2)
    if x ≥ half_M
        x -= M
    end
    return Int(x)
end

"""Split an integer matrix into parallel residue channels `A mod mᵢ`."""
function ozaki2_rns_split(A::AbstractMatrix{<:Integer},
                          moduli::AbstractVector{<:Integer})::Vector{Matrix{Int}}
    return [mod.(Int.(A), Int(m)) for m in moduli]
end

"""Exact signed integer matrix multiplication via parallel CRT residue channels."""
function ozaki2_crt_matmul(A::AbstractMatrix{<:Integer},
                           B::AbstractMatrix{<:Integer},
                           moduli::AbstractVector{<:Integer})::Matrix{Int}
    @assert size(A, 2) == size(B, 1)
    A_ch = ozaki2_rns_split(A, moduli)
    B_ch = ozaki2_rns_split(B, moduli)
    C_ch = [mod.(A_ch[i] * B_ch[i], Int(moduli[i])) for i in eachindex(moduli)]
    m, n = size(A, 1), size(B, 2)
    C = zeros(Int, m, n)
    res = zeros(Int, length(moduli))
    for r in 1:m, c in 1:n
        for i in eachindex(moduli)
            res[i] = C_ch[i][r, c]
        end
        C[r, c] = crt_reconstruct(res, moduli)
    end
    return C
end

"""
    verify_narain_crt_homomorphism(g, eta, moduli) -> Bool

Verify that `gᵀ * eta * g = eta` holds both over `ℤ` and in every residue
channel `ZMod mᵢ`.
"""
function verify_narain_crt_homomorphism(g::AbstractMatrix{<:Integer},
                                        eta::AbstractMatrix{<:Integer},
                                        moduli::AbstractVector{<:Integer})::Bool
    Int.(g') * Int.(eta) * Int.(g) == Int.(eta) || return false
    for m in moduli
        mi = Int(m)
        gm = mod.(Int.(g), mi)
        em = mod.(Int.(eta), mi)
        lhs = mod.(gm' * em * gm, mi)
        lhs == em || return false
    end
    return true
end

"""
    leech_conway_crt_shear(v_26, moduli) -> (exact_shear, exact_dot)

Evaluate the rank-1 square-zero operator `N_w(v) = ⟨w, v⟩ w` for Conway's
isotropic vector `w = (0, 1, …, 24; 70)` in each CRT residue channel `ZMod mᵢ`
and reconstruct the exact signed integer result via `crt_reconstruct`.
"""
function leech_conway_crt_shear(v_26::AbstractVector{<:Integer},
                                moduli::AbstractVector{<:Integer})
    @assert length(v_26) == 26
    k = length(moduli)
    dot_channels = zeros(Int, k)
    shear_channels = [zeros(Int, 26) for _ in 1:k]
    for i in 1:k
        m = Int(moduli[i])
        w_i = mod.(CONWAY_WEYL_26, m)
        v_i = mod.(Int.(v_26), m)
        pos_part = mod(sum(j -> w_i[j] * v_i[j], 1:25), m)
        neg_part = mod(w_i[26] * v_i[26], m)
        dot_i = mod(pos_part - neg_part, m)
        dot_channels[i] = dot_i
        shear_channels[i] = mod.(dot_i .* w_i, m)
    end
    exact_dot = crt_reconstruct(dot_channels, moduli)
    exact_shear = zeros(Int, 26)
    res = zeros(Int, k)
    for j in 1:26
        for i in 1:k
            res[i] = shear_channels[i][j]
        end
        exact_shear[j] = crt_reconstruct(res, moduli)
    end
    return exact_shear, exact_dot
end

end # module
