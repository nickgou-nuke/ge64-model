module GarnerCRT

export GB10_MODULI_15, GB10_MODULI_16,
       GarnerTable, precompute_garner_tables,
       garner_reconstruct, garner_reconstruct_u128,
       sym_mod

"""
    GB10_MODULI_15 / GB10_MODULI_16

The 15- and 16-modulus sets used by the Ozaki-II CRT tensor-core GEMM
(matching `ozaki2_julia_bridge.jl` exactly, pairwise coprime).
"""
const GB10_MODULI_15 = Int[256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193]
const GB10_MODULI_16 = vcat(GB10_MODULI_15, [191])

struct GarnerTable
    ms::Tuple{Vararg{Int64}}
    invP::Tuple{Vararg{Int64}}
    P_vec::Tuple{Vararg{UInt128}}
    P_tot::UInt128
    half_P::UInt128
end

"""
    precompute_garner_tables(ms::Vector{Int}) -> GarnerTable

Precompute the mixed-radix Garner coefficients: `P_vec[k] = ∏_{j<k} ms[j]`,
`invP[k] = (P_vec[k])^{-1} mod ms[k]`, total product `P_tot`, and `half_P`.
"""
function precompute_garner_tables(ms::Vector{Int})::GarnerTable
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
    return GarnerTable(Tuple(Int64.(ms)), Tuple(invP), Tuple(P_vec), P, P >> 1)
end

const TABLE_15 = precompute_garner_tables(Int.(GB10_MODULI_15))
const TABLE_16 = precompute_garner_tables(Int.(GB10_MODULI_16))

"""
    garner_reconstruct(table::GarnerTable, rs) -> Int128

Garner mixed-radix reconstruction with symmetric centering into `[-⌊P/2⌋, ⌊P/2⌋]`,
avoiding `UInt128` subtraction underflow.
"""
function garner_reconstruct(table::GarnerTable, rs::AbstractVector{<:Integer})::Int128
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
    garner_reconstruct_u128(ms, rs) -> Int128

Fast Garner CRT reconstruction with symmetric-centering. Fast path uses the
precomputed GB10 tables for the 15/16-modulus sets; generic inputs get their
own table (asserted pairwise-coprime).
"""
function garner_reconstruct_u128(ms::AbstractVector{Int}, rs::AbstractVector{<:Integer})::Int128
    @assert length(ms) == length(rs) "Moduli and residue lengths must match"
    if length(ms) == 15 && ms == GB10_MODULI_15
        return garner_reconstruct(TABLE_15, rs)
    elseif length(ms) == 16 && ms == GB10_MODULI_16
        return garner_reconstruct(TABLE_16, rs)
    end
    table = precompute_garner_tables(Int.(collect(ms)))
    return garner_reconstruct(table, rs)
end

"""
    sym_mod(x::Int64, m::Int64) -> Int64

Symmetric modulo into `[-m/2, m/2]` for odd m; for even m ties map to `r - m`.
"""
@inline function sym_mod(x::Int64, m::Int64)::Int64
    r = mod(x, m)
    half = m >> 1
    return (r > half || (iseven(m) && r == half)) ? r - m : r
end

end # module
