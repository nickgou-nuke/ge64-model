# SPDX-License-Identifier: Apache-2.0
# Module: NuclearPhylogenyMatrix
# Lean 4 Owners:
#   - InfoGeometry.Synthesis.NuclearPhylogenyMatrix
#   - InfoGeometry.Categorical.Erlangen2FunctorOntology
#   - InfoGeometry.Synthesis.DrazinCoreCartanNoetherBridge

"""
    NuclearPhylogenyMatrix

Typed Erlangen 2.0 Nuclear Phylogeny Matrix mirror in pure stdlib Julia:
1. Self-contained RFC 8259 JSON parser (`parse_json`) & canonical serializer (`to_json`),
   requiring zero external dependencies (`Project.toml` stays stdlib-only);
2. Typed representation structs (`PhylogenyNode`, `PhylogenyEdge`, `PhylogenyGenerator`,
   `SymmetryBreakingTerm`, `NuclearPhylogenyTable`) matching Lean 4's
   `InfoGeometry.Synthesis.NuclearPhylogenyMatrix` schema (`schema_version = "1.0.0"`);
3. Consistency & cross-repo parity verifiers (`verify_phylogeny_table_consistency`,
   `verify_phylogeny_json_parity`);
4. Live operator verification (`verify_phylogeny_live_operators`) exercising
   `Clifford55EmbeddedAlgebras`, `CayleyBottKreinOctonions`,
   `CoordinateFreeMetriplecticSouriau`, `NuclearCelestialAtlas`, and
   `DrazinCoreNilpotentSchur`.
"""
module NuclearPhylogenyMatrix

using LinearAlgebra

function _resolve_sibling(sym::Symbol, relpath::String)
    cur = @__MODULE__
    while true
        pm = parentmodule(cur)
        isdefined(pm, sym) && return getfield(pm, sym)
        pm === cur && break
        cur = pm
    end
    if !isdefined(@__MODULE__, sym)
        include(relpath)
    end
    return getfield(@__MODULE__, sym)
end

const _CFMS_MOD = _resolve_sibling(
    :CoordinateFreeMetriplecticSouriau,
    joinpath(@__DIR__, "CoordinateFreeMetriplecticSouriau.jl"),
)
const _ATLAS_MOD = _resolve_sibling(
    :NuclearCelestialAtlas,
    joinpath(@__DIR__, "NuclearCelestialAtlas.jl"),
)
const _DCNS_MOD = _resolve_sibling(
    :DrazinCoreNilpotentSchur,
    joinpath(@__DIR__, "DrazinCoreNilpotentSchur.jl"),
)

if !isdefined(@__MODULE__, :CoordinateFreeMetriplecticSouriau)
    const CoordinateFreeMetriplecticSouriau = _CFMS_MOD
end
if !isdefined(@__MODULE__, :NuclearCelestialAtlas)
    const NuclearCelestialAtlas = _ATLAS_MOD
end
if !isdefined(@__MODULE__, :DrazinCoreNilpotentSchur)
    const DrazinCoreNilpotentSchur = _DCNS_MOD
end

export CANONICAL_CARRIERS,
       CANONICAL_EDGE_KINDS,
       MANDATORY_BREAKING_SYMBOLS,
       PhylogenyNode,
       PhylogenyEdge,
       PhylogenyGenerator,
       SymmetryBreakingTerm,
       NuclearPhylogenyTable,
       parse_json,
       to_json,
       default_phylogeny_json_path,
       load_nuclear_phylogeny_matrix,
       build_canonical_nuclear_phylogeny_matrix,
       verify_phylogeny_table_consistency,
       verify_phylogeny_json_parity,
       verify_phylogeny_live_operators

const CANONICAL_CARRIERS = String["Cl(5,5)", "R^{4N}", "Lambda•H1", "Gr(p|q)"]
const CANONICAL_EDGE_KINDS = String[
    "inclusion",
    "contraction",
    "real_form_twist",
    "doubling",
    "classical_limit",
    "no_go",
]
const MANDATORY_BREAKING_SYMBOLS = String[
    "m_n - m_p",
    "V_C",
    "V_{ls}",
    "Δ_{T=1}/Δ_{T=0}",
    "Q_rad",
    "1 - R_p",
]

# ---------------------------------------------------------------------------
# 1. Self-Contained Stdlib-Only RFC 8259 JSON Parser & Canonical Serializer
# ---------------------------------------------------------------------------

mutable struct _JsonParser
    bytes::Vector{UInt8}
    pos::Int
    len::Int
end

_JsonParser(s::AbstractString) = begin
    b = Vector{UInt8}(codeunits(String(s)))
    _JsonParser(b, 1, length(b))
end

@inline function _skip_ws!(p::_JsonParser)
    @inbounds while p.pos <= p.len
        c = p.bytes[p.pos]
        if c == 0x20 || c == 0x09 || c == 0x0a || c == 0x0d
            p.pos += 1
        else
            break
        end
    end
end

@inline function _peek(p::_JsonParser)::UInt8
    p.pos <= p.len || throw(ArgumentError("Unexpected end of JSON input at byte $(p.pos)"))
    return @inbounds p.bytes[p.pos]
end

function _hex_val(b::UInt8)::UInt32
    if 0x30 <= b <= 0x39
        return UInt32(b - 0x30)
    elseif 0x41 <= b <= 0x46
        return UInt32(b - 0x41 + 10)
    elseif 0x61 <= b <= 0x66
        return UInt32(b - 0x61 + 10)
    else
        throw(ArgumentError("Invalid hex digit byte 0x$(string(b, base=16)) in JSON \\u escape"))
    end
end

function _parse_u16!(p::_JsonParser)::UInt32
    p.pos + 3 <= p.len || throw(ArgumentError("Truncated \\uXXXX escape at byte $(p.pos)"))
    @inbounds begin
        v = (_hex_val(p.bytes[p.pos]) << 12) |
            (_hex_val(p.bytes[p.pos + 1]) << 8) |
            (_hex_val(p.bytes[p.pos + 2]) << 4) |
            _hex_val(p.bytes[p.pos + 3])
    end
    p.pos += 4
    return v
end

function _parse_string!(p::_JsonParser)::String
    _peek(p) == 0x22 || throw(ArgumentError("Expected '\"' at byte $(p.pos)"))
    p.pos += 1
    buf = IOBuffer()
    while p.pos <= p.len
        b = @inbounds p.bytes[p.pos]
        if b == 0x22
            p.pos += 1
            return String(take!(buf))
        elseif b == 0x5c
            p.pos += 1
            p.pos <= p.len || throw(ArgumentError("Unterminated JSON escape at byte $(p.pos)"))
            esc = @inbounds p.bytes[p.pos]
            p.pos += 1
            if esc == 0x22
                write(buf, UInt8('"'))
            elseif esc == 0x5c
                write(buf, UInt8('\\'))
            elseif esc == 0x2f
                write(buf, UInt8('/'))
            elseif esc == 0x62
                write(buf, UInt8('\b'))
            elseif esc == 0x66
                write(buf, UInt8('\f'))
            elseif esc == 0x6e
                write(buf, UInt8('\n'))
            elseif esc == 0x72
                write(buf, UInt8('\r'))
            elseif esc == 0x74
                write(buf, UInt8('\t'))
            elseif esc == 0x75
                u1 = _parse_u16!(p)
                if 0xD800 <= u1 <= 0xDBFF
                    if p.pos + 1 <= p.len && p.bytes[p.pos] == 0x5c && p.bytes[p.pos + 1] == 0x75
                        p.pos += 2
                        u2 = _parse_u16!(p)
                        (0xDC00 <= u2 <= 0xDFFF) || throw(ArgumentError("Invalid UTF-16 low surrogate"))
                        cp = 0x10000 + (((u1 - 0xD800) << 10) | (u2 - 0xDC00))
                        print(buf, Char(cp))
                    else
                        throw(ArgumentError("Unpaired UTF-16 high surrogate"))
                    end
                else
                    print(buf, Char(u1))
                end
            else
                throw(ArgumentError("Invalid JSON escape byte 0x$(string(esc, base=16))"))
            end
        elseif b < 0x20
            throw(ArgumentError("Unescaped control byte 0x$(string(b, base=16)) in JSON string"))
        else
            write(buf, b)
            p.pos += 1
        end
    end
    throw(ArgumentError("Unterminated JSON string"))
end

function _parse_number!(p::_JsonParser)
    start_pos = p.pos
    is_float = false
    if p.pos <= p.len && @inbounds p.bytes[p.pos] == 0x2d
        p.pos += 1
    end
    p.pos <= p.len || throw(ArgumentError("Invalid JSON number at byte $start_pos"))
    if @inbounds p.bytes[p.pos] == 0x30
        p.pos += 1
    elseif 0x31 <= @inbounds(p.bytes[p.pos]) <= 0x39
        while p.pos <= p.len && 0x30 <= @inbounds(p.bytes[p.pos]) <= 0x39
            p.pos += 1
        end
    else
        throw(ArgumentError("Invalid JSON number at byte $start_pos"))
    end
    if p.pos <= p.len && @inbounds p.bytes[p.pos] == 0x2e
        is_float = true
        p.pos += 1
        (p.pos <= p.len && 0x30 <= @inbounds(p.bytes[p.pos]) <= 0x39) ||
            throw(ArgumentError("Invalid fractional JSON number at byte $start_pos"))
        while p.pos <= p.len && 0x30 <= @inbounds(p.bytes[p.pos]) <= 0x39
            p.pos += 1
        end
    end
    if p.pos <= p.len && (@inbounds(p.bytes[p.pos]) == 0x65 || @inbounds(p.bytes[p.pos]) == 0x45)
        is_float = true
        p.pos += 1
        if p.pos <= p.len && (@inbounds(p.bytes[p.pos]) == 0x2b || @inbounds(p.bytes[p.pos]) == 0x2d)
            p.pos += 1
        end
        (p.pos <= p.len && 0x30 <= @inbounds(p.bytes[p.pos]) <= 0x39) ||
            throw(ArgumentError("Invalid exponent in JSON number at byte $start_pos"))
        while p.pos <= p.len && 0x30 <= @inbounds(p.bytes[p.pos]) <= 0x39
            p.pos += 1
        end
    end
    num_str = String(@view p.bytes[start_pos:(p.pos - 1)])
    if is_float
        return parse(Float64, num_str)
    else
        v = tryparse(Int, num_str)
        return v === nothing ? parse(Float64, num_str) : v
    end
end

function _parse_array!(p::_JsonParser)::Vector{Any}
    _peek(p) == 0x5b || throw(ArgumentError("Expected '[' at byte $(p.pos)"))
    p.pos += 1
    out = Any[]
    _skip_ws!(p)
    if _peek(p) == 0x5d
        p.pos += 1
        return out
    end
    while true
        push!(out, _parse_value!(p))
        _skip_ws!(p)
        b = _peek(p)
        if b == 0x2c
            p.pos += 1
            _skip_ws!(p)
        elseif b == 0x5d
            p.pos += 1
            return out
        else
            throw(ArgumentError("Expected ',' or ']' in JSON array at byte $(p.pos)"))
        end
    end
end

function _parse_object!(p::_JsonParser)::Dict{String,Any}
    _peek(p) == 0x7b || throw(ArgumentError("Expected '{' at byte $(p.pos)"))
    p.pos += 1
    out = Dict{String,Any}()
    _skip_ws!(p)
    if _peek(p) == 0x7d
        p.pos += 1
        return out
    end
    while true
        _skip_ws!(p)
        key = _parse_string!(p)
        _skip_ws!(p)
        _peek(p) == 0x3a || throw(ArgumentError("Expected ':' after key \"$key\" at byte $(p.pos)"))
        p.pos += 1
        val = _parse_value!(p)
        out[key] = val
        _skip_ws!(p)
        b = _peek(p)
        if b == 0x2c
            p.pos += 1
        elseif b == 0x7d
            p.pos += 1
            return out
        else
            throw(ArgumentError("Expected ',' or '}' in JSON object at byte $(p.pos)"))
        end
    end
end

function _parse_literal!(p::_JsonParser, lit::String, val)
    n = ncodeunits(lit)
    p.pos + n - 1 <= p.len || throw(ArgumentError("Truncated literal '$lit' at byte $(p.pos)"))
    for i in 1:n
        @inbounds p.bytes[p.pos + i - 1] == codeunit(lit, i) ||
            throw(ArgumentError("Expected '$lit' at byte $(p.pos)"))
    end
    p.pos += n
    return val
end

function _parse_value!(p::_JsonParser)
    _skip_ws!(p)
    b = _peek(p)
    if b == 0x7b
        return _parse_object!(p)
    elseif b == 0x5b
        return _parse_array!(p)
    elseif b == 0x22
        return _parse_string!(p)
    elseif b == 0x74
        return _parse_literal!(p, "true", true)
    elseif b == 0x66
        return _parse_literal!(p, "false", false)
    elseif b == 0x6e
        return _parse_literal!(p, "null", nothing)
    elseif b == 0x2d || (0x30 <= b <= 0x39)
        return _parse_number!(p)
    else
        throw(ArgumentError("Unexpected JSON token byte 0x$(string(b, base=16)) at byte $(p.pos)"))
    end
end

"""
    parse_json(s::AbstractString)

Parse an RFC 8259 JSON string into standard Julia values (`Dict{String,Any}`,
`Vector{Any}`, `String`, `Int`, `Float64`, `Bool`, `nothing`).
"""
function parse_json(s::AbstractString)
    p = _JsonParser(s)
    val = _parse_value!(p)
    _skip_ws!(p)
    p.pos <= p.len && throw(ArgumentError("Trailing data after JSON value at byte $(p.pos)"))
    return val
end

function _write_json_string(io::IO, s::AbstractString)
    write(io, '"')
    for c in String(s)
        if c == '"'
            write(io, "\\\"")
        elseif c == '\\'
            write(io, "\\\\")
        elseif c == '\b'
            write(io, "\\b")
        elseif c == '\f'
            write(io, "\\f")
        elseif c == '\n'
            write(io, "\\n")
        elseif c == '\r'
            write(io, "\\r")
        elseif c == '\t'
            write(io, "\\t")
        elseif UInt32(c) < 0x20
            write(io, "\\u", lpad(string(UInt32(c), base=16), 4, '0'))
        else
            write(io, c)
        end
    end
    write(io, '"')
end

function _write_json_value(io::IO, v, indent::Int, level::Int)
    if v === nothing
        write(io, "null")
    elseif v isa Bool
        write(io, v ? "true" : "false")
    elseif v isa Integer
        print(io, v)
    elseif v isa AbstractFloat
        isfinite(v) || throw(ArgumentError("Cannot serialize non-finite float $v to JSON"))
        print(io, v)
    elseif v isa AbstractString
        _write_json_string(io, v)
    elseif v isa AbstractVector
        if isempty(v)
            write(io, "[]")
        else
            write(io, "[\n")
            for (i, item) in enumerate(v)
                write(io, " "^(indent * (level + 1)))
                _write_json_value(io, item, indent, level + 1)
                if i < length(v)
                    write(io, ",")
                end
                write(io, "\n")
            end
            write(io, " "^(indent * level), "]")
        end
    elseif v isa AbstractDict
        keys_sorted = sort!(collect(string.(keys(v))))
        pairs_list = Pair{String,Any}[k => v[k] for k in keys_sorted]
        _write_json_pairs(io, pairs_list, indent, level)
    else
        throw(ArgumentError("Unsupported type $(typeof(v)) in JSON serializer"))
    end
end

function _write_json_pairs(io::IO, pairs::Vector{Pair{String,Any}}, indent::Int, level::Int)
    if isempty(pairs)
        write(io, "{}")
        return
    end
    write(io, "{\n")
    for (i, (k, val)) in enumerate(pairs)
        write(io, " "^(indent * (level + 1)))
        _write_json_string(io, k)
        write(io, ": ")
        _write_json_value(io, val, indent, level + 1)
        if i < length(pairs)
            write(io, ",")
        end
        write(io, "\n")
    end
    write(io, " "^(indent * level), "}")
end

# ---------------------------------------------------------------------------
# 2. Typed Phylogeny Structs (Matching Lean 4 Schema)
# ---------------------------------------------------------------------------

struct PhylogenyNode
    id::String
    label::String
    carrier::String
    dimension::Int
    cartan_invariant::String
    parity_invariant::String
    casimir_invariant::String
    casimir_num::Union{Nothing,Int}
    casimir_den::Union{Nothing,Int}
    lean_owner::String
end

struct PhylogenyEdge
    id::String
    source::String
    target::String
    kind::String
    functor_op::String
    description::String
    lean_theorem::String
end

struct PhylogenyGenerator
    id::String
    symmetry_id::String
    generator_name::String
    carrier::String
    cartan_weight::String
    parity::String
    casimir_contribution::String
    breaking_term_id::Union{Nothing,String}
    lean_decl::String
end

struct SymmetryBreakingTerm
    id::String
    symbol::String
    broken_symmetry::String
    preserved_subgroup::String
    target_carrier::String
    lean_theorem::String
end

struct NuclearPhylogenyTable
    schema_version::String
    carriers::Vector{String}
    edge_kinds::Vector{String}
    nodes::Vector{PhylogenyNode}
    edges::Vector{PhylogenyEdge}
    generators::Vector{PhylogenyGenerator}
    breaking_terms::Vector{SymmetryBreakingTerm}
end

Base.:(==)(a::PhylogenyNode, b::PhylogenyNode) =
    a.id == b.id && a.label == b.label && a.carrier == b.carrier &&
    a.dimension == b.dimension && a.cartan_invariant == b.cartan_invariant &&
    a.parity_invariant == b.parity_invariant && a.casimir_invariant == b.casimir_invariant &&
    a.casimir_num == b.casimir_num && a.casimir_den == b.casimir_den &&
    a.lean_owner == b.lean_owner

Base.:(==)(a::PhylogenyEdge, b::PhylogenyEdge) =
    a.id == b.id && a.source == b.source && a.target == b.target &&
    a.kind == b.kind && a.functor_op == b.functor_op &&
    a.description == b.description && a.lean_theorem == b.lean_theorem

Base.:(==)(a::PhylogenyGenerator, b::PhylogenyGenerator) =
    a.id == b.id && a.symmetry_id == b.symmetry_id &&
    a.generator_name == b.generator_name && a.carrier == b.carrier &&
    a.cartan_weight == b.cartan_weight && a.parity == b.parity &&
    a.casimir_contribution == b.casimir_contribution &&
    a.breaking_term_id == b.breaking_term_id && a.lean_decl == b.lean_decl

Base.:(==)(a::SymmetryBreakingTerm, b::SymmetryBreakingTerm) =
    a.id == b.id && a.symbol == b.symbol &&
    a.broken_symmetry == b.broken_symmetry &&
    a.preserved_subgroup == b.preserved_subgroup &&
    a.target_carrier == b.target_carrier && a.lean_theorem == b.lean_theorem

Base.:(==)(a::NuclearPhylogenyTable, b::NuclearPhylogenyTable) =
    a.schema_version == b.schema_version &&
    a.carriers == b.carriers &&
    a.edge_kinds == b.edge_kinds &&
    a.nodes == b.nodes &&
    a.edges == b.edges &&
    a.generators == b.generators &&
    a.breaking_terms == b.breaking_terms

function _ordered_pairs(n::PhylogenyNode)::Vector{Pair{String,Any}}
    return Pair{String,Any}[
        "id" => n.id,
        "label" => n.label,
        "carrier" => n.carrier,
        "dimension" => n.dimension,
        "cartan_invariant" => n.cartan_invariant,
        "parity_invariant" => n.parity_invariant,
        "casimir_invariant" => n.casimir_invariant,
        "casimir_num" => n.casimir_num,
        "casimir_den" => n.casimir_den,
        "lean_owner" => n.lean_owner,
    ]
end

function _ordered_pairs(e::PhylogenyEdge)::Vector{Pair{String,Any}}
    return Pair{String,Any}[
        "id" => e.id,
        "source" => e.source,
        "target" => e.target,
        "kind" => e.kind,
        "functor_op" => e.functor_op,
        "description" => e.description,
        "lean_theorem" => e.lean_theorem,
    ]
end

function _ordered_pairs(g::PhylogenyGenerator)::Vector{Pair{String,Any}}
    return Pair{String,Any}[
        "id" => g.id,
        "symmetry_id" => g.symmetry_id,
        "generator_name" => g.generator_name,
        "carrier" => g.carrier,
        "cartan_weight" => g.cartan_weight,
        "parity" => g.parity,
        "casimir_contribution" => g.casimir_contribution,
        "breaking_term_id" => g.breaking_term_id,
        "lean_decl" => g.lean_decl,
    ]
end

function _ordered_pairs(b::SymmetryBreakingTerm)::Vector{Pair{String,Any}}
    return Pair{String,Any}[
        "id" => b.id,
        "symbol" => b.symbol,
        "broken_symmetry" => b.broken_symmetry,
        "preserved_subgroup" => b.preserved_subgroup,
        "target_carrier" => b.target_carrier,
        "lean_theorem" => b.lean_theorem,
    ]
end

function _write_typed_value(io::IO, v, indent::Int, level::Int)
    if v isa PhylogenyNode || v isa PhylogenyEdge || v isa PhylogenyGenerator || v isa SymmetryBreakingTerm
        pairs = _ordered_pairs(v)
        write(io, "{\n")
        for (i, (k, val)) in enumerate(pairs)
            write(io, " "^(indent * (level + 1)))
            _write_json_string(io, k)
            write(io, ": ")
            _write_json_value(io, val, indent, level + 1)
            if i < length(pairs)
                write(io, ",")
            end
            write(io, "\n")
        end
        write(io, " "^(indent * level), "}")
    elseif v isa AbstractVector
        if isempty(v)
            write(io, "[]")
        else
            write(io, "[\n")
            for (i, item) in enumerate(v)
                write(io, " "^(indent * (level + 1)))
                _write_typed_value(io, item, indent, level + 1)
                if i < length(v)
                    write(io, ",")
                end
                write(io, "\n")
            end
            write(io, " "^(indent * level), "]")
        end
    else
        _write_json_value(io, v, indent, level)
    end
end

"""
    to_json(val; indent=2) -> String

Serialize a `NuclearPhylogenyTable` (or arbitrary JSON-compatible value) canonically.
"""
function to_json(t::NuclearPhylogenyTable; indent::Int=2)::String
    io = IOBuffer()
    pairs = Pair{String,Any}[
        "schema_version" => t.schema_version,
        "carriers" => t.carriers,
        "edge_kinds" => t.edge_kinds,
        "nodes" => t.nodes,
        "edges" => t.edges,
        "generators" => t.generators,
        "breaking_terms" => t.breaking_terms,
    ]
    write(io, "{\n")
    for (i, (k, val)) in enumerate(pairs)
        write(io, " "^indent)
        _write_json_string(io, k)
        write(io, ": ")
        _write_typed_value(io, val, indent, 1)
        if i < length(pairs)
            write(io, ",")
        end
        write(io, "\n")
    end
    write(io, "}\n")
    return String(take!(io))
end

function to_json(v; indent::Int=2)::String
    io = IOBuffer()
    _write_json_value(io, v, indent, 0)
    write(io, "\n")
    return String(take!(io))
end

# ---------------------------------------------------------------------------
# 3. JSON Decoding & Canonical Matrix Loader
# ---------------------------------------------------------------------------

function _req_str(d::Dict{String,Any}, k::String)::String
    haskey(d, k) || throw(ArgumentError("Missing required JSON key '$k'"))
    v = d[k]
    v isa String || throw(ArgumentError("Expected String for key '$k', got $(typeof(v))"))
    return v
end

function _req_int(d::Dict{String,Any}, k::String)::Int
    haskey(d, k) || throw(ArgumentError("Missing required JSON key '$k'"))
    v = d[k]
    (v isa Integer && !(v isa Bool)) || throw(ArgumentError("Expected Int for key '$k', got $(typeof(v))"))
    return Int(v)
end

function _opt_int(d::Dict{String,Any}, k::String)::Union{Nothing,Int}
    haskey(d, k) || throw(ArgumentError("Missing required JSON key '$k'"))
    v = d[k]
    v === nothing && return nothing
    (v isa Integer && !(v isa Bool)) || throw(ArgumentError("Expected Int or null for key '$k', got $(typeof(v))"))
    return Int(v)
end

function _opt_str(d::Dict{String,Any}, k::String)::Union{Nothing,String}
    haskey(d, k) || throw(ArgumentError("Missing required JSON key '$k'"))
    v = d[k]
    v === nothing && return nothing
    v isa String || throw(ArgumentError("Expected String or null for key '$k', got $(typeof(v))"))
    return v
end

function _req_array(d::Dict{String,Any}, k::String)::Vector{Any}
    haskey(d, k) || throw(ArgumentError("Missing required JSON key '$k'"))
    v = d[k]
    v isa AbstractVector || throw(ArgumentError("Expected Array for key '$k', got $(typeof(v))"))
    return Vector{Any}(v)
end

function _req_str_array(d::Dict{String,Any}, k::String)::Vector{String}
    arr = _req_array(d, k)
    out = String[]
    sizehint!(out, length(arr))
    for (i, x) in enumerate(arr)
        x isa String || throw(ArgumentError("Expected String at $k[$i], got $(typeof(x))"))
        push!(out, x)
    end
    return out
end

function _req_dict_array(d::Dict{String,Any}, k::String)::Vector{Dict{String,Any}}
    arr = _req_array(d, k)
    out = Dict{String,Any}[]
    sizehint!(out, length(arr))
    for (i, x) in enumerate(arr)
        x isa Dict{String,Any} || throw(ArgumentError("Expected Object at $k[$i], got $(typeof(x))"))
        push!(out, x)
    end
    return out
end

function _decode_table(raw::Dict{String,Any})::NuclearPhylogenyTable
    schema_version = _req_str(raw, "schema_version")
    carriers = _req_str_array(raw, "carriers")
    edge_kinds = _req_str_array(raw, "edge_kinds")

    nodes = PhylogenyNode[
        PhylogenyNode(
            _req_str(d, "id"),
            _req_str(d, "label"),
            _req_str(d, "carrier"),
            _req_int(d, "dimension"),
            _req_str(d, "cartan_invariant"),
            _req_str(d, "parity_invariant"),
            _req_str(d, "casimir_invariant"),
            _opt_int(d, "casimir_num"),
            _opt_int(d, "casimir_den"),
            _req_str(d, "lean_owner"),
        )
        for d in _req_dict_array(raw, "nodes")
    ]

    edges = PhylogenyEdge[
        PhylogenyEdge(
            _req_str(d, "id"),
            _req_str(d, "source"),
            _req_str(d, "target"),
            _req_str(d, "kind"),
            _req_str(d, "functor_op"),
            _req_str(d, "description"),
            _req_str(d, "lean_theorem"),
        )
        for d in _req_dict_array(raw, "edges")
    ]

    generators = PhylogenyGenerator[
        PhylogenyGenerator(
            _req_str(d, "id"),
            _req_str(d, "symmetry_id"),
            _req_str(d, "generator_name"),
            _req_str(d, "carrier"),
            _req_str(d, "cartan_weight"),
            _req_str(d, "parity"),
            _req_str(d, "casimir_contribution"),
            _opt_str(d, "breaking_term_id"),
            _req_str(d, "lean_decl"),
        )
        for d in _req_dict_array(raw, "generators")
    ]

    breaking_terms = SymmetryBreakingTerm[
        SymmetryBreakingTerm(
            _req_str(d, "id"),
            _req_str(d, "symbol"),
            _req_str(d, "broken_symmetry"),
            _req_str(d, "preserved_subgroup"),
            _req_str(d, "target_carrier"),
            _req_str(d, "lean_theorem"),
        )
        for d in _req_dict_array(raw, "breaking_terms")
    ]

    return NuclearPhylogenyTable(
        schema_version,
        carriers,
        edge_kinds,
        nodes,
        edges,
        generators,
        breaking_terms,
    )
end

default_phylogeny_json_path()::String =
    normpath(joinpath(@__DIR__, "..", "..", "data", "nuclear_phylogeny_matrix.json"))

"""
    load_nuclear_phylogeny_matrix(path=default_phylogeny_json_path()) -> NuclearPhylogenyTable

Load and decode the canonical `nuclear_phylogeny_matrix.json` exported from Lean 4.
"""
function load_nuclear_phylogeny_matrix(path::AbstractString=default_phylogeny_json_path())::NuclearPhylogenyTable
    raw_text = read(path, String)
    parsed = parse_json(raw_text)
    parsed isa Dict{String,Any} || throw(ArgumentError("Top-level JSON must be an object"))
    return _decode_table(parsed)
end

"""
    build_canonical_nuclear_phylogeny_matrix() -> NuclearPhylogenyTable

Construct the canonical Julia mirror of Lean 4's `nuclearPhylogenyMatrix`.
"""
function build_canonical_nuclear_phylogeny_matrix()::NuclearPhylogenyTable
    nodes = PhylogenyNode[
        PhylogenyNode("cl55_algebra", "Cl(5,5)", "Cl(5,5)", 1024, "Cl(5,5) ≅ M_{32}(ℝ), split signature (5,5)", "ℤ₂ Clifford volume Γ₁..₁₀", "C₂(so(5,5)) bilinear Killing", nothing, nothing, "InfoGeometry.Clifford.Cl55Matrix32SpinLieEquiv"),
        PhylogenyNode("cl44_cl11_tensor", "Cl(4,4) ⊗ Cl(1,1)", "Cl(5,5)", 1024, "Bott periodicity step Cl(4,4) ⊗ Cl(1,1) ≃ Cl(5,5)", "Γ₁₁ = e₊ e₋ (Γ₁₁² = +1)", "Cl(1,1) ≅ M₂(ℝ) tensor trace", nothing, nothing, "InfoGeometry.Krein.DoubleRealKreinGrading"),
        PhylogenyNode("o55_group", "O(5,5)", "Cl(5,5)", 45, "indefinite orthogonal signature (5,5)", "det ∈ {±1}, sig⁺ = 5 (odd)", "splitMetric invariance Jᵀ η J = η", nothing, nothing, "InfoGeometry.Orthogonal.O55SubgroupsAndComplexObstruction"),
        PhylogenyNode("so55_lie", "SO(5,5)", "Cl(5,5)", 45, "Cartan split so(5) ⊕ so(5) ⊕ p (20 + 25)", "even Clifford bivectors Cl²(5,5)", "C₂(so(5,5)) split Killing", nothing, nothing, "InfoGeometry.Superalgebra.FiveGradedSuperalgebraFamilies"),
        PhylogenyNode("so10_lie", "SO(10)", "Cl(5,5)", 45, "compact real form of so(5,5)_ℂ", "Euclidean signature (10,0)", "C₂(so(10)) compact Killing", nothing, nothing, "InfoGeometry.Orthogonal.O55SubgroupsAndComplexObstruction"),
        PhylogenyNode("gl5c_levi", "GL(5,ℂ)", "Cl(5,5)", 50, "Witt parabolic 3-grading 10* ⊕ (sl(5) ⊕ ℝ) ⊕ 10", "Grade 0 under Z_Witt", "U(1) hypercharge Y = diag(-1/3,-1/3,-1/3,1/2,1/2)", nothing, nothing, "InfoGeometry.Orthogonal.O55ParaKahlerComplexSMBridge"),
        PhylogenyNode("su3_color", "SU(3)_c", "Cl(5,5)", 8, "rank-2 Cartan (λ₃, λ₈) in 3+2 Georgi–Glashow split", "color-singlet neutral gluon subalgebra", "C₂(SU(3)_c) = 4/3 (fundamental)", 4, 3, "InfoGeometry.Physics.Cl55WignerSU4Embedding"),
        PhylogenyNode("so13_lorentz", "SO(1,3)", "Cl(5,5)", 6, "Cartan split so(3) ⊕ ℝ³ (rotations J, boosts K)", "even Lorentz spinor sector", "P² and W² = -M² s(s+1)", nothing, nothing, "InfoGeometry.Synthesis.ErlangenNuclearSpacetimeBridge"),
        PhylogenyNode("so23_ads4", "SO(2,3)", "Cl(5,5)", 10, "AdS₄ Cartan split so(1,3) ⊕ ℝ^{1,3}", "even bosonic subalgebra of OSp(1|4)", "C₂(so(2,3)) = E₀(E₀-3) + s(s+1)", nothing, nothing, "InfoGeometry.Superalgebra.FiveGradedSuperalgebraFamilies"),
        PhylogenyNode("poincare_13", "Poincaré(1,3)", "Cl(5,5)", 10, "ISO(1,3) = so(1,3) ⋉ ℝ^{1,3} (c → 0 contraction)", "grade 0 Lorentz ⊕ grade +2 translations", "P² = M², W² = -M² s(s+1)", nothing, nothing, "InfoGeometry.Synthesis.ErlangenNuclearSpacetimeBridge"),
        PhylogenyNode("krein_4n", "ℝ^{4N} (Krein doubled)", "R^{4N}", 4, "doubled Krein signature (2N, 2N), J² = -1", "ℤ₂ × ℤ₂ commuting (τ₃, σ₃)", "Krein-unitary Cayley norm R K Rᵀ = K", nothing, nothing, "InfoGeometry.Krein.DoubleRealKreinGrading"),
        PhylogenyNode("nambu_pn_2n", "Nambu (p,n) 2N×2N", "R^{4N}", 2, "single-species Bogoliubov particle-hole split", "η_Nambu particle-hole anti-involution", "quasiparticle trace pairing", nothing, nothing, "InfoGeometry.Nuclear.IsospinNambuFourBlockDoubling"),
        PhylogenyNode("nambu_4n", "Nambu 4N×4N", "R^{4N}", 4, "4-block pn-Nambu with T=1 and T=0 pairing", "chargeConj4 * conj(H) * chargeConj4 = -H", "pn-Nambu trace-zero sum rule", nothing, nothing, "InfoGeometry.Nuclear.IsospinNambuFourBlockDoubling"),
        PhylogenyNode("nambu_z2", "ℤ₂ (Nambu parity)", "R^{4N}", 1, "discrete number parity (-1)^N", "ℤ₂ Bogoliubov fermion parity", "number-parity projector", nothing, nothing, "InfoGeometry.Nuclear.IsospinNambuFourBlockDoubling"),
        PhylogenyNode("drazin_core", "Core_D (P_core A P_core)", "R^{4N}", 4, "Peirce corner CoreAlgebra P_core with [P_core, I₀]=0", "zero radical leakage Q_rad * coreD X = 0", "coreD preserves UnifiedCartan & Noether charges", nothing, nothing, "InfoGeometry.Synthesis.DrazinCoreCartanNoetherBridge"),
        PhylogenyNode("pure_hfb_state", "Pure HFB State [R, ∇S]=0", "R^{4N}", 4, "idempotent density R² = R", "spectral commutant [R, f(R)] = 0", "Tr(R²) = Tr(R) pure-state obstruction", nothing, nothing, "InfoGeometry.SuperGrassmannian.SuperMetriplecticGrassmannian"),
        PhylogenyNode("wigner_su4", "SU(4)_Wigner", "Lambda•H1", 15, "rank-3 Cartan (S₃, T₃, Y₃₃) on spin-isospin ℂ⁴", "even Fock number-conserving 1-body lift", "C₂(SU(4)) = 15/4 on 1-nucleon", 15, 4, "InfoGeometry.Physics.Cl55WignerSU4Embedding"),
        PhylogenyNode("su2_isospin", "SU(2)_T", "Lambda•H1", 3, "rank-1 Cartan T₃ = (Z - N)/2", "charge-symmetric (p ↔ n)", "T² = T(T+1), 3/4 on 1-nucleon", 3, 4, "InfoGeometry.Synthesis.ManyNucleonFockSymmetryBridge"),
        PhylogenyNode("su2_spin", "SU(2)_S", "Lambda•H1", 3, "rank-1 Cartan S₃", "spin-1/2 double cover", "S² = S(S+1), 3/4 on 1-nucleon", 3, 4, "InfoGeometry.Synthesis.ManyNucleonFockSymmetryBridge"),
        PhylogenyNode("u1_t3", "U(1)_{T_3}", "Lambda•H1", 1, "diagonal T₃ = (N_p - N_n)/2", "abelian charge-difference symmetry", "T₃²", nothing, nothing, "InfoGeometry.Synthesis.ManyNucleonFockSymmetryBridge"),
        PhylogenyNode("u1_z_u1_n", "U(1)_Z × U(1)_N", "Lambda•H1", 2, "separately conserved proton Z and neutron N", "block-diagonal in (p,n)", "(Z, N) number charges", nothing, nothing, "InfoGeometry.Nuclear.IsobaricMultipletIMMEAndGarveyKelson"),
        PhylogenyNode("u1_n", "U(1)_N", "Lambda•H1", 1, "total baryon/nucleon number N", "global U(1) phase", "N²", nothing, nothing, "InfoGeometry.Synthesis.ManyNucleonFockSymmetryBridge"),
        PhylogenyNode("pauli_fock_vac", "Pauli-Blocked Fock Vacuum", "Lambda•H1", 1, "occupied proton projector R_p² = R_p", "(1 - R_p) O_β R_n = 0", "Pauli barrier log-determinant", nothing, nothing, "InfoGeometry.Nuclear.NeutronStabilizationPauliCartanBridge"),
        PhylogenyNode("sl41_super", "SL(4|1)", "Gr(p|q)", 24, "5-graded (2|1|2) split 4 ⊕ 4 ⊕ 8 ⊕ 4 ⊕ 4", "Γ₅ supertrace parity STr = 0", "det(Cartan Gram) = -64", -64, 1, "InfoGeometry.Superalgebra.FiveGradedSuperalgebraFamilies"),
        PhylogenyNode("su221_super", "SU(2,2|1)", "Gr(p|q)", 24, "H₂₂₁ super-Hermitian real form of sl(4|1)", "Γ₅ super-adjoint involution", "STr(Z²)=4, STr(J₃²)=4, STr(K₃²)=-4", nothing, nothing, "InfoGeometry.Superalgebra.FiveGradedSuperalgebraFamilies"),
        PhylogenyNode("osp14_super", "OSp(1|4)", "Gr(p|q)", 14, "5-graded (2|1|2) split 3 ⊕ 2 ⊕ 4 ⊕ 2 ⊕ 3", "orthosymplectic supertranspose G_osp", "intrinsic g₀ Cartan Gram det = 16", 16, 1, "InfoGeometry.Superalgebra.FiveGradedSuperalgebraFamilies"),
        PhylogenyNode("superpoincare", "SuperPoincaré", "Gr(p|q)", 14, "5-graded (2|1|2) split 0 ⊕ 0 ⊕ 6 ⊕ 4 ⊕ 4", "odd supercharges Q ∈ g₊₁, nilpotent P ∈ g₊₂", "P² and W² (grade +2 ideal STr(P_μ P_ν)=0)", 0, 1, "InfoGeometry.Superalgebra.FiveGradedSuperalgebraFamilies"),
        PhylogenyNode("parakahler_gr", "ParaKähler (ε=+1)", "Gr(p|q)", 8, "I₀² = +1 split para-complex Grassmannian", "Lagrangian Witt polarization P₊ ⊕ P₋", "Berezinian potential Φ₀ = -log|Ber|", nothing, nothing, "InfoGeometry.Quantization.ParaKahlerSuperGrassmannianKilling"),
        PhylogenyNode("kahler_gr", "Kähler (ε=-1)", "Gr(p|q)", 8, "(i I₀)² = -1 unitary complex Grassmannian", "Hermitian complex polarization", "Kähler BKM Fisher metric", nothing, nothing, "InfoGeometry.Quantization.ParaKahlerSuperGrassmannianKilling"),
        PhylogenyNode("weyl_moyal_hbar", "Weyl-Moyal ⋆_ℏ", "Gr(p|q)", 4, "4D symplectic star product parameter ℏ", "noncommutative Moyal star commutator", "O(ℏ) first-order Poisson bracket", nothing, nothing, "InfoGeometry.SuperGrassmannian.QuantizedSuperGrassmannianSeamBridge"),
        PhylogenyNode("poisson_4d", "Poisson 4D", "Gr(p|q)", 4, "classical 4D Darboux Poisson algebra (ℏ → 0)", "commutative pointwise multiplication", "symplectic Liouville invariants", nothing, nothing, "InfoGeometry.SuperGrassmannian.QuantizedSuperGrassmannianSeamBridge"),
        PhylogenyNode("quantum_torus_theta", "Quantum Torus 𝕋²_θ", "Gr(p|q)", 2, "twisted mode multiplication phase exp(i θ ω)", "noncommutative 2-torus at θ ≠ 0", "tracial state on 𝕋²_θ", nothing, nothing, "InfoGeometry.SuperGrassmannian.QuantizedSuperGrassmannianSeamBridge"),
        PhylogenyNode("classical_torus", "Classical 𝕋²", "Gr(p|q)", 2, "classical commutative 2-torus (θ → 0)", "Fourier convolution algebra", "classical torus Poisson bracket", nothing, nothing, "InfoGeometry.SuperGrassmannian.QuantizedSuperGrassmannianSeamBridge"),
        PhylogenyNode("osp_seam_quantized", "OSp Seam", "Gr(p|q)", 8, "3-layer quantized super-Grassmannian seam", "even Nambu + boson Berezinian block", "Schur Berezinian & Moyal cocycle", nothing, nothing, "InfoGeometry.SuperGrassmannian.QuantizedSuperGrassmannianSeamBridge"),
        PhylogenyNode("classical_kks_gr", "Classical KKS", "Gr(p|q)", 8, "classical coadjoint KKS symplectic manifold", "even body reduction Berezinian", "Souriau KKS 2-form & Noether charges", nothing, nothing, "InfoGeometry.SuperGrassmannian.QuantizedSuperGrassmannianSeamBridge"),
        PhylogenyNode("osp_mat_ccr", "OSpMat Finite CCR", "Gr(p|q)", 4, "finite-dimensional OSpMat(n|b) matrix algebra", "supertrace STr([A, B])", "Tr([A, B]) = 0 vs Tr(ℏ I) ≠ 0", nothing, nothing, "InfoGeometry.SuperGrassmannian.QuantizedSuperGrassmannianSeamBridge"),
    ]

    edges = PhylogenyEdge[
        PhylogenyEdge("inc_su2t_su4", "su2_isospin", "wigner_su4", "inclusion", "Incl", "SU(2)_T ↪ SU(4) isospin subalgebra inclusion", "InfoGeometry.Physics.Cl55WignerSU4Embedding.wigner_su4_casimir_and_lie_closure"),
        PhylogenyEdge("inc_su2s_su4", "su2_spin", "wigner_su4", "inclusion", "Incl", "SU(2)_S ↪ SU(4) spin subalgebra inclusion", "InfoGeometry.Physics.Cl55WignerSU4Embedding.wigner_su4_casimir_and_lie_closure"),
        PhylogenyEdge("inc_so13_so55", "so13_lorentz", "so55_lie", "inclusion", "Incl", "SO(1,3) ↪ SO(5,5) Lorentz embedding in grade 0", "InfoGeometry.Superalgebra.FiveGradedSuperalgebraFamilies.so55LorentzEmbed_commutator"),
        PhylogenyEdge("inc_osp14_sl41", "osp14_super", "sl41_super", "inclusion", "Incl", "OSp(1|4) ↪ SL(4|1) injective 5-graded superalgebra inclusion", "InfoGeometry.Superalgebra.FiveGradedSuperalgebraFamilies.osp14ToSl41_injective"),
        PhylogenyEdge("inc_su3_gl5c", "su3_color", "gl5c_levi", "inclusion", "Incl", "SU(3)_c ↪ GL(5,ℂ) ⊂ SO(5,5)_ℂ color embedding in Witt Levi", "InfoGeometry.Physics.Cl55WignerSU4Embedding.cl55_full_su3_gluon_neutrality_and_casimir"),
        PhylogenyEdge("inc_gl5c_so55", "gl5c_levi", "so55_lie", "inclusion", "Incl", "GL(5,ℂ) ⊂ SO(5,5)_ℂ Witt parabolic Levi inclusion", "InfoGeometry.Orthogonal.O55ParaKahlerComplexSMBridge.complexifyGl5R"),
        PhylogenyEdge("con_osp14_superpoincare", "osp14_super", "superpoincare", "contraction", "Lim_c", "OSp(1|4) ⇝ SuperPoincaré Wigner–İnönü contraction", "InfoGeometry.Categorical.Erlangen2FunctorOntology.contractionBracket_c_zero_abelian_p"),
        PhylogenyEdge("con_so23_poincare", "so23_ads4", "poincare_13", "contraction", "Lim_c", "SO(2,3) ⇝ Poincaré(1,3) cosmological-constant contraction", "InfoGeometry.Categorical.Erlangen2FunctorOntology.contraction_pauliLubanski_casimir_link"),
        PhylogenyEdge("tw_sl41_su221", "sl41_super", "su221_super", "real_form_twist", "Twist_σ", "SL(4|1) ↔ SU(2,2|1) super-Hermitian real-form involution", "InfoGeometry.Superalgebra.FiveGradedSuperalgebraFamilies.su221_complex_decomp"),
        PhylogenyEdge("tw_parakahler_kahler", "parakahler_gr", "kahler_gr", "real_form_twist", "Twist_σ", "ParaKähler (ε=+1) ↔ Kähler (ε=-1) Wick/Cartan twist", "InfoGeometry.Categorical.Erlangen2FunctorOntology.twistUnifiedCartanComplex_preserves_theta"),
        PhylogenyEdge("tw_so55_so10", "so55_lie", "so10_lie", "real_form_twist", "Twist_σ", "SO(5,5) ↔ SO(10) split-vs-compact real form twist", "InfoGeometry.Orthogonal.O55ParaKahlerComplexSMBridge.cartan_split_isCompl"),
        PhylogenyEdge("dbl_o55_krein4n", "o55_group", "krein_4n", "doubling", "D_Krein", "O(5,5) ↦ ℝ^{4N} (Krein doubled) forcing even signature (2p, 2q)", "InfoGeometry.Krein.DoubleRealKreinGrading.doubled_signature_both_even"),
        PhylogenyEdge("dbl_nambu_4n", "nambu_pn_2n", "nambu_4n", "doubling", "D_Nambu", "Nambu (p,n) ↦ 4N×4N proton-neutron T=1/T=0 block doubling", "InfoGeometry.Nuclear.IsospinNambuFourBlockDoubling.pnNambu4H_charge_conjugation"),
        PhylogenyEdge("dbl_cl44_cl55", "cl44_cl11_tensor", "cl55_algebra", "doubling", "D_Krein", "Cl(4,4) ⊗ Cl(1,1) ≃ Cl(5,5) Bott periodicity doubling", "InfoGeometry.Krein.DoubleRealKreinGrading.clPQ_succ_succ_equiv_tensor"),
        PhylogenyEdge("lim_weyl_poisson", "weyl_moyal_hbar", "poisson_4d", "classical_limit", "ℏ→0", "Weyl-Moyal ⋆_ℏ ↦ Poisson 4D classical limit", "InfoGeometry.SuperGrassmannian.QuantizedSuperGrassmannianSeamBridge.weylMoyal_classical_limit_and_first_order"),
        PhylogenyEdge("lim_qtorus_torus", "quantum_torus_theta", "classical_torus", "classical_limit", "θ→0", "Quantum Torus 𝕋²_θ ↦ Classical 𝕋² dequantization", "InfoGeometry.SuperGrassmannian.QuantizedSuperGrassmannianSeamBridge.twistedModeMul_theta_zero"),
        PhylogenyEdge("lim_osp_kks", "osp_seam_quantized", "classical_kks_gr", "classical_limit", "ℏ,θ→0", "OSp Seam ↦ Classical KKS 3-layer seam reduction", "InfoGeometry.SuperGrassmannian.QuantizedSuperGrassmannianSeamBridge.three_layer_classical_seam_reduction"),
        PhylogenyEdge("nogo_o55_j", "o55_group", "krein_4n", "no_go", "NoGo", "O(5,5) admits no orthogonal complex structure J, forcing Krein doubling", "InfoGeometry.Orthogonal.O55SubgroupsAndComplexObstruction.no_orthogonal_complex_structure_55"),
        PhylogenyEdge("nogo_ospmat_ccr", "osp_mat_ccr", "osp_seam_quantized", "no_go", "NoGo", "Finite OSpMat CCR trace obstruction Tr([A,B])=0 ≠ Tr(ℏI)", "InfoGeometry.SuperGrassmannian.QuantizedSuperGrassmannianSeamBridge.ospMat_ccr_trace_obstruction"),
        PhylogenyEdge("nogo_pure_hfb", "pure_hfb_state", "drazin_core", "no_go", "NoGo", "Pure-state spectral commutator [R, ∇S]=0 stalls entropy production", "InfoGeometry.SuperGrassmannian.pure_hfb_commutator_entropy_obstruction"),
    ]

    generators = PhylogenyGenerator[
        PhylogenyGenerator("gen_t3", "su2_isospin", "T_3", "Lambda•H1", "(+1/2, -1/2) on (p, n)", "even", "T_3^2 in T^2", "mass_splitting_mn_mp", "InfoGeometry.Nuclear.ManyNucleonFockAlgebra.wignerSU4Isospin"),
        PhylogenyGenerator("gen_tau_pm", "su2_isospin", "T_±", "Lambda•H1", "±1 isospin ladder", "even", "1/2 (T_+ T_- + T_- T_+)", "coulomb_vc", "InfoGeometry.Synthesis.ManyNucleonFockSymmetryBridge.fockIsospinSU2Gen"),
        PhylogenyGenerator("gen_su4_gt", "wigner_su4", "Y_{ij} (Gamow–Teller)", "Lambda•H1", "(±1, ±1) spin-isospin root", "even", "Y_{ij}^2 in C₂(SU(4))", "coulomb_vc", "InfoGeometry.Synthesis.ManyNucleonFockSymmetryBridge.wignerSU4GamowTeller_mem_spinIsospinGenerators1"),
        PhylogenyGenerator("gen_cl55_so", "so55_lie", "B_{ab} = (1/4)[Γ_a, Γ_b]", "Cl(5,5)", "so(5,5) root bivector", "even (Cl²(5,5))", "B_{ab} B^{ab}", "spin_orbit_vls", "InfoGeometry.Clifford.Cl55Matrix32SpinLieEquiv.bivectorLieEquivSpinSubalgebra"),
        PhylogenyGenerator("gen_su3_gluon", "su3_color", "T^a_{SU(3)} (color root)", "Cl(5,5)", "SU(3)_c root in GL(5,ℂ)", "even", "C₂(SU(3)_c) = 4/3", nothing, "InfoGeometry.Physics.Cl55WignerSU4Embedding.colorRootGluon"),
        PhylogenyGenerator("gen_nambu_pair", "nambu_4n", "Δ_{T=1}, Δ_{T=0}", "R^{4N}", "off-diagonal Nambu ±2", "charge-conjugate odd", "pairing gap energy Δ²", "pairing_t1_t0", "InfoGeometry.Nuclear.IsospinNambuFourBlockDoubling.pnNambu4H"),
        PhylogenyGenerator("gen_drazin_core_proj", "drazin_core", "P_core = M M^D", "R^{4N}", "0 (Cartan-commuting)", "even idempotent", "core rank projector", "drazin_q_rad", "InfoGeometry.Synthesis.DrazinCoreCartanNoetherBridge.coreD"),
        PhylogenyGenerator("gen_pauli_occ", "pauli_fock_vac", "R_p (occupied proton projector)", "Lambda•H1", "0 (Pauli projector)", "even idempotent", "Pauli blocking factor (1 - R_p)", "pauli_blocking_1_rp", "InfoGeometry.Nuclear.ManyNucleonFockAlgebra.protonProj1"),
        PhylogenyGenerator("gen_sl41_z", "sl41_super", "Z_grade", "Gr(p|q)", "5-grading Cartan element", "even (grade 0)", "STr(Z_grade^2) = 4", nothing, "InfoGeometry.Superalgebra.FiveGradedSuperalgebraFamilies.sl41Z_grade"),
        PhylogenyGenerator("gen_osp14_q", "osp14_super", "Q_α (OSp supercharge)", "Gr(p|q)", "+1 grade odd", "odd (Γ₅ Q Γ₅ = -Q)", "{Q, Q} ∈ g₊₂", nothing, "InfoGeometry.Superalgebra.FiveGradedSuperalgebraFamilies.osp14Q"),
        PhylogenyGenerator("gen_superpoincare_p", "superpoincare", "P_μ (translation)", "Gr(p|q)", "+2 nilpotent ideal", "even (grade +2)", "P² = M² (STr(P_μ P_ν) = 0)", nothing, "InfoGeometry.Superalgebra.FiveGradedSuperalgebraFamilies.sl41P"),
    ]

    breaking_terms = SymmetryBreakingTerm[
        SymmetryBreakingTerm("mass_splitting_mn_mp", "m_n - m_p", "su2_isospin", "u1_t3", "Lambda•H1", "InfoGeometry.Synthesis.ManyNucleonFockSymmetryBridge.isospin_broken_of_mass_ne"),
        SymmetryBreakingTerm("coulomb_vc", "V_C", "wigner_su4", "u1_z_u1_n", "Lambda•H1", "InfoGeometry.Nuclear.IsobaricMultipletIMMEAndGarveyKelson.coulombDisplacementEnergy_pos"),
        SymmetryBreakingTerm("spin_orbit_vls", "V_{ls}", "wigner_su4", "su2_isospin", "Cl(5,5)", "InfoGeometry.Physics.Cl55WignerSU4Embedding.collective_spin_orbit_preserves_isospin_breaks_su4"),
        SymmetryBreakingTerm("pairing_t1_t0", "Δ_{T=1}/Δ_{T=0}", "u1_n", "nambu_z2", "R^{4N}", "InfoGeometry.Nuclear.IsospinNambuFourBlockDoubling.pnNambu4H"),
        SymmetryBreakingTerm("drazin_q_rad", "Q_rad", "nambu_4n", "drazin_core", "R^{4N}", "InfoGeometry.Synthesis.DrazinCoreCartanNoetherBridge.coreD_zero_leakage"),
        SymmetryBreakingTerm("pauli_blocking_1_rp", "1 - R_p", "u1_n", "pauli_fock_vac", "Lambda•H1", "InfoGeometry.Nuclear.NeutronStabilizationPauliCartanBridge.pauli_blocking_annihilates"),
    ]

    return NuclearPhylogenyTable(
        "1.0.0",
        copy(CANONICAL_CARRIERS),
        copy(CANONICAL_EDGE_KINDS),
        nodes,
        edges,
        generators,
        breaking_terms,
    )
end

# ---------------------------------------------------------------------------
# 4. Consistency & Cross-Repo JSON Parity Verification
# ---------------------------------------------------------------------------

"""
    verify_phylogeny_table_consistency(table::NuclearPhylogenyTable) -> NamedTuple

Verify all structural, carrier, edge-kind, generator-carrier, and symmetry-breaking
invariants on `table`.
"""
function verify_phylogeny_table_consistency(table::NuclearPhylogenyTable)
    node_map = Dict{String,PhylogenyNode}(n.id => n for n in table.nodes)
    bt_map = Dict{String,SymmetryBreakingTerm}(b.id => b for b in table.breaking_terms)

    schema_ok = table.schema_version == "1.0.0"
    unique_node_ids = length(node_map) == length(table.nodes)
    unique_edge_ids = length(Set(e.id for e in table.edges)) == length(table.edges)
    unique_gen_ids = length(Set(g.id for g in table.generators)) == length(table.generators)
    unique_bt_ids = length(bt_map) == length(table.breaking_terms)

    carriers_decl_ok = Set(CANONICAL_CARRIERS) ⊆ Set(table.carriers)
    node_carriers = Set(n.carrier for n in table.nodes)
    all_carriers_covered = all(c -> c in node_carriers, CANONICAL_CARRIERS)

    edge_kinds_decl_ok = Set(CANONICAL_EDGE_KINDS) ⊆ Set(table.edge_kinds)
    present_edge_kinds = Set(e.kind for e in table.edges)
    all_edge_kinds_covered = all(k -> k in present_edge_kinds, CANONICAL_EDGE_KINDS)

    edges_valid = all(
        e -> haskey(node_map, e.source) && haskey(node_map, e.target) && (e.kind in table.edge_kinds),
        table.edges,
    )

    generators_valid = all(table.generators) do g
        haskey(node_map, g.symmetry_id) || return false
        node_map[g.symmetry_id].carrier == g.carrier || return false
        if g.breaking_term_id !== nothing
            haskey(bt_map, g.breaking_term_id) || return false
        end
        return true
    end

    breaking_terms_valid = all(table.breaking_terms) do b
        haskey(node_map, b.broken_symmetry) &&
        haskey(node_map, b.preserved_subgroup) &&
        !isempty(b.symbol) &&
        !isempty(b.target_carrier) &&
        !isempty(b.lean_theorem)
    end
    present_bt_symbols = Set(b.symbol for b in table.breaking_terms)
    all_breaking_symbols_covered = all(s -> s in present_bt_symbols, MANDATORY_BREAKING_SYMBOLS)

    ok = schema_ok && unique_node_ids && unique_edge_ids && unique_gen_ids && unique_bt_ids &&
         carriers_decl_ok && all_carriers_covered && edge_kinds_decl_ok && all_edge_kinds_covered &&
         edges_valid && generators_valid && breaking_terms_valid && all_breaking_symbols_covered

    return (;
        ok,
        schema_ok,
        unique_node_ids,
        unique_edge_ids,
        unique_gen_ids,
        unique_bt_ids,
        carriers_decl_ok,
        all_carriers_covered,
        edge_kinds_decl_ok,
        all_edge_kinds_covered,
        edges_valid,
        generators_valid,
        breaking_terms_valid,
        all_breaking_symbols_covered,
        n_nodes=length(table.nodes),
        n_edges=length(table.edges),
        n_generators=length(table.generators),
        n_breaking_terms=length(table.breaking_terms),
    )
end

"""
    verify_phylogeny_json_parity(lean_json_path, julia_json_path=default_phylogeny_json_path()) -> NamedTuple

Verify exact parsed JSON parity across Lean's exported JSON, Julia's mirrored JSON,
`load_nuclear_phylogeny_matrix`, and `build_canonical_nuclear_phylogeny_matrix()`.
"""
function verify_phylogeny_json_parity(
    lean_json_path::AbstractString,
    julia_json_path::AbstractString=default_phylogeny_json_path(),
)
    lean_raw = parse_json(read(lean_json_path, String))
    julia_raw = parse_json(read(julia_json_path, String))
    raw_equal = (lean_raw == julia_raw)

    tbl_lean = load_nuclear_phylogeny_matrix(lean_json_path)
    tbl_julia = load_nuclear_phylogeny_matrix(julia_json_path)
    tbl_canon = build_canonical_nuclear_phylogeny_matrix()

    decoded_equal = (tbl_lean == tbl_julia) && (tbl_julia == tbl_canon)
    roundtrip_equal = (parse_json(to_json(tbl_canon)) == julia_raw)
    cons = verify_phylogeny_table_consistency(tbl_julia)

    return (;
        ok=(raw_equal && decoded_equal && roundtrip_equal && cons.ok),
        raw_equal,
        decoded_equal,
        roundtrip_equal,
        consistency=cons,
    )
end

# ---------------------------------------------------------------------------
# 5. Live Operator Verification Across All 4 Carriers & 5 Phylogeny Operations
# ---------------------------------------------------------------------------

"""
    verify_phylogeny_live_operators() -> NamedTuple

Exercises live operators from `Clifford55EmbeddedAlgebras`, `CayleyBottKreinOctonions`,
`CoordinateFreeMetriplecticSouriau`, `NuclearCelestialAtlas`, and `DrazinCoreNilpotentSchur`
corresponding to the nodes and edges of `NuclearPhylogenyMatrix`.
"""
function verify_phylogeny_live_operators()
    CFMS = CoordinateFreeMetriplecticSouriau
    Atlas = NuclearCelestialAtlas
    DCNS = DrazinCoreNilpotentSchur

    # 1. Cl(5,5): Gammas, Witt 3-grading gl(5), su(3)×su(2)×u(1), Cartan split, Spin(4,4) triality
    gammas = CFMS.cl55_gamma_matrices()
    clifford_55_ok = length(gammas) == 10 &&
                     norm(gammas[1] * gammas[1] - Matrix{Float64}(I, 32, 32)) < 1e-12 &&
                     norm(gammas[6] * gammas[6] + Matrix{Float64}(I, 32, 32)) < 1e-12

    g5 = [0.2 0.1 0.0 0.0 0.0;
         -0.1 0.3 0.1 0.0 0.0;
          0.0 0.0 -0.4 0.1 0.0;
          0.0 0.0 0.0 0.15 0.05;
          0.0 0.0 0.0 -0.05 -0.25]
    Z5 = zeros(Float64, 5, 5)
    P5 = copy(Z5); P5[1, 2] = 0.4; P5[2, 1] = -0.4
    Q5 = copy(Z5); Q5[3, 5] = -0.3; Q5[5, 3] = 0.3
    gl5_res = CFMS.gl5_three_grading_o55(g5, P5, Q5)
    cartan_res = CFMS.so5_oplus_so5_cartan_split(gl5_res.matrix_so55)

    # Anti-Hermitian traceless generators of su(3) and su(2)
    su3_gen = ComplexF64[0 1 0; -1 0 0; 0 0 0]
    su2_gen = ComplexF64[0 1im; 1im 0]
    sm_res = CFMS.su3_su2_u1_in_gl5c(su3_gen, su2_gen, 0.5)

    # Spin(4,4) triality on an 8×8 element of so(4,4)
    X8 = zeros(Float64, 8, 8)
    X8[1, 2] = 0.5; X8[2, 1] = -0.5
    X8[5, 6] = 0.3; X8[6, 5] = -0.3
    triality_res = CFMS.spin44_triality_automorphism(X8)

    # 2. Cayley / Bott / Krein 4N / Split Octonions
    krein4n = CFMS.doubled_krein_bigraded_system(2)
    bott_step = CFMS.bott_cl_step_matrix(Matrix{Float64}[], 0, 0)
    cl11_ok = bott_step.ok && bott_step.p_new == 1 && bott_step.q_new == 1
    B_biv = 0.25 .* (gammas[1] * gammas[2] .- gammas[2] * gammas[1])
    cayley_res = CFMS.clifford_cayley_rotor(0.2 .* B_biv, gammas)
    oct_res = CFMS.octonion_left_right_operators(; split=true)

    # 3. Gr(p|q): 5-graded superalgebras, g0 vs g_{+2} supertrace split, Klein Casimirs
    sl41 = CFMS.build_sl41_5graded()
    osp14 = CFMS.build_osp14_5graded()
    spo = CFMS.build_superpoincare_5graded()
    v_sl41 = CFMS.verify_five_graded_algebra_family(sl41)
    v_osp14 = CFMS.verify_five_graded_algebra_family(osp14)
    v_spo = CFMS.verify_five_graded_algebra_family(spo)
    g0_gp2_sl41 = CFMS.verify_g0_vs_gp2_supertrace_split(sl41)

    P_vec = Float64[5.0, 1.0, -0.5, 2.0]
    M_lor = Float64[
        0.0  0.2 -0.1  0.3;
        0.2  0.0 -0.4  0.1;
       -0.1  0.4  0.0 -0.2;
        0.3 -0.1  0.2  0.0
    ]
    ch = cosh(0.4); sh = sinh(0.4)
    Lambda_boost = Float64[
        ch   sh   0.0  0.0;
        sh   ch   0.0  0.0;
        0.0  0.0  1.0  0.0;
        0.0  0.0  0.0  1.0
    ]
    klein_res = CFMS.verify_klein_casimir_invariants(P_vec, M_lor, Lambda_boost)

    # 4. NuclearCelestialAtlas: Platonic design & Majorana chiral volume
    c_tet = ComplexF64[sqrt(1.0 / 3.0), 0.0, 0.0, sqrt(2.0 / 3.0), 0.0]
    stars_tet = Atlas.majorana_stars_from_spin_state(2, c_tet)
    design_tet = Atlas.platonic_design_tensors(stars_tet)
    atlas_ok = design_tet.T1 < 1e-12 && design_tet.T2 < 1e-12 &&
               length(stars_tet) == 4 &&
               abs(Atlas.majorana_chiral_volume(stars_tet)) > 0.1

    # 5. DrazinCoreNilpotentSchur: Core_D vs Q_rad on index-2 nilpotent block
    S = ComplexF64[1.0 0.2 0.0; 0.0 1.0 0.3; 0.0 0.0 1.0]
    A_blk = ComplexF64[2.5 0.0 0.0; 0.0 0.0 1.0; 0.0 0.0 0.0]
    A_draz = S * A_blk * inv(S)
    dr = DCNS.ns_drazin(A_draz, 2; tol=1e-12)
    leakage_err = max(norm(dr.P_D * dr.Q_D), norm(dr.Q_D * dr.P_D))
    drazin_ok = dr.converged && dr.drazin_err < 1e-10 &&
                dr.radical_pow_err < 1e-10 && norm(dr.Q_D) > 0.5 && leakage_err < 1e-11

    ok = clifford_55_ok && gl5_res.ok && cartan_res.ok && sm_res.ok && triality_res.ok &&
         krein4n.ok && cl11_ok && cayley_res.is_spin0 && oct_res.ok &&
         v_sl41.ok && v_osp14.ok && v_spo.ok && g0_gp2_sl41.ok && klein_res.ok &&
         atlas_ok && drazin_ok

    return (;
        ok,
        clifford_55_ok,
        gl5_ok=gl5_res.ok,
        cartan_ok=cartan_res.ok,
        sm_ok=sm_res.ok,
        triality_ok=triality_res.ok,
        krein4n_ok=krein4n.ok,
        cl11_ok,
        cayley_spin0=cayley_res.is_spin0,
        octonion_ok=oct_res.ok,
        sl41_ok=v_sl41.ok,
        osp14_ok=v_osp14.ok,
        superpoincare_ok=v_spo.ok,
        g0_gp2_ok=g0_gp2_sl41.ok,
        klein_ok=klein_res.ok,
        atlas_ok,
        drazin_ok,
        leakage_err,
    )
end

end # module NuclearPhylogenyMatrix
