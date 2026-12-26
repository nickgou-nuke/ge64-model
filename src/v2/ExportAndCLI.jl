# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 InfoGeometry Engine Contributors
# Clean-room unified declarative CLI (input.toml), RIPL-3 / 80-column ENSDF
# card & ENSDF CSV exporters, and format validators.

"""
    ExportAndCLI

Standalone, stdlib-only Julia module implementing:
1. Declarative TOML input parsing and validation (`parse_v2_input`).
2. End-to-end v2.0 nuclear physics CLI pipeline (`run_v2_cli`) connecting
   R1 (`DensityDependentRMF`), R2 (`TimeOddBlockingPnRHB`), R3 (`Collective5DCH`),
   R4 (`BerggrenGamowBasis`), R5 (`ReactionDWBACurrents`), and R6 export.
3. IAEA RIPL-3 level/gamma exporter and validator (`export_ripl3_levels`,
   `validate_ripl3_file`).
4. Strict 80-column ENSDF card exporter and validator (`export_ensdf_cards`,
   `validate_ensdf_cards`) and ENSDF CSV exporter (`export_ensdf_csv`) matching
   the repository's `data/ensdf_gammas_*.csv` schema.
"""
module ExportAndCLI

using LinearAlgebra
using Printf
using Dates
using TOML

# Resolve sibling/parent modules cleanly: reuse NuclearV2 / InfoGeometryV2 modules
# when loaded inside the package, or include them only when loaded standalone.
function _resolve_sibling_or_parent_module(sym::Symbol)
    if isdefined(@__MODULE__, sym)
        return getfield(@__MODULE__, sym)
    end
    pm1 = parentmodule(@__MODULE__)
    if isdefined(pm1, sym)
        return getfield(pm1, sym)
    end
    pm2 = parentmodule(pm1)
    if isdefined(pm2, sym)
        return getfield(pm2, sym)
    end
    if isdefined(Main, :NuclearV2)
        nv2 = getfield(Main, :NuclearV2)
        if isdefined(nv2, sym)
            return getfield(nv2, sym)
        end
    end
    return nothing
end

for (modsym, fname) in (
    (:DensityDependentRMF, "DensityDependentRMF.jl"),
    (:TimeOddBlockingPnRHB, "TimeOddBlockingPnRHB.jl"),
    (:Collective5DCH, "Collective5DCH.jl"),
    (:BerggrenGamowBasis, "BerggrenGamowBasis.jl"),
    (:ReactionDWBACurrents, "ReactionDWBACurrents.jl"),
)
    resolved = _resolve_sibling_or_parent_module(modsym)
    if resolved !== nothing
        @eval const $modsym = $resolved
    elseif !isdefined(@__MODULE__, modsym)
        include(joinpath(@__DIR__, fname))
    end
end

for (modsym, relpath) in (
    (:EMTransitions, joinpath("..", "Transitions", "EMTransitions.jl")),
    (:TriaxialNL3RHB, joinpath("..", "NL3RHB", "TriaxialNL3RHB.jl")),
    (:AMPGCM3D, joinpath("..", "AMPGCM", "AMPGCM3D.jl")),
)
    resolved = _resolve_sibling_or_parent_module(modsym)
    if resolved !== nothing
        @eval const $modsym = $resolved
    elseif !isdefined(@__MODULE__, modsym)
        include(joinpath(@__DIR__, relpath))
    end
end

export parse_v2_input,
       run_v2_cli,
       export_ripl3_levels,
       export_ensdf_cards,
       export_ensdf_csv,
       validate_ripl3_file,
       validate_ensdf_cards

const _REQUIRED_SECTIONS = (
    "nucleus",
    "functional",
    "collective_5dch",
    "berggren",
    "reaction_dwba",
    "double_beta",
    "export",
)

# ---------------------------------------------------------------------------
# Internal Helpers: Safe Property/Dict Access, Spin-Parity & Formatting
# ---------------------------------------------------------------------------

function _getv(obj, keys::Tuple, default=nothing)
    if obj isa AbstractDict
        for k in keys
            ks = String(k)
            if haskey(obj, ks) && obj[ks] !== nothing
                return obj[ks]
            elseif haskey(obj, k) && obj[k] !== nothing
                return obj[k]
            end
        end
        return default
    else
        for k in keys
            sym = k isa Symbol ? k : Symbol(k)
            if hasproperty(obj, sym)
                v = getproperty(obj, sym)
                v !== nothing && return v
            end
        end
        return default
    end
end

function _parse_jp(jp_str::AbstractString)::Tuple{Float64,Int}
    s = strip(replace(String(jp_str), "(" => "", ")" => "", "[" => "", "]" => ""))
    isempty(s) && return (0.0, 1)
    par = 1
    if endswith(s, "+")
        par = 1
        s = strip(s[1:end-1])
    elseif endswith(s, "-")
        par = -1
        s = strip(s[1:end-1])
    end
    isempty(s) && return (0.0, par)
    if occursin("/", s)
        parts = split(s, "/")
        num = tryparse(Float64, strip(parts[1]))
        den = tryparse(Float64, strip(parts[2]))
        if num !== nothing && den !== nothing && den != 0.0
            return (num / den, par)
        end
    end
    val = tryparse(Float64, s)
    return (val === nothing ? 0.0 : val, par)
end

function _format_jp(J::Real, parity::Int)::String
    jf = Float64(J)
    pstr = parity >= 0 ? "+" : "-"
    if abs(jf - round(jf)) < 1e-6
        return string(round(Int, jf), pstr)
    else
        two_j = round(Int, 2.0 * jf)
        return string(two_j, "/2", pstr)
    end
end

function _pad80(s::AbstractString)::String
    str = String(s)
    # Replace non-ASCII characters defensively to keep strict 80-byte/column ASCII
    ascii_str = String([isascii(c) ? c : ' ' for c in str])
    n = length(ascii_str)
    if n == 80
        return ascii_str
    elseif n < 80
        return ascii_str * (" "^(80 - n))
    else
        return ascii_str[1:80]
    end
end

function _format_nucid(A::Int, symbol::AbstractString)::String
    sym = uppercase(strip(String(symbol)))
    length(sym) > 2 && (sym = sym[1:2])
    return @sprintf("%3d%-2s", A, sym)[1:5]
end

function _level_energy_MeV(lv)::Float64
    v_mev = _getv(lv, (:energy_MeV, :E_MeV), nothing)
    v_mev !== nothing && return Float64(v_mev)
    v_kev = _getv(lv, (:energy_keV, :E_keV), nothing)
    v_kev !== nothing && return Float64(v_kev) / 1000.0
    v = _getv(lv, (:energy, :E), 0.0)
    return Float64(v)
end

function _level_energy_keV(lv)::Float64
    v_kev = _getv(lv, (:energy_keV, :E_keV), nothing)
    v_kev !== nothing && return Float64(v_kev)
    v_mev = _getv(lv, (:energy_MeV, :E_MeV), nothing)
    v_mev !== nothing && return Float64(v_mev) * 1000.0
    v = _getv(lv, (:energy, :E), 0.0)
    return Float64(v)
end

function _gamma_energy_MeV(g)::Float64
    v_mev = _getv(g, (:energy_MeV, :E_MeV), nothing)
    v_mev !== nothing && return Float64(v_mev)
    v_kev = _getv(g, (:energy_keV, :E_keV), nothing)
    v_kev !== nothing && return Float64(v_kev) / 1000.0
    v = _getv(g, (:energy, :E), 0.0)
    return Float64(v)
end

function _gamma_energy_keV(g)::Float64
    v_kev = _getv(g, (:energy_keV, :E_keV), nothing)
    v_kev !== nothing && return Float64(v_kev)
    v_mev = _getv(g, (:energy_MeV, :E_MeV), nothing)
    v_mev !== nothing && return Float64(v_mev) * 1000.0
    v = _getv(g, (:energy, :E), 0.0)
    return Float64(v)
end

# ---------------------------------------------------------------------------
# 1. Declarative TOML Input Parser
# ---------------------------------------------------------------------------

"""
    parse_v2_input(toml_path::AbstractString) -> Dict{String,Any}

Parse and validate a declarative v2.0 `input.toml` configuration file using
stdlib `TOML.parsefile`. Ensures all required sections (`nucleus`, `functional`,
`collective_5dch`, `berggren`, `reaction_dwba`, `double_beta`, `export`) and
essential nucleus metadata (`Z`, `N`, `symbol`) are present and well-typed.
"""
function parse_v2_input(toml_path::AbstractString)::Dict{String,Any}
    isfile(toml_path) || throw(ArgumentError("TOML input file does not exist: $toml_path"))
    raw = TOML.parsefile(toml_path)
    cfg = Dict{String,Any}(raw)

    for sec in _REQUIRED_SECTIONS
        haskey(cfg, sec) || throw(ArgumentError("Missing required TOML section [$sec] in $toml_path"))
        cfg[sec] isa AbstractDict || throw(ArgumentError("TOML section [$sec] must be a table"))
    end

    nuc = cfg["nucleus"]
    haskey(nuc, "Z") || throw(ArgumentError("Missing [nucleus].Z in $toml_path"))
    haskey(nuc, "N") || throw(ArgumentError("Missing [nucleus].N in $toml_path"))
    haskey(nuc, "symbol") || throw(ArgumentError("Missing [nucleus].symbol in $toml_path"))
    Z = Int(nuc["Z"])
    N = Int(nuc["N"])
    Z >= 1 && N >= 1 || throw(ArgumentError("[nucleus].Z and [nucleus].N must be positive integers"))

    if !haskey(nuc, "A")
        nuc["A"] = Z + N
    end

    return cfg
end

# ---------------------------------------------------------------------------
# 2. IAEA RIPL-3 Exporter & Validator
# ---------------------------------------------------------------------------

"""
    export_ripl3_levels(path, Z, A, symbol, levels, gammas) -> String

Write an IAEA RIPL-3 level and gamma-decay scheme file to `path` and return `String(path)`.
`levels` and `gammas` elements may be `NamedTuple`s or `Dict`s.
"""
function export_ripl3_levels(
    path::AbstractString,
    Z::Int,
    A::Int,
    symbol::AbstractString,
    levels::AbstractVector,
    gammas::AbstractVector;
    Sn_MeV::Union{Nothing,Float64}=nothing,
    Sp_MeV::Union{Nothing,Float64}=nothing,
)::String
    isempty(levels) && throw(ArgumentError("levels cannot be empty for RIPL-3 export"))
    out_path = String(path)
    dir = dirname(abspath(out_path))
    !isempty(dir) && mkpath(dir)

    n_levels = length(levels)
    n_gammas = length(gammas)
    sym_up = uppercase(strip(String(symbol)))
    nuc_tag = string(A, sym_up)

    # Map level identifiers (explicit :idx / :level_idx or 1-based position) to 1..n_levels
    idx_map = Dict{Int,Int}()
    for (pos, lv) in enumerate(levels)
        explicit_idx = _getv(lv, (:idx, :level_idx), nothing)
        if explicit_idx !== nothing
            idx_map[Int(explicit_idx)] = pos
        else
            idx_map[pos] = pos
        end
    end

    # Group gammas by 1-based initial level position
    gammas_by_level = [Any[] for _ in 1:n_levels]
    for g in gammas
        s_raw = _getv(g, (:start_level_idx, :initial_idx, :i_level), nothing)
        s_raw === nothing && throw(ArgumentError("Gamma entry missing start_level_idx / initial_idx"))
        s_pos = get(idx_map, Int(s_raw), nothing)
        if s_pos === nothing
            # Fallback for 0-based vs 1-based mismatch
            s_pos = (1 <= Int(s_raw) <= n_levels) ? Int(s_raw) : Int(s_raw) + 1
        end
        1 <= s_pos <= n_levels || throw(ArgumentError("Invalid gamma initial level index $s_raw"))
        push!(gammas_by_level[s_pos], g)
    end

    # Use caller-supplied separation energies (e.g. from R1 RMF) or semi-empirical fallback
    Sn_val = Sn_MeV === nothing ? (8.0 + 4.0 * ((Z - (A - Z)) / max(A, 1)) + 4.0 * (iseven(A - Z) ? 1.0 : -0.3)) : Sn_MeV
    Sp_val = Sp_MeV === nothing ? (7.5 - 4.0 * ((Z - (A - Z)) / max(A, 1)) + 2.0 * (iseven(Z) ? 1.0 : -0.3)) : Sp_MeV

    open(out_path, "w") do io
        @printf(io, "%-6s%5d%5d%5d%5d%5d%12.6f%12.6f\n",
                nuc_tag, A, Z, n_levels, n_gammas, n_levels, Sn_val, Sp_val)
        for (pos, lv) in enumerate(levels)
            E_MeV = _level_energy_MeV(lv)
            jp_raw = _getv(lv, (:jp, :spin_parity), nothing)
            J_val = _getv(lv, (:J, :spin), nothing)
            par_val = _getv(lv, (:parity,), nothing)
            if jp_raw !== nothing
                Jp, Pp = _parse_jp(String(jp_raw))
                J = J_val === nothing ? Jp : Float64(J_val)
                par = par_val === nothing ? Pp : Int(par_val)
                jp_str = String(jp_raw)
            else
                J = J_val === nothing ? 0.0 : Float64(J_val)
                par = par_val === nothing ? 1 : (Int(par_val) >= 0 ? 1 : -1)
                jp_str = _format_jp(J, par)
            end
            t12 = Float64(_getv(lv, (:half_life_s, :T12, :half_life), pos == 1 ? 1.0e2 : 1.0e-12))
            g_list = gammas_by_level[pos]
            @printf(io, "%3d %10.6f %5.1f %2d %10.3e %3d  %-8s\n",
                    pos, E_MeV, J, par, t12, length(g_list), jp_str)

            # Compute normalized branching probabilities Pg from relative intensities
            ri_vals = Float64[max(0.0, Float64(_getv(g, (:relative_intensity, :I_gamma, :ri), 100.0))) for g in g_list]
            ri_sum = sum(ri_vals)
            for (gi, g) in enumerate(g_list)
                f_raw = _getv(g, (:end_level_idx, :final_idx, :f_level), nothing)
                f_raw === nothing && throw(ArgumentError("Gamma entry missing end_level_idx / final_idx"))
                f_pos = get(idx_map, Int(f_raw), nothing)
                if f_pos === nothing
                    f_pos = (1 <= Int(f_raw) <= n_levels) ? Int(f_raw) : Int(f_raw) + 1
                end
                1 <= f_pos < pos || throw(ArgumentError("RIPL-3 gamma final level $f_pos must be < initial level $pos"))
                Eg_MeV = _gamma_energy_MeV(g)
                Ig = ri_vals[gi]
                Pg = ri_sum > 0.0 ? Ig / ri_sum : 1.0 / max(length(g_list), 1)
                icc = Float64(_getv(g, (:tot_conv_coeff, :icc), 0.0))
                mult = String(_getv(g, (:multipolarity, :mult), "E2"))
                @printf(io, "    %4d %10.6f %10.4e %10.4e %10.4e  %-8s\n",
                        f_pos, Eg_MeV, Pg, Ig, icc, mult)
            end
        end
    end

    return out_path
end

"""
    validate_ripl3_file(path::AbstractString) -> NamedTuple

Parse and validate an exported RIPL-3 level/gamma file, returning
`(; ok::Bool, n_levels::Int, n_gammas::Int, errors::Vector{String})`.
"""
function validate_ripl3_file(path::AbstractString)
    errors = String[]
    if !isfile(path)
        push!(errors, "File not found: $path")
        return (ok = false, n_levels = 0, n_gammas = 0, errors = errors)
    end
    lines = readlines(path)
    if isempty(lines)
        push!(errors, "RIPL-3 file is empty")
        return (ok = false, n_levels = 0, n_gammas = 0, errors = errors)
    end

    hdr_toks = split(strip(lines[1]))
    if length(hdr_toks) < 6
        push!(errors, "Malformed RIPL-3 header line: $(lines[1])")
        return (ok = false, n_levels = 0, n_gammas = 0, errors = errors)
    end

    A_hdr = tryparse(Int, hdr_toks[2])
    Z_hdr = tryparse(Int, hdr_toks[3])
    n_lev_hdr = tryparse(Int, hdr_toks[4])
    n_gam_hdr = tryparse(Int, hdr_toks[5])
    if A_hdr === nothing || Z_hdr === nothing || n_lev_hdr === nothing || n_gam_hdr === nothing
        push!(errors, "Failed to parse integer fields in RIPL-3 header")
        return (ok = false, n_levels = 0, n_gammas = 0, errors = errors)
    end
    if Z_hdr < 1 || A_hdr < Z_hdr || n_lev_hdr < 1 || n_gam_hdr < 0
        push!(errors, "Invalid nucleus or counts in RIPL-3 header: Z=$Z_hdr A=$A_hdr n_levels=$n_lev_hdr n_gammas=$n_gam_hdr")
    end

    line_idx = 2
    parsed_levels = 0
    parsed_gammas = 0
    prev_E = -Inf

    for expected_idx in 1:n_lev_hdr
        if line_idx > length(lines)
            push!(errors, "Unexpected EOF while expecting level $expected_idx of $n_lev_hdr")
            break
        end
        ltoks = split(strip(lines[line_idx]))
        line_idx += 1
        if length(ltoks) < 6
            push!(errors, "Malformed level line at line $(line_idx - 1)")
            continue
        end
        lv_idx = tryparse(Int, ltoks[1])
        lv_E = tryparse(Float64, ltoks[2])
        lv_J = tryparse(Float64, ltoks[3])
        lv_par = tryparse(Int, ltoks[4])
        lv_ng = tryparse(Int, ltoks[6])

        if lv_idx === nothing || lv_E === nothing || lv_J === nothing || lv_par === nothing || lv_ng === nothing
            push!(errors, "Non-numeric level record fields at line $(line_idx - 1)")
            continue
        end
        parsed_levels += 1
        if lv_idx != expected_idx
            push!(errors, "Level index mismatch: expected $expected_idx, got $lv_idx")
        end
        if lv_E < -1e-9 || lv_E < prev_E - 1e-6
            push!(errors, "Level energies not non-decreasing at level $lv_idx: E=$lv_E < prev=$prev_E")
        end
        prev_E = lv_E
        if !(lv_par in (-1, 1))
            push!(errors, "Invalid parity $lv_par at level $lv_idx (must be ±1)")
        end
        if lv_ng < 0
            push!(errors, "Negative gamma count $lv_ng at level $lv_idx")
            continue
        end

        for g_k in 1:lv_ng
            if line_idx > length(lines)
                push!(errors, "Unexpected EOF reading gamma $g_k for level $lv_idx")
                break
            end
            gtoks = split(strip(lines[line_idx]))
            line_idx += 1
            if length(gtoks) < 5
                push!(errors, "Malformed gamma line at line $(line_idx - 1)")
                continue
            end
            f_idx = tryparse(Int, gtoks[1])
            Eg = tryparse(Float64, gtoks[2])
            Pg = tryparse(Float64, gtoks[3])
            if f_idx === nothing || Eg === nothing || Pg === nothing
                push!(errors, "Non-numeric gamma fields at line $(line_idx - 1)")
                continue
            end
            parsed_gammas += 1
            if !(1 <= f_idx < expected_idx)
                push!(errors, "Invalid gamma final level $f_idx from initial level $expected_idx")
            end
            if Eg <= 0.0
                push!(errors, "Non-positive gamma energy $Eg at level $expected_idx")
            end
        end
    end

    if parsed_levels != n_lev_hdr
        push!(errors, "Level count mismatch: header=$n_lev_hdr, parsed=$parsed_levels")
    end
    if parsed_gammas != n_gam_hdr
        push!(errors, "Gamma count mismatch: header=$n_gam_hdr, parsed=$parsed_gammas")
    end
    if line_idx <= length(lines)
        remaining = filter(l -> !isempty(strip(l)), lines[line_idx:end])
        if !isempty(remaining)
            push!(errors, "Unexpected trailing lines ($(length(remaining))) in RIPL-3 file")
        end
    end

    return (
        ok = isempty(errors),
        n_levels = parsed_levels,
        n_gammas = parsed_gammas,
        errors = errors,
    )
end

# ---------------------------------------------------------------------------
# 3. Strict 80-Column ENSDF Card Exporter & Validator + ENSDF CSV Exporter
# ---------------------------------------------------------------------------

"""
    export_ensdf_cards(path, Z, A, symbol, levels, gammas) -> String

Write strict 80-column ENSDF records (ID, Q, L, and G cards) for nucleus `(Z, A, symbol)`
to `path` and return `String(path)`.
"""
function export_ensdf_cards(
    path::AbstractString,
    Z::Int,
    A::Int,
    symbol::AbstractString,
    levels::AbstractVector,
    gammas::AbstractVector;
    Sn_MeV::Union{Nothing,Float64}=nothing,
    Sp_MeV::Union{Nothing,Float64}=nothing,
)::String
    isempty(levels) && throw(ArgumentError("levels cannot be empty for ENSDF card export"))
    out_path = String(path)
    dir = dirname(abspath(out_path))
    !isempty(dir) && mkpath(dir)

    nucid = _format_nucid(A, symbol)
    n_levels = length(levels)

    idx_map = Dict{Int,Int}()
    for (pos, lv) in enumerate(levels)
        explicit_idx = _getv(lv, (:idx, :level_idx), nothing)
        if explicit_idx !== nothing
            idx_map[Int(explicit_idx)] = pos
        else
            idx_map[pos] = pos
        end
    end

    gammas_by_level = [Any[] for _ in 1:n_levels]
    for g in gammas
        s_raw = _getv(g, (:start_level_idx, :initial_idx, :i_level), nothing)
        s_raw === nothing && throw(ArgumentError("Gamma entry missing start_level_idx / initial_idx"))
        s_pos = get(idx_map, Int(s_raw), nothing)
        if s_pos === nothing
            s_pos = (1 <= Int(s_raw) <= n_levels) ? Int(s_raw) : Int(s_raw) + 1
        end
        1 <= s_pos <= n_levels || throw(ArgumentError("Invalid gamma initial level index $s_raw"))
        push!(gammas_by_level[s_pos], g)
    end

    # Q-values in keV (use RMF separation energies when provided, else semi-empirical)
    N_neu = A - Z
    asym = (Z - N_neu) / max(A, 1)
    qbm_keV = -12000.0 + 25000.0 * ((N_neu - Z) / max(A, 1))
    sn_keV = Sn_MeV === nothing ? (8000.0 + 4000.0 * asym + 4000.0 * (iseven(N_neu) ? 1.0 : -0.3)) : (1000.0 * Sn_MeV)
    sp_keV = Sp_MeV === nothing ? (7500.0 - 4000.0 * asym + 2000.0 * (iseven(Z) ? 1.0 : -0.3)) : (1000.0 * Sp_MeV)
    qa_keV = -2500.0 + 1500.0 * (A > 140 ? 1.0 : -1.0)

    date_str = Dates.format(Dates.today(), "yyyymm")

    open(out_path, "w") do io
        # 1. ID Card (col 8 == ' ')
        id_line = string(
            nucid,
            "    ",
            @sprintf("%-30s", "ADOPTED LEVELS, GAMMAS"),
            @sprintf("%-26s", "INFOGEOMETRY-V2"),
            @sprintf("%-9s", "2026"),
            @sprintf("%-6s", date_str),
        )
        println(io, _pad80(id_line))

        # 2. Q Card (col 8 == 'Q')
        q_line = string(
            nucid,
            "  Q ",
            @sprintf("%-10s", @sprintf("%.0f.", qbm_keV)),
            "  ",
            @sprintf("%-8s", @sprintf("%.0f.", sn_keV)),
            "  ",
            @sprintf("%-8s", @sprintf("%.0f.", sp_keV)),
            "  ",
            @sprintf("%-8s", @sprintf("%.0f.", qa_keV)),
        )
        println(io, _pad80(q_line))

        # 3. L & G Cards
        for (pos, lv) in enumerate(levels)
            E_keV = _level_energy_keV(lv)
            jp_raw = _getv(lv, (:jp, :spin_parity), nothing)
            if jp_raw !== nothing
                jp_str = String(jp_raw)
            else
                J = Float64(_getv(lv, (:J, :spin), 0.0))
                par = Int(_getv(lv, (:parity,), 1))
                jp_str = _format_jp(J, par)
            end
            t12_str_val = _getv(lv, (:half_life_str,), nothing)
            t12_str = if t12_str_val !== nothing
                String(t12_str_val)
            else
                t12 = _getv(lv, (:half_life_s, :T12, :half_life), nothing)
                t12 === nothing ? "" : @sprintf("%.2E S", Float64(t12))
            end

            e_field = @sprintf("%.2f", E_keV)
            l_line = string(
                nucid,
                "  L ",
                @sprintf("%-10s", e_field),
                "  ",
                @sprintf("%-18s", jp_str[1:min(end, 18)]),
                @sprintf("%-10s", t12_str[1:min(end, 10)]),
            )
            println(io, _pad80(l_line))

            for g in gammas_by_level[pos]
                Eg_keV = _gamma_energy_keV(g)
                ri = Float64(_getv(g, (:relative_intensity, :I_gamma, :ri), 100.0))
                mult = String(_getv(g, (:multipolarity, :mult), "E2"))
                mr_val = _getv(g, (:mixing_ratio, :mr), nothing)
                mr_str = mr_val === nothing ? "" : @sprintf("%.2f", Float64(mr_val))
                cc_val = _getv(g, (:tot_conv_coeff, :icc), nothing)
                cc_str = cc_val === nothing ? "" : @sprintf("%.4f", Float64(cc_val))

                g_line = string(
                    nucid,
                    "  G ",
                    @sprintf("%-10s", @sprintf("%.2f", Eg_keV)),
                    "  ",
                    @sprintf("%-8s", @sprintf("%.2f", ri)),
                    "  ",
                    @sprintf("%-10s", mult[1:min(end, 10)]),
                    @sprintf("%-8s", mr_str[1:min(end, 8)]),
                    "      ",
                    @sprintf("%-7s", cc_str[1:min(end, 7)]),
                )
                println(io, _pad80(g_line))
            end
        end
    end

    return out_path
end

"""
    validate_ensdf_cards(path::AbstractString) -> NamedTuple

Validate an exported 80-column ENSDF card file, returning
`(; ok::Bool, n_cards::Int, max_line_len::Int, errors::Vector{String})`.
"""
function validate_ensdf_cards(path::AbstractString)
    errors = String[]
    if !isfile(path)
        push!(errors, "File not found: $path")
        return (ok = false, n_cards = 0, max_line_len = 0, errors = errors)
    end
    lines = readlines(path)
    if isempty(lines)
        push!(errors, "ENSDF card file is empty")
        return (ok = false, n_cards = 0, max_line_len = 0, errors = errors)
    end

    max_len = maximum(length, lines)
    n_cards = length(lines)
    n_id = 0
    n_q = 0
    n_l = 0
    n_g = 0
    nucid_ref = ""

    for (idx, ln) in enumerate(lines)
        if !all(isascii, ln)
            push!(errors, "Non-ASCII character on ENSDF card $idx")
            continue
        end
        if length(ln) != 80
            push!(errors, "ENSDF card $idx has length $(length(ln)) != 80")
            continue
        end
        nucid = ln[1:5]
        if isempty(strip(nucid))
            push!(errors, "ENSDF card $idx has blank NUCID in cols 1-5")
        elseif isempty(nucid_ref)
            nucid_ref = nucid
        elseif nucid != nucid_ref
            push!(errors, "ENSDF card $idx NUCID '$nucid' != '$nucid_ref'")
        end

        rtype = ln[8]
        if rtype == ' ' && ln[6] == ' ' && ln[7] == ' '
            n_id += 1
            if isempty(strip(ln[10:39]))
                push!(errors, "ENSDF ID card $idx has empty DSID (cols 10-39)")
            end
        elseif rtype == 'Q'
            n_q += 1
        elseif rtype == 'L'
            n_l += 1
            e_str = strip(ln[10:19])
            if tryparse(Float64, e_str) === nothing
                push!(errors, "ENSDF L card $idx has non-numeric energy '$e_str'")
            end
        elseif rtype == 'G'
            n_g += 1
            if n_l == 0
                push!(errors, "ENSDF G card $idx appears before any L card")
            end
            eg_str = strip(ln[10:19])
            eg_val = tryparse(Float64, eg_str)
            if eg_val === nothing || eg_val <= 0.0
                push!(errors, "ENSDF G card $idx has invalid gamma energy '$eg_str'")
            end
        else
            push!(errors, "Unsupported ENSDF record type '$rtype' on card $idx")
        end
    end

    n_id >= 1 || push!(errors, "Missing ENSDF ID card")
    n_q >= 1 || push!(errors, "Missing ENSDF Q card")
    n_l >= 1 || push!(errors, "Missing ENSDF L card")

    return (
        ok = isempty(errors),
        n_cards = n_cards,
        max_line_len = max_len,
        errors = errors,
    )
end

const _ENSDF_CSV_HEADER = join((
    "z", "n", "symbol",
    "start_level_idx", "start_level_energy", "unc_sle", "start_level_jp",
    "end_level_idx", "end_level_energy", "unc_ele", "end_level_jp",
    "gamma_idx", "energy", "unc_en", "relative_intensity", "unc_ri",
    "multipolarity", "mixing_ratio", "unc_mr",
    "b_e1", "unc_be1", "b_e2", "unc_be2", "b_m1", "unc_bm1", "b_m2", "unc_bm2",
    "tot_conv_coeff", "tce_unc",
    "ensdf_publication_cut-off", "ensdf_authors", "Extraction_date",
), ",")

_csv_val(v) = v === nothing ? "" : string(v)
_csv_float(v; digits=4) = v === nothing ? "" : string(round(Float64(v); digits=digits))

"""
    export_ensdf_csv(path, Z, N, symbol, gammas) -> String

Export gamma transitions in the exact 32-column schema of `data/ensdf_gammas_*.csv`.
Returns `String(path)`.
"""
function export_ensdf_csv(
    path::AbstractString,
    Z::Int,
    N::Int,
    symbol::AbstractString,
    gammas::AbstractVector,
)::String
    out_path = String(path)
    dir = dirname(abspath(out_path))
    !isempty(dir) && mkpath(dir)

    sym_str = strip(String(symbol))
    ext_date = Dates.format(Dates.today(), "yyyy-mm-dd")

    # Track per-level gamma_idx counter if not explicitly supplied
    per_level_cnt = Dict{Int,Int}()

    open(out_path, "w") do io
        println(io, _ENSDF_CSV_HEADER)
        for g in gammas
            s_idx = Int(_getv(g, (:start_level_idx, :initial_idx, :i_level), 1))
            e_idx = Int(_getv(g, (:end_level_idx, :final_idx, :f_level), 0))
            g_idx_explicit = _getv(g, (:gamma_idx,), nothing)
            g_idx = if g_idx_explicit !== nothing
                Int(g_idx_explicit)
            else
                c = get(per_level_cnt, s_idx, 0)
                per_level_cnt[s_idx] = c + 1
                c
            end

            s_e = _getv(g, (:start_level_energy, :start_level_energy_keV), nothing)
            e_e = _getv(g, (:end_level_energy, :end_level_energy_keV), nothing)
            en_kev = _gamma_energy_keV(g)

            row = (
                string(Z),
                string(N),
                sym_str,
                string(s_idx),
                _csv_float(s_e; digits=3),
                _csv_val(_getv(g, (:unc_sle,), nothing)),
                _csv_val(_getv(g, (:start_level_jp, :start_jp), "")),
                string(e_idx),
                _csv_float(e_e; digits=3),
                _csv_val(_getv(g, (:unc_ele,), nothing)),
                _csv_val(_getv(g, (:end_level_jp, :end_jp), "")),
                string(g_idx),
                @sprintf("%.3f", en_kev),
                _csv_val(_getv(g, (:unc_en,), nothing)),
                _csv_float(_getv(g, (:relative_intensity, :I_gamma, :ri), 100.0); digits=3),
                _csv_val(_getv(g, (:unc_ri,), nothing)),
                _csv_val(_getv(g, (:multipolarity, :mult), "E2")),
                _csv_float(_getv(g, (:mixing_ratio, :mr), nothing); digits=4),
                _csv_val(_getv(g, (:unc_mr,), nothing)),
                _csv_float(_getv(g, (:b_e1,), nothing); digits=6),
                _csv_val(_getv(g, (:unc_be1,), nothing)),
                _csv_float(_getv(g, (:b_e2, :BE2_Wu), nothing); digits=4),
                _csv_val(_getv(g, (:unc_be2,), nothing)),
                _csv_float(_getv(g, (:b_m1,), nothing); digits=5),
                _csv_val(_getv(g, (:unc_bm1,), nothing)),
                _csv_float(_getv(g, (:b_m2,), nothing); digits=5),
                _csv_val(_getv(g, (:unc_bm2,), nothing)),
                _csv_float(_getv(g, (:tot_conv_coeff, :icc), nothing); digits=6),
                _csv_val(_getv(g, (:tce_unc,), nothing)),
                _csv_val(_getv(g, (Symbol("ensdf_publication_cut-off"), :cutoff_date), ext_date)),
                _csv_val(_getv(g, (:ensdf_authors,), "InfoGeometryV2")),
                ext_date,
            )
            println(io, join(row, ","))
        end
    end

    return out_path
end

# ---------------------------------------------------------------------------
# 4. End-to-End Declarative CLI Pipeline (R1-R6)
# ---------------------------------------------------------------------------

function _build_cli_levels_and_gammas(col_res, surf, A::Int, Z::Int)
    levels = NamedTuple[]
    # Collect all calculated collective states (MeV -> keV), skipping duplicate 0+_1
    raw_states = Tuple{Float64,Int,Int}[]
    for I_spin in sort(collect(keys(col_res.energies_by_spin)))
        evals = col_res.energies_by_spin[I_spin]
        for (idx, E_MeV) in enumerate(evals)
            push!(raw_states, (Float64(E_MeV), I_spin, idx))
        end
    end
    sort!(raw_states; by = x -> (x[1], x[2], x[3]))

    # Assign 0-based level indices consistent with data/ensdf_gammas_*.csv
    state_to_idx = Dict{Tuple{Int,Int},Int}()
    for (k, (E_MeV, I_spin, sub_idx)) in enumerate(raw_states)
        lv_idx = k - 1
        state_to_idx[(I_spin, sub_idx)] = lv_idx
        E_keV = max(0.0, E_MeV * 1000.0)
        jp_str = string(I_spin, "+")
        push!(levels, (
            idx = lv_idx,
            spin = I_spin,
            sub_idx = sub_idx,
            energy_MeV = E_MeV,
            energy_keV = E_keV,
            J = Float64(I_spin),
            parity = 1,
            jp = jp_str,
            half_life_s = lv_idx == 0 ? 0.0 : 1.0e-12,
        ))
    end

    gammas = NamedTuple[]
    for (i_lv, lv_i) in enumerate(levels)
        lv_i.idx == 0 && continue
        Ii = lv_i.spin
        si = lv_i.sub_idx
        Ei_keV = lv_i.energy_keV

        cand_transitions = NamedTuple[]
        for lv_f in levels
            lv_f.energy_keV < Ei_keV - 1.0 || continue
            If = lv_f.spin
            sf = lv_f.sub_idx
            abs(Ii - If) <= 2 && (Ii + If >= 2) || continue

            be2 = Collective5DCH.compute_5dch_be2(col_res, surf, Ii, si, If, sf; A_mass=A, Z_charge=Z)
            Eg_keV = Ei_keV - lv_f.energy_keV
            Eg_MeV = Eg_keV / 1000.0
            be2_e2fm4 = EMTransitions.wu_to_be(2, A, max(be2.BE2_Wu, 1e-6))
            rate_e2 = EMTransitions.rate_E(2, Eg_MeV, be2_e2fm4)
            is_m1_allowed = (Ii == If && Ii > 0)
            bm1_est = is_m1_allowed ? (5.0e-4 * min(max(be2.BE2_Wu, 0.0), 1.0) * EMTransitions.weisskopf_M(1, A)) : 0.0
            rate_m1 = is_m1_allowed ? EMTransitions.rate_M(1, Eg_MeV, bm1_est) : 0.0
            rate_tot = rate_e2 + rate_m1
            strength = max(1e-12, rate_tot)
            mult = is_m1_allowed ? "M1+E2" : "E2"
            push!(cand_transitions, (
                start_level_idx = lv_i.idx,
                start_level_energy = Ei_keV,
                start_level_jp = lv_i.jp,
                end_level_idx = lv_f.idx,
                end_level_energy = lv_f.energy_keV,
                end_level_jp = lv_f.jp,
                energy_keV = Eg_keV,
                energy_MeV = Eg_MeV,
                rate_s_inv = rate_tot,
                strength = strength,
                multipolarity = mult,
                b_e2 = be2.BE2_Wu,
                b_m1 = is_m1_allowed ? bm1_est : nothing,
            ))
        end

        if !isempty(cand_transitions)
            tau_s = EMTransitions.lifetime_from_branches([ct.rate_s_inv for ct in cand_transitions])
            t12_s = (isfinite(tau_s) && tau_s > 0.0) ? (log(2.0) * tau_s) : 0.0
            levels[i_lv] = merge(lv_i, (half_life_s = t12_s,))
            sort!(cand_transitions; by = t -> t.strength, rev=true)
            max_str = cand_transitions[1].strength
            for (g_idx, ct) in enumerate(cand_transitions)
                ri = 100.0 * (ct.strength / max_str)
                ri < 0.1 && continue
                push!(gammas, (
                    start_level_idx = ct.start_level_idx,
                    start_level_energy = ct.start_level_energy,
                    start_level_jp = ct.start_level_jp,
                    end_level_idx = ct.end_level_idx,
                    end_level_energy = ct.end_level_energy,
                    end_level_jp = ct.end_level_jp,
                    gamma_idx = g_idx - 1,
                    energy_keV = ct.energy_keV,
                    energy_MeV = ct.energy_MeV,
                    relative_intensity = ri,
                    multipolarity = ct.multipolarity,
                    b_e2 = ct.b_e2,
                    b_m1 = ct.b_m1,
                ))
            end
        end
    end

    return levels, gammas
end

"""
    run_v2_cli(toml_path::AbstractString; output_dir_override=nothing) -> NamedTuple

Execute the full declarative R1-R6 nuclear physics workflow from `toml_path` and export
RIPL-3, strict 80-column ENSDF cards, and ENSDF CSV artifacts.

Returns a NamedTuple with exact fields:
`(; config, rmf, time_odd, pn_4n, collective_5dch, berggren, dwba, double_beta, exported_files)`.
"""
function run_v2_cli(toml_path::AbstractString; output_dir_override::Union{Nothing,AbstractString}=nothing)
    cfg = parse_v2_input(toml_path)

    nuc = cfg["nucleus"]
    Z = Int(nuc["Z"])
    N = Int(nuc["N"])
    A = Int(get(nuc, "A", Z + N))
    symbol = String(nuc["symbol"])

    # -----------------------------------------------------------------------
    # R1: Density-Dependent RMF + HvH Consistency + NO2B 3N Monopole
    # -----------------------------------------------------------------------
    fsec = cfg["functional"]
    func_sym = Symbol(uppercase(String(get(fsec, "name", "DDPC1"))))
    N_ho = Int(get(fsec, "N_ho", 10))
    pairing_sym = Symbol(String(get(fsec, "pairing", "TMR")))
    include_uehling = Bool(get(fsec, "include_uehling", true))
    max_iter = Int(get(fsec, "max_iter", 120))
    tol = Float64(get(fsec, "tol", 1e-6))

    rmf = DensityDependentRMF.solve_spherical_dd_rmf(
        Z, N; functional=func_sym, N_ho=N_ho, pairing=pairing_sym,
        include_uehling=include_uehling, max_iter=max_iter, tol=tol
    )

    rmf_3d = if func_sym == :DDPC1 && Bool(get(fsec, "triaxial_3d", true))
        default_n_sh_3d = max(Z, N) <= 70 ? 4 : (max(Z, N) <= 112 ? 5 : 6)
        default_n_b_3d = max(10, 2 * default_n_sh_3d + 2)
        default_n_1d_3d = max(14, 2 * default_n_sh_3d + 6)
        TriaxialNL3RHB.solve_triaxial_3d_ddpc1_tmr(
            symbol, Z, N;
            N_sh = Int(get(fsec, "N_sh_3d", default_n_sh_3d)),
            N_B = Int(get(fsec, "N_B_3d", default_n_b_3d)),
            N_1d = Int(get(fsec, "N_1d_3d", default_n_1d_3d)),
            include_uehling = include_uehling,
            max_iter = Int(get(fsec, "max_iter_3d", 80)),
            tol = Float64(get(fsec, "tol_3d", 1e-5)),
        )
    else
        nothing
    end

    # Run HvH & NO2B 3N monopole diagnostics cleanly as part of R1 (using RMF occupancies)
    dd_params = func_sym == :DDME2 ? DensityDependentRMF.ddme2_default() : DensityDependentRMF.ddpc1_default()
    hvh_diag = DensityDependentRMF.verify_hvh_consistency(dd_params)
    no2b_shifts = nothing
    if Bool(get(fsec, "compute_no2b", true))
        cD_3n = Float64(get(fsec, "no2b_cD", -0.2))
        cE_3n = Float64(get(fsec, "no2b_cE", -0.2))
        Lam_3n = Float64(get(fsec, "no2b_Lambda_MeV", 500.0))
        val_orbs = [
            (n=0, l=3, j2=7, tz=-1, label="p 0f7/2"),
            (n=1, l=1, j2=3, tz=-1, label="p 1p3/2"),
            (n=0, l=3, j2=5, tz=-1, label="p 0f5/2"),
            (n=1, l=1, j2=1, tz=-1, label="p 1p1/2"),
            (n=0, l=4, j2=9, tz=-1, label="p 0g9/2"),
        ]
        p_occ = if length(rmf.V_p) >= 5
            vp2 = sort(rmf.V_p .^ 2; rev=true)
            [clamp(vp2[min(i, length(vp2))], 0.0, 1.0) for i in 1:5]
        else
            [1.0, 0.25, 0.1, 0.0, 0.0]
        end
        no2b_shifts = DensityDependentRMF.compute_no2b_monopole_shifts(
            val_orbs, p_occ; c_D=cD_3n, c_E=cE_3n, Lambda_MeV=Lam_3n
        )
    end

    # -----------------------------------------------------------------------
    # R2: Time-Odd Currents & 4N x 4N T=0 + T=1 Proton-Neutron Nambu-RHB
    # Derived from R1 RMF single-particle levels around the Fermi surface
    # -----------------------------------------------------------------------
    tsec = get(cfg, "time_odd", Dict{String,Any}())
    omega_crank = Float64(get(tsec, "omega_crank", 0.20))
    g_to_ome = Float64(get(tsec, "g_to_ome", 0.05))
    g_to_rho = Float64(get(tsec, "g_to_rho", 0.02))
    g_T1 = Float64(get(tsec, "g_T1", 0.90))
    g_T0 = Float64(get(tsec, "g_T0", 1.15))

    function _active_kramers_levels(sp_e::Vector{Float64}, n_kramers::Int, fallback::Vector{ComplexF64})
        valid = sort(filter(e -> isfinite(e) && e > -100.0 && e < 20.0, sp_e))
        if length(valid) < n_kramers
            return fallback
        end
        perm = sortperm(abs.(valid .+ 7.0))
        chosen = sort(valid[perm[1:n_kramers]]) .- (-7.0)
        out = ComplexF64[]
        for e in chosen
            push!(out, ComplexF64(e, 0.0), ComplexF64(e, 0.0))
        end
        return out
    end

    n_sp = 6
    e_p_kramers = _active_kramers_levels(rmf.sp_energies_p, 3, ComplexF64[-4.2, -4.2, -1.6, -1.6, 1.1, 1.1])
    e_n_kramers = _active_kramers_levels(rmf.sp_energies_n, 3, ComplexF64[-4.4, -4.4, -1.8, -1.8, 0.9, 0.9])
    h0_p = diagm(0 => e_p_kramers)
    h0_n = diagm(0 => e_n_kramers)
    Jx = zeros(ComplexF64, n_sp, n_sp)
    for k in 1:2:n_sp
        Jx[k, k] = 1.5
        Jx[k + 1, k + 1] = -1.5
        Jx[k, k + 1] = 0.25
        Jx[k + 1, k] = 0.25
    end
    for k in 1:(n_sp - 2)
        Jx[k, k + 2] = 0.65
        Jx[k + 2, k] = 0.65
    end
    z_act = clamp(Z - 28, 2, n_sp - 2)
    n_act = clamp(N - 28, 2, n_sp - 2)
    time_odd = TimeOddBlockingPnRHB.solve_cranked_time_odd_rmf(
        h0_p, h0_n, Jx, Jx, z_act, n_act;
        omega_crank=omega_crank, g_to_ome=g_to_ome, g_to_rho=g_to_rho
    )

    N_pn = 4
    e_p_pn = _active_kramers_levels(rmf.sp_energies_p, 2, ComplexF64[-1.0, -1.0, 0.3, 0.3])
    e_n_pn = _active_kramers_levels(rmf.sp_energies_n, 2, ComplexF64[-1.1, -1.1, 0.2, 0.2])
    hp_pn = diagm(0 => e_p_pn)
    hn_pn = diagm(0 => e_n_pn)
    v_pair_scale = -max(0.8, 0.5 * (maximum(abs, rmf.Delta_p; init=1.0) + maximum(abs, rmf.Delta_n; init=1.0)))
    V_T1 = v_pair_scale * ones(ComplexF64, N_pn, N_pn)
    V_T0 = v_pair_scale * ones(ComplexF64, N_pn, N_pn)
    pn_4n = TimeOddBlockingPnRHB.solve_pn_4n_hfb(
        hp_pn, hn_pn, V_T1, V_T0, 2, 2; g_T1=g_T1, g_T0=g_T0, max_iter=200, tol=1e-8
    )

    # -----------------------------------------------------------------------
    # R3: Microscopic RHB -> Dual-FAM -> 5D Collective Hamiltonian (beta2, gamma)
    # -----------------------------------------------------------------------
    csec = cfg["collective_5dch"]
    b2_min = Float64(get(csec, "beta2_min", 0.05))
    b2_max = Float64(get(csec, "beta2_max", 0.45))
    nb2 = Int(get(csec, "n_beta2", 8))
    g_min_grid = Float64(get(csec, "gamma_min_grid", 5.0))
    g_max_grid = Float64(get(csec, "gamma_max_grid", 55.0))
    ng = Int(get(csec, "n_gamma", 7))
    spins = Int.(get(csec, "spins", [0, 2, 4]))
    n_states = Int(get(csec, "n_states", 3))

    b2_grid = collect(range(b2_min, b2_max; length=nb2))
    g_grid = collect(range(g_min_grid, g_max_grid; length=ng))

    surf = Collective5DCH.build_microscopic_5dch_surface(
        rmf, Z, N, A, b2_grid, g_grid;
        rmf_3d = rmf_3d,
        inertia_method = :dual_fam,
    )
    collective_5dch = Collective5DCH.solve_5dch_2d(surf, spins; A_mass=A, n_states=n_states)

    # -----------------------------------------------------------------------
    # R3b: Post-RHB 3D AMPGCM Projection (Exact J^pi + Ozaki Hill-Wheeler)
    # -----------------------------------------------------------------------
    amp_gcm = nothing
    amp_mod = AMPGCM3D
    if amp_mod !== nothing && Bool(get(get(cfg, "amp_gcm", Dict{String,Any}()), "enabled", true))
        asec = get(cfg, "amp_gcm", Dict{String,Any}())
        # Build active valence f_{7/2} + p_{3/2} m-scheme model seeded by RMF single-particle energies
        e_val_p = filter(e -> isfinite(e) && e > -50.0 && e < 10.0, rmf.sp_energies_p)
        e0_f7 = isempty(e_val_p) ? -4.5 : e_val_p[clamp(length(e_val_p) ÷ 2, 1, length(e_val_p))]
        orbits_gcm = [
            (n=0, l=3, j2=7, tz=-1),
            (n=1, l=1, j2=3, tz=-1),
        ]
        morbs_gcm = NamedTuple{(:orbit, :j2, :m2, :tz), Tuple{Int,Int,Int,Int}}[]
        spe_gcm = Float64[]
        for (oi, orb) in enumerate(orbits_gcm)
            for m2 in (-orb.j2):2:(orb.j2)
                push!(morbs_gcm, (orbit=oi, j2=orb.j2, m2=m2, tz=orb.tz))
                push!(spe_gcm, oi == 1 ? e0_f7 : e0_f7 + 2.0)
            end
        end
        N_m = length(morbs_gcm)
        V_dir = zeros(Float64, N_m, N_m, N_m, N_m)
        # Antisymmetrized monopole + pairing matrix elements in time-reversed pairs with Condon-Shortley phase
        g_pair_gcm = Float64(get(asec, "g_pair", 0.35))
        for i in 1:N_m, j in 1:N_m
            if morbs_gcm[i].orbit == morbs_gcm[j].orbit && morbs_gcm[i].m2 == -morbs_gcm[j].m2 && morbs_gcm[i].m2 > 0
                si = isodd((morbs_gcm[i].j2 - morbs_gcm[i].m2) ÷ 2) ? -1.0 : 1.0
                for k in 1:N_m, l in 1:N_m
                    if morbs_gcm[k].orbit == morbs_gcm[l].orbit && morbs_gcm[k].m2 == -morbs_gcm[l].m2 && morbs_gcm[k].m2 > 0
                        sk = isodd((morbs_gcm[k].j2 - morbs_gcm[k].m2) ÷ 2) ? -1.0 : 1.0
                        V_dir[i, j, k, l] = -0.5 * g_pair_gcm * si * sk
                        V_dir[j, i, l, k] = -0.5 * g_pair_gcm * si * sk
                    end
                end
            end
        end
        V_gcm = zeros(Float64, N_m, N_m, N_m, N_m)
        @inbounds for i in 1:N_m, j in 1:N_m, k in 1:N_m, l in 1:N_m
            V_gcm[i, j, k, l] = V_dir[i, j, k, l] - V_dir[i, j, l, k]
        end
        data_gcm = (orbits=orbits_gcm, morbs=morbs_gcm, spe=spe_gcm, V=V_gcm)
        if isodd(Z)
            amp_gcm = (
                J_list = Int[],
                kernels = nothing,
                hill_wheeler = Dict{Int, Any}(),
                E_yrast = Dict{Int, Float64}(),
                overlap_method = :bogoliubov_pfaffian,
                skipped_odd_Z = true,
            )
        else
            Jops_gcm = amp_mod.build_J_operators(data_gcm)
            Pi_gcm = amp_mod.build_parity_operator(data_gcm)
            H_gcm = amp_mod.build_sparse_H(data_gcm)
            bog_states = amp_mod.bogoliubov_states_from_rhb(rmf, rmf_3d, data_gcm, Z, N; g_pair=g_pair_gcm)
            egrid = amp_mod.build_euler_grid(data_gcm, Jops_gcm;
                n_alpha=Int(get(asec, "n_alpha", 4)),
                n_beta=Int(get(asec, "n_beta", 6)),
                n_gamma=Int(get(asec, "n_gamma", 4)),
            )
            J_proj = Int.(get(asec, "spins", [0, 2, 4]))
            kern = amp_mod.compute_amp_gcm_kernels(bog_states, H_gcm, Pi_gcm, egrid, J_proj; parity=1)
            hw_res = Dict{Int, Any}()
            for J in J_proj
                hw_res[J] = amp_mod.solve_hill_wheeler_ozaki(kern.Nmat[J], kern.Hmat[J]; norm_cut=1e-4, use_gpu=false)
            end
            amp_gcm = (
                J_list = J_proj,
                kernels = kern,
                hill_wheeler = hw_res,
                E_yrast = Dict(J => (isempty(hw_res[J].evals) ? NaN : hw_res[J].evals[1]) for J in J_proj),
                overlap_method = :bogoliubov_pfaffian,
                skipped_odd_Z = false,
            )
        end
    end

    # -----------------------------------------------------------------------
    # R4: Berggren Gamow Complex-Momentum Basis
    # -----------------------------------------------------------------------
    bsec = cfg["berggren"]
    ws_V0 = Float64(get(bsec, "V0_MeV", 44.0))
    ws_Vso = Float64(get(bsec, "Vso_MeV", 7.0))
    ws_R0 = Float64(get(bsec, "R0_fm", 1.24 * A^(1.0 / 3.0)))
    ws_a = Float64(get(bsec, "a_fm", 0.65))
    ws_l = Int(get(bsec, "l", 3))
    ws_j2 = Int(get(bsec, "j2", 5))
    ws_Zp = Int(get(bsec, "Z_p", 0))
    n_per_seg = Int(get(bsec, "n_per_seg", 10))
    theta_ecs = Float64(get(bsec, "theta_ecs", 0.50))
    R_max = Float64(get(bsec, "R_max", 15.0))
    n_r = Int(get(bsec, "n_r", 200))

    mu_ws = 939.0 * (Float64(A) / (Float64(A) + 1.0))
    ws = BerggrenGamowBasis.WoodsSaxonParams(ws_V0, ws_Vso, ws_R0, ws_a, mu_ws, Z, ws_Zp, ws_l, ws_j2)
    poles = BerggrenGamowBasis.find_bound_and_gamow_poles(ws; k_re_range=(0.05, 1.5), k_im_min=-0.45, R_max=R_max)

    im_depth = -0.25
    re_start = 0.15
    re_mid = 0.70
    if !isempty(poles.gamow_ks)
        k_g = poles.gamow_ks[argmin([abs(imag(k)) / max(real(k), 1e-6) for k in poles.gamow_ks])]
        im_depth = clamp(2.5 * imag(k_g) - 0.04, -0.35, -0.10)
        re_start = max(0.05, real(k_g) - 0.22)
        re_mid = max(real(k_g) + 0.18, re_start + 0.25)
        theta_ecs = max(theta_ecs, abs(angle(k_g)) + 0.15)
    end
    verts = ComplexF64[
        0.0 + 0.0im,
        re_start + im_depth * im,
        re_mid + im_depth * im,
        re_mid + 0.15 + 0.0im,
        2.2 + 0.0im,
    ]
    contour = BerggrenGamowBasis.build_berggren_contour(
        verts; n_per_seg=n_per_seg, theta_ecs=theta_ecs, R_max=R_max
    )
    bg_basis = BerggrenGamowBasis.build_berggren_basis(ws, contour; include_gamow=true, n_r=n_r)
    bg_comp = BerggrenGamowBasis.verify_berggren_completeness(
        bg_basis, r -> (r^(ws.l + 1)) * exp(-0.18 * r^2) + 0.0im
    )
    n_val_bg = Float64(min(ws.j2 + 1, max(2, N - 28)))
    bg_rhb = BerggrenGamowBasis.solve_continuum_berggren_rhb(
        bg_basis, n_val_bg; g_pair=Float64(get(bsec, "g_pair", 0.35))
    )
    berggren = (
        ws = ws,
        poles = poles,
        contour = contour,
        basis = bg_basis,
        completeness = bg_comp,
        continuum_rhb = bg_rhb,
    )

    # -----------------------------------------------------------------------
    # R5a: Native DWBA / Optical-Model Reaction Solver
    # -----------------------------------------------------------------------
    rsec = cfg["reaction_dwba"]
    proj_in = Symbol(String(get(rsec, "projectile_in", "d")))
    proj_out = Symbol(String(get(rsec, "projectile_out", "p")))
    E_lab = Float64(get(rsec, "E_lab_MeV", 16.0))
    l_tr = Int(get(rsec, "l_tr", 3))
    j2_tr = Int(get(rsec, "j2_tr", 5))
    grade = Int(get(rsec, "grade", 1))
    amp = Float64(get(rsec, "amplitude", 0.72))
    E_bind = Float64(get(rsec, "E_bind_MeV", 6.5))
    n_nodes = Int(get(rsec, "n_nodes", 0))
    V0_bind = Float64(get(rsec, "V0_bind_MeV", 50.0))
    Vso_bind = Float64(get(rsec, "Vso_bind_MeV", 6.0))

    opt_in = ReactionDWBACurrents.koning_delaroche_potential(Z, A, E_lab; projectile=proj_in)
    opt_out = ReactionDWBACurrents.koning_delaroche_potential(Z, A, max(E_lab - 2.0, 2.0); projectile=proj_out)
    bind_p = ReactionDWBACurrents.BoundStateParams(
        V0_bind, Vso_bind, 1.25, 0.65, 1.25,
        n_nodes, l_tr, j2_tr, E_bind,
        Z, A, 0, grade == 2 ? 2 : 1
    )
    dwba = ReactionDWBACurrents.compute_dwba_cross_section(amp, l_tr, j2_tr, opt_in, opt_out, bind_p; grade=grade)

    # -----------------------------------------------------------------------
    # R5b: 0νββ Chiral Two-Body Currents + g_ν^NN Contact Counterterm
    # -----------------------------------------------------------------------
    dbsec = cfg["double_beta"]
    cparams = ReactionDWBACurrents.Chiral0nubbParams(
        Float64(get(dbsec, "g_A", 1.27)),
        Float64(get(dbsec, "g_V", 1.0)),
        Float64(get(dbsec, "c_3", -3.4)),
        Float64(get(dbsec, "c_4", 3.4)),
        Float64(get(dbsec, "c_D", -0.2)),
        Float64(get(dbsec, "rho_eff_fm3", 0.11)),
        Float64(get(dbsec, "g_nu_NN", 0.85)),
        Float64(get(dbsec, "Lambda_MeV", 500.0)),
        Float64(get(dbsec, "E_bar_MeV", 9.0)),
    )
    N_pair = Float64(get(dbsec, "N_pair", 4.0))
    Lam_sweep = Float64.(get(dbsec, "Lambda_sweep", [450.0, 500.0, 600.0]))
    rho_norm = rmf.rho_v ./ max(sum(rmf.wq .* rmf.rho_v), 1e-12)
    double_beta = ReactionDWBACurrents.compute_0nubb_chiral_2b_and_contact(
        rmf.rq, rmf.wq, rho_norm, rho_norm, N_pair, cparams;
        A_mass=A, Lambda_sweep=Lam_sweep
    )

    # -----------------------------------------------------------------------
    # R6b: RIPL-3, 80-Column ENSDF Cards, and ENSDF CSV Exports
    # -----------------------------------------------------------------------
    esec = cfg["export"]
    out_dir = output_dir_override !== nothing ? String(output_dir_override) : String(get(esec, "output_dir", "runs/v2_demo"))
    mkpath(out_dir)
    prefix = String(get(esec, "prefix", lowercase(string(A, symbol))))

    levels, gammas = _build_cli_levels_and_gammas(collective_5dch, surf, A, Z)
    exported_files = String[]

    occ_n_bound = [e for (e, v) in zip(rmf.sp_energies_n, rmf.V_n) if isfinite(e) && e < 0.0 && v^2 > 0.2]
    occ_p_bound = [e for (e, v) in zip(rmf.sp_energies_p, rmf.V_p) if isfinite(e) && e < 0.0 && v^2 > 0.2]
    Sn_rmf = isempty(occ_n_bound) ? nothing : max(0.1, -maximum(occ_n_bound))
    Sp_rmf = isempty(occ_p_bound) ? nothing : max(0.1, -maximum(occ_p_bound))

    if Bool(get(esec, "write_ripl3", true))
        p_ripl = joinpath(out_dir, "$(prefix)_ripl3.dat")
        push!(exported_files, export_ripl3_levels(p_ripl, Z, A, symbol, levels, gammas; Sn_MeV=Sn_rmf, Sp_MeV=Sp_rmf))
    end
    if Bool(get(esec, "write_ensdf_cards", true))
        p_ens = joinpath(out_dir, "$(prefix)_ensdf.ens")
        push!(exported_files, export_ensdf_cards(p_ens, Z, A, symbol, levels, gammas; Sn_MeV=Sn_rmf, Sp_MeV=Sp_rmf))
    end
    if Bool(get(esec, "write_ensdf_csv", true))
        p_csv = joinpath(out_dir, "$(prefix)_ensdf_gammas.csv")
        push!(exported_files, export_ensdf_csv(p_csv, Z, N, symbol, gammas))
    end

    return (
        config = cfg,
        rmf = rmf,
        rmf_3d = rmf_3d,
        hvh_diag = hvh_diag,
        no2b_shifts = no2b_shifts,
        time_odd = time_odd,
        pn_4n = pn_4n,
        collective_5dch = collective_5dch,
        amp_gcm = amp_gcm,
        berggren = berggren,
        dwba = dwba,
        double_beta = double_beta,
        exported_files = exported_files,
    )
end

end # module ExportAndCLI
