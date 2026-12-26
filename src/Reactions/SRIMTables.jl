# SPDX-License-Identifier: Apache-2.0
"""
    SRIMTables

Clean-room pure-Julia reader and evaluator for SRIM-2003/2013 coefficient tables
(`SCOEF03.DAT`, `SNUC03.dat`, `POTCOEF03.DAT`) and SRIM "Stopping / Range Tables"
text exports.

Tables are loaded dynamically from a user-supplied `data_dir` (or `ENV["SRIM_DATA_DIR"]`)
without bundling any proprietary data files in the repository.
"""
module SRIMTables

export SRIMElementCoeffs,
       SRIMTableSet,
       SRIMOutputTable,
       load_srim_tables,
       srim_potential,
       srim_nuclear_stopping,
       srim_proton_stopping_eV_cm2_1e15,
       srim_electronic_stopping_mev_per_um,
       srim_nuclear_stopping_mev_per_um,
       srim_total_stopping_mev_per_um,
       parse_srim_output_table,
       interpolate_srim_output

const _NA_AVOGADRO = 6.02214076e23
const _U_MEV = 931.49410242

struct SRIMElementCoeffs
    Z::Int
    symbol::String
    name::String
    M_mai::Float64
    M_nat::Float64
    rho_solid::Float64
    N_solid::Float64
    v_fermi_v0::Float64
    p_coefs::NTuple{8,Float64}    # SCOEF03 cols 13..20 (1-based)
    I_eV::Float64                 # mean excitation potential (col 69)
end

struct SRIMTableSet
    elements::Dict{Int,SRIMElementCoeffs}
    snuc::Dict{Tuple{Int,Int},NTuple{4,Float64}}
    pot::Dict{Tuple{Int,Int},NTuple{8,Float64}}
end

struct SRIMOutputTable
    E_MeV::Vector{Float64}
    dEdx_elec_MeV_um::Vector{Float64}
    dEdx_nucl_MeV_um::Vector{Float64}
    dEdx_tot_MeV_um::Vector{Float64}
end

function _split_quoted_tokens(line::AbstractString)::Vector{String}
    tokens = String[]
    i = firstindex(line)
    n = lastindex(line)
    while i <= n
        c = line[i]
        if isspace(c)
            i = nextind(line, i)
        elseif c == '"'
            i = nextind(line, i)
            start = i
            while i <= n && line[i] != '"'
                i = nextind(line, i)
            end
            push!(tokens, i <= n ? SubString(line, start, prevind(line, i)) : SubString(line, start, n))
            i <= n && (i = nextind(line, i))
        else
            start = i
            while i <= n && !isspace(line[i])
                i = nextind(line, i)
            end
            push!(tokens, SubString(line, start, i <= n ? prevind(line, i) : n))
        end
    end
    return tokens
end

"""
    load_srim_tables(data_dir::AbstractString=get(ENV, "SRIM_DATA_DIR", "")) -> SRIMTableSet

Loads `SCOEF03.DAT`, `SNUC03.dat`, and `POTCOEF03.DAT` from `data_dir`.
"""
function load_srim_tables(data_dir::AbstractString=get(ENV, "SRIM_DATA_DIR", ""))::SRIMTableSet
    isempty(data_dir) && throw(ArgumentError("Provide data_dir or set ENV[\"SRIM_DATA_DIR\"]"))
    scoef_path = joinpath(data_dir, "SCOEF03.DAT")
    snuc_path = isfile(joinpath(data_dir, "SNUC03.dat")) ? joinpath(data_dir, "SNUC03.dat") : joinpath(data_dir, "SNUC03.DAT")
    pot_path = joinpath(data_dir, "POTCOEF03.DAT")

    isfile(scoef_path) || throw(ArgumentError("Missing SCOEF03.DAT in $data_dir"))
    isfile(snuc_path) || throw(ArgumentError("Missing SNUC03.dat in $data_dir"))
    isfile(pot_path) || throw(ArgumentError("Missing POTCOEF03.DAT in $data_dir"))

    elements = Dict{Int,SRIMElementCoeffs}()
    for raw in eachline(scoef_path)
        s = strip(raw)
        isempty(s) && continue
        cols = _split_quoted_tokens(s)
        length(cols) >= 70 || continue
        Z = parse(Int, cols[3])
        p_coefs = ntuple(k -> parse(Float64, cols[12 + k]), 8)
        elements[Z] = SRIMElementCoeffs(
            Z,
            strip(cols[1]),
            strip(cols[2]),
            parse(Float64, cols[5]),
            parse(Float64, cols[6]),
            parse(Float64, cols[7]),
            parse(Float64, cols[8]),
            parse(Float64, cols[9]),
            p_coefs,
            parse(Float64, cols[69]),
        )
    end

    snuc = Dict{Tuple{Int,Int},NTuple{4,Float64}}()
    for raw in eachline(snuc_path)
        parts = split(strip(raw))
        length(parts) >= 6 || continue
        z1 = parse(Int, parts[1]); z2 = parse(Int, parts[2])
        vals = ntuple(k -> parse(Float64, parts[2 + k]), 4)
        snuc[(min(z1, z2), max(z1, z2))] = vals
    end

    pot = Dict{Tuple{Int,Int},NTuple{8,Float64}}()
    for raw in eachline(pot_path)
        parts = split(strip(raw))
        length(parts) >= 10 || continue
        z1 = parse(Int, parts[1]); z2 = parse(Int, parts[2])
        vals = ntuple(k -> parse(Float64, parts[2 + k]), 8)
        pot[(min(z1, z2), max(z1, z2))] = vals
    end

    return SRIMTableSet(elements, snuc, pot)
end

"""
    srim_potential(ts::SRIMTableSet, Z1::Int, Z2::Int, x::Float64) -> Float64

Evaluates the pair-specific 4-exponential screened Coulomb function `Φ(x) = ∑ c_k exp(-d_k x)`
from `POTCOEF03.DAT`, where `x = r / a_U`.
"""
function srim_potential(ts::SRIMTableSet, Z1::Int, Z2::Int, x::Float64)::Float64
    key = (min(Z1, Z2), max(Z1, Z2))
    c = ts.pot[key]
    return c[1] * exp(-c[2] * x) + c[3] * exp(-c[4] * x) +
           c[5] * exp(-c[6] * x) + c[7] * exp(-c[8] * x)
end

"""
    srim_nuclear_stopping(ts::SRIMTableSet, E_MeV, Z1, M1, Z2, M2, rho_g_cm3) -> Float64

Evaluates pair-specific reduced nuclear stopping `s_n(ε)` from `SNUC03.dat` and converts
to `MeV / μm`.
"""
function srim_nuclear_stopping_mev_per_um(ts::SRIMTableSet, E_MeV::Float64,
                                          Z1::Int, M1::Float64, Z2::Int, M2::Float64,
                                          rho_g_cm3::Float64)::Float64
    E_MeV > 0.0 || return 0.0
    E_keV = 1000.0 * E_MeV
    z_sum = Float64(Z1)^0.23 + Float64(Z2)^0.23
    eps = 32.53 * M2 * E_keV / (Float64(Z1) * Float64(Z2) * (M1 + M2) * z_sum)

    key = (min(Z1, Z2), max(Z1, Z2))
    a, b, c, d = ts.snuc[key]
    sn_red = log(1.0 + a * eps) / (2.0 * (eps + b * (eps^c) + d * sqrt(eps)))

    conv_eV_cm2_1e15 = 8.462 * Float64(Z1) * Float64(Z2) * M1 / ((M1 + M2) * z_sum)
    n_at_cm3 = rho_g_cm3 * _NA_AVOGADRO / M2
    return sn_red * conv_eV_cm2_1e15 * 1.0e-15 * n_at_cm3 * 1.0e-10
end
const srim_nuclear_stopping = srim_nuclear_stopping_mev_per_um

"""
    srim_proton_stopping_eV_cm2_1e15(ts::SRIMTableSet, E_keV_per_u::Float64, Z2::Int) -> Float64

Evaluates the 8-parameter ZBL/SRIM-2003 proton electronic stopping cross section
in `10^-15 eV * cm^2 / atom` from `SCOEF03.DAT`.
"""
function srim_proton_stopping_eV_cm2_1e15(ts::SRIMTableSet, E_keV_per_u::Float64, Z2::Int)::Float64
    E_u = max(1e-3, E_keV_per_u)
    A = ts.elements[Z2].p_coefs
    s_low = A[1] * (E_u^A[2]) + A[3] * (E_u^A[4])
    arg = A[7] / E_u + A[8] * E_u
    s_high = arg > 1.0 ? ((A[5] / (E_u^A[6])) * log(arg)) : 0.0
    (s_low > 0.0 && s_high > 0.0) || return max(s_low, s_high, 0.0)
    return (s_low * s_high) / (s_low + s_high)
end

"""
    srim_electronic_stopping_mev_per_um(ts::SRIMTableSet, E_MeV, Z1, M1, Z2, M2, rho_g_cm3) -> Float64

Computes electronic stopping in `MeV / μm` using `SCOEF03.DAT` proton stopping at equal
velocity `E_keV / M1` scaled by Brandt–Kitagawa effective charge `γ^2 * Z1^2` with target
Fermi velocity `v_F / v_0` from `SCOEF03.DAT`.
"""
function srim_electronic_stopping_mev_per_um(ts::SRIMTableSet, E_MeV::Float64,
                                             Z1::Int, M1::Float64, Z2::Int, M2::Float64,
                                             rho_g_cm3::Float64)::Float64
    E_MeV > 0.0 || return 0.0
    E_u_keV = 1000.0 * E_MeV / M1
    s_p = srim_proton_stopping_eV_cm2_1e15(ts, E_u_keV, Z2)

    gamma_sq = if Z1 == 1
        1.0
    else
        # Velocity in Bohr units v / v_0, with v_0 = c * alpha
        beta = sqrt(clamp(1.0 - (M1 * _U_MEV / (E_MeV + M1 * _U_MEV))^2, 0.0, 1.0))
        v_au = beta * 137.035999084
        v_f = ts.elements[Z2].v_fermi_v0
        # Relative velocity v_r in Thomas-Fermi units (ZBL 1985)
        v_r = (v_au >= v_f) ?
            (v_au + (v_f^2) / (5.0 * max(v_au, 1e-6))) :
            (0.75 * v_f * (1.0 + (2.0 * v_au^2) / (3.0 * v_f^2) - (v_au^4) / (15.0 * v_f^4)))
        y_r = v_r / (Float64(Z1)^(2.0 / 3.0))
        # ZBL/Brandt-Kitagawa fractional effective charge
        q_frac = 1.0 - exp(-0.92 * y_r - 0.12 * y_r^2)
        clamp(q_frac, 1.0 / Float64(Z1), 1.0)^2
    end

    se_eV_cm2_1e15 = gamma_sq * (Float64(Z1)^2) * s_p
    n_at_cm3 = rho_g_cm3 * _NA_AVOGADRO / M2
    return se_eV_cm2_1e15 * 1.0e-15 * n_at_cm3 * 1.0e-10
end

function srim_total_stopping_mev_per_um(ts::SRIMTableSet, E_MeV::Float64,
                                        Z1::Int, M1::Float64, Z2::Int, M2::Float64,
                                        rho_g_cm3::Float64)::Float64
    return srim_electronic_stopping_mev_per_um(ts, E_MeV, Z1, M1, Z2, M2, rho_g_cm3) +
           srim_nuclear_stopping_mev_per_um(ts, E_MeV, Z1, M1, Z2, M2, rho_g_cm3)
end

"""
    parse_srim_output_table(path::AbstractString; density_g_cm3::Union{Nothing,Float64}=nothing) -> SRIMOutputTable

Parses a SRIM "Stopping / Range Tables" text file (`Ion Energy`, `dE/dx Elec.`, `dE/dx Nuclear`).
Supports `keV`/`MeV` energy units and `MeV/mm`, `eV/A`, or `MeV/(mg/cm2)` stopping units.
"""
function parse_srim_output_table(path::AbstractString;
                                 density_g_cm3::Union{Nothing,Float64}=nothing)::SRIMOutputTable
    E_vec = Float64[]
    se_vec = Float64[]
    sn_vec = Float64[]
    unit_conv = 1.0e-3 # default MeV/mm -> MeV/um

    for raw in eachline(path)
        s = strip(raw)
        isempty(s) && continue
        if occursin("eV / Angstrom", s) || occursin("eV/A", s)
            unit_conv = 1.0e-2 # 1 eV/A = 10 keV/um = 0.01 MeV/um
        elseif occursin("MeV / mm", s) || occursin("MeV/mm", s)
            unit_conv = 1.0e-3
        elseif occursin("MeV / (mg/cm2)", s) && density_g_cm3 !== nothing
            unit_conv = 0.1 * density_g_cm3 # 1 MeV cm^2/mg * rho(g/cm3) = 0.1*rho MeV/um
        end

        parts = split(s)
        length(parts) >= 4 || continue
        e_val = tryparse(Float64, parts[1])
        e_val === nothing && continue
        e_unit = parts[2]
        e_mev = e_unit == "eV" ? e_val * 1e-6 :
                e_unit == "keV" ? e_val * 1e-3 :
                e_unit == "GeV" ? e_val * 1e3 : e_val
        se = tryparse(Float64, parts[3])
        sn = tryparse(Float64, parts[4])
        (se === nothing || sn === nothing) && continue
        push!(E_vec, e_mev)
        push!(se_vec, se * unit_conv)
        push!(sn_vec, sn * unit_conv)
    end
    isempty(E_vec) && throw(ArgumentError("No stopping entries parsed from $path"))
    perm = sortperm(E_vec)
    return SRIMOutputTable(E_vec[perm], se_vec[perm], sn_vec[perm], se_vec[perm] .+ sn_vec[perm])
end

function interpolate_srim_output(tbl::SRIMOutputTable, E_MeV::Float64)::Float64
    E_MeV > 0.0 || return 0.0
    E_MeV <= tbl.E_MeV[1] && return tbl.dEdx_tot_MeV_um[1] * sqrt(E_MeV / tbl.E_MeV[1])
    E_MeV >= tbl.E_MeV[end] && return tbl.dEdx_tot_MeV_um[end]
    idx = searchsortedlast(tbl.E_MeV, E_MeV)
    idx = clamp(idx, 1, length(tbl.E_MeV) - 1)
    t = (E_MeV - tbl.E_MeV[idx]) / (tbl.E_MeV[idx + 1] - tbl.E_MeV[idx])
    return (1.0 - t) * tbl.dEdx_tot_MeV_um[idx] + t * tbl.dEdx_tot_MeV_um[idx + 1]
end

end # module SRIMTables
