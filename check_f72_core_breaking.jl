#!/usr/bin/env julia
# Quantifies 56Ni (Z=28, N=28) core-breaking via 1f7/2 hole occupancies <8 - n(1f7/2)>
# from 40Ca-core SO(2N)/U(N) Grassmannian HFB and 4-QN Fermionic DMRG outputs.
using LinearAlgebra
using Printf
using Serialization
using ITensors
using ITensorMPS

include(joinpath(@__DIR__, "snt_mscheme.jl"))

function _extract_dmrg_states(raw)
    if raw isa Tuple && length(raw) == 4
        return [("4-QN DMRG (0+_1)", raw[2]), ("4-QN DMRG (3-_1)", raw[4])]
    elseif raw isa AbstractDict
        out = Tuple{String, Any}[]
        haskey(raw, :psi_0p) && push!(out, ("4-QN DMRG (0+_1)", raw[:psi_0p]))
        haskey(raw, :psi_3m) && push!(out, ("4-QN DMRG (3-_1)", raw[:psi_3m]))
        return out
    elseif raw isa NamedTuple
        out = Tuple{String, Any}[]
        hasproperty(raw, :psi_0p) && push!(out, ("4-QN DMRG (0+_1)", raw.psi_0p))
        hasproperty(raw, :psi_3m) && push!(out, ("4-QN DMRG (3-_1)", raw.psi_3m))
        return out
    end
    return Tuple{String, Any}[]
end

function analyze_f72_holes(snt_path::String;
                           hfb_rho_file::String="/home/goutev/ge64-model/runs/64Ge/hfb_ca40_rho.jls",
                           dmrg_states_file::String="/home/goutev/ge64-model/runs/64Ge/64Ge_qn4_states.jls")
    data = load_snt_mscheme(snt_path; A_target=64)
    morbs = data.morbs
    orbits = data.orbits

    pi_f72 = [m.idx for m in morbs if m.tz < 0 && orbits[m.orbit].l == 3 && m.j2 == 7]
    nu_f72 = [m.idx for m in morbs if m.tz > 0 && orbits[m.orbit].l == 3 && m.j2 == 7]
    pi_g92 = [m.idx for m in morbs if m.tz < 0 && orbits[m.orbit].l == 4 && m.j2 == 9]
    nu_g92 = [m.idx for m in morbs if m.tz > 0 && orbits[m.orbit].l == 4 && m.j2 == 9]

    println("======================================================================================")
    println("  56Ni Core-Breaking Diagnostic: 1f7/2 Hole Occupancies <8 - n(1f7/2)> in 64Ge")
    println("  SNT: $snt_path ($(length(morbs)) M-scheme orbitals)")
    println("======================================================================================")
    println("  Method / State       │ <n_p(f7/2)> │ h_p(f7/2) │ <n_n(f7/2)> │ h_n(f7/2) │ Total Holes │ <n(g9/2)>")
    println("  ─────────────────────┼─────────────┼───────────┼─────────────┼───────────┼─────────────┼──────────")

    function print_row(label::String, occ::Vector{Float64})
        np_f = isempty(pi_f72) ? 0.0 : sum(occ[pi_f72])
        nn_f = isempty(nu_f72) ? 0.0 : sum(occ[nu_f72])
        hp   = isempty(pi_f72) ? 0.0 : (8.0 - np_f)
        hn   = isempty(nu_f72) ? 0.0 : (8.0 - nn_f)
        ng   = (isempty(pi_g92) ? 0.0 : sum(occ[pi_g92])) +
               (isempty(nu_g92) ? 0.0 : sum(occ[nu_g92]))
        @printf("  %-20s │ %11.4f │ %9.4f │ %11.4f │ %9.4f │ %11.4f │ %8.4f\n",
                label, np_f, hp, nn_f, hn, hp + hn, ng)
    end

    if isfile(hfb_rho_file)
        rho_hfb = deserialize(hfb_rho_file)
        occ_hfb = real.(diag(rho_hfb))
        print_row("SO(2N)/U(N) HFB", occ_hfb)
    else
        println("  [Info] HFB density file not found at $hfb_rho_file (run Pillar 1 with Ca40 .snt first)")
    end

    if isfile(dmrg_states_file)
        raw = deserialize(dmrg_states_file)
        for (lbl, psi) in _extract_dmrg_states(raw)
            occ_mps = Float64.(real.(expect(psi, "N")))
            print_row(lbl, occ_mps)
        end
    else
        println("  [Info] DMRG state file not found at $dmrg_states_file (run Pillar 3 with Ca40 .snt first)")
    end
    println("======================================================================================")
end

if abspath(PROGRAM_FILE) == @__FILE__
    snt_arg = length(ARGS) >= 1 ? ARGS[1] : "/home/goutev/ge64-model/Ge64_Ca40core_chiEFT.snt"
    analyze_f72_holes(snt_arg)
end
