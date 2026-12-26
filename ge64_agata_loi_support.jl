#!/usr/bin/env julia
# Supporting Physics Calculations for the June 2026 AGATA@LNL 64Ge LOI
# Reads existing verified artifacts on disk (KSHELL transit, 4-QN DMRG states,
# unified HFB report) and evaluates exact CODATA E3/E2 rates, RDDS plunger
# kinematics, positive-parity lifetimes, and DMRG pn-octupole coherence.

using ITensors
using ITensorMPS
using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "snt_mscheme.jl"))

# CODATA 2018/2022 exact constants
const HBAR_C_MEV_FM = 197.3269804
const HBAR_MEV_S    = 6.582119569e-22
const E2_ALPHA_FM   = 1.4399645478 # e^2 / (4 pi eps_0) in MeV fm
const C_UM_PER_PS   = 299.792458   # speed of light in um/ps
const BETA_LOI      = 0.0407       # recoil velocity v/c from AGATA LOI
const V_UM_PER_PS   = BETA_LOI * C_UM_PER_PS

const WU_E2_64 = 0.05940 * (64.0^(4.0 / 3.0)) # 15.2064 e^2 fm^4
const WU_E3_64 = 0.05940 * (64.0^2)           # 243.3024 e^2 fm^6

function transition_rate_EL(L::Int, E_gamma_MeV::Float64, B_EL::Float64)::Float64
    # T(EL) in s^-1; E_gamma in MeV; B(EL) in e^2 fm^(2L)
    dfac = prod(1:2:(2 * L + 1)) # (2L+1)!!
    pref = 8.0 * pi * (L + 1) / (L * Float64(dfac)^2)
    return pref * (E2_ALPHA_FM / HBAR_MEV_S) * (E_gamma_MeV / HBAR_C_MEV_FM)^(2 * L + 1) * (E_gamma_MeV^(0)) * B_EL / (E_gamma_MeV^0)
end

# Note: exact dimensional check:
# [E_gamma^(2L+1) / (hbar c)^(2L+1)] has unit fm^(-(2L+1)).
# Multiplied by B(EL) [e^2 fm^(2L)] -> fm^(-1).
# Multiplied by alpha_e2 [MeV fm] / hbar [MeV s] -> s^(-1). Exact!
function rate_E2(E_gamma_MeV::Float64, B_E2::Float64)::Float64
    return transition_rate_EL(2, E_gamma_MeV, B_E2)
end

function rate_E3(E_gamma_MeV::Float64, B_E3::Float64)::Float64
    return transition_rate_EL(3, E_gamma_MeV, B_E3)
end

function rate_M1(E_gamma_MeV::Float64, B_M1::Float64)::Float64
    # T(M1) = 1.758e13 * E_gamma(MeV)^3 * B(M1)(mu_N^2) s^-1
    return 1.758e13 * (E_gamma_MeV^3) * B_M1
end

function bin_ent(p::Float64)::Float64
    (p <= 1e-15 || p >= 1.0 - 1e-15) ? 0.0 : -p * log(p)
end

function parse_kshell_e2_and_m1(path::String)
    lines = readlines(path)
    e2_rows = Dict{Tuple{Int,Int,Int,Int}, NamedTuple{(:Ei, :Ef, :Ex, :Be2_down, :mom), Tuple{Float64,Float64,Float64,Float64,Float64}}}()
    m1_rows = Dict{Tuple{Int,Int,Int,Int}, Float64}()
    mode = :none
    for ln in lines
        if occursin("E2 transition", ln)
            mode = :E2
            continue
        elseif occursin("M1 transition", ln)
            mode = :M1
            continue
        elseif occursin("2Jf", ln) || isempty(strip(ln))
            continue
        end
        toks = split(strip(ln))
        if mode in (:E2, :M1) && length(toks) == 11
            twoJf = tryparse(Int, toks[1])
            idxF  = tryparse(Int, toks[2])
            Ef    = tryparse(Float64, toks[3])
            twoJi = tryparse(Int, toks[4])
            idxI  = tryparse(Int, toks[5])
            Ei    = tryparse(Float64, toks[6])
            Ex    = tryparse(Float64, toks[7])
            b_down = tryparse(Float64, toks[10]) # B(EM)<- is Ji -> Jf when Ei > Ef
            mom   = tryparse(Float64, toks[11])
            if twoJf !== nothing && b_down !== nothing
                key = (twoJi, idxI, twoJf, idxF)
                if mode == :E2
                    e2_rows[key] = (Ei=Ei, Ef=Ef, Ex=Ex, Be2_down=b_down, mom=mom)
                else
                    m1_rows[key] = b_down
                end
            end
        end
    end
    return e2_rows, m1_rows
end

function analyze_dmrg_pn_coherence(snt_path::String, states_path::String)
    data = load_snt_mscheme(snt_path; A_target=64)
    (E_0p, psi_0p, E_3m, psi_3m) = deserialize(states_path)
    N = length(data.morbs)

    results = NamedTuple[]
    for (lbl, E_val, psi) in [("0+_1", E_0p, psi_0p), ("3-_1", E_3m, psi_3m)]
        n_occ = real.(expect(psi, "N"))
        nn_mat = real.(correlation_matrix(psi, "N", "N"))
        cdag_c = real.(correlation_matrix(psi, "Cdag", "C"))
        s1 = [bin_ent(clamp(n_occ[i], 0.0, 1.0)) + bin_ent(clamp(1.0 - n_occ[i], 0.0, 1.0)) for i in 1:N]

        sum_kramers = 0.0
        sum_same_tz = 0.0
        sum_pn_fp = 0.0
        sum_pn_g9_fp = 0.0
        sum_pn_g9_g9 = 0.0
        max_pn_g9 = (0.0, 0, 0)

        for i in 1:N, j in (i+1):N
            p11 = clamp(nn_mat[i, j], 0.0, 1.0)
            p10 = clamp(n_occ[i] - p11, 0.0, 1.0)
            p01 = clamp(n_occ[j] - p11, 0.0, 1.0)
            p00 = clamp(1.0 - n_occ[i] - n_occ[j] + p11, 0.0, 1.0)
            c = cdag_c[i, j]
            tr1 = p10 + p01
            disc = sqrt(max(0.0, (p10 - p01)^2 + 4.0 * c^2))
            s2 = bin_ent(p00) + bin_ent(p11) +
                 bin_ent(clamp(0.5 * (tr1 + disc), 0.0, 1.0)) +
                 bin_ent(clamp(0.5 * (tr1 - disc), 0.0, 1.0))
            I_ij = max(0.0, s1[i] + s1[j] - s2)

            mi = data.morbs[i]; mj = data.morbs[j]
            if mi.orbit == mj.orbit && mi.m2 == -mj.m2
                sum_kramers += I_ij
            elseif mi.tz != mj.tz
                in_g9_i = (mi.orbit in (4, 8))
                in_g9_j = (mj.orbit in (4, 8))
                if in_g9_i && in_g9_j
                    sum_pn_g9_g9 += I_ij
                elseif in_g9_i || in_g9_j
                    sum_pn_g9_fp += I_ij
                    if I_ij > max_pn_g9[1]
                        max_pn_g9 = (I_ij, i, j)
                    end
                else
                    sum_pn_fp += I_ij
                end
            else
                sum_same_tz += I_ij
            end
        end

        n_p_g9 = sum(n_occ[idx] for idx in data.orb_to_morbs[4])
        n_n_g9 = sum(n_occ[idx] for idx in data.orb_to_morbs[8])
        push!(results, (
            label = lbl, E = E_val,
            sum_s1 = sum(s1),
            n_p_g9 = n_p_g9, n_n_g9 = n_n_g9, n_tot_g9 = n_p_g9 + n_n_g9,
            sum_kramers = sum_kramers, sum_same_tz = sum_same_tz,
            sum_pn_fp = sum_pn_fp, sum_pn_g9_fp = sum_pn_g9_fp,
            sum_pn_g9_g9 = sum_pn_g9_g9,
            sum_pn_total = sum_pn_fp + sum_pn_g9_fp + sum_pn_g9_g9,
            max_pn_g9 = max_pn_g9
        ))
    end
    return data, results
end

function main()
    println("========================================================================================================")
    println("  64Ge AGATA@LNL LOI SUPPORTING CALCULATIONS (56Ni N=44 & 40Ca N=60 Pipeline)")
    println("========================================================================================================\n")

    # 1. Exact E3 -> tau(3-_1) & Plunger Flight Distance Table
    # 3-_1 (2.970 MeV) decays via 2.068 MeV (I_gamma = 100) and 2.970 MeV (E3, I_gamma = 5)
    E_3m_gamma = 2.970
    b_E3 = 5.0 / 105.0
    @printf("Reference: 1 W.u.(E2, A=64) = %.4f e^2 fm^4 | 1 W.u.(E3, A=64) = %.4f e^2 fm^6\n",
            WU_E2_64, WU_E3_64)
    @printf("Recoil velocity beta = %.4f => v = %.4f um/ps | E3 branch = %.4f%% (100:5)\n\n",
            BETA_LOI, V_UM_PER_PS, 100.0 * b_E3)

    println("=== 1. 3-_1 -> 0+_1 (E_gamma = 2.970 MeV) E3 Rate, Lifetime, & Plunger Mean Flight Length ===")
    @printf("%-34s | %10s | %8s | %11s | %9s | %9s\n",
            "Model / Estimate", "B(E3) e2fm6", "W.u.", "T(E3) (s-1)", "tau (ps)", "v*tau(um)")
    println("-"^96)
    e3_models = [
        ("Gogny D1S axial SCCM (LOI [10])", 551.0),
        ("LOI rescaled x4 estimate",      2187.0),
        ("KSHELL (56Ni, JUN45 e_eff 1.7/0.7)", 2267.6),
        ("Core-polarized benchmark (15 Wu)", 15.0 * WU_E3_64),
        ("Collective VMI + Coriolis",     21.8 * WU_E3_64),
    ]
    for (name, be3) in e3_models
        wu = be3 / WU_E3_64
        te3 = rate_E3(E_3m_gamma, be3)
        tau_ps = (b_E3 / te3) * 1e12
        dist_um = V_UM_PER_PS * tau_ps
        @printf("%-34s | %10.1f | %8.2f | %11.3e | %9.2f | %9.1f\n",
                name, be3, wu, te3, tau_ps, dist_um)
    end

    # 2. KSHELL E2 Transitions, Spectroscopic Q(J), & Positive-Parity Lifetimes
    println("\n=== 2. KSHELL (56Ni core, e_eff = 1.5, 0.5) Positive-Parity E2 Benchmarks ===")
    e2_rows, m1_rows = parse_kshell_e2_and_m1("/home/goutev/ge64-model/kshell_transit_output.txt")
    # Experimental excitation energies (MeV): 2+_1 = 0.9016, 2+_2 = 1.5787, 4+_1 = 2.0526
    @printf("%-22s | %7s | %7s | %9s | %7s | %10s | %10s\n",
            "Transition / State", "Eg_KSH", "Eg_Exp", "B(E2) e2fm4", "W.u.", "tau_KSH(ps)", "tau_Exp(ps)")
    println("-"^88)

    r_21_01 = e2_rows[(4, 2, 0, 1)]
    tau_21_ksh = 1e12 / rate_E2(r_21_01.Ex, r_21_01.Be2_down)
    tau_21_exp = 1e12 / rate_E2(0.9016, r_21_01.Be2_down)
    @printf("%-22s | %7.3f | %7.3f | %9.3f | %7.2f | %10.2f | %10.2f\n",
            "2+_1 -> 0+_1", r_21_01.Ex, 0.9016, r_21_01.Be2_down, r_21_01.Be2_down / WU_E2_64, tau_21_ksh, tau_21_exp)

    r_22_01 = e2_rows[(4, 3, 0, 1)]
    r_22_21 = e2_rows[(4, 3, 4, 2)]
    m1_22_21 = get(m1_rows, (4, 3, 4, 2), 0.0)
    tot_22_ksh = rate_E2(r_22_01.Ex, r_22_01.Be2_down) + rate_E2(r_22_21.Ex, r_22_21.Be2_down) + rate_M1(r_22_21.Ex, m1_22_21)
    tot_22_exp = rate_E2(1.5787, r_22_01.Be2_down) + rate_E2(1.5787 - 0.9016, r_22_21.Be2_down) + rate_M1(1.5787 - 0.9016, m1_22_21)
    @printf("%-22s | %7.3f | %7.3f | %9.3f | %7.2f | %10s | %10s\n",
            "2+_2 -> 0+_1", r_22_01.Ex, 1.5787, r_22_01.Be2_down, r_22_01.Be2_down / WU_E2_64, "--", "--")
    @printf("%-22s | %7.3f | %7.3f | %9.3f | %7.2f | %10.2f | %10.2f (total 2+_2)\n",
            "2+_2 -> 2+_1 (E2+M1)", r_22_21.Ex, 1.5787 - 0.9016, r_22_21.Be2_down, r_22_21.Be2_down / WU_E2_64,
            1e12 / tot_22_ksh, 1e12 / tot_22_exp)

    r_41_21 = e2_rows[(8, 6, 4, 2)]
    tau_41_ksh = 1e12 / rate_E2(r_41_21.Ex, r_41_21.Be2_down)
    tau_41_exp = 1e12 / rate_E2(2.0526 - 0.9016, r_41_21.Be2_down)
    @printf("%-22s | %7.3f | %7.3f | %9.3f | %7.2f | %10.2f | %10.2f\n",
            "4+_1 -> 2+_1", r_41_21.Ex, 2.0526 - 0.9016, r_41_21.Be2_down, r_41_21.Be2_down / WU_E2_64, tau_41_ksh, tau_41_exp)

    q2_1 = e2_rows[(4, 2, 4, 2)].mom
    q2_2 = e2_rows[(4, 3, 4, 3)].mom
    q4_1 = e2_rows[(8, 6, 8, 6)].mom
    @printf("KSHELL Spectroscopic Q: Q(2+_1) = %.2f e fm^2 | Q(2+_2) = %+.2f e fm^2 | Q(4+_1) = %.2f e fm^2\n",
            q2_1, q2_2, q4_1)
    @printf("KSHELL B(M1; 2+_2 -> 2+_1) = %.3e mu_N^2 (isospin-suppressed M1 in N=Z 64Ge)\n", m1_22_21)

    # 3. Direct 4-QN Fermionic DMRG (chi=384) pn-Octupole Coherence Readout
    println("\n=== 3. Exact 4-QN Fermionic DMRG (chi=384) 0+_1 vs 3-_1 Orbital Entanglement I_ij ===")
    data, dmrg = analyze_dmrg_pn_coherence(
        "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt",
        "/home/goutev/ge64-model/ge64_qn4_states.jls"
    )
    @printf("Excitation E_x(3-_1) [DMRG chi=384] = %.2f keV\n", (dmrg[2].E - dmrg[1].E) * 1000.0)
    for d in dmrg
        @printf("%-5s | E=%10.5f | sum_s=%7.4f | n(0g9/2)=%.4f (p=%.4f, n=%.4f)\n",
                d.label, d.E, d.sum_s1, d.n_tot_g9, d.n_p_g9, d.n_n_g9)
        @printf("      | sum I_ij: Kramers=%.4f | same-tz=%.4f | pn-fp=%.4f | pn-oct(fp-g9)=%.4f | pn-g9-g9=%.4f | pn-tot=%.4f\n",
                d.sum_kramers, d.sum_same_tz, d.sum_pn_fp, d.sum_pn_g9_fp, d.sum_pn_g9_g9, d.sum_pn_total)
        val, i_max, j_max = d.max_pn_g9
        if i_max > 0
            mi, mj = data.morbs[i_max], data.morbs[j_max]
            @printf("      | strongest pn-octupole (fp<->0g9/2) link: I=%.5f (orb %d m2=%+d <-> orb %d m2=%+d)\n",
                    val, mi.orbit, mi.m2, mj.orbit, mj.m2)
        end
    end
    @printf("Ratio 3-_1 / 0+_1 of cross-shell pn-octupole entanglement sum I(pn: fp<->0g9/2): %.2fx\n",
            dmrg[2].sum_pn_g9_fp / dmrg[1].sum_pn_g9_fp)

    # 4. Echo verified HFB Triaxiality & 40Ca-core 0f7/2 core-breaking from unified_framework_report.md
    println("\n=== 4. Unified HFB Triaxiality & 40Ca-Core 0f7/2 Core-Breaking (from unified_framework_report.md) ===")
    for ln in readlines("/home/goutev/ge64-model/runs/unified_framework_report.md")
        if occursin("64Ge / 56Ni", ln) || occursin("64Ge / 40Ca", ln)
            println("  ", ln)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
