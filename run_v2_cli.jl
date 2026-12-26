#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 InfoGeometry Engine Contributors
# Unified declarative CLI runner for the v2.0 chart-wide nuclear physics engine.
#
# Usage:
#   julia run_v2_cli.jl [path/to/input.toml] [optional_output_dir]

using Printf

include(joinpath(@__DIR__, "src", "v2", "InfoGeometryV2.jl"))
using .InfoGeometryV2

function main(args::Vector{String})
    toml_path = length(args) >= 1 ? args[1] : joinpath(@__DIR__, "examples", "ge64_v2_demo.toml")
    out_override = length(args) >= 2 ? args[2] : nothing

    res = InfoGeometryV2.run_v2_cli(toml_path; output_dir_override=out_override)

    nuc = res.config["nucleus"]
    Z = Int(nuc["Z"])
    N = Int(nuc["N"])
    A = Int(get(nuc, "A", Z + N))
    sym = String(nuc["symbol"])

    @printf("=== InfoGeometryV2 Declarative Run: %d%s (Z=%d, N=%d) ===\n", A, sym, Z, N)
    @printf("  [R1] DD-RMF (%s): E_tot = %.4f MeV, r_ch = %.4f fm, r_skin = %.4f fm, converged=%s\n",
            string(res.rmf.functional), res.rmf.E_tot, res.rmf.r_ch, res.rmf.r_skin, string(res.rmf.converged))
    @printf("  [R2] Time-Odd Cranked: omega=%.3f MeV, I_x=%.4f hbar^2/MeV, TR_broken=%s\n",
            res.time_odd.omega_crank, res.time_odd.moment_of_inertia, string(res.time_odd.tr_broken))
    @printf("  [R2] 4N pn-Nambu (T=0+T=1): E_hfb=%.4f MeV, E_T1=%.4f MeV, E_T0=%.4f MeV, herm_err=%.2e, cc_err=%.2e\n",
            res.pn_4n.E_hfb, res.pn_4n.E_pair_T1, res.pn_4n.E_pair_T0,
            res.pn_4n.hermitian_err, res.pn_4n.charge_conj_err)
    e2_1 = haskey(res.collective_5dch.energies_by_spin, 2) ? res.collective_5dch.energies_by_spin[2][1] : NaN
    e4_1 = haskey(res.collective_5dch.energies_by_spin, 4) ? res.collective_5dch.energies_by_spin[4][1] : NaN
    @printf("  [R3] 5DCH: E(2+_1)=%.4f MeV, E(4+_1)=%.4f MeV, R4/2=%.3f, B(E2;2+->0+)=%.2f W.u.\n",
            e2_1, e4_1, res.collective_5dch.R42, res.collective_5dch.be2_2p_to_0p_Wu)
    @printf("  [R4] Berggren Basis: n_bound=%d, n_gamow=%d, n_cont=%d, biortho_err=%.2e, completeness_err=%.2e\n",
            length(res.berggren.basis.bound_states),
            length(res.berggren.basis.gamow_states),
            length(res.berggren.basis.continuum_states),
            res.berggren.basis.biortho_err,
            res.berggren.completeness.completeness_err)
    @printf("  [R5] DWBA (grade=%d, l=%d): sigma_int=%.4f mb, scaling_res=%.2e\n",
            res.dwba.grade, res.dwba.l_tr, res.dwba.sigma_integrated_mb, res.dwba.scaling_residual)
    @printf("  [R5] 0nubb Chiral 2b+Contact: M_tot=%.4f, M_2b=%.4f, M_cont=%.4f, quench_2b=%.4f\n",
            res.double_beta.M0nu_tot, res.double_beta.M0nu_2b,
            res.double_beta.M0nu_cont, res.double_beta.quenching_ratio_2b)

    println("  [R6] Exported Files:")
    for f in res.exported_files
        println("    - ", f)
        if occursin("ripl", lowercase(basename(f)))
            v = InfoGeometryV2.validate_ripl3_file(f)
            @printf("      RIPL-3 valid=%s (levels=%d, gammas=%d)\n", string(v.ok), v.n_levels, v.n_gammas)
            v.ok || error("RIPL-3 validation failed: $(v.errors)")
        elseif occursin("ensdf", lowercase(basename(f))) && !endswith(lowercase(f), ".csv")
            v = InfoGeometryV2.validate_ensdf_cards(f)
            @printf("      ENSDF 80-col valid=%s (cards=%d, max_len=%d)\n", string(v.ok), v.n_cards, v.max_line_len)
            v.ok || error("ENSDF validation failed: $(v.errors)")
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
