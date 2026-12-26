# SPDX-License-Identifier: Apache-2.0
#=
Feshbach Effective Hamiltonian H_eff(E) = Schur Complement & Dicke Superradiance
Coupled directly to 5-Graded Bohr-Mottelson gradeP1 Spectroscopic Vectors (64Ge->65Ge).
=#

using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "five_graded_bohr_mottelson_transfer_gb10.jl"))
using .FiveGradedBMTransfer

const FESHBACH_REPORT_PATH = joinpath(@__DIR__, "runs", "feshbach_schur_tripotent_report.txt")

function run_feshbach_suite()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    t0 = time()
    pGe = CorePatchParams("64Ge_patch", 64, 0.0744, 25.9, 132.0, 4.5, 0.11, 0.25, 1.80, 54.0, 0.45, 3.5)
    s0_core = solve_grade_m2_core(0, pGe)
    s92_m1  = solve_grade_pm1_oddA(4.5, -1, pGe)
    tr_dp   = transfer_gradeP1_m2_to_m1(s0_core, 1, s92_m1)

    # Bound Q-space: lowest 5 9/2^+ states of 65Ge (excitation energies in MeV)
    nQ = min(5, length(s92_m1.energies))
    E_Q = s92_m1.energies[1:nQ] .- s92_m1.energies[1]
    H_QQ = Matrix(Diagonal(E_Q))
    v_dp = tr_dp.amps[1:nQ]  # gradeP1 spectroscopic amplitude vector

    # Open P-space: 2 continuum doorway channels (proton + neutron g9/2 thresholds)
    nP = 2
    E_thr = [2.0, 4.2]
    H_PP = Matrix(Diagonal(E_thr))

    logline("==========================================================================================")
    logline("Feshbach H_eff(E) = Schur Complement & Dicke Superradiance (65Ge gradeP1 Couplings)")
    logline("==========================================================================================")

    # 1. Verify exact block-determinant law det(H_tot - E I) == det(H_eff(E) - E I) * det(H_PP - E I)
    logline("\n[1] Feshbach-Bruhat Determinant Factorization Across Scattering Thresholds:")
    V_mat = hcat(0.60 .* v_dp, 0.35 .* reverse(v_dp))
    for E_test in (-0.5, 1.5, 2.0 + 1e-6, 3.1, 4.2 - 1e-6, 5.5)
        D_QQ = H_QQ - E_test * I(nQ)
        D_PP = H_PP - E_test * I(nP)
        H_tot_E = [D_QQ V_mat; V_mat' D_PP]
        R_PP = inv(D_PP)
        H_eff_E = D_QQ - V_mat * R_PP * V_mat'
        lhs = det(H_tot_E)
        rhs = det(H_eff_E) * det(D_PP)
        rel_err = abs(lhs - rhs) / max(abs(lhs), 1.0)
        tag = minimum(abs.(E_thr .- E_test)) < 1e-5 ? "BRUHAT_HORIZON" : "AWAY_FROM_THR"
        logline(@sprintf("  E=%7.4f MeV (%-14s): det(D_PP)=%+11.4e | rel_err=%.2e",
                         E_test, tag, det(D_PP), rel_err))
        @assert rel_err < 1e-12 * max(1.0, 1.0 / abs(det(D_PP)))
    end

    # 2. Auerbach-Zelevinsky / Dicke Superradiance with imaginary continuum coupling -i/2 W
    logline("\n[2] Auerbach-Zelevinsky / Dicke Superradiance Trapping (gradeP1 9/2^+ Doorway):")
    W_dp = v_dp * v_dp'  # rank-1 Dicke doorway built from gradeP1 spectroscopic amplitudes
    for gamma_c in (0.1, 0.5, 2.0, 5.0, 12.0)
        H_eff_c = ComplexF64.(H_QQ) .- (0.5im * gamma_c) .* ComplexF64.(W_dp)
        evals = eigvals(H_eff_c)
        widths = sort(-2.0 .* imag.(evals); rev=true)
        tr_W = gamma_c * tr(W_dp)
        sum_G = sum(widths)
        sr_frac = widths[1] / sum_G
        tr_err = abs(tr_W - sum_G)
        logline(@sprintf("  gamma_c=%5.1f MeV: Gamma_SR=%6.4f (%.1f%% of sum) | max_trapped=%.4f | |Tr(W)-sum(G)|=%.2e",
                         gamma_c, widths[1], 100.0 * sr_frac, widths[2], tr_err))
        @assert tr_err < 1e-13
    end

    elapsed = time() - t0
    logline(@sprintf("\nRuntime: %.2f s\nALL_FESHBACH_SCHUR_TRIPOTENT_PASSED", elapsed))
    mkpath(dirname(FESHBACH_REPORT_PATH))
    write(FESHBACH_REPORT_PATH, join(lines, "\n") * "\n")
end

run_feshbach_suite()
