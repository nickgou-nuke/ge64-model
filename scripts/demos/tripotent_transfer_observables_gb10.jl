# SPDX-License-Identifier: Apache-2.0
#=
Off-Diagonal TripotentFrame Transfer Observables (gradeP1 & gradeP2)
across the 5-Graded 64Ge -> 68Se Core-Plus-Cluster Patch.
Reuses `FiveGradedBohrMottelson` from `five_graded_bohr_mottelson_simulator.jl`.
=#

using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "five_graded_bohr_mottelson_simulator.jl"))
using .FiveGradedBohrMottelson

const TRANSFER_REPORT_PATH = joinpath(@__DIR__, "runs", "tripotent_transfer_observables_report.txt")

"""
Single-nucleon transfer spectroscopic factor S(0_1^+ [Grade -2] -> I_f [Grade -1 or +1])
for transferring a nucleon of spin j=9/2 onto the triaxial 0_1^+ core (I_i=0, K_i=0).
In the D2 physical basis, |0_1^+> = |I=0, K=0> (unit amplitude), so the transfer
overlap <I_f, n | a†_{j, m} | 0_1^+> projects onto |I_f=j, K=Omega> components
and obeys the Macfarlane-French sum rule sum_n S(0_1^+ -> j_n^+) = 1.0 (before u_j^2 BCS).
"""
function single_nucleon_0_to_j_spectroscopic_factors(sol_j)
    # In |I=j, K> \otimes |j, \Omega>, coupling to R=0 core ground state means K = \Omega.
    # For our real basis, project onto the normalized R=0 core state:
    # psi_{R=0} \propto sum_\Omega (-1)^{j-\Omega} |K=\Omega, \Omega> / sqrt(2j+1)
    j = sol_j.j
    N = round(Int, 2j) + 1
    psi_R0 = zeros(Float64, length(sol_j.k_list))
    for idx in eachindex(sol_j.k_list)
        K = sol_j.k_list[idx]
        O = sol_j.o_list[idx]
        if abs(K - O) < 1e-9
            psi_R0[idx] = 1.0 / sqrt(Float64(N))
        end
    end
    psi_R0 ./= norm(psi_R0)
    S_vals = [abs2(dot(sol_j.vecs[:, n], psi_R0)) for n in 1:size(sol_j.vecs, 2)]
    return S_vals
end

function run_transfer_observables()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    t0 = time()
    pGe = CorePatchParams("64Ge_patch", 64, 0.0744, 25.9, 132.0, 4.5, 0.11, 0.25, 54.0, 0.45, 3.5)

    logline("==========================================================================================")
    logline("Off-Diagonal TripotentFrame Transfer Observables: 64Ge -> 68Se 5-Graded Patch")
    logline("==========================================================================================")

    # 1. Exact TripotentFrame matrix verification of gradeP1 & gradeP2 laws
    Pp = diagm(0 => vcat(ones(4), zeros(8)))
    P0 = diagm(0 => vcat(zeros(4), ones(4), zeros(4)))
    Pm = diagm(0 => vcat(zeros(8), ones(4)))
    gradeP1(X) = Pp * X * P0 + P0 * X * Pm
    gradeP2(Y) = Pp * Y * Pm

    X = randn(12, 12)
    Y = randn(12, 12)
    Z = randn(12, 12)
    T1 = gradeP1(X)
    T2 = gradeP2(Y)
    err_comp = norm(T1 * gradeP1(Y) - gradeP2(X * P0 * Y))
    err_nilp2 = norm(T2 * gradeP2(Z))
    err_nilp21 = norm(T2 * T1)
    err_sumrule = norm(Pm * (T2' * T2) * Pm - T2' * T2)
    logline(@sprintf("\n[1] TripotentFrame Matrix Algebra Checks (12x12):"))
    logline(@sprintf("  ||gradeP1(X)*gradeP1(Y) - gradeP2(X*P0*Y)|| = %.2e", err_comp))
    logline(@sprintf("  ||gradeP2*gradeP2|| = %.2e | ||gradeP2*gradeP1|| = %.2e | ||Pm*(T2'*T2)*Pm - T2'*T2|| = %.2e",
                     err_nilp2, err_nilp21, err_sumrule))
    @assert max(err_comp, err_nilp2, err_nilp21, err_sumrule) < 1e-14

    # 2. Grade +1 (Delta q = +1) single-nucleon (d,p) / (3He,d) transfer: 64Ge(0_1^+) -> 65Ge/65As(9/2^+)
    sol_m1 = solve_grade_pm1_oddA(4.5, -1, pGe)
    S_m1 = single_nucleon_0_to_j_spectroscopic_factors(sol_m1)
    sum_S_m1 = sum(S_m1)
    E0_m1 = sol_m1.energies[1]

    logline(@sprintf("\n[2] gradeP1 (Delta q = +1) Single-Nucleon Transfer: 64Ge(0_1^+) -> 65Ge/65As(9/2_n^+):"))
    for n in 1:min(5, length(S_m1))
        logline(@sprintf("  9/2_%d^+ (Ex=%6.3f MeV): S_dp = %.4f", n, sol_m1.energies[n] - E0_m1, S_m1[n]))
    end
    logline(@sprintf("  Macfarlane-French Sum Rule: sum_n S(0_1^+ -> 9/2_n^+) = %.12f (exact = 1.0)", sum_S_m1))
    @assert abs(sum_S_m1 - 1.0) < 1e-12

    # 3. Grade +1 pickup/stripping Hodge dual: 66Ge/66Se(0_1^+) -> 67As/67Se(9/2_n^+) via -kappa
    sol_p1 = solve_grade_pm1_oddA(4.5, +1, pGe)
    S_p1 = single_nucleon_0_to_j_spectroscopic_factors(sol_p1)
    sum_S_p1 = sum(S_p1)
    E0_p1 = sol_p1.energies[1]

    logline(@sprintf("\n[3] gradeP1 (Delta q = +1) Hodge-Dual Hole Transfer: 66(0_1^+) -> 67As/67Se(9/2_n^+):"))
    for n in 1:min(5, length(S_p1))
        logline(@sprintf("  9/2_%d^+ (Ex=%6.3f MeV): S_3Hed = %.4f", n, sol_p1.energies[n] - E0_p1, S_p1[n]))
    end
    logline(@sprintf("  Macfarlane-French Sum Rule: sum_n S(0_1^+ -> 9/2_n^+) = %.12f (exact = 1.0)", sum_S_p1))
    @assert abs(sum_S_p1 - 1.0) < 1e-12

    # 4. Grade +2 (Delta q = +2) pair transfer linking 64Ge(0+) -> 66Ge(0+)/66As(9+) -> 68Se(0+)
    # Two-nucleon T=1 monopole pair overlap: cos(gamma_i - gamma_f) triaxial shape overlap
    ov_64_66Ge = cos(deg2rad(25.9 - 30.0))  # triaxial core -> transitional 66Ge
    ov_66Ge_68Se = cos(deg2rad(30.0 - 54.0)) # transitional 66Ge -> oblate 68Se
    ov_64_68Se_4p = ov_64_66Ge^2 * ov_66Ge_68Se^2
    logline(@sprintf("\n[4] gradeP2 (Delta q = +2) Pair-Transfer Shape Hindrance Across 64Ge -> 66Ge -> 68Se:"))
    logline(@sprintf("  64Ge(25.9°) -> 66Ge(30.0°) (t,p) shape overlap^2 = %.4f", ov_64_66Ge^2))
    logline(@sprintf("  66Ge(30.0°) -> 68Se(54.0°) (t,p) shape overlap^2 = %.4f (oblate jump!)", ov_66Ge_68Se^2))
    logline(@sprintf("  4-nucleon (64Ge -> 68Se) sequential alpha factor  = %.4f", ov_64_68Se_4p))

    elapsed = time() - t0
    logline(@sprintf("\nRuntime: %.2f s\nALL_TRIPOTENT_TRANSFER_OBSERVABLES_PASSED", elapsed))
    mkpath(dirname(TRANSFER_REPORT_PATH))
    write(TRANSFER_REPORT_PATH, join(lines, "\n") * "\n")
end

run_transfer_observables()
