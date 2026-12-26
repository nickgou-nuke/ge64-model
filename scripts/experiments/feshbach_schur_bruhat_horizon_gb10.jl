# SPDX-License-Identifier: Apache-2.0
# Feshbach P+Q=1 Effective Hamiltonian = Schur Complement / Bruhat Horizon / Dicke Widths

module FeshbachSchurBruhatHorizon

using LinearAlgebra
using Printf

include("five_graded_bohr_mottelson_transfer_gb10.jl")
using .FiveGradedBMTransfer

const REPORT_PATH = joinpath(@__DIR__, "runs", "feshbach_schur_bruhat_horizon_report.txt")

function run_feshbach_schur_suite()
    t0 = time()
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))

    pGe = CorePatchParams("64Ge_patch", 64, 0.0744, 25.9, 132.0, 4.5, 0.11, 0.25, 1.80, 54.0, 0.45, 3.5)

    # Q-space: Grade 0 66As(9+_n) yrast+excited subspace (top 6 eigenstates)
    # P-space: Grade -1 65Ge(9/2+_n) continuum/doorway channels (all 5 eigenstates)
    s92_m1 = solve_grade_pm1_oddA(4.5, -1, pGe)
    s9_as66 = solve_grade_0_exact(9, pGe; channel = :np_T0)
    tr_m1_to_as66 = transfer_gradeP1_m1_to_0(s92_m1, s9_as66)

    nQ = min(6, length(s9_as66.energies))
    nP = length(s92_m1.energies)
    E_Q0 = s9_as66.energies[1]
    E_P0 = s92_m1.energies[1]

    H_QQ = Matrix(Diagonal(s9_as66.energies[1:nQ] .- E_Q0))
    # Shift P-space threshold slightly above Q-space g.s. (e.g. S_p = 2.0 MeV)
    S_p = 2.0
    H_PP = Matrix(Diagonal((s92_m1.energies[1:nP] .- E_P0) .+ S_p))
    # Coupling H_QP = v_coup * gradeP1_amps[1:nQ, 1:nP]
    v_coup = 0.45
    H_QP = v_coup .* tr_m1_to_as66.amps[1:nQ, 1:nP]
    H_PQ = Matrix(H_QP')
    H_full = [H_QQ H_QP; H_PQ H_PP]

    # 1. Exact Bruhat-Horizon Determinant Factorization & Aitken Green's Function Check
    E_test = 1.25 + 0.15im
    IQ = Matrix{ComplexF64}(I, nQ, nQ)
    IP = Matrix{ComplexF64}(I, nP, nP)
    G_PP = inv(H_PP - E_test .* IP)
    H_eff = H_QQ - H_QP * G_PP * H_PQ

    det_full = det(H_full - E_test .* Matrix{ComplexF64}(I, nQ + nP, nQ + nP))
    det_fact = det(H_PP - E_test .* IP) * det(H_eff - E_test .* IQ)
    det_err = abs(det_full - det_fact) / max(abs(det_full), 1.0)

    G_full_QQ = inv(H_full - E_test .* Matrix{ComplexF64}(I, nQ + nP, nQ + nP))[1:nQ, 1:nQ]
    G_eff_QQ  = inv(H_eff - E_test .* IQ)
    aitken_err = norm(G_full_QQ - G_eff_QQ) / norm(G_full_QQ)

    # 2. Weinstein-Aronszajn Duality: det(I_Q + H_QP * G_PP * H_PQ) == det(I_P + G_PP * H_PQ * H_QP)
    wa_lhs = det(IQ + H_QP * G_PP * H_PQ)
    wa_rhs = det(IP + G_PP * H_PQ * H_QP)
    wa_err = abs(wa_lhs - wa_rhs)

    # 3. Hermitian Shift + Positive-Semidefinite Dicke Superradiance Width Matrix at E = 3.5 + 0.25im
    E_open = 3.5
    eta = 0.25
    G_PP_open = inv(H_PP - (E_open + im * eta) .* IP)
    G_re = 0.5 .* (G_PP_open + G_PP_open')
    G_im = -0.5im .* (G_PP_open - G_PP_open') # positive definite Lorentzian imaginary part
    H_eff_open = H_QQ - H_QP * G_PP_open * H_PQ
    H_shift = H_QQ - H_QP * G_re * H_PQ
    Gamma_Dicke = 2.0 .* (H_QP * G_im * H_PQ)
    split_err = norm(H_eff_open - (H_shift - 0.5im .* Gamma_Dicke))
    gamma_eigs = eigvals(Hermitian(0.5 .* (Gamma_Dicke + Gamma_Dicke')))
    min_gamma_eig = minimum(gamma_eigs)
    max_gamma_eig = maximum(gamma_eigs)

    # 4. Bruhat Horizon Threshold Scan (E approaching S_p = 2.0 MeV)
    hor_near = abs(det(H_PP - (S_p - 1e-4) .* IP))
    hor_far  = abs(det(H_PP - (S_p - 1.0) .* IP))

    @assert det_err < 1e-12 "Bruhat determinant factorization failed: $det_err"
    @assert aitken_err < 1e-12 "Aitken Green's function identity failed: $aitken_err"
    @assert wa_err < 1e-12 "Weinstein-Aronszajn duality failed: $wa_err"
    @assert split_err < 1e-13 "Hermitian splitting failed: $split_err"
    @assert min_gamma_eig >= -1e-13 "Dicke width matrix not PSD: $min_gamma_eig"
    @assert hor_near < 1e-3 * hor_far

    logline("=== Feshbach P+Q=1 Schur Complement / Bruhat Horizon / Dicke Widths (66As) ===")
    logline(@sprintf("Elapsed = %.3f s | dim(Q)=%d, dim(P)=%d", time() - t0, nQ, nP))
    logline(@sprintf("Bruhat Det Factorization Err : %.3e", det_err))
    logline(@sprintf("Aitken Green's Function Err  : %.3e", aitken_err))
    logline(@sprintf("Weinstein-Aronszajn Err      : %.3e", wa_err))
    logline(@sprintf("Hermitian+Width Split Err    : %.3e", split_err))
    logline(@sprintf("Dicke Width Eigenvalues (E=%.1f+%.2fi): min=%.3e >= 0, max=%.4f MeV (Tr=%.4f MeV)",
                     E_open, eta, min_gamma_eig, max_gamma_eig, sum(gamma_eigs)))
    logline(@sprintf("Bruhat Horizon |det(H_PP-E)| : at S_p-1.0 -> %.4e | at S_p-1e-4 -> %.4e",
                     hor_far, hor_near))
    logline("ALL_FESHBACH_SCHUR_BRUHAT_CHECKS_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    FeshbachSchurBruhatHorizon.run_feshbach_schur_suite()
end
