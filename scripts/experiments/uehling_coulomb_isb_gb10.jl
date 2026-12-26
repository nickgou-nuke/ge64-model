#!/usr/bin/env julia
#=
Uehling 1-Loop QED Vacuum Polarization, Running α(Q²), and Mirror ISB Benchmark
=================================================================================
Thin verification driver calling `NuclearV2.DensityDependentRMF` for exact 1-loop
QED Uehling vacuum polarization + Callan-Symanzik running α(Q²), plus self-consistent
Dirac-RHB mirror displacement energy (MDE) and charge-radius checks:
  1. Point-charge Uehling kernel w(u), monotone screening α_eff(r₁) ≥ α_eff(r₂) > α₀
  2. Folded 2pF nuclear Uehling potentials for ⁴⁰Ca, ⁶⁴Ge, ²⁰⁸Pb (central V_Ueh(0))
  3. Mirror Coulomb displacement Uehling shifts ΔE_Ueh for A = 31, 47, 67
  4. Self-consistent RHB Uehling MDE shift (ΔE_MDE > 0) and r_ch shift (31S - 31P)
  5. 1-loop QED Callan-Symanzik running α(Q²) & ODE dα/d(ln Q²) = β_QED * α²
=#

using Printf
using NuclearV2

const DDRMF = NuclearV2.DensityDependentRMF
const ALPHA_0 = DDRMF.ALPHA_0
const M_E_MEV = DDRMF.M_E_MEV
const BETA_QED = DDRMF.BETA_QED

function main()
    println("=== Uehling 1-Loop QED Vacuum Polarization & Running α(Q²) Verification ===")

    # 1. Spectral weight and monotone screening checks
    u_test = [1.0, 1.05, 1.5, 3.0, 10.0]
    for u in u_test
        w = DDRMF.uehling_weight(u)
        bound = 1.5 / u
        @assert w >= 0.0 && w <= bound + 1e-15
        if u > 1.0
            @assert w > 0.0
        end
    end

    radii = [0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 200.0]
    alphas = [DDRMF.alpha_effective_spatial(r) for r in radii]
    for i in 1:length(radii)
        @assert alphas[i] > ALPHA_0
        if i < length(radii)
            @assert alphas[i] >= alphas[i + 1]
        end
    end
    @printf("Point-charge screening: α_eff(0.5 fm) = %.8f (1/α_eff = %.5f), α_eff(200 fm) = %.8f (bare 1/α₀ = %.5f)\n",
        alphas[1], 1.0 / alphas[1], alphas[end], 1.0 / ALPHA_0)

    # 2. Folded nuclear Uehling potentials for 40Ca, 64Ge, 208Pb
    println("\n--- Folded Nuclear Uehling Potentials ---")
    for (name, Z, A) in [("40Ca", 20, 40), ("64Ge", 32, 64), ("208Pb", 82, 208)]
        res = DDRMF.folded_nuclear_uehling(Z, A)
        @assert res.V_Ueh[1] > 0.0
        @assert res.dE_Ueh_self > 0.0
        ratio_pct = 100.0 * res.V_Ueh[1] / res.V_C[1]
        @printf("%-6s (Z=%2d, A=%3d): V_C(0)=%7.3f MeV, V_Ueh(0)=%6.4f MeV (%.3f%%), E_Ueh_self=%6.4f MeV\n",
            name, Z, A, res.V_C[1], res.V_Ueh[1], ratio_pct, res.dE_Ueh_self)
    end

    # 3. Mirror Coulomb displacement shifts (A = 31, 47, 67)
    println("\n--- Mirror Nucleus Uehling Displacement Shifts ---")
    for (name, Z_core, A) in [("A=31 (31S-31P)", 15, 31), ("A=47 (47Cr-47V)", 23, 47), ("A=67 (67As-67Ge)", 32, 67)]
        res = DDRMF.folded_nuclear_uehling(Z_core, A)
        @assert res.dE_Ueh_mirror > 0.0
        @printf("%-18s: ΔE_Ueh = %+.4f keV\n", name, 1000.0 * res.dE_Ueh_mirror)
    end

    # 4. Self-consistent RHB Uehling MDE & r_ch checks (31S vs 31P, 208Pb)
    println("\n--- Self-Consistent Dirac-RHB Uehling Shifts ---")
    s_ueh = DDRMF.solve_spherical_dd_rmf(16, 15; functional=:DDPC1, N_ho=10, include_uehling=true, tol=1e-7)
    s_bar = DDRMF.solve_spherical_dd_rmf(16, 15; functional=:DDPC1, N_ho=10, include_uehling=false, tol=1e-7)
    p_ueh = DDRMF.solve_spherical_dd_rmf(15, 16; functional=:DDPC1, N_ho=10, include_uehling=true, tol=1e-7)
    p_bar = DDRMF.solve_spherical_dd_rmf(15, 16; functional=:DDPC1, N_ho=10, include_uehling=false, tol=1e-7)
    @assert s_ueh.converged && s_bar.converged && p_ueh.converged && p_bar.converged
    mde_ueh = s_ueh.E_tot - p_ueh.E_tot
    mde_bar = s_bar.E_tot - p_bar.E_tot
    dmde_ueh = mde_ueh - mde_bar
    drch_s = s_ueh.r_ch - s_bar.r_ch
    @assert dmde_ueh > 0.0 "Self-consistent Uehling MDE shift must be positive, got $dmde_ueh"
    @assert abs(drch_s) > 0.0 "Self-consistent Uehling r_ch shift must be nonzero"
    @printf("31S-31P RHB MDE Uehling shift: ΔE_MDE^Ueh = %+.4f keV, Δr_ch(31S) = %+.3e fm\n",
        1000.0 * dmde_ueh, drch_s)

    # 5. 1-loop QED Callan-Symanzik running α(Q²) & ODE verification
    println("\n--- 1-Loop QED Running Coupling α(Q²) ---")
    Q_list = [1.0, 10.0, 100.0, 1000.0, 91187.6]
    for Q in Q_list
        aQ = DDRMF.alpha_running(Q)
        @assert aQ > ALPHA_0
        L = log((Q / M_E_MEV)^2)
        eps = 1e-6
        da_dL_fd = (ALPHA_0 / (1.0 - ALPHA_0 * BETA_QED * (L + eps)) -
                    ALPHA_0 / (1.0 - ALPHA_0 * BETA_QED * (L - eps))) / (2.0 * eps)
        da_dL_exact = BETA_QED * aQ^2
        ode_err = abs(da_dL_fd - da_dL_exact)
        @assert ode_err < 1e-12
        @printf("Q = %9.1f MeV: 1/α(Q²) = %9.5f, ODE residual = %.3e\n", Q, 1.0 / aQ, ode_err)
    end

    println("\nALL_UEHLING_VACUUM_POLARIZATION_CHECKS_PASSED")
end

main()
