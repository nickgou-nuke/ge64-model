#!/usr/bin/env julia
#=
Isotopic Sn-Chain (100Sn -> 110Sn -> 120Sn -> 132Sn) Cutoff-Free Separable NL3 RHB
===================================================================================

Reuses the spherical, no-sea, phenomenological NL3 + UV-finite finite-range Gaussian
S=0, T=1 pairing solver (`radial_rhb_pb208_separable_gb10.jl`, G_sep = 380.0 MeV*fm^3,
a_pair = 0.70 fm, ZERO energy cutoff, N_ho = 14, 15 kappa channels -> 840x840 Nambu
carrier) across the doubly-magic-to-doubly-magic tin isotopic chain N = 50 -> 82.
=#

using CUDA
using LinearAlgebra
using Printf

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "radial_rhb_pb208_separable_gb10.jl"))

const SN_CHAIN_REPORT_PATH = joinpath(@__DIR__, "runs", "radial_rhb_sn_chain_separable_report.txt")

function main_sn_chain()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    t_all = time()
    logline("=== Isotopic Sn-Chain (100,110,120,132Sn) Cutoff-Free Separable NL3 RHB on GB10 ===")
    logline("GPU: $(CUDA.name(CUDA.device()))")
    logline(@sprintf("Scope: Spherical, no-sea, phenomenological NL3 + nonlocal Gaussian pairing (G_sep=%.1f MeV*fm^3, a=%.2f fm, ZERO E_cut, N_ho=14).", G_SEP, A_PAIR))

    # Warm up Ozaki-II CRT on 840x840 packed Nambu carrier
    W1 = CUDA.randn(Float64, 840, 840)
    W2 = similar(W1)
    Ozaki2CRT.crt_dgemm!(W2, W1, W1; num_moduli=16)
    CUDA.synchronize()

    isotopes = [(50, 50, "100Sn"), (50, 60, "110Sn"), (50, 70, "120Sn"), (50, 82, "132Sn")]
    results = NamedTuple[]

    logline("\n--- Sn Isotopic Chain (Z=50, N=50..82, N_ho=14, 15 kappa channels) ---")
    logline(@sprintf("  %-6s | %4s | %9s | %11s | %7s | %6s | %7s | %7s | %7s | %8s | %8s",
                     "Isot", "Iter", "MaxRes", "E_tot(MeV)", "E/A", "r_ch", "r_skin", "Δ_p", "Δ_n", "E_pair", "lam_n"))
    for (Z, N, lbl) in isotopes
        t0 = time()
        r = run_heavy_separable_rhb(Z, N; N_ho=14, max_scf=280, mix=0.28, tol=5e-7)
        _ = time() - t0
        push!(results, r)
        logline(@sprintf("  %-6s | %4d | %9.2e | %11.4f | %7.4f | %6.4f | %+7.4f | %7.4f | %7.4f | %8.3f | %8.3f",
                         lbl, r.scf_iters, r.max_res, r.E_tot, r.E_per_A,
                         r.r_ch, r.r_skin, r.gap_p, r.gap_n, r.E_pair, r.lam_n))
        @assert r.converged "$lbl did not converge (res=$(r.max_res))"
        @assert abs(r.n_occ_p - Z) < 1e-8 && abs(r.n_occ_n - N) < 1e-8
        @assert r.gap_p < 1e-4 "$lbl broke Z=50 magic closure: Δ_p=$(r.gap_p)"
    end

    r100, r110, r120, r132 = results
    @assert r100.gap_n < 1e-4 "100Sn N=50 doubly-magic closure failed: Δ_n=$(r100.gap_n)"
    @assert r132.gap_n < 1e-4 "132Sn N=82 doubly-magic closure failed: Δ_n=$(r132.gap_n)"
    @assert r110.gap_n > 0.8 "110Sn neutron pairing too small: Δ_n=$(r110.gap_n)"
    @assert 1.1 < r120.gap_n < 1.6 "120Sn neutron gap outside [1.1, 1.6] MeV: Δ_n=$(r120.gap_n)"
    @assert r100.r_skin < 0.0 < r110.r_skin < r120.r_skin < r132.r_skin "Non-monotone Sn skin growth"
    @assert r132.r_skin > 0.22 "132Sn neutron skin $(r132.r_skin) <= 0.22 fm"

    # Explicit Dirac-conjugation, Krein, and 840x840 packed Nambu Cayley + Ozaki-II CRT audits on 132Sn
    audit_132 = audit_dirac_conjugation_and_krein(r132)
    geo_132 = verify_pb208_cayley_and_ozaki(r132)

    logline(@sprintf("\n--- Monotone Skin & Superfluid Dome Audit (100Sn -> 132Sn) ---"))
    logline(@sprintf("  Neutron skin growth: %.4f (100Sn) -> +%.4f (110Sn) -> +%.4f (120Sn) -> +%.4f fm (132Sn)",
                     r100.r_skin, r110.r_skin, r120.r_skin, r132.r_skin))
    logline(@sprintf("  Neutron pairing dome: %.4f (N=50) -> %.4f (N=60) -> %.4f (N=70) -> %.4f MeV (N=82)",
                     r100.gap_n, r110.gap_n, r120.gap_n, r132.gap_n))
    logline(@sprintf("  132Sn Dirac & Krein Audits: ||H_D-H_D'||=%.2e | ||γ0 H_D γ0-(H_d-H_o)||=%.2e | ||C_pos'*C_sea||=%.2e | DiracGap=%.2f MeV | ∫ρ_s/A=%.5f",
                     audit_132.max_herm_err, audit_132.max_gamma0_flip_err, audit_132.max_pos_sea_ortho,
                     audit_132.min_dirac_gap, audit_132.scalar_ratio))
    logline(@sprintf("  132Sn Nambu Cayley + GB10 CRT (dim=%d): ||R^2-R||=%.2e | ||C'C-I||=%.2e | ||R'^2-R'||=%.2e | sym_leak=(%.1e, %.1e) | CRT err=(%.2e, %.2e)",
                     geo_132.dim_tot, geo_132.R_idem, geo_132.cayley_unitary_err, geo_132.R_prime_idem,
                     geo_132.sym_leak_C, geo_132.sym_leak_R, geo_132.crt_r2_err, geo_132.crt_conj_err))

    @assert audit_132.max_herm_err < 1e-13
    @assert audit_132.max_gamma0_flip_err < 1e-13
    @assert audit_132.max_pos_sea_ortho < 1e-13
    @assert 0.0 < audit_132.scalar_ratio < 1.0
    @assert geo_132.dim_tot == 840
    @assert geo_132.R_idem < 1e-12 && geo_132.R_prime_idem < 1e-12 && geo_132.cayley_unitary_err < 1e-12
    @assert geo_132.sym_leak_C == 0.0 && geo_132.sym_leak_R == 0.0
    @assert max(geo_132.crt_r2_err, geo_132.crt_conj_err) < 1e-13

    logline(@sprintf("Total runtime: %.2f s", time() - t_all))
    logline("ALL_SN_CHAIN_SEPARABLE_RHB_CHECKS_PASSED")
    mkpath(dirname(SN_CHAIN_REPORT_PATH))
    write(SN_CHAIN_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", SN_CHAIN_REPORT_PATH)
end

main_sn_chain()
