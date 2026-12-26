#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
punctured_celestial_peirce_holography_gb10.jl

End-to-end Julia verification suite for all four archetypes of:
  1. Punctured Celestial Sphere (CP^1 \ {z_1, ..., z_{2I}}) & Borel-Weil Divisor
  2. de Rham Cohomology, Logarithmic Monodromy & Decoupled Planar Chiral Barrier
  3. The Two Sheets, DeWitt-Peirce Split, DeWitt Metric, Potapov-Ginzburg & Kato-Bruhat
  4. Projective Holographic Nuclear Encoding & 3D Aplanarity <-> Intermediate-Axis Dominance

Composes existing repository owners without duplication and with zero ad hoc parameters:
  - MajoranaQGTDiagnostics.jl
  - krein_real_tensor_bridge.jl
  - causal_poset_operator_engine.jl (CausalPosetOperatorEngine)
  - feshbach_tripotent_unified_gb10.jl (FeshbachTripotentUnified)
  - tdrhb_so2m_majorana_dualqgt_gb10.jl
  - pr134_chiral_doublet_gb10.jl (FiveGradedBMTransfer + 132Ce NL3+TMR core)
=#

using LinearAlgebra
using Printf
using Random

if !isdefined(Main, :MajoranaQGTDiagnostics)
    include(joinpath(@__DIR__, "MajoranaQGTDiagnostics.jl"))
end
using .MajoranaQGTDiagnostics

if !isdefined(Main, :KreinSplitQuaternionFrame)
    include(joinpath(@__DIR__, "krein_real_tensor_bridge.jl"))
end
if !isdefined(Main, :CausalPosetOperatorEngine)
    include(joinpath(@__DIR__, "causal_poset_operator_engine.jl"))
end
if !isdefined(Main, :FeshbachTripotentUnified)
    include(joinpath(@__DIR__, "feshbach_tripotent_unified_gb10.jl"))
end
using .FeshbachTripotentUnified: MatrixTripotentFrame, grade0, gradeP2, gradeM2

if !isdefined(Main, :solve_static_so2m_hfb)
    include(joinpath(@__DIR__, "tdrhb_so2m_majorana_dualqgt_gb10.jl"))
end
if !isdefined(Main, :solve_pr134_chiral_spin)
    include(joinpath(@__DIR__, "pr134_chiral_doublet_gb10.jl"))
end

const HOLOGRAPHY_REPORT_PATH = joinpath(@__DIR__, "runs", "punctured_celestial_peirce_holography_report.txt")

function majorana_poly_coeffs(J::Real, cK::AbstractVector{<:Number})::Vector{ComplexF64}
    twoJ = Int(round(2 * Float64(J)))
    @assert abs(2 * Float64(J) - twoJ) < 1e-12
    @assert length(cK) == twoJ + 1
    c = ComplexF64.(cK) ./ norm(cK)
    return ComplexF64[
        (isodd(twoJ - d) ? -1.0 : 1.0) * sqrt(Float64(binomial(BigInt(twoJ), BigInt(d)))) * c[d + 1]
        for d in 0:twoJ
    ]
end

function verify_archetype1_punctured_cp1(logline, rng::AbstractRNG)
    logline("\n--- ARCHETYPE 1: Punctured CP^1 \\ {z_1,...,z_{2I}} & Borel-Weil Divisor ---")

    gam_ge64 = deg2rad(25.9)
    ge64_2p1 = ComplexF64[sin(gam_ge64) / sqrt(2.0), 0.0, cos(gam_ge64), 0.0, sin(gam_ge64) / sqrt(2.0)]
    ge64_2p2 = ComplexF64[-cos(gam_ge64) / sqrt(2.0), 0.0, sin(gam_ge64), 0.0, -cos(gam_ge64) / sqrt(2.0)]
    td_3m1 = ComplexF64[0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0] ./ sqrt(2.0)

    test_cases = Tuple{String,Float64,Vector{ComplexF64}}[]
    for J in (0.5, 1.0, 1.5, 2.0, 3.0)
        twoJ = Int(round(2 * J))
        psi = ComplexF64[randn(rng) + 1.0im * randn(rng) for _ in 1:(twoJ + 1)]
        psi ./= norm(psi)
        push!(test_cases, (@sprintf("rand_J%.1f", J), J, psi))
    end
    # Also include explicit n_south = 1 boundary test for J=2
    psi_j2_ns1 = ComplexF64[0.4 + 0.2im, -0.3 + 0.5im, 0.6 - 0.1im, -0.5 + 0.3im, 0.0 + 0.0im]
    psi_j2_ns1 ./= norm(psi_j2_ns1)
    push!(test_cases, ("J2.0_ninf1", 2.0, psi_j2_ns1))
    push!(test_cases, ("64Ge_2+_1(25.9deg)", 2.0, ge64_2p1))
    push!(test_cases, ("64Ge_2+_2(25.9deg)", 2.0, ge64_2p2))
    push!(test_cases, ("Td_3-_1(n_inf=1)", 3.0, td_3m1))

    z_probes = (0.35 + 0.45im, -1.15 + 0.62im, 0.18 - 1.35im, 1.75 + 0.25im)
    lam_scale = 1.37 * exp(0.41im)
    u0, v0 = 0.72 - 0.31im, 1.08 + 0.47im

    a_su2 = ComplexF64(0.61, 0.33)
    b_su2 = ComplexF64(-0.42, 0.58)
    n_ab = hypot(abs(a_su2), abs(b_su2))
    a_su2 /= n_ab
    b_su2 /= n_ab

    max_div_err = 0.0
    max_ant_err = 0.0
    max_hom_err = 0.0
    max_dmin_err = 0.0

    for (label, J, psi_raw) in test_cases
        twoJ = Int(round(2 * J))
        psi = ComplexF64.(psi_raw) ./ norm(psi_raw)
        a = majorana_poly_coeffs(J, psi)
        ms = majorana_stars(J, psi)
        if ms.n_south > 0
            @assert abs(a[twoJ + 1]) < 1e-12 "Expected leading a_{2J}=0 when n_south=$(ms.n_south) in $label"
        end
        lead = a[twoJ + 1 - ms.n_south]
        @assert abs(lead) > 1e-12 "Expected nonzero leading deflated coefficient for $label"

        div_err = maximum(
            abs(majorana_poly_eval(J, psi, z) - majorana_monic_divisor_eval(ms.roots, z; lead=lead))
            for z in z_probes
        )
        max_div_err = max(max_div_err, div_err)
        @assert div_err < 1e-12 "Divisor factorization mismatch on $label: $div_err"

        for r in ms.roots
            r_ant = isinf(r) ? (0.0 + 0.0im) : (abs(r) < 1e-14 ? (Inf + 0.0im) : -1.0 / conj(r))
            ant_ov = abs(dot(spin_coherent_ket(J, r_ant), psi))
            max_ant_err = max(max_ant_err, ant_ov)
            @assert ant_ov < 1e-11 "Antipodal spinor not orthogonal on $label: $ant_ov"
        end

        phom_0 = majorana_homogeneous_eval(J, psi, u0, v0)
        phom_s = majorana_homogeneous_eval(J, psi, lam_scale * u0, lam_scale * v0)
        hom_err = abs(phom_s - (lam_scale^twoJ) * phom_0)
        dehom_err = abs(majorana_homogeneous_eval(J, psi, u0, 1.0) - majorana_poly_eval(J, psi, u0))
        max_hom_err = max(max_hom_err, hom_err, dehom_err)
        @assert hom_err < 1e-12 && dehom_err < 1e-13

        D_J = wigner_D_su2(J, a_su2, b_su2)
        @assert norm(D_J' * D_J - I) < 1e-13
        ms_rot = majorana_stars(J, D_J * psi)
        dmin_err = abs(ms_rot.min_star_separation - ms.min_star_separation)
        max_dmin_err = max(max_dmin_err, dmin_err)
        @assert dmin_err < 1e-12 "SU(2) d_min invariance violated on $label: $dmin_err"

        logline(@sprintf("  %-18s: 2J=%d (N=%d, S=%d) | div_err=%.2e | hom_err=%.2e | dmin=%.4f (SU2_err=%.2e)",
                         label, twoJ, ms.n_north, ms.n_south, div_err, hom_err, ms.min_star_separation, dmin_err))
    end
    @assert max_div_err < 1e-12 && max_ant_err < 1e-11 && max_hom_err < 1e-12 && max_dmin_err < 1e-12
    return (; ge64_2p1, ge64_2p2, td_3m1, max_div_err, max_ant_err, max_hom_err, max_dmin_err)
end

function verify_archetype2_derham_monodromy(logline, a1_states)
    logline("\n--- ARCHETYPE 2: de Rham Cohomology, Log Monodromy & Decoupled Chiral Barrier ---")

    max_simple_err = 0.0
    max_parity_err = 0.0
    for (label, J, psi) in (
        ("64Ge_2+_1", 2.0, a1_states.ge64_2p1),
        ("Td_3-_1",   3.0, a1_states.td_3m1),
    )
        twoJ = Int(round(2 * J))
        ms = majorana_stars(J, psi)
        fin_roots = ComplexF64[r for r in ms.roots if !isinf(r)]
        for (idx, rm) in enumerate(fin_roots)
            other_dists = [abs(fin_roots[k] - rm) for k in eachindex(fin_roots) if k != idx]
            rad = 0.25 * min(1.0, isempty(other_dists) ? 1.0 : minimum(other_dists))
            res_log = majorana_log_residue_integral(ms.roots, rm, rad)
            res_poly = majorana_poly_residue_integral(J, psi, rm, rad)
            max_simple_err = max(max_simple_err, abs(res_log - 1.0), abs(res_poly - 1.0))
            max_parity_err = max(max_parity_err, abs(res_log - res_poly))
            @assert abs(res_log - 1.0) < 1e-11
            @assert abs(res_poly - 1.0) < 1e-10
        end

        R_all = maximum(abs.(fin_roots)) + 1.0
        res_tot = majorana_log_residue_integral(ms.roots, 0.0, R_all)
        res_poly_tot = majorana_poly_residue_integral(J, psi, 0.0, R_all)
        expected_fin = Float64(twoJ - ms.n_south)
        @assert abs(res_tot - expected_fin) < 1e-11
        @assert abs(res_poly_tot - expected_fin) < 1e-10
        # Global CP^1 residue balance: finite residues + (-deg at Inf) == 0
        @assert abs(real(res_tot) + ms.n_south - twoJ) < 1e-11

        res_out = majorana_log_residue_integral(ms.roots, 10.0 + 5.0im, 0.5)
        res_poly_out = majorana_poly_residue_integral(J, psi, 10.0 + 5.0im, 0.5)
        @assert abs(res_out) < 1e-11 && abs(res_poly_out) < 1e-11

        nz_root = fin_roots[findfirst(r -> abs(r) > 1e-6, fin_roots)]
        threw_log = false
        try
            majorana_log_residue_integral(ms.roots, 0.0, abs(nz_root))
        catch e
            threw_log = e isa AssertionError
        end
        threw_poly = false
        try
            majorana_poly_residue_integral(J, psi, 0.0, abs(nz_root))
        catch e
            threw_poly = e isa AssertionError
        end
        @assert threw_log && threw_poly
        logline(@sprintf("  %-10s residues: simple_err=%.2e | total=%.1f (n_inf=%d) | outside=%.2e | pole_guard=(%s,%s)",
                         label, max_simple_err, real(res_tot), ms.n_south, abs(res_out), string(threw_log), string(threw_poly)))
    end

    # Multiplicity k = 3 coalesced stars
    z0_coal = 0.5 + 0.3im
    z1_coal = -1.2 + 0.1im
    psi_coal = stars_to_ket(2, [z0_coal, z0_coal, z0_coal, z1_coal])
    res_coal_log = majorana_log_residue_integral([z0_coal, z0_coal, z0_coal, z1_coal], z0_coal, 0.25)
    res_coal_poly = majorana_poly_residue_integral(2, psi_coal, z0_coal, 0.25)
    @assert abs(res_coal_log - 3.0) < 1e-11 && abs(res_coal_poly - 3.0) < 1e-10
    logline(@sprintf("  Coalesced k=3 star : log_res=%.12f | poly_res=%.12f | log_vs_poly=%.2e",
                     real(res_coal_log), real(res_coal_poly), max_parity_err))

    # Decoupled Chiral Barrier (a): Bohr 2+_2(gamma) quartic root-collision sweep
    gam_sweep = [0.0, 10.0, 20.0, 25.9, 29.5, 30.0, 30.5, 40.0, 50.0, 60.0]
    eq_below = Float64[]
    eq_above = Float64[]
    bohr_real_loop = Vector{ComplexF64}[]
    for gd in gam_sweep
        g = deg2rad(gd)
        c0 = sin(g)
        c2 = -cos(g) / sqrt(2.0)
        disc = 6.0 * c0^2 - 4.0 * c2^2
        psi_g = ComplexF64[c2, 0.0, c0, 0.0, c2]
        push!(bohr_real_loop, psi_g)
        ms_g = majorana_stars(2, psi_g)
        if gd < 30.0
            @assert disc < 0.0 && abs(ms_g.equatorial_fraction - 1.0) < 1e-12
            push!(eq_below, ms_g.equatorial_fraction)
        elseif gd == 30.0
            @assert abs(disc) < 1e-14
        else
            @assert disc > 0.0 && abs(ms_g.equatorial_fraction) < 1e-12
            push!(eq_above, ms_g.equatorial_fraction)
        end
    end
    # Single-state real ray loop carries trivial 0 (mod 2pi) geometric phase
    real_cycle = vcat(bohr_real_loop, reverse(bohr_real_loop[2:end-1]))
    hol_real = chiral_berry_holonomy(real_cycle)
    @assert abs(hol_real.gamma_berry) < 1e-12 && hol_real.z2_sign == 1
    logline(@sprintf("  Bohr 2+_2(gamma)   : eq_frac(<30°)=%.2f -> disc(30°)=0 -> eq_frac(>30°)=%.2f | real_ray_hol=%.2e",
                     eq_below[end], eq_above[1], hol_real.gamma_berry))

    # Decoupled Chiral Barrier (b): 2-band planar-barrier diabolical Berry holonomy = pi (mod 2pi)
    berry = chiral_berry_holonomy(n_theta=128, radius=1.0, mass_reg=1e-4, n_grid=25, n_rad=32, n_ang=64)
    @assert abs(berry.gamma_berry - pi) < 1e-12
    @assert berry.z2_sign == -1
    @assert abs(berry.plaquette_berry_integral - pi) < 1e-12
    @assert abs(berry.qgt_omega_integral - berry.qgt_omega_analytic) < 1e-6
    @assert berry.max_robertson_schrodinger_excess < 1e-12

    # Independent equatorial single-star Dirac-monopole loop: A_mono(theta) = -0.5 * (1 - cos(theta))
    a_mono(theta) = -0.5 * (1.0 - cos(theta))
    flux_eq = 2.0 * pi * a_mono(0.5 * pi)
    @assert abs(flux_eq + pi) < 1e-14
    @assert abs(exp(1.0im * flux_eq) + 1.0) < 1e-14
    # Numerical discrete Pancharatnam loop on single equatorial spin-1/2 star z(phi) = e^{i phi}
    n_eq_pts = 128
    eq_kets = [spin_coherent_ket(0.5, exp(1.0im * 2.0 * pi * (k - 1) / n_eq_pts)) for k in 1:n_eq_pts]
    hol_mono = chiral_berry_holonomy(eq_kets)
    @assert abs(hol_mono.gamma_berry - pi) < 1e-12 && hol_mono.z2_sign == -1

    logline(@sprintf("  Diabolical & Mono  : gamma_Berry=%.12f (plaq=%.12f, RS_excess=%.2e) | Dirac_eq_flux=%.6f (exp=-1)",
                     berry.gamma_berry, berry.plaquette_berry_integral, berry.max_robertson_schrodinger_excess, flux_eq))
    return (; max_simple_err, max_parity_err, berry, flux_eq)
end

function verify_archetype3_dewitt_peirce_sheets(logline)
    logline("\n--- ARCHETYPE 3: Two Sheets, DeWitt-Peirce Split, DeWitt Metric, PG & Kato-Bruhat ---")

    # 1. Live 64Ge SO(2M) HFB Nambu Hamiltonian + explicit MatrixTripotentFrame (1:M vs (M+1):2M)
    m_hfb = build_hfb_valence_model("64Ge", 16, 8)
    st_hfb = solve_static_so2m_hfb(m_hfb)
    M = m_hfb.M
    I_M = Matrix{ComplexF64}(I, M, M)
    # Apply the exact Bogoliubov-symmetry-preserving boost from tdrhb_so2m_majorana_dualqgt_gb10.jl
    # so the generalized density R_cur carries live macroscopic pairing (|Delta_0| ~ 1.728 MeV)
    Q20_c = ComplexF64.(m_hfb.Q20)
    Q22_c = ComplexF64.(m_hfb.Q22)
    k_11 = 0.55 .* Q20_c .+ 0.45 .* Q22_c
    k_12 = (0.22 * 1.0im) .* st_hfb.P_c
    K_kick = 0.5 .* ([k_11 k_12; -conj.(k_12) -conj.(k_11)] .+ [k_11 k_12; -conj.(k_12) -conj.(k_11)]')
    U_kick = exp(-1.0im .* K_kick)
    R_cur = 0.5 .* (U_kick * st_hfb.R0 * U_kick' .+ (U_kick * st_hfb.R0 * U_kick')')
    @assert norm(R_cur * R_cur - R_cur) < 1e-12

    rho0 = R_cur[1:M, 1:M]
    kap0 = R_cur[1:M, (M + 1):(2 * M)]
    q20_0 = real(tr(Q20_c * rho0))
    q22_0 = real(tr(Q22_c * rho0))
    p_0 = tr(st_hfb.P_c' * kap0)
    h_mf = ComplexF64.(m_hfb.h0) .- st_hfb.lam .* I_M .+ (m_hfb.chi2 * q20_0) .* Q20_c .+ (m_hfb.chi2 * q22_0) .* Q22_c
    Delta = (-0.5 * m_hfb.G_pair * p_0) .* st_hfb.P_c
    H_hfb = [h_mf Delta; -conj.(Delta) -conj.(h_mf)]
    H_hfb = 0.5 .* (H_hfb .+ H_hfb')

    Z_M = zeros(Float64, M, M)
    I_Mf = Matrix{Float64}(I, M, M)
    Pp = [I_Mf Z_M; Z_M Z_M]
    Pm = [Z_M Z_M; Z_M I_Mf]
    P0 = zeros(Float64, 2 * M, 2 * M)
    J_tri = Pp - Pm
    F_nambu = MatrixTripotentFrame(M, 0, M, Pp, Pm, P0, J_tri)
    @assert norm(F_nambu.J^3 - F_nambu.J) < 1e-14

    H_body = grade0(F_nambu, H_hfb)
    H_p2 = gradeP2(F_nambu, H_hfb)
    H_m2 = gradeM2(F_nambu, H_hfb)
    H_cross = H_p2 + H_m2

    body_leak = norm(H_body[1:M, (M + 1):(2 * M)]) + norm(H_body[(M + 1):(2 * M), 1:M])
    cross_body_leak = norm(H_cross[1:M, 1:M]) + norm(H_cross[(M + 1):(2 * M), (M + 1):(2 * M)])
    body_match_err = norm(H_body[1:M, 1:M] - h_mf) + norm(H_body[(M + 1):(2 * M), (M + 1):(2 * M)] + conj.(h_mf))
    cross_match_err = norm(H_cross[1:M, (M + 1):(2 * M)] - Delta) + norm(H_cross[(M + 1):(2 * M), 1:M] + conj.(Delta))
    soul_nilp_err = norm(H_p2 * H_p2) + norm(H_m2 * H_m2)
    recon_err = norm(H_hfb - (H_body + H_cross))

    @assert norm(Delta) > 1.0
    @assert body_leak < 1e-14 && cross_body_leak < 1e-14
    @assert body_match_err < 1e-14 && cross_match_err < 1e-14
    @assert soul_nilp_err < 1e-14 && recon_err < 1e-14
    logline(@sprintf("  64Ge HFB Peirce (M=%d): ||Delta||=%.3f | body_leak=%.2e | cross_match=%.2e | soul_sq=%.2e",
                     M, norm(Delta), body_leak, cross_match_err, soul_nilp_err))

    # 2. KreinSplitQuaternionFrame via to_doubled_real
    kf = build_krein_frame(M, M)
    H_R = to_doubled_real(H_hfb)
    rt_err = norm(from_doubled_real(H_R) - H_hfb)
    sym_R_err = norm(H_R - H_R')
    j_comm_err = norm(kf.J * H_R - H_R * kf.J)
    @assert rt_err < 1e-14 && sym_R_err < 1e-14 && j_comm_err < 1e-14
    logline(@sprintf("  KreinSplitQuaternion : J^2=-I, K^2=+I | doubled_real sym_err=%.2e | [J,H_R]=%.2e | rt=%.2e",
                     sym_R_err, j_comm_err, rt_err))

    # 3. Exact 2x2 Iwasawa KAN DeWitt positive-cone metric identity
    phi, chi, zeta = 0.43, -0.61, 0.37 - 0.52im
    dphi, dchi, dzeta = 0.29, -0.17, 0.41 + 0.23im
    kanA(p, c) = Diagonal(ComplexF64[exp(0.5 * (p + c)), exp(0.5 * (p - c))])
    kanN(z) = ComplexF64[1.0 z; 0.0 1.0]
    kanV(p, c, z) = kanN(z)' * (kanA(p, c) * kanA(p, c)) * kanN(z)

    V0 = kanV(phi, chi, zeta)
    detV_err = abs(det(V0) - exp(2.0 * phi))
    AN0 = Matrix(kanA(phi, chi)) * kanN(zeta)
    dV = (kanV(phi + 1e-6 * dphi, chi + 1e-6 * dchi, zeta + 1e-6 * dzeta) .-
          kanV(phi - 1e-6 * dphi, chi - 1e-6 * dchi, zeta - 1e-6 * dzeta)) ./ 2e-6
    Y_fd = AN0 * (V0 \ dV) * inv(AN0)
    Y_exact = ComplexF64[
        dphi + dchi              exp(chi) * dzeta;
        exp(chi) * conj(dzeta)   dphi - dchi
    ]
    y_fd_err = norm(Y_fd - Y_exact)
    dw_lhs = tr(Y_exact)^2 - tr(Y_exact * Y_exact)
    dw_rhs = 2.0 * (dphi^2 - (dchi^2 + exp(2.0 * chi) * abs2(dzeta)))
    dw_err = abs(dw_lhs - dw_rhs)
    @assert detV_err < 1e-14 && y_fd_err < 1e-9 && dw_err < 1e-14
    logline(@sprintf("  Iwasawa KAN DeWitt   : det(V)-e^{2φ}=%.2e | Y_pullback_err=%.2e | DeWitt_H3_err=%.2e",
                     detV_err, y_fd_err, dw_err))

    # 4. Potapov-Ginzburg compactification on Nambu Krein space
    Z_P = 2.0 .* ComplexF64.(Pp) .- Matrix{ComplexF64}(I, 2 * M, 2 * M)
    X_boost = [zeros(ComplexF64, M, M) st_hfb.P_c; st_hfb.P_c' zeros(ComplexF64, M, M)]
    max_pg_unit_err = 0.0
    max_pg_invol_err = 0.0
    for phi_b in (0.4, 1.1, 1.8)
        g_b = exp(phi_b .* X_boost)
        @assert norm(g_b' * Z_P * g_b - Z_P) < 1e-13
        @assert abs(opnorm(g_b, 2) - exp(phi_b)) < 1e-13
        U_b = CausalPosetOperatorEngine.potapov_ginzburg(ComplexF64.(Pp), g_b)
        unit_err = norm(U_b' * U_b - I) + maximum(abs.(svdvals(U_b) .- 1.0))
        invol_err = norm(CausalPosetOperatorEngine.potapov_ginzburg(ComplexF64.(Pp), U_b) - g_b)
        max_pg_unit_err = max(max_pg_unit_err, unit_err)
        max_pg_invol_err = max(max_pg_invol_err, invol_err)
    end
    g_contr = exp(0.8 .* X_boost) * Diagonal(vcat(fill(0.82, M), fill(1.22, M)))
    min_zp_gap = minimum(eigvals(Hermitian(Z_P - g_contr' * Z_P * g_contr)))
    U_contr = CausalPosetOperatorEngine.potapov_ginzburg(ComplexF64.(Pp), g_contr)
    u_contr_norm = opnorm(U_contr, 2)
    @assert max_pg_unit_err < 1e-13 && max_pg_invol_err < 1e-12
    @assert min_zp_gap > 0.0 && u_contr_norm < 1.0
    logline(@sprintf("  Potapov-Ginzburg     : Krein boost ||U'U-I||=%.2e | invol=%.2e | strict Z_P-contr ||U||_2=%.4f (<1)",
                     max_pg_unit_err, max_pg_invol_err, u_contr_norm))

    # 5. Kato-Bruhat Fermi-surface sheet touching (0 <= theta < pi; kato_longo_cutting on generic (0, pi), endpoints directly)
    G_rot = [Z_M -I_Mf; I_Mf Z_M]
    P_rot(theta) = let R = exp((0.5 * theta) .* G_rot); R * Pp * R' end
    P_zero = P_rot(0.0)
    B_0 = P_zero + P_zero - Matrix{Float64}(I, 2 * M, 2 * M)
    Ups_0 = B_0 * B_0
    @assert norm(Ups_0 - I) < 1e-14
    lam_min_near_pi = 1.0
    max_kato_err = 0.0
    for theta in (0.1, 0.4, 1.2, 2.4, pi - 1e-2, pi - 1e-4)
        kres = CausalPosetOperatorEngine.kato_longo_cutting(P_zero, P_rot(theta))
        lam_min = minimum(eigvals(Hermitian(kres.Upsilon)))
        lam_exact = cos(0.5 * theta)^2
        lam_min_near_pi = lam_min
        pi_scale = max(1.0, norm(kres.Pi_L)^2)
        rel_idem = kres.idem_err / pi_scale
        rel_delta = kres.longo_delta_err / max(1.0, norm(kres.Pi_L))
        k_err = max(kres.db_anticomm_err, kres.pythag_err, rel_idem, rel_delta, abs(lam_min - lam_exact))
        max_kato_err = max(max_kato_err, k_err)
        @assert kres.db_anticomm_err < 1e-12 && kres.pythag_err < 1e-12
        @assert rel_idem < 1e-10 && rel_delta < 1e-6
        if theta < 3.0
            @assert kres.idem_err < 1e-12 && kres.longo_delta_err < 1e-12
        end
        @assert abs(lam_min - lam_exact) < 1e-13
    end
    B_pi = P_zero + P_rot(pi) - Matrix{Float64}(I, 2 * M, 2 * M)
    Ups_pi = B_pi * B_pi
    @assert norm(Ups_pi) < 1e-14
    logline(@sprintf("  Kato-Bruhat Horizon  : lam_min(Ups(pi-1e-4))=%.3e | max_kato_err=%.2e | ||Ups(pi)||=%.2e (==0)",
                     lam_min_near_pi, max_kato_err, norm(Ups_pi)))
    return (; body_leak, dw_err, max_pg_unit_err, ups_pi_norm=norm(Ups_pi))
end

function verify_archetype4_holographic_aplanarity(logline, rng::AbstractRNG)
    logline("\n--- ARCHETYPE 4: Projective Nuclear Encoding & 3D Aplanarity <-> Chiral Axis ---")

    # 1. Exact Platonic & planar benchmarks + Gram equivalence
    psi_tet = ComplexF64[-1.0, 0.0, sqrt(2.0), 0.0, 1.0] ./ 2.0
    psi_oct = ComplexF64[0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0] ./ sqrt(2.0)
    psi_ax  = ComplexF64[0.0, 0.0, 1.0, 0.0, 0.0]
    psi_sq  = ComplexF64[1.0, 0.0, 0.0, 0.0, 1.0] ./ sqrt(2.0)

    ms_tet = majorana_stars(2, psi_tet); ap_tet = majorana_aplanarity(ms_tet.stars_S2)
    gram_tet = majorana_gram_aplanarity(ms_tet.stars_S2)
    @assert abs(64.0 * ap_tet.chi_Maj - 128.0 / 9.0) < 1e-12
    @assert abs(64.0 * ap_tet.chi_Maj - gram_tet) < 1e-13

    ms_oct = majorana_stars(3, psi_oct); ap_oct = majorana_aplanarity(ms_oct.stars_S2)
    gram_oct = majorana_gram_aplanarity(ms_oct.stars_S2)
    @assert abs(216.0 * ap_oct.chi_Maj - 48.0) < 1e-12
    @assert abs(216.0 * ap_oct.chi_Maj - gram_oct) < 1e-13

    ap_ax = majorana_aplanarity(2, psi_ax); gram_ax = majorana_gram_aplanarity(majorana_stars(2, psi_ax).stars_S2)
    ap_sq = majorana_aplanarity(2, psi_sq); gram_sq = majorana_gram_aplanarity(majorana_stars(2, psi_sq).stars_S2)
    @assert ap_ax.chi_Maj < 1e-26 && ap_ax.is_planar && gram_ax < 1e-13
    @assert ap_sq.chi_Maj < 1e-26 && ap_sq.is_planar && gram_sq < 1e-13

    # SO(3) & S_M permutation invariance on a generic 3D spin-3 chiral state
    psi_ch3 = ComplexF64[0.4, 0.3im, -0.5, 0.2 + 0.3im, 0.4 - 0.1im, -0.2im, 0.45]
    psi_ch3 ./= norm(psi_ch3)
    D3 = wigner_D_su2(3, ComplexF64(0.55, 0.31), ComplexF64(-0.44, 0.64))
    ms_ch3 = majorana_stars(3, psi_ch3)
    ap_ch3 = majorana_aplanarity(ms_ch3.stars_S2)
    gram_ch3 = majorana_gram_aplanarity(ms_ch3.stars_S2)
    ap_ch3_rot = majorana_aplanarity(3, D3 * psi_ch3)
    ap_ch3_perm = majorana_aplanarity(ms_ch3.stars_S2[randperm(rng, 6)])
    @assert abs(ap_ch3_rot.chi_Maj - ap_ch3.chi_Maj) < 1e-12
    @assert abs(ap_ch3_perm.chi_Maj - ap_ch3.chi_Maj) < 1e-14
    @assert abs(216.0 * ap_ch3.chi_Maj - gram_ch3) < 1e-13

    logline(@sprintf("  Platonic & Invariants: tet=%.4f (128/9), oct=%.4f (48), planar=(%.1e,%.1e), SO3_err=%.2e",
                     gram_tet, gram_oct, ap_ax.chi_Maj, ap_sq.chi_Maj, abs(ap_ch3_rot.chi_Maj - ap_ch3.chi_Maj)))

    # 2. Live microscopic 134Pr chiral rotor (132Ce NL3+TMR core + FiveGradedBMTransfer, zero ad hoc params)
    p = derive_microscopic_pr134_params()
    @assert p.J_hydro[1] > max(p.J_hydro[2], p.J_hydro[3]) "Expected intermediate Axis 1 inertia dominance"
    logline(@sprintf("  132Ce NL3+TMR Core   : E=%.3f MeV, beta=%.4f, gamma=%.2f deg (kappa=%.4f MeV, J1=%.3f > J3=%.3f > J2=%.3f)",
                     p.sol_core.E_tot, p.beta_micro, p.gamma_micro, p.kappa_micro,
                     p.J_hydro[1], p.J_hydro[3], p.J_hydro[2]))

    for I_tot in 13:15
        sol = solve_pr134_chiral_spin(I_tot, p)
        ψ_mat = reshape(sol.vecs_full[:, 1], sol.NV, sol.Iop.N)
        norms = [norm(ψ_mat[iv, :]) for iv in 1:sol.NV]
        iv_dom = argmax(norms)
        cK = ComplexF64.(ψ_mat[iv_dom, :] ./ max(norms[iv_dom], 1e-12))

        ms = majorana_stars(Float64(I_tot), cK)
        ap = majorana_aplanarity(ms.stars_S2)
        gram = majorana_gram_aplanarity(ms.stars_S2)
        ax = sol.axes[1]

        # Intermediate-axis dominance: rotor R along Axis 1 (orthogonal to jp along 2, jn along 3)
        # for all I in 13:15, and total I_1^2 dominates I_2^2, I_3^2 at chiral minimum I = 15+ -> chi_Maj > 0
        @assert argmax(sol.R_sq) == 1 && argmax(sol.jp_sq) == 2 && argmax(sol.jn_sq) == 3 "Expected 3D chiral triad with R along intermediate Axis 1 at I=$I_tot"
        if I_tot >= 15
            @assert ax.I1 > ax.I2 && ax.I1 > ax.I3 "Expected total I1^2 intermediate-axis dominance at I=$I_tot: $ax"
        end
        @assert ap.chi_Maj > 0.1 && !ap.is_planar "Expected non-planar chi_Maj > 0 at I=$I_tot"
        @assert abs(((2 * I_tot)^3) * ap.chi_Maj - gram) < 1e-11
        logline(@sprintf("  134Pr I=%2d+ (dom)    : R1^2=%.1f (jp2^2=%.1f, jn3^2=%.1f) <I^2>=(%5.1f,%5.1f,%5.1f) | chi_Maj=%.6f | gram_err=%.2e",
                         I_tot, sol.R_sq[1], sol.jp_sq[2], sol.jn_sq[3], ax.I1, ax.I2, ax.I3, ap.chi_Maj, abs(((2 * I_tot)^3) * ap.chi_Maj - gram)))
    end

    # Planar reference limits (gamma = 0 deg & gamma = 60 deg Bohr 2+_1) -> chi_Maj == 0
    for (lbl, gdeg) in (("Bohr_2+_1(gamma=0deg)", 0.0), ("Bohr_2+_1(gamma=60deg)", 60.0))
        g = deg2rad(gdeg)
        psi_pl = ComplexF64[sin(g) / sqrt(2.0), 0.0, cos(g), 0.0, sin(g) / sqrt(2.0)]
        ap_pl = majorana_aplanarity(2, psi_pl)
        @assert ap_pl.chi_Maj < 1e-26 && ap_pl.is_planar
        logline(@sprintf("  %-22s: chi_Maj=%.2e (is_planar=%s)", lbl, ap_pl.chi_Maj, string(ap_pl.is_planar)))
    end
end

function run_punctured_celestial_peirce_holography()
    t0 = time()
    rng = MersenneTwister(20261219)
    lines = String[]
    logline(s::String) = (println(s); flush(stdout); push!(lines, s))

    logline("==================================================================================")
    logline("Punctured Celestial Spheres, de Rham Log Monodromy, DeWitt-Peirce Split & Holography")
    logline("==================================================================================")

    a1 = verify_archetype1_punctured_cp1(logline, rng)
    verify_archetype2_derham_monodromy(logline, a1)
    verify_archetype3_dewitt_peirce_sheets(logline)
    verify_archetype4_holographic_aplanarity(logline, rng)

    elapsed = time() - t0
    logline(@sprintf("\nRuntime: %.2f s", elapsed))
    logline("ALL_PUNCTURED_CELESTIAL_PEIRCE_HOLOGRAPHY_CHECKS_PASSED")
    mkpath(dirname(HOLOGRAPHY_REPORT_PATH))
    write(HOLOGRAPHY_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", HOLOGRAPHY_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_punctured_celestial_peirce_holography()
end
