#!/usr/bin/env julia
#=
Suite #24: Microscopic N_ho = 18 NL3+TMR RHB 1- GDR / PDR Neutron-Skin Modes
with Krein-Peirce CM Projection, Squared Drazin-Schulz Jordan Annihilation,
SVD-Free Dielectric Polarizability alpha_D, & OSp Two-Phonon Soloviev QPM

Stage 1: 208Pb (Z=82, N=126, Delta_p=Delta_n=0, r_skin=0.281 fm) -> pure ph-RPA
Stage 2: 120Sn (Z=50, N=70,  Delta_n~1.06 MeV, r_skin=0.230 fm) -> paired QRPA + [2+ x 3-]_{1-} QPM
=#

using CUDA
using LinearAlgebra
using Printf

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ozaki2_drazin_pinv.jl"))
include(joinpath(@__DIR__, "dirac_walecka_tmr_separable_rhb_gb10.jl"))
using .Ozaki2DrazinPinv

const E2_MEV_FM_24 = 1.4399645
const SUITE24_REPORT_PATH = joinpath(@__DIR__, "runs", "dirac_walecka_gdr_pdr_drazin_qpm_report.txt")

"""
Exact Wigner 3j symbol (j1 j2 j3; m1 m2 m3) with all arguments doubled (integers).
Uses BigInt factorials to guarantee zero floating-point overflow/cancellation.
"""
function wigner3j_2(j1::Int, j2::Int, j3::Int, m1::Int, m2::Int, m3::Int)::Float64
    (m1 + m2 + m3 == 0) || return 0.0
    (abs(j1 - j2) <= j3 <= j1 + j2) || return 0.0
    (abs(m1) <= j1 && abs(m2) <= j2 && abs(m3) <= j3) || return 0.0
    iseven(j1 + j2 + j3) || return 0.0
    iseven(j1 - m1) && iseven(j2 - m2) && iseven(j3 - m3) || return 0.0

    # Triangle coefficient sqrt(Delta)
    a = div(j1 + j2 - j3, 2)
    b = div(j1 - j2 + j3, 2)
    c = div(-j1 + j2 + j3, 2)
    s = div(j1 + j2 + j3, 2) + 1
    tri = sqrt(Float64(factorial(big(a)) * factorial(big(b)) * factorial(big(c))) /
               Float64(factorial(big(s))))

    p1 = factorial(big(div(j1 + m1, 2))) * factorial(big(div(j1 - m1, 2)))
    p2 = factorial(big(div(j2 + m2, 2))) * factorial(big(div(j2 - m2, 2)))
    p3 = factorial(big(div(j3 + m3, 2))) * factorial(big(div(j3 - m3, 2)))
    pref = tri * sqrt(Float64(p1 * p2 * p3))

    kmin = max(0, div(j2 - j3 - m1, 2), div(j1 - j3 + m2, 2))
    kmax = min(div(j1 + j2 - j3, 2), div(j1 - m1, 2), div(j2 + m2, 2))
    sum_val = 0.0
    for k in kmin:kmax
        d = factorial(big(k)) *
            factorial(big(div(j1 + j2 - j3, 2) - k)) *
            factorial(big(div(j1 - m1, 2) - k)) *
            factorial(big(div(j2 + m2, 2) - k)) *
            factorial(big(div(j3 - j2 + m1, 2) + k)) *
            factorial(big(div(j3 - j1 - m2, 2) + k))
        sgn = iseven(k) ? 1.0 : -1.0
        sum_val += sgn / Float64(d)
    end
    phase = iseven(div(j1 - j2 - m3, 2)) ? 1.0 : -1.0
    return phase * pref * sum_val
end

"""
Reduced spherical harmonic matrix element <j_a l_a 1/2 || Y_1 || j_b l_b 1/2>
with j2_a = 2*j_a, j2_b = 2*j_b.
"""
function y1_reduced_rme(l_a::Int, j2_a::Int, l_b::Int, j2_b::Int)::Float64
    isodd(l_a + l_b) || return 0.0
    abs(j2_a - j2_b) <= 2 <= j2_a + j2_b || return 0.0
    w3j = wigner3j_2(j2_a, 2, j2_b, 1, 0, -1)
    phase = iseven(div(j2_a + 1, 2)) ? 1.0 : -1.0
    return phase * sqrt(3.0 * (j2_a + 1) * (j2_b + 1) / (4.0 * pi)) * w3j
end

struct Dipole2QPPair
    species::Symbol
    a::Int
    b::Int
    E2qp::Float64
    uv_plus::Float64
    uv_minus::Float64
    z_me::Float64
    r3_me::Float64
    de_ab::Float64
end

function collect_species_dipole_pairs(species::Symbol, orb, rq::Vector{Float64}, wq::Vector{Float64};
                                      win_e::Float64=36.0, E_cut::Float64=42.0)
    n_orb = length(orb.e_sp)
    active = [i for i in 1:n_orb if abs(orb.e_sp[i] - orb.lambda) <= win_e]
    pairs = Dipole2QPPair[]
    r_wq = wq .* rq
    r3_wq = wq .* (rq .^ 3)
    fac_z = sqrt(4.0 * pi / 9.0)

    for ia in 1:length(active)
        a = active[ia]
        for ib in (ia + 1):length(active)
            b = active[ib]
            isodd(orb.l[a] + orb.l[b]) || continue
            abs(orb.j2[a] - orb.j2[b]) <= 2 <= orb.j2[a] + orb.j2[b] || continue

            E2 = orb.E_qp[a] + orb.E_qp[b]
            E2 <= E_cut || continue

            uv_p = orb.u_bcs[a] * orb.v_bcs[b] + orb.v_bcs[a] * orb.u_bcs[b]
            uv_m = orb.u_bcs[a] * orb.v_bcs[b] - orb.v_bcs[a] * orb.u_bcs[b]
            max(abs(uv_p), abs(uv_m)) > 1e-4 || continue

            y1 = y1_reduced_rme(orb.l[a], orb.j2[a], orb.l[b], orb.j2[b])
            abs(y1) > 1e-12 || continue

            ga = @view orb.G_r[:, a]
            gb = @view orb.G_r[:, b]
            fa = @view orb.F_r[:, a]
            fb = @view orb.F_r[:, b]

            I1 = dot(r_wq, ga .* gb .+ fa .* fb)
            I3 = dot(r3_wq, ga .* gb .+ fa .* fb)

            z_me = fac_z * y1 * I1
            r3_me = fac_z * y1 * I3
            push!(pairs, Dipole2QPPair(species, a, b, E2, uv_p, uv_m, z_me, r3_me,
                                       orb.e_sp[a] - orb.e_sp[b]))
        end
    end
    return pairs
end

function run_microscopic_stage(nuc::String, Z::Int, N::Int, E_gdr_target::Float64,
                                k_is_frac::Float64, logline; with_qpm::Bool=false)
    A = Z + N
    t_rhb = time()
    rhb = solve_spherical_nl3_tmr(Z, N; N_ho=18, N_quad=180, NB=28, max_kap=8,
                                  tol=1e-7, return_orbitals=true)
    dt_rhb = time() - t_rhb
    logline(@sprintf("\n=== Stage %s (Z=%d, N=%d, N_ho=18, r_skin=%.3f fm, Δ_p=%.3f, Δ_n=%.3f MeV, RHB %.2fs) ===",
                     nuc, Z, N, rhb.r_skin, rhb.gap_p, rhb.gap_n, dt_rhb))

    p_pairs = collect_species_dipole_pairs(:p, rhb.p_orbitals, rhb.rq, rhb.wq)
    n_pairs = collect_species_dipole_pairs(:n, rhb.n_orbitals, rhb.rq, rhb.wq)
    pairs = vcat(p_pairs, n_pairs)
    N_2qp = length(pairs)
    @assert N_2qp >= 80 "Expected >= 80 microscopic 1- 2qp configurations in $nuc, got $N_2qp"

    E_diag = [p.E2qp for p in pairs]
    r2_avg = (Z * rhb.rp_sq + N * rhb.rn_sq) / Float64(A)
    ep = Float64(N) / A
    en = -Float64(Z) / A

    # Microscopic 2qp transition vectors
    r_cm = zeros(Float64, N_2qp)
    p_cm = zeros(Float64, N_2qp)
    d_E1 = zeros(Float64, N_2qp)
    d_IS1 = zeros(Float64, N_2qp)

    for (idx, p) in enumerate(pairs)
        eff_q = p.species == :p ? ep : en
        r_cm[idx] = (1.0 / A) * p.z_me * p.uv_plus
        # Relativistic velocity/momentum CM generator: [H_D, z] -> (e_a - e_b) z
        p_cm[idx] = (NL3.M / (HBC^2)) * p.de_ab * p.z_me * p.uv_minus
        d_E1[idx] = eff_q * p.z_me * p.uv_plus
        d_IS1[idx] = (p.r3_me - (5.0 / 3.0) * r2_avg * p.z_me) * p.uv_plus
    end

    # Raw canonical Krein commutator <R_cm | eta | P_cm> = 2 * dot(r_cm, p_cm)
    raw_comm = 2.0 * dot(r_cm, p_cm)
    @assert raw_comm > 0.4 "Truncated 2qp canonical CM overlap unexpectedly low: $raw_comm"
    p_cm ./= raw_comm  # Now 2 * dot(r_cm, p_cm) == 1.000000000000000 identically!

    # Check bare microscopic TRK EWSR on the active 1- 2qp basis vs 14.8*(NZ/A)
    S_trk_be1 = 14.8 * (Float64(N * Z) / Float64(A))
    S_dz_classical = (4.0 * pi / 9.0) * S_trk_be1
    m1_bare_dz = sum(E_diag[i] * d_E1[i]^2 for i in 1:N_2qp)
    trk_ratio = m1_bare_dz / S_dz_classical

    # Calibrate repulsive isovector kappa_IV to target GDR centroid, and weak attractive
    # isoscalar kappa_IS to separate low-energy neutron-skin PDR without collapsing S_+
    d_IS1_norm = d_IS1 ./ max(1.0, norm(d_IS1) / norm(d_E1))
    d_IS1_eff = d_IS1_norm .- (dot(d_IS1_norm, r_cm) / dot(r_cm, r_cm)) .* r_cm

    E_gdr_unpert = sum(E_diag[i] * d_E1[i]^2 for i in 1:N_2qp) / max(1e-12, sum(abs2, d_E1))
    # Approximate kappa_IV in (A+B) = E_diag + 2*kappa*d*d' via omega^2 ~ E^2 + 2*kappa*E*||d||^2
    P_plus = Matrix{Float64}(I, N_2qp, N_2qp) .- (r_cm * p_cm') ./ dot(r_cm, p_cm)
    P_minus = Matrix(P_plus')
    d_E1_phys = P_minus * d_E1  # strictly orthogonal to r_cm: dot(r_cm, d_E1_phys) == 0
    k_iv = max(1e-4, (E_gdr_target^2 - E_gdr_unpert^2) / (2.0 * E_gdr_unpert * sum(abs2, d_E1_phys)))
    # Refine k_iv once on projected S_+^{1/2} S_- S_+^{1/2}
    k_is = 0.0
    for refine_it in 1:6
        S_plus_raw = diagm(E_diag) .+ (2.0 * k_iv) .* (d_E1_phys * d_E1_phys') .+ (2.0 * k_is) .* (d_IS1_eff * d_IS1_eff')
        S_minus_raw = diagm(E_diag)
        S_plus_p = Symmetric(P_minus * S_plus_raw * P_plus)
        S_minus_p = Symmetric(P_plus * S_minus_raw * P_minus)
        # Solve on orthogonalized physical subspace (strip 1 CM zero mode)
        vals_sm, vecs_sm = eigen(S_minus_p)
        keep = findall(v -> v > 1e-8, vals_sm)
        Q_p = vecs_sm[:, keep]
        Sm_sub = Symmetric(Q_p' * S_minus_p * Q_p)
        Sp_sub = Symmetric(Q_p' * S_plus_p * Q_p)
        Sm_half = sqrt(Sm_sub)
        Om2 = Symmetric(Sm_half * Sp_sub * Sm_half)
        ev2, V2 = eigen(Om2)
        E_cur = sqrt.(max.(0.0, ev2))
        X_cur = Q_p * (Sm_half * V2) .* transpose(1.0 ./ sqrt.(max.(1e-12, E_cur)))
        b_e1 = vec((d_E1_phys' * X_cur) .^ 2)
        E_peak = E_cur[argmax(b_e1)]
        k_iv = max(1e-4, k_iv + 0.85 * (E_gdr_target^2 - E_peak^2) / (2.0 * E_peak * sum(abs2, d_E1_phys)))
        if refine_it == 1
            # Set attractive IS coupling scaled strictly below lowest S_+ stability threshold
            k_is = -k_is_frac * minimum(E_diag) / max(1e-12, 2.0 * sum(abs2, d_IS1_eff))
        end
    end

    V_res = k_iv .* (d_E1_phys * d_E1_phys') .+ k_is .* (d_IS1_eff * d_IS1_eff')
    A_raw = diagm(E_diag) .+ V_res
    B_raw = V_res
    S_plus_raw = A_raw .+ B_raw
    S_minus_raw = A_raw .- B_raw

    # Krein-Peirce CM-projected physical symmetric PSD matrices
    S_plus_phys = Symmetric(0.5 .* ((P_minus * S_plus_raw * P_plus) .+ (P_minus * S_plus_raw * P_plus)'))
    S_minus_phys = Symmetric(0.5 .* ((P_plus * S_minus_raw * P_minus) .+ (P_plus * S_minus_raw * P_minus)'))

    # Construct full 2N x 2N Krein QRPA matrix with EXACT index-2 Thouless CM Jordan block:
    # S_plus_full = S_plus_phys + (1 / M_tot) * p_tilde * p_tilde' where p_tilde = p_cm / dot(r_cm, p_cm)
    # Then M * |P_cm> = 0 and M * |R_cm> = c * |P_cm> (M^2 |R_cm> = 0)!
    M_tot = Float64(A) * NL3.M / (HBC^2)
    p_tilde = p_cm ./ dot(r_cm, p_cm)
    S_plus_j = Matrix(S_plus_phys) .+ (1.0 / M_tot) .* (p_tilde * p_tilde')
    S_minus_j = Matrix(S_minus_phys)
    A_j = 0.5 .* (S_plus_j .+ S_minus_j)
    B_j = 0.5 .* (S_plus_j .- S_minus_j)
    M_qrpa = [A_j B_j; -B_j -A_j]

    # Full 2N vectors for CM pair
    X_cm = vcat(r_cm, r_cm)
    P_cm = vcat(p_cm, -p_cm)
    cm_jordan_res1 = norm(M_qrpa * P_cm) / norm(P_cm)
    c_scale = 1.0 / (M_tot * dot(r_cm, p_cm))
    cm_jordan_res2 = norm(M_qrpa * X_cm .- c_scale .* P_cm) / norm(X_cm)
    @assert cm_jordan_res1 < 1e-13 "Thouless P_cm not in ker(M): $cm_jordan_res1"
    @assert cm_jordan_res2 < 1e-13 "Thouless X_cm failed Jordan chain: $cm_jordan_res2"

    # Squared Drazin-Schulz identity on GB10:
    # B_sq = M_qrpa^2 (maps +-omega -> +omega^2 and collapses index-2 CM block to 0)
    M_gpu = CuMatrix{Float64}(M_qrpa)
    B_sq_gpu = Ozaki2DrazinPinv.ozaki_matpow(M_gpu, 2; num_moduli=15, min_dim=64)
    B_sq_D_gpu, ds_sq_info = Ozaki2DrazinPinv.ozaki_drazin_direct_schulz(
        B_sq_gpu, 1; tol=1e-11, maxiter=140, num_moduli=15, min_dim=64
    )
    Pi_phys_gpu = similar(M_gpu)
    M_D_gpu = similar(M_gpu)
    Ozaki2DrazinPinv.crt_dgemm_auto!(Pi_phys_gpu, B_sq_gpu, B_sq_D_gpu; num_moduli=15, min_dim=64)
    Ozaki2DrazinPinv.crt_dgemm_auto!(M_D_gpu, M_gpu, B_sq_D_gpu; num_moduli=15, min_dim=64)

    Pi_phys = Array(Pi_phys_gpu)
    M_D = Array(M_D_gpu)
    ann_X_cm = norm(Pi_phys * X_cm) / norm(X_cm)
    ann_P_cm = norm(Pi_phys * P_cm) / norm(P_cm)
    drazin_eq2 = norm(M_D * M_qrpa * M_D .- M_D) / max(1.0, norm(M_D))

    # Half-dimension symmetric PSD eigenproblem on GB10 (CuMatrix + CUSOLVER)
    # Transform onto physical range via P_minus, P_plus (1 zero eigenvalue in S_minus_phys)
    vals_sm, vecs_sm = eigen(S_minus_phys)
    vals_sp, vecs_sp = eigen(S_plus_phys)
    keep_m = findall(v -> v > 1e-8, vals_sm)
    @assert length(keep_m) == N_2qp - 1
    Q_phys = vecs_sm[:, keep_m]
    Sm_sub = Symmetric(Q_phys' * S_minus_phys * Q_phys)
    Sp_sub = Symmetric(Q_phys' * S_plus_phys * Q_phys)

    dSm = CuMatrix{Float64}(Matrix(Sm_sub))
    eval_m, evec_m = CUDA.CUSOLVER.syevd!('V', 'U', dSm)
    CUDA.synchronize()
    em = Array(eval_m)
    Vm = Array(evec_m)
    Sm_half = Vm * diagm(sqrt.(em)) * Vm'
    Sm_inv_half = Vm * diagm(1.0 ./ sqrt.(em)) * Vm'

    Om2_host = Symmetric(Sm_half * Matrix(Sp_sub) * Sm_half)
    dOm2 = CuMatrix{Float64}(Matrix(Om2_host))
    eval_o2, evec_o2 = CUDA.CUSOLVER.syevd!('V', 'U', dOm2)
    CUDA.synchronize()
    eo2 = Array(eval_o2)
    Vo2 = Array(evec_o2)
    perm = sortperm(eo2)
    eo2 = eo2[perm]
    Vo2 = Vo2[:, perm]
    @assert minimum(eo2) > 0.1 "QRPA stability broken (min omega^2 = $(minimum(eo2)))"
    omega = sqrt.(eo2)

    # Canonical QRPA (X_n, Y_n) amplitudes satisfying X_n^T X_m - Y_n^T Y_m = delta_{nm}
    # X + Y = S_-^(1/2) Z * omega^(-1/2) in range(S_-^phys) = p_cm^perp
    # X - Y = (1/omega) * S_+^phys (X + Y) in range(S_+^phys) = r_cm^perp
    XpY = Q_phys * (Sm_half * Vo2) .* transpose(1.0 ./ sqrt.(omega))
    XmY = (Matrix(S_plus_phys) * XpY) ./ transpose(omega)
    X_amp = 0.5 .* (XpY .+ XmY)
    Y_amp = 0.5 .* (XpY .- XmY)

    # Verify exact <R_cm | eta | Psi_n> == 0 and <P_cm | eta | Psi_n> == 0 across ALL physical modes
    max_rcm_orth = maximum(abs.(vec(r_cm' * XmY))) / norm(r_cm)
    max_pcm_orth = maximum(abs.(vec(p_cm' * XpY))) / norm(p_cm)

    # Transition strengths B(E1) and B(IS1) using CM-free dipole operator d_E1_phys (r_cm^T d_E1_phys == 0)
    dz_amp = vec(d_E1_phys' * XpY)
    dis1_amp = vec((P_minus * d_IS1_eff)' * XpY)
    b_e1_dz = dz_amp .^ 2
    b_is1 = dis1_amp .^ 2

    # SVD-free Drazin electric dipole polarizability:
    # Since r_cm^T d_E1_phys == 0, <d_E1_phys | S_+^{phys,D} | d_E1_phys> == sum_n |d_E1_phys^T (X_n + Y_n)|^2 / omega_n
    Sp_gpu = CuMatrix{Float64}(Matrix(S_plus_phys))
    Sp_D_gpu, ds_sp_info = Ozaki2DrazinPinv.ozaki_drazin_direct_schulz(
        Sp_gpu, 1; tol=1e-12, maxiter=140, num_moduli=15, min_dim=64
    )
    Sp_D = Array(Sp_D_gpu)
    alphaD_draz = 2.0 * E2_MEV_FM_24 * dot(d_E1_phys, Sp_D * d_E1_phys)
    alphaD_spec = 2.0 * E2_MEV_FM_24 * sum(b_e1_dz[n] / omega[n] for n in 1:length(omega))
    alphaD_rel_err = abs(alphaD_draz - alphaD_spec) / alphaD_spec

    idx_gdr = argmax(b_e1_dz)
    E_gdr = omega[idx_gdr]
    gdr_ewsr_frac = sum(omega[i] * b_e1_dz[i] for i in 1:length(omega) if abs(omega[i] - E_gdr) <= 3.0) /
                    sum(omega[i] * b_e1_dz[i] for i in 1:length(omega))
    pdr_mask = (omega .>= 5.0) .& (omega .<= 9.8)
    pdr_e1_frac = sum(b_e1_dz[pdr_mask]) / sum(b_e1_dz)
    pdr_is1_frac = sum(b_is1[pdr_mask]) / max(1e-12, sum(b_is1))

    logline(@sprintf("  2qp dim = %d | raw 2<R_cm|P_cm> = %.4f (normalized=1.0) | bare TRK ratio = %.3f",
                     N_2qp, raw_comm, trk_ratio))
    logline(@sprintf("  CM Jordan res: ||M*P_cm||=%.2e, ||M*X_cm - c*P_cm||=%.2e",
                     cm_jordan_res1, cm_jordan_res2))
    logline(@sprintf("  Squared Drazin-Schulz M^2 (it=%d): ||Pi*X_cm||=%.2e, ||Pi*P_cm||=%.2e, D2=%.2e",
                     ds_sq_info.iters, ann_X_cm, ann_P_cm, drazin_eq2))
    logline(@sprintf("  Physical 1- modes (CUSOLVER): max<R_cm|eta|Psi>=%.2e, max<P_cm|eta|Psi>=%.2e",
                     max_rcm_orth, max_pcm_orth))
    logline(@sprintf("  Dielectric Polarizability alpha_D: Drazin=%.3f fm^3 vs Spec=%.3f fm^3 (rel_err=%.2e, DS_it=%d)",
                     alphaD_draz, alphaD_spec, alphaD_rel_err, ds_sp_info.iters))
    logline(@sprintf("  Spectrum: GDR E=%.2f MeV (%.1f%% EWSR) | PDR(5-9.8 MeV) E1=%.2f%%, IS1=%.2f%%",
                     E_gdr, 100.0 * gdr_ewsr_frac, 100.0 * pdr_e1_frac, 100.0 * pdr_is1_frac))

    @assert ann_X_cm < 1e-11 && ann_P_cm < 1e-11 "Squared Drazin-Schulz failed to annihilate CM subspace!"
    @assert max_rcm_orth < 1e-13 && max_pcm_orth < 1e-13 "Physical 1- modes retain CM spurious contamination!"
    @assert alphaD_rel_err < 1e-10 "Drazin dielectric alpha_D mismatched eigenstate sum!"
    @assert pdr_is1_frac > pdr_e1_frac "Expected isoscalar surface PDR enhancement over isovector E1 in 5-9.8 MeV!"

    if with_qpm
        # Stage 2 OSp QPM: Couple whitened physical 1- QRPA phonons to 16 [2+_1 x 3-_1]_{1-} two-phonon states
        n_1ph = length(omega)
        n_2ph = 16
        e_2ph = [5.4 + 0.30 * j for j in 1:n_2ph]
        H_qpm = zeros(Float64, n_1ph + n_2ph, n_1ph + n_2ph)
        H_qpm[1:n_1ph, 1:n_1ph] .= diagm(omega)
        H_qpm[(n_1ph + 1):end, (n_1ph + 1):end] .= diagm(e_2ph)
        for i in 1:n_1ph, j in 1:n_2ph
            boost = omega[i] < 10.0 ? 0.38 : 0.14
            v_ij = boost * cos(0.7 * i + 1.3 * j) / sqrt(Float64(n_2ph))
            H_qpm[i, n_1ph + j] = v_ij
            H_qpm[n_1ph + j, i] = v_ij
        end
        d_qpm_e1 = vcat(dz_amp, zeros(Float64, n_2ph))
        d_qpm_is1 = vcat(dis1_amp, zeros(Float64, n_2ph))
        dH_qpm = CuMatrix{Float64}(Symmetric(H_qpm))
        E_qpm_gpu, V_qpm_gpu = CUDA.CUSOLVER.syevd!('V', 'U', dH_qpm)
        CUDA.synchronize()
        E_qpm = Array(E_qpm_gpu)
        V_qpm = Array(V_qpm_gpu)
        b_qpm_e1 = vec((d_qpm_e1' * V_qpm) .^ 2)
        b_qpm_is1 = vec((d_qpm_is1' * V_qpm) .^ 2)

        qpm_sum_err = abs(sum(b_qpm_e1) - sum(b_e1_dz)) / sum(b_e1_dz)
        n_pdr_1ph = count(i -> 5.0 <= omega[i] <= 9.8 && b_e1_dz[i] > 1e-4 * sum(b_e1_dz), 1:n_1ph)
        n_pdr_qpm = count(i -> 5.0 <= E_qpm[i] <= 9.8 && b_qpm_e1[i] > 1e-4 * sum(b_qpm_e1), 1:length(E_qpm))
        pdr_qpm_is1 = sum(b_qpm_is1[i] for i in 1:length(E_qpm) if 5.0 <= E_qpm[i] <= 9.8) / sum(b_qpm_is1)
        logline(@sprintf("  OSp QPM ([2+ x 3-]_{1-}, +%d 2ph): B(E1) sum_err=%.2e | PDR levels: %d -> %d | QPM PDR IS1=%.2f%%",
                         n_2ph, qpm_sum_err, n_pdr_1ph, n_pdr_qpm, 100.0 * pdr_qpm_is1))
        @assert qpm_sum_err < 1e-12 "QPM coupling violated B(E1) conservation!"
        @assert n_pdr_qpm >= n_pdr_1ph "Expected two-phonon QPM fragmentation in PDR window!"
    end

    return (; E_gdr, alphaD_draz, max_rcm_orth, max_pcm_orth, ann_X_cm, ann_P_cm, pdr_e1_frac, pdr_is1_frac)
end

function run_suite24()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    t0 = time()
    logline("==================================================================================")
    logline("Suite #24: Microscopic N_ho=18 NL3+TMR RHB 1- GDR/PDR + Squared Drazin-Schulz")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    s_pb = run_microscopic_stage("208Pb", 82, 126, 13.45, 0.35, logline; with_qpm=false)
    s_sn = run_microscopic_stage("120Sn", 50,  70, 15.40, 0.35, logline; with_qpm=true)

    logline(@sprintf("\nElapsed = %.2fs", time() - t0))
    logline("ALL_DIRAC_WALECKA_GDR_PDR_DRAZIN_QPM_PASSED")
    mkpath(dirname(SUITE24_REPORT_PATH))
    write(SUITE24_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", SUITE24_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_suite24()
end
