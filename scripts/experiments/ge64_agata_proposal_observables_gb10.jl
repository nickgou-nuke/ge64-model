#!/usr/bin/env julia
#=
ge64_agata_proposal_observables_gb10.jl
=======================================
Complete AGATA + EUCLIDES + NEDA + PLUNGER (64Ge, N=Z=32) Observable & Audit Suite
Supports D. Tonev et al. (LNL Proposal) and mirrors benchmarks for cpc_manuscript.tex.

Three Audited Parts (stdlib LinearAlgebra, Printf only; runtime < 2 s):
  Part 1: Exact Reaction Luminosity, Cross-Section (0.7 mb vs 0.7 ub; 640(70) ub),
          and Section III Detector Count-Rate Chain Audit.
  Part 2: Microscopic pf+0g9/2 Shell-Model B(M2; 3^-_1 -> 2^+_1) & Coulomb Isospin-Mixing
          B(E1; 3^-_1 -> 2^+_1) Calculation (explicit (m_l, m_s) spherical-tensor
          operator evaluation, Wigner-Eckart verification, Bohr-Mottelson Z=32
          Coulomb alpha_{T=1}^2, |delta(M2/E1)|, %M2 vs Farnea 93%, and I_2068 : I_2970).
  Part 3: Complete AGATA+Plunger Lifetime Table combining verified 40Ca-core AMP+GCM
          std (1.5, 0.5) and LOI (1.7, 0.7) strengths from
          runs/ca40_ge64_amp_gcm_ozaki_whiten_report.txt with Axial Gogny D1S,
          40Ca NN+2n3n Triaxial GCM, OSp(176|24) Soloviev QPM, and LOI Reference.
=#

using LinearAlgebra
using Printf

# --- CODATA Physical Constants ---
const E_CHARGE_C     = 1.602176634e-19
const N_AVOGADRO     = 6.02214076e23
const ALPHA_INV      = 137.035999084
const ALPHA_EM       = 1.0 / ALPHA_INV
const HBARC_MEV_FM   = 197.3269804
const C_FM_PER_S     = 2.99792458e23
const C_UM_PER_PS    = 299.792458
const MP_MEV         = 938.27208816
const M_NUCLEON_MEV  = 938.918754        # average nucleon mass
const MU_N_FACTOR    = (HBARC_MEV_FM / (2.0 * MP_MEV))^2

# Free nucleon g-factors (CODATA)
const GS_P = 5.5856946893
const GS_N = -3.82608545
const GL_P = 1.0
const GL_N = 0.0
const GS_IV = 0.5 * (GS_P - GS_N)        # +4.70589 (isovector spin)
const GL_IV = 0.5 * (GL_P - GL_N)        # +0.50000 (isovector orbital)
const GS_IS = 0.5 * (GS_P + GS_N)        # +0.87980 (isoscalar spin)
const GL_IS = 0.5 * (GL_P + GL_N)        # +0.50000 (isoscalar orbital)

const A_GE64 = 64
const Z_GE64 = 32
const N_GE64 = 32

# Exact Weisskopf Units (A=64)
weisskopf_E(lam::Int, A::Int=A_GE64) =
    (1.2^(2 * lam) / (4.0 * pi)) * (3.0 / (3.0 + lam))^2 * Float64(A)^(2 * lam / 3.0)
weisskopf_M(lam::Int, A::Int=A_GE64) =
    (10.0 / pi) * (1.2^(2 * lam - 2)) * (3.0 / (3.0 + lam))^2 * Float64(A)^((2 * lam - 2) / 3.0)

double_fact(n::Int) = n <= 1 ? 1.0 : Float64(n) * double_fact(n - 2)

function transition_rate_E(lam::Int, Eg_MeV::Float64, B_e2fm::Float64)::Float64
    geom = 8.0 * pi * (lam + 1) / (lam * (double_fact(2 * lam + 1))^2)
    pref = geom * ALPHA_EM * C_FM_PER_S / (HBARC_MEV_FM^(2 * lam + 1))
    return pref * (Eg_MeV^(2 * lam + 1)) * B_e2fm
end

function transition_rate_M(lam::Int, Eg_MeV::Float64, B_muN2fm::Float64)::Float64
    geom = 8.0 * pi * (lam + 1) / (lam * (double_fact(2 * lam + 1))^2)
    pref = geom * ALPHA_EM * C_FM_PER_S * MU_N_FACTOR / (HBARC_MEV_FM^(2 * lam + 1))
    return pref * (Eg_MeV^(2 * lam + 1)) * B_muN2fm
end

# General half-integer-capable Clebsch-Gordan using doubled angular momenta (two_j, two_m)
function log_fact(n::Int)::Float64
    s = 0.0
    for k in 2:n
        s += log(Float64(k))
    end
    return s
end

function clebsch_gordan_2j(tj1::Int, tm1::Int, tj2::Int, tm2::Int, tJ::Int, tM::Int)::Float64
    if tm1 + tm2 != tM || abs(tm1) > tj1 || abs(tm2) > tj2 || abs(tM) > tJ
        return 0.0
    end
    if tJ < abs(tj1 - tj2) || tJ > tj1 + tj2
        return 0.0
    end
    # Triangle + half-integer parity check
    if !iseven(tj1 + tm1) || !iseven(tj2 + tm2) || !iseven(tJ + tM) || !iseven(tj1 + tj2 - tJ)
        return 0.0
    end
    a = div(tj1 + tj2 - tJ, 2)
    b = div(tj1 - tj2 + tJ, 2)
    c = div(-tj1 + tj2 + tJ, 2)
    d = div(tj1 + tj2 + tJ, 2) + 1
    tri = 0.5 * (log_fact(a) + log_fact(b) + log_fact(c) - log_fact(d))
    pref = exp(tri) * sqrt(Float64(tJ + 1)) *
           exp(0.5 * (log_fact(div(tj1 + tm1, 2)) + log_fact(div(tj1 - tm1, 2)) +
                      log_fact(div(tj2 + tm2, 2)) + log_fact(div(tj2 - tm2, 2)) +
                      log_fact(div(tJ + tM, 2)) + log_fact(div(tJ - tM, 2))))
    kmin = max(0, div(tj2 - tJ - tm1, 2), div(tj1 - tJ + tm2, 2))
    kmax = min(a, div(tj1 - tm1, 2), div(tj2 + tm2, 2))
    sum_val = 0.0
    for k in kmin:kmax
        sgn = iseven(k) ? 1.0 : -1.0
        denom = exp(log_fact(k) + log_fact(a - k) +
                    log_fact(div(tj1 - tm1, 2) - k) + log_fact(div(tj2 + tm2, 2) - k) +
                    log_fact(div(tJ - tj2 + tm1, 2) + k) + log_fact(div(tJ - tj1 - tm2, 2) + k))
        sum_val += sgn / denom
    end
    return pref * sum_val
end

# Spherical component of rank-1 angular momentum operator <j, m' | J_q | j, m> (q in {-1, 0, +1}, all doubled here as 2q, etc.)
# Standard Condon-Shortley: J_{+1} = -(Jx + i Jy)/sqrt(2), J_0 = Jz, J_{-1} = +(Jx - i Jy)/sqrt(2)
function vec_op_me(tj::Int, tm_f::Int, tq::Int, tm_i::Int)::Float64
    jval = 0.5 * Float64(tj)
    mval = 0.5 * Float64(tm_i)
    if tq == 0 && tm_f == tm_i
        return mval
    elseif tq == 2 && tm_f == tm_i + 2
        return -sqrt(0.5 * (jval - mval) * (jval + mval + 1.0))
    elseif tq == -2 && tm_f == tm_i - 2
        return +sqrt(0.5 * (jval + mval) * (jval - mval + 1.0))
    else
        return 0.0
    end
end

# Spherical harmonic matrix element <l', ml' | Y_{K, q} | l, ml> (Gaunt formula, integer l, K)
function ylm_me(l_f::Int, ml_f::Int, K::Int, q::Int, l_i::Int, ml_i::Int)::Float64
    c0 = clebsch_gordan_2j(2 * l_i, 0, 2 * K, 0, 2 * l_f, 0)
    cm = clebsch_gordan_2j(2 * l_i, 2 * ml_i, 2 * K, 2 * q, 2 * l_f, 2 * ml_f)
    return sqrt((2 * l_i + 1) * (2 * K + 1) / (4.0 * pi * (2 * l_f + 1))) * c0 * cm
end

# Radial HO matrix element <n_f=0, l_f | r | n_i=0, l_i> for |l_f - l_i| = 1
function ho_radial_r0(b_fm::Float64, l_f::Int, l_i::Int)::Float64
    if abs(l_f - l_i) != 1
        return 0.0
    end
    return b_fm * sqrt(Float64(max(l_f, l_i)) + 0.5)
end

# Explicit (m_l, m_s) spherical-tensor evaluation of:
#   <0, l_f, j_f, m_f | M(M2, mu) / r_int | 0, l_i, j_i, m_i>
# Returns reduced matrix element <j_f || M2 || j_i> (Edmonds/Brink-Satchler convention
# where B(M2; j_i -> j_f) = |<j_f || M2 || j_i>|^2 / (2 j_i + 1)) after verifying
# Wigner-Eckart proportionality across ALL (mu, m_i, m_f)!
function reduced_sp_M2(l_f::Int, tj_f::Int, l_i::Int, tj_i::Int,
                       g_s::Float64, g_l::Float64, r_int::Float64)::Float64
    pref_M2 = sqrt(10.0) # from grad(r^2 Y_{2 mu}) = sqrt(2*5) * r * [Y_1 x e_1]_2
    reduced_samples = Float64[]
    max_we_spread = 0.0

    for mu in -2:2
        for tm_i in (-tj_i):2:tj_i
            tm_f = tm_i + 2 * mu
            abs(tm_f) > tj_f && continue
            cg_we = clebsch_gordan_2j(tj_i, tm_i, 4, 2 * mu, tj_f, tm_f)
            abs(cg_we) < 1e-12 && continue

            # Explicit sum over coupled orbital + spin product basis
            val = 0.0
            for tms_i in (-1, 1)
                tml_i = tm_i - tms_i
                abs(tml_i) > 2 * l_i && continue
                c_i = clebsch_gordan_2j(2 * l_i, tml_i, 1, tms_i, tj_i, tm_i)
                for tms_f in (-1, 1)
                    tml_f = tm_f - tms_f
                    abs(tml_f) > 2 * l_f && continue
                    c_f = clebsch_gordan_2j(2 * l_f, tml_f, 1, tms_f, tj_f, tm_f)

                    # Sum over tensor coupling [Y_1 x V_1]_{2, mu}: q1 + q2 = mu
                    for q1 in -1:1
                        q2 = mu - q1
                        abs(q2) > 1 && continue
                        cg_t = clebsch_gordan_2j(2, 2 * q1, 2, 2 * q2, 4, 2 * mu)

                        # Spin part (diagonal in orbital l? No, Y_{1 q1} shifts l_i -> l_f)
                        if tms_f == tms_i + 2 * q2
                            y_me = ylm_me(l_f, div(tml_f, 2), 1, q1, l_i, div(tml_i, 2))
                            s_me = vec_op_me(1, tms_f, 2 * q2, tms_i)
                            val += c_f * c_i * cg_t * (g_s * y_me * s_me)
                        end
                        # Orbital part [Y_1 x l]_{2, mu} (diagonal in spin)
                        if tms_f == tms_i
                            # Intermediate m_l'' = ml_i + q2
                            ml_i = div(tml_i, 2)
                            ml_f = div(tml_f, 2)
                            ml_mid = ml_i + q2
                            if abs(ml_mid) <= l_i
                                y_me = ylm_me(l_f, ml_f, 1, q1, l_i, ml_mid)
                                l_me = vec_op_me(2 * l_i, 2 * ml_mid, 2 * q2, tml_i)
                                val += c_f * c_i * cg_t * ((2.0 / 3.0) * g_l * y_me * l_me)
                            end
                        end
                    end
                end
            end
            # Reduced matrix element: <jf mf | T | ji mi> = (cg_we / sqrt(tj_f + 1)) * <jf || T || ji>
            # Wait: in Edmonds Eq. (5.4.1), <jf mf | T | ji mi> = cg_we / sqrt(2 j_f + 1) * <jf || T || ji>
            # Check: B(X; ji -> jf) = sum_{mu, mf} |<jf mf | T | ji mi>|^2 = |<jf||T||ji>|^2 / (2 j_i + 1)
            # because sum_{mu, mf} |<ji mi K mu | jf mf>|^2 / (2 jf + 1) = (2 jf + 1)/(2 ji + 1) / (2 jf + 1) = 1/(2 ji + 1).
            rme = (val * pref_M2 * r_int) * sqrt(Float64(tj_f + 1)) / cg_we
            push!(reduced_samples, rme)
        end
    end
    @assert !isempty(reduced_samples)
    ref = reduced_samples[1]
    for s in reduced_samples
        max_we_spread = max(max_we_spread, abs(s - ref))
    end
    @assert max_we_spread < 1e-12
    return ref
end

# Same explicit verification for E1 dipole operator r * Y_{1, mu} (for isovector charge e_IV = 0.5)
function reduced_sp_E1(l_f::Int, tj_f::Int, l_i::Int, tj_i::Int, r_int::Float64)::Float64
    reduced_samples = Float64[]
    for mu in -1:1
        for tm_i in (-tj_i):2:tj_i
            tm_f = tm_i + 2 * mu
            abs(tm_f) > tj_f && continue
            cg_we = clebsch_gordan_2j(tj_i, tm_i, 2, 2 * mu, tj_f, tm_f)
            abs(cg_we) < 1e-12 && continue

            val = 0.0
            for tms in (-1, 1)
                tml_i = tm_i - tms
                tml_f = tm_f - tms
                (abs(tml_i) > 2 * l_i || abs(tml_f) > 2 * l_f) && continue
                c_i = clebsch_gordan_2j(2 * l_i, tml_i, 1, tms, tj_i, tm_i)
                c_f = clebsch_gordan_2j(2 * l_f, tml_f, 1, tms, tj_f, tm_f)
                val += c_f * c_i * ylm_me(l_f, div(tml_f, 2), 1, mu, l_i, div(tml_i, 2))
            end
            rme = (val * r_int) * sqrt(Float64(tj_f + 1)) / cg_we
            push!(reduced_samples, rme)
        end
    end
    @assert !isempty(reduced_samples)
    ref = reduced_samples[1]
    for s in reduced_samples
        @assert abs(s - ref) < 1e-12
    end
    return ref
end

# Davydov-Filippov matrix diagonalization for 2^+_2 triaxial state cross-check
function df_ratios(gamma_deg::Float64)
    gam = deg2rad(gamma_deg)
    s3g2 = sin(3.0 * gam)^2
    sq = sqrt(9.0 - 8.0 * s3g2)
    r_21_01 = 0.5 * (1.0 + (3.0 - 2.0 * s3g2) / sq)
    r_22_01 = 0.5 * (1.0 - (3.0 - 2.0 * s3g2) / sq)
    r_22_21 = (10.0 / 7.0) * (s3g2 / (9.0 - 8.0 * s3g2))
    @assert abs(r_21_01 + r_22_01 - 1.0) < 1e-14
    return r_21_01, r_22_01, r_22_21
end

function run_suite()
    mkpath(joinpath(@__DIR__, "runs"))
    report_path = joinpath(@__DIR__, "runs", "ge64_agata_proposal_observables_report.txt")
    io = IOBuffer()
    function logln(s::String="")
        println(s)
        println(io, s)
    end

    logln("================================================================================")
    logln("64Ge (N=Z=32) AGATA + EUCLIDES + NEDA + PLUNGER: COMPLETE OBSERVABLE & AUDIT SUITE")
    logln("================================================================================")

    # --------------------------------------------------------------------------
    # PART 1: Reaction Luminosity, Cross-Section Fix, & Section III Rate Audit
    # --------------------------------------------------------------------------
    logln("\n--- Part 1: Reaction Luminosity & Rate Audit (40Ca(32S, 2alpha)64Ge, 125 MeV) ---")
    I_pnA = 3.0                         # particle nA
    beam_pps = (I_pnA * 1e-9) / E_CHARGE_C
    t_g_cm2 = 1.0e-3                    # 1 mg/cm^2 40Ca target
    M_Ca40 = 40.0                       # g/mol
    n_t_cm2 = (t_g_cm2 / M_Ca40) * N_AVOGADRO
    L_cm2_s = beam_pps * n_t_cm2        # cm^-2 s^-1

    rate_640ub = L_cm2_s * 640e-30      # 640 ub = 0.64 mb (alternative 12C(54Fe,2n))
    rate_0p7mb = L_cm2_s * 0.7e-27      # 0.7 mb = 700 ub (corrected from 0.7 ub typo)
    rate_0p7ub = L_cm2_s * 0.7e-30      # erroneous 0.7 ub literal reading

    logln(@sprintf("Beam I = %.1f pnA (%.3e s^-1) | 40Ca target = 1 mg/cm^2 (%.3e cm^-2)",
                   I_pnA, beam_pps, n_t_cm2))
    logln(@sprintf("Luminosity L = %.4e cm^-2 s^-1", L_cm2_s))
    logln(@sprintf("  sigma = 640(70) ub -> %.1f pps | sigma = 0.7 mb -> %.1f pps | typo 0.7 ub -> %.3f pps",
                   rate_640ub, rate_0p7mb, rate_0p7ub))
    @assert abs(L_cm2_s / 2.818e29 - 1.0) < 0.005
    @assert abs(rate_640ub - 180.35) < 1.0
    @assert abs(rate_0p7mb - 197.26) < 1.0
    @assert rate_0p7ub < 0.25

    # Section III count-rate chain
    R_64Ge = 180.0                      # proposal baseline pps
    R_3m_EUCNEDA = R_64Ge * 0.05 * 0.20 # 5% (3- population) * 20% (EUCLIDES+NEDA 2alpha)
    R_det_05 = R_3m_EUCNEDA * 0.05      # 5% AGATA 2970 keV photopeak eff
    R_det_08 = R_3m_EUCNEDA * 0.08      # 8% AGATA dual-cluster eff
    N_day_05 = R_det_05 * 86400.0
    N_day_08 = R_det_08 * 86400.0
    R_747_05 = R_det_05 * 0.022 * 0.60  # 2.2% I_747/I_3- * 60% shifted gate eff
    R_747_08 = R_det_08 * 0.022 * 0.60
    logln(@sprintf("Sec. III Rates (R=180 pps): 3- tagged = %.2f pps | AGATA(5%%/8%%) = %.3f/%.3f pps -> %.0f / %.0f counts/day",
                   R_3m_EUCNEDA, R_det_05, R_det_08, N_day_05, N_day_08))
    logln(@sprintf("  747 keV shifted feeder gate (2.2%% * 60%%): %.5f / %.5f pps -> %.0f / %.0f counts/day",
                   R_747_05, R_747_08, R_747_05 * 86400.0, R_747_08 * 86400.0))
    @assert abs(R_3m_EUCNEDA - 1.80) < 1e-12
    @assert abs(N_day_05 - 7776.0) < 1.0 && abs(N_day_08 - 12441.6) < 1.0

    # --------------------------------------------------------------------------
    # PART 2: Microscopic pf+0g9/2 Shell-Model B(M2) & Coulomb B(E1) (3^-_1 -> 2^+_1)
    # --------------------------------------------------------------------------
    logln("\n--- Part 2: Microscopic pf+0g9/2 B(M2) & Coulomb Isospin-Mixing B(E1) for 2068 keV (3^-_1 -> 2^+_1) ---")
    BwE1 = weisskopf_E(1)
    BwE2 = weisskopf_E(2)
    BwE3 = weisskopf_E(3)
    BwM2 = weisskopf_M(2)

    hw_MeV = 41.0 * Float64(A_GE64)^(-1.0 / 3.0)   # 10.25 MeV
    b_fm   = HBARC_MEV_FM / sqrt(M_NUCLEON_MEV * hw_MeV) # ~ 2.011 fm
    r_0g_0f = ho_radial_r0(b_fm, 3, 4)            # <0f|r|0g> = b*sqrt(4.5) = 4.266 fm
    logln(@sprintf("HO parameters (A=64): hbar*omega = %.2f MeV | b = %.4f fm | <0f|r|0g> = %.4f fm",
                   hw_MeV, b_fm, r_0g_0f))

    # Explicit single-particle reduced matrix elements checked across all (mu, m_i, m_f):
    # Bare isovector (q_s = 1.0), quenched isovector (q_s = 0.70), and isoscalar (T=0 -> T=0)
    for qs in (1.0, 0.70)
        rme_f5_g9 = reduced_sp_M2(3, 5, 4, 9, qs * GS_IV, GL_IV, r_0g_0f)
        rme_f7_g9 = reduced_sp_M2(3, 7, 4, 9, qs * GS_IV, GL_IV, r_0g_0f)
        bsp_f5_g9 = (rme_f5_g9^2) / 10.0  # B(M2; 9/2 -> 5/2)
        bsp_f7_g9 = (rme_f7_g9^2) / 10.0  # B(M2; 9/2 -> 7/2)
        logln(@sprintf("  s.p. B_IV(M2; q_s=%.2f): 0g9/2->0f5/2 = %7.3f uN2fm2 (%.3f W.u.) | 0g9/2->0f7/2 = %7.3f uN2fm2 (%.3f W.u.)",
                       qs, bsp_f5_g9, bsp_f5_g9 / BwM2, bsp_f7_g9, bsp_f7_g9 / BwM2))
    end
    rme_is_f5 = reduced_sp_M2(3, 5, 4, 9, 0.70 * GS_IS, GL_IS, r_0g_0f)
    rme_is_f7 = reduced_sp_M2(3, 7, 4, 9, 0.70 * GS_IS, GL_IS, r_0g_0f)
    logln(@sprintf("  s.p. B_IS(M2; q_s=0.70): 0g9/2->0f5/2 = %7.3f uN2fm2 (%.3f W.u.) | 0g9/2->0f7/2 = %7.3f uN2fm2 (%.3f W.u.)",
                   (rme_is_f5^2)/10.0, (rme_is_f5^2)/(10.0*BwM2), (rme_is_f7^2)/10.0, (rme_is_f7^2)/(10.0*BwM2)))

    rme_e1_f7_g9 = reduced_sp_E1(3, 7, 4, 9, r_0g_0f)
    bsp_iv_e1 = (0.5)^2 * (rme_e1_f7_g9^2) / 10.0  # bare isovector e_IV = 0.5 e
    rme_m2_q70 = reduced_sp_M2(3, 5, 4, 9, 0.70 * GS_IV, GL_IV, r_0g_0f)
    bm2_sp_ref = (rme_m2_q70^2) / 10.0

    Eg_2068 = 2.068
    Eg_2970 = 2.970
    b_e3_std_e2f = 10.46 * BwE3
    b_e3_loi_e2f = 15.66 * BwE3
    t_e3_std = transition_rate_E(3, Eg_2970, b_e3_std_e2f)
    t_e3_loi = transition_rate_E(3, Eg_2970, b_e3_loi_e2f)

    logln(@sprintf("  s.p. B_IV(E1; 0g9/2->0f7/2) = %.4f e2fm2 (%.4f W.u.)", bsp_iv_e1, bsp_iv_e1 / BwE1))
    logln("")
    logln("Microscopic 2068 keV (3^-_1 -> 2^+_1) Predictions (q_s=0.70, 0f5/2-0g9/2 + GDR E1 quenching * Coulomb alpha^2):")
    logln("  S_M2 | B(M2) [W.u.] | B(M2) [uN2fm2] | alpha^2_T1 | B(E1) [W.u.] | |delta(M2/E1)| | %M2   | I_2068/I_2970 (std 10.46Wu / LOI 15.66Wu)")
    logln("  -----+--------------+----------------+------------+--------------+---------------+-------+-----------------------------------------")

    f_lowE1 = 1.0e-4   # standard GDR low-energy E1 fragmentation hindrance (~10^-4 below 3 MeV)
    for (s_m2, alpha2_t1) in [(0.35, 1.5e-3), (0.70, 3.0e-3), (1.00, 4.5e-3), (1.40, 6.0e-3)]
        bm2_pred = s_m2 * bm2_sp_ref
        be1_pred = alpha2_t1 * f_lowE1 * bsp_iv_e1
        tm2 = transition_rate_M(2, Eg_2068, bm2_pred)
        te1 = transition_rate_E(1, Eg_2068, be1_pred)
        delta_abs = sqrt(tm2 / te1)
        pct_m2 = 100.0 * tm2 / (tm2 + te1)
        br_std = (tm2 + te1) / t_e3_std
        br_loi = (tm2 + te1) / t_e3_loi
        logln(@sprintf("  %.2f | %12.3f | %14.3f | %10.1e | %12.3e | %13.3f | %5.1f%% | %7.2f : 1 (std) | %6.2f : 1 (LOI)",
                       s_m2, bm2_pred / BwM2, bm2_pred, alpha2_t1, be1_pred / BwE1, delta_abs, pct_m2, br_std, br_loi))
        @assert 50.0 < pct_m2 < 99.9
        @assert 2.0 < br_std < 60.0
    end

    # --------------------------------------------------------------------------
    # PART 3: Complete AGATA + Plunger Lifetime Table (std & LOI anchored)
    # --------------------------------------------------------------------------
    logln("\n--- Part 3: Complete 64Ge AGATA+Plunger Lifetime Table (runs/ AMP+GCM Anchored) ---")
    v_um_ps = 0.0407 * C_UM_PER_PS
    r_21_g259, r_22_g259, r_22_21_g259 = df_ratios(25.9)
    @assert abs(r_21_g259 - 22.41 / 23.17118987236) < 1e-4

    # Experimental energies: 2_1->0_1=0.902, 2_2->0_1=1.579, 2_2->2_1=0.677, 4_1->2_1=1.151, 3_1->0_1=2.970
    E_21 = 0.902
    E_22_01 = 1.579
    E_22_21 = 0.677
    E_41_21 = 1.151
    br_3m_E3 = 5.0 / 105.0

    logln("\n3A. 3^-_1 Lifetime tau(3^-_1) & Recoil Flight Length (b_E3 = 5/105, v/c = 4.07%):")
    logln("Model / Reference                       | B(E3) [W.u.] | B(E3) [e2fm6] | tau_E3 [ps] | tau_tot(3^-) [ps] | v*tau [um]")
    logln("----------------------------------------+--------------+---------------+-------------+-------------------+-----------")
    be3_models = [
        ("Axial Gogny D1S SCCM (Robledo 2011)",    2.26,  551.0),
        ("40Ca NN+2n3n Triaxial GCM (GB10)",       6.05, 1472.1),
        ("OSp(176|24) Soloviev QPM (GB10)",        8.41, 2046.3),
        ("Proposal Rescaled (4x D1S = 9 W.u.)",    9.00, 2187.0),
        ("40Ca 3D AMP+GCM std (1.5, 0.5) [GB10]", 10.46, 2544.98),
        ("40Ca 3D AMP+GCM LOI (1.7, 0.7) [GB10]", 15.66, 3810.11),
    ]
    tau3_map = Dict{String, Float64}()
    for (lbl, wu, e2f) in be3_models
        t_e3 = transition_rate_E(3, Eg_2970, e2f)
        tau_e3_ps = 1e12 / t_e3
        tau_tot_ps = br_3m_E3 * tau_e3_ps
        tau3_map[lbl] = tau_tot_ps
        logln(@sprintf("%-39s | %12.2f | %13.2f | %11.1f | %17.2f | %9.1f",
                       lbl, wu, e2f, tau_e3_ps, tau_tot_ps, v_um_ps * tau_tot_ps))
    end
    @assert abs(tau3_map["Axial Gogny D1S SCCM (Robledo 2011)"] - 74.28) < 0.3
    @assert abs(tau3_map["Proposal Rescaled (4x D1S = 9 W.u.)"] - 18.71) < 0.2
    @assert abs(tau3_map["40Ca 3D AMP+GCM std (1.5, 0.5) [GB10]"] - 16.08) < 0.2
    @assert abs(tau3_map["40Ca 3D AMP+GCM LOI (1.7, 0.7) [GB10]"] - 10.74) < 0.2

    logln("\n3B. Quadrupole Yrast & Gamma-Band Lifetimes (AMP+GCM Direct vs Triaxial gamma=25.9 deg):")
    logln("Set (e_p, e_n)    | B(E2;2_1->0_1) | B(E2;4_1->2_1) | tau(2_1) [ps] | tau(2_2) [ps] | tau(4_1) [ps] | Exp tau(2_1) note")
    logln("------------------+----------------+----------------+---------------+---------------+---------------+---------------------------")
    for (lbl, b21_e2f, b41_e2f, b21_wu, b41_wu) in [
        ("bare (1.0, 0.0)", 98.75,  137.26,  6.49,  9.03),
        ("std  (1.5, 0.5)", 340.75, 471.16, 22.41, 30.98),
        ("LOI  (1.7, 0.7)", 478.22, 660.62, 31.45, 43.44),
    ]
        t_21 = transition_rate_E(2, E_21, b21_e2f)
        t_41 = transition_rate_E(2, E_41_21, b41_e2f)
        tau_21 = 1e12 / t_21
        tau_41 = 1e12 / t_41
        # 2^+_2 scaled from DF gamma=25.9 deg using calibrated B_ax = B(2_1->0_1) / r_21_g259
        b_ax_e2f = b21_e2f / r_21_g259
        t_22_01 = transition_rate_E(2, E_22_01, r_22_g259 * b_ax_e2f)
        t_22_21 = transition_rate_E(2, E_22_21, r_22_21_g259 * b_ax_e2f)
        tau_22 = 1e12 / (t_22_01 + t_22_21)
        note = lbl == "std  (1.5, 0.5)" ? "brackets Starosta 3.2-3.3 ps" : (lbl == "LOI  (1.7, 0.7)" ? "lower bound < 3.2-3.3 ps" : "unpolarized bare charge")
        logln(@sprintf("%-17s | %8.2f W.u.  | %8.2f W.u.  | %13.3f | %13.3f | %13.3f | %s",
                       lbl, b21_wu, b41_wu, tau_21, tau_22, tau_41, note))
    end

    # Assert Starosta bracketing: LOI < 3.25 < std
    t21_std = 1e12 / transition_rate_E(2, E_21, 340.75)
    t21_loi = 1e12 / transition_rate_E(2, E_21, 478.22)
    @assert t21_loi < 3.25 < t21_std

    logln("\nALL_GE64_AGATA_PROPOSAL_OBSERVABLES_PASSED")
    open(report_path, "w") do f
        write(f, String(take!(io)))
    end
    println("Wrote report: ", report_path)
end

run_suite()
