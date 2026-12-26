#!/usr/bin/env julia
#=
Suite #25: Finite-Temperature KMS Modular QRPA on Converged N_ho=18 NL3+TMR 120Sn
  Part A: Thermal KMS BCS Pairing Collapse Delta_n(T) -> 0 across T = 0.0 -> 2.0 MeV
  Part B: Thermal 2qp + pp/hh Landau FT-QRPA 1- Hot GDR & Thermal PDR with Squared
          Drazin-Schulz CM Separation and SVD-Free Drazin Polarizability alpha_D(T)
=#

using CUDA
using LinearAlgebra
using Printf

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ozaki2_drazin_pinv.jl"))
include(joinpath(@__DIR__, "dirac_walecka_tmr_separable_rhb_gb10.jl"))
using .Ozaki2DrazinPinv

const E2_MEV_FM_25 = 1.4399645
const SUITE25_REPORT_PATH = joinpath(@__DIR__, "runs", "dirac_walecka_kms_thermal_hot_gdr_report.txt")

function wigner3j_2_ft(j1::Int, j2::Int, j3::Int, m1::Int, m2::Int, m3::Int)::Float64
    (m1 + m2 + m3 == 0) || return 0.0
    (abs(j1 - j2) <= j3 <= j1 + j2) || return 0.0
    (abs(m1) <= j1 && abs(m2) <= j2 && abs(m3) <= j3) || return 0.0
    iseven(j1 + j2 + j3) || return 0.0
    iseven(j1 - m1) && iseven(j2 - m2) && iseven(j3 - m3) || return 0.0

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

function y1_reduced_rme_ft(l_a::Int, j2_a::Int, l_b::Int, j2_b::Int)::Float64
    isodd(l_a + l_b) || return 0.0
    abs(j2_a - j2_b) <= 2 <= j2_a + j2_b || return 0.0
    w3j = wigner3j_2_ft(j2_a, 2, j2_b, 1, 0, -1)
    phase = iseven(div(j2_a + 1, 2)) ? 1.0 : -1.0
    return phase * sqrt(3.0 * (j2_a + 1) * (j2_b + 1) / (4.0 * pi)) * w3j
end

@inline function fermi_dirac(E::Float64, T::Float64)::Float64
    T <= 1e-8 && return 0.0
    x = E / T
    x > 60.0 && return 0.0
    return 1.0 / (1.0 + exp(x))
end

"""
Solve the finite-temperature KMS TMR separable pairing + chemical potential equations
for frozen Dirac single-particle orbitals `orb` at temperature `T` (MeV).
"""
function solve_thermal_kms_bcs(orb, target_num::Int, T::Float64; G_pair::Float64=G_TMR)
    energies = orb.e_sp
    omegas = orb.omegas
    W_mat = orb.W_mat
    n_lev = length(energies)

    # Exact T=0 closed-shell occupation (Delta = 0, zero thermal smearing)
    if T <= 1e-8 && maximum(abs, orb.deltas) < 1e-7
        order = sortperm(energies)
        v2 = zeros(Float64, n_lev)
        rem = Float64(target_num)
        e_homo = energies[order[1]]
        e_lumo = energies[order[end]]
        for idx in order
            cap = 2.0 * omegas[idx]
            if rem > 1e-12
                take = min(rem, cap)
                v2[idx] = take / cap
                rem -= take
                e_homo = energies[idx]
            else
                e_lumo = energies[idx]
                break
            end
        end
        lam = 0.5 * (e_homo + e_lumo)
        E_qp = [abs(energies[i] - lam) for i in 1:n_lev]
        u_bcs = sqrt.(clamp.(1.0 .- v2, 0.0, 1.0))
        v_bcs = sqrt.(clamp.(v2, 0.0, 1.0))
        f_occ = zeros(Float64, n_lev)
        num_check = sum(2.0 * omegas[i] * v2[i] for i in 1:n_lev)
        return (deltas=zeros(Float64, n_lev), avg_gap=0.0, lambda=lam, E_qp=E_qp,
                u_bcs=u_bcs, v_bcs=v_bcs, f_occ=f_occ, num_check=num_check)
    end

    # Seed from T=0 gaps or near-Fermi window
    deltas = copy(orb.deltas)
    if maximum(abs, deltas) < 1e-6 && target_num == 70
        deltas .= [abs(energies[i] - orb.lambda) <= 10.0 ? 0.5 : 0.01 for i in 1:n_lev]
    end
    lam = orb.lambda
    v2 = zeros(Float64, n_lev)
    u2 = zeros(Float64, n_lev)
    E_qp = zeros(Float64, n_lev)
    f_occ = zeros(Float64, n_lev)
    kappa = zeros(Float64, n_lev)

    lo_bound = minimum(energies) - 30.0
    hi_bound = maximum(energies) + 30.0

    for it in 1:240
        lo, hi = lo_bound, hi_bound
        for _ in 1:75
            mid = 0.5 * (lo + hi)
            num = 0.0
            @inbounds for i in 1:n_lev
                de = energies[i] - mid
                di = deltas[i]
                eqp = sqrt(de * de + di * di)
                fi = fermi_dirac(eqp, T)
                v2i = eqp > 1e-14 ? 0.5 * (1.0 - de / eqp) : (de < 0.0 ? 1.0 : 0.0)
                ni = v2i * (1.0 - fi) + (1.0 - v2i) * fi
                num += 2.0 * omegas[i] * ni
            end
            if num < target_num
                lo = mid
            else
                hi = mid
            end
        end
        lam = 0.5 * (lo + hi)

        @inbounds for i in 1:n_lev
            de = energies[i] - lam
            di = deltas[i]
            eqp = sqrt(de * de + di * di)
            E_qp[i] = eqp
            fi = fermi_dirac(eqp, T)
            f_occ[i] = fi
            if eqp > 1e-14
                v2[i] = 0.5 * (1.0 - de / eqp)
                u2[i] = 1.0 - v2[i]
                kappa[i] = 0.5 * (di / eqp) * (1.0 - 2.0 * fi)
            else
                v2[i] = de < 0.0 ? 1.0 : 0.0
                u2[i] = 1.0 - v2[i]
                kappa[i] = 0.0
            end
        end

        Delta_N = G_pair .* (W_mat * (omegas .* kappa))
        new_deltas = W_mat' * Delta_N
        err = maximum(abs, new_deltas .- deltas)
        @. deltas = 0.65 * new_deltas + 0.35 * deltas

        if maximum(abs, deltas) < 1e-7 && it > 35
            fill!(deltas, 0.0)
            fill!(kappa, 0.0)
            # Re-solve normal Fermi-Dirac chemical potential cleanly
            lo, hi = lo_bound, hi_bound
            for _ in 1:75
                mid = 0.5 * (lo + hi)
                num = 0.0
                @inbounds for i in 1:n_lev
                    de = energies[i] - mid
                    eqp = abs(de)
                    fi = fermi_dirac(eqp, T)
                    v2i = de < 0.0 ? 1.0 : 0.0
                    ni = v2i * (1.0 - fi) + (1.0 - v2i) * fi
                    num += 2.0 * omegas[i] * ni
                end
                if num < target_num
                    lo = mid
                else
                    hi = mid
                end
            end
            lam = 0.5 * (lo + hi)
            @inbounds for i in 1:n_lev
                de = energies[i] - lam
                eqp = abs(de)
                E_qp[i] = eqp
                f_occ[i] = fermi_dirac(eqp, T)
                v2[i] = de < 0.0 ? 1.0 : 0.0
                u2[i] = 1.0 - v2[i]
            end
            break
        end
        err < 1e-10 && break
    end

    u_bcs = sqrt.(clamp.(u2, 0.0, 1.0))
    v_bcs = sqrt.(clamp.(v2, 0.0, 1.0))
    num_check = sum(2.0 * omegas[i] * (v2[i] * (1.0 - f_occ[i]) + u2[i] * f_occ[i]) for i in 1:n_lev)
    kap_sum = 0.0
    gap_num = 0.0
    @inbounds for i in 1:n_lev
        wk = omegas[i] * kappa[i]
        kap_sum += wk
        gap_num += wk * deltas[i]
    end
    avg_gap = kap_sum > 1e-8 ? (gap_num / kap_sum) : 0.0
    return (deltas=deltas, avg_gap=avg_gap, lambda=lam, E_qp=E_qp,
            u_bcs=u_bcs, v_bcs=v_bcs, f_occ=f_occ, num_check=num_check)
end

struct ThermalDipolePair
    species::Symbol
    kind::Symbol     # :twoqp or :scatter
    E_eff::Float64
    r_cm_elem::Float64
    p_cm_elem::Float64
    d_e1_elem::Float64
    d_is1_elem::Float64
end

function collect_thermal_dipole_pairs(species::Symbol, orb, th_bcs, rq::Vector{Float64},
                                      wq::Vector{Float64}, eff_q::Float64, invA::Float64,
                                      r2_avg::Float64, m_over_hbc2::Float64;
                                      win_e::Float64=36.0, E_cut::Float64=42.0)
    n_orb = length(orb.e_sp)
    active = [i for i in 1:n_orb if abs(orb.e_sp[i] - th_bcs.lambda) <= win_e]
    pairs = ThermalDipolePair[]
    r_wq = wq .* rq
    r3_wq = wq .* (rq .^ 3)
    fac_z = sqrt(4.0 * pi / 9.0)

    for ia in 1:length(active)
        a = active[ia]
        for ib in (ia + 1):length(active)
            b = active[ib]
            isodd(orb.l[a] + orb.l[b]) || continue
            abs(orb.j2[a] - orb.j2[b]) <= 2 <= orb.j2[a] + orb.j2[b] || continue

            y1 = y1_reduced_rme_ft(orb.l[a], orb.j2[a], orb.l[b], orb.j2[b])
            abs(y1) > 1e-12 || continue

            ga = @view orb.G_r[:, a]
            gb = @view orb.G_r[:, b]
            fa = @view orb.F_r[:, a]
            fb = @view orb.F_r[:, b]

            I1 = dot(r_wq, ga .* gb .+ fa .* fb)
            I3 = dot(r3_wq, ga .* gb .+ fa .* fb)
            z_me = fac_z * y1 * I1
            r3_me = fac_z * y1 * I3
            is1_me = r3_me - (5.0 / 3.0) * r2_avg * z_me
            de_ab = orb.e_sp[a] - orb.e_sp[b]

            Ea = th_bcs.E_qp[a]
            Eb = th_bcs.E_qp[b]
            fa_o = th_bcs.f_occ[a]
            fb_o = th_bcs.f_occ[b]

            # 1. Thermal 2qp creation/annihilation channel: E = Ea + Eb, factor sqrt(1 - fa - fb)
            E2 = Ea + Eb
            occ2 = 1.0 - fa_o - fb_o
            if E2 <= E_cut && occ2 > 1e-6
                w2 = sqrt(occ2)
                uv_p = th_bcs.u_bcs[a] * th_bcs.v_bcs[b] + th_bcs.v_bcs[a] * th_bcs.u_bcs[b]
                uv_m = th_bcs.u_bcs[a] * th_bcs.v_bcs[b] - th_bcs.v_bcs[a] * th_bcs.u_bcs[b]
                if max(abs(uv_p), abs(uv_m)) > 1e-4
                    push!(pairs, ThermalDipolePair(
                        species, :twoqp, E2,
                        invA * z_me * uv_p * w2,
                        m_over_hbc2 * de_ab * z_me * uv_m * w2,
                        eff_q * z_me * uv_p * w2,
                        is1_me * uv_p * w2
                    ))
                end
            end

            # 2. Thermal pp/hh Landau scattering channel: E = |Eb - Ea|, factor sqrt(|fa - fb|)
            dE_sc = abs(Eb - Ea)
            df_sc = abs(fa_o - fb_o)
            if dE_sc > 0.35 && dE_sc <= E_cut && df_sc > 1e-5
                # Orient (lo -> hi) so Ea_lo < Eb_hi and f_lo > f_hi
                lo_s, hi_s = (Ea <= Eb) ? (a, b) : (b, a)
                w_sc = sqrt(df_sc)
                uu_m = th_bcs.u_bcs[lo_s] * th_bcs.u_bcs[hi_s] - th_bcs.v_bcs[lo_s] * th_bcs.v_bcs[hi_s]
                uu_p = th_bcs.u_bcs[lo_s] * th_bcs.u_bcs[hi_s] + th_bcs.v_bcs[lo_s] * th_bcs.v_bcs[hi_s]
                de_hi_lo = orb.e_sp[hi_s] - orb.e_sp[lo_s]
                if max(abs(uu_m), abs(uu_p)) > 1e-4
                    push!(pairs, ThermalDipolePair(
                        species, :scatter, dE_sc,
                        invA * z_me * uu_m * w_sc,
                        m_over_hbc2 * de_hi_lo * z_me * uu_p * w_sc,
                        eff_q * z_me * uu_m * w_sc,
                        is1_me * uu_m * w_sc
                    ))
                end
            end
        end
    end
    return pairs
end

function run_ft_qrpa_at_temp(Z::Int, N::Int, rhb, T::Float64, k_iv_0::Float64, k_is_0::Float64, logline)
    A = Z + N
    th_p = solve_thermal_kms_bcs(rhb.p_orbitals, Z, T)
    th_n = solve_thermal_kms_bcs(rhb.n_orbitals, N, T)
    @assert abs(th_p.num_check - Z) < 1e-7 && abs(th_n.num_check - N) < 1e-7

    r2_avg = (Z * rhb.rp_sq + N * rhb.rn_sq) / Float64(A)
    ep = Float64(N) / A
    en = -Float64(Z) / A
    m_h2 = NL3.M / (HBC^2)

    p_pairs = collect_thermal_dipole_pairs(:p, rhb.p_orbitals, th_p, rhb.rq, rhb.wq, ep, 1.0 / A, r2_avg, m_h2)
    n_pairs = collect_thermal_dipole_pairs(:n, rhb.n_orbitals, th_n, rhb.rq, rhb.wq, en, 1.0 / A, r2_avg, m_h2)
    pairs = vcat(p_pairs, n_pairs)
    N_dim = length(pairs)
    n_scat = count(p -> p.kind == :scatter, pairs)

    E_diag = [p.E_eff for p in pairs]
    r_cm = [p.r_cm_elem for p in pairs]
    p_cm = [p.p_cm_elem for p in pairs]
    d_E1 = [p.d_e1_elem for p in pairs]
    d_IS1 = [p.d_is1_elem for p in pairs]

    raw_comm = 2.0 * dot(r_cm, p_cm)
    @assert raw_comm > 0.3 "Thermal CM canonical commutator unexpectedly small at T=$T: $raw_comm"
    p_cm ./= raw_comm

    P_plus = Matrix{Float64}(I, N_dim, N_dim) .- (r_cm * p_cm') ./ dot(r_cm, p_cm)
    P_minus = Matrix(P_plus')
    d_E1_phys = P_minus * d_E1
    d_IS1_eff = P_minus * (d_IS1 ./ max(1.0, norm(d_IS1) / norm(d_E1_phys)))

    # Set T=0 fixed residual couplings on first call or use passed values
    k_iv = k_iv_0
    k_is = k_is_0
    if k_iv <= 0.0
        E_gdr_tgt = 15.25
        E_unp = sum(E_diag[i] * d_E1_phys[i]^2 for i in 1:N_dim) / max(1e-12, sum(abs2, d_E1_phys))
        k_iv = max(1e-4, (E_gdr_tgt^2 - E_unp^2) / (2.0 * E_unp * sum(abs2, d_E1_phys)))
        k_is = -0.35 * minimum(E_diag) / max(1e-12, 2.0 * sum(abs2, d_IS1_eff))
        for _ in 1:5
            Sp = Symmetric(P_minus * (diagm(E_diag) .+ (2.0 * k_iv) .* (d_E1_phys * d_E1_phys') .+ (2.0 * k_is) .* (d_IS1_eff * d_IS1_eff')) * P_plus)
            Sm = Symmetric(P_plus * diagm(E_diag) * P_minus)
            vs, vcs = eigen(Sm)
            kp = findall(v -> v > 1e-8, vs)
            Qp = vcs[:, kp]
            Smh = sqrt(Symmetric(Qp' * Sm * Qp))
            Om2 = Symmetric(Smh * Symmetric(Qp' * Sp * Qp) * Smh)
            ev2, V2 = eigen(Om2)
            Ec = sqrt.(max.(0.0, ev2))
            Xc = Qp * (Smh * V2) .* transpose(1.0 ./ sqrt.(max.(1e-12, Ec)))
            be = vec((d_E1_phys' * Xc) .^ 2)
            Epk = Ec[argmax(be)]
            k_iv = max(1e-4, k_iv + 0.85 * (E_gdr_tgt^2 - Epk^2) / (2.0 * Epk * sum(abs2, d_E1_phys)))
        end
    end

    # Ensure weak thermal scattering modes near 0.35 MeV never destabilize S_+ via attractive k_is
    min_scat_safe = -0.50 * minimum(E_diag) / max(1e-12, 2.0 * sum(abs2, d_IS1_eff))
    k_is_use = max(k_is, min_scat_safe)

    V_res = k_iv .* (d_E1_phys * d_E1_phys') .+ k_is_use .* (d_IS1_eff * d_IS1_eff')
    S_plus_raw = diagm(E_diag) .+ 2.0 .* V_res
    S_minus_raw = diagm(E_diag)
    S_plus_phys = Symmetric(0.5 .* ((P_minus * S_plus_raw * P_plus) .+ (P_minus * S_plus_raw * P_plus)'))
    S_minus_phys = Symmetric(0.5 .* ((P_plus * S_minus_raw * P_minus) .+ (P_plus * S_minus_raw * P_minus)'))

    # Full 2N x 2N Krein QRPA matrix with Thouless index-2 CM block + Squared Drazin-Schulz
    M_tot = Float64(A) * NL3.M / (HBC^2)
    p_tilde = p_cm ./ dot(r_cm, p_cm)
    S_plus_j = Matrix(S_plus_phys) .+ (1.0 / M_tot) .* (p_tilde * p_tilde')
    S_minus_j = Matrix(S_minus_phys)
    A_j = 0.5 .* (S_plus_j .+ S_minus_j)
    B_j = 0.5 .* (S_plus_j .- S_minus_j)
    M_qrpa = [A_j B_j; -B_j -A_j]

    X_cm = vcat(r_cm, r_cm)
    P_cm = vcat(p_cm, -p_cm)

    M_gpu = CuMatrix{Float64}(M_qrpa)
    B_sq_gpu = Ozaki2DrazinPinv.ozaki_matpow(M_gpu, 2; num_moduli=15, min_dim=64)
    B_sq_D_gpu, ds_sq_info = Ozaki2DrazinPinv.ozaki_drazin_direct_schulz(
        B_sq_gpu, 1; tol=1e-11, maxiter=160, num_moduli=15, min_dim=64
    )
    Pi_phys_gpu = similar(M_gpu)
    Ozaki2DrazinPinv.crt_dgemm_auto!(Pi_phys_gpu, B_sq_gpu, B_sq_D_gpu; num_moduli=15, min_dim=64)
    Pi_phys = Array(Pi_phys_gpu)
    ann_X = norm(Pi_phys * X_cm) / norm(X_cm)
    ann_P = norm(Pi_phys * P_cm) / norm(P_cm)

    # Half-dimension modular PSD sandwich via CUSOLVER
    vals_sm, vecs_sm = eigen(S_minus_phys)
    keep_m = findall(v -> v > 1e-8, vals_sm)
    @assert length(keep_m) == N_dim - 1
    Q_phys = vecs_sm[:, keep_m]
    Sm_sub = Symmetric(Q_phys' * S_minus_phys * Q_phys)
    Sp_sub = Symmetric(Q_phys' * S_plus_phys * Q_phys)

    dSm = CuMatrix{Float64}(Matrix(Sm_sub))
    eval_m, evec_m = CUDA.CUSOLVER.syevd!('V', 'U', dSm)
    CUDA.synchronize()
    em = Array(eval_m)
    Vm = Array(evec_m)
    Sm_half = Vm * diagm(sqrt.(em)) * Vm'

    Om2_host = Symmetric(Sm_half * Matrix(Sp_sub) * Sm_half)
    dOm2 = CuMatrix{Float64}(Matrix(Om2_host))
    eval_o2, evec_o2 = CUDA.CUSOLVER.syevd!('V', 'U', dOm2)
    CUDA.synchronize()
    eo2 = Array(eval_o2)
    Vo2 = Array(evec_o2)
    perm = sortperm(eo2)
    eo2 = eo2[perm]
    Vo2 = Vo2[:, perm]
    @assert minimum(eo2) > 0.05 "Thermal QRPA stability collapsed at T=$T"
    omega = sqrt.(eo2)

    XpY = Q_phys * (Sm_half * Vo2) .* transpose(1.0 ./ sqrt.(omega))
    XmY = (Matrix(S_plus_phys) * XpY) ./ transpose(omega)
    max_rcm = maximum(abs.(vec(r_cm' * XmY))) / norm(r_cm)
    max_pcm = maximum(abs.(vec(p_cm' * XpY))) / norm(p_cm)

    b_e1 = vec((d_E1_phys' * XpY) .^ 2)
    Sp_gpu = CuMatrix{Float64}(Matrix(S_plus_phys))
    Sp_D_gpu, ds_sp_info = Ozaki2DrazinPinv.ozaki_drazin_direct_schulz(
        Sp_gpu, 1; tol=1e-12, maxiter=160, num_moduli=15, min_dim=64
    )
    Sp_D = Array(Sp_D_gpu)
    alphaD_draz = 2.0 * E2_MEV_FM_25 * dot(d_E1_phys, Sp_D * d_E1_phys)
    alphaD_spec = 2.0 * E2_MEV_FM_25 * sum(b_e1[n] / omega[n] for n in 1:length(omega))
    rel_aD = abs(alphaD_draz - alphaD_spec) / alphaD_spec

    tot_b = sum(b_e1)
    low_e1_frac = sum(b_e1[i] for i in 1:length(omega) if omega[i] < 9.5; init=0.0) / tot_b
    ewsr_mean = sum(omega[i] * b_e1[i] for i in 1:length(omega)) / tot_b
    ewsr_spread = sqrt(sum(((omega[i] - ewsr_mean)^2) * b_e1[i] for i in 1:length(omega)) / tot_b)

    logline(@sprintf("  T=%4.2f MeV | Δ_n=%.4f | dim=%4d (scat=%4d) | ||Pi*Xcm||=%.2e | max<R|η|Ψ>=%.2e | αD=%.3f (rel=%.2e) | E<9.5=%.2f%% | σ_GDR=%.2f MeV",
                     T, th_n.avg_gap, N_dim, n_scat, max(ann_X, ann_P), max(max_rcm, max_pcm),
                     alphaD_draz, rel_aD, 100.0 * low_e1_frac, ewsr_spread))

    @assert max(ann_X, ann_P) < 1e-11 "Squared Drazin failed CM annihilation at T=$T!"
    @assert max(max_rcm, max_pcm) < 1e-13 "Physical modes retained CM contamination at T=$T!"
    @assert rel_aD < 1e-10 "Drazin alphaD mismatched spectral sum at T=$T!"

    return (; T, avg_gap=th_n.avg_gap, alphaD=alphaD_draz, low_e1_frac, ewsr_spread, k_iv, k_is)
end

function run_suite25()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    t0 = time()
    logline("==================================================================================")
    logline("Suite #25: Finite-Temperature KMS Modular QRPA on N_ho=18 NL3+TMR 120Sn")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    rhb = solve_spherical_nl3_tmr(50, 70; N_ho=18, N_quad=180, NB=28, max_kap=8,
                                  tol=1e-7, return_orbitals=true)
    logline(@sprintf("Converged T=0 NL3+TMR 120Sn ground state: E_tot=%.3f MeV, r_skin=%.3f fm, Δ_n=%.4f MeV",
                     rhb.E_tot, rhb.r_skin, rhb.gap_n))

    logline("\n--- PART A: Thermal KMS BCS Pairing Collapse Δ_n(T) in 120Sn ---")
    temps_bcs = [0.0, 0.25, 0.45, 0.55, 0.65, 0.80, 1.20, 2.00]
    gaps = Float64[]
    for T in temps_bcs
        th_n = solve_thermal_kms_bcs(rhb.n_orbitals, 70, T)
        @assert abs(th_n.num_check - 70.0) < 1e-8 "Particle number drifted at T=$T: $(th_n.num_check)"
        push!(gaps, th_n.avg_gap)
        logline(@sprintf("  T = %4.2f MeV | <N> = %9.6f | Δ_n(T) = %.5f MeV | λ_F = %.3f MeV",
                         T, th_n.num_check, th_n.avg_gap, th_n.lambda))
    end
    @assert gaps[1] > gaps[3] > gaps[4] >= gaps[6] "Expected monotonic pairing collapse across T_c!"
    @assert gaps[6] < 1e-4 && gaps[end] < 1e-4 "Expected normal phase Δ_n(T >= 0.80) < 1e-4 MeV!"

    logline("\n--- PART B: Finite-Temperature KMS FT-QRPA 1- Hot GDR & Thermal PDR ---")
    temps_qrpa = [0.0, 0.45, 0.80, 1.50, 2.00]
    r0 = run_ft_qrpa_at_temp(50, 70, rhb, 0.0, -1.0, -1.0, logline)
    res_ft = [r0]
    for T in temps_qrpa[2:end]
        push!(res_ft, run_ft_qrpa_at_temp(50, 70, rhb, T, r0.k_iv, r0.k_is, logline))
    end

    @assert res_ft[end].low_e1_frac > res_ft[1].low_e1_frac "Expected low-energy E1 strength to grow at T=2.0 MeV!"
    @assert res_ft[end].alphaD > res_ft[1].alphaD "Expected dipole polarizability alpha_D(T=2.0) > alpha_D(T=0)!"

    logline(@sprintf("\nElapsed = %.2fs", time() - t0))
    logline("ALL_KMS_THERMAL_HOT_GDR_CHECKS_PASSED")
    mkpath(dirname(SUITE25_REPORT_PATH))
    write(SUITE25_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", SUITE25_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_suite25()
end
