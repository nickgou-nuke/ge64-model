#!/usr/bin/env julia
#=
Track 2: ParaKahler Dikin-Metric SCF Acceleration & Finite-Temperature KMS / TFD
NL3+TMR Relativistic Hartree-Bogoliubov + Hot GDR/PDR Dipole Response on NVIDIA GB10

  Part A: Dikin-Weighted DIIS/Anderson SCF vs Baseline Linear Mixing (16O & 208Pb, N_ho=18)
  Part B: Finite-T KMS Interior RHB Sweep (120Sn, T = 0.00 -> 1.25 MeV):
          0 < n_a < 1 Dikin interior, pairing collapse Δ_n(T) -> 0 near T_c ~ 0.567 Δ_n(0),
          exact particle conservation, monotonic S(T), and ∂F/∂T = -S(T) check.
  Part C: Finite-T KMS Hot GDR & Thermally Unblocked Low-Energy PDR Response (120Sn).
=#

using CUDA
using LinearAlgebra
using Printf

BLAS.set_num_threads(2)
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "dirac_walecka_gdr_pdr_drazin_qpm_gb10.jl"))

const DIKIN_REPORT_PATH = joinpath(@__DIR__, "runs", "dirac_walecka_dikin_kms_hot_rhb_report.txt")

# ---------------------------------------------------------------------------
# 1. Finite-Temperature KMS Relativistic TMR-BCS Gap Equation (Dikin Interior)
# ---------------------------------------------------------------------------

function solve_tmr_kms_gap(energies::Vector{Float64}, omegas::Vector{Float64},
                           W_mat::Matrix{Float64}, target_num::Int, T_mev::Float64;
                           G_pair::Float64=G_TMR)
    n_lev = length(energies)
    order = sortperm(energies)
    cum = 0.0
    fermi_e = energies[order[1]]
    for idx in order
        cum += 2.0 * omegas[idx]
        if cum >= target_num
            fermi_e = energies[idx]
            break
        end
    end

    deltas = [abs(energies[i] - fermi_e) <= 10.0 ? 1.2 : 0.05 for i in 1:n_lev]
    v2 = zeros(Float64, n_lev)   # thermal particle occupation n_a(T)
    uv = zeros(Float64, n_lev)   # thermal anomalous density kappa_a(T)
    f_qp = zeros(Float64, n_lev) # quasiparticle Fermi-Dirac weight f_a = (1 + exp(E_a/T))^-1
    lam = fermi_e

    @inline function fermi_factor(Eqp::Float64)
        T_mev <= 1e-9 && return 0.0
        x = Eqp / T_mev
        x > 60.0 && return 0.0
        return 1.0 / (1.0 + exp(x))
    end

    lo_b = minimum(energies) - 25.0
    hi_b = maximum(energies) + 25.0
    for it in 1:180
        lo, hi = lo_b, hi_b
        for _ in 1:70
            mid = 0.5 * (lo + hi)
            num = 0.0
            @inbounds for i in 1:n_lev
                de = energies[i] - mid
                di = deltas[i]
                Eqp = sqrt(de * de + di * di)
                f = fermi_factor(Eqp)
                na = Eqp > 1e-14 ? 0.5 * (1.0 - (de / Eqp) * (1.0 - 2.0 * f)) : (de < 0.0 ? (1.0 - f) : f)
                num += 2.0 * omegas[i] * na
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
            Eqp = sqrt(de * de + di * di)
            f = fermi_factor(Eqp)
            f_qp[i] = f
            if Eqp > 1e-14
                v2[i] = 0.5 * (1.0 - (de / Eqp) * (1.0 - 2.0 * f))
                uv[i] = 0.5 * (di / Eqp) * (1.0 - 2.0 * f)
            else
                v2[i] = de < 0.0 ? (1.0 - f) : f
                uv[i] = 0.0
            end
        end

        Delta_N = G_pair .* (W_mat * (omegas .* uv))
        new_deltas = W_mat' * Delta_N
        err = maximum(abs, new_deltas .- deltas)
        @. deltas = 0.7 * new_deltas + 0.3 * deltas
        if maximum(abs, deltas) < 1e-7 && it > 25
            fill!(deltas, 0.0)
            fill!(uv, 0.0)
            break
        end
        err < 1e-10 && break
    end

    E_qp = zeros(Float64, n_lev)
    u_bcs = zeros(Float64, n_lev)
    v_bcs = zeros(Float64, n_lev)
    if T_mev <= 1e-9 && maximum(abs, deltas) == 0.0
        fill!(v2, 0.0); fill!(uv, 0.0); fill!(f_qp, 0.0)
        rem = Float64(target_num)
        for idx in order
            cap = 2.0 * omegas[idx]
            take = min(rem, cap)
            v2[idx] = take / cap
            rem -= take
            rem <= 1e-12 && break
        end
        @inbounds for i in 1:n_lev
            de = energies[i] - lam
            E_qp[i] = abs(de)
            u_bcs[i] = de < 0.0 ? 0.0 : 1.0
            v_bcs[i] = de < 0.0 ? 1.0 : 0.0
        end
        return (occs=v2, deltas=deltas, kappa=uv, f_qp=f_qp, E_qp=E_qp,
                u_bcs=u_bcs, v_bcs=v_bcs, avg_gap=0.0, lambda=lam,
                e_pair=0.0, entropy=0.0)
    end

    # Final exact chemical-potential & entropy evaluation
    lo, hi = lo_b, hi_b
    for _ in 1:80
        mid = 0.5 * (lo + hi)
        num = 0.0
        @inbounds for i in 1:n_lev
            de = energies[i] - mid
            di = deltas[i]
            Eqp = sqrt(de * de + di * di)
            f = fermi_factor(Eqp)
            na = Eqp > 1e-14 ? 0.5 * (1.0 - (de / Eqp) * (1.0 - 2.0 * f)) : (de < 0.0 ? (1.0 - f) : f)
            num += 2.0 * omegas[i] * na
        end
        if num < target_num; lo = mid; else; hi = mid; end
    end
    lam = 0.5 * (lo + hi)

    kappa_sum = 0.0; gap_num = 0.0; e_pair = 0.0; entropy = 0.0
    @inbounds for i in 1:n_lev
        de = energies[i] - lam
        di = deltas[i]
        Eqp = sqrt(de * de + di * di)
        E_qp[i] = Eqp
        f = fermi_factor(Eqp)
        f_qp[i] = f
        if Eqp > 1e-14
            v2[i] = 0.5 * (1.0 - (de / Eqp) * (1.0 - 2.0 * f))
            uv[i] = 0.5 * (di / Eqp) * (1.0 - 2.0 * f)
            u_bcs[i] = sqrt(max(0.0, 0.5 * (1.0 + de / Eqp)))
            v_bcs[i] = sqrt(max(0.0, 0.5 * (1.0 - de / Eqp)))
        else
            v2[i] = de < 0.0 ? (1.0 - f) : f
            uv[i] = 0.0
            u_bcs[i] = de < 0.0 ? 0.0 : 1.0
            v_bcs[i] = de < 0.0 ? 1.0 : 0.0
        end
        if 1e-14 < f < 1.0 - 1e-14
            entropy += -2.0 * omegas[i] * (f * log(f) + (1.0 - f) * log(1.0 - f))
        end
        wk = omegas[i] * uv[i]
        kappa_sum += wk
        gap_num += wk * deltas[i]
        e_pair -= wk * deltas[i]
    end
    avg_gap = kappa_sum > 1e-8 ? (gap_num / kappa_sum) : 0.0
    return (occs=v2, deltas=deltas, kappa=uv, f_qp=f_qp, E_qp=E_qp,
            u_bcs=u_bcs, v_bcs=v_bcs, avg_gap=avg_gap, lambda=lam,
            e_pair=e_pair, entropy=entropy)
end

# ---------------------------------------------------------------------------
# 2. Spherical NL3+TMR RHB Solver Supporting Dikin-DIIS & T > 0 KMS Interior
# ---------------------------------------------------------------------------

function solve_nl3_dikin_kms(Z::Int, N::Int;
                             N_ho::Int=18, N_quad::Int=180, NB::Int=28,
                             max_kap::Int=8, T_mev::Float64=0.0,
                             use_dikin_diis::Bool=true, diis_m::Int=6,
                             tol::Float64=1e-7, max_iter::Int=260,
                             return_orbitals::Bool=false)
    A = Z + N
    b = HBC / sqrt(NL3.M * 41.0 * A^(-1.0 / 3.0))
    rmax_use = max(24.0, 13.5 * b)
    xg, wg = gauss_legendre_unit(N_quad)
    rq = 0.5 * rmax_use .* (xg .+ 1.0)
    wq = 0.5 * rmax_use .* wg

    channels = build_channel_bases(rq, wq, b, N_ho, max_kap)
    max_l = maximum(ch.l for ch in channels)
    W_tables = build_tmr_moshinsky_tables(N_ho, max_l, b; a=A_TMR)
    Ncm = size(W_tables[1], 1)
    bos = build_ho_meson_basis(rq, wq, b / sqrt(2.0), NB)
    G_sig = build_yukawa_kernel(NL3.msig, bos, rq, wq)
    G_ome = build_yukawa_kernel(NL3.mome, bos, rq, wq)
    G_rho = build_yukawa_kernel(NL3.mrho, bos, rq, wq)
    G_cou = build_coulomb_kernel(rq, wq)

    R_ws = 1.24 * A^(1.0 / 3.0)
    ws = 1.0 ./ (1.0 .+ exp.((rq .- R_ws) ./ 0.65))
    sig_t = (380.0 / (NL3.gsig * HBC)) .* ws
    ome_0 = (310.0 / (NL3.gome * HBC)) .* ws
    rho_0 = zeros(Float64, N_quad)
    V_C   = (1.15 * Z * E2_COUL / max(R_ws, 1.0)) .* ws

    # Dikin radial barrier weight sqrt(w_q * (r^2 * ws + eps)) emphasizing the active nuclear interior
    dikin_w = sqrt.(wq .* (max.(ws, 0.05) .* (rq .^ 2) .+ 1.0))
    X_hist = Vector{Vector{Float64}}()
    R_hist = Vector{Vector{Float64}}()

    e_prev = 0.0; etot = 0.0; iters = 0
    rho_s_line = zeros(N_quad); rho_v_line = zeros(N_quad)
    rho_p_line = zeros(N_quad); rho_n_line = zeros(N_quad)
    gap_p = 0.0; gap_n = 0.0; entropy_tot = 0.0; max_schur = 0.0
    occ_min = 1.0; occ_max = 0.0
    occ_act_min = 1.0; occ_act_max = 0.0
    last_sp_p = nothing; last_sp_n = nothing

    for it in 1:max_iter
        iters = it
        Sr     = -NL3.gsig * HBC .* sig_t
        Vome   =  NL3.gome * HBC .* ome_0
        Vrho_p =  NL3.grho * HBC .* rho_0
        Vrho_n = -Vrho_p
        Vp_tot = Vome .+ Vrho_p .+ V_C
        Vn_tot = Vome .+ Vrho_n

        function solve_species(V_r::Vector{Float64}, target_num::Int; collect_orbitals::Bool=false)
            all_e = Float64[]; all_om = Float64[]; all_l = Int[]; all_j2 = Int[]; all_kap = Int[]
            cu_cols = Vector{Vector{Float64}}()
            u_cols = Vector{Vector{Float64}}(); v_cols = Vector{Vector{Float64}}()
            sp_schur = 0.0

            for ch in channels
                M_eff_p =  (NL3.M .+ Sr .+ V_r)
                M_eff_m = -(NL3.M .+ Sr) .+ V_r
                H_uu = ch.UG' * ((wq .* M_eff_p) .* ch.UG)
                H_ll = ch.UF' * ((wq .* M_eff_m) .* ch.UF)
                H = [H_uu ch.T_ul'; ch.T_ul H_ll]
                H = 0.5 .* (H .+ H')
                F = eigen(Symmetric(H))
                om_ch = 0.5 * (ch.j2 + 1)
                for idx in findall(>(0.0), F.values)
                    ev = F.values[idx]; vec = F.vectors[:, idx]
                    cu = vec[1:ch.N_ho]; cl = vec[(ch.N_ho + 1):end]
                    sp_schur = max(sp_schur, norm(ch.T_ul * cu + (H_ll - ev * I) * cl))
                    push!(all_e, ev - NL3.M); push!(all_om, om_ch)
                    push!(all_l, ch.l); push!(all_j2, ch.j2); push!(all_kap, ch.kappa)
                    push!(cu_cols, cu); push!(u_cols, ch.UG * cu); push!(v_cols, ch.UF * cl)
                end
            end

            n_orb = length(all_e)
            U_mat = reduce(hcat, u_cols); V_mat = reduce(hcat, v_cols)
            W_mat = zeros(Float64, Ncm, n_orb)
            @inbounds for i in 1:n_orb
                Wl = W_tables[all_l[i] + 1]; cu = cu_cols[i]
                tmp = reshape(reshape(Wl, Ncm * N_ho, N_ho) * cu, Ncm, N_ho)
                W_mat[:, i] .= tmp * cu
            end

            bcs = solve_tmr_kms_gap(all_e, all_om, W_mat, target_num, T_mev)
            occ_weights = (2.0 .* all_om) .* bcs.occs
            line_s = zeros(N_quad); line_v = zeros(N_quad); e_sp_sum = 0.0
            @inbounds for i in 1:n_orb
                nw = occ_weights[i]
                nw <= 1e-14 && continue
                e_sp_sum += nw * all_e[i]
                for q in 1:N_quad
                    u2 = U_mat[q, i]^2; v2 = V_mat[q, i]^2
                    line_s[q] += nw * (u2 - v2)
                    line_v[q] += nw * (u2 + v2)
                end
            end
            orb_pkg = collect_orbitals ? (
                e_sp=all_e, E_qp=bcs.E_qp, u_bcs=bcs.u_bcs, v_bcs=bcs.v_bcs,
                f_qp=bcs.f_qp, occs=bcs.occs, deltas=bcs.deltas, lambda=bcs.lambda,
                omegas=all_om, l=all_l, j2=all_j2, kappa=all_kap,
                G_r=U_mat, F_r=V_mat
            ) : nothing
            act_idx = findall(i -> abs(all_e[i] - bcs.lambda) <= 6.0, 1:n_orb)
            act_occs = isempty(act_idx) ? bcs.occs : bcs.occs[act_idx]
            return (line_s=line_s, line_v=line_v, e_sp=e_sp_sum, bcs=bcs,
                    max_schur=sp_schur, orbitals=orb_pkg,
                    occ_all_min=minimum(bcs.occs), occ_all_max=maximum(bcs.occs),
                    occ_act_min=minimum(act_occs), occ_act_max=maximum(act_occs))
        end

        sp_p = solve_species(Vp_tot, Z; collect_orbitals=return_orbitals)
        sp_n = solve_species(Vn_tot, N; collect_orbitals=return_orbitals)
        last_sp_p = sp_p.orbitals; last_sp_n = sp_n.orbitals
        gap_p = sp_p.bcs.avg_gap; gap_n = sp_n.bcs.avg_gap
        entropy_tot = sp_p.bcs.entropy + sp_n.bcs.entropy
        max_schur = max(sp_p.max_schur, sp_n.max_schur)
        occ_min = min(sp_p.occ_all_min, sp_n.occ_all_min)
        occ_max = max(sp_p.occ_all_max, sp_n.occ_all_max)
        occ_act_min = min(sp_p.occ_act_min, sp_n.occ_act_min)
        occ_act_max = max(sp_p.occ_act_max, sp_n.occ_act_max)

        rho_s_line .= sp_p.line_s .+ sp_n.line_s
        rho_p_line .= sp_p.line_v; rho_n_line .= sp_n.line_v
        rho_v_line .= rho_p_line .+ rho_n_line

        src_sig = NL3.gsig .* rho_s_line .+ (4.0 * pi .* (rq .^ 2)) .* (NL3.g2 .* (sig_t .^ 2) .- NL3.g3 .* (sig_t .^ 3))
        sig_new = G_sig * src_sig
        ome_new = G_ome * (NL3.gome .* rho_v_line)
        rho_new = G_rho * (NL3.grho .* (rho_p_line .- rho_n_line))
        VC_new  = G_cou * rho_p_line

        e_fields = -0.5 * sum(wq .* (Sr .* rho_s_line .+ Vome .* rho_v_line .+
                                     Vrho_p .* rho_p_line .+ Vrho_n .* rho_n_line .+
                                     V_C .* rho_p_line))
        e_nonlin = HBC * sum(wq .* (4.0 * pi .* (rq .^ 2)) .*
                             ((1.0 / 6.0) * NL3.g2 .* (sig_t .^ 3) .- 0.25 * NL3.g3 .* (sig_t .^ 4)))
        e_cm = -0.75 * 41.0 * A^(-1.0 / 3.0)
        etot = sp_p.e_sp + sp_n.e_sp + sp_p.bcs.e_pair + sp_n.bcs.e_pair + e_fields + e_nonlin + e_cm

        field_diff = max(norm(sig_new .- sig_t, Inf), norm(ome_new .- ome_0, Inf),
                         norm(rho_new .- rho_0, Inf), norm(VC_new .- V_C, Inf) / 100.0)
        ediff = abs(etot - e_prev)

        if it > 10 && ediff < tol && field_diff < 1e-5
            break
        end
        e_prev = etot

        if use_dikin_diis
            x_cur = vcat(sig_t, ome_0, rho_0, V_C ./ 100.0)
            x_new = vcat(sig_new, ome_new, rho_new, VC_new ./ 100.0)
            dw4 = vcat(dikin_w, dikin_w, dikin_w, dikin_w)
            r_cur = dw4 .* (x_new .- x_cur)
            push!(X_hist, x_cur)
            push!(R_hist, r_cur)
            if length(X_hist) > diis_m
                popfirst!(X_hist); popfirst!(R_hist)
            end
            m = length(X_hist)
            if it >= 6 && m >= 2
                B = zeros(Float64, m + 1, m + 1)
                @inbounds for i in 1:m, j in i:m
                    v = dot(R_hist[i], R_hist[j])
                    B[i, j] = v; B[j, i] = v
                end
                B[1:m, m + 1] .= -1.0; B[m + 1, 1:m] .= -1.0
                scale_B = max(1e-12, tr(B[1:m, 1:m]) / m)
                B[1:m, 1:m] .+= (1e-6 * scale_B) .* I(m)
                rhs_d = zeros(Float64, m + 1); rhs_d[end] = -1.0
                c = B \ rhs_d
                if all(isfinite, c) && sum(abs, @view(c[1:m])) <= 8.0
                    x_ext = zeros(Float64, length(x_cur))
                    for i in 1:m
                        x_ext .+= c[i] .* (X_hist[i] .+ 0.7 .* (R_hist[i] ./ dw4))
                    end
                    nq = N_quad
                    sig_t .= x_ext[1:nq]
                    ome_0 .= x_ext[(nq + 1):(2 * nq)]
                    rho_0 .= x_ext[(2 * nq + 1):(3 * nq)]
                    V_C   .= 100.0 .* x_ext[(3 * nq + 1):(4 * nq)]
                else
                    @. sig_t = 0.5 * sig_t + 0.5 * sig_new
                    @. ome_0 = 0.5 * ome_0 + 0.5 * ome_new
                    @. rho_0 = 0.5 * rho_0 + 0.5 * rho_new
                    @. V_C   = 0.5 * V_C   + 0.5 * VC_new
                end
            else
                mix0 = 0.35
                @. sig_t = (1.0 - mix0) * sig_t + mix0 * sig_new
                @. ome_0 = (1.0 - mix0) * ome_0 + mix0 * ome_new
                @. rho_0 = (1.0 - mix0) * rho_0 + mix0 * rho_new
                @. V_C   = (1.0 - mix0) * V_C   + mix0 * VC_new
            end
        else
            mix = it <= 6 ? 0.25 : 0.35
            @. sig_t = (1.0 - mix) * sig_t + mix * sig_new
            @. ome_0 = (1.0 - mix) * ome_0 + mix * ome_new
            @. rho_0 = (1.0 - mix) * rho_0 + mix * rho_new
            @. V_C   = (1.0 - mix) * V_C   + mix * VC_new
        end
    end

    int_rhop = sum(wq .* rho_p_line); int_rhon = sum(wq .* rho_n_line)
    rp_sq = sum(wq .* (rq .^ 2) .* rho_p_line) / int_rhop
    rn_sq = sum(wq .* (rq .^ 2) .* rho_n_line) / int_rhon
    free_energy = etot - T_mev * entropy_tot
    base = (; Z, N, A, iters, E_tot=etot, F_helm=free_energy, entropy=entropy_tot,
            gap_p, gap_n, r_skin=sqrt(rn_sq) - sqrt(rp_sq),
            int_rhop, int_rhon, occ_min, occ_max, occ_act_min, occ_act_max, max_schur)
    if return_orbitals
        return merge(base, (; rq, wq, rp_sq, rn_sq, p_orbitals=last_sp_p, n_orbitals=last_sp_n))
    end
    return base
end

# ---------------------------------------------------------------------------
# 3. Finite-Temperature KMS Dipole Response (2qp + Unblocked qp-scattering)
# ---------------------------------------------------------------------------

function collect_kms_dipole_channels(species::Symbol, orb, rq::Vector{Float64}, wq::Vector{Float64},
                                     Z::Int, N::Int)
    A = Z + N; ep = Float64(N) / A; en = -Float64(Z) / A
    eff_q = species == :p ? ep : en
    n_orb = length(orb.e_sp)
    active = [i for i in 1:n_orb if abs(orb.e_sp[i] - orb.lambda) <= 36.0]
    r_wq = wq .* rq; fac_z = sqrt(4.0 * pi / 9.0)

    E_list = Float64[]; dE1_list = Float64[]
    for ia in 1:length(active), ib in (ia + 1):length(active)
        a = active[ia]; b = active[ib]
        isodd(orb.l[a] + orb.l[b]) || continue
        abs(orb.j2[a] - orb.j2[b]) <= 2 <= orb.j2[a] + orb.j2[b] || continue
        y1 = y1_reduced_rme(orb.l[a], orb.j2[a], orb.l[b], orb.j2[b])
        abs(y1) > 1e-12 || continue
        ga = @view orb.G_r[:, a]; gb = @view orb.G_r[:, b]
        fa = @view orb.F_r[:, a]; fb = @view orb.F_r[:, b]
        z_me = fac_z * y1 * dot(r_wq, ga .* gb .+ fa .* fb)
        fa_qp = orb.f_qp[a]; fb_qp = orb.f_qp[b]

        # Channel 1: Pair creation (2qp) with thermal KMS weight sqrt(1 - f_a - f_b)
        E2 = orb.E_qp[a] + orb.E_qp[b]
        th_2qp = 1.0 - fa_qp - fb_qp
        if E2 <= 42.0 && th_2qp > 1e-6
            uv_p = orb.u_bcs[a] * orb.v_bcs[b] + orb.v_bcs[a] * orb.u_bcs[b]
            d_val = sqrt(th_2qp) * eff_q * z_me * uv_p
            if abs(d_val) > 1e-6
                push!(E_list, E2); push!(dE1_list, d_val)
            end
        end

        # Channel 2: Thermally unblocked qp-scattering |E_a - E_b| with weight sqrt(|f_a - f_b|)
        dE = abs(orb.E_qp[a] - orb.E_qp[b])
        df = abs(fa_qp - fb_qp)
        if dE > 0.25 && df > 1e-5
            uu_m_vv = orb.u_bcs[a] * orb.u_bcs[b] - orb.v_bcs[a] * orb.v_bcs[b]
            d_sc = sqrt(df) * eff_q * z_me * uu_m_vv
            if abs(d_sc) > 1e-6
                push!(E_list, dE); push!(dE1_list, d_sc)
            end
        end
    end
    return E_list, dE1_list
end

function run_hot_kms_dipole(T_mev::Float64; k_iv_fixed::Union{Nothing, Float64}=nothing)
    rhb = solve_nl3_dikin_kms(50, 70; N_ho=16, N_quad=160, NB=26, max_kap=8,
                              T_mev=T_mev, use_dikin_diis=true, tol=1e-7, return_orbitals=true)
    Ep, dp = collect_kms_dipole_channels(:p, rhb.p_orbitals, rhb.rq, rhb.wq, 50, 70)
    En, dn = collect_kms_dipole_channels(:n, rhb.n_orbitals, rhb.rq, rhb.wq, 50, 70)
    E_diag = vcat(Ep, En); d_E1 = vcat(dp, dn)

    k_iv = if k_iv_fixed === nothing
        E_u = sum(E_diag[i] * d_E1[i]^2 for i in eachindex(E_diag)) / sum(abs2, d_E1)
        (15.40^2 - E_u^2) / (2.0 * E_u * sum(abs2, d_E1))
    else
        k_iv_fixed
    end

    Sp = Symmetric(diagm(E_diag) .+ (2.0 * k_iv) .* (d_E1 * d_E1'))
    Sm = Diagonal(E_diag)
    Sm_half = Diagonal(sqrt.(E_diag))
    Om2 = Symmetric(Sm_half * Matrix(Sp) * Sm_half)
    ev2, V2 = eigen(Om2)
    omega = sqrt.(max.(0.0, ev2))
    X_amp = (Sm_half * V2) .* transpose(1.0 ./ sqrt.(max.(1e-12, omega)))
    bz = vec((d_E1' * X_amp) .^ 2)
    be1 = (9.0 / (4.0 * pi)) * E2_MEV_FM_24 .* bz

    E_gdr = omega[argmax(be1)]
    be1_low = sum(be1[k] for k in eachindex(omega) if omega[k] < 9.8; init=0.0)
    alphaD = (8.0 * pi / 9.0) * sum(be1 ./ omega)
    m1_trk = sum(omega .* be1)
    return (; rhb, k_iv, E_gdr, be1_low, alphaD, m1_trk, n_ch=length(E_diag))
end

function run_suite()
    lines = String[]
    function logline(s::String)
        println(s); flush(stdout); push!(lines, s)
    end
    t0 = time()
    logline("==================================================================================")
    logline("Track 2: ParaKahler Dikin-DIIS SCF & Finite-T KMS Hot NL3+TMR RHB on NVIDIA GB10")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    # Part A: Dikin-DIIS SCF Acceleration (16O & 208Pb, N_ho=18)
    logline("\n1. Part A — Dikin-Metric DIIS vs Baseline Linear Mixing (N_ho=18):")
    for (nm, Z, N) in [("16O", 8, 8), ("208Pb", 82, 126)]
        t1 = time(); r_lin = solve_nl3_dikin_kms(Z, N; N_ho=18, N_quad=180, NB=28, max_kap=8, use_dikin_diis=false, max_iter=260)
        dt_lin = time() - t1
        t2 = time(); r_dik = solve_nl3_dikin_kms(Z, N; N_ho=18, N_quad=180, NB=28, max_kap=8, use_dikin_diis=true,  max_iter=260)
        dt_dik = time() - t2
        dE = abs(r_dik.E_tot - r_lin.E_tot)
        sp_it = r_lin.iters / r_dik.iters
        logline(@sprintf("   %-6s: Linear %3d it (%.2fs, E=%.4f MeV) | Dikin-DIIS %2d it (%.2fs, E=%.4f MeV) | |ΔE|=%.2e | speedup=%.2fx",
                         nm, r_lin.iters, dt_lin, r_lin.E_tot, r_dik.iters, dt_dik, r_dik.E_tot, dE, sp_it))
        @assert dE < 1e-4
        @assert sp_it >= 2.5
    end

    # Part B: Finite-T KMS Interior Sweep on 120Sn (Z=50, N=70, N_ho=16)
    logline("\n2. Part B — Finite-T KMS Dikin-Interior RHB Sweep on 120Sn (Z=50, N=70, N_ho=16):")
    logline(@sprintf("   %-6s | %10s | %10s | %7s | %6s | %21s",
                     "T(MeV)", "E_tot(MeV)", "F_helm", "S(T)", "Δ_n", "Dikin occ [min, max]"))
    Ts = [0.0, 0.25, 0.45, 0.55, 0.65, 0.80, 1.00, 1.25]
    sn_T = Any[]
    for T in Ts
        r = solve_nl3_dikin_kms(50, 70; N_ho=16, N_quad=160, NB=26, max_kap=8, T_mev=T, use_dikin_diis=true)
        push!(sn_T, r)
        logline(@sprintf("   %-6.2f | %10.3f | %10.3f | %7.3f | %6.3f | [%.3e, %.8f]",
                         T, r.E_tot, r.F_helm, r.entropy, r.gap_n, r.occ_act_min, r.occ_act_max))
        @assert abs(r.int_rhop - 50.0) < 1e-8 && abs(r.int_rhon - 70.0) < 1e-8
        @assert r.max_schur < 1e-10
        @assert 0.0 <= r.occ_min <= r.occ_max <= 1.0
        if T > 0.0
            @assert 0.0 < r.occ_act_min < r.occ_act_max < 1.0
        end
    end
    @assert sn_T[1].gap_n > 0.85 && sn_T[6].gap_n < 1e-3  # Pairing collapses above T_c ~ 0.6 MeV
    for k in 2:length(sn_T)
        @assert sn_T[k].entropy >= sn_T[k - 1].entropy - 1e-6
    end
    # Exact central-difference KMS thermodynamic identity ∂F/∂T = -S(T) at T = 0.80 MeV
    T0_chk = 0.80; dT = 0.015
    rm = solve_nl3_dikin_kms(50, 70; N_ho=16, N_quad=160, NB=26, max_kap=8, T_mev=T0_chk - dT, use_dikin_diis=true)
    rp = solve_nl3_dikin_kms(50, 70; N_ho=16, N_quad=160, NB=26, max_kap=8, T_mev=T0_chk + dT, use_dikin_diis=true)
    dFdT = (rp.F_helm - rm.F_helm) / (2.0 * dT)
    thermo_rel = abs(dFdT + sn_T[6].entropy) / sn_T[6].entropy
    logline(@sprintf("   KMS Thermodynamics (T=0.80 MeV): ∂F/∂T = %.4f vs -S(T) = %.4f (rel_err=%.2e)",
                     dFdT, -sn_T[6].entropy, thermo_rel))
    @assert thermo_rel < 0.03

    # Part C: Finite-T KMS Hot GDR & Unblocked Low-Energy PDR (120Sn)
    logline("\n3. Part C — Finite-T KMS Hot GDR & Thermally Unblocked PDR Response (120Sn):")
    r0 = run_hot_kms_dipole(0.00; k_iv_fixed=nothing)
    r1 = run_hot_kms_dipole(0.60; k_iv_fixed=r0.k_iv)
    r2 = run_hot_kms_dipole(1.00; k_iv_fixed=r0.k_iv)
    for (T, res) in [(0.00, r0), (0.60, r1), (1.00, r2)]
        logline(@sprintf("   T=%.2f MeV (%4d ch): Δ_n=%.3f | E_GDR=%.2f MeV | B(E1;<9.8MeV)=%.3f e2fm2 | α_D=%.3f fm3 | m1=%.1f",
                         T, res.n_ch, res.rhb.gap_n, res.E_gdr, res.be1_low, res.alphaD, res.m1_trk))
    end
    @assert r2.be1_low > r0.be1_low + 0.1
    @assert 14.0 < r2.E_gdr < 16.5

    logline(@sprintf("\nRuntime: %.2f s", time() - t0))
    logline("ALL_DIKIN_KMS_HOT_RHB_CHECKS_PASSED")
    mkpath(dirname(DIKIN_REPORT_PATH))
    write(DIKIN_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", DIKIN_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_suite()
end
