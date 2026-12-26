# SPDX-License-Identifier: Apache-2.0
"""
    DoubleBetaPNQRPA

Microscopic double-beta decay (`2νββ` & `0νββ`) engine based on spherical NL3+TMR
Relativistic Hartree-Bogoliubov orbitals and charge-changing pn-QRPA across
arbitrary `(Z_i, N_i) -> (Z_f, N_f)` isotopes, with relativistic Ikeda sum-rule
verification, Landau-Migdal + TMR `T=0` residual interactions, and Argonne/Jastrow
short-range-correlated neutrino potentials.
"""
module DoubleBetaPNQRPA

using LinearAlgebra
using Printf

function _find_module_up(sym::Symbol)
    cur = @__MODULE__
    while true
        pm = parentmodule(cur)
        if isdefined(pm, sym)
            return getfield(pm, sym)
        end
        pm === cur && return nothing
        cur = pm
    end
end

if _find_module_up(:CoreNumerics) === nothing
    include(joinpath(@__DIR__, "..", "Core", "CoreNumerics.jl"))
end
const _CORE_NUM = let m = _find_module_up(:CoreNumerics)
    m !== nothing ? m : getfield(@__MODULE__, :CoreNumerics)
end

if _find_module_up(:SphericalNL3RHB) === nothing
    include(joinpath(@__DIR__, "..", "NL3RHB", "SphericalNL3RHB.jl"))
end
const _SPH = let m = _find_module_up(:SphericalNL3RHB)
    m !== nothing ? m : getfield(@__MODULE__, :SphericalNL3RHB)
end

const NL3_PARAMS = _SPH.NL3_PARAMS
const NL3 = _SPH.NL3_PARAMS
const HBC = _SPH.HBC
const G_TMR = _SPH.G_TMR
const A_TMR = _SPH.A_TMR

const _CUDA_PKGID = Base.PkgId(Base.UUID("052768ef-5323-5732-b1bb-66c8b64840ba"), "CUDA")

@inline function _resolve_cuda(cuda_mod=nothing)
    get(ENV, "JULIA_SMOKE_CPU_ONLY", "0") == "1" && return nothing
    cmod = cuda_mod !== nothing ? cuda_mod : get(Base.loaded_modules, _CUDA_PKGID, nothing)
    if cmod === nothing && isdefined(Main, :CUDA)
        cmod = getfield(Main, :CUDA)
    end
    cmod === nothing && return nothing
    try
        return cmod.functional() ? cmod : nothing
    catch
        return nothing
    end
end

export audit_ikeda_sum_rule, build_1plus_pnqrpa_space, solve_1plus_pnqrpa
export solve_Jpi_pnqrpa, compute_0nubb_nme, survey_0nubb_isotope
export sym_eigen_gb10, lower_l, wigner9j_exact, sph_bessel_j
export gt_rme_ang, yl_rme_lsjj, tlsj_rme_lsjj
export extract_ho_coefficients, build_bcs_sp_overlaps
export audit_tripotent_resolvent_microscopic, build_neutrino_potential_integrands
export M_ELECTRON_MEV, DELTA_M_76GE, E_BAR_CLOSURE, LAMBDA_V_MEV, LAMBDA_A_MEV
export M_PI_MEV, M_PROTON_MEV, MU_PMN, C0_LM, G_PRIME_LM, F_PRIME_MIGDAL

const M_ELECTRON_MEV = 0.51099895
const DELTA_M_76GE = 1.85
const E_BAR_CLOSURE = 9.41
const LAMBDA_V_MEV = 850.0
const LAMBDA_A_MEV = 1086.0
const M_PI_MEV = 139.57039
const M_PROTON_MEV = 938.27208
const MU_PMN = 4.70589
const C0_LM = 392.0
const G_PRIME_LM = 0.65
const F_PRIME_MIGDAL = 0.70

function sym_eigen_gb10(M::AbstractMatrix{Float64}; use_gpu::Bool=false, cuda_mod=nothing)
    Ms = 0.5 .* (M .+ M')
    cmod = use_gpu ? _resolve_cuda(cuda_mod) : nothing
    if cmod !== nothing && size(Ms, 1) >= 64
        dM = cmod.CuMatrix{Float64}(Ms)
        vals_d, vecs_d = cmod.CUSOLVER.syevd!('V', 'U', dM)
        cmod.synchronize()
        vals = Array(vals_d)
        vecs = Array(vecs_d)
        perm = sortperm(vals)
        return vals[perm], vecs[:, perm]
    else
        F = eigen(Symmetric(Ms))
        return F.values, F.vectors
    end
end

lower_l(kap::Int) = kap > 0 ? kap - 1 : -kap

wigner9j_exact(j1, j2, j3, j4, j5, j6, j7, j8, j9)::Float64 =
    _CORE_NUM.wigner9j(j1, j2, j3, j4, j5, j6, j7, j8, j9)

function sph_bessel_j(l::Int, x::Float64)::Float64
    if x < 1e-6
        l == 0 && return 1.0 - x^2 / 6.0
        l == 1 && return x / 3.0 - x^3 / 30.0
        l == 2 && return x^2 / 15.0 - x^4 / 210.0
        return 0.0
    end
    l == 0 && return sin(x) / x
    l == 1 && return sin(x) / x^2 - cos(x) / x
    j0 = sin(x) / x
    j1 = sin(x) / x^2 - cos(x) / x
    for k in 1:(l - 1)
        j2 = ((2k + 1) / x) * j1 - j0
        j0, j1 = j1, j2
    end
    return j1
end

function gt_rme_ang(l::Int, j2p::Int, j2n::Int)::Float64
    abs(j2p - j2n) <= 2 <= j2p + j2n || return 0.0
    jp = j2p // 2
    jn = j2n // 2
    w6 = _CORE_NUM.wigner6j(jp, jn, 1, 1 // 2, 1 // 2, l)
    ph = iseven(l + div(1 + j2n, 2) + 1) ? 1.0 : -1.0
    return ph * sqrt(6.0 * (j2p + 1) * (j2n + 1)) * w6
end

function yl_rme_lsjj(l1::Int, j2_1::Int, l2::Int, j2_2::Int, L::Int)::Float64
    iseven(l1 + l2 + L) || return 0.0
    abs(l1 - l2) <= L <= l1 + l2 || return 0.0
    abs(j2_1 - j2_2) <= 2 * L <= j2_1 + j2_2 || return 0.0
    j1 = j2_1 // 2
    j2 = j2_2 // 2
    yl = (iseven(l1) ? 1.0 : -1.0) * sqrt((2l1 + 1) * (2l2 + 1) * (2L + 1) / (4.0 * pi)) *
         _CORE_NUM.wigner3j(l1, L, l2, 0, 0, 0)
    ph = iseven(l1 + div(1 + j2_2, 2) + L) ? 1.0 : -1.0
    return ph * sqrt((j2_1 + 1) * (j2_2 + 1)) * _CORE_NUM.wigner6j(l1, j1, 1 // 2, j2, l2, L) * yl
end

function tlsj_rme_lsjj(l1::Int, j2_1::Int, l2::Int, j2_2::Int, L::Int, J::Int)::Float64
    iseven(l1 + l2 + L) || return 0.0
    abs(l1 - l2) <= L <= l1 + l2 || return 0.0
    abs(L - 1) <= J <= L + 1 || return 0.0
    abs(j2_1 - j2_2) <= 2 * J <= j2_1 + j2_2 || return 0.0
    j1 = j2_1 // 2
    j2 = j2_2 // 2
    yl = (iseven(l1) ? 1.0 : -1.0) * sqrt((2l1 + 1) * (2l2 + 1) * (2L + 1) / (4.0 * pi)) *
         _CORE_NUM.wigner3j(l1, L, l2, 0, 0, 0)
    w9 = _CORE_NUM.wigner9j(l1, l2, L, 1 // 2, 1 // 2, 1, j1, j2, J)
    return sqrt((j2_1 + 1) * (j2_2 + 1) * (2J + 1)) * w9 * yl * sqrt(6.0)
end

function extract_ho_coefficients(rhb, orb, N_ho::Int, max_kap::Int)
    b = HBC / sqrt(NL3.M * 41.0 * rhb.A^(-1.0 / 3.0))
    channels = _SPH.build_channel_bases(rhb.rq, rhb.wq, b, N_ho, max_kap)
    ch_map = Dict(ch.kappa => ch for ch in channels)
    cu_mat = zeros(Float64, N_ho, length(orb.e_sp))
    for i in eachindex(orb.e_sp)
        ch = ch_map[orb.kappa[i]]
        cu_mat[:, i] .= ch.UG' * (rhb.wq .* orb.G_r[:, i])
    end
    return b, cu_mat
end

function audit_ikeda_sum_rule(rhb; N_ho::Int=16, max_kap::Int=8)
    po = rhb.p_orbitals
    no = rhb.n_orbitals
    wq = rhb.wq
    Z, N = rhb.Z, rhb.N

    n_tot_bcs = sum((no.j2[i] + 1) * no.v_bcs[i]^2 for i in eachindex(no.e_sp))
    p_tot_bcs = sum((po.j2[i] + 1) * po.v_bcs[i]^2 for i in eachindex(po.e_sp))
    ikeda_num = 3.0 * (n_tot_bcs - p_tot_bcs)
    ikeda_exact = 3.0 * (N - Z)
    @assert abs(ikeda_num - ikeda_exact) < 1e-9 "BCS particle-number Ikeda mismatch: $ikeda_num vs $ikeda_exact"

    S_m_pos = 0.0
    S_p_pos = 0.0
    @inbounds for ip in eachindex(po.e_sp)
        lp = po.l[ip]; ltp = lower_l(po.kappa[ip]); j2p = po.j2[ip]
        gp = @view po.G_r[:, ip]; fp = @view po.F_r[:, ip]
        vp2 = po.v_bcs[ip]^2; up2 = po.u_bcs[ip]^2
        for jn in eachindex(no.e_sp)
            po.l[ip] == no.l[jn] || continue
            abs(j2p - no.j2[jn]) <= 2 <= j2p + no.j2[jn] || continue
            gn = @view no.G_r[:, jn]; fn = @view no.F_r[:, jn]
            ang_u = gt_rme_ang(lp, j2p, no.j2[jn])
            ltn = lower_l(no.kappa[jn])
            ang_l = (ltp == ltn) ? gt_rme_ang(ltp, j2p, no.j2[jn]) : 0.0
            m_gt = ang_u * dot(wq, gp .* gn) + ang_l * dot(wq, fp .* fn)
            S_m_pos += m_gt^2 * no.v_bcs[jn]^2 * up2
            S_p_pos += m_gt^2 * no.u_bcs[jn]^2 * vp2
        end
    end
    diff_pos = S_m_pos - S_p_pos
    @assert 0.90 * ikeda_exact < diff_pos < ikeda_exact "E>0 Ikeda out of relativistic no-sea quenching window: $diff_pos vs $ikeda_exact"

    b = HBC / sqrt(NL3.M * 41.0 * rhb.A^(-1.0 / 3.0))
    channels = _SPH.build_channel_bases(rhb.rq, wq, b, N_ho, max_kap)
    channels_full = _SPH.build_channel_bases(rhb.rq, wq, b, N_ho, max_kap + 1)
    ch_map = Dict(ch.kappa => ch for ch in channels)
    max_comp_err = 0.0
    for ip in eachindex(po.e_sp)
        po.v_bcs[ip] < 1e-4 && continue
        chp = ch_map[po.kappa[ip]]
        cup = chp.UG' * (wq .* po.G_r[:, ip])
        clp = chp.UF' * (wq .* po.F_r[:, ip])
        tot_sq = 0.0
        for chn in channels_full
            abs(chp.j2 - chn.j2) <= 2 <= chp.j2 + chn.j2 || continue
            (chp.l == chn.l || chp.ltilde == chn.ltilde) || continue
            if chp.l == chn.l
                tot_sq += gt_rme_ang(chp.l, chp.j2, chn.j2)^2 * sum(abs2, cup)
            end
            if chp.ltilde == chn.ltilde
                tot_sq += gt_rme_ang(chp.ltilde, chp.j2, chn.j2)^2 * sum(abs2, clp)
            end
        end
        max_comp_err = max(max_comp_err, abs(tot_sq - 3.0 * (chp.j2 + 1)) / (3.0 * (chp.j2 + 1)))
    end
    @assert max_comp_err < 1e-11 "Complete-basis Dirac Sigma completeness check failed: $max_comp_err"

    S_comp_m = 0.0
    S_comp_p = 0.0
    for jn in eachindex(no.e_sp)
        no.v_bcs[jn]^2 < 1e-14 && no.u_bcs[jn]^2 < 1e-14 && continue
        S_comp_m += 3.0 * (no.j2[jn] + 1) * no.v_bcs[jn]^2
    end
    for ip in eachindex(po.e_sp)
        po.v_bcs[ip]^2 < 1e-14 && continue
        S_comp_p += 3.0 * (po.j2[ip] + 1) * po.v_bcs[ip]^2
    end
    complete_ikeda_err = abs((S_comp_m - S_comp_p) - ikeda_exact)
    @assert complete_ikeda_err < 1e-9 "Complete-basis Ikeda identity failed: $complete_ikeda_err"

    return (
        ikeda_exact=ikeda_exact,
        ikeda_bcs_num=ikeda_num,
        S_m_pos=S_m_pos,
        S_p_pos=S_p_pos,
        diff_pos=diff_pos,
        quench_ratio=diff_pos / ikeda_exact,
        max_comp_err=max_comp_err,
        complete_ikeda_err=complete_ikeda_err,
    )
end

function build_1plus_pnqrpa_space(rhb; E_cut::Float64=80.0, N_ho::Int=16, max_kap::Int=8)
    po = rhb.p_orbitals
    no = rhb.n_orbitals
    wq = rhb.wq
    rq = rhb.rq
    b, cu_p = extract_ho_coefficients(rhb, po, N_ho, max_kap)
    _, cu_n = extract_ho_coefficients(rhb, no, N_ho, max_kap)
    W_tab = _SPH.build_tmr_moshinsky_tables(N_ho, max_kap, b; a=A_TMR)
    Ncm = size(W_tab[1], 1)

    pairs = NamedTuple[]
    for ip in eachindex(po.e_sp), jn in eachindex(no.e_sp)
        po.l[ip] == no.l[jn] || continue
        abs(po.j2[ip] - no.j2[jn]) <= 2 <= po.j2[ip] + no.j2[jn] || continue
        E2 = po.E_qp[ip] + no.E_qp[jn]
        E2 <= E_cut || continue
        up, vp = po.u_bcs[ip], po.v_bcs[ip]
        un, vn = no.u_bcs[jn], no.v_bcs[jn]
        max(abs(up * vn), abs(vp * un)) > 1e-4 || continue
        ang_u = gt_rme_ang(po.l[ip], po.j2[ip], no.j2[jn])
        ltp = lower_l(po.kappa[ip])
        ltn = lower_l(no.kappa[jn])
        ang_l = (ltp == ltn) ? gt_rme_ang(ltp, po.j2[ip], no.j2[jn]) : 0.0
        gp = @view po.G_r[:, ip]; fp = @view po.F_r[:, ip]
        gn = @view no.G_r[:, jn]; fn = @view no.F_r[:, jn]
        m_gt = ang_u * dot(wq, gp .* gn) + ang_l * dot(wq, fp .* fn)
        phi_r = ang_u .* (gp .* gn) .+ ang_l .* (fp .* fn)
        Wl = W_tab[po.l[ip] + 1]
        tmp = reshape(reshape(Wl, Ncm * N_ho, N_ho) * (@view cu_p[:, ip]), Ncm, N_ho)
        w_N = (ang_u / sqrt(6.0)) .* (tmp * (@view cu_n[:, jn]))
        push!(pairs, (ip=ip, jn=jn, E2=E2, up=up, vp=vp, un=un, vn=vn,
                      m_gt=m_gt, phi_r=phi_r, w_N=w_N))
    end

    E_diag = [p.E2 for p in pairs]
    d_m = [p.m_gt * p.up * p.vn for p in pairs]
    d_p = [p.m_gt * p.vp * p.un for p in pairs]
    Phi_mat = reduce(hcat, [p.phi_r for p in pairs])
    w_rq = sqrt.(wq) ./ rq
    Phi_w = w_rq .* Phi_mat
    V_ph = (2.0 * G_PRIME_LM * C0_LM / (12.0 * pi)) .* (Phi_w' * Phi_w)
    W_pp_mat = reduce(hcat, [p.w_N for p in pairs])
    G_pp_base = 2.0 * G_TMR .* (W_pp_mat' * W_pp_mat)

    return (
        pairs=pairs, E_diag=E_diag, d_m=d_m, d_p=d_p,
        S_bcs_diff=(sum(abs2, d_m) - sum(abs2, d_p)),
        V_ph=V_ph, G_pp_base=G_pp_base,
    )
end

function solve_1plus_pnqrpa(sp, g_pp::Float64; use_gpu::Bool=false, cuda_mod=nothing)
    up = [p.up for p in sp.pairs]; vp = [p.vp for p in sp.pairs]
    un = [p.un for p in sp.pairs]; vn = [p.vn for p in sp.pairs]
    uv = up .* vn; vu = vp .* un
    uu = up .* un; vv = vp .* vn

    Vph = sp.V_ph
    Vpp = -g_pp .* sp.G_pp_base
    A = diagm(sp.E_diag) .+ (uv * uv' .+ vu * vu') .* Vph .+ (uu * uu' .+ vv * vv') .* Vpp
    B = (uv * vu' .+ vu * uv') .* Vph .+ (uu * vv' .+ vv * uu') .* Vpp
    A = 0.5 .* (A .+ A')
    B = 0.5 .* (B .+ B')

    S_p = A .+ B
    S_m = A .- B
    ev_m, V_m = sym_eigen_gb10(S_m; use_gpu=use_gpu, cuda_mod=cuda_mod)
    @assert minimum(ev_m) > 0.0 "1+ S_- lost positive definiteness at g_pp=$g_pp: $(minimum(ev_m))"
    Sm_h = V_m * diagm(sqrt.(ev_m)) * V_m'
    Om2 = Sm_h * S_p * Sm_h
    eo2, Zo = sym_eigen_gb10(Om2; use_gpu=use_gpu, cuda_mod=cuda_mod)
    @assert minimum(eo2) > 0.0 "1+ pn-QRPA instability (omega^2 <= 0) at g_pp=$g_pp: $(minimum(eo2))"
    omega = sqrt.(eo2)

    XpY = Sm_h * Zo .* transpose(1.0 ./ sqrt.(omega))
    XmY = (S_p * XpY) ./ transpose(omega)
    X = 0.5 .* (XpY .+ XmY)
    Y = 0.5 .* (XpY .- XmY)

    n_st = length(omega)
    norm_err = norm(X' * X .- Y' * Y .- I(n_st), Inf)
    symp_err = norm(X' * Y .- Y' * X, Inf)
    @assert norm_err < 1e-10 "Canonical QRPA normalization failed: $norm_err"
    @assert symp_err < 1e-10 "Canonical QRPA symplectic symmetry failed: $symp_err"

    M_m = X' * sp.d_m .- Y' * sp.d_p
    M_p = X' * sp.d_p .- Y' * sp.d_m
    S_qrpa_m = sum(abs2, M_m)
    S_qrpa_p = sum(abs2, M_p)
    thouless_err = abs((S_qrpa_m - S_qrpa_p) - sp.S_bcs_diff)
    @assert thouless_err < 1e-9 "Thouless pn-QRPA Ikeda preservation failed: $thouless_err"

    gtr_idx = argmax(M_m .^ 2)
    return (
        omega=omega, min_omega2=minimum(eo2),
        X=X, Y=Y, M_m=M_m, M_p=M_p,
        S_qrpa_m=S_qrpa_m, S_qrpa_p=S_qrpa_p,
        norm_err=norm_err, symp_err=symp_err, thouless_err=thouless_err,
        E_gtr=omega[gtr_idx],
    )
end

function build_bcs_sp_overlaps(rhb_f, rhb_i)
    po_f = rhb_f.p_orbitals; no_f = rhb_f.n_orbitals
    po_i = rhb_i.p_orbitals; no_i = rhb_i.n_orbitals
    wq = rhb_i.wq
    Sp = zeros(Float64, length(po_f.e_sp), length(po_i.e_sp))
    @inbounds for a in eachindex(po_f.e_sp), b in eachindex(po_i.e_sp)
        po_f.kappa[a] == po_i.kappa[b] || continue
        ov_r = dot(wq, po_f.G_r[:, a] .* po_i.G_r[:, b] .+ po_f.F_r[:, a] .* po_i.F_r[:, b])
        Sp[a, b] = ov_r * (po_f.u_bcs[a] * po_i.u_bcs[b] + po_f.v_bcs[a] * po_i.v_bcs[b])
    end
    Sn = zeros(Float64, length(no_f.e_sp), length(no_i.e_sp))
    @inbounds for a in eachindex(no_f.e_sp), b in eachindex(no_i.e_sp)
        no_f.kappa[a] == no_i.kappa[b] || continue
        ov_r = dot(wq, no_f.G_r[:, a] .* no_i.G_r[:, b] .+ no_f.F_r[:, a] .* no_i.F_r[:, b])
        Sn[a, b] = ov_r * (no_f.u_bcs[a] * no_i.u_bcs[b] + no_f.v_bcs[a] * no_i.v_bcs[b])
    end
    return Sp, Sn
end

function audit_tripotent_resolvent_microscopic(q_ge, q_se, O::Matrix{Float64}, DeltaE::Matrix{Float64}, M2nu_ref::Float64)
    n_se = length(q_se.omega)
    n_ge = length(q_ge.omega)
    dim_m = 1
    dim_0 = n_se + n_ge
    dim_p = 1
    dim = dim_m + dim_0 + dim_p

    Pm = zeros(Float64, dim, dim); Pm[1, 1] = 1.0
    P0 = zeros(Float64, dim, dim)
    for i in 2:(1 + dim_0)
        P0[i, i] = 1.0
    end
    Pp = zeros(Float64, dim, dim); Pp[dim, dim] = 1.0

    gradeP1(X) = Pp * X * P0 + P0 * X * Pm
    gradeP2(X) = Pp * X * Pm

    GT_R = zeros(Float64, dim, dim)
    GT_R[(1 + n_se + 1):(1 + dim_0), 1] .= q_ge.M_m

    GT_L = zeros(Float64, dim, dim)
    GT_L[dim, 2:(1 + n_se)] .= q_se.M_p

    R_mid = zeros(Float64, dim, dim)
    R_mid[2:(1 + n_se), (1 + n_se + 1):(1 + dim_0)] .= O ./ DeltaE

    P0R = P0 * R_mid * P0
    lhs = gradeP1(GT_L) * P0R * gradeP1(GT_R)
    rhs = gradeP2(GT_L * P0R * GT_R)
    trip_err = norm(lhs - rhs)
    m2nu_from_trip = rhs[dim, 1]
    val_err = abs(m2nu_from_trip - M2nu_ref)
    @assert trip_err < 1e-12 "TripotentFrame resolvent identity failed: $trip_err"
    @assert val_err < 1e-12 "TripotentFrame M2nu extraction mismatch: $val_err"

    dE_min = minimum(DeltaE)
    sum_elem_norms = sum(abs(q_se.M_p[kf] * O[kf, ki] * q_ge.M_m[ki])
                         for kf in 1:n_se, ki in 1:n_ge)
    @assert norm(lhs) <= norm(Pp) * norm(Pm) * sum_elem_norms / dE_min + 1e-12

    return (trip_err=trip_err, val_err=val_err, m2nu_trip=m2nu_from_trip, dim=dim)
end

function build_neutrino_potential_integrands(q_grid::Vector{Float64}, wq_mom::Vector{Float64};
                                             src_type::Symbol=:Argonne,
                                             A_mass::Int=76,
                                             E_bar_MeV::Float64=(A_mass == 76 ? E_BAR_CLOSURE : 1.12 * sqrt(Float64(A_mass))))
    R_A = 1.2 * Float64(A_mass)^(1.0 / 3.0)
    E_bar_fm = E_bar_MeV / HBC
    LamV_fm = LAMBDA_V_MEV / HBC
    LamA_fm = LAMBDA_A_MEV / HBC
    mpi_fm = M_PI_MEV / HBC
    Mp_fm = M_PROTON_MEV / HBC

    fV2(q) = (1.0 + (q / LamV_fm)^2)^(-4)
    fA2(q) = (1.0 + (q / LamA_fm)^2)^(-4)
    hF_q(q) = fV2(q)
    hGT_q(q) = fA2(q) * (1.0 - (2.0 / 3.0) * (q^2 / (q^2 + mpi_fm^2)) +
                         (1.0 / 3.0) * (q^2 / (q^2 + mpi_fm^2))^2) +
               (2.0 / 3.0) * (q^2 / (4.0 * Mp_fm^2)) * MU_PMN^2 * fV2(q)
    hT_q(q) = fA2(q) * ((2.0 / 3.0) * (q^2 / (q^2 + mpi_fm^2)) -
                        (1.0 / 3.0) * (q^2 / (q^2 + mpi_fm^2))^2) +
              (1.0 / 3.0) * (q^2 / (4.0 * Mp_fm^2)) * MU_PMN^2 * fV2(q)

    c_src, a_src, b_src = src_type == :Argonne ? (1.59, 1.52, 1.88) : (1.00, 1.10, 0.68)

    nr = 80
    xr, wr = _CORE_NUM.gauss_legendre_unit(nr)
    r_grid = 3.0 .* (xr .+ 1.0)
    wr_grid = 3.0 .* wr
    dsrc_r = [(1.0 - c_src * exp(-a_src * r^2) * (1.0 - b_src * r^2))^2 - 1.0 for r in r_grid]

    function dress_src(h_fn, m_bess::Int)
        nq = length(q_grid)
        v0 = [(2.0 * R_A / pi) * (q * h_fn(q)) / (q + E_bar_fm) for q in q_grid]
        H0_r = [sum(wq_mom[iq] * v0[iq] * sph_bessel_j(m_bess, q_grid[iq] * r) for iq in 1:nq) for r in r_grid]
        dv = zeros(Float64, nq)
        for iq in 1:nq
            q = q_grid[iq]
            hank = (2.0 / pi) * sum(wr_grid[ir] * r_grid[ir]^2 *
                                    sph_bessel_j(m_bess, q * r_grid[ir]) * H0_r[ir] * dsrc_r[ir]
                                    for ir in 1:nr)
            dv[iq] = v0[iq] + q^2 * hank
        end
        return v0, H0_r, dv
    end

    _, HF_r, vF = dress_src(hF_q, 0)
    _, HGT_r, vGT = dress_src(hGT_q, 0)
    _, HT_r, vT = dress_src(hT_q, 2)

    fsrc2_r = [1.0 + d for d in dsrc_r]
    return (
        vF=vF, vGT=vGT, vT=vT,
        r_grid=r_grid,
        HF_r=(HF_r .* fsrc2_r),
        HGT_r=(HGT_r .* fsrc2_r),
        HT_r=(HT_r .* fsrc2_r),
    )
end

function solve_Jpi_pnqrpa(rhb, cu_p, cu_n, W_tab, act_p, act_n, J::Int, pi_val::Int, g_pp::Float64;
                          L_max::Int=6, use_gpu::Bool=false, cuda_mod=nothing)
    po = rhb.p_orbitals; no = rhb.n_orbitals
    rq = rhb.rq; wq = rhb.wq
    ps = NamedTuple[]
    for ip in act_p, jn in act_n
        ((iseven(po.l[ip] + no.l[jn]) ? 1 : -1) == pi_val) || continue
        abs(po.j2[ip] - no.j2[jn]) <= 2 * J <= po.j2[ip] + no.j2[jn] || continue
        uv_m = po.u_bcs[ip] * no.v_bcs[jn]
        vu_m = po.v_bcs[ip] * no.u_bcs[jn]
        max(abs(uv_m), abs(vu_m)) > 1e-4 || continue
        push!(ps, (ip=ip, jn=jn, E2=po.E_qp[ip] + no.E_qp[jn],
                   up=po.u_bcs[ip], vp=po.v_bcs[ip], un=no.u_bcs[jn], vn=no.v_bcs[jn]))
    end
    n2 = length(ps)
    n2 == 0 && return nothing
    E_diag = [p.E2 for p in ps]
    up = [p.up for p in ps]; vp = [p.vp for p in ps]
    un = [p.un for p in ps]; vn = [p.vn for p in ps]
    uv = up .* vn; vu = vp .* un
    uu = up .* un; vv = vp .* vn

    Vph = zeros(Float64, n2, n2)
    w_rq = sqrt.(wq) ./ rq
    has_nat = ((iseven(J) ? 1 : -1) == pi_val)
    if has_nat
        Phi0 = zeros(Float64, length(rq), n2)
        for (k, p) in enumerate(ps)
            au = yl_rme_lsjj(po.l[p.ip], po.j2[p.ip], no.l[p.jn], no.j2[p.jn], J)
            al = yl_rme_lsjj(lower_l(po.kappa[p.ip]), po.j2[p.ip], lower_l(no.kappa[p.jn]), no.j2[p.jn], J)
            Phi0[:, k] .= w_rq .* (au .* po.G_r[:, p.ip] .* no.G_r[:, p.jn] .+
                                 al .* po.F_r[:, p.ip] .* no.F_r[:, p.jn])
        end
        Vph .+= (2.0 * F_PRIME_MIGDAL * C0_LM / (2J + 1)) .* (Phi0' * Phi0)
    end
    Ls = [L for L in max(0, J - 1):min(L_max, J + 1) if (iseven(L) ? 1 : -1) == pi_val]
    for L in Ls
        Phi1 = zeros(Float64, length(rq), n2)
        for (k, p) in enumerate(ps)
            au = tlsj_rme_lsjj(po.l[p.ip], po.j2[p.ip], no.l[p.jn], no.j2[p.jn], L, J)
            al = tlsj_rme_lsjj(lower_l(po.kappa[p.ip]), po.j2[p.ip], lower_l(no.kappa[p.jn]), no.j2[p.jn], L, J)
            Phi1[:, k] .= w_rq .* (au .* po.G_r[:, p.ip] .* no.G_r[:, p.jn] .+
                                 al .* po.F_r[:, p.ip] .* no.F_r[:, p.jn])
        end
        Vph .+= (2.0 * G_PRIME_LM * C0_LM / (2J + 1)) .* (Phi1' * Phi1)
    end

    Vpp = zeros(Float64, n2, n2)
    Ncm = size(W_tab[1], 1)
    N_ho = size(cu_p, 1)
    if J == 0 && pi_val == 1
        W_pp = zeros(Float64, Ncm, n2)
        for (k, p) in enumerate(ps)
            po.l[p.ip] == no.l[p.jn] || continue
            Wl = W_tab[po.l[p.ip] + 1]
            tmp = reshape(reshape(Wl, Ncm * N_ho, N_ho) * (@view cu_p[:, p.ip]), Ncm, N_ho)
            W_pp[:, k] .= sqrt(0.5 * (po.j2[p.ip] + 1)) .* (tmp * (@view cu_n[:, p.jn]))
        end
        Vpp .= -1.0 * G_TMR .* (W_pp' * W_pp)
    elseif J == 1 && pi_val == 1
        W_pp = zeros(Float64, Ncm, n2)
        for (k, p) in enumerate(ps)
            po.l[p.ip] == no.l[p.jn] || continue
            Wl = W_tab[po.l[p.ip] + 1]
            tmp = reshape(reshape(Wl, Ncm * N_ho, N_ho) * (@view cu_p[:, p.ip]), Ncm, N_ho)
            au = tlsj_rme_lsjj(po.l[p.ip], po.j2[p.ip], no.l[p.jn], no.j2[p.jn], 0, 1) * sqrt(4.0 * pi)
            W_pp[:, k] .= (au / sqrt(6.0)) .* (tmp * (@view cu_n[:, p.jn]))
        end
        Vpp .= -(g_pp * 2.0 * G_TMR) .* (W_pp' * W_pp)
    end

    A = diagm(E_diag) .+ (uv * uv' .+ vu * vu') .* Vph .+ (uu * uu' .+ vv * vv') .* Vpp
    B = (uv * vu' .+ vu * uv') .* Vph .+ (uu * vv' .+ vv * uu') .* Vpp
    A = 0.5 .* (A .+ A')
    B = 0.5 .* (B .+ B')
    S_p = A .+ B
    S_m = A .- B
    ev_m, V_m = sym_eigen_gb10(S_m; use_gpu=use_gpu, cuda_mod=cuda_mod)
    @assert minimum(ev_m) > 0.0 "J=$J pi=$pi_val S_- lost PD: $(minimum(ev_m))"
    Sm_h = V_m * diagm(sqrt.(ev_m)) * V_m'
    Om2 = Sm_h * S_p * Sm_h
    eo2, Zo = sym_eigen_gb10(Om2; use_gpu=use_gpu, cuda_mod=cuda_mod)
    @assert minimum(eo2) > 0.0 "J=$J pi=$pi_val omega^2 <= 0: $(minimum(eo2))"
    omega = sqrt.(eo2)

    XpY = Sm_h * Zo .* transpose(1.0 ./ sqrt.(omega))
    XmY = (S_p * XpY) ./ transpose(omega)
    X = 0.5 .* (XpY .+ XmY)
    Y = 0.5 .* (XpY .- XmY)
    return (ps=ps, omega=omega, X=X, Y=Y)
end

function compute_0nubb_nme(rhb_i, rhb_f, Sp_ov, Sn_ov; g_pp::Float64=0.75,
                           N_ho::Int=16, max_kap::Int=8, J_max::Int=5,
                           E_bar_MeV::Union{Nothing, Float64}=nothing,
                           use_gpu::Bool=false, cuda_mod=nothing)
    nq_mom = 64
    xq_m, wq_m = _CORE_NUM.gauss_legendre_unit(nq_mom)
    q_grid = 6.0 .* (xq_m .+ 1.0)
    wq_mom = 6.0 .* wq_m

    A_mass = rhb_i.A
    E_bar = E_bar_MeV === nothing ? (A_mass == 76 ? E_BAR_CLOSURE : 1.12 * sqrt(Float64(A_mass))) : E_bar_MeV
    pot_arg = build_neutrino_potential_integrands(q_grid, wq_mom; src_type=:Argonne, A_mass=A_mass, E_bar_MeV=E_bar)
    pot_jas = build_neutrino_potential_integrands(q_grid, wq_mom; src_type=:Jastrow, A_mass=A_mass, E_bar_MeV=E_bar)

    po_i = rhb_i.p_orbitals; no_i = rhb_i.n_orbitals
    po_f = rhb_f.p_orbitals; no_f = rhb_f.n_orbitals
    rq = rhb_i.rq; wq = rhb_i.wq
    act_p_i = findall(i -> abs(po_i.e_sp[i] - po_i.lambda) <= 35.0, eachindex(po_i.e_sp))
    act_n_i = findall(i -> abs(no_i.e_sp[i] - no_i.lambda) <= 35.0, eachindex(no_i.e_sp))
    act_p_f = findall(i -> abs(po_f.e_sp[i] - po_f.lambda) <= 35.0, eachindex(po_f.e_sp))
    act_n_f = findall(i -> abs(no_f.e_sp[i] - no_f.lambda) <= 35.0, eachindex(no_f.e_sp))

    b_i, cu_p_i = extract_ho_coefficients(rhb_i, po_i, N_ho, max_kap)
    _, cu_n_i = extract_ho_coefficients(rhb_i, no_i, N_ho, max_kap)
    b_f, cu_p_f = extract_ho_coefficients(rhb_f, po_f, N_ho, max_kap)
    _, cu_n_f = extract_ho_coefficients(rhb_f, no_f, N_ho, max_kap)
    W_tab_i = _SPH.build_tmr_moshinsky_tables(N_ho, max_kap, b_i; a=A_TMR)
    W_tab_f = _SPH.build_tmr_moshinsky_tables(N_ho, max_kap, b_f; a=A_TMR)

    L_max = J_max + 1
    jL_grid = [sph_bessel_j(L, q_grid[iq] * rq[ir]) for L in 0:L_max, iq in 1:nq_mom, ir in 1:length(rq)]

    multipoles = NamedTuple[]
    M_F_arg = 0.0; M_GT_arg = 0.0; M_T_arg = 0.0
    M_F_jas = 0.0; M_GT_jas = 0.0; M_T_jas = 0.0

    for J in 0:J_max, pi_val in (1, -1)
        q_i = solve_Jpi_pnqrpa(rhb_i, cu_p_i, cu_n_i, W_tab_i, act_p_i, act_n_i, J, pi_val, g_pp;
                               L_max=L_max, use_gpu=use_gpu, cuda_mod=cuda_mod)
        q_f = solve_Jpi_pnqrpa(rhb_f, cu_p_f, cu_n_f, W_tab_f, act_p_f, act_n_f, J, pi_val, g_pp;
                               L_max=L_max, use_gpu=use_gpu, cuda_mod=cuda_mod)
        (q_i === nothing || q_f === nothing) && continue

        S2 = [Sp_ov[pf.ip, pi.ip] * Sn_ov[pf.jn, pi.jn] for pf in q_f.ps, pi in q_i.ps]
        O = q_f.X' * S2 * q_i.X .- q_f.Y' * S2 * q_i.Y

        function qrpa_T_vecs(q_res, po, no, is_init::Bool)
            n2 = length(q_res.ps)
            Ls = [L for L in max(0, J - 1):min(L_max, J + 1) if (iseven(L) ? 1 : -1) == pi_val]
            has_nat = ((iseven(J) ? 1 : -1) == pi_val)
            TF_f = has_nat ? zeros(Float64, nq_mom, n2) : nothing
            TF_b = has_nat ? zeros(Float64, nq_mom, n2) : nothing
            TGT_fb = Dict{Int, Tuple{Matrix{Float64}, Matrix{Float64}}}(
                L => (zeros(Float64, nq_mom, n2), zeros(Float64, nq_mom, n2)) for L in Ls
            )
            for (k, p) in enumerate(q_res.ps)
                ip, jn = p.ip, p.jn
                lp, jp2 = po.l[ip], po.j2[ip]
                ln, jn2 = no.l[jn], no.j2[jn]
                ltp, ltn = lower_l(po.kappa[ip]), lower_l(no.kappa[jn])
                w_gg = wq .* po.G_r[:, ip] .* no.G_r[:, jn]
                w_ff = wq .* po.F_r[:, ip] .* no.F_r[:, jn]
                f_f = is_init ? p.up * p.vn : p.vp * p.un
                f_b = is_init ? p.vp * p.un : p.up * p.vn
                if has_nat
                    au = yl_rme_lsjj(lp, jp2, ln, jn2, J)
                    al = yl_rme_lsjj(ltp, jp2, ltn, jn2, J)
                    @views jLq = jL_grid[J + 1, :, :]
                    v_q = au .* (jLq * w_gg) .+ al .* (jLq * w_ff)
                    TF_f[:, k] .= f_f .* v_q
                    TF_b[:, k] .= f_b .* v_q
                end
                for L in Ls
                    au = tlsj_rme_lsjj(lp, jp2, ln, jn2, L, J)
                    al = tlsj_rme_lsjj(ltp, jp2, ltn, jn2, L, J)
                    @views jLq = jL_grid[L + 1, :, :]
                    v_q = au .* (jLq * w_gg) .+ al .* (jLq * w_ff)
                    TGT_fb[L][1][:, k] .= f_f .* v_q
                    TGT_fb[L][2][:, k] .= f_b .* v_q
                end
            end
            TF_q = has_nat ? (TF_f * q_res.X .- TF_b * q_res.Y) : nothing
            TGT_q = Dict{Int, Matrix{Float64}}(
                L => (TGT_fb[L][1] * q_res.X .- TGT_fb[L][2] * q_res.Y) for L in Ls
            )
            return TF_q, TGT_q
        end

        TF_i, TGT_i = qrpa_T_vecs(q_i, po_i, no_i, true)
        TF_f, TGT_f = qrpa_T_vecs(q_f, po_f, no_f, false)
        sgn_J = -0.5 * (iseven(J) ? 1.0 : -1.0) * pi_val

        trF_q = zeros(Float64, nq_mom)
        if TF_i !== nothing
            M_fO = TF_f * O
            @inbounds for iq in 1:nq_mom
                trF_q[iq] = (4.0 * pi) * sgn_J * dot(@view(M_fO[iq, :]), @view(TF_i[iq, :]))
            end
        end

        trGT_q = zeros(Float64, nq_mom)
        for L in keys(TGT_i)
            c_gt = iseven(L + 1 - J) ? 1.0 : -1.0
            A_fO = TGT_f[L] * O
            A_i = TGT_i[L]
            @inbounds for iq in 1:nq_mom
                trGT_q[iq] += (4.0 * pi) * c_gt * sgn_J * dot(@view(A_fO[iq, :]), @view(A_i[iq, :]))
            end
        end

        trT_q = zeros(Float64, nq_mom)
        for L1 in keys(TGT_i), L2 in keys(TGT_i)
            abs(L1 - L2) <= 2 <= L1 + L2 || continue
            ph_q = (iseven(div(L1 - L2, 2)) ? 1.0 : -1.0) * (iseven(L1 + 1) ? 1.0 : -1.0) * (-4.0 * pi)
            c_mag = sqrt(30.0 * (2L1 + 1) * (2L2 + 1)) *
                    _CORE_NUM.wigner3j(L1, 2, L2, 0, 0, 0) *
                    _CORE_NUM.wigner6j(L1, L2, 2, 1, 1, J)
            A_fO = TGT_f[L2] * O
            A_i = TGT_i[L1]
            @inbounds for iq in 1:nq_mom
                trT_q[iq] += ph_q * c_mag * sgn_J * dot(@view(A_fO[iq, :]), @view(A_i[iq, :]))
            end
        end

        dF_arg = sum(wq_mom .* pot_arg.vF .* trF_q)
        dGT_arg = sum(wq_mom .* pot_arg.vGT .* trGT_q)
        dT_arg = sum(wq_mom .* pot_arg.vT .* trT_q)

        dF_jas = sum(wq_mom .* pot_jas.vF .* trF_q)
        dGT_jas = sum(wq_mom .* pot_jas.vGT .* trGT_q)
        dT_jas = sum(wq_mom .* pot_jas.vT .* trT_q)

        M_F_arg += dF_arg; M_GT_arg += dGT_arg; M_T_arg += dT_arg
        M_F_jas += dF_jas; M_GT_jas += dGT_jas; M_T_jas += dT_jas

        push!(multipoles, (J=J, pi_val=pi_val, w1_ge=q_i.omega[1], w1_se=q_f.omega[1],
                           dF_arg=dF_arg, dGT_arg=dGT_arg, dT_arg=dT_arg,
                           dF_jas=dF_jas, dGT_jas=dGT_jas, dT_jas=dT_jas))
    end

    return (
        multipoles=multipoles,
        pot_arg=pot_arg, pot_jas=pot_jas,
        arg=(M_F=M_F_arg, M_GT=M_GT_arg, M_T=M_T_arg),
        jas=(M_F=M_F_jas, M_GT=M_GT_jas, M_T=M_T_jas),
    )
end

"""
    survey_0nubb_isotope(Z_i, N_i; Z_f=Z_i+2, N_f=N_i-2, name=..., g_pp=0.75, ...)
    survey_0nubb_isotope(name, Z_i, N_i; ...)

End-to-end spherical NL3+TMR RHB + Ikeda audit + `1+` `2νββ` pn-QRPA + `J^pi = 0..5^{+-}`
multipole `0νββ` survey for any double-beta decay parent `(Z_i, N_i)` -> `(Z_f, N_f)`
(e.g. `76Ge`, `82Se`, `100Mo`, `130Te`, `136Xe`).
"""
function survey_0nubb_isotope(Z_i::Int, N_i::Int;
                              Z_f::Int=Z_i + 2, N_f::Int=N_i - 2,
                              name::String="$(Z_i + N_i)",
                              g_pp::Float64=0.75,
                              N_ho::Int=16, N_quad::Int=160, NB::Int=26, max_kap::Int=8,
                              J_max::Int=5,
                              include_uehling::Bool=true,
                              use_gpu::Bool=false,
                              g_V::Float64=1.0, g_A::Float64=1.27,
                              E_bar_MeV::Union{Nothing, Float64}=nothing,
                              delta_M_MeV::Float64=DELTA_M_76GE,
                              cuda_mod=nothing)
    A = Z_i + N_i
    A == Z_f + N_f || throw(ArgumentError("Isobaric mass mismatch: Z_i+N_i=$A != Z_f+N_f=$(Z_f+N_f)"))
    rhb_i = _SPH.solve_spherical_nl3_tmr(Z_i, N_i; N_ho=N_ho, N_quad=N_quad, NB=NB, max_kap=max_kap,
                                         tol=1e-7, include_uehling=include_uehling, return_orbitals=true)
    rhb_f = _SPH.solve_spherical_nl3_tmr(Z_f, N_f; N_ho=N_ho, N_quad=N_quad, NB=NB, max_kap=max_kap,
                                         tol=1e-7, include_uehling=include_uehling, return_orbitals=true)
    ik_i = audit_ikeda_sum_rule(rhb_i; N_ho=N_ho, max_kap=max_kap)
    ik_f = audit_ikeda_sum_rule(rhb_f; N_ho=N_ho, max_kap=max_kap)

    sp_i = build_1plus_pnqrpa_space(rhb_i; E_cut=80.0, N_ho=N_ho, max_kap=max_kap)
    sp_f = build_1plus_pnqrpa_space(rhb_f; E_cut=80.0, N_ho=N_ho, max_kap=max_kap)
    Sp_ov, Sn_ov = build_bcs_sp_overlaps(rhb_f, rhb_i)
    S2_ov_1p = [Sp_ov[pf.ip, pi.ip] * Sn_ov[pf.jn, pi.jn] for pf in sp_f.pairs, pi in sp_i.pairs]

    q_i = solve_1plus_pnqrpa(sp_i, g_pp; use_gpu=use_gpu, cuda_mod=cuda_mod)
    q_f = solve_1plus_pnqrpa(sp_f, g_pp; use_gpu=use_gpu, cuda_mod=cuda_mod)
    O_1p = q_f.X' * S2_ov_1p * q_i.X .- q_f.Y' * S2_ov_1p * q_i.Y
    DeltaE_1p = [0.5 * (q_i.omega[ki] + q_f.omega[kf]) + delta_M_MeV
                 for kf in eachindex(q_f.omega), ki in eachindex(q_i.omega)]
    M2nu = dot(q_f.M_p, (O_1p ./ DeltaE_1p) * q_i.M_m)

    res0nu = compute_0nubb_nme(rhb_i, rhb_f, Sp_ov, Sn_ov;
                               g_pp=g_pp, N_ho=N_ho, max_kap=max_kap, J_max=J_max,
                               E_bar_MeV=E_bar_MeV, use_gpu=use_gpu, cuda_mod=cuda_mod)
    M0nu_arg = res0nu.arg.M_GT - (g_V / g_A)^2 * res0nu.arg.M_F + res0nu.arg.M_T
    M0nu_jas = res0nu.jas.M_GT - (g_V / g_A)^2 * res0nu.jas.M_F + res0nu.jas.M_T

    return (
        name=name, Z_i=Z_i, N_i=N_i, Z_f=Z_f, N_f=N_f, A=A, g_pp=g_pp,
        converged=(rhb_i.converged && rhb_f.converged),
        E_i=rhb_i.E_tot, E_f=rhb_f.E_tot,
        r_ch_i=rhb_i.r_ch, r_ch_f=rhb_f.r_ch,
        ikeda_i=ik_i, ikeda_f=ik_f,
        M_GT_2nu=M2nu,
        M_F_arg=res0nu.arg.M_F, M_GT_arg=res0nu.arg.M_GT, M_T_arg=res0nu.arg.M_T, M0nu_arg=M0nu_arg,
        M_F_jas=res0nu.jas.M_F, M_GT_jas=res0nu.jas.M_GT, M_T_jas=res0nu.jas.M_T, M0nu_jas=M0nu_jas,
        multipoles=res0nu.multipoles,
        rhb_i=rhb_i, rhb_f=rhb_f, res0nu=res0nu,
    )
end

survey_0nubb_isotope(name::String, Z_i::Int, N_i::Int; kwargs...) =
    survey_0nubb_isotope(Z_i, N_i; name=name, kwargs...)

end # module DoubleBetaPNQRPA
