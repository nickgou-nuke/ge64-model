#!/usr/bin/env julia
#=
Suite #28: Microscopic NL3+TMR RHB + Squared Drazin-Schulz CM-Projected 1- FAM/QRPA
Mirror Isospin Symmetry Breaking (ISB) Benchmark:
  Part A: A = 31 mirror pair (31S: Z=16, N=15 vs. 31P: Z=15, N=16) -- induced IS E1 M0/M1
  Part B: A = 47 mirror pair (47Cr: Z=24, N=23 vs. 47V: Z=23, N=24) -- CED & proton E2 radial boost
  Part C: A = 66 T=1 AGATA cascade pair (66Se: Z=34, N=32 vs. 66Ge: Z=32, N=34) -- pre-beam E1 ISB prediction
=#

using CUDA
using LinearAlgebra
using Printf

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ozaki2_drazin_pinv.jl"))
include(joinpath(@__DIR__, "dirac_walecka_tmr_separable_rhb_gb10.jl"))
using .Ozaki2DrazinPinv

const E2_MEV_FM_28 = 1.4399645
const MIRROR_REPORT_PATH = joinpath(@__DIR__, "runs", "mirror_isb_fam_drazin_report.txt")

function wigner3j_2(j1::Int, j2::Int, j3::Int, m1::Int, m2::Int, m3::Int)::Float64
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
    pref = sqrt(Float64(p1 * p2 * p3))

    kmin = max(0, div(j2 - j3 - m1, 2), div(j1 - j3 + m2, 2))
    kmax = min(a, div(j1 - m1, 2), div(j2 + m2, 2))
    tot = 0.0
    for k in kmin:kmax
        d = factorial(big(k)) *
            factorial(big(a - k)) *
            factorial(big(div(j1 - m1, 2) - k)) *
            factorial(big(div(j2 + m2, 2) - k)) *
            factorial(big(div(j3 - j2 + m1, 2) + k)) *
            factorial(big(div(j3 - j1 - m2, 2) + k))
        tot += (iseven(k) ? 1.0 : -1.0) / Float64(d)
    end
    sgn = iseven(div(j1 - j2 - m3, 2)) ? 1.0 : -1.0
    return sgn * tri * pref * tot
end

function y1_reduced_rme(l_a::Int, j2_a::Int, l_b::Int, j2_b::Int)::Float64
    isodd(l_a + 1 + l_b) && return 0.0
    abs(j2_a - j2_b) <= 2 <= j2_a + j2_b || return 0.0
    phase = iseven(div(j2_a + 1, 2)) ? 1.0 : -1.0
    w3j = wigner3j_2(j2_a, 2, j2_b, 1, 0, -1)
    return phase * sqrt((3.0 / (4.0 * pi)) * Float64((j2_a + 1) * (j2_b + 1))) * w3j
end

struct MirrorDipole2QP
    species::Symbol
    E2qp::Float64
    uv_plus::Float64
    uv_minus::Float64
    z_me::Float64
    r3_me::Float64
    de_ab::Float64
    y1_uv::Float64
    rho_rad::Vector{Float64}
    is_f7d5::Bool
end

function collect_mirror_dipole_pairs(species::Symbol, orb, rq::Vector{Float64}, wq::Vector{Float64})
    n_orb = length(orb.e_sp)
    pairs = MirrorDipole2QP[]
    r_wq = wq .* rq
    r3_wq = wq .* (rq .^ 3)
    fac_z = sqrt(4.0 * pi / 9.0)

    for a in 1:n_orb
        for b in (a + 1):n_orb
            isodd(orb.l[a] + orb.l[b]) || continue
            abs(orb.j2[a] - orb.j2[b]) <= 2 <= orb.j2[a] + orb.j2[b] || continue

            uv_p = orb.u_bcs[a] * orb.v_bcs[b] + orb.v_bcs[a] * orb.u_bcs[b]
            uv_m = orb.u_bcs[a] * orb.v_bcs[b] - orb.v_bcs[a] * orb.u_bcs[b]
            max(abs(uv_p), abs(uv_m)) > 1e-5 || continue

            y1 = y1_reduced_rme(orb.l[a], orb.j2[a], orb.l[b], orb.j2[b])
            abs(y1) > 1e-12 || continue

            E2 = orb.E_qp[a] + orb.E_qp[b]
            ga = @view orb.G_r[:, a]
            gb = @view orb.G_r[:, b]
            fa = @view orb.F_r[:, a]
            fb = @view orb.F_r[:, b]
            rad = ga .* gb .+ fa .* fb
            I1 = dot(r_wq, rad)
            I3 = dot(r3_wq, rad)
            is_f7d5 = (orb.l[a] == 3 && orb.j2[a] == 7 && orb.l[b] == 2 && orb.j2[b] == 5) ||
                      (orb.l[b] == 3 && orb.j2[b] == 7 && orb.l[a] == 2 && orb.j2[a] == 5)
            push!(pairs, MirrorDipole2QP(species, E2, uv_p, uv_m, fac_z * y1 * I1, fac_z * y1 * I3,
                                        orb.e_sp[a] - orb.e_sp[b], fac_z * y1 * uv_p, rad, is_f7d5))
        end
    end
    return pairs
end

function run_mirror_dipole_drazin(nuc::String, Z::Int, N::Int, logline;
                                  N_ho::Int=14, N_quad::Int=140, NB::Int=24, max_kap::Int=6)
    A = Z + N
    rhb = solve_spherical_nl3_tmr(Z, N; N_ho=N_ho, N_quad=N_quad, NB=NB, max_kap=max_kap,
                                  tol=1e-6, max_iter=180, return_orbitals=true)
    p_pairs = collect_mirror_dipole_pairs(:p, rhb.p_orbitals, rhb.rq, rhb.wq)
    n_pairs = collect_mirror_dipole_pairs(:n, rhb.n_orbitals, rhb.rq, rhb.wq)
    pairs = vcat(p_pairs, n_pairs)
    N_2qp = length(pairs)
    @assert N_2qp >= 40 "Expected >= 40 2qp dipole pairs in $nuc, got $N_2qp"

    E_diag = [p.E2qp for p in pairs]
    r2_avg = (Z * rhb.rp_sq + N * rhb.rn_sq) / Float64(A)
    ep = Float64(N) / A
    en = -Float64(Z) / A

    r_cm = zeros(Float64, N_2qp)
    p_cm = zeros(Float64, N_2qp)
    d_E1 = zeros(Float64, N_2qp)
    d_IS1 = zeros(Float64, N_2qp)

    for (idx, p) in enumerate(pairs)
        eff_q = p.species == :p ? ep : en
        r_cm[idx] = (1.0 / A) * p.z_me * p.uv_plus
        p_cm[idx] = (NL3.M / (HBC^2)) * p.de_ab * p.z_me * p.uv_minus
        d_E1[idx] = eff_q * p.z_me * p.uv_plus
        d_IS1[idx] = (p.r3_me - (5.0 / 3.0) * r2_avg * p.z_me) * p.uv_plus
    end

    raw_comm = 2.0 * dot(r_cm, p_cm)
    @assert raw_comm > 0.25 "CM overlap too small in $nuc: $raw_comm"
    p_cm ./= raw_comm

    P_plus = Matrix{Float64}(I, N_2qp, N_2qp) .- (r_cm * p_cm') ./ dot(r_cm, p_cm)
    P_minus = Matrix(P_plus')
    d_E1_phys = P_minus * d_E1
    cm_orth_err = abs(dot(r_cm, d_E1_phys)) / max(1e-12, norm(r_cm) * norm(d_E1_phys))
    @assert cm_orth_err < 1e-12 "CM leakage in d_E1_phys: $cm_orth_err"

    # Ab-initio parameter-free NL3 rho-meson isovector residual interaction (zero target-centroid fitting)
    kappa_rho = ((NL3.grho / NL3.mrho)^2) * (HBC^3)
    w_rho = (3.0 / (4.0 * pi)) * kappa_rho .* (rhb.wq ./ (max.(1e-6, rhb.rq) .^ 2))
    R_iv = zeros(Float64, N_quad, N_2qp)
    @inbounds for (idx, p) in enumerate(pairs)
        tau3 = p.species == :p ? 1.0 : -1.0
        coeff = tau3 * p.y1_uv
        for q in 1:N_quad
            R_iv[q, idx] = coeff * p.rho_rad[q]
        end
    end
    V_res = R_iv' * (w_rho .* R_iv)
    V_res = 0.5 .* (V_res .+ V_res')
    A_raw = diagm(E_diag) .+ V_res
    B_raw = V_res
    S_plus_phys = Symmetric(0.5 .* ((P_minus * (A_raw .+ B_raw) * P_plus) .+ (P_minus * (A_raw .+ B_raw) * P_plus)'))
    S_minus_phys = Symmetric(0.5 .* ((P_plus * (A_raw .- B_raw) * P_minus) .+ (P_plus * (A_raw .- B_raw) * P_minus)'))

    # Full 2N Krein QRPA matrix with exact index-2 CM Jordan block & Squared Drazin-Schulz check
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
    B_sq_D_gpu, _ = Ozaki2DrazinPinv.ozaki_drazin_direct_schulz(
        B_sq_gpu, 1; tol=1e-11, maxiter=140, num_moduli=15, min_dim=64
    )
    Pi_phys_gpu = similar(M_gpu)
    Ozaki2DrazinPinv.crt_dgemm_auto!(Pi_phys_gpu, B_sq_gpu, B_sq_D_gpu; num_moduli=15, min_dim=64)
    Pi_phys = Array(Pi_phys_gpu)
    ann_X = norm(Pi_phys * X_cm) / norm(X_cm)
    ann_P = norm(Pi_phys * P_cm) / norm(P_cm)
    @assert ann_X < 1e-10 && ann_P < 1e-10 "Drazin CM annihilation failed in $nuc: ($ann_X, $ann_P)"

    # SVD-free Drazin electric dipole polarizability on GPU
    Sp_gpu = CuMatrix{Float64}(Matrix(S_plus_phys))
    Sp_D_gpu, _ = Ozaki2DrazinPinv.ozaki_drazin_direct_schulz(
        Sp_gpu, 1; tol=1e-11, maxiter=140, num_moduli=15, min_dim=64
    )
    Sp_D = Array(Sp_D_gpu)
    alphaD_draz = 2.0 * E2_MEV_FM_28 * dot(d_E1_phys, Sp_D * d_E1_phys)

    # Physical 1- QRPA spectrum via CUSOLVER
    vals_sm, vecs_sm = eigen(S_minus_phys)
    keep_m = findall(v -> v > 1e-8, vals_sm)
    Q_phys = vecs_sm[:, keep_m]
    Sm_sub = Symmetric(Q_phys' * S_minus_phys * Q_phys)
    Sp_sub = Symmetric(Q_phys' * S_plus_phys * Q_phys)
    dSm = CuMatrix{Float64}(Matrix(Sm_sub))
    eval_m, evec_m = CUDA.CUSOLVER.syevd!('V', 'U', dSm)
    CUDA.synchronize()
    Vm = Array(evec_m)
    Sm_half = Vm * diagm(sqrt.(Array(eval_m))) * Vm'
    dOm2 = CuMatrix{Float64}(Matrix(Symmetric(Sm_half * Matrix(Sp_sub) * Sm_half)))
    eval_o2, evec_o2 = CUDA.CUSOLVER.syevd!('V', 'U', dOm2)
    CUDA.synchronize()
    eo2 = Array(eval_o2)
    Vo2 = Array(evec_o2)
    perm = sortperm(eo2)
    eo2 = eo2[perm]
    Vo2 = Vo2[:, perm]
    omega = sqrt.(max.(1e-6, eo2))
    XpY = Q_phys * (Sm_half * Vo2) .* transpose(1.0 ./ sqrt.(omega))
    b_e1 = vec(d_E1_phys' * XpY) .^ 2
    alphaD_spec = 2.0 * E2_MEV_FM_28 * sum(b_e1[n] / omega[n] for n in 1:length(omega))
    alphaD_err = abs(alphaD_draz - alphaD_spec) / alphaD_spec
    @assert alphaD_err < 1e-8 "alphaD mismatch in $nuc: $alphaD_err"

    # Dynamic low-energy pygmy/valence window below 0.65 * E_gdr and total E1 sum m0
    E_gdr = omega[argmax(b_e1)]
    low_mask = omega .<= 0.65 * E_gdr
    m0_low = sum(low_mask) > 0 ? sum(b_e1[low_mask]) : 0.0
    m0_tot = sum(b_e1)

    # Single-transition 1f7/2 <-> 0d5/2 doorway dressed by the Drazin-filtered GDR response
    f7d5_idxs = findall(p -> p.is_f7d5, pairs)
    b_e1_f7d5_bare = 0.0
    b_e1_f7d5_dressed = 0.0
    omega_f7d5 = 0.0
    if !isempty(f7d5_idxs)
        best_i = f7d5_idxs[argmin([pairs[i].E2qp for i in f7d5_idxs])]
        b_e1_f7d5_bare = d_E1_phys[best_i]^2
        e_dw = zeros(Float64, N_2qp)
        e_dw[best_i] = 1.0
        e_dw_phys = P_minus * e_dw
        e_dw_phys ./= max(1e-12, norm(e_dw_phys))
        ov = vec(e_dw_phys' * XpY)
        n_dw = argmax(abs.(ov))
        omega_f7d5 = omega[n_dw]
        b_e1_f7d5_dressed = b_e1[n_dw]
    end
    rp = sqrt(rhb.rp_sq)
    rn = sqrt(rhb.rn_sq)
    logline(@sprintf("  %-5s (Z=%2d,N=%2d): E=%.3f MeV, rp=%.4f, rn=%.4f, r_ch=%.4f, skin=%.4f fm | N2qp=%3d | alphaD=%.4f fm^3 (err=%.1e) | m0_tot=%.4f, m0(<12)=%.4f | ||Pi*Xcm||=%.1e",
                     nuc, Z, N, rhb.E_tot, rp, rn, rhb.r_ch, rhb.r_skin, N_2qp,
                     alphaD_draz, alphaD_err, m0_tot, m0_low, ann_X))
    return (nuc=nuc, Z=Z, N=N, rhb=rhb, rp=rp, rn=rn,
            alphaD=alphaD_draz, m0_tot=m0_tot, m0_low=m0_low,
            b_e1_f7d5_bare=b_e1_f7d5_bare, b_e1_f7d5_dressed=b_e1_f7d5_dressed, omega_f7d5=omega_f7d5,
            cm_orth_err=cm_orth_err, ann_X=ann_X, ann_P=ann_P, alphaD_err=alphaD_err)
end

function species_kato_trace(orbA, orbB, wq::Vector{Float64})
    drho2 = 0.0
    dR2 = 0.0
    kappas = unique(orbA.kappa)
    for kap in kappas
        idxA = findall(==(kap), orbA.kappa)
        idxB = findall(==(kap), orbB.kappa)
        (isempty(idxA) || isempty(idxB)) && continue
        deg = Float64(orbA.j2[idxA[1]] + 1)

        tr_rhoA2 = sum(orbA.v_bcs[a]^4 for a in idxA)
        tr_rhoB2 = sum(orbB.v_bcs[b]^4 for b in idxB)
        cross_rho = 0.0
        cross_R = 0.0
        @inbounds for a in idxA
            va = orbA.v_bcs[a]
            ua = orbA.u_bcs[a]
            va2 = va * va
            ga = @view orbA.G_r[:, a]
            fa = @view orbA.F_r[:, a]
            for b in idxB
                vb = orbB.v_bcs[b]
                ub = orbB.u_bcs[b]
                s_ab = 0.0
                for q in eachindex(wq)
                    s_ab += wq[q] * (ga[q] * orbB.G_r[q, b] + fa[q] * orbB.F_r[q, b])
                end
                s2 = s_ab * s_ab
                cross_rho += va2 * (vb * vb) * s2
                uv_ov = va * vb + ua * ub
                cross_R += s2 * (uv_ov * uv_ov)
            end
        end
        drho2 += deg * max(0.0, tr_rhoA2 + tr_rhoB2 - 2.0 * cross_rho)
        dR2 += deg * max(0.0, Float64(length(idxA) + length(idxB)) - 2.0 * cross_R)
    end
    return (drho2=drho2, dR2=dR2)
end

function mirror_kato_overlap_traces(rhbA, rhbB)
    pn = species_kato_trace(rhbA.p_orbitals, rhbB.n_orbitals, rhbA.wq)
    np = species_kato_trace(rhbA.n_orbitals, rhbB.p_orbitals, rhbA.wq)
    return (tr_drho2 = pn.drho2 + np.drho2, tr_dR2 = pn.dR2 + np.dR2)
end

function build_mirror_channel_blocks(orb, sw::Vector{Float64})
    nq = length(sw)
    dim = 2 * nq
    by_chan = Dict{Tuple{Int, Int}, Vector{Int}}()
    for a in 1:length(orb.e_sp)
        k = (orb.l[a], orb.j2[a])
        push!(get!(by_chan, k, Int[]), a)
    end
    blocks = Dict{Tuple{Int, Int}, NamedTuple{(:rho, :kap, :psis, :idem_err), Tuple{Matrix{Float64}, Matrix{Float64}, Matrix{Float64}, Float64}}}()
    for (k, idxs) in by_chan
        rho = zeros(Float64, dim, dim)
        kap = zeros(Float64, dim, dim)
        psis = Matrix{Float64}(undef, dim, length(idxs))
        for (col, a) in enumerate(idxs)
            psi = vcat(sw .* orb.G_r[:, a], sw .* orb.F_r[:, a])
            psis[:, col] .= psi
            v2 = orb.v_bcs[a]^2
            uv = orb.u_bcs[a] * orb.v_bcs[a]
            if v2 > 1e-16
                rho .+= v2 .* (psi * psi')
            end
            if abs(uv) > 1e-16
                kap .+= uv .* (psi * psi')
            end
        end
        res1 = rho * rho + kap * kap - rho
        res2 = rho * kap - kap * rho
        idem_err = sqrt(2.0 * sum(abs2, res1) + 2.0 * sum(abs2, res2))
        blocks[k] = (rho=rho, kap=kap, psis=psis, idem_err=idem_err)
    end
    return blocks
end

function compute_mirror_kato_overlap(rhb_plus, rhb_minus)
    @assert length(rhb_plus.rq) == length(rhb_minus.rq) "Mirror mesh mismatch"
    @assert norm(rhb_plus.rq .- rhb_minus.rq) < 1e-12 "Mirror radial nodes mismatch"
    nq = length(rhb_plus.rq)
    dim = 2 * nq
    sw = sqrt.(rhb_plus.wq)
    r2_diag = vcat(rhb_plus.rq .^ 2, rhb_plus.rq .^ 2)

    p_plus = build_mirror_channel_blocks(rhb_plus.p_orbitals, sw)
    n_plus = build_mirror_channel_blocks(rhb_plus.n_orbitals, sw)
    p_minus = build_mirror_channel_blocks(rhb_minus.p_orbitals, sw)
    n_minus = build_mirror_channel_blocks(rhb_minus.n_orbitals, sw)

    all_keys = sort!(collect(union(keys(p_plus), keys(n_plus), keys(p_minus), keys(n_minus))))
    Z0 = zeros(Float64, dim, dim)
    P0 = zeros(Float64, dim, 0)

    tr_upsilon_rho = 0.0
    tr_upsilon_nambu = 0.0
    max_idem_err = 0.0
    delta_r2_tot = 0.0
    miv_r2_sum = 0.0
    norm_O_sq = 0.0

    for k in all_keys
        j2 = k[2]
        mult = Float64(j2 + 1)

        bp_p = get(p_plus, k, nothing)
        bn_p = get(n_plus, k, nothing)
        bp_m = get(p_minus, k, nothing)
        bn_m = get(n_minus, k, nothing)

        for b in (bp_p, bn_p, bp_m, bn_m)
            if b !== nothing && b.idem_err > max_idem_err
                max_idem_err = b.idem_err
            end
        end

        rho_pp = bp_p === nothing ? Z0 : bp_p.rho
        kap_pp = bp_p === nothing ? Z0 : bp_p.kap
        rho_nm = bn_m === nothing ? Z0 : bn_m.rho
        kap_nm = bn_m === nothing ? Z0 : bn_m.kap

        rho_np = bn_p === nothing ? Z0 : bn_p.rho
        kap_np = bn_p === nothing ? Z0 : bn_p.kap
        rho_pm = bp_m === nothing ? Z0 : bp_m.rho
        kap_pm = bp_m === nothing ? Z0 : bp_m.kap

        drho_pn = rho_pp .- rho_nm
        dkap_pn = kap_pp .- kap_nm
        drho_np = rho_np .- rho_pm
        dkap_np = kap_np .- kap_pm

        tr_upsilon_rho += mult * (sum(abs2, drho_pn) + sum(abs2, drho_np))
        tr_upsilon_nambu += mult * (
            2.0 * sum(abs2, drho_pn) + 2.0 * sum(abs2, dkap_pn) +
            2.0 * sum(abs2, drho_np) + 2.0 * sum(abs2, dkap_np)
        )

        delta_r2_tot += mult * (dot(r2_diag, diag(drho_pn)) + dot(r2_diag, diag(drho_np)))
        miv_r2_sum += mult * (dot(r2_diag, diag(drho_pn)) - dot(r2_diag, diag(drho_np)))

        Psi_cat = hcat(
            bp_p === nothing ? P0 : bp_p.psis,
            bn_p === nothing ? P0 : bn_p.psis,
            bp_m === nothing ? P0 : bp_m.psis,
            bn_m === nothing ? P0 : bn_m.psis
        )
        if size(Psi_cat, 2) > 0
            F = svd(Psi_cat)
            keep_q = count(>(1e-10), F.S)
            if keep_q > 0
                Q_k = F.U[:, 1:keep_q]
                O_q = Q_k' * (r2_diag .* Q_k)
                norm_O_sq += mult * 2.0 * sum(abs2, O_q)
            end
        end
    end

    cs_lhs = delta_r2_tot^2
    miv_cs_lhs = miv_r2_sum^2
    cs_rhs = norm_O_sq * tr_upsilon_rho
    cs_ratio = sqrt(cs_lhs / max(1e-30, cs_rhs))
    miv_cs_ratio = sqrt(miv_cs_lhs / max(1e-30, cs_rhs))
    return (
        tr_upsilon_rho=tr_upsilon_rho,
        tr_upsilon_nambu=tr_upsilon_nambu,
        max_idem_err=max_idem_err,
        delta_r2_tot=delta_r2_tot,
        miv_r2_sum=miv_r2_sum,
        cs_lhs=cs_lhs,
        miv_cs_lhs=miv_cs_lhs,
        cs_rhs=cs_rhs,
        cs_ratio=cs_ratio,
        miv_cs_ratio=miv_cs_ratio,
    )
end

function run_suite28()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    t0 = time()
    logline("=== Suite #28: Microscopic NL3+TMR RHB + Drazin-CM FAM Mirror ISB Benchmark (GB10) ===")

    # Part A: A = 31 mirror pair (31S vs 31P) -- Tonev E1 ISB anomaly (M0 / M1)
    logline("\n[Part A] A = 31 Mirror Pair: 31S (Z=16, N=15) vs 31P (Z=15, N=16)")
    s31 = run_mirror_dipole_drazin("31S", 16, 15, logline; N_ho=14, N_quad=140, NB=24, max_kap=6)
    p31 = run_mirror_dipole_drazin("31P", 15, 16, logline; N_ho=14, N_quad=140, NB=24, max_kap=6)
    ced_31 = s31.rhb.E_tot - p31.rhb.E_tot
    drp_31 = s31.rp - p31.rp
    r_e1_31 = s31.alphaD / p31.alphaD
    # Extract effective induced M0/M1 from R = ((1 - x)/(1 + x))^2 (taking branch sign from R)
    sr_31 = sqrt(r_e1_31)
    m0_over_m1_31 = abs(1.0 - sr_31) / (1.0 + sr_31)
    kato_31 = mirror_kato_overlap_traces(s31.rhb, p31.rhb)
    logline(@sprintf("  A=31 Mirror Observables: CED=%.4f MeV | delta_rp=%.5f fm | R(alphaD 31S/31P)=%.5f | inferred |M0/M1|_bulk=%.4f | Kato Tr(d_rho^2)=%.5e, Tr(d_R^2)=%.5e",
                     ced_31, drp_31, r_e1_31, m0_over_m1_31, kato_31.tr_drho2, kato_31.tr_dR2))
    if s31.b_e1_f7d5_dressed > 0.0 && p31.b_e1_f7d5_dressed > 0.0
        r_dw_31 = s31.b_e1_f7d5_dressed / p31.b_e1_f7d5_dressed
        sr_dw = sqrt(r_dw_31)
        m0_m1_dw = abs(1.0 - sr_dw) / (1.0 + sr_dw)
        quench_s = s31.b_e1_f7d5_dressed / max(1e-18, s31.b_e1_f7d5_bare)
        quench_p = p31.b_e1_f7d5_dressed / max(1e-18, p31.b_e1_f7d5_bare)
        logline(@sprintf("  A=31 1f7/2->0d5/2 Doorway (E=%.2f/%.2f MeV): B_dress(31S)=%.4e, B_dress(31P)=%.4e e^2fm^2 (GDR quench=%.3f/%.3f) | R_dw=%.4f | |M0/M1|_dw=%.4f",
                         s31.omega_f7d5, p31.omega_f7d5, s31.b_e1_f7d5_dressed, p31.b_e1_f7d5_dressed,
                         quench_s, quench_p, r_dw_31, m0_m1_dw))
    end
    @assert kato_31.tr_drho2 > 0.0 && kato_31.tr_dR2 > 0.0 "Expected nonzero Kato overlap in 31S-31P"
    kato_31 = compute_mirror_kato_overlap(s31.rhb, p31.rhb)
    logline(@sprintf("  A=31 Super-Grassmannian Kato Overlap: Tr(Upsilon_T^Nambu)=%.5f | Tr(Upsilon_T^rho)=%.5f | ||R^2-R||=%.1e | |Delta<r^2>|=%.4f fm^2 <= %.4f fm^2 (CS=%.4f) | |Sum_MIV(r^2)|=%.4f fm^2 (CS=%.4f)",
                     kato_31.tr_upsilon_nambu, kato_31.tr_upsilon_rho, kato_31.max_idem_err,
                     abs(kato_31.delta_r2_tot), sqrt(kato_31.cs_rhs), kato_31.cs_ratio,
                     abs(kato_31.miv_r2_sum), kato_31.miv_cs_ratio))
    @assert kato_31.tr_upsilon_nambu > 0.0 && kato_31.tr_upsilon_rho > 0.0
    @assert kato_31.max_idem_err < 1e-10 "Nambu idempotency error too large in A=31: $(kato_31.max_idem_err)"
    @assert kato_31.cs_lhs <= kato_31.cs_rhs + 1e-10 "Cauchy-Schwarz ISB violation in A=31"
    @assert kato_31.miv_cs_lhs <= kato_31.cs_rhs + 1e-10 "Isovector M1/r^2 Kato bound violation in A=31"
    @assert ced_31 > 3.5 "Expected positive Coulomb displacement energy in 31S-31P, got $ced_31"
    @assert drp_31 > 0.0 "Expected proton radial swelling in 31S vs 31P, got $drp_31"

    # Part B: A = 47 mirror pair (47Cr vs 47V) -- CED & proton E2 radial boost without effective charges
    logline("\n[Part B] A = 47 Mirror Pair: 47Cr (Z=24, N=23) vs 47V (Z=23, N=24)")
    cr47 = solve_spherical_nl3_tmr(24, 23; N_ho=14, N_quad=140, NB=24, max_kap=6, tol=1e-6, max_iter=180, return_orbitals=true)
    v47  = solve_spherical_nl3_tmr(23, 24; N_ho=14, N_quad=140, NB=24, max_kap=6, tol=1e-6, max_iter=180, return_orbitals=true)
    rp_cr47 = sqrt(cr47.rp_sq)
    rp_v47 = sqrt(v47.rp_sq)
    ced_47 = cr47.E_tot - v47.E_tot
    drp_47 = rp_cr47 - rp_v47
    r_e2_rad_47 = (cr47.rp_sq / v47.rp_sq)^2
    logline(@sprintf("  47Cr (Z=24,N=23): E=%.3f MeV, rp=%.4f, rn=%.4f, r_ch=%.4f, skin=%.4f fm, gap_p=%.3f MeV",
                     cr47.E_tot, rp_cr47, sqrt(cr47.rn_sq), cr47.r_ch, cr47.r_skin, cr47.gap_p))
    logline(@sprintf("  47V  (Z=23,N=24): E=%.3f MeV, rp=%.4f, rn=%.4f, r_ch=%.4f, skin=%.4f fm, gap_n=%.3f MeV",
                     v47.E_tot, rp_v47, sqrt(v47.rn_sq), v47.r_ch, v47.r_skin, v47.gap_n))
    kato_47 = mirror_kato_overlap_traces(cr47, v47)
    logline(@sprintf("  A=47 Mirror Observables: CED=%.4f MeV | delta_rp=%.5f fm | radial E2 ratio (rp^2_Cr/rp^2_V)^2=%.5f (>1 => shorter tau(47Cr)) | Kato Tr(d_rho^2)=%.5e, Tr(d_R^2)=%.5e",
                     ced_47, drp_47, r_e2_rad_47, kato_47.tr_drho2, kato_47.tr_dR2))
    @assert kato_47.tr_drho2 > 0.0 && kato_47.tr_dR2 > 0.0 "Expected nonzero Kato overlap in 47Cr-47V"
    kato_47 = compute_mirror_kato_overlap(cr47, v47)
    logline(@sprintf("  A=47 Super-Grassmannian Kato Overlap: Tr(Upsilon_T^Nambu)=%.5f | Tr(Upsilon_T^rho)=%.5f | ||R^2-R||=%.1e | |Delta<r^2>|=%.4f fm^2 <= %.4f fm^2 (CS=%.4f) | |Sum_MIV(r^2)|=%.4f fm^2 (CS=%.4f)",
                     kato_47.tr_upsilon_nambu, kato_47.tr_upsilon_rho, kato_47.max_idem_err,
                     abs(kato_47.delta_r2_tot), sqrt(kato_47.cs_rhs), kato_47.cs_ratio,
                     abs(kato_47.miv_r2_sum), kato_47.miv_cs_ratio))
    @assert kato_47.tr_upsilon_nambu > 0.0 && kato_47.tr_upsilon_rho > 0.0
    @assert kato_47.max_idem_err < 1e-10 "Nambu idempotency error too large in A=47: $(kato_47.max_idem_err)"
    @assert kato_47.cs_lhs <= kato_47.cs_rhs + 1e-10 "Cauchy-Schwarz ISB violation in A=47"
    @assert kato_47.miv_cs_lhs <= kato_47.cs_rhs + 1e-10 "Isovector M1/r^2 Kato bound violation in A=47"
    @assert ced_47 > 5.0 "Expected positive Coulomb displacement energy in 47Cr-47V, got $ced_47"
    @assert r_e2_rad_47 > 1.0 "Expected enhanced proton radial E2 scale in 47Cr over 47V"

    # Part C: A = 66 T=1 AGATA cascade pair (66Se vs 66Ge) -- pre-beam E1 ISB prediction
    logline("\n[Part C] A = 66 T=1 AGATA Cascade Mirror Pair: 66Se (Z=34, N=32) vs 66Ge (Z=32, N=34)")
    se66 = run_mirror_dipole_drazin("66Se", 34, 32, logline; N_ho=14, N_quad=140, NB=24, max_kap=6)
    ge66 = run_mirror_dipole_drazin("66Ge", 32, 34, logline; N_ho=14, N_quad=140, NB=24, max_kap=6)
    ced_66 = se66.rhb.E_tot - ge66.rhb.E_tot
    drp_66 = se66.rp - ge66.rp
    r_e1_66 = se66.alphaD / ge66.alphaD
    sr_66 = sqrt(r_e1_66)
    m0_over_m1_66 = abs(1.0 - sr_66) / (1.0 + sr_66)
    kato_66 = mirror_kato_overlap_traces(se66.rhb, ge66.rhb)
    logline(@sprintf("  A=66 Mirror Observables: CED=%.4f MeV | delta_rp=%.5f fm | R(alphaD 66Se/66Ge)=%.5f | inferred |M0/M1|=%.4f | Kato Tr(d_rho^2)=%.5e, Tr(d_R^2)=%.5e",
                     ced_66, drp_66, r_e1_66, m0_over_m1_66, kato_66.tr_drho2, kato_66.tr_dR2))
    @assert kato_66.tr_drho2 > 0.0 && kato_66.tr_dR2 > 0.0 "Expected nonzero Kato overlap in 66Se-66Ge"
    kato_66 = compute_mirror_kato_overlap(se66.rhb, ge66.rhb)
    logline(@sprintf("  A=66 Super-Grassmannian Kato Overlap: Tr(Upsilon_T^Nambu)=%.5f | Tr(Upsilon_T^rho)=%.5f | ||R^2-R||=%.1e | |Delta<r^2>|=%.4f fm^2 <= %.4f fm^2 (CS=%.4f) | |Sum_MIV(r^2)|=%.4f fm^2 (CS=%.4f)",
                     kato_66.tr_upsilon_nambu, kato_66.tr_upsilon_rho, kato_66.max_idem_err,
                     abs(kato_66.delta_r2_tot), sqrt(kato_66.cs_rhs), kato_66.cs_ratio,
                     abs(kato_66.miv_r2_sum), kato_66.miv_cs_ratio))
    @assert kato_66.tr_upsilon_nambu > 0.0 && kato_66.tr_upsilon_rho > 0.0
    @assert kato_66.max_idem_err < 1e-10 "Nambu idempotency error too large in A=66: $(kato_66.max_idem_err)"
    @assert kato_66.cs_lhs <= kato_66.cs_rhs + 1e-10 "Cauchy-Schwarz ISB violation in A=66"
    @assert kato_66.miv_cs_lhs <= kato_66.cs_rhs + 1e-10 "Isovector M1/r^2 Kato bound violation in A=66"
    @assert ced_66 > 8.0 "Expected positive Coulomb displacement energy in 66Se-66Ge, got $ced_66"
    @assert drp_66 > 0.0 "Expected proton radial swelling in 66Se vs 66Ge"

    elapsed = time() - t0
    logline(@sprintf("\nTotal GB10 Mirror ISB Suite #28 runtime: %.2f s", elapsed))
    logline("ALL_MIRROR_ISB_FAM_DRAZIN_PASSED")
    mkpath(dirname(MIRROR_REPORT_PATH))
    write(MIRROR_REPORT_PATH, join(lines, "\n") * "\n")
end

run_suite28()
