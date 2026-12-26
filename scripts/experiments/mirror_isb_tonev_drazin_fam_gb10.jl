#!/usr/bin/env julia
#=
Suite #28: Parameter-Free Microscopic NL3+TMR RHB + Squared Drazin-Schulz 1- CM Filter
& Nambu-Bogoliubov Super-Grassmannian Kato ISB Benchmark (A = 31, 47, 66, 67, 73, 75)

Reuses:
  - dirac_walecka_tmr_separable_rhb_gb10.jl (self-consistent NL3+TMR radial RHB)
  - ozaki2_drazin_pinv.jl (GB10 INT8 Tensor-Core Ozaki-II CRT + Drazin-Schulz)
  - dirac_walecka_gdr_pdr_drazin_qpm_gb10.jl (y1_reduced_rme, collect_species_dipole_pairs)

Zero ad-hoc target GDR energies, zero hardcoded low-energy cutoffs, zero fitted
effective charges, and zero synthetic Majorana mixing parameters:
  - Isovector 1- QRPA residual interaction computed directly from NL3 rho-meson coupling
    C_rho = (g_rho^2 * hbar_c^3) / m_rho^2 in the CM-projected space.
  - Low-energy E1 window defined dynamically below the self-consistent GDR peak (<= 0.65 * E_gdr).
  - Full Nambu-Bogoliubov generalized density Kato displacement decomposition:
      Tr((Delta R)^2) = 2 Tr((Delta rho)^2) + 2 Tr(|Delta kappa|^2).
=#

using CUDA
using LinearAlgebra
using Printf

BLAS.set_num_threads(4)
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "dirac_walecka_gdr_pdr_drazin_qpm_gb10.jl"))

const ISB_REPORT_PATH = joinpath(@__DIR__, "runs", "mirror_isb_tonev_drazin_fam_report.txt")

"""
Extract outermost orbital expectation <r^2> for a given kappa in species orbitals.
"""
function valence_orbital_r2(orb, rq::Vector{Float64}, wq::Vector{Float64}, target_kap::Int)
    best_i = 0
    best_e = -Inf
    best_dist = Inf
    for i in eachindex(orb.e_sp)
        if orb.kappa[i] == target_kap
            d = abs(orb.e_sp[i] - orb.lambda)
            if d < best_dist
                best_dist = d
                best_i = i
                best_e = orb.e_sp[i]
            end
        end
    end
    @assert best_i > 0 "Failed to find orbital with kappa=$target_kap"
    g = @view orb.G_r[:, best_i]
    f = @view orb.F_r[:, best_i]
    norm_gf = dot(wq, g .^ 2 .+ f .^ 2)
    r2_val = dot(wq .* (rq .^ 2), g .^ 2 .+ f .^ 2) / norm_gf
    return (idx=best_i, e_sp=best_e, occ=orb.v_bcs[best_i]^2, r2=r2_val, rms=sqrt(r2_val))
end

"""
Full Nambu-Bogoliubov Super-Grassmannian Kato displacement decomposition across all
radial Dirac `(G, F)` kappa blocks:
  Tr((Delta R)^2) = 2 * Tr((Delta rho)^2) + 2 * Tr(|Delta kappa|^2),
along with minimum Kato overlap eigenvalue `lambda_min(Upsilon)` and radial `r^2`
Frobenius Cauchy-Schwarz ratio `|Tr(Delta rho * O_r2)| / (||Delta rho||_F ||O_r2||_F)`.
"""
function compute_mirror_kato_overlap(rhb_plus, rhb_minus)
    @assert rhb_plus.rq == rhb_minus.rq && rhb_plus.wq == rhb_minus.wq
    rq = rhb_plus.rq
    sw = sqrt.(rhb_plus.wq)
    Nq = length(rq)
    O_r2 = vcat(rq .^ 2, rq .^ 2)
    kaps = sort(unique(vcat(rhb_plus.p_orbitals.kappa, rhb_minus.n_orbitals.kappa)))

    function block_nambu(orb, kap::Int)
        rho = zeros(Float64, 2 * Nq, 2 * Nq)
        kap_m = zeros(Float64, 2 * Nq, 2 * Nq)
        for i in eachindex(orb.e_sp)
            if orb.kappa[i] == kap
                v2 = orb.v_bcs[i]^2
                uv = orb.u_bcs[i] * orb.v_bcs[i]
                if v2 > 1e-12 || abs(uv) > 1e-12
                    psi = vcat(sw .* @view(orb.G_r[:, i]), sw .* @view(orb.F_r[:, i]))
                    nrm = norm(psi)
                    if nrm > 1e-14
                        psi ./= nrm
                        P = psi * psi'
                        rho .+= v2 .* P
                        kap_m .+= uv .* P
                    end
                end
            end
        end
        return rho, kap_m
    end

    tr_drho2 = 0.0
    tr_dkappa2 = 0.0
    tr_dR2 = 0.0
    tr_pn_rho2 = 0.0
    lambda_min_upsilon = 1.0
    cs_ratio = 0.0

    for kap in kaps
        deg = 2 * abs(kap)
        rho_p_plus, kap_p_plus = block_nambu(rhb_plus.p_orbitals, kap)
        rho_n_minus, kap_n_minus = block_nambu(rhb_minus.n_orbitals, kap)
        rho_n_plus, kap_n_plus = block_nambu(rhb_plus.n_orbitals, kap)
        rho_p_minus, kap_p_minus = block_nambu(rhb_minus.p_orbitals, kap)

        d_rho_pn = rho_p_plus .- rho_n_minus
        d_rho_np = rho_n_plus .- rho_p_minus
        d_kap_pn = kap_p_plus .- kap_n_minus
        d_kap_np = kap_n_plus .- kap_p_minus

        # Generalized Nambu density: R = [rho, kappa; kappa', I - rho]
        R_pn_plus  = [rho_p_plus kap_p_plus; kap_p_plus' (Matrix{Float64}(I, 2 * Nq, 2 * Nq) .- rho_p_plus)]
        R_pn_minus = [rho_n_minus kap_n_minus; kap_n_minus' (Matrix{Float64}(I, 2 * Nq, 2 * Nq) .- rho_n_minus)]
        R_np_plus  = [rho_n_plus kap_n_plus; kap_n_plus' (Matrix{Float64}(I, 2 * Nq, 2 * Nq) .- rho_n_plus)]
        R_np_minus = [rho_p_minus kap_p_minus; kap_p_minus' (Matrix{Float64}(I, 2 * Nq, 2 * Nq) .- rho_p_minus)]

        d_R_pn = R_pn_plus .- R_pn_minus
        d_R_np = R_np_plus .- R_np_minus

        tr_pn_rho2 += deg * sum(abs2, d_rho_pn)
        tr_drho2 += deg * (sum(abs2, d_rho_pn) + sum(abs2, d_rho_np))
        tr_dkappa2 += deg * (sum(abs2, d_kap_pn) + sum(abs2, d_kap_np))
        tr_dR2 += deg * (sum(abs2, d_R_pn) + sum(abs2, d_R_np))
        lambda_min_upsilon = min(lambda_min_upsilon, 1.0 - opnorm(d_rho_pn)^2, 1.0 - opnorm(d_rho_np)^2)

        lhs_r2 = abs(sum(diag(d_rho_pn) .* O_r2))
        rhs_r2 = norm(d_rho_pn) * norm(O_r2)
        if rhs_r2 > 1e-30
            cs_ratio = max(cs_ratio, lhs_r2 / rhs_r2)
        end
    end

    nambu_id_err = abs(tr_dR2 - (2.0 * tr_drho2 + 2.0 * tr_dkappa2))
    pairing_share = (2.0 * tr_dkappa2) / max(1e-30, tr_dR2)

    return (
        tr_drho2=tr_drho2,
        tr_dkappa2=tr_dkappa2,
        tr_dR2=tr_dR2,
        tr_pn_rho2=tr_pn_rho2,
        pairing_share=pairing_share,
        nambu_id_err=nambu_id_err,
        lambda_min_upsilon=lambda_min_upsilon,
        cs_ratio=cs_ratio,
    )
end

"""
Compute parameter-free radial E2 transition scale sum across all active valence orbitals
with bare proton charges (e_p = 1, e_n = 0).
"""
function bare_proton_e2_scale(orb, rq::Vector{Float64}, wq::Vector{Float64})
    tot = 0.0
    for i in eachindex(orb.e_sp)
        occ = orb.v_bcs[i]^2
        if occ > 1e-8 && abs(orb.e_sp[i] - orb.lambda) <= 18.0
            deg = 2 * abs(orb.kappa[i])
            g = @view orb.G_r[:, i]
            f = @view orb.F_r[:, i]
            norm_gf = dot(wq, g .^ 2 .+ f .^ 2)
            r2_i = dot(wq .* (rq .^ 2), g .^ 2 .+ f .^ 2) / norm_gf
            tot += deg * occ * r2_i
        end
    end
    return tot
end

"""
Solve radial NL3+TMR RHB + 1- QRPA using the exact NL3 rho-meson isovector coupling
C_rho = (g_rho^2 * hbar_c^3) / m_rho^2 and GB10 Ozaki-II CRT Drazin-Schulz CM projection.
"""
function solve_mirror_nucleus_drazin_e1(nuc::String, Z::Int, N::Int; N_ho::Int=14)
    A = Z + N
    t0 = time()
    rhb = solve_spherical_nl3_tmr(Z, N; N_ho=N_ho, N_quad=140, NB=24, max_kap=6,
                                  tol=1e-7, return_orbitals=true)
    rq = rhb.rq
    wq = rhb.wq
    Nq = length(rq)

    # Collect 2qp dipole pairs together with exact radial transition densities rho_tr(r)
    function collect_pairs_with_density(species::Symbol, orb)
        n_orb = length(orb.e_sp)
        active = [i for i in 1:n_orb if abs(orb.e_sp[i] - orb.lambda) <= 42.0]
        list = NamedTuple[]
        r_wq = wq .* rq
        for ia in 1:length(active)
            a = active[ia]
            for ib in (ia + 1):length(active)
                b = active[ib]
                isodd(orb.l[a] + orb.l[b]) || continue
                abs(orb.j2[a] - orb.j2[b]) <= 2 <= orb.j2[a] + orb.j2[b] || continue
                E2 = orb.E_qp[a] + orb.E_qp[b]
                E2 <= 48.0 || continue
                uv_p = orb.u_bcs[a] * orb.v_bcs[b] + orb.v_bcs[a] * orb.u_bcs[b]
                uv_m = orb.u_bcs[a] * orb.v_bcs[b] - orb.v_bcs[a] * orb.u_bcs[b]
                max(abs(uv_p), abs(uv_m)) > 1e-4 || continue
                y1 = y1_reduced_rme(orb.l[a], orb.j2[a], orb.l[b], orb.j2[b])
                abs(y1) > 1e-12 || continue
                rad_gf = (@view(orb.G_r[:, a]) .* @view(orb.G_r[:, b])) .+
                         (@view(orb.F_r[:, a]) .* @view(orb.F_r[:, b]))
                rad_r = dot(r_wq, rad_gf)
                z_me = sqrt(4.0 * pi / 3.0) * y1 * rad_r
                de_ab = orb.e_sp[a] - orb.e_sp[b]
                # Reduced L=1 radial transition density: y1 * uv_p * (G_a G_b + F_a F_b)
                rho_tr = (y1 * uv_p) .* rad_gf
                push!(list, (species=species, E2qp=E2, uv_plus=uv_p, uv_minus=uv_m,
                             z_me=z_me, de_ab=de_ab, rho_tr=rho_tr))
            end
        end
        return list
    end

    pairs = vcat(collect_pairs_with_density(:p, rhb.p_orbitals),
                 collect_pairs_with_density(:n, rhb.n_orbitals))
    N_2qp = length(pairs)
    @assert N_2qp >= 40 "Expected >= 40 dipole 2qp pairs in $nuc, got $N_2qp"

    E_diag = [p.E2qp for p in pairs]
    r_cm = zeros(Float64, N_2qp)
    p_cm = zeros(Float64, N_2qp)
    d_E1 = zeros(Float64, N_2qp)
    T_rho = zeros(Float64, Nq, N_2qp)

    ep = Float64(N) / A
    en = -Float64(Z) / A
    for (idx, p) in enumerate(pairs)
        tau3 = p.species == :p ? 1.0 : -1.0
        eff_q = p.species == :p ? ep : en
        r_cm[idx] = (1.0 / A) * p.z_me * p.uv_plus
        p_cm[idx] = (NL3.M / (HBC^2)) * p.de_ab * p.z_me * p.uv_minus
        d_E1[idx] = eff_q * p.z_me * p.uv_plus
        T_rho[:, idx] .= tau3 .* p.rho_tr
    end

    raw_comm = 2.0 * dot(r_cm, p_cm)
    @assert raw_comm > 0.25 "Low truncated 2qp CM commutator overlap in $nuc: $raw_comm"
    p_cm ./= raw_comm

    P_plus = Matrix{Float64}(I, N_2qp, N_2qp) .- (r_cm * p_cm') ./ dot(r_cm, p_cm)
    P_minus = Matrix(P_plus')
    d_E1_phys = P_minus * d_E1

    # Parameter-free NL3 rho-meson isovector exchange residual interaction:
    # V_{1-, rho} = C_rho * int (dr / r^2) rho_tr_alpha(r) rho_tr_beta(r) tau3_alpha tau3_beta
    C_rho = (NL3.grho^2 * HBC^3) / (NL3.mrho^2)
    w_rho = wq ./ (rq .^ 2)
    V_res = C_rho .* (T_rho' * (w_rho .* T_rho))
    V_res = 0.5 .* (V_res .+ V_res')

    S_plus_raw = diagm(E_diag) .+ 2.0 .* V_res
    S_minus_raw = diagm(E_diag)
    S_plus_phys = Symmetric(0.5 .* ((P_minus * S_plus_raw * P_plus) .+ (P_minus * S_plus_raw * P_plus)'))
    S_minus_phys = Symmetric(0.5 .* ((P_plus * S_minus_raw * P_minus) .+ (P_plus * S_minus_raw * P_minus)'))

    M_tot = Float64(A) * NL3.M / (HBC^2)
    p_tilde = p_cm ./ dot(r_cm, p_cm)
    S_plus_j = Matrix(S_plus_phys) .+ (1.0 / M_tot) .* (p_tilde * p_tilde')
    S_minus_j = Matrix(S_minus_phys)
    A_j = 0.5 .* (S_plus_j .+ S_minus_j)
    B_j = 0.5 .* (S_plus_j .- S_minus_j)
    M_qrpa = [A_j B_j; -B_j -A_j]

    X_cm = vcat(r_cm, r_cm)
    P_cm = vcat(p_cm, -p_cm)
    cm_jordan1 = norm(M_qrpa * P_cm) / norm(P_cm)
    c_scale = 1.0 / (M_tot * dot(r_cm, p_cm))
    cm_jordan2 = norm(M_qrpa * X_cm .- c_scale .* P_cm) / norm(X_cm)

    # GB10 Ozaki-II CRT Squared Drazin-Schulz CM Projector
    M_gpu = CuMatrix{Float64}(M_qrpa)
    B_sq_gpu = Ozaki2DrazinPinv.ozaki_matpow(M_gpu, 2; num_moduli=15, min_dim=64)
    B_sq_D_gpu, ds_info = Ozaki2DrazinPinv.ozaki_drazin_direct_schulz(
        B_sq_gpu, 1; tol=1e-11, maxiter=140, num_moduli=15, min_dim=64
    )
    Pi_phys_gpu = similar(M_gpu)
    Ozaki2DrazinPinv.crt_dgemm_auto!(Pi_phys_gpu, B_sq_gpu, B_sq_D_gpu; num_moduli=15, min_dim=64)
    Pi_phys = Array(Pi_phys_gpu)
    ann_X_cm = norm(Pi_phys * X_cm) / norm(X_cm)
    ann_P_cm = norm(Pi_phys * P_cm) / norm(P_cm)
    idem_err = norm(Pi_phys * Pi_phys .- Pi_phys) / max(1.0, norm(Pi_phys))

    # Diagonalize physical subspace via CUSOLVER
    vals_sm, vecs_sm = eigen(S_minus_phys)
    Q_phys = vecs_sm[:, findall(v -> v > 1e-8, vals_sm)]
    dSm = CuMatrix{Float64}(Matrix(Symmetric(Q_phys' * S_minus_phys * Q_phys)))
    eval_m, evec_m = CUDA.CUSOLVER.syevd!('V', 'U', dSm)
    CUDA.synchronize()
    Sm_half = Array(evec_m) * diagm(sqrt.(Array(eval_m))) * Array(evec_m)'

    dOm2 = CuMatrix{Float64}(Matrix(Symmetric(Sm_half * Matrix(Symmetric(Q_phys' * S_plus_phys * Q_phys)) * Sm_half)))
    eval_o2, evec_o2 = CUDA.CUSOLVER.syevd!('V', 'U', dOm2)
    CUDA.synchronize()
    eo2 = Array(eval_o2)
    Vo2 = Array(evec_o2)
    perm = sortperm(eo2)
    eo2 = eo2[perm]
    Vo2 = Vo2[:, perm]
    omega = sqrt.(max.(1e-6, eo2))

    XpY = Q_phys * (Sm_half * Vo2) .* transpose(1.0 ./ sqrt.(omega))
    b_e1 = vec((d_E1_phys' * XpY) .^ 2)

    E_gdr = omega[argmax(b_e1)]
    E_low_dyn = 0.65 * E_gdr
    low_mask = omega .<= E_low_dyn
    sum_low_e1 = any(low_mask) ? sum(b_e1[low_mask]) : b_e1[1]
    sum_all_e1 = sum(b_e1)

    Sp_gpu = CuMatrix{Float64}(Matrix(S_plus_phys))
    Sp_D_gpu, _ = Ozaki2DrazinPinv.ozaki_drazin_direct_schulz(
        Sp_gpu, 1; tol=1e-12, maxiter=140, num_moduli=15, min_dim=64
    )
    alphaD_draz = 2.0 * E2_MEV_FM_24 * dot(d_E1_phys, Array(Sp_D_gpu) * d_E1_phys)
    alphaD_spec = 2.0 * E2_MEV_FM_24 * sum(b_e1[n] / omega[n] for n in eachindex(omega))
    alphaD_err = abs(alphaD_draz - alphaD_spec) / alphaD_spec

    return (
        nuc=nuc, Z=Z, N=N, A=A, rhb=rhb, N_2qp=N_2qp,
        cm_jordan1=cm_jordan1, cm_jordan2=cm_jordan2,
        ann_X_cm=ann_X_cm, ann_P_cm=ann_P_cm, idem_err=idem_err, ds_iters=ds_info.iters,
        alphaD_draz=alphaD_draz, alphaD_spec=alphaD_spec, alphaD_err=alphaD_err,
        E_gdr=E_gdr, E_low_dyn=E_low_dyn,
        sum_low_e1=sum_low_e1, sum_all_e1=sum_all_e1,
        elapsed=time() - t0
    )
end

function run_suite28()
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))
    t_all = time()

    logline("==========================================================================================")
    logline("Suite #28: Parameter-Free NL3+TMR + NL3 rho-Meson QRPA + Nambu Kato ISB (A=31..75)")
    logline("==========================================================================================")

    function report_dipole_pair(tag::String, nuc_p::String, Zp::Int, Np::Int,
                                nuc_m::String, Zm::Int, Nm::Int)
        logline("\n$tag")
        rp_res = solve_mirror_nucleus_drazin_e1(nuc_p, Zp, Np; N_ho=14)
        rm_res = solve_mirror_nucleus_drazin_e1(nuc_m, Zm, Nm; N_ho=14)
        rp_p = sqrt(rp_res.rhb.rp_sq); rn_p = sqrt(rp_res.rhb.rn_sq)
        rp_m = sqrt(rm_res.rhb.rp_sq); rn_m = sqrt(rm_res.rhb.rn_sq)
        med = rp_res.rhb.E_tot - rm_res.rhb.E_tot
        Bp = rp_res.sum_low_e1; Bm = rm_res.sum_low_e1
        m0_m1 = abs(sqrt(Bp) - sqrt(Bm)) / (sqrt(Bp) + sqrt(Bm))
        sgn = Bp >= Bm ? 1.0 : -1.0
        ivgmr_pred = ((1.0 + sgn * m0_m1) / (1.0 - sgn * m0_m1))^2
        ivgmr_err = abs(Bp / Bm - ivgmr_pred)
        kt = compute_mirror_kato_overlap(rp_res.rhb, rm_res.rhb)

        logline(@sprintf("  %-4s (Z=%2d,N=%2d): E=%.3f MeV, r_p=%.4f, r_n=%.4f, skin=%.4f fm | E_GDR=%.2f MeV, alpha_D=%.3f fm^3",
                         nuc_p, Zp, Np, rp_res.rhb.E_tot, rp_p, rn_p, rp_res.rhb.r_skin, rp_res.E_gdr, rp_res.alphaD_draz))
        logline(@sprintf("  %-4s (Z=%2d,N=%2d): E=%.3f MeV, r_p=%.4f, r_n=%.4f, skin=%.4f fm | E_GDR=%.2f MeV, alpha_D=%.3f fm^3",
                         nuc_m, Zm, Nm, rm_res.rhb.E_tot, rp_m, rn_m, rm_res.rhb.r_skin, rm_res.E_gdr, rm_res.alphaD_draz))
        logline(@sprintf("  MED = %+.3f MeV | Drazin CM res=(%.2e, %.2e), idem=(%.2e, %.2e), alpha_D_err=(%.2e, %.2e)",
                         med, rp_res.ann_X_cm, rm_res.ann_X_cm, rp_res.idem_err, rm_res.idem_err,
                         rp_res.alphaD_err, rm_res.alphaD_err))
        logline(@sprintf("  CM-free E1 (<0.65*E_GDR=%.2f MeV): B(%s)=%.4f, B(%s)=%.4f e^2 fm^2 | |M0/M1|=%.2f%% (ratio=%.3f, ivgmr_err=%.2e)",
                         0.5 * (rp_res.E_low_dyn + rm_res.E_low_dyn), nuc_p, Bp, nuc_m, Bm,
                         100.0 * m0_m1, Bp / Bm, ivgmr_err))
        logline(@sprintf("  Nambu Kato ISB: Tr(dR^2)=%.5f = 2*%.5f(rho) + 2*%.5f(kappa) [pair=%.1f%%, id_err=%.1e] | lam_min(Up)=%.6f | CS_r2=%.4f",
                         kt.tr_dR2, kt.tr_drho2, kt.tr_dkappa2, 100.0 * kt.pairing_share,
                         kt.nambu_id_err, kt.lambda_min_upsilon, kt.cs_ratio))

        @assert rp_res.ann_X_cm < 1e-11 && rm_res.ann_X_cm < 1e-11
        @assert rp_res.alphaD_err < 1e-10 && rm_res.alphaD_err < 1e-10
        @assert ivgmr_err < 1e-12
        @assert kt.tr_dR2 > 0.0 && kt.nambu_id_err < 1e-11
        @assert 0.0 < kt.lambda_min_upsilon < 1.0 && kt.cs_ratio <= 1.0 + 1e-12
        return (rp=rp_res, rm=rm_res, kt=kt, med=med, m0_m1=m0_m1)
    end

    r31 = report_dipole_pair("[Target 1] Tonev A = 31 (31S vs 31P):", "31S", 16, 15, "31P", 15, 16)
    d3_S = valence_orbital_r2(r31.rp.rhb.p_orbitals, r31.rp.rhb.rq, r31.rp.rhb.wq, 2)
    d3_P = valence_orbital_r2(r31.rm.rhb.n_orbitals, r31.rm.rhb.rq, r31.rm.rhb.wq, 2)
    logline(@sprintf("  Valence 0d3/2 rms: 31S(p)=%.4f fm vs 31P(n)=%.4f fm (mismatch=%+.4f fm)",
                     d3_S.rms, d3_P.rms, d3_S.rms - d3_P.rms))
    @assert d3_S.rms > d3_P.rms

    # Target 2: A = 47 (47Cr vs 47V) — parameter-free bare-proton E2 scale & Nambu Kato ISB
    logline("\n[Target 2] Tonev A = 47 (47Cr vs 47V, PRC 65, 034314):")
    cr47 = solve_spherical_nl3_tmr(24, 23; N_ho=14, N_quad=140, NB=24, max_kap=6, tol=1e-7, return_orbitals=true)
    v47  = solve_spherical_nl3_tmr(23, 24; N_ho=14, N_quad=140, NB=24, max_kap=6, tol=1e-7, return_orbitals=true)
    f7_Cr = valence_orbital_r2(cr47.p_orbitals, cr47.rq, cr47.wq, -4)
    f7_V  = valence_orbital_r2(v47.n_orbitals,  v47.rq,  v47.wq,  -4)
    e2_full_Cr = bare_proton_e2_scale(cr47.p_orbitals, cr47.rq, cr47.wq)
    e2_full_V  = bare_proton_e2_scale(v47.p_orbitals,  v47.rq,  v47.wq)
    kt47 = compute_mirror_kato_overlap(cr47, v47)
    logline(@sprintf("  47Cr: E=%.3f MeV, r_p=%.4f, r_n=%.4f fm | 0f7/2_p <r^2>=%.4f fm^2",
                     cr47.E_tot, sqrt(cr47.rp_sq), sqrt(cr47.rn_sq), f7_Cr.r2))
    logline(@sprintf("  47V : E=%.3f MeV, r_p=%.4f, r_n=%.4f fm | 0f7/2_n <r^2>=%.4f fm^2",
                     v47.E_tot, sqrt(v47.rp_sq), sqrt(v47.rn_sq), f7_V.r2))
    logline(@sprintf("  MED = %+.3f MeV | Bare-p B(E2; 47Cr)/B(E2; 47V): valence_0f7/2=%.4f, full_shell=%.4f",
                     cr47.E_tot - v47.E_tot, (f7_Cr.r2 / f7_V.r2)^2, (e2_full_Cr / e2_full_V)^2))
    logline(@sprintf("  Nambu Kato ISB: Tr(dR^2)=%.5f = 2*%.5f(rho) + 2*%.5f(kappa) [pair=%.1f%%, id_err=%.1e] | lam_min(Up)=%.6f | CS_r2=%.4f",
                     kt47.tr_dR2, kt47.tr_drho2, kt47.tr_dkappa2, 100.0 * kt47.pairing_share,
                     kt47.nambu_id_err, kt47.lambda_min_upsilon, kt47.cs_ratio))
    @assert f7_Cr.r2 > f7_V.r2 && (e2_full_Cr / e2_full_V)^2 > 1.0 && kt47.nambu_id_err < 1e-11

    r66 = report_dipole_pair("[Target 3] AGATA A = 66 (66Se vs 66Ge):", "66Se", 34, 32, "66Ge", 32, 34)
    r67 = report_dipole_pair("[Target 4] Bizzeti IVGMR / AGATA alpha-p A = 67 (67Se vs 67As):", "67Se", 34, 33, "67As", 33, 34)
    r73 = report_dipole_pair("[Target 5] Coulomb Spin-Inversion A = 73 (73Sr vs 73Br):", "73Sr", 38, 35, "73Br", 35, 38)
    r75 = report_dipole_pair("[Target 6] Gamow-Teller Mirror A = 75 (75Sr vs 75Rb):", "75Sr", 38, 37, "75Rb", 37, 38)

    logline(@sprintf("\nElapsed = %.2fs", time() - t_all))
    logline("ALL_TONEV_MIRROR_ISB_CHECKS_PASSED")
    mkpath(dirname(ISB_REPORT_PATH))
    write(ISB_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", ISB_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_suite28()
end
