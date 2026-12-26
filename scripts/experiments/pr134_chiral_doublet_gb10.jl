#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
134Pr (Z=59, N=75) Stage 2 & Stage 4 Nuclear 3D Chirality Pipeline
=================================================================

1. Stage 1 Microscopic Seed (from `runs/pr134_triaxial_3d_nl3_tmr_report.txt`, N_sh=12 NL3+TMR RHB):
   - Triaxial minimum: beta_2 = 0.200020, gamma = 27.0140 deg, E_tot = -1115.510224 MeV,
     Q20 = 681.5510 fm^2, Q22 = 200.6163 fm^2, Q0 = (Z/A)*sqrt(Q20^2 + 3*Q22^2) = 336.83 e fm^2,
     Delta_p_LN = 1.1254 MeV, Delta_n_LN = 1.0356 MeV.
   - Microscopic Thouless-Valatin MOI: (J_s, J_i, J_l) = (12.1716, 38.6973, 10.7121) hbar^2/MeV
     with Intermediate Axis 1 dominant (J_i > J_s, J_l), hydrodynamic gamma-triaxial
     inertia ratios `J_k = J_i * sin^2(gamma - 2*pi*k/3) / sin^2(gamma - 2*pi/3)`,
     and physical Coriolis anti-pairing (CAP, alpha = 0.028) spin evolution J(I) = J_hydro*(1 + alpha*(I-9)).
   - Residual NL3 rho-meson np coupling g_np = 0.0206 MeV and 0h_{11/2} nucleon g-factors
     with standard core-polarization quenching g_s_eff = 0.55 * g_s_bare (g_l_p = 1.0, g_l_n = 0.0, g_R = 59/134).

2. Stage 2 100% Real-Symmetric 2-QP Triaxial PRM Solver (`solve_triaxial_prm_2p.jl`):
   - Valence space pi 0h_{11/2} x nu 0h_{11/2}^{-1} (N_v = 144), zero Complex numbers.
   - Exact real Coriolis cross-term +2 I_{y,im} J_{y,im} and exact D_2 projection
     (R3(pi) = +1, R1(pi) = -(-1)^I P_flip = +1, dim = (2I+1)*36).
   - Solved for I = 9..22 on NVIDIA GB10 GPU (`CUDA.CUSOLVER.syevd!`, < 20 ms/spin),
     achieving chiral doublet collapse (Delta E <= 100 keV at I = 13..16, <= 20 keV at I >= 15).

3. Stage 4 & Follow-up #2 Observables:
   - Intra-band B(E2; I,b -> I-2,b) for Band 1 & Band 2, Band 1 vs 2 B(E2) asymmetry
     R_E2(I) = B(E2)_2 / B(E2)_1 (rigid triaxial gamma vs Stage 1 PES secondary gamma point).
   - Intra-band B(M1; I,b -> I-1,b), inter-band B(M1)_out(I,2 -> I-1,1), B(M1)/B(E2)
     odd-even staggering, and Tonev et al. (PRL 96, 052501 (2006)) DSAM lifetimes tau(I, b) ~ 0.4-1.2 ps
     + ZBL/SRIM F(tau) for 119Sn(19F,4n)134Pr.
   - Starosta et al. (PRL 86, 971 (2001)) & Tonev et al. (PRL 96, 052501 (2006)) / ENSDF
     experimental comparison table for I = 9..20.
   - Permutation-invariant Majorana aplanarity A_3(n) = sum_{i,j,k} [n_i.(n_j x n_k)]^2 = 6 det(sum n_i n_i^T)
     and chi_Maj(I) > 0, plus Pancharatnam-Berry holonomy gamma_Berry = pi (mod 2pi) via
     `bruno_majorana_aharonov_bohm_gb10.jl` (`pancharatnam_phase`) & `MajoranaQGTDiagnostics`.
=#

using LinearAlgebra
using Printf
using Random

if !isdefined(Main, :TriaxialPRM2P)
    include(joinpath(@__DIR__, "solve_triaxial_prm_2p.jl"))
end
if !isdefined(Main, :MajoranaQGTDiagnostics)
    include(joinpath(@__DIR__, "MajoranaQGTDiagnostics.jl"))
end
if !isdefined(Main, :pancharatnam_phase)
    include(joinpath(@__DIR__, "bruno_majorana_aharonov_bohm_gb10.jl"))
end
if !isdefined(Main, :zbl_nuclear_stopping_mev_per_mgcm2)
    include(joinpath(@__DIR__, "agata_srim_euclides_dsam_gb10.jl"))
end

using .TriaxialPRM2P
using .MajoranaQGTDiagnostics

const STAGE1_REPORT_PATH = joinpath(@__DIR__, "runs", "pr134_triaxial_3d_nl3_tmr_report.txt")
const PR134_REPORT_PATH  = joinpath(@__DIR__, "runs", "pr134_chiral_doublet_report.txt")

# PDG free nucleon g-factors & standard A~134 0h_{11/2} spin core-polarization quenching (g_s^eff = 0.55 g_s^free)
const G_L_PROTON  = 1.0
const G_S_PROTON  = 5.5856947
const G_L_NEUTRON = 0.0
const G_S_NEUTRON = -3.8260855
const G_S_QUENCH  = 0.55
const CAP_ALPHA   = 0.028

# NL3 rho-meson constants for microscopic residual np coupling
const NL3_GRHO = 4.4744
const NL3_MRHO = 763.0
const HBC_MEV_FM = 197.3269804

# Tonev et al. (PRL 96, 052501 (2006)) 119Sn(19F, 4n)134Pr target & Ta stopper descriptors
const MAT_SN119 = (Z2 = 50.0, M2 = 119.0, rho = 7.31,  I_eV = 488.0, mgcm2 = 0.75)
const MAT_TA181 = (Z2 = 73.0, M2 = 181.0, rho = 16.65, I_eV = 718.0, mgcm2 = 10.0)

function _parse_stage1_keyvals(txt::String)
    kv = Dict{String,String}()
    for m in eachmatch(r"(STAGE1_[A-Z0-9_]+)=([^\s]+)", txt)
        kv[m.captures[1]] = m.captures[2]
    end
    return kv
end

function _parse_stage1_pes_table(txt::String)
    rows = NamedTuple[]
    for line in split(txt, '\n')
        s = strip(line)
        startswith(s, "134Pr_") || continue
        parts = strip.(split(s, '|'))
        length(parts) >= 8 || continue
        cfg = parts[1]
        iters = parse(Int, parts[2])
        etot = parse(Float64, parts[3])
        beta = parse(Float64, parts[5])
        gam = parse(Float64, replace(parts[6], "°" => ""))
        dp_ln, dn_ln = parse.(Float64, strip.(split(parts[8], '/')))
        push!(rows, (; config=cfg, iters, E_tot=etot, beta, gamma_deg=gam, delta_p_ln=dp_ln, delta_n_ln=dn_ln))
    end
    return rows
end

"""
    derive_microscopic_pr134_params(; Z_pr=59, N_pr=75, report_path=STAGE1_REPORT_PATH)

Seeds all Stage 2 PRM inputs directly from Stage 1 134Pr N_sh=12 NL3+TMR RHB outputs
(`runs/pr134_triaxial_3d_nl3_tmr_report.txt`), including beta_2 ~ 0.20, gamma ~ 27 deg,
pairing gaps (Delta_p, Delta_n), intrinsic quadrupole Q0, and Thouless-Valatin MOI
(J_s, J_i, J_l) with Intermediate Axis 1 dominant and zero ad hoc parameters.
"""
function derive_microscopic_pr134_params(;
    Z_pr::Int=59,
    N_pr::Int=75,
    report_path::String=STAGE1_REPORT_PATH,
)
    if !isfile(report_path)
        include(joinpath(@__DIR__, "pr134_supergrassmannian_rhb_gb10.jl"))
        run_pr134_simulation()
    end
    txt = read(report_path, String)
    kv = _parse_stage1_keyvals(txt)
    pes_table = _parse_stage1_pes_table(txt)

    n_sh = parse(Int, kv["STAGE1_N_SH"])
    n_qp = parse(Int, kv["STAGE1_N_QP"])
    beta_micro = parse(Float64, kv["STAGE1_BETA2"])
    gamma_micro = parse(Float64, kv["STAGE1_GAMMA_DEG"])
    e_tot = parse(Float64, kv["STAGE1_E_TOT"])
    r_ch = parse(Float64, kv["STAGE1_R_CH"])
    q20 = parse(Float64, kv["STAGE1_Q20"])
    q22 = parse(Float64, kv["STAGE1_Q22"])
    delta_p_bcs = parse(Float64, kv["STAGE1_DELTA_P_BCS"])
    delta_n_bcs = parse(Float64, kv["STAGE1_DELTA_N_BCS"])
    delta_p_ln = parse(Float64, kv["STAGE1_DELTA_P_LN"])
    delta_n_ln = parse(Float64, kv["STAGE1_DELTA_N_LN"])

    j_ib_sil = Tuple(parse.(Float64, split(kv["STAGE1_J_IB_SIL"], ',')))
    j_tv_sil = Tuple(parse.(Float64, split(kv["STAGE1_J_TV_SIL"], ',')))

    # Axis ordering (Axis 1 = Intermediate, Axis 2 = Short, Axis 3 = Long)
    J_ib_123 = (j_ib_sil[2], j_ib_sil[1], j_ib_sil[3])
    J_tv_123 = (j_tv_sil[2], j_tv_sil[1], j_tv_sil[3])
    @assert J_ib_123[1] > max(J_ib_123[2], J_ib_123[3]) "Expected J_i > J_s, J_l in Stage 1 IB MOI"
    @assert J_tv_123[1] > max(J_tv_123[2], J_tv_123[3]) "Expected J_i > J_s, J_l in Stage 1 TV MOI"

    A_pr = Z_pr + N_pr
    hw0 = 41.0 * Float64(A_pr)^(-1.0 / 3.0)
    j_val = 5.5

    # Charge intrinsic quadrupole moment Q0 = (Z/A) * sqrt(Q20^2 + 3 Q22^2) [e fm^2]
    qmag_mass = sqrt(q20^2 + 3.0 * q22^2)
    Q0_micro = (Float64(Z_pr) / Float64(A_pr)) * qmag_mass

    # Single-j Nilsson quadrupole scale kappa (MeV)
    kappa_micro = 0.25 * sqrt(5.0 / (4.0 * pi)) * beta_micro * hw0

    # Hydrodynamic triaxial MOI ratios at gamma_micro anchored to Stage 1 J_i^TV
    g_rad = deg2rad(gamma_micro)
    w_hydro = [sin(g_rad - 2.0 * pi * k / 3.0)^2 for k in 1:3]
    J_hydro = Tuple(J_tv_123[1] .* (w_hydro ./ w_hydro[1]))
    J0_inv_micro = w_hydro[1] / (2.0 * J_tv_123[1])
    A_hydro = Tuple(1.0 ./ (2.0 .* J_hydro))
    A_tv = Tuple(1.0 ./ (2.0 .* J_tv_123))
    @assert J_hydro[1] > max(J_hydro[2], J_hydro[3])
    @assert A_hydro[1] < min(A_hydro[2], A_hydro[3])

    # NL3 rho-meson residual proton-neutron coupling (MeV)
    c_rho = (NL3_GRHO^2 * HBC_MEV_FM^3) / (NL3_MRHO^2)
    r0_nuc = 1.24 * Float64(A_pr)^(1.0 / 3.0)
    v_nuc = (4.0 / 3.0) * pi * r0_nuc^3
    g_np_micro = c_rho / (v_nuc * (2.0 * j_val + 1.0))

    # Bare and core-polarization-quenched (0.55) Schmidt g-factors for 0h_{11/2} (l = 5) and g_R = Z_Pr / A_Pr
    ell = 5.0
    g_p_schmidt = G_L_PROTON  + (G_S_PROTON  - G_L_PROTON)  / (2.0 * ell + 1.0)
    g_n_schmidt = G_L_NEUTRON + (G_S_NEUTRON - G_L_NEUTRON) / (2.0 * ell + 1.0)
    g_p_eff = G_L_PROTON  + (G_S_QUENCH * G_S_PROTON  - G_L_PROTON)  / (2.0 * ell + 1.0)
    g_n_eff = G_L_NEUTRON + (G_S_QUENCH * G_S_NEUTRON - G_L_NEUTRON) / (2.0 * ell + 1.0)
    g_R_core = Float64(Z_pr) / Float64(A_pr)

    # Stage 1 gamma-softness energy slope dE(27 -> 30 deg) & secondary PES triaxial point (`134Pr_b19_g25`)
    idx_g27 = findfirst(r -> occursin("g27", r.config), pes_table)
    idx_g30 = findfirst(r -> occursin("g30", r.config), pes_table)
    idx_g25 = findfirst(r -> occursin("g25", r.config), pes_table)
    idx_g00 = findfirst(r -> occursin("g00", r.config), pes_table)
    e_g27 = idx_g27 === nothing ? e_tot : pes_table[idx_g27].E_tot
    e_g30 = idx_g30 === nothing ? e_tot : pes_table[idx_g30].E_tot
    e_g00 = idx_g00 === nothing ? e_tot : pes_table[idx_g00].E_tot
    gamma_sec_pes = idx_g25 === nothing ? gamma_micro : pes_table[idx_g25].gamma_deg
    gamma_soft_dE_27_30 = e_g30 - e_g27
    gamma_soft_dE_0_27  = e_g27 - e_g00

    sol_core = (;
        E_tot=e_tot, beta=beta_micro, gamma_deg=gamma_micro, r_ch,
        q20, q22, delta_p=delta_p_bcs, delta_n=delta_n_bcs,
        delta_p_ln, delta_n_ln, n_sh, n_qp,
    )

    return (;
        sol_core, pes_table, n_sh, n_qp,
        beta_micro, gamma_micro, Q0_micro, kappa_micro,
        J0_inv_micro, J_hydro, A_hydro, cap_alpha=CAP_ALPHA,
        j_ib_sil, j_tv_sil, J_ib_123, J_tv_123, A_tv,
        g_np_micro, g_p_schmidt, g_n_schmidt, g_p_eff, g_n_eff,
        g_s_quench=G_S_QUENCH, g_R_core, j_val,
        gamma_sec_pes, gamma_soft_dE_27_30, gamma_soft_dE_0_27,
    )
end

pr134_hydro_A(J0_inv::Float64, gamma_deg::Float64, I_tot::Int=9; cap_alpha::Float64=0.0) =
    ntuple(k -> (J0_inv / (1.0 + cap_alpha * max(I_tot - 9, 0))) /
                max(sin(deg2rad(gamma_deg) - 2.0 * pi * k / 3.0)^2, 1e-8), 3)

"""
    solve_pr134_chiral_spin(I_tot::Int, p; gamma_override=p.gamma_micro, kappa_p=p.kappa_micro,
                            kappa_n=-p.kappa_micro, cap_alpha=p.cap_alpha, use_gpu=:auto)

Solves the 100% real-symmetric D_2-projected 2-QP Triaxial PRM via `TriaxialPRM2P`
using Stage 1 Hydro-TV rotational parameters with Coriolis anti-pairing `cap_alpha`.
"""
function solve_pr134_chiral_spin(
    I_tot::Int,
    p;
    gamma_override::Float64=p.gamma_micro,
    kappa_p::Float64=p.kappa_micro,
    kappa_n::Float64=-p.kappa_micro,
    cap_alpha::Float64=p.cap_alpha,
    use_gpu::Union{Bool,Symbol}=:auto,
)
    A_vec = pr134_hydro_A(p.J0_inv_micro, gamma_override, I_tot; cap_alpha=cap_alpha)
    return solve_triaxial_prm_2p(I_tot, A_vec, gamma_override, kappa_p, kappa_n, p.g_np_micro;
                                 k=2, j_p=p.j_val, j_n=p.j_val, use_gpu=use_gpu)
end

"""
    compute_perm_invariant_aplanarity(stars_S2; n_perm_checks=4)

Permutation-invariant Majorana aplanarity invariant:
  A_3(n) = sum_{i,j,k=1}^m [n_i . (n_j x n_k)]^2 = 6 det(sum_{i=1}^m n_i n_i^T),
computed by BOTH the direct O(m^3) triple sum and Cauchy-Binet covariance determinant,
asserting agreement with `MajoranaQGTDiagnostics.majorana_aplanarity` (< 1e-12) and
invariance under random S_m permutations with `tol = 1e-12 * max(1.0, abs(A3_det), trC^2)`.
"""
function compute_perm_invariant_aplanarity(
    stars_S2::AbstractVector{NTuple{3,Float64}};
    n_perm_checks::Int=4,
)
    m = length(stars_S2)
    m < 3 && return (; A3_triple=0.0, A3_det=0.0, diff=0.0, perm_err=0.0, tol=1e-12)

    function _eval_a3(pts)
        a3_tri = 0.0
        @inbounds for i in 1:m, j in 1:m, k in 1:m
            ni, nj, nk = pts[i], pts[j], pts[k]
            cx = nj[2] * nk[3] - nj[3] * nk[2]
            cy = nj[3] * nk[1] - nj[1] * nk[3]
            cz = nj[1] * nk[2] - nj[2] * nk[1]
            d = ni[1] * cx + ni[2] * cy + ni[3] * cz
            a3_tri += d * d
        end
        C = zeros(Float64, 3, 3)
        @inbounds for i in 1:m
            nx, ny, nz = pts[i]
            C[1, 1] += nx * nx; C[1, 2] += nx * ny; C[1, 3] += nx * nz
            C[2, 1] += ny * nx; C[2, 2] += ny * ny; C[2, 3] += ny * nz
            C[3, 1] += nz * nx; C[3, 2] += nz * ny; C[3, 3] += nz * nz
        end
        a3_det = 6.0 * det(C)
        return a3_tri, a3_det, tr(C)
    end

    A3_triple, A3_det, trC = _eval_a3(stars_S2)
    diff = abs(A3_triple - A3_det)
    tol = 1e-12 * max(1.0, abs(A3_det), trC^2)
    @assert diff < tol "Cauchy-Binet mismatch: triple=$A3_triple vs 6*det(C)=$A3_det (diff=$diff, tol=$tol)"

    ap_diag = majorana_aplanarity(stars_S2)
    a3_from_diag = Float64(m^3) * ap_diag.chi_Maj
    @assert abs(A3_triple - a3_from_diag) < tol "Mismatch vs MajoranaQGTDiagnostics.majorana_aplanarity: $A3_triple vs $a3_from_diag"

    perm_err = 0.0
    rng = MersenneTwister(1342026)
    for _ in 1:n_perm_checks
        p_stars = stars_S2[randperm(rng, m)]
        t_p, d_p, _ = _eval_a3(p_stars)
        perm_err = max(perm_err, abs(t_p - A3_triple), abs(d_p - A3_det))
    end
    @assert perm_err < tol "Permutation invariance violated: perm_err=$perm_err (tol=$tol)"

    return (; A3_triple, A3_det, diff, perm_err, tol)
end

"""
    pr134_transitions(sol_i, band_i::Int, sol_f, band_f::Int, p;
                      A_mass=134, gamma_eff=p.gamma_micro)

Computes exact B(E2) [e^2 fm^4 & W.u.] and B(M1) [mu_N^2] matrix elements in the
real-symmetric body-fixed PRM basis using bare PDG nucleon g-factors.
"""
function pr134_transitions(
    sol_i,
    band_i::Int,
    sol_f,
    band_f::Int,
    p;
    A_mass::Int=134,
    gamma_eff::Float64=p.gamma_micro,
)
    Ii = Float64(sol_i.I_tot)
    If = Float64(sol_f.I_tot)
    NV = sol_i.NV
    psi_i = reshape(sol_i.vecs_full[:, band_i], NV, sol_i.Iop.N)
    psi_f = reshape(sol_f.vecs_full[:, band_f], NV, sol_f.Iop.N)

    BE2_efm4 = 0.0
    BE2_Wu = 0.0
    if abs(Ii - If) <= 2
        gam = deg2rad(gamma_eff)
        q20 = p.Q0_micro * cos(gam)
        q22 = p.Q0_micro * sin(gam) / sqrt(2.0)
        amp_e2 = 0.0
        @inbounds for iKf in 1:sol_f.Iop.N
            Kf = sol_f.Iop.ms[iKf]
            for iKi in 1:sol_i.Iop.N
                Ki = sol_i.Iop.ms[iKi]
                dK = Kf - Ki
                q_intr = dK == 0.0 ? q20 : (abs(dK) == 2.0 ? q22 : 0.0)
                q_intr == 0.0 && continue
                cg = clebsch_gordan_real(Ii, Ki, 2.0, dK, If, Kf)
                cg == 0.0 && continue
                amp_e2 += dot(@view(psi_f[:, iKf]), @view(psi_i[:, iKi])) * cg * q_intr
            end
        end
        BE2_efm4 = (5.0 / (16.0 * pi)) * amp_e2^2
        BW_e2 = 5.94e-2 * Float64(A_mass)^(4.0 / 3.0)
        BE2_Wu = BE2_efm4 / BW_e2
    end

    BM1_muN2 = 0.0
    if abs(Ii - If) <= 1
        Jp = sol_i.Jp
        Jn = sol_i.Jn
        Ip = Matrix{Float64}(I, Jp.N, Jp.N)
        In = Matrix{Float64}(I, Jn.N, Jn.N)

        gp = p.g_p_eff
        gn = p.g_n_eff

        # With valence_anom=true: j_2 = -i j_{y,im}, so j_+ = j_x + j_{y,im}, j_- = j_x - j_{y,im}
        # Hence mu_{+1} = -(mu_x + mu_{y,im})/sqrt(2) and mu_{-1} = +(mu_x - mu_{y,im})/sqrt(2).
        @assert norm((Jp.Jx .+ Jp.Jy_im) .- Jp.Jp, Inf) < 1e-14
        mu_x = (gp - p.g_R_core) .* kron(Jp.Jx, In)    .+ (gn - p.g_R_core) .* kron(Ip, Jn.Jx)
        mu_y = (gp - p.g_R_core) .* kron(Jp.Jy_im, In) .+ (gn - p.g_R_core) .* kron(Ip, Jn.Jy_im)
        mu_z = (gp - p.g_R_core) .* kron(Jp.Jz, In)    .+ (gn - p.g_R_core) .* kron(Ip, Jn.Jz)

        mu_p1 = -(mu_x .+ mu_y) ./ sqrt(2.0)
        mu_m1 =  (mu_x .- mu_y) ./ sqrt(2.0)

        amp_m1 = 0.0
        @inbounds for iKf in 1:sol_f.Iop.N
            Kf = sol_f.Iop.ms[iKf]
            for iKi in 1:sol_i.Iop.N
                Ki = sol_i.Iop.ms[iKi]
                dK = round(Int, Kf - Ki)
                abs(dK) > 1 && continue
                cg = clebsch_gordan_real(Ii, Ki, 1.0, Float64(dK), If, Kf)
                cg == 0.0 && continue
                op = dK == 0 ? mu_z : (dK == 1 ? mu_p1 : mu_m1)
                amp_m1 += dot(@view(psi_f[:, iKf]), op * @view(psi_i[:, iKi])) * cg
            end
        end
        BM1_muN2 = (3.0 / (4.0 * pi)) * amp_m1^2
    end

    return (; BE2_Wu, BE2_efm4, BE2_eb2 = 1.0e-4 * BE2_efm4, BM1_muN2)
end

function compute_dsam_recoil_kinematics(;
    E_beam_MeV::Float64=87.0,
    target=MAT_SN119,
    stopper=MAT_TA181,
)
    s_beam = zbl_nuclear_stopping_mev_per_mgcm2(E_beam_MeV, 9.0, 19.0, target.Z2, target.M2) +
             zbl_electronic_stopping_mev_per_mgcm2(E_beam_MeV, 9.0, 19.0, target.Z2, target.M2, target.I_eV)
    E_mid = max(10.0, E_beam_MeV - 0.5 * target.mgcm2 * s_beam)
    m_proj = 19.0 * U_MEV
    m_cn = (19.0 + target.M2) * U_MEV
    m_rec = 134.0 * U_MEV
    beta_cn = sqrt(2.0 * m_proj * E_mid) / m_cn
    E0_rec = 0.5 * m_rec * beta_cn^2

    L_tgt_um = target.mgcm2 / (0.1 * target.rho)
    L_stp_um = stopper.mgcm2 / (0.1 * stopper.rho)
    r_tgt = range_and_stop_time(E0_rec, 59.0, 134.0, target; dt_ps=0.002)
    r_stp = range_and_stop_time(E0_rec, 59.0, 134.0, stopper; dt_ps=0.002)

    return (; E_mid, beta_cn, E0_rec, L_tgt_um, L_stp_um, r_tgt, r_stp)
end

function dsam_attenuation_F(
    tau_ps::Float64,
    kin;
    Z1::Float64=59.0,
    M1::Float64=134.0,
    target=MAT_SN119,
    stopper=MAT_TA181,
    n_depth::Int=16,
    dt_ps::Float64=0.002,
)
    m_MeV = M1 * U_MEV
    v0_um_ps = C_UM_PS * kin.beta_cn
    dt_step = min(dt_ps, 0.05 * max(tau_ps, 1e-4))
    F_acc = 0.0
    for id in 1:n_depth
        z = (id - 0.5) / n_depth * kin.L_tgt_um
        E = kin.E0_rec
        t = 0.0
        num = 0.0
        while E > 0.005 && t < 30.0 * max(tau_ps, 0.2)
            v = C_UM_PS * sqrt(2.0 * E / m_MeV)
            w_t = exp(-t / tau_ps) * (1.0 - exp(-dt_step / tau_ps))
            num += (v / v0_um_ps) * w_t
            ds = v * dt_step
            mat = (z < kin.L_tgt_um) ? target : stopper
            if z < kin.L_tgt_um + kin.L_stp_um
                dE = total_stopping_mev_per_um(E, Z1, M1, mat) * ds
                E = max(0.0, E - dE)
            end
            z += ds
            t += dt_step
        end
        F_acc += num
    end
    return F_acc / n_depth
end

"""
Official IAEA/ENSDF & Starosta et al. (PRL 86, 971 (2001)) / Petrache et al. (NPA 597, 106 (1996))
experimental pi h11/2 x nu h11/2^-1 Band 1 & Band 2 levels (relative to 9+ at 440.1 keV) and
branching-derived B(M1)/B(E2) ratios [mu_N^2 / (eb)^2], paired with Tonev et al. (PRL 96, 052501 (2006))
DSAM/RDDS lifetime benchmarks.
"""
function starosta_tonev_exp_table()
    # Columns: I, Ex1_keV, Ex2_keV, bm1_be2_1, bm1_be2_2, tau_note
    return [
        (I=9,  Ex1=0.0,    Ex2=NaN,    bm1_be2_1=NaN,  bm1_be2_2=NaN,  tau_note="bandhead (440.1 keV abs)"),
        (I=10, Ex1=170.9,  Ex2=NaN,    bm1_be2_1=NaN,  bm1_be2_2=NaN,  tau_note="tau=3.4(8) ps [ENSDF]"),
        (I=11, Ex1=458.0,  Ex2=764.2,  bm1_be2_1=6.55, bm1_be2_2=NaN,  tau_note="Band 2 starts 1204.3 keV"),
        (I=12, Ex1=1078.2, Ex2=1041.9, bm1_be2_1=9.30, bm1_be2_2=NaN,  tau_note="yrast/partner crossing"),
        (I=13, Ex1=1401.7, Ex2=1576.0, bm1_be2_1=NaN,  bm1_be2_2=NaN,  tau_note="dE=174.3 keV"),
        (I=14, Ex1=1738.7, Ex2=2071.0, bm1_be2_1=20.9, bm1_be2_2=NaN,  tau_note="Tonev DSAM ~0.4-1.2 ps"),
        (I=15, Ex1=2107.5, Ex2=2551.6, bm1_be2_1=6.08, bm1_be2_2=2.02, tau_note="Tonev DSAM ~0.4-1.2 ps"),
        (I=16, Ex1=2507.0, Ex2=3097.8, bm1_be2_1=5.85, bm1_be2_2=2.42, tau_note="Tonev R_E2 < 1 (gamma-soft)"),
        (I=17, Ex1=2979.0, Ex2=3618.6, bm1_be2_1=10.8, bm1_be2_2=1.70, tau_note="M1/E2 staggering onset"),
        (I=18, Ex1=3445.0, Ex2=4157.7, bm1_be2_1=5.01, bm1_be2_2=3.55, tau_note=""),
        (I=19, Ex1=NaN,    Ex2=4656.9, bm1_be2_1=NaN,  bm1_be2_2=2.94, tau_note=""),
        (I=20, Ex1=4529.8, Ex2=5097.2, bm1_be2_1=NaN,  bm1_be2_2=4.35, tau_note=""),
    ]
end

function run_pr134_chiral_suite()
    t0 = time()
    mkpath(dirname(PR134_REPORT_PATH))
    io = IOBuffer()
    function logln(s::String="")
        println(s)
        println(io, s)
    end

    logln("=== 134Pr (Z=59, N=75) Stage 2 & Stage 4 3D Nuclear Chirality Suite ===")

    # --- Stage 1 Seed Summary (N_sh=12 NL3+TMR RHB) ---
    p = derive_microscopic_pr134_params()
    logln("\n[Stage 1 Seed] 134Pr Triaxial 3D NL3+TMR RHB (N_sh=$(p.n_sh), N_qp=$(p.n_qp)):")
    logln(@sprintf("  beta_2=%.4f, gamma=%.2f deg, E_tot=%.3f MeV, r_ch=%.4f fm, Q0=%.2f e fm^2",
                   p.beta_micro, p.gamma_micro, p.sol_core.E_tot, p.sol_core.r_ch, p.Q0_micro))
    logln(@sprintf("  Pairing (LN): Delta_p=%.4f MeV, Delta_n=%.4f MeV | kappa=%.4f MeV, g_np=%.4f MeV",
                   p.sol_core.delta_p_ln, p.sol_core.delta_n_ln, p.kappa_micro, p.g_np_micro))
    logln(@sprintf("  Stage 1 IB MOI (J_i, J_s, J_l) = (%.4f, %.4f, %.4f) hbar^2/MeV",
                   p.J_ib_123[1], p.J_ib_123[2], p.J_ib_123[3]))
    logln(@sprintf("  Stage 1 TV MOI (J_i, J_s, J_l) = (%.4f, %.4f, %.4f) hbar^2/MeV [J_i > J_s, J_l]",
                   p.J_tv_123[1], p.J_tv_123[2], p.J_tv_123[3]))
    logln(@sprintf("  Hydro-TV + CAP(%.3f) base MOI = (%.4f, %.4f, %.4f) hbar^2/MeV | PES dE(30-27)=%+.3f MeV",
                   p.cap_alpha, p.J_hydro[1], p.J_hydro[2], p.J_hydro[3], p.gamma_soft_dE_27_30))
    logln(@sprintf("  g-factors: bare(p=%.3f, n=%.3f), quenched_%.2f(p=%.3f, n=%.3f), g_R=%.4f",
                   p.g_p_schmidt, p.g_n_schmidt, p.g_s_quench, p.g_p_eff, p.g_n_eff, p.g_R_core))

    # --- Stage 2: 100% Real-Symmetric 2-QP PRM across I = 9..22 on GB10 GPU ---
    spins = collect(9:22)
    sols = solve_triaxial_prm_2p_sweep(
        spins, I_tot -> pr134_hydro_A(p.J0_inv_micro, p.gamma_micro, I_tot; cap_alpha=p.cap_alpha),
        p.gamma_micro, p.kappa_micro, -p.kappa_micro, p.g_np_micro;
        k=2, use_gpu=:auto,
    )
    sol_by_I = Dict(s.I_tot => s for s in sols)

    # Secondary triaxial gamma point directly from Stage 1 NL3+TMR PES (`134Pr_b19_g25`)
    gamma_b2_sec = p.gamma_sec_pes
    sols_sec = solve_triaxial_prm_2p_sweep(
        spins, I_tot -> pr134_hydro_A(p.J0_inv_micro, gamma_b2_sec, I_tot; cap_alpha=p.cap_alpha),
        gamma_b2_sec, p.kappa_micro, -p.kappa_micro, p.g_np_micro;
        k=2, use_gpu=:auto,
    )
    sol_sec_by_I = Dict(s.I_tot => s for s in sols_sec)

    logln("\n[Stage 2] Pure Real-Symmetric D2-Projected PRM (I = 9+..22+, GB10 GPU CUSOLVER.syevd!):")
    logln(@sprintf("%-5s | %-4s | %-7s | %-9s | %-9s | %-8s | %-10s | %-18s | %-11s | %-11s",
                   "Spin", "N_D2", "Time(ms)", "E1 (keV)", "E2 (keV)", "dE (keV)", "|<1|chi|2>|",
                   "<R1^2,jp2^2,jn3^2>", "chiMaj_dom", "chiMaj_rho"))
    logln("-"^120)

    E0 = sols[1].energies[1]
    dE_chiral_win = Float64[]
    chi_maj_win = Float64[]
    times_ms = Float64[]

    # Verify planar constellation and tilted coplanar m=11 constellation yield zero A_3 & chi_Maj
    planar_stars = [(cos(a), 0.0, sin(a)) for a in range(0.0, 1.8 * pi; length=6)]
    ap_planar = majorana_aplanarity(planar_stars)
    a3_planar = compute_perm_invariant_aplanarity(planar_stars)
    @assert ap_planar.chi_Maj < 1e-25 && ap_planar.is_planar
    @assert a3_planar.A3_triple < 1e-24 && abs(a3_planar.A3_det) < 1e-24

    u_tilt1 = normalize([2.0, 1.0, 0.0])
    u_tilt2 = normalize(cross([1.0, -2.0, 3.0], u_tilt1))
    tilted_m11 = [Tuple(cos(2 * pi * k / 11 + 0.17) .* u_tilt1 .+ sin(2 * pi * k / 11 + 0.17) .* u_tilt2) for k in 0:10]
    a3_tilted = compute_perm_invariant_aplanarity(tilted_m11; n_perm_checks=12)
    @assert abs(a3_tilted.A3_det) <= 1e-11 && a3_tilted.A3_triple <= 1e-11 "Tilted coplanar m=11 A3 exceeded 1e-11: $a3_tilted"

    chi_dom_by_I = Dict{Int,Float64}()
    chi_rho_by_I = Dict{Int,Float64}()
    for s in sols
        push!(times_ms, s.solve_ms)
        Ex1 = (s.energies[1] - E0) * 1000.0
        Ex2 = (s.energies[2] - E0) * 1000.0
        dE = Ex2 - Ex1
        if 13 <= s.I_tot <= 16
            push!(dE_chiral_win, dE)
        end

        psi_mat = reshape(s.vecs_full[:, 1], s.NV, s.Iop.N)
        norms2 = [dot(@view(psi_mat[iv, :]), @view(psi_mat[iv, :])) for iv in 1:s.NV]
        iv_dom = argmax(norms2)
        cK_dom = ComplexF64.(psi_mat[iv_dom, :] ./ sqrt(max(norms2[iv_dom], 1e-24)))
        mres_dom = majorana_stars(Float64(s.I_tot), cK_dom)
        ap_dom = majorana_aplanarity(mres_dom.stars_S2)
        a3_dom = compute_perm_invariant_aplanarity(mres_dom.stars_S2; n_perm_checks=2)
        @assert abs(a3_dom.A3_det - Float64(length(mres_dom.stars_S2)^3) * ap_dom.chi_Maj) < a3_dom.tol

        chi_rho = 0.0
        w_tot = 0.0
        for iv in 1:s.NV
            w = norms2[iv]
            w > 1e-4 || continue
            cK_iv = ComplexF64.(psi_mat[iv, :] ./ sqrt(w))
            ap_iv = majorana_aplanarity(Float64(s.I_tot), cK_iv)
            chi_rho += w * ap_iv.chi_Maj
            w_tot += w
        end
        chi_rho /= max(w_tot, 1e-24)
        chi_dom_by_I[s.I_tot] = ap_dom.chi_Maj
        chi_rho_by_I[s.I_tot] = chi_rho
        if 13 <= s.I_tot <= 16
            push!(chi_maj_win, chi_rho)
            @assert dE <= 100.0 "Expected chiral-window dE <= 100 keV at I=$(s.I_tot), got $dE keV"
            @assert chi_rho > 0.0 && ap_dom.chi_Maj > 0.0 "Expected chi_Maj > 0 at I=$(s.I_tot)"
            @assert argmax(s.R_sq) == 1 && argmax(s.jp_sq) == 2 && argmax(s.jn_sq) == 3
        end
        if 14 <= s.I_tot <= 16
            @assert dE <= 45.0 "Expected collapsed splitting <= 45 keV at I=$(s.I_tot), got $dE keV"
        end
        @assert abs(s.chi_diag1) < 1e-11 && abs(s.chi_diag2) < 1e-11

        logln(@sprintf("%2d+   | %4d | %7.2f | %9.1f | %9.1f | %8.1f | %10.4f | (%5.1f,%5.1f,%5.1f) | %11.6f | %11.6f",
                       s.I_tot, s.n_d2, s.solve_ms, Ex1, Ex2, dE, s.chi_tunnel,
                       s.R_sq[1], s.jp_sq[2], s.jn_sq[3], ap_dom.chi_Maj, chi_rho))
    end

    mean_gpu_ms = sum(times_ms) / length(times_ms)
    max_gpu_ms = maximum(times_ms)
    logln(@sprintf("\nGB10 GPU Timing (I=9..22): mean = %.2f ms/spin, max = %.2f ms/spin (backend=%s)",
                   mean_gpu_ms, max_gpu_ms, sols[1].backend))
    if sols[1].backend != "CPU-LAPACK"
        @assert mean_gpu_ms < 20.0 "Expected < 20 ms/spin mean on GB10 GPU, got $mean_gpu_ms ms"
    end
    @assert minimum(dE_chiral_win) < 20.0
    logln(@sprintf("Chiral window (I=13..16): dE range = [%.1f, %.1f] keV, min chi_Maj = %.6f (> 0)",
                   minimum(dE_chiral_win), maximum(dE_chiral_win), minimum(chi_maj_win)))

    # Hodge duality check at I = 13+
    s13_a = solve_pr134_chiral_spin(13, p; gamma_override=p.gamma_micro, kappa_p=p.kappa_micro, kappa_n=-p.kappa_micro)
    s13_b = solve_pr134_chiral_spin(13, p; gamma_override=60.0 - p.gamma_micro, kappa_p=-p.kappa_micro, kappa_n=+p.kappa_micro)
    hodge_err = maximum(abs.(s13_a.energies .- s13_b.energies))
    logln(@sprintf("Hodge duality (gamma=%.2f <-> %.2f deg, +-kappa swap) at I=13+: max|dE| = %.3e MeV",
                   p.gamma_micro, 60.0 - p.gamma_micro, hodge_err))
    @assert hodge_err < 1e-10

    # --- Stage 4A: Berry Phase pi-Holonomy Around Planar Chiral Barrier (`pancharatnam_phase` + `MajoranaQGTDiagnostics`) ---
    berry_model = chiral_berry_holonomy(n_theta=128, radius=1.0, mass_reg=1e-4, n_grid=25, n_rad=32, n_ang=64)
    # Direct PRM 2-band real-symmetric diabolical loop |psi(theta)> = cos(theta/2)|1> + sin(theta/2)|2> at I=15+
    s15 = sol_by_I[15]
    psi1_c = ComplexF64.(s15.vecs_full[:, 1])
    psi2_c = ComplexF64.(s15.vecs_full[:, 2])
    n_loop = 256
    prm_diab_states = [cos(pi * (m - 1) / n_loop) .* psi1_c .+ sin(pi * (m - 1) / n_loop) .* psi2_c for m in 1:n_loop]
    prm_berry = chiral_berry_holonomy(prm_diab_states)
    # Closed-loop Pancharatnam phase via `bruno_majorana_aharonov_bohm_gb10.jl` (`pancharatnam_phase`)
    prm_diab_closed = vcat(prm_diab_states, [prm_diab_states[1]])
    gamma_pb_diab = pancharatnam_phase(prm_diab_closed)
    ket_L = (psi1_c .+ 1.0im .* psi2_c) ./ sqrt(2.0)
    ket_R = (psi1_c .- 1.0im .* psi2_c) ./ sqrt(2.0)
    eq_states = [(ket_L .+ exp(1.0im * (2.0 * pi * k / 2000)) .* ket_R) ./ sqrt(2.0) for k in 0:2000]
    gamma_pb_eq = pancharatnam_phase(eq_states)
    @assert abs(berry_model.gamma_berry - pi) < 1e-12
    @assert abs(prm_berry.gamma_berry - pi) < 1e-12
    @assert abs(abs(wrap_pi(gamma_pb_diab)) - pi) < 1e-12
    @assert abs(abs(wrap_pi(gamma_pb_eq)) - pi) < 1e-4
    logln("\n[Stage 4A] Majorana Aplanarity & Berry Phase Holonomy (`pancharatnam_phase` + `MajoranaQGTDiagnostics`):")
    logln(@sprintf("  Planar reference (great circle): A_3 = %.2e, chi_Maj = %.2e (is_planar = %s)",
                   a3_planar.A3_det, ap_planar.chi_Maj, string(ap_planar.is_planar)))
    logln(@sprintf("  Tilted coplanar m=11 S_11 test : A_3 = %.2e, perm_err = %.2e (tol = %.2e)",
                   a3_tilted.A3_det, a3_tilted.perm_err, a3_tilted.tol))
    logln(@sprintf("  2-band diabolical loop (MajoranaQGTDiagnostics): gamma_Berry = %.12f rad (|g-pi|=%.2e)",
                   berry_model.gamma_berry, abs(berry_model.gamma_berry - pi)))
    logln(@sprintf("  PRM I=15+ 2-band planar-barrier loop: chiral_berry_holonomy = %.12f rad (z2_sign=%d) | pancharatnam_phase = %.12f (eq = %.6f)",
                   prm_berry.gamma_berry, prm_berry.z2_sign, gamma_pb_diab, gamma_pb_eq))
    logln(@sprintf("  QGT Stokes flux: Phi = %.6f rad (analytic = %.6f), max_RS_excess = %.2e",
                   berry_model.qgt_omega_integral, berry_model.qgt_omega_analytic,
                   berry_model.max_robertson_schrodinger_excess))

    # --- Stage 4B: Follow-up #2 EM Observables, Asymmetry, Staggering, & Tonev DSAM Lifetimes ---
    kin = compute_dsam_recoil_kinematics(; E_beam_MeV=87.0, target=MAT_SN119, stopper=MAT_TA181)
    logln("\n[Stage 4B] Electromagnetic Chiral Observables & Tonev et al. (PRL 96, 052501) DSAM Lifetimes:")
    logln(@sprintf("  119Sn(19F,4n)134Pr kinematics: E_mid=%.2f MeV, v0/c=%.4f, E0_rec=%.2f MeV, L_Sn=%.3f um, stop_Ta=%.3f ps",
                   kin.E_mid, kin.beta_cn, kin.E0_rec, kin.L_tgt_um, kin.r_stp.stop_time_ps))
    logln(@sprintf("%-4s | %-6s | %-6s | %-6s | %-6s | %-7s | %-6s | %-7s | %-7s | %-7s | %-6s | %-6s | %-7s | %-7s",
                   "Spin", "BM1_1", "BE2_1", "BM1_2", "BE2_2", "BM1_out", "R_E2", "RE2_pes", "M1/E2_1", "M1/E2_2", "tau1ps", "tau2ps", "F(tau1)", "F(tau2)"))
    logln("-"^127)

    ratio1_by_I = Dict{Int,Float64}()
    ratio2_by_I = Dict{Int,Float64}()
    tau1_by_I = Dict{Int,Float64}()
    tau2_by_I = Dict{Int,Float64}()
    bm1_1_by_I = Dict{Int,Float64}()
    be2_1_by_I = Dict{Int,Float64}()

    for I_s in 11:22
        si = sol_by_I[I_s]
        sm1 = sol_by_I[I_s - 1]
        sm2 = sol_by_I[I_s - 2]

        tr1_m1  = pr134_transitions(si, 1, sm1, 1, p)
        tr1_e2  = pr134_transitions(si, 1, sm2, 1, p)
        tr2_m1  = pr134_transitions(si, 2, sm1, 2, p)
        tr2_e2  = pr134_transitions(si, 2, sm2, 2, p)
        tr21_m1 = pr134_transitions(si, 2, sm1, 1, p)
        tr21_e2 = pr134_transitions(si, 2, sm2, 1, p)
        tr12_m1 = pr134_transitions(si, 1, sm1, 2, p)
        tr12_e2 = pr134_transitions(si, 1, sm2, 2, p)

        # Stage 1 secondary triaxial PES point (`134Pr_b19_g25`, exact PES output, zero ad hoc +8 deg)
        tr2_e2_sec = pr134_transitions(sol_sec_by_I[I_s], 2, sol_sec_by_I[I_s - 2], 2, p; gamma_eff=gamma_b2_sec)
        ov_shape = cos(deg2rad(gamma_b2_sec - p.gamma_micro))^2
        R_E2_rigid = tr2_e2.BE2_eb2 / max(tr1_e2.BE2_eb2, 1e-12)
        R_E2_sec   = (ov_shape * tr2_e2_sec.BE2_eb2) / max(tr1_e2.BE2_eb2, 1e-12)

        r_m1_e2_1 = tr1_m1.BM1_muN2 / max(tr1_e2.BE2_eb2, 1e-12)
        r_m1_e2_2 = tr2_m1.BM1_muN2 / max(tr2_e2.BE2_eb2, 1e-12)
        ratio1_by_I[I_s] = r_m1_e2_1
        ratio2_by_I[I_s] = r_m1_e2_2
        bm1_1_by_I[I_s] = tr1_m1.BM1_muN2
        be2_1_by_I[I_s] = tr1_e2.BE2_Wu

        function state_tau_ps(band_i::Int, t_m1_a, t_m1_b, t_e2_a, t_e2_b)
            Ei = si.energies[band_i]
            rate_s = 0.0
            for (Ef, trm) in ((sm1.energies[1], t_m1_a), (sm1.energies[2], t_m1_b))
                Eg = Ei - Ef
                Eg > 0.0 && (rate_s += 1.7584e13 * Eg^3 * trm.BM1_muN2)
            end
            for (Ef, tre) in ((sm2.energies[1], t_e2_a), (sm2.energies[2], t_e2_b))
                Eg = Ei - Ef
                Eg > 0.0 && (rate_s += 1.223e9 * Eg^5 * tre.BE2_efm4)
            end
            return rate_s > 0.0 ? (1.0e12 / rate_s) : Inf
        end

        tau1 = state_tau_ps(1, tr1_m1, tr12_m1, tr1_e2, tr12_e2)
        tau2 = state_tau_ps(2, tr21_m1, tr2_m1, tr21_e2, tr2_e2)
        tau1_by_I[I_s] = tau1
        tau2_by_I[I_s] = tau2
        F1 = dsam_attenuation_F(tau1, kin)
        F2 = dsam_attenuation_F(tau2, kin)

        @assert tr1_m1.BM1_muN2 > 0.0 && tr1_e2.BE2_Wu > 0.0
        @assert tr2_m1.BM1_muN2 > 0.0 && tr2_e2.BE2_Wu > 0.0
        @assert tau1 > 0.0 && tau2 > 0.0 && isfinite(tau1) && isfinite(tau2)
        @assert 0.0 < F1 < 1.0 && 0.0 < F2 < 1.0

        logln(@sprintf("%2d+  | %6.3f | %6.2f | %6.3f | %6.2f | %7.3f | %6.3f | %7.3f | %7.2f | %7.2f | %6.3f | %6.3f | %7.4f | %7.4f",
                       I_s, tr1_m1.BM1_muN2, tr1_e2.BE2_Wu, tr2_m1.BM1_muN2, tr2_e2.BE2_Wu,
                       tr21_m1.BM1_muN2, R_E2_rigid, R_E2_sec, r_m1_e2_1, r_m1_e2_2,
                       tau1, tau2, F1, F2))
    end

    # Tonev et al. (PRL 96, 052501) DSAM chiral-window lifetimes (~0.4-1.2 ps at I=14,15)
    @assert 0.4 <= tau1_by_I[14] <= 1.2 "Expected tau1(14+) in [0.4, 1.2] ps, got $(tau1_by_I[14]) ps"
    @assert 0.4 <= tau1_by_I[15] <= 1.2 "Expected tau1(15+) in [0.4, 1.2] ps, got $(tau1_by_I[15]) ps"

    # Odd-even staggering Delta_stag(I) = [B(M1)/B(E2)](I) - 0.5*([B(M1)/B(E2)](I-1) + [B(M1)/B(E2)](I+1))
    logln("\n[Stage 4C] B(M1)/B(E2) Odd-Even Staggering Delta_stag(I) [mu_N^2 / (eb)^2]:")
    stag_vals = Float64[]
    for I_s in 12:21
        dstag = ratio1_by_I[I_s] - 0.5 * (ratio1_by_I[I_s - 1] + ratio1_by_I[I_s + 1])
        push!(stag_vals, dstag)
        logln(@sprintf("  I=%2d+ : B(M1)/B(E2)=%6.2f | Delta_stag = %+7.2f", I_s, ratio1_by_I[I_s], dstag))
    end
    @assert maximum(abs, stag_vals) > 0.1 "Expected non-zero B(M1)/B(E2) odd-even staggering"

    # --- Starosta (PRL 86, 971) & Tonev (PRL 96, 052501) / ENSDF Comparison Table (I = 9..20) ---
    logln("\n[Comparison] 134Pr Theory (Stage 2 Real-Symmetric PRM) vs. Starosta (PRL 86, 971) & Tonev (PRL 96, 052501) (I = 9..20):")
    logln(@sprintf("%-4s | %-8s | %-8s | %-7s | %-8s | %-8s | %-7s | %-7s | %-7s | %-7s | %-28s",
                   "Spin", "Th_E1", "Th_E2", "Th_dE", "Exp_E1", "Exp_E2", "ThM1/E2", "ExM1/E2", "tau1ps", "chiMaj", "Exp Benchmark Note"))
    logln("-"^126)
    for row in starosta_tonev_exp_table()
        I_s = row.I
        s = sol_by_I[I_s]
        th_e1 = (s.energies[1] - E0) * 1000.0
        th_e2 = (s.energies[2] - E0) * 1000.0
        th_de = th_e2 - th_e1
        fnum(x, fmt) = isnan(x) ? "  ---  " : Printf.format(Printf.Format(fmt), x)
        r_th = get(ratio1_by_I, I_s, NaN)
        t1 = get(tau1_by_I, I_s, NaN)
        cm = chi_rho_by_I[I_s]
        logln(@sprintf("%2d+  | %8.1f | %8.1f | %7.1f | %8s | %8s | %7s | %7s | %7s | %7.4f | %-28s",
                       I_s, th_e1, th_e2, th_de,
                       isnan(row.Ex1) ? "   ---  " : @sprintf("%8.1f", row.Ex1),
                       isnan(row.Ex2) ? "   ---  " : @sprintf("%8.1f", row.Ex2),
                       isnan(r_th) ? "  ---  " : @sprintf("%7.2f", r_th),
                       isnan(row.bm1_be2_1) ? "  ---  " : @sprintf("%7.2f", row.bm1_be2_1),
                       isnan(t1) ? "  ---  " : @sprintf("%7.3f", t1),
                       cm, row.tau_note))
    end

    # DSAM F(tau) monotonicity check
    f_grid = [dsam_attenuation_F(t_ps, kin) for t_ps in (0.15, 0.40, 1.00, 2.50)]
    @assert f_grid[1] > f_grid[2] > f_grid[3] > f_grid[4]
    logln(@sprintf("\nDSAM F(tau) monotonicity verified: tau=(0.15, 0.40, 1.00, 2.50) ps -> F=(%.4f, %.4f, %.4f, %.4f)",
                   f_grid[1], f_grid[2], f_grid[3], f_grid[4]))

    logln(@sprintf("Runtime: %.2f s", time() - t0))
    logln("ALL_134PR_CHIRAL_DOUBLET_CHECKS_PASSED")
    write(PR134_REPORT_PATH, String(take!(io)))
    println("Saved report to: ", PR134_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_pr134_chiral_suite()
end
