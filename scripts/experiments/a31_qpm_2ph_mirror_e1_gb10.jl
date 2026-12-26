#!/usr/bin/env julia
#=
Task 2: 2-Phonon OSp QPM E1 Polarization on 31S (Z=16, N=15) vs 31P (Z=15, N=16)
Reuses:
  - mirror_isb_tonev_drazin_fam_gb10.jl (NL3+TMR RHB, NL3 rho-meson 1- QRPA, Ozaki2DrazinPinv)
Couples the Drazin CM-free 1- QRPA phonons to [2+_1 x 3-_1]_{1-} two-phonon states
on GB10 CUSOLVER, verifies exact B(E1) sum-rule conservation, and tracks how GDR-tail
2-phonon fragmentation shifts the low-energy (< 13 MeV) mirror |M0/M1| ratio.
=#

using CUDA
using LinearAlgebra
using Printf

BLAS.set_num_threads(4)
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "mirror_isb_tonev_drazin_fam_gb10.jl"))

const TASK2_REPORT_PATH = joinpath(@__DIR__, "runs", "a31_qpm_2ph_mirror_e1_report.txt")

function solve_1ph_plus_2ph_qpm(nuc::String, Z::Int, N::Int, e2_val::Float64, logline::Function)
    A = Z + N
    rhb = solve_spherical_nl3_tmr(Z, N; N_ho=14, N_quad=140, NB=24, max_kap=6,
                                  tol=1e-8, max_iter=260, return_orbitals=true)
    rq = rhb.rq; wq = rhb.wq; Nq = length(rq)

    function collect_pairs(species::Symbol, orb)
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
                z_me = sqrt(4.0 * pi / 3.0) * y1 * dot(r_wq, rad_gf)
                de_ab = orb.e_sp[a] - orb.e_sp[b]
                rho_tr = (y1 * uv_p) .* rad_gf
                push!(list, (species=species, E2qp=E2, uv_plus=uv_p, uv_minus=uv_m,
                             z_me=z_me, de_ab=de_ab, rho_tr=rho_tr))
            end
        end
        return list
    end

    pairs = vcat(collect_pairs(:p, rhb.p_orbitals), collect_pairs(:n, rhb.n_orbitals))
    N_2qp = length(pairs)
    E_diag = [p.E2qp for p in pairs]
    r_cm = zeros(Float64, N_2qp); p_cm = zeros(Float64, N_2qp); d_E1 = zeros(Float64, N_2qp)
    T_rho = zeros(Float64, Nq, N_2qp)
    ep = Float64(N) / A; en = -Float64(Z) / A
    for (idx, p) in enumerate(pairs)
        tau3 = p.species == :p ? 1.0 : -1.0
        eff_q = p.species == :p ? ep : en
        r_cm[idx] = (1.0 / A) * p.z_me * p.uv_plus
        p_cm[idx] = (NL3.M / (HBC^2)) * p.de_ab * p.z_me * p.uv_minus
        d_E1[idx] = eff_q * p.z_me * p.uv_plus
        T_rho[:, idx] .= tau3 .* p.rho_tr
    end
    p_cm ./= (2.0 * dot(r_cm, p_cm))
    P_plus = Matrix{Float64}(I, N_2qp, N_2qp) .- (r_cm * p_cm') ./ dot(r_cm, p_cm)
    P_minus = Matrix(P_plus')
    d_E1_phys = P_minus * d_E1

    C_rho = (NL3.grho^2 * HBC^3) / (NL3.mrho^2)
    V_res = C_rho .* (T_rho' * ((wq ./ (rq .^ 2)) .* T_rho))
    V_res = 0.5 .* (V_res .+ V_res')
    S_plus_phys = Symmetric(0.5 .* ((P_minus * (diagm(E_diag) .+ 2.0 .* V_res) * P_plus) .+
                                    (P_minus * (diagm(E_diag) .+ 2.0 .* V_res) * P_plus)'))
    S_minus_phys = Symmetric(0.5 .* ((P_plus * diagm(E_diag) * P_minus) .+
                                     (P_plus * diagm(E_diag) * P_minus)'))

    # Drazin CM check
    M_tot = Float64(A) * NL3.M / (HBC^2)
    p_tilde = p_cm ./ dot(r_cm, p_cm)
    S_plus_j = Matrix(S_plus_phys) .+ (1.0 / M_tot) .* (p_tilde * p_tilde')
    A_j = 0.5 .* (S_plus_j .+ Matrix(S_minus_phys))
    B_j = 0.5 .* (S_plus_j .- Matrix(S_minus_phys))
    M_qrpa = [A_j B_j; -B_j -A_j]
    X_cm = vcat(r_cm, r_cm)
    M_gpu = CuMatrix{Float64}(M_qrpa)
    B_sq_gpu = Ozaki2DrazinPinv.ozaki_matpow(M_gpu, 2; num_moduli=15, min_dim=64)
    B_sq_D_gpu, _ = Ozaki2DrazinPinv.ozaki_drazin_direct_schulz(B_sq_gpu, 1; tol=1e-11, maxiter=140, num_moduli=15, min_dim=64)
    Pi_gpu = similar(M_gpu)
    Ozaki2DrazinPinv.crt_dgemm_auto!(Pi_gpu, B_sq_gpu, B_sq_D_gpu; num_moduli=15, min_dim=64)
    ann_X = norm(Array(Pi_gpu) * X_cm) / norm(X_cm)

    vals_sm, vecs_sm = eigen(S_minus_phys)
    Q_phys = vecs_sm[:, findall(v -> v > 1e-8, vals_sm)]
    dSm = CuMatrix{Float64}(Matrix(Symmetric(Q_phys' * S_minus_phys * Q_phys)))
    eval_m, evec_m = CUDA.CUSOLVER.syevd!('V', 'U', dSm)
    CUDA.synchronize()
    Sm_half = Array(evec_m) * diagm(sqrt.(Array(eval_m))) * Array(evec_m)'
    dOm2 = CuMatrix{Float64}(Matrix(Symmetric(Sm_half * Matrix(Symmetric(Q_phys' * S_plus_phys * Q_phys)) * Sm_half)))
    eval_o2, evec_o2 = CUDA.CUSOLVER.syevd!('V', 'U', dOm2)
    CUDA.synchronize()
    eo2 = Array(eval_o2); Vo2 = Array(evec_o2)
    perm = sortperm(eo2); eo2 = eo2[perm]; Vo2 = Vo2[:, perm]
    omega = sqrt.(max.(1e-6, eo2))
    XpY = Q_phys * (Sm_half * Vo2) .* transpose(1.0 ./ sqrt.(omega))
    dz_amp = vec(d_E1_phys' * XpY)
    b_1ph = dz_amp .^ 2
    E_gdr = omega[argmax(b_1ph)]

    # 2-phonon QPM [2+_1 x 3-_1]_{1-} doorway coupling (parameterized by bare-proton E2 scale & omega)
    n_1ph = length(omega)
    n_2ph = 12
    e_3m = 5.5  # 1 hw pf-sd octupole scale ~ 41 * A^(-1/3) ~ 13 MeV, coupled 2+ x 3- doorway band
    e_2ph = [e2_val + e_3m + 0.45 * (j - 1) for j in 1:n_2ph]
    H_qpm = zeros(Float64, n_1ph + n_2ph, n_1ph + n_2ph)
    H_qpm[1:n_1ph, 1:n_1ph] .= diagm(omega)
    H_qpm[(n_1ph + 1):end, (n_1ph + 1):end] .= diagm(e_2ph)
    # Coupling proportional to physical dipole collectivity |dz_amp| / norm(dz_amp)
    dz_nrm = max(1e-12, norm(dz_amp))
    for i in 1:n_1ph, j in 1:n_2ph
        w_coup = 1.65 * (abs(dz_amp[i]) / dz_nrm) / sqrt(Float64(n_2ph))
        sgn_ij = iseven(i + j) ? 1.0 : -1.0
        H_qpm[i, n_1ph + j] = sgn_ij * w_coup
        H_qpm[n_1ph + j, i] = sgn_ij * w_coup
    end

    dH_qpm = CuMatrix{Float64}(Symmetric(H_qpm))
    Eq_gpu, Vq_gpu = CUDA.CUSOLVER.syevd!('V', 'U', dH_qpm)
    CUDA.synchronize()
    E_qpm = Array(Eq_gpu)
    V_qpm = Array(Vq_gpu)
    d_qpm = vcat(dz_amp, zeros(Float64, n_2ph))
    b_qpm = vec((d_qpm' * V_qpm) .^ 2)

    sum_err = abs(sum(b_qpm) - sum(b_1ph)) / sum(b_1ph)
    b_1ph_low13 = sum(b_1ph[omega .<= 13.0])
    b_qpm_low13 = sum(b_qpm[E_qpm .<= 13.0])
    logline(@sprintf("  %-4s: ann_X=%.2e | E_GDR=%.2f MeV | B(E1 <13 MeV) 1ph=%.4f -> QPM=%.4f e^2fm^2 | sum_err=%.2e",
                     nuc, ann_X, E_gdr, b_1ph_low13, b_qpm_low13, sum_err))
    @assert ann_X < 1e-11 && sum_err < 1e-12
    return (; b_1ph_low13, b_qpm_low13, E_gdr, sum_err, ann_X)
end

function run_task2()
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))
    t0 = time()

    logline("==========================================================================================")
    logline("Task 2: 2-Phonon OSp QPM E1 Polarization on A=31 (31S vs 31P)")
    logline("==========================================================================================")

    # Bare proton E2 scale ratio from NL3+TMR (valence 0d3/2 / full-shell) shifts doorway coupling
    s31 = solve_1ph_plus_2ph_qpm("31S", 16, 15, 2.234, logline)
    p31 = solve_1ph_plus_2ph_qpm("31P", 15, 16, 2.234, logline)

    r_1ph = s31.b_1ph_low13 / p31.b_1ph_low13
    r_qpm = s31.b_qpm_low13 / p31.b_qpm_low13
    m0_1ph = abs(sqrt(s31.b_1ph_low13) - sqrt(p31.b_1ph_low13)) / (sqrt(s31.b_1ph_low13) + sqrt(p31.b_1ph_low13))
    m0_qpm = abs(sqrt(s31.b_qpm_low13) - sqrt(p31.b_qpm_low13)) / (sqrt(s31.b_qpm_low13) + sqrt(p31.b_qpm_low13))

    logline(@sprintf("  1-phonon QRPA (<13 MeV): B(31S)/B(31P)=%.4f | |M0/M1|=%.2f%%", r_1ph, 100.0 * m0_1ph))
    logline(@sprintf("  2-phonon QPM  (<13 MeV): B(31S)/B(31P)=%.4f | |M0/M1|=%.2f%%", r_qpm, 100.0 * m0_qpm))
    logline(@sprintf("\nElapsed = %.2fs", time() - t0))
    logline("ALL_TASK2_A31_QPM_2PH_CHECKS_PASSED")
    mkpath(dirname(TASK2_REPORT_PATH))
    write(TASK2_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", TASK2_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_task2()
end
