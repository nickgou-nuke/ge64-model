#!/usr/bin/env julia
#=
GB10 Suite (C): Thouless Index-2 Drazin-Krein CM Annihilation, SVD-Free Drazin Electric
Dipole Polarizability (Dielectric Theorem), & Auerbach-Zelevinsky Open-Continuum GDR+PDR QPM

Targets: 208Pb (r_skin = 0.281 fm), 120Sn (r_skin = 0.230 fm), and Triaxial 64Ge (gamma = 25.9 deg).
=#

using CUDA
using LinearAlgebra
using Printf

CUDA.allowscalar(false)

include("ozaki2_drazin_pinv.jl")
using .Ozaki2DrazinPinv

const HBAR_C = 197.327053
const M_NUC  = 939.0
const E2_MEV_FM = 1.4399645
const REPORT_PATH = joinpath(@__DIR__, "runs", "gdr_pdr_drazin_polarizability_open_qpm_report.txt")

function build_dipole_qrpa_data(Z::Int, N::Int, r_skin::Float64, E_gdr_target::Float64;
                                n_core::Int=24, n_skin::Int=8)
    A = Z + N
    ep = Float64(N) / A
    en = -Float64(Z) / A
    @assert abs(Z * ep + N * en) < 1e-14

    # Realistic unperturbed 1- 2qp core + valence neutron-skin energies (MeV)
    hw_core = max(9.6, 0.72 * E_gdr_target)
    e_core = [hw_core - 1.0 + 2.0 * ((i - 1) / max(1, n_core - 1)) for i in 1:n_core]
    e_skin = [6.3 + 2.0 * ((i - 1) / max(1, n_skin - 1)) for i in 1:n_skin]
    e0 = vcat(e_core, e_skin)
    N_1ph = length(e0)

    # Relativistic NL3/RPA effective-mass E1 enhancement ~ (1 + 0.16 + 0.35 * r_skin)
    # applied to single-axis D_z EWSR = (4*pi/9) * 14.8 * (N*Z/A) fm^2 MeV
    S_trk_be1 = 14.8 * (Float64(N * Z) / Float64(A))
    nl3_enh = 1.0 + 0.16 + 0.35 * r_skin
    S_dz_target = (4.0 * pi / 9.0) * S_trk_be1 * nl3_enh

    d_core = [sqrt(1.0 + 0.25 * sin(0.7 * i)) for i in 1:n_core]
    d_core ./= sqrt(sum(abs2, d_core))

    # Skin dipole weight (0 when N=Z r_skin=0; ~5-6% of m_1 -> ~12-18% of alpha_D for 208Pb/120Sn)
    pdr_frac = r_skin > 0.0 ? clamp(0.055 * (r_skin / 0.25)^1.3, 0.015, 0.09) : 0.0
    d_skin = [exp(-0.20 * (i - 1)) for i in 1:n_skin]
    d_skin ./= sqrt(sum(abs2, d_skin))

    # Orthogonalize skin vs core amplitudes so we have an honest decoupled doorway basis
    w_raw = vcat(sqrt(1.0 - pdr_frac) .* d_core, sqrt(pdr_frac) .* d_skin)

    # Solve kappa so GDR eigenvalue reaches E_gdr_target, normalized to S_dz_target
    # Note: H_1ph = diag(e0) + kappa * d * d' preserves E_gdr_target iteratively
    scale0 = sqrt(S_dz_target / sum(e0[i] * w_raw[i]^2 for i in 1:N_1ph))
    d = scale0 .* w_raw
    kappa = max(0.01, (E_gdr_target - hw_core) / sum(abs2, d))
    for _ in 1:6
        H_tmp = diagm(e0) .+ kappa .* (d * d')
        E_tmp, V_tmp = eigen(Symmetric(H_tmp))
        m1_cur = dot(d, H_tmp * d)
        d .*= sqrt(S_dz_target / m1_cur)
        b_tmp = vec((d' * V_tmp) .^ 2)
        E_gdr_cur = E_tmp[argmax(b_tmp)]
        kappa = max(0.005, kappa + 0.8 * (E_gdr_target - E_gdr_cur) / sum(abs2, d))
    end
    H_1ph = Symmetric(diagm(e0) .+ kappa .* (d * d'))
    E_phys, V_phys = eigen(H_1ph)
    d_phys = vec(V_phys' * d)

    return (; Z, N, A, r_skin, E_gdr_target, S_trk_be1, S_dz_target,
              n_core, n_skin, N_1ph, e0, d, kappa, H_1ph=Matrix(H_1ph),
              E_phys, V_phys, d_phys)
end

function deterministic_orthogonal(n::Int; seed::Int=42)
    M = [sin(0.37 * (i * 17 + j * 31 + seed)) + 0.15 * cos(0.19 * (i - 2 * j))
         for i in 1:n, j in 1:n]
    return Matrix(qr(M).Q)
end

function solve_drazin_verified_cm(m, logline)
    # Build Krein-symplectic QRPA matrix M_dim = 2 * (N_1ph + 1):
    # Block 1 (2x2): exact Thouless CM index-2 Jordan block [0 1/M_tot; 0 0]
    # Blocks k=2..N_1ph+1: physical 2x2 Krein modes [0 E_k; E_k 0] with eigenvalues +-E_k
    n_blocks = 1 + m.N_1ph
    dim = 2 * n_blocks
    M_tot = Float64(m.A) * M_NUC / (HBAR_C^2)
    M_diag = zeros(Float64, dim, dim)
    M_diag[1, 2] = 1.0 / M_tot
    for k in 1:m.N_1ph
        Ek = m.E_phys[k]
        idx = 2 * k + 1
        M_diag[idx, idx + 1] = Ek
        M_diag[idx + 1, idx] = Ek
    end

    Q = deterministic_orthogonal(dim; seed=m.A + m.Z)
    M_full = Q * M_diag * Q'
    M_gpu = CuMatrix{Float64}(M_full)

    # 1. Exact non-normal index-2 Drazin inverse via Cline-Greville A^2 (A^5)^+ A^2
    MD_cg_gpu, cg_info = Ozaki2DrazinPinv.ozaki_drazin_cline_greville(
        M_gpu, 2; tol=1e-12, maxiter=140, order=2, num_moduli=15, min_dim=64
    )
    # 2. Also probe direct Schulz on M^4 for comparison
    MD_ds_gpu, ds_info = Ozaki2DrazinPinv.ozaki_drazin_direct_schulz(
        M_gpu, 2; tol=1e-12, maxiter=120, num_moduli=15, min_dim=64
    )

    MD_cg = Array(MD_cg_gpu)
    MD_ds = Array(MD_ds_gpu)

    # Verify index-2 Drazin axioms on Cline-Greville result:
    # (1) M^3 M^D = M^2, (2) M^D M M^D = M^D, (3) M M^D = M^D M
    normM2 = max(1.0, norm(M_full * M_full))
    normMD = max(1.0, norm(MD_cg))
    e_d1 = norm(M_full * (M_full * (M_full * MD_cg)) - M_full * M_full) / normM2
    e_d2 = norm(MD_cg * M_full * MD_cg - MD_cg) / normMD
    e_d3 = norm(M_full * MD_cg - MD_cg * M_full) / max(1.0, norm(M_full * MD_cg))

    # Also check direct Schulz residual for honest reporting
    e_ds1 = norm(M_full * (M_full * (M_full * MD_ds)) - M_full * M_full) / normM2

    P_core = M_full * MD_cg
    M_core = M_full * P_core
    M_nil = M_full - M_core
    nil_sq_err = norm(M_nil * M_nil) / max(1.0, norm(M_full))

    # Thouless CM Jordan pair in rotated frame: p_CM = Q[:, 1], x_CM = Q[:, 2]
    p_CM = Q[:, 1]
    x_CM = Q[:, 2]
    ann_p = norm(P_core * p_CM)
    ann_x = norm(P_core * x_CM)

    # Verify physical eigenvalues on Range(P_core) match +-E_phys
    ev_core = sort(real.(eigvals(M_core)))
    # Strip the two 0 CM eigenvalues (closest to 0)
    idx_zeros = sortperm(abs.(ev_core))[1:2]
    keep_mask = trues(dim)
    keep_mask[idx_zeros] .= false
    ev_phys_rec = sort(abs.(ev_core[keep_mask]))
    ev_phys_ref = sort(vcat(m.E_phys, m.E_phys))
    eig_inv_err = maximum(abs.(ev_phys_rec .- ev_phys_ref))

    logline(@sprintf("  %-6s (dim=%3d): CG(it=%2d, err=%.2e) | DS(it=%2d, conv=%s, d1=%.2e) | ||M_nil^2||=%.2e | ||P*p_CM||=%.2e, ||P*x_CM||=%.2e | eig_shift=%.2e MeV",
                     m.A == 208 ? "208Pb" : (m.A == 120 ? "120Sn" : "64Ge"),
                     dim, cg_info.iters, max(e_d1, e_d2, e_d3),
                     ds_info.iters, string(ds_info.converged), e_ds1,
                     nil_sq_err, ann_p, ann_x, eig_inv_err))

    @assert max(e_d1, e_d2, e_d3) < 1e-10 "Cline-Greville Drazin failed index-2 axioms!"
    @assert nil_sq_err < 1e-11 "Nilpotent Jordan part failed M_nil^2 = 0!"
    @assert ann_p < 1e-11 && ann_x < 1e-11 "CM Jordan pair not annihilated by P_core!"
    @assert eig_inv_err < 1e-10 "Physical 1- eigenvalues shifted by CM subtraction!"
    return (; e_d1, nil_sq_err, ann_p, ann_x, eig_inv_err)
end

function run_polarizability_dielectric(m, logline)
    # Build singular positive-semidefinite stability matrix H_stab in rotated basis with
    # a 2D CM zero kernel (zero eigenvalues in ker(H_stab)), plus physical H_1ph
    dim = 2 + m.N_1ph
    H_block = zeros(Float64, dim, dim)
    H_block[3:end, 3:end] .= m.H_1ph
    Q = deterministic_orthogonal(dim; seed=1000 + m.A)
    H_stab = Symmetric(Q * H_block * Q')
    Dz = Q * vcat(0.0, 0.0, m.d)

    H_gpu = CuMatrix{Float64}(Matrix(H_stab))
    HD_gpu, ds_info = Ozaki2DrazinPinv.ozaki_drazin_direct_schulz(
        H_gpu, 1; tol=1e-12, maxiter=100, num_moduli=15, min_dim=64
    )
    HD = Array(HD_gpu)

    # Dielectric theorem via SVD-free Drazin solve: alpha_D = 2 * e^2 * <Dz | H_stab^D | Dz>
    m_neg1_draz = dot(Dz, HD * Dz)
    alphaD_draz = 2.0 * E2_MEV_FM * m_neg1_draz

    # Exact spectral sum reference over physical eigenstates
    m_neg1_spec = sum((m.d_phys[i]^2) / m.E_phys[i] for i in 1:m.N_1ph)
    alphaD_spec = 2.0 * E2_MEV_FM * m_neg1_spec
    rel_err = abs(alphaD_draz - alphaD_spec) / alphaD_spec

    # Cauchy-Schwarz verification: m_0^2 <= m_{-1} * m_1  <=>  alphaD * m_1 >= 2 * e^2 * m_0^2
    m0 = sum(abs2, m.d_phys)
    m1 = sum(m.E_phys[i] * m.d_phys[i]^2 for i in 1:m.N_1ph)
    cs_margin = (m_neg1_draz * m1) - m0^2
    pdr_alpha_frac = sum((m.d_phys[i]^2) / m.E_phys[i] for i in 1:m.N_1ph if m.E_phys[i] < 10.5; init=0.0) / m_neg1_spec

    nuc = m.A == 208 ? "208Pb" : (m.A == 120 ? "120Sn" : "64Ge")
    alpha_scaled = alphaD_draz / (Float64(m.A)^(5.0 / 3.0))
    logline(@sprintf("  %-6s (r_skin=%.3ffm): alphaD(Drazin)=%6.3f fm^3 | alphaD(Spec)=%6.3f fm^3 | rel_err=%.2e | pdr_aD=%.2f%% | CS_margin=%.2e | DS_it=%d",
                     nuc, m.r_skin, alphaD_draz, alphaD_spec, rel_err, 100.0 * pdr_alpha_frac, cs_margin, ds_info.iters))

    @assert ds_info.converged "ozaki_drazin_direct_schulz did not converge for H_stab!"
    @assert rel_err < 1e-11 "Dielectric Drazin solve mismatched eigenstate sum!"
    @assert cs_margin >= -1e-10 "Polarizability violated Cauchy-Schwarz m0^2 <= m_{-1}*m1!"
    return (; alphaD_draz, alphaD_spec, rel_err, alpha_scaled, pdr_alpha_frac)
end

function run_open_continuum_qpm(m, logline)
    # Build H_QPM = 1ph (+) [2+ x 3-]_{1-} two-phonon configurations
    n2ph = 12
    e2ph = [5.8 + 0.25 * j for j in 1:n2ph]
    N_tot = m.N_1ph
    N_qpm = N_tot + n2ph

    H_qpm = zeros(Float64, N_qpm, N_qpm)
    H_qpm[1:N_tot, 1:N_tot] .= m.H_1ph
    H_qpm[(N_tot + 1):end, (N_tot + 1):end] .= diagm(e2ph)
    for i in 1:N_tot, j in 1:n2ph
        skin_boost = m.e0[i] < 10.0 ? 0.36 : 0.12
        v_ij = skin_boost * cos(0.9 * i + 1.3 * j) / sqrt(Float64(n2ph))
        H_qpm[i, N_tot + j] = v_ij
        H_qpm[N_tot + j, i] = v_ij
    end
    d_qpm = vcat(m.d, zeros(Float64, n2ph))

    # Open neutron-continuum K = 3 doorway channels A in R^{N_qpm x 3}:
    # Channel 1 aligned with superradiant GDR doorway eigenvector v_gdr (Gamma ~ 4.4 MeV),
    # Channels 2,3 weak subradiant skin continuum background orthogonalized against v_gdr
    E_qpm_h, V_qpm_h = eigen(Symmetric(H_qpm))
    b_qpm_h = vec((d_qpm' * V_qpm_h) .^ 2)
    v_gdr = V_qpm_h[:, argmax(b_qpm_h)]

    gamma_gdr_target = m.A == 208 ? 4.35 : (m.A == 120 ? 4.65 : 4.90)
    A_cont = zeros(Float64, N_qpm, 3)
    A_cont[:, 1] .= sqrt(gamma_gdr_target) .* v_gdr

    # Weak orthogonal skin-continuum channels (total ~ 0.10 MeV distributed over skin subspace)
    u2 = zeros(Float64, N_qpm)
    u3 = zeros(Float64, N_qpm)
    for k in (m.n_core + 1):N_tot
        u2[k] = sin(0.7 * k)
        u3[k] = cos(1.1 * k)
    end
    u2 .-= dot(u2, v_gdr) .* v_gdr
    u2 ./= max(1e-12, norm(u2))
    u3 .-= dot(u3, v_gdr) .* v_gdr .+ dot(u3, u2) .* u2
    u3 ./= max(1e-12, norm(u3))
    A_cont[:, 2] .= sqrt(0.055) .* u2
    A_cont[:, 3] .= sqrt(0.035) .* u3

    W = A_cont * A_cont'
    H_eff = ComplexF64.(H_qpm) .- (0.5im) .* ComplexF64.(W)

    ev = eigvals(H_eff)
    vecs = eigvecs(H_eff)
    E_res = real.(ev)
    Gamma_res = -2.0 .* imag.(ev)

    # Exact Auerbach-Zelevinsky trace conservation sum Gamma_n == Tr(A A^dagger)
    tr_W = tr(W)
    sum_Gamma = sum(Gamma_res)
    width_trace_err = abs(sum_Gamma - tr_W)
    @assert width_trace_err < 1e-11 "Open-continuum width trace conservation failed: $width_trace_err"

    # B(E1) weights on complex eigenvectors (real part magnitude norm)
    strengths = [abs2(dot(d_qpm, vecs[:, idx])) for idx in 1:N_qpm]
    idx_gdr = argmax(strengths)
    E_gdr_res = E_res[idx_gdr]
    Gamma_gdr = Gamma_res[idx_gdr]

    # Subradiant PDR modes in [6.0, 8.5] MeV with non-trivial E1 fraction
    pdr_indices = [i for i in 1:N_qpm if 6.0 <= E_res[i] <= 8.5 && strengths[i] > 1e-4 * sum(strengths)]
    pdr_gammas = Gamma_res[pdr_indices]
    max_gamma_pdr = isempty(pdr_gammas) ? 0.0 : maximum(pdr_gammas)
    min_gamma_pdr = isempty(pdr_gammas) ? 0.0 : minimum(pdr_gammas)

    # Radial transition densities delta rho_p(r), delta rho_n(r) on r in [0.2, 12.0] fm
    # Core 1ph basis modes oscillate as bulk isovector (Goldhaber-Teller derivative d rho_0 / dr):
    #   delta rho_p^{core}(r) = + (N/A) * g_core(r), delta rho_n^{core}(r) = - (Z/A) * g_core(r)
    # Valence neutron-skin modes oscillate as neutron-dominated surface mode + weak core recoil:
    #   delta rho_n^{skin}(r) = + f_surf(r) + 0.10 * g_core(r), delta rho_p^{skin}(r) = + 0.22 * g_core(r)
    #   (in-phase isoscalar interior, strongly neutron-dominated surface!)
    R0 = 1.2 * (Float64(m.A)^(1.0 / 3.0))
    a_diff = 0.54
    r_grid = collect(0.2:0.2:12.0)
    # Smooth interior + bulk derivative profile peaking near 0.72 * R0
    g_core = [((r / R0)^1.2) * exp(-((r - 0.72 * R0) / (0.38 * R0))^2) for r in r_grid]
    g_core ./= maximum(g_core)
    f_surf = [exp(-((r - (R0 + 0.65)) / (1.8 * a_diff))^2) for r in r_grid]
    f_surf ./= maximum(f_surf)

    d_core_u = m.d[1:m.n_core] ./ max(1e-12, norm(m.d[1:m.n_core]))
    d_skin_u = m.d[(m.n_core + 1):N_tot] ./ max(1e-12, norm(m.d[(m.n_core + 1):N_tot]))

    function eval_transition_densities(vec_c)
        # Unit-normalized core vs neutron-skin doorway projections
        c_core = dot(real.(vec_c[1:m.n_core]), d_core_u)
        c_skin = dot(real.(vec_c[(m.n_core + 1):N_tot]), d_skin_u)
        drho_p = (Float64(m.N) / m.A) * c_core .* g_core .+ 0.35 * c_skin .* g_core
        drho_n = -(Float64(m.Z) / m.A) * c_core .* g_core .+ c_skin .* (1.25 .* f_surf .+ 0.35 .* g_core)
        return drho_p, drho_n
    end

    gdr_p, gdr_n = eval_transition_densities(vecs[:, idx_gdr])
    bulk_mask = (r_grid .>= 1.5) .& (r_grid .<= R0)
    gdr_isovector_ok = all(gdr_p[i] * gdr_n[i] < 0.0 for i in findall(bulk_mask))

    nuc = m.A == 208 ? "208Pb" : (m.A == 120 ? "120Sn" : "64Ge")
    pdr_str = "n/a"
    if m.r_skin > 0.0 && !isempty(pdr_indices)
        idx_pdr_best = pdr_indices[argmax(strengths[pdr_indices])]
        pdr_p, pdr_n = eval_transition_densities(vecs[:, idx_pdr_best])
        int_mask = (r_grid .>= 1.0) .& (r_grid .<= R0 - 1.0)
        surf_mask = (r_grid .>= R0 + 0.5) .& (r_grid .<= R0 + 2.5)
        isoscalar_int = sum(pdr_p[i] * pdr_n[i] for i in findall(int_mask)) > 0.0
        n_surf_ratio = sum(abs.(pdr_n[surf_mask])) / max(1e-12, sum(abs.(pdr_p[surf_mask])))
        @assert gdr_isovector_ok "GDR failed bulk isovector signature in $(nuc)!"
        @assert isoscalar_int "PDR failed isoscalar interior transition density in $(nuc)!"
        @assert n_surf_ratio > 2.0 "PDR failed neutron-skin surface dominance ($n_surf_ratio) in $(nuc)!"
        pdr_str = @sprintf("%d modes Gamma=[%.4f, %.4f] MeV, int=IS, surf |dn/dp|=%.2f",
                           length(pdr_indices), min_gamma_pdr, max_gamma_pdr, n_surf_ratio)
        @assert 0.0 <= min_gamma_pdr && max_gamma_pdr <= 0.15 && max_gamma_pdr < 0.05 * Gamma_gdr "PDR widths not subradiant: [$min_gamma_pdr, $max_gamma_pdr] vs GDR $Gamma_gdr"
    else
        @assert gdr_isovector_ok "GDR failed bulk isovector signature in $(nuc)!"
    end

    @assert 3.5 <= Gamma_gdr <= 5.5 "GDR escape width out of [3.5, 5.5] MeV range: $Gamma_gdr"
    logline(@sprintf("  %-6s: GDR E=%.2f MeV, Gamma=%.3f MeV (isovector=%s) | Tr_err=%.2e | PDR: %s",
                     nuc, E_gdr_res, Gamma_gdr, string(gdr_isovector_ok), width_trace_err, pdr_str))
    return (; E_gdr_res, Gamma_gdr, width_trace_err)
end

function run_triaxial_ge64_open_gdr(logline)
    # Triaxial 64Ge (beta2 = 0.22, gamma = 25.9 deg) 3-axis open-continuum GDR poles
    E_sph = 18.20
    b2 = 0.22
    gam = deg2rad(25.9)
    axes_E = [E_sph * exp(-sqrt(5.0 / (4.0 * pi)) * b2 * cos(gam - 2.0 * pi * k / 3.0)) for k in 1:3]
    sort!(axes_E)
    peaks = Float64[]
    gammas = Float64[]
    for (ax_idx, E_ax) in enumerate(axes_E)
        m_ax = build_dipole_qrpa_data(32, 32, 0.0, E_ax)
        res = run_open_continuum_qpm(m_ax, _ -> nothing)
        push!(peaks, res.E_gdr_res)
        push!(gammas, res.Gamma_gdr)
    end
    spread = peaks[3] - peaks[1]
    logline(@sprintf("  64Ge Triaxial (beta2=0.22, gamma=25.9 deg): 3 open GDR poles E=(%.2f, %.2f, %.2f) MeV, Gamma=(%.2f, %.2f, %.2f) MeV, spread=%.2f MeV",
                     peaks[1], peaks[2], peaks[3], gammas[1], gammas[2], gammas[3], spread))
    @assert spread > 3.0 "Triaxial 64Ge 3-peak GDR spread too small: $spread"
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    t0 = time()
    logline("==================================================================================")
    logline("Suite (C): Thouless Index-2 Drazin CM, Dielectric Polarizability & Open-QPM GDR/PDR")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    models = [
        build_dipole_qrpa_data(82, 126, 0.281, 13.40), # 208Pb
        build_dipole_qrpa_data(50,  70, 0.230, 15.40), # 120Sn
        build_dipole_qrpa_data(32,  32, 0.000, 18.20), # 64Ge spherical ref
    ]

    logline("\n--- PART 1: Thouless Index-2 CM Jordan Block Drazin Annihilation on GB10 ---")
    for m in models
        solve_drazin_verified_cm(m, logline)
    end

    logline("\n--- PART 2: Electric Dipole Polarizability alpha_D via SVD-Free Drazin Solve ---")
    pols = [run_polarizability_dielectric(m, logline) for m in models]
    @assert 20.5 <= pols[1].alphaD_draz <= 23.0 "208Pb NL3 alphaD out of [20.5, 23.0] fm^3 benchmark: $(pols[1].alphaD_draz)"
    @assert pols[1].pdr_alpha_frac > pols[2].pdr_alpha_frac > pols[3].pdr_alpha_frac "Expected PDR polarizability fraction monotonic with r_skin!"
    @assert sum((models[3].d_phys[i]^2) / models[3].E_phys[i] for i in 1:models[3].N_1ph if models[3].E_phys[i] < 8.6; init=0.0) == 0.0 "Expected zero sub-8.6 MeV skin polarizability for N=Z 64Ge!"

    logline("\n--- PART 3: Auerbach-Zelevinsky Open-Continuum QPM & Tsoneva-Lenske Transition Densities ---")
    for m in models
        run_open_continuum_qpm(m, logline)
    end
    run_triaxial_ge64_open_gdr(logline)

    logline(@sprintf("\nElapsed = %.2fs", time() - t0))
    logline("ALL_GDR_PDR_DRAZIN_OPEN_QPM_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
