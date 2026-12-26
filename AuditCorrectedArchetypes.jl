# SPDX-License-Identifier: Apache-2.0
#=
AuditCorrectedArchetypes.jl

Self-contained, deterministic, stdlib-only Julia verification module for the
audited and corrected mathematical archetypes corresponding to the Lean 4 modules:
  - InfoGeometry.Volume.SurprisalKillingAndTwoSheetDyonAudit   (Area 1)
  - InfoGeometry.Canonical.YangMillsAsymptoticGapAudit          (Area 2)
  - InfoGeometry.SuperGrassmannian.DrissiSaidiFactorizationAndOrticAudit (Area 3)

Zero CUDA, zero external packages, zero .snt data file dependencies.
=#

module AuditCorrectedArchetypes

using LinearAlgebra
using Printf
using Statistics

export verify_surprisal_killing_obstructions,
       verify_dsz_and_two_sheet_capacitor,
       dsz_bracket,
       witten_shift,
       stereo_s2,
       b0_ym_nf,
       b1_ym_nf,
       beta_2loop_ym,
       ym_coupling_sq,
       mellin_scale_mat,
       verify_ym_banks_zaks_and_landau,
       verify_colimit_gap_obstructions,
       hb_rect,
       hf_rect,
       ortic_ham,
       integer_partition_count,
       verify_rectangular_polar_and_sylvester,
       verify_osp_mn_partitions_and_stabilizer,
       verify_ortic_central_vs_noncentral,
       run_all_checks

# ==============================================================================
# Area 1: Surprisal / Operatorial Killing / KMS & DSZ / Two-Sheet Capacitor
# ==============================================================================

"""
    _ad(K, X)

Adjoint derivation `ad_K(X) = K * X - X * K` on square matrices.
"""
_ad(K::AbstractMatrix, X::AbstractMatrix) = K * X - X * K

"""
    _is_operatorial_killing_residuals(K, rho)

Checks the `IsOperatorialKillingField ω_ρ B_1 (ad_K)` conditions on `M_n(ℝ)`
over a complete matrix unit basis `{E_{ij}}`:
  - `state_res`:  max |ω_ρ(ad_K(E_a))| with `ω_ρ(X) = tr(ρ * X)`
  - `metric_res`: max |B_1(ad_K(E_a), E_b) + B_1(E_a, ad_K(E_b))| with `B_1(X, Y) = tr(X' * Y)`
"""
function _is_operatorial_killing_residuals(K::Matrix{Float64}, rho::Matrix{Float64})
    n = size(K, 1)
    basis = Matrix{Float64}[]
    for i in 1:n, j in 1:n
        E = zeros(Float64, n, n)
        E[i, j] = 1.0
        push!(basis, E)
    end
    state_res = 0.0
    metric_res = 0.0
    for X in basis
        adX = _ad(K, X)
        state_res = max(state_res, abs(tr(rho * adX)))
        for Y in basis
            adY = _ad(K, Y)
            b_skew = tr(adX' * Y) + tr(X' * adY)
            metric_res = max(metric_res, abs(b_skew))
        end
    end
    return (state_res=state_res, metric_res=metric_res, max_res=max(state_res, metric_res))
end

"""
    verify_surprisal_killing_obstructions()

Audits Area 1 claims on `K = -ln ρ` as a Killing field generating KMS flow:
  1. Nilpotent shear `N = [0 1; 0 0]` satisfies `[N, N] = 0`, yet `N' + N ≠ 0`,
     `N' + N` is non-central, and `ad_N` is not `B_1`-skew.
  2. Scalar `K = c * I` has `ad_K = 0` (trivially `IsOperatorialKillingField`),
     yet `K' + K = 2c I ≠ 0`.
  3. Singular rank-1 density `ρ₀ = diag(1, 0)` has `det(ρ₀) = 0`, a non-faithful
     nonzero direction `A`, and cannot equal `exp(-K)` for any real `K`.
  4. Positive faithful diagonal density `ρ = diag(p)` with `K = -log(ρ)` and
     `D(t) = diag(exp(t * K_ii))` (`ρ = D(-1)`) satisfies exact finite KMS
     trace cyclicity `Tr(ρ A D(t) B D(-t)) = Tr(ρ D(t+1) B D(-(t+1)) A)`.
  5. Exact iff characterization on `M₂(ℝ)`:
     `IsOperatorialKillingField ω_ρ B_1 (ad_K) ↔ [K, ρ] = 0 ∧ (K' + K is central)`.
"""
function verify_surprisal_killing_obstructions()
    I2 = Matrix{Float64}(I, 2, 2)
    H_diag = [1.0 0.0; 0.0 -1.0]
    rho_ref = [0.7 0.0; 0.0 0.3]

    # 1. Nilpotent shear counterexample
    N = [0.0 1.0; 0.0 0.0]
    nilpotent_lie_self_err = norm(N * N - N * N)
    shear_sym_norm = norm(N' + N)
    shear_sym_noncentral_norm = norm((N' + N) * H_diag - H_diag * (N' + N))
    shear_killing = _is_operatorial_killing_residuals(N, rho_ref)

    # 2. Scalar c * I counterexample
    c_scalar = 1.5
    K_scalar = c_scalar * I2
    scalar_ad_norm = norm(_ad(K_scalar, H_diag))
    scalar_killing_res = _is_operatorial_killing_residuals(K_scalar, rho_ref).max_res
    scalar_sym_norm = norm(K_scalar' + K_scalar)

    # 3. Singular density counterexample
    rho0 = [1.0 0.0; 0.0 0.0]
    singular_det = det(rho0)
    A_nonfaith = [0.0 0.0; 0.0 1.0]
    singular_A_norm = norm(A_nonfaith)
    singular_nonfaithful_tr = abs(tr(rho0 * (A_nonfaith' * A_nonfaith)))
    # Any real matrix exponential has strictly positive determinant exp(-tr(K)) > 0
    K_probe = [0.4 -0.3; 0.2 0.9]
    exp_probe_det = det(exp(-K_probe))
    exp_vs_tr_det_err = abs(exp_probe_det - exp(-tr(K_probe)))

    # 4. Positive faithful diagonal density & exact KMS trace cyclicity
    p = [0.65, 0.25, 0.10]
    rho_pos = Diagonal(p)
    K_mod = Diagonal(-log.(p))
    D_flow(t::Real) = Diagonal(exp.(t .* diag(K_mod)))

    rho_eq_D_neg1_err = norm(Matrix(rho_pos) - Matrix(D_flow(-1.0)))

    A_kms = [0.4 -1.1 0.3; 0.7 0.2 -0.5; -0.8 0.6 0.9]
    B_kms = [-0.3 0.5 1.2; 0.9 -0.4 0.1; 0.2 -0.7 0.8]
    kms_max_err = 0.0
    for t_val in (-0.45, 0.0, 0.37, 1.25)
        lhs = tr(rho_pos * A_kms * (D_flow(t_val) * B_kms * D_flow(-t_val)))
        rhs = tr(rho_pos * (D_flow(t_val + 1.0) * B_kms * D_flow(-(t_val + 1.0))) * A_kms)
        kms_max_err = max(kms_max_err, abs(lhs - rhs))
    end

    # 5. Exact iff characterization on M₂(ℝ):
    # (a) Positive case: ρ_iso = 0.5 * I2, K_cent = 0.5 * I2 + 0.8 * [0 1; -1 0]
    #     [K_cent, ρ_iso] = 0 and K_cent' + K_cent = 1.0 * I2 (central, trace != 0)
    rho_iso = 0.5 * I2
    K_cent = [0.5 0.8; -0.8 0.5]
    comm_cent_err = norm(_ad(K_cent, rho_iso))
    cent_part = K_cent' + K_cent
    cent_proj_err = norm(cent_part - (tr(cent_part) / 2.0) * I2)
    killing_cent_res = _is_operatorial_killing_residuals(K_cent, rho_iso).max_res

    # (b) Traceless skew-symmetric case: K' + K = 0 and [K, ρ] = 0
    K_skew = [0.0 0.8; -0.8 0.0]
    killing_skew_res = _is_operatorial_killing_residuals(K_skew, rho_iso).max_res
    skew_sym_err = norm(K_skew' + K_skew)

    # (c) Commuting with ρ_ref yet non-central K' + K fails B_1-skewness
    K_diag_noncent = [1.0 0.0; 0.0 2.0]
    diag_comm_rho_err = norm(_ad(K_diag_noncent, rho_ref))
    diag_noncent_killing = _is_operatorial_killing_residuals(K_diag_noncent, rho_ref)

    return (
        nilpotent_lie_self_err=nilpotent_lie_self_err,
        shear_sym_norm=shear_sym_norm,
        shear_sym_noncentral_norm=shear_sym_noncentral_norm,
        shear_killing_metric_violation=shear_killing.metric_res,
        scalar_ad_norm=scalar_ad_norm,
        scalar_killing_res=scalar_killing_res,
        scalar_sym_norm=scalar_sym_norm,
        singular_det=singular_det,
        singular_A_norm=singular_A_norm,
        singular_nonfaithful_tr=singular_nonfaithful_tr,
        exp_probe_det=exp_probe_det,
        exp_vs_tr_det_err=exp_vs_tr_det_err,
        rho_eq_D_neg1_err=rho_eq_D_neg1_err,
        kms_max_err=kms_max_err,
        comm_cent_err=comm_cent_err,
        cent_proj_err=cent_proj_err,
        killing_cent_res=killing_cent_res,
        killing_skew_res=killing_skew_res,
        skew_sym_err=skew_sym_err,
        diag_comm_rho_err=diag_comm_rho_err,
        diag_noncent_state_res=diag_noncent_killing.state_res,
        diag_noncent_metric_violation=diag_noncent_killing.metric_res,
    )
end

"""
    dsz_bracket(d1, d2) -> Float64

Dirac-Schwinger-Zwanziger symplectic pairing `q₁ g₂ - g₁ q₂` for dyons `(q, g)`.
"""
dsz_bracket(d1::Tuple{Real,Real}, d2::Tuple{Real,Real})::Float64 =
    Float64(d1[1]) * Float64(d2[2]) - Float64(d1[2]) * Float64(d2[1])

"""
    witten_shift(d, theta_c) -> Tuple{Float64, Float64}

Witten θ-effect shift `(q, g) ↦ (q + θ_c * g, g)`.
"""
witten_shift(d::Tuple{Real,Real}, theta_c::Real)::Tuple{Float64,Float64} =
    (Float64(d[1]) + Float64(theta_c) * Float64(d[2]), Float64(d[2]))

"""
    stereo_s2(z::Complex) -> NTuple{3, Float64}

Stereographic map `ℂ → S² ⊂ ℝ³`, `(2 Re(z), 2 Im(z), |z|² - 1) / (|z|² + 1)`,
satisfying antipodal inversion `stereo_s2(-1 / conj(z)) == -stereo_s2(z)`.
"""
function stereo_s2(z::Complex)::NTuple{3,Float64}
    zc = ComplexF64(z)
    r2 = abs2(zc)
    denom = r2 + 1.0
    return (2.0 * real(zc) / denom, 2.0 * imag(zc) / denom, (r2 - 1.0) / denom)
end

"""
    verify_dsz_and_two_sheet_capacitor()

Audits Area 1 DSZ quantization and two-sheet capacitor charge neutrality:
  1. Fractional DSZ pairing `1/2` gives `exp(2πi * 1/2) = -1 ≠ 1` (holonomy obstruction).
  2. Integer DSZ pairing gives `exp(2πi * n) = +1` and exact Witten θ-shift invariance.
  3. Unbalanced single monopole `∑ m_k ≠ 0` gives nonzero net residue obstruction on `ℂP¹`.
  4. Balanced twin-sheet punctures `(z_k, -1/conj(z_k))` with `(+m_k, -m_k)` satisfy
     antipodal `stereoS2` inversion, zero net `ℂP¹` residue (both total charge and
     contour-integral residue sum), exact sheet-swap antisymmetry, and positive
     two-sheet Gibbs/KL entropy deficit.
"""
function verify_dsz_and_two_sheet_capacitor()
    # 1. Fractional DSZ pairing obstruction
    d_elec = (1.0, 0.0)
    d_half_mono = (0.0, 0.5)
    omega_frac = dsz_bracket(d_elec, d_half_mono)
    holonomy_frac = exp(2.0 * pi * im * omega_frac)
    frac_holonomy_plus1_err = abs(holonomy_frac + 1.0)
    frac_holonomy_dist_from_1 = abs(holonomy_frac - 1.0)

    # 2. Integer DSZ pairing & Witten shift invariance
    d1 = (2.0, 1.0)
    d2 = (1.0, 3.0)
    omega_int = dsz_bracket(d1, d2)
    holonomy_int_err = abs(exp(2.0 * pi * im * omega_int) - 1.0)

    witten_max_err = 0.0
    for theta_c in (-1.25, 0.73, 3.0)
        omega_shifted = dsz_bracket(witten_shift(d1, theta_c), witten_shift(d2, theta_c))
        witten_max_err = max(witten_max_err, abs(omega_shifted - omega_int))
    end

    # 3. Unbalanced monopole obstruction vs balanced twin-sheet CP¹ punctures
    z_plus = ComplexF64[0.6 + 0.4im, -0.5 + 0.8im, 1.2 - 0.3im]
    q_plus = Float64[1.0, 2.0, 1.5]
    unbalanced_net_charge = abs(sum(q_plus))

    z_minus = [-1.0 / conj(z) for z in z_plus]
    q_minus = -copy(q_plus)

    antipodal_err = 0.0
    for k in eachindex(z_plus)
        p_plus = stereo_s2(z_plus[k])
        p_minus = stereo_s2(z_minus[k])
        antipodal_err = max(antipodal_err, norm(collect(p_plus) .+ collect(p_minus)))
    end

    net_charge_err = abs(sum(q_plus) + sum(q_minus))

    # Logarithmic 1-form ω(z) = ∑ q_plus[k]/(z - z_plus[k]) + ∑ q_minus[k]/(z - z_minus[k])
    # Total residue on a large circle enclosing all finite poles equals -Res_∞(ω) = ∑(q_plus + q_minus) = 0
    all_poles = vcat(z_plus, z_minus)
    R_big = 2.0 * maximum(abs, all_poles) + 1.0
    n_quad = 256
    contour_sum = 0.0 + 0.0im
    dth = 2.0 * pi / n_quad
    for j in 0:(n_quad - 1)
        th = j * dth
        z = R_big * exp(im * th)
        dz = im * R_big * exp(im * th) * dth
        omega_z = sum(q_plus[k] / (z - z_plus[k]) + q_minus[k] / (z - z_minus[k]) for k in eachindex(z_plus))
        contour_sum += omega_z * dz
    end
    cp1_residue_err = abs(contour_sum / (2.0 * pi * im))

    # Sheet-swap antisymmetry C(q+, q-) = ∑ q+ - ∑ q-
    cap_asym(qp, qm) = sum(qp) - sum(qm)
    sheet_antisym_err = abs(cap_asym(q_minus, q_plus) + cap_asym(q_plus, q_minus))

    # Positive two-sheet KL entropy deficit (Gibbs inequality)
    p_dist = Float64[0.50, 0.30, 0.20]
    q_dist = Float64[0.25, 0.45, 0.30]
    kl_deficit = sum(p_dist[i] * log(p_dist[i] / q_dist[i]) for i in eachindex(p_dist))
    kl_self_err = abs(sum(p_dist[i] * log(p_dist[i] / p_dist[i]) for i in eachindex(p_dist)))

    return (
        omega_frac=omega_frac,
        frac_holonomy_plus1_err=frac_holonomy_plus1_err,
        frac_holonomy_dist_from_1=frac_holonomy_dist_from_1,
        omega_int=omega_int,
        holonomy_int_err=holonomy_int_err,
        witten_max_err=witten_max_err,
        unbalanced_net_charge=unbalanced_net_charge,
        antipodal_err=antipodal_err,
        net_charge_err=net_charge_err,
        cp1_residue_err=cp1_residue_err,
        sheet_antisym_err=sheet_antisym_err,
        kl_deficit=kl_deficit,
        kl_self_err=kl_self_err,
    )
end

# ==============================================================================
# Area 2: Yang-Mills 2-Loop Banks-Zaks, Balaban Collapse, & Mellin SL(2, ℝ)
# ==============================================================================

"""
    b0_ym_nf(Nc::Real, Nf::Real) -> Float64

1-loop Caswell-Jones `SU(N_c)` beta-function coefficient with `N_f` Dirac fermions:
`(11 N_c - 2 N_f) / (3 (4π)²)`.
"""
b0_ym_nf(Nc::Real, Nf::Real)::Float64 =
    (11.0 * Float64(Nc) - 2.0 * Float64(Nf)) / (3.0 * (4.0 * pi)^2)

"""
    b1_ym_nf(Nc::Real, Nf::Real) -> Float64

2-loop Caswell-Jones `SU(N_c)` beta-function coefficient with `N_f` Dirac fermions:
`(34 N_c³ - (10 N_c² + 3 (N_c² - 1)) N_f) / (3 N_c (4π)⁴)`.
"""
function b1_ym_nf(Nc::Real, Nf::Real)::Float64
    nc = Float64(Nc)
    nf = Float64(Nf)
    return (34.0 * nc^3 - (10.0 * nc^2 + 3.0 * (nc^2 - 1.0)) * nf) / (3.0 * nc * (4.0 * pi)^4)
end

"""
    beta_2loop_ym(gSq::Real, b0::Real, b1::Real) -> Float64

2-loop RG beta function `dg²/dt = -2 b₀ (g²)² - 2 b₁ (g²)³`.
"""
function beta_2loop_ym(gSq::Real, b0::Real, b1::Real)::Float64
    g = Float64(gSq)
    return -2.0 * Float64(b0) * g^2 - 2.0 * Float64(b1) * g^3
end

"""
    ym_coupling_sq(g0Sq::Real, b0::Real, t::Real) -> Float64

1-loop running coupling `g²(t) = g₀² / (1 + 2 b₀ g₀² t)`.
"""
function ym_coupling_sq(g0Sq::Real, b0::Real, t::Real)::Float64
    g0 = Float64(g0Sq)
    return g0 / (1.0 + 2.0 * Float64(b0) * g0 * Float64(t))
end

"""
    mellin_scale_mat(u::Real) -> Matrix{Float64}

2×2 `SL(2, ℝ)` Mellin hyperbolic scaling matrix `diag(u, u⁻¹)`.
"""
function mellin_scale_mat(u::Real)::Matrix{Float64}
    uf = Float64(u)
    uf != 0.0 || throw(ArgumentError("Mellin scale parameter u must be nonzero"))
    return [uf 0.0; 0.0 (1.0 / uf)]
end

"""
    verify_ym_banks_zaks_and_landau()

Audits Area 2 Yang-Mills 1-loop/2-loop asymptotic freedom claims:
  1. `SU(3), N_f = 17` loses asymptotic freedom (`b₀ < 0`).
  2. `SU(3), N_f = 12` lies in the Banks-Zaks window (`b₀ > 0, b₁ < 0`),
     with IR fixed point `g_*² = -b₀/b₁ > 0` where `β₂(g_*²) = 0`,
     `β₂(g²) < 0` for `0 < g² < g_*²`, and `β₂(g²) > 0` for `g² > g_*²`.
  3. Exact positivity equivalences `b₀ > 0 ↔ 2 N_f < 11 N_c` and
     `b₁ ≥ 0 ↔ N_f (13 N_c² - 3) ≤ 34 N_c³` across `(N_c, N_f)`.
  4. IR Landau pole denominator vanishing at `t_pole = -1 / (2 b₀ g₀²)`.
"""
function verify_ym_banks_zaks_and_landau()
    b0_su3_nf17 = b0_ym_nf(3, 17)
    b0_su3_nf12 = b0_ym_nf(3, 12)
    b1_su3_nf12 = b1_ym_nf(3, 12)

    g_star_sq = -b0_su3_nf12 / b1_su3_nf12
    beta_at_star_err = abs(beta_2loop_ym(g_star_sq, b0_su3_nf12, b1_su3_nf12))
    beta_below_star = beta_2loop_ym(0.5 * g_star_sq, b0_su3_nf12, b1_su3_nf12)
    beta_above_star = beta_2loop_ym(1.5 * g_star_sq, b0_su3_nf12, b1_su3_nf12)

    domain_match = true
    for nc in 2:5, nf in 0:30
        b0_ok = (b0_ym_nf(nc, nf) > 0.0) == (2 * nf < 11 * nc)
        b1_ok = (b1_ym_nf(nc, nf) >= -1e-15) == (nf * (13 * nc^2 - 3) <= 34 * nc^3)
        domain_match = domain_match && b0_ok && b1_ok
    end

    g0_sq = 0.5
    t_pole = -1.0 / (2.0 * b0_su3_nf12 * g0_sq)
    landau_denom_err = abs(1.0 + 2.0 * b0_su3_nf12 * g0_sq * t_pole)
    g_near_pole = ym_coupling_sq(g0_sq, b0_su3_nf12, t_pole + 1e-6)

    return (
        b0_su3_nf17=b0_su3_nf17,
        b0_su3_nf12=b0_su3_nf12,
        b1_su3_nf12=b1_su3_nf12,
        g_star_sq=g_star_sq,
        beta_at_star_err=beta_at_star_err,
        beta_below_star=beta_below_star,
        beta_above_star=beta_above_star,
        domain_match=domain_match,
        landau_denom_err=landau_denom_err,
        g_near_pole=g_near_pole,
    )
end

"""
    verify_colimit_gap_obstructions()

Audits Area 2 mass-gap / Balaban RG / Mellin scaling claims:
  1. Geometric collapse `c_k = 1/2`, `Δ_n = (1/2)^n`: every finite stage is
     strictly positive (`Δ_n > 0`), yet `Δ_n → 0` in the colimit.
  2. Subspace-only isometric Rayleigh transport `ι`: `Op₂ = diag(1, 0)` matches
     `Op₁ = [1]` on `range(ι)` with gap `Δ = 1`, yet has a zero mode in `(range ι)⊥`;
     whereas full-space orthogonal decomposition `diag(1, 0.7)` preserves `min(1, 0.7)`.
  3. Non-perturbative dimensional transmutation `g^{-2p} exp(-1/(2 b₀ g²)) → 0`
     beyond all polynomial orders as `g² → 0⁺`.
  4. Uniform colimit gap lower bound when `c_k ≥ 1`.
  5. `SL(2, ℝ)` Mellin group `det(D(u)) = 1`, `D(u) D(v) = D(u v)`, and `[D(u), S] ≠ 0`.
"""
function verify_colimit_gap_obstructions()
    # 1. Balaban geometric collapse c_k = 1/2
    deltas_collapse = [0.5^n for n in 0:60]
    collapse_all_pos = all(>(0.0), deltas_collapse)
    collapse_final = deltas_collapse[end]

    # 2. Subspace-only isometric Rayleigh transport vs full-space decomposition
    iota = reshape([1.0, 0.0], 2, 1)
    iota_iso_err = norm(iota' * iota - Matrix{Float64}(I, 1, 1))
    Op1 = reshape([1.0], 1, 1)
    Op2_zero_perp = [1.0 0.0; 0.0 0.0]
    e1 = iota * [1.0]
    e2 = [0.0, 1.0]
    rayleigh_range_err = abs(dot(e1, Op2_zero_perp * e1) - dot([1.0], Op1 * [1.0]))
    perp_ortho_err = abs(dot(e1, e2))
    perp_zero_mode_rq = dot(e2, Op2_zero_perp * e2)

    Op2_full_gapped = [1.0 0.0; 0.0 0.7]
    fullspace_min_rq = Inf
    for k in 0:71
        th = 2.0 * pi * k / 72.0
        v = [cos(th), sin(th)]
        fullspace_min_rq = min(fullspace_min_rq, dot(v, Op2_full_gapped * v))
    end

    # 3. Super-polynomial decay g^{-2p} exp(-c / g²) -> 0 as g² -> 0⁺
    c_trans = 1.0 / (2.0 * b0_ym_nf(3, 0))
    max_trans_at_small_g = 0.0
    for p in 1:5
        vals = [g^(-p) * exp(-c_trans / g) for g in (0.1, 0.02, 0.005, 0.001)]
        @assert issorted(reverse(vals))
        max_trans_at_small_g = max(max_trans_at_small_g, vals[end])
    end

    # 4. Uniform colimit gap lower bound when c_k >= 1
    delta0 = 0.5
    delta_cur = delta0
    min_uniform_delta = delta0
    for k in 0:99
        c_k = 1.0 + 0.02 / (k + 1)^2
        @assert c_k >= 1.0
        delta_cur = c_k * delta_cur
        min_uniform_delta = min(min_uniform_delta, delta_cur)
    end

    # 5. SL(2, ℝ) Mellin scaling matrix group
    u = 2.25
    v = 0.4
    Du = mellin_scale_mat(u)
    Dv = mellin_scale_mat(v)
    Duv = mellin_scale_mat(u * v)
    mellin_det_err = max(abs(det(Du) - 1.0), abs(det(Dv) - 1.0), abs(det(Duv) - 1.0))
    mellin_mul_err = norm(Du * Dv - Duv)
    shear = [1.0 1.0; 0.0 1.0]
    mellin_shear_comm_norm = norm(Du * shear - shear * Du)

    return (
        collapse_all_pos=collapse_all_pos,
        collapse_final=collapse_final,
        iota_iso_err=iota_iso_err,
        rayleigh_range_err=rayleigh_range_err,
        perp_ortho_err=perp_ortho_err,
        perp_zero_mode_rq=perp_zero_mode_rq,
        fullspace_min_rq=fullspace_min_rq,
        max_trans_at_small_g=max_trans_at_small_g,
        delta0=delta0,
        min_uniform_delta=min_uniform_delta,
        mellin_det_err=mellin_det_err,
        mellin_mul_err=mellin_mul_err,
        mellin_shear_comm_norm=mellin_shear_comm_norm,
    )
end

# ==============================================================================
# Area 3: Drissi-Saidi Rectangular Polar/Sylvester, P(M)*P(N), & ORTIC vs SUSY
# ==============================================================================

"""
    hb_rect(q::AbstractMatrix) -> Matrix

Rectangular bosonic Hamiltonian factor `h_b = qᴴ q` (`M × M` for `q ∈ ℂ^{K × M}`).
"""
hb_rect(q::AbstractMatrix) = Matrix(q') * Matrix(q)

"""
    hf_rect(q::AbstractMatrix, Z::AbstractMatrix) -> Matrix

Rectangular fermionic Hamiltonian factor `h_f = q Z qᴴ` (`K × K` for `q ∈ ℂ^{K × M}`, `Z ∈ ℂ^{M × M}`).
"""
hf_rect(q::AbstractMatrix, Z::AbstractMatrix) = Matrix(q) * Matrix(Z) * Matrix(q')

"""
    ortic_ham(Qp::AbstractMatrix, Qm::AbstractMatrix) -> Matrix

ORTIC anticommutator Hamiltonian `H_ortic = Q_+ Q_- + Q_- Q_+`.
"""
ortic_ham(Qp::AbstractMatrix, Qm::AbstractMatrix) = Matrix(Qp) * Matrix(Qm) + Matrix(Qm) * Matrix(Qp)

"""
    verify_rectangular_polar_and_sylvester()

Audits Area 3 polar factorization and isospectrality claims:
  1. Non-Hermitian `R` (`Rᴴ = -R`): `R² = -I`, yet `hb_rect(R) = +I ≠ R²`.
  2. Partial isometry `V`: `V Vᴴ V = V` yet `Vᴴ V ≠ I` and `hb_rect(V) ≠ I`.
  3. Rectangular `3×2` isometry `V`: `Vᴴ V = I₂` so `hb_rect(V * R) = D` when `Rᴴ = R, R² = D`,
     yet `V Vᴴ ≠ I₃` and `hf_rect(V * R, Z₂)` has a forced 3rd-band zero mode (`det(h_f) = 0`).
  4. Rectangular Sylvester characteristic polynomial shift:
     `det(λ I_K - hf_rect(q, Z)) = λ^(K - M) * det(λ I_M - Z * hb_rect(q))` for `M ≤ K`.
  5. `spec(h_b) ≠ spec(h_f)` counterexample (`h_b` is PSD while `h_f` is indefinite).
"""
function verify_rectangular_polar_and_sylvester()
    I2 = Matrix{ComplexF64}(I, 2, 2)
    I3 = Matrix{ComplexF64}(I, 3, 3)

    # 1. Non-Hermitian R counterexample
    R_skew = ComplexF64[0 1; -1 0]
    nonherm_sq_err = norm(R_skew * R_skew + I2)
    nonherm_hb_diff = norm(hb_rect(R_skew) - R_skew * R_skew)

    # 2. Partial isometry V counterexample
    V_part = ComplexF64[1 0; 0 0]
    partial_iso_err = norm(V_part * Matrix(V_part') * V_part - V_part)
    partial_hb_diff = norm(hb_rect(V_part * I2) - I2)

    # 3. Rectangular 3×2 isometry V * R
    V_rect = ComplexF64[1 0; 0 1; 0 0]
    R_herm = ComplexF64[1.2 0.2im; -0.2im 0.8]
    D_pos = R_herm * R_herm
    Z2 = ComplexF64[1 0; 0 -1]
    q_rect = V_rect * R_herm

    rect_iso_err = norm(Matrix(V_rect') * V_rect - I2)
    rect_hb_err = norm(hb_rect(q_rect) - D_pos)
    rect_proj_diff = norm(V_rect * Matrix(V_rect') - I3)
    rect_hf = hf_rect(q_rect, Z2)
    rect_hf_det_abs = abs(det(rect_hf))
    rect_hb_det = real(det(hb_rect(q_rect)))

    # 4. Rectangular Sylvester characteristic polynomial shift (K = 5, M = 3)
    K_dim, M_dim = 5, 3
    q_km = zeros(ComplexF64, K_dim, M_dim)
    for i in 1:K_dim, j in 1:M_dim
        q_km[i, j] = cos(0.7 * i + 1.1 * j) + im * sin(0.5 * i - 0.8 * j)
    end
    Z_m = ComplexF64[1.0 0.2im 0.0; -0.2im -1.0 0.15; 0.0 0.15 0.6]
    hf_km = hf_rect(q_km, Z_m)
    Zhb_m = Z_m * hb_rect(q_km)

    I_K = Matrix{ComplexF64}(I, K_dim, K_dim)
    I_M = Matrix{ComplexF64}(I, M_dim, M_dim)
    sylvester_charpoly_err = 0.0
    for lam in (-2.3, -0.7, 0.4, 1.85, 3.1, 4.2)
        lhs = det(lam * I_K - hf_km)
        rhs = lam^(K_dim - M_dim) * det(lam * I_M - Zhb_m)
        sylvester_charpoly_err = max(sylvester_charpoly_err, abs(lhs - rhs))
    end
    eigs_hf = sort(real.(eigvals(Hermitian(0.5 * (hf_km + hf_km')))))
    eigs_Zhb_pad = sort(vcat(zeros(Float64, K_dim - M_dim), real.(eigvals(Zhb_m))))
    sylvester_eig_err = norm(eigs_hf - eigs_Zhb_pad)

    # 5. spec(h_b) != spec(h_f) counterexample + PSD check
    hb_id = hb_rect(I2)
    hf_id = hf_rect(I2, Z2)
    spec_diff = norm(sort(real.(eigvals(hb_id))) - sort(real.(eigvals(hf_id))))
    v_test = ComplexF64[0.4 - 0.7im, 1.1 + 0.3im, -0.5 + 0.2im]
    hb_rayleigh_min = real(dot(v_test, hb_rect(q_km) * v_test))
    hf_min_eig = minimum(real.(eigvals(Hermitian(0.5 * (hf_km + hf_km')))))

    return (
        nonherm_sq_err=nonherm_sq_err,
        nonherm_hb_diff=nonherm_hb_diff,
        partial_iso_err=partial_iso_err,
        partial_hb_diff=partial_hb_diff,
        rect_iso_err=rect_iso_err,
        rect_hb_err=rect_hb_err,
        rect_proj_diff=rect_proj_diff,
        rect_hf_det_abs=rect_hf_det_abs,
        rect_hb_det=rect_hb_det,
        sylvester_charpoly_err=sylvester_charpoly_err,
        sylvester_eig_err=sylvester_eig_err,
        spec_diff=spec_diff,
        hb_rayleigh_min=hb_rayleigh_min,
        hf_min_eig=hf_min_eig,
    )
end

"""
    integer_partition_count(n::Int) -> Int

Exact number of integer partitions `P(n)` (`P(0) = 1`).
"""
function integer_partition_count(n::Int)::Int
    n >= 0 || throw(ArgumentError("n=$n must be nonnegative"))
    n == 0 && return 1
    dp = zeros(Int, n + 1)
    dp[1] = 1
    for part in 1:n
        for k in (part + 1):(n + 1)
            dp[k] += dp[k - part]
        end
    end
    return dp[n + 1]
end

"""
    verify_osp_mn_partitions_and_stabilizer()

Audits Area 3 `2 P_{(N)}` classification claims:
  1. `P(M) * P(N)` equals `2 * P(N)` ONLY for `M = 2` among `M ∈ {1, 2, 3}`,
     disagreeing for `M = 1` (`1 * P(N)`) and `M = 3` (`3 * P(N)`) across `N = 1..5`.
  2. Degenerate-eigenvalue stabilizer enhancement `U(1) × U(1) ⊊ U(2)`:
     `σ_x ∈ U(2)` fails to commute with distinct diagonal `diag(1, 2)`, yet commutes
     with degenerate `diag(1.5, 1.5)` while lying strictly outside `diag(U(1) × U(1))`.
"""
function verify_osp_mn_partitions_and_stabilizer()
    p_N = [integer_partition_count(N) for N in 1:5]
    counts_M1 = [integer_partition_count(1) * p_N[N] for N in 1:5]
    counts_M2 = [integer_partition_count(2) * p_N[N] for N in 1:5]
    counts_M3 = [integer_partition_count(3) * p_N[N] for N in 1:5]
    two_p_N = [2 * p_N[N] for N in 1:5]

    m1_disagrees_all = all(counts_M1[i] != two_p_N[i] for i in 1:5)
    m2_agrees_all = (counts_M2 == two_p_N)
    m3_disagrees_all = all(counts_M3[i] != two_p_N[i] for i in 1:5)

    sigma_x = ComplexF64[0 1; 1 0]
    sigma_x_unitary_err = norm(sigma_x' * sigma_x - I)
    H_distinct = Diagonal(ComplexF64[1.0, 2.0])
    H_degenerate = Diagonal(ComplexF64[1.5, 1.5])
    distinct_comm_violation = norm(sigma_x * H_distinct - H_distinct * sigma_x)
    degenerate_comm_err = norm(sigma_x * H_degenerate - H_degenerate * sigma_x)
    offdiag_norm = norm(sigma_x - Diagonal(diag(sigma_x)))

    return (
        p_N=p_N,
        counts_M1=counts_M1,
        counts_M2=counts_M2,
        counts_M3=counts_M3,
        two_p_N=two_p_N,
        m1_disagrees_all=m1_disagrees_all,
        m2_agrees_all=m2_agrees_all,
        m3_disagrees_all=m3_disagrees_all,
        sigma_x_unitary_err=sigma_x_unitary_err,
        distinct_comm_violation=distinct_comm_violation,
        degenerate_comm_err=degenerate_comm_err,
        offdiag_norm=offdiag_norm,
    )
end

"""
    verify_ortic_central_vs_noncentral()

Audits Area 3 `Q_ortic² = Z_ortic ≠ 0` vs `Q_susy² = 0` claims:
  1. Central Clifford counterexample `Q = σ_x`: `Q² = I ≠ 0` (non-nilpotent!),
     yet `H_ortic = 2 I` and `[H_ortic, Q] = 0`.
  2. Non-central `3×3` countermodel `Qp_3` (`Qp_3² ≠ 0` and `[Qp_3', Qp_3²] ≠ 0`),
     where `[H_ortic, Qp_3] ≠ 0`.
  3. Exact commutator identity `[H_ortic, Qp] = [Qm, Z_ortic]` (`Z_ortic = Qp²`).
  4. Majorana splitting `Q = η₁ + i η₂` (`η_k` Hermitian):
     `Z_ortic = (η₁² - η₂²) + i {η₁, η₂}`, recovering `Z_ortic = 0, H = 4 η₁²`
     at exact SUSY degeneracy (`η₁² = η₂², {η₁, η₂} = 0`) and breaking it when `Z ≠ 0`.
"""
function verify_ortic_central_vs_noncentral()
    I2 = Matrix{ComplexF64}(I, 2, 2)

    # 1. Central Clifford counterexample: Q = σ_x
    Q_cliff = ComplexF64[0 1; 1 0]
    Z_cliff = Q_cliff * Q_cliff
    H_cliff = ortic_ham(Q_cliff, Q_cliff)
    central_Z_norm = norm(Z_cliff)
    central_Z_eq_I_err = norm(Z_cliff - I2)
    central_comm_err = norm(H_cliff * Q_cliff - Q_cliff * H_cliff)

    # 2. Non-central 3×3 countermodel
    Qp_3 = ComplexF64[0 1 0; 0 0 2; 0 0 0]
    Qm_3 = Matrix(Qp_3')
    Z_3 = Qp_3 * Qp_3
    H_3 = ortic_ham(Qp_3, Qm_3)
    noncentral_Z_norm = norm(Z_3)
    noncentral_comm_H_Qp = H_3 * Qp_3 - Qp_3 * H_3
    noncentral_comm_Qm_Z = Qm_3 * Z_3 - Z_3 * Qm_3
    noncentral_comm_norm = norm(noncentral_comm_H_Qp)
    noncentral_exact_id_err = norm(noncentral_comm_H_Qp - noncentral_comm_Qm_Z)

    # 3. General 4×4 exact identity [H_ortic, Qp] = [Qm, Z_ortic]
    Qp_4 = zeros(ComplexF64, 4, 4)
    Qm_4 = zeros(ComplexF64, 4, 4)
    for i in 1:4, j in 1:4
        Qp_4[i, j] = sin(0.6 * i + 1.1 * j) + im * cos(0.4 * i - 0.9 * j)
        Qm_4[i, j] = cos(0.8 * i - 0.5 * j) + im * sin(1.3 * i + 0.3 * j)
    end
    H_4 = ortic_ham(Qp_4, Qm_4)
    Z_4 = Qp_4 * Qp_4
    comm_identity_err = norm((H_4 * Qp_4 - Qp_4 * H_4) - (Qm_4 * Z_4 - Z_4 * Qm_4))

    # 4. Majorana degeneracy vs ORTIC splitting
    eta1_susy = ComplexF64[1 0; 0 -1]
    eta2_susy = ComplexF64[0 1; 1 0]
    Q_maj_susy = eta1_susy + im * eta2_susy
    H_maj_susy = ortic_ham(Q_maj_susy, Matrix(Q_maj_susy'))
    Z_maj_susy = Q_maj_susy * Q_maj_susy
    susy_majorana_Z_err = norm(Z_maj_susy)
    susy_majorana_H_err = norm(H_maj_susy - 4.0 * (eta1_susy * eta1_susy))

    eta1_split = ComplexF64[1.5 0; 0 -1.5]
    eta2_split = ComplexF64[0 1; 1 0]
    Q_maj_split = eta1_split + im * eta2_split
    Z_maj_split = Q_maj_split * Q_maj_split
    Z_maj_formula = (eta1_split * eta1_split - eta2_split * eta2_split) +
                    im * (eta1_split * eta2_split + eta2_split * eta1_split)
    majorana_split_err = norm(Z_maj_split - Z_maj_formula)
    ortic_majorana_Z_norm = norm(Z_maj_split)

    # Also check general 3×3 Hermitian Majorana formula
    A3 = ComplexF64[1.1 0.3im -0.2; -0.3im 0.7 0.4+0.1im; -0.2 0.4-0.1im -0.5]
    B3 = ComplexF64[0.2 -0.4 0.5im; -0.4 1.3 0.2im; -0.5im -0.2im 0.8]
    Q3 = A3 + im * B3
    majorana_3x3_split_err = norm(Q3 * Q3 - ((A3 * A3 - B3 * B3) + im * (A3 * B3 + B3 * A3)))

    return (
        central_Z_norm=central_Z_norm,
        central_Z_eq_I_err=central_Z_eq_I_err,
        central_comm_err=central_comm_err,
        noncentral_Z_norm=noncentral_Z_norm,
        noncentral_comm_norm=noncentral_comm_norm,
        noncentral_exact_id_err=noncentral_exact_id_err,
        comm_identity_err=comm_identity_err,
        susy_majorana_Z_err=susy_majorana_Z_err,
        susy_majorana_H_err=susy_majorana_H_err,
        majorana_split_err=majorana_split_err,
        ortic_majorana_Z_norm=ortic_majorana_Z_norm,
        majorana_3x3_split_err=majorana_3x3_split_err,
    )
end

# ==============================================================================
# Master Runner
# ==============================================================================

"""
    run_all_checks(; verbose::Bool=true) -> Bool

Executes all Area 1, Area 2, and Area 3 counterexample & positive theorem
verifications, asserting `< 1e-12` precision on all algebraic and spectral
identities. Returns `true` on success.
"""
function run_all_checks(; verbose::Bool=true)::Bool
    tol = 1e-12

    a1_kill = verify_surprisal_killing_obstructions()
    @assert a1_kill.nilpotent_lie_self_err < tol
    @assert a1_kill.shear_sym_norm > 1.0
    @assert a1_kill.shear_sym_noncentral_norm > 1.0
    @assert a1_kill.shear_killing_metric_violation > 0.5
    @assert a1_kill.scalar_ad_norm < tol
    @assert a1_kill.scalar_killing_res < tol
    @assert a1_kill.scalar_sym_norm > 1.0
    @assert a1_kill.singular_det == 0.0
    @assert a1_kill.singular_A_norm > 0.5
    @assert a1_kill.singular_nonfaithful_tr < tol
    @assert a1_kill.exp_probe_det > 0.0
    @assert a1_kill.exp_vs_tr_det_err < tol
    @assert a1_kill.rho_eq_D_neg1_err < tol
    @assert a1_kill.kms_max_err < tol
    @assert a1_kill.comm_cent_err < tol
    @assert a1_kill.cent_proj_err < tol
    @assert a1_kill.killing_cent_res < tol
    @assert a1_kill.killing_skew_res < tol
    @assert a1_kill.skew_sym_err < tol
    @assert a1_kill.diag_comm_rho_err < tol
    @assert a1_kill.diag_noncent_state_res < tol
    @assert a1_kill.diag_noncent_metric_violation > 0.5

    a1_dsz = verify_dsz_and_two_sheet_capacitor()
    @assert abs(a1_dsz.omega_frac - 0.5) < tol
    @assert a1_dsz.frac_holonomy_plus1_err < tol
    @assert a1_dsz.frac_holonomy_dist_from_1 > 1.5
    @assert a1_dsz.holonomy_int_err < tol
    @assert a1_dsz.witten_max_err < tol
    @assert a1_dsz.unbalanced_net_charge > 1.0
    @assert a1_dsz.antipodal_err < tol
    @assert a1_dsz.net_charge_err < tol
    @assert a1_dsz.cp1_residue_err < tol
    @assert a1_dsz.sheet_antisym_err < tol
    @assert a1_dsz.kl_deficit > 0.05
    @assert a1_dsz.kl_self_err < tol

    a2_ym = verify_ym_banks_zaks_and_landau()
    @assert a2_ym.b0_su3_nf17 < 0.0
    @assert a2_ym.b0_su3_nf12 > 0.0
    @assert a2_ym.b1_su3_nf12 < 0.0
    @assert a2_ym.g_star_sq > 0.0
    @assert a2_ym.beta_at_star_err < tol
    @assert a2_ym.beta_below_star < 0.0
    @assert a2_ym.beta_above_star > 0.0
    @assert a2_ym.domain_match
    @assert a2_ym.landau_denom_err < tol
    @assert a2_ym.g_near_pole > 1e4

    a2_col = verify_colimit_gap_obstructions()
    @assert a2_col.collapse_all_pos
    @assert a2_col.collapse_final < tol
    @assert a2_col.iota_iso_err < tol
    @assert a2_col.rayleigh_range_err < tol
    @assert a2_col.perp_ortho_err < tol
    @assert a2_col.perp_zero_mode_rq < tol
    @assert a2_col.fullspace_min_rq >= 0.7 - tol
    @assert a2_col.max_trans_at_small_g < tol
    @assert a2_col.min_uniform_delta >= a2_col.delta0 - tol
    @assert a2_col.mellin_det_err < tol
    @assert a2_col.mellin_mul_err < tol
    @assert a2_col.mellin_shear_comm_norm > 1.0

    a3_pol = verify_rectangular_polar_and_sylvester()
    @assert a3_pol.nonherm_sq_err < tol
    @assert a3_pol.nonherm_hb_diff > 2.0
    @assert a3_pol.partial_iso_err < tol
    @assert a3_pol.partial_hb_diff > 0.5
    @assert a3_pol.rect_iso_err < tol
    @assert a3_pol.rect_hb_err < tol
    @assert a3_pol.rect_proj_diff > 0.5
    @assert a3_pol.rect_hf_det_abs < tol
    @assert a3_pol.rect_hb_det > 0.5
    @assert a3_pol.sylvester_charpoly_err < tol
    @assert a3_pol.sylvester_eig_err < tol
    @assert a3_pol.spec_diff > 1.0
    @assert a3_pol.hb_rayleigh_min >= -tol
    @assert a3_pol.hf_min_eig < -0.5

    a3_part = verify_osp_mn_partitions_and_stabilizer()
    @assert a3_part.m1_disagrees_all
    @assert a3_part.m2_agrees_all
    @assert a3_part.m3_disagrees_all
    @assert a3_part.sigma_x_unitary_err < tol
    @assert a3_part.distinct_comm_violation > 1.0
    @assert a3_part.degenerate_comm_err < tol
    @assert a3_part.offdiag_norm > 1.0

    a3_ort = verify_ortic_central_vs_noncentral()
    @assert a3_ort.central_Z_norm > 1.0
    @assert a3_ort.central_Z_eq_I_err < tol
    @assert a3_ort.central_comm_err < tol
    @assert a3_ort.noncentral_Z_norm > 1.0
    @assert a3_ort.noncentral_comm_norm > 1.0
    @assert a3_ort.noncentral_exact_id_err < tol
    @assert a3_ort.comm_identity_err < tol
    @assert a3_ort.susy_majorana_Z_err < tol
    @assert a3_ort.susy_majorana_H_err < tol
    @assert a3_ort.majorana_split_err < tol
    @assert a3_ort.ortic_majorana_Z_norm > 1.0
    @assert a3_ort.majorana_3x3_split_err < tol

    if verbose
        @printf("  [PASS] AuditCorrectedArchetypes Area 1: kms=%.2e, cp1_res=%.2e, antipodal=%.2e, kl=%.4f\n",
                a1_kill.kms_max_err, a1_dsz.cp1_residue_err, a1_dsz.antipodal_err, a1_dsz.kl_deficit)
        @printf("  [PASS] AuditCorrectedArchetypes Area 2: bz_star=%.2e, collapse=%.2e, trans=%.2e, mellin=%.2e\n",
                a2_ym.beta_at_star_err, a2_col.collapse_final, a2_col.max_trans_at_small_g, a2_col.mellin_mul_err)
        @printf("  [PASS] AuditCorrectedArchetypes Area 3: sylv=%.2e, rect_hf_det=%.2e, comm_id=%.2e, maj=%.2e\n",
                a3_pol.sylvester_charpoly_err, a3_pol.rect_hf_det_abs, a3_ort.comm_identity_err, a3_ort.majorana_3x3_split_err)
        println("ALL_AUDIT_CORRECTED_ARCHETYPES_CHECKS_PASSED")
    end
    return true
end

end # module AuditCorrectedArchetypes

if abspath(PROGRAM_FILE) == @__FILE__
    @assert AuditCorrectedArchetypes.run_all_checks()
end
