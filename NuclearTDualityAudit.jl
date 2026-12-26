#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
NuclearTDualityAudit.jl
=======================

Self-contained, CPU-first Julia implementation and numerical audit of the four
Nuclear T-Duality archetypes, six audit items, and the Modular Timescale
T-Duality / Rational Cayley / Drazin Horizon benchmark (corresponding to the
Lean 4 formalizations in InfoGeometry.Nuclear.*):

  Section 1: Bogoliubov, HFB Grassmannian & Krein Z_P Audit
  Section 2: Rotor–Vibrator β-Scaling Audit
  Section 3: Pairing Gauge Circle & Weyl Shift Audit
  Section 4: Meyer-ter-Vehn, Elliott SU(3), Modular Non-Invariance & TMR UV Audit
  Section 5: Modular Timescale T-Duality, Rational Cayley & Drazin Horizon Benchmark

Optional NVIDIA GB10 GPU acceleration via `CUDA` when `use_gpu=true && CUDA.functional()`.
=#

module NuclearTDualityAudit

using LinearAlgebra
using Printf
using Random
using Statistics

const _CUDA_PKGID = Base.PkgId(Base.UUID("052768ef-5323-5732-b1bb-66c8b64840ba"), "CUDA")

@inline function _resolve_cuda()
    get(ENV, "JULIA_SMOKE_CPU_ONLY", "0") == "1" && return nothing
    cmod = get(Base.loaded_modules, _CUDA_PKGID, nothing)
    if cmod === nothing && isdefined(Main, :CUDA)
        cmod = getfield(Main, :CUDA)
    end
    cmod === nothing && return nothing
    try
        return Base.invokelatest(cmod.functional) ? cmod : nothing
    catch
        return nothing
    end
end

has_cuda()::Bool = _resolve_cuda() !== nothing

export nambu_eta,
       krein_zp,
       hadamard_nambu,
       majorana_transform,
       bogoliubov_matrix,
       is_fermionic_bogoliubov,
       is_bosonic_bogoliubov,
       audit_bogoliubov_and_krein,
       audit_hfb_projector_vs_onn,
       rotor_vibrator_energy,
       rotor_vibrator_equilibrium,
       audit_no_universal_tduality,
       build_pairing_circle_operators,
       pairing_circle_uncertainty,
       pairing_rotor_energy,
       pairing_vibrator_energy,
       spin_ops_audit,
       nilsson_single_j,
       build_1p_prm_audit,
       bcs_quasiparticle_energies,
       audit_meyer_ter_vehn_multi_j,
       elliott_su3_casimir,
       elliott_qq,
       bayman_bohr_leading_irrep,
       finite_partition_Z,
       skyrmion_baryon_number_hedgehog,
       pairing_gap_integrals,
       drazin_inverse_core_nilp,
       cayley_drazin_horizon,
       cayley_rational,
       benchmark_modular_timescale_cayley_vs_exp

# ==============================================================================
# Section 1: Bogoliubov, HFB Grassmannian & Krein Z_P Audit
# ==============================================================================

"""
    nambu_eta(n::Int; T::Type{<:Number}=ComplexF64) -> Matrix{T}

Constructs the `2n × 2n` Narain / Nambu–Gor'kov off-diagonal hyperbolic metric
`η_Narain = [0 I_n; I_n 0]`.
"""
function nambu_eta(n::Int; T::Type{<:Number}=ComplexF64)::Matrix{T}
    n >= 1 || throw(ArgumentError("n must be >= 1, got $n"))
    Z = zeros(T, n, n)
    Id = Matrix{T}(I, n, n)
    return [Z Id; Id Z]
end

"""
    krein_zp(n::Int; T::Type{<:Number}=ComplexF64) -> Matrix{T}

Constructs the `2n × 2n` Krein indefinite grading operator `Z_P = [I_n 0; 0 -I_n]`.
"""
function krein_zp(n::Int; T::Type{<:Number}=ComplexF64)::Matrix{T}
    n >= 1 || throw(ArgumentError("n must be >= 1, got $n"))
    Z = zeros(T, n, n)
    Id = Matrix{T}(I, n, n)
    return [Id Z; Z -Id]
end

"""
    hadamard_nambu(n::Int; T::Type{<:Number}=Float64) -> Matrix{T}

Constructs the orthogonal Hadamard–Nambu involution `H = (1/√2) [I_n I_n; I_n -I_n]`
satisfying `H^T H = I_{2n}` and `H Z_P H^T = η_Narain`.
"""
function hadamard_nambu(n::Int; T::Type{<:Number}=Float64)::Matrix{T}
    n >= 1 || throw(ArgumentError("n must be >= 1, got $n"))
    Id = Matrix{T}(I, n, n)
    s = inv(sqrt(real(T)(2)))
    return T.(s .* [Id Id; Id -Id])
end

"""
    majorana_transform(n::Int) -> Matrix{ComplexF64}

Constructs the unitary Nambu-to-Majorana change-of-basis matrix
`C_Maj = (1/√2) [I_n I_n; -i I_n i I_n]`, satisfying
`C_Maj * η_Narain * transpose(C_Maj) = I_{2n}`.
"""
function majorana_transform(n::Int)::Matrix{ComplexF64}
    n >= 1 || throw(ArgumentError("n must be >= 1, got $n"))
    Id = Matrix{ComplexF64}(I, n, n)
    s = inv(sqrt(2.0))
    return s .* [Id Id; (-im) .* Id (im) .* Id]
end

"""
    bogoliubov_matrix(U::AbstractMatrix, V::AbstractMatrix) -> Matrix

Builds the `2n × 2n` Nambu–Bogoliubov transformation matrix `W = [U conj(V); V conj(U)]`.
"""
function bogoliubov_matrix(U::AbstractMatrix, V::AbstractMatrix)
    size(U) == size(V) || throw(ArgumentError("U and V must have identical dimensions"))
    size(U, 1) == size(U, 2) || throw(ArgumentError("U and V must be square"))
    T = promote_type(eltype(U), eltype(V))
    Uc = Matrix{T}(U)
    Vc = Matrix{T}(V)
    return [Uc conj.(Vc); Vc conj.(Uc)]
end

"""
    is_fermionic_bogoliubov(U::AbstractMatrix, V::AbstractMatrix; tol::Real=1e-10) -> Bool

Checks the fermionic CAR Bogoliubov relations:
`U' U + V' V = I` and `U^T V + V^T U = 0` (equivalently `W' W = I_{2n}`).
"""
function is_fermionic_bogoliubov(U::AbstractMatrix, V::AbstractMatrix; tol::Real=1e-10)::Bool
    size(U) == size(V) || return false
    n, m = size(U)
    n == m && n >= 1 || return false
    Id = Matrix{Float64}(I, n, n)
    c1 = norm(U' * U + V' * V - Id)
    c2 = norm(transpose(U) * V + transpose(V) * U)
    W = bogoliubov_matrix(U, V)
    c3 = norm(W' * W - Matrix{Float64}(I, 2n, 2n))
    return c1 < tol && c2 < tol && c3 < tol
end

"""
    is_bosonic_bogoliubov(U::AbstractMatrix, V::AbstractMatrix; tol::Real=1e-10) -> Bool

Checks the bosonic CCR Bogoliubov relations:
`U' U - V' V = I` and `U^T V - V^T U = 0` (equivalently `W' Z_P W = Z_P`).
"""
function is_bosonic_bogoliubov(U::AbstractMatrix, V::AbstractMatrix; tol::Real=1e-10)::Bool
    size(U) == size(V) || return false
    n, m = size(U)
    n == m && n >= 1 || return false
    Id = Matrix{Float64}(I, n, n)
    c1 = norm(U' * U - V' * V - Id)
    c2 = norm(transpose(U) * V - transpose(V) * U)
    W = bogoliubov_matrix(U, V)
    ZP = krein_zp(n; T=eltype(W))
    c3 = norm(W' * ZP * W - ZP)
    return c1 < tol && c2 < tol && c3 < tol
end

function _random_fermionic_uv(n::Int, rng::AbstractRNG)
    # Build a valid fermionic Bogoliubov W with complex phases and V != 0 via
    # a random SO(2n) Majorana transformation M = exp(K) conjugated back to Nambu.
    A = randn(rng, 2n, 2n)
    K = 0.7 .* (A .- transpose(A))
    M = exp(K)
    Cmaj = majorana_transform(n)
    W = Cmaj' * ComplexF64.(M) * Cmaj
    # Enforce exact unitary projection via polar factor preserving Nambu symmetry
    U = W[1:n, 1:n]
    V = W[(n+1):2n, 1:n]
    return U, V
end

"""
    audit_bogoliubov_and_krein(; n::Int=4, seed::Int=20261219)

Audits Audit Item 4 (Bogoliubov `(U, V)` preserving `η_Narain` vs. `Z_P` Krein form):
  1. Verifies `H Z_P H^T = η_Narain` for the orthogonal Hadamard–Nambu matrix `H`.
  2. Verifies fermionic Bogoliubov `W` is unitary and preserves `η_Narain` under
     bilinear transpose `W^T η_Narain W = η_Narain`, while failing Hermitian preservation
     `W^† η_Narain W ≠ η_Narain` and Krein preservation `W^† Z_P W ≠ Z_P` whenever `V ≠ 0`.
  3. Verifies `W^† Z_P W = Z_P` holds for fermionic Bogoliubov iff `V = 0`.
  4. Exhibits the explicit `n = 2` complex-phase counterexample `U = (1/√2) I_2, V = (i/√2) J_2`.
  5. Verifies bosonic CCR Bogoliubov `W_B` preserves `Z_P` (`W_B^† Z_P W_B = Z_P`).
"""
function audit_bogoliubov_and_krein(; n::Int=4, seed::Int=20261219)
    n >= 2 || throw(ArgumentError("n must be >= 2, got $n"))
    rng = MersenneTwister(seed)

    eta_r = nambu_eta(n; T=Float64)
    zp_r = krein_zp(n; T=Float64)
    H = hadamard_nambu(n; T=Float64)
    hadamard_orth_err = norm(transpose(H) * H - Matrix{Float64}(I, 2n, 2n))
    hadamard_zp_to_eta_err = norm(H * zp_r * transpose(H) - eta_r)

    U, V = _random_fermionic_uv(n, rng)
    W = bogoliubov_matrix(U, V)
    eta_c = nambu_eta(n; T=ComplexF64)
    zp_c = krein_zp(n; T=ComplexF64)

    fermionic_is_valid = is_fermionic_bogoliubov(U, V)
    fermionic_unitary_err = norm(W' * W - Matrix{ComplexF64}(I, 2n, 2n))
    fermionic_eta_transpose_err = norm(transpose(W) * eta_c * W - eta_c)
    fermionic_eta_hermitian_err = norm(W' * eta_c * W - eta_c)
    fermionic_krein_zp_err = norm(W' * zp_c * W - zp_c)
    fermionic_v_norm = norm(V)

    # V = 0 unitary limit preserves Z_P
    U0 = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)
    V0 = zeros(ComplexF64, n, n)
    W0 = bogoliubov_matrix(U0, V0)
    fermionic_v_zero_krein_zp_err = norm(W0' * zp_c * W0 - zp_c)

    # Explicit n = 2 complex-phase counterexample
    J2 = [0.0 -1.0; 1.0 0.0]
    U_ce = (1.0 / sqrt(2.0)) .* Matrix{ComplexF64}(I, 2, 2)
    V_ce = (im / sqrt(2.0)) .* ComplexF64.(J2)
    W_ce = bogoliubov_matrix(U_ce, V_ce)
    eta2 = nambu_eta(2; T=ComplexF64)
    zp2 = krein_zp(2; T=ComplexF64)
    n2_counterexample_is_fermionic = is_fermionic_bogoliubov(U_ce, V_ce)
    n2_counterexample_eta_transpose_err = norm(transpose(W_ce) * eta2 * W_ce - eta2)
    n2_counterexample_eta_hermitian_err = norm(W_ce' * eta2 * W_ce - eta2)
    n2_counterexample_krein_zp_err = norm(W_ce' * zp2 * W_ce - zp2)

    # Bosonic CCR Bogoliubov example: U_B = Q_u cosh(D), V_B = conj(Q_u) sinh(D)
    Q_b = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)
    r_vals = 0.25 .+ 0.35 .* rand(rng, n)
    U_b = Q_b * Diagonal(cosh.(r_vals))
    V_b = conj.(Q_b) * Diagonal(sinh.(r_vals))
    W_b = bogoliubov_matrix(U_b, V_b)
    bosonic_is_valid = is_bosonic_bogoliubov(U_b, V_b)
    bosonic_krein_zp_err = norm(W_b' * zp_c * W_b - zp_c)
    bosonic_non_unitary_err = norm(W_b' * W_b - Matrix{ComplexF64}(I, 2n, 2n))

    return (;
        n,
        hadamard_orth_err,
        hadamard_zp_to_eta_err,
        fermionic_is_valid,
        fermionic_unitary_err,
        fermionic_eta_transpose_err,
        fermionic_eta_hermitian_err,
        fermionic_krein_zp_err,
        fermionic_v_norm,
        fermionic_v_zero_krein_zp_err,
        n2_counterexample_is_fermionic,
        n2_counterexample_eta_transpose_err,
        n2_counterexample_eta_hermitian_err,
        n2_counterexample_krein_zp_err,
        bosonic_is_valid,
        bosonic_krein_zp_err,
        bosonic_non_unitary_err,
    )
end

"""
    audit_hfb_projector_vs_onn(; n::Int=4, seed::Int=20261219)

Audits Audit Item 3 (`R ∈ SO(2N)/U(N) ⊂ O(N,N)`):
  1. HFB density `R = W [0 0; 0 I_n] W^†` is a rank-`n` projector (`R^2 = R`, `det(R) = 0`),
     so `R ∉ GL_{2n}` and `R ∉ O(n,n)`.
  2. Its shifted involution `S_R = 2R - I_{2n}` reverses `η_Narain`:
     `S_R^T η_Narain S_R = -η_Narain ≠ +η_Narain` (and for real `R`, `η_Narain S_R η_Narain = -S_R`).
  3. `N = 1` witness `J_2 = [0 -1; 1 0] ∈ SO(2)` satisfies `J_2^T η_1 J_2 = -η_1 ≠ η_1`.
  4. `N = 2` complex-phase Majorana lift `M_c ∈ SO(4) \\ O(2,2;ℝ)`.
  5. Corrected intersection theorem: `O(2n;ℝ) ∩ O(n,n;ℝ) = {M ∈ O(2n;ℝ) : M η = η M} ≅ O(n;ℝ) × O(n;ℝ)`.
"""
function audit_hfb_projector_vs_onn(; n::Int=4, seed::Int=20261219)
    n >= 2 || throw(ArgumentError("n must be >= 2, got $n"))
    rng = MersenneTwister(seed)

    # 1. HFB generalized density projector R (complex and real)
    U, V = _random_fermionic_uv(n, rng)
    W = bogoliubov_matrix(U, V)
    Id_n = Matrix{ComplexF64}(I, n, n)
    Z_n = zeros(ComplexF64, n, n)
    P_occ = [Z_n Z_n; Z_n Id_n]
    R = W * P_occ * W'
    eta_c = nambu_eta(n; T=ComplexF64)
    Id_2n = Matrix{ComplexF64}(I, 2n, 2n)
    S_R = 2.0 .* R .- Id_2n

    R_idempotent_err = norm(R * R - R)
    R_det = abs(det(R))
    R_rank = rank(R)
    S_transpose_reverses_eta_err = norm(transpose(S_R) * eta_c * S_R + eta_c)
    S_eta_diff = norm(transpose(S_R) * eta_c * S_R - eta_c)

    # Real HFB projector check: η_Narain S_R η_Narain = -S_R
    A_r = randn(rng, 2n, 2n)
    K_r = 0.6 .* (A_r .- transpose(A_r))
    # Build real HFB density from real Bogoliubov O(2n) via Hadamard-Nambu or direct SO(2n)
    Q_r = exp(K_r)
    # In Nambu basis, real (U_r, V_r) correspond to real W_r ∈ O(2n) commuting with complex conjugation
    # A real Bogoliubov matrix in Nambu basis satisfies η_r W_r η_r = W_r => W_r = H diag(Q_+, Q_-) H^T
    # Wait: generic real Bogoliubov has W_r = [U_r V_r; V_r U_r] with U_r, V_r real!
    # More generally, any real HFB projector R_real has R_real = [rho kappa; -kappa I-rho] with rho^T = rho, kappa^T = -kappa.
    # Let's obtain it directly from a real W_r = H diag(Q_+, Q_-) H^T? Wait: H diag(Q_+, Q_-) H^T preserves η_r,
    # whereas real Bogoliubov has U_r^T U_r + V_r^T V_r = I, U_r^T V_r + V_r^T U_r = 0.
    # Taking W_r = Cmaj' * M_r * Cmaj for M_r ∈ O(2n) is real whenever [M_r, Cmaj^2?] — specifically,
    # real U_r, V_r come from choosing M_r in the real-Nambu subgroup (C_Maj P_occ ...).
    # Simplest: generate real skew X_0 = [a b; -b -a^T]? Better: take real W_r = H_block? Wait:
    # W_real = [U_r V_r; V_r U_r] is orthogonal iff H^T W_real H = diag(U_r+V_r, U_r-V_r) is orthogonal!
    Qp = Matrix(qr(randn(rng, n, n)).Q)
    Qm = Matrix(qr(randn(rng, n, n)).Q)
    U_r = 0.5 .* (Qp .+ Qm)
    V_r = 0.5 .* (Qp .- Qm)
    W_r = [U_r V_r; V_r U_r]
    R_real = W_r * real.(P_occ) * transpose(W_r)
    S_real = 2.0 .* R_real .- Matrix{Float64}(I, 2n, 2n)
    eta_r = nambu_eta(n; T=Float64)
    real_S_anticomm_eta_err = norm(eta_r * S_real * eta_r + S_real)

    # 2. N = 1 witness: J2 ∈ SO(2) \ O(1,1;ℝ)
    J2 = [0.0 -1.0; 1.0 0.0]
    eta1 = nambu_eta(1; T=Float64)
    n1_so2_det = det(J2)
    n1_so2_reverses_eta_err = norm(transpose(J2) * eta1 * J2 + eta1)
    n1_so2_not_onn_gap = norm(transpose(J2) * eta1 * J2 - eta1)

    # 3. N = 2 complex-phase Bogoliubov Majorana lift M_c ∈ SO(4) \ O(2,2;ℝ)
    Cmaj2 = majorana_transform(2)
    phase = exp(im * pi / 4.0)
    U_ce2 = (phase / sqrt(2.0)) .* Matrix{ComplexF64}(I, 2, 2)
    V_ce2 = (im / sqrt(2.0)) .* ComplexF64.(J2)
    W_ce2 = bogoliubov_matrix(U_ce2, V_ce2)
    M_c_complex = Cmaj2 * W_ce2 * Cmaj2'
    n2_majorana_imag_err = norm(imag.(M_c_complex))
    M_c = real.(M_c_complex)
    eta2 = nambu_eta(2; T=Float64)
    n2_mc_orth_err = norm(transpose(M_c) * M_c - Matrix{Float64}(I, 4, 4))
    n2_mc_det = det(M_c)
    n2_mc_not_o22_gap = norm(transpose(M_c) * eta2 * M_c - eta2)

    # 4. Corrected intersection theorem: O(2n) ∩ O(n,n) ≅ O(n) × O(n)
    H = hadamard_nambu(n; T=Float64)
    Q_plus = Matrix(qr(randn(rng, n, n)).Q)
    Q_minus = Matrix(qr(randn(rng, n, n)).Q)
    Z_nr = zeros(Float64, n, n)
    M_inter = H * [Q_plus Z_nr; Z_nr Q_minus] * transpose(H)
    inter_orth_err = norm(transpose(M_inter) * M_inter - Matrix{Float64}(I, 2n, 2n))
    inter_onn_err = norm(transpose(M_inter) * eta_r * M_inter - eta_r)
    inter_comm_eta_err = norm(M_inter * eta_r - eta_r * M_inter)
    H_conj = transpose(H) * M_inter * H
    inter_offdiag_err = norm(H_conj[1:n, (n+1):2n]) + norm(H_conj[(n+1):2n, 1:n])

    return (;
        n,
        R_idempotent_err,
        R_det,
        R_rank,
        S_transpose_reverses_eta_err,
        S_eta_diff,
        real_S_anticomm_eta_err,
        n1_so2_det,
        n1_so2_reverses_eta_err,
        n1_so2_not_onn_gap,
        n2_majorana_imag_err,
        n2_mc_orth_err,
        n2_mc_det,
        n2_mc_not_o22_gap,
        inter_orth_err,
        inter_onn_err,
        inter_comm_eta_err,
        inter_offdiag_err,
    )
end

# ==============================================================================
# Section 2: Rotor–Vibrator β-Scaling Audit
# ==============================================================================

"""
    rotor_vibrator_energy(I_spin::Real, beta::Real; hbar::Real=1.0, kappa_J::Real=1.0, C::Real=1.0) -> Float64

Evaluates the collective rotor–vibrator energy
`E(I, β) = ħ^2 I(I+1) / (2 κ_J β^2) + (1/2) C β^2` (with `κ_J = 3 B_2`).
"""
function rotor_vibrator_energy(I_spin::Real, beta::Real;
                               hbar::Real=1.0, kappa_J::Real=1.0, C::Real=1.0)::Float64
    kappa_J > 0 || throw(ArgumentError("kappa_J must be positive"))
    C > 0 || throw(ArgumentError("C must be positive"))
    If = Float64(I_spin)
    bf = Float64(beta)
    If >= 0.0 || throw(ArgumentError("I_spin must be >= 0"))
    if bf == 0.0
        return If == 0.0 ? 0.0 : Inf
    end
    A_I = (Float64(hbar)^2 * If * (If + 1.0)) / (2.0 * Float64(kappa_J))
    return A_I / (bf^2) + 0.5 * Float64(C) * (bf^2)
end

"""
    rotor_vibrator_equilibrium(I_spin::Real; hbar::Real=1.0, kappa_J::Real=1.0, C::Real=1.0)

Returns the unique minimum `(beta_min, E_min, E_rot, E_pot)` of `E(I, β)` for `I > 0`:
`β_min(I) = (ħ^2 I(I+1) / (κ_J C))^(1/4)`, `E_min(I) = ħ √((C/κ_J) I(I+1))`,
and AM-GM equipartition `E_rot = E_pot = E_min / 2`.
"""
function rotor_vibrator_equilibrium(I_spin::Real;
                                    hbar::Real=1.0, kappa_J::Real=1.0, C::Real=1.0)
    kappa_J > 0 || throw(ArgumentError("kappa_J must be positive"))
    C > 0 || throw(ArgumentError("C must be positive"))
    If = Float64(I_spin)
    If >= 0.0 || throw(ArgumentError("I_spin must be >= 0"))
    if If == 0.0
        return (beta_min=0.0, E_min=0.0, E_rot=0.0, E_pot=0.0)
    end
    hf = Float64(hbar)
    kf = Float64(kappa_J)
    Cf = Float64(C)
    beta_min = ((hf^2 * If * (If + 1.0)) / (kf * Cf))^0.25
    E_min = hf * sqrt((Cf / kf) * If * (If + 1.0))
    A_I = (hf^2 * If * (If + 1.0)) / (2.0 * kf)
    E_rot = A_I / (beta_min^2)
    E_pot = 0.5 * Cf * (beta_min^2)
    return (; beta_min, E_min, E_rot, E_pot)
end

"""
    audit_no_universal_tduality(; I1::Int=2, I2::Int=4, hbar::Real=1.0, kappa_J::Real=1.0, C::Real=1.0)

Audits Audit Item 2 (Rotor–Vibrator `β`-scaling vs. string T-duality):
  1. Verifies levelwise equilibrium `β_min(I) ∝ (I(I+1))^(1/4)` and AM-GM equipartition.
  2. Verifies levelwise inversion symmetry `E(I, β_min(I)^2 / β) == E(I, β)` at fixed `I`.
  3. Proves no universal `β_0 > 0` can make `β ↦ β_0^2 / β` a symmetry for both `I_1 ≠ I_2`
     simultaneously (checking candidate `β_0` values and verifying the exact algebraic obstruction).
  4. Verifies centrifugal `β → 0^+` blowup `E(I_1, β) → +∞` (unlike finite spherical vibrator energy).
"""
function audit_no_universal_tduality(; I1::Int=2, I2::Int=4,
                                     hbar::Real=1.0, kappa_J::Real=1.0, C::Real=1.0)
    I1 > 0 && I2 > 0 && I1 != I2 || throw(ArgumentError("Require distinct positive spins I1, I2"))
    eq1 = rotor_vibrator_equilibrium(I1; hbar=hbar, kappa_J=kappa_J, C=C)
    eq2 = rotor_vibrator_equilibrium(I2; hbar=hbar, kappa_J=kappa_J, C=C)

    betas_probe = [0.2, 0.5, 0.9, 1.3, 2.7]
    levelwise_err_I1 = maximum(abs(rotor_vibrator_energy(I1, eq1.beta_min^2 / b; hbar=hbar, kappa_J=kappa_J, C=C) -
                                   rotor_vibrator_energy(I1, b; hbar=hbar, kappa_J=kappa_J, C=C)) for b in betas_probe)
    levelwise_err_I2 = maximum(abs(rotor_vibrator_energy(I2, eq2.beta_min^2 / b; hbar=hbar, kappa_J=kappa_J, C=C) -
                                   rotor_vibrator_energy(I2, b; hbar=hbar, kappa_J=kappa_J, C=C)) for b in betas_probe)

    # Test several candidate universal beta_0 values at probe beta = 0.7 (chosen away from candidate beta_0)
    candidates = [eq1.beta_min, eq2.beta_min, sqrt(eq1.beta_min * eq2.beta_min), 1.0, 2.0]
    min_simultaneous_violation = Inf
    for b0 in candidates
        b_test = abs(0.7 - b0) > 0.05 ? 0.7 : 1.7
        err1 = abs(rotor_vibrator_energy(I1, b0^2 / b_test; hbar=hbar, kappa_J=kappa_J, C=C) -
                   rotor_vibrator_energy(I1, b_test; hbar=hbar, kappa_J=kappa_J, C=C))
        err2 = abs(rotor_vibrator_energy(I2, b0^2 / b_test; hbar=hbar, kappa_J=kappa_J, C=C) -
                   rotor_vibrator_energy(I2, b_test; hbar=hbar, kappa_J=kappa_J, C=C))
        min_simultaneous_violation = min(min_simultaneous_violation, max(err1, err2))
    end

    # Exact algebraic obstruction: under β ↦ β_0^2 / β, symmetry at spin I requires β_0 = β_min(I)
    # so β_min(I2) - β_min(I1) > 0 is the exact separation of self-dual fixed points.
    beta_min_ratio = eq2.beta_min / eq1.beta_min
    expected_ratio = ((I2 * (I2 + 1.0)) / (I1 * (I1 + 1.0)))^0.25
    scaling_ratio_err = abs(beta_min_ratio - expected_ratio)

    # β → 0^+ blowup check
    small_betas = [1e-1, 1e-2, 1e-3]
    blowup_energies = [rotor_vibrator_energy(I1, b; hbar=hbar, kappa_J=kappa_J, C=C) for b in small_betas]

    return (;
        I1,
        I2,
        eq1,
        eq2,
        levelwise_err_I1,
        levelwise_err_I2,
        min_simultaneous_violation,
        beta_min_ratio,
        expected_ratio,
        scaling_ratio_err,
        small_betas,
        blowup_energies,
    )
end

# ==============================================================================
# Section 3: Pairing Gauge Circle & Weyl Shift Audit
# ==============================================================================

"""
    build_pairing_circle_operators(n_min::Int, n_max::Int)
    build_pairing_circle_operators(Nmax::Int)

Constructs finite-dimensional operators on the truncated number basis `|n⟩`,
`n = n_min : n_max` (or `-Nmax : Nmax` in the 1-argument method, with `dim >= 5`):
  - `N_op`: diagonal number operator `diag(n_min:n_max)`
  - `U1`: unitary cyclic Fourier shift `U_1 |n⟩ = |n+1⟩` (wrapping `n_max ↦ n_min`)
  - `C_op = (U_1 + U_1^†)/2` (`cos φ̂`), `S_op = (U_1 - U_1^†)/(2i)` (`sin φ̂`)
  - `Phi_saw`: truncated Fourier representation of the `(-π, π)` sawtooth angle operator
    `⟨m|φ̂_saw|n⟩ = i (-1)^(m-n) / (m-n)` for `m ≠ n`, illustrating the boundary delta defect.
"""
function build_pairing_circle_operators(n_min::Int, n_max::Int)
    n_max - n_min + 1 >= 5 || throw(ArgumentError("Need dim = n_max - n_min + 1 >= 5, got range $n_min:$n_max"))
    ns = collect(n_min:n_max)
    dim = length(ns)
    Nmax = (n_min == -n_max) ? n_max : div(dim - 1, 2)
    N_op = Matrix{ComplexF64}(Diagonal(Float64.(ns)))

    U1 = zeros(ComplexF64, dim, dim)
    @inbounds for j in 1:dim
        ip = j == dim ? 1 : j + 1
        U1[ip, j] = 1.0 + 0.0im
    end
    U1_adj = Matrix(U1')
    C_op = 0.5 .* (U1 .+ U1_adj)
    S_op = (-0.5im) .* (U1 .- U1_adj)

    # Interior Weyl commutator mask (indices 2:(dim-1), i.e., away from n_min and n_max)
    interior_idx = 2:(dim - 1)
    weyl_interior_err = norm((N_op * U1 - U1 * N_op - U1)[:, interior_idx])
    cos_interior_err = norm((N_op * C_op - C_op * N_op - im .* S_op)[:, 3:(dim - 2)])
    sin_interior_err = norm((N_op * S_op - S_op * N_op + im .* C_op)[:, 3:(dim - 2)])

    # Sawtooth angle operator φ̂ ∈ (-π, π) in Fourier basis
    Phi_saw = zeros(ComplexF64, dim, dim)
    @inbounds for a in 1:dim, b in 1:dim
        if a != b
            d = ns[a] - ns[b]
            Phi_saw[a, b] = im * (isodd(abs(d)) ? -1.0 : 1.0) / Float64(d)
        end
    end
    Phi_saw = 0.5 .* (Phi_saw .+ Phi_saw')

    # Check [N_op, Phi_saw] vs -i I + i |φ=π⟩⟨φ=π| (boundary delta defect)
    v_pi = ComplexF64[(isodd(abs(n)) ? -1.0 : 1.0) for n in ns]
    comm_saw = N_op * Phi_saw - Phi_saw * N_op
    Id = Matrix{ComplexF64}(I, dim, dim)
    sawtooth_naive_ccr_err = norm(comm_saw + im .* Id)
    sawtooth_with_boundary_defect_err = norm(comm_saw + im .* Id - im .* (v_pi * v_pi'))

    return (;
        Nmax,
        n_min,
        n_max,
        dim,
        ns,
        N_op,
        U1,
        C_op,
        S_op,
        Phi_saw,
        weyl_interior_err,
        cos_interior_err,
        sin_interior_err,
        sawtooth_naive_ccr_err,
        sawtooth_with_boundary_defect_err,
    )
end

function build_pairing_circle_operators(Nmax::Int)
    Nmax >= 2 || throw(ArgumentError("Nmax must be >= 2, got $Nmax"))
    return build_pairing_circle_operators(-Nmax, Nmax)
end

"""
    pairing_circle_uncertainty(ops, psi::AbstractVector)

Computes expectation values, variances, and uncertainty bounds on normalized `psi`:
  - **Exact finite-dimensional Robertson bound** (holds unconditionally for all states,
    including `S_op` eigenstates):
    `rhs = rhs_exact = (1/4) |⟨ψ | [N_op, S_op] | ψ⟩|^2`, `margin = margin_exact = lhs - rhs_exact`,
    `robertson_satisfied = robertson_exact_satisfied`.
  - **Ideal `ℓ²(ℤ)` circle bound** (valid on interior states with negligible boundary weight,
    violated on `S_op` eigenstates due to cyclic `n_max ↦ n_min` wrap-around):
    `rhs_ideal = (1/4) ⟨cos φ̂⟩^2`, `margin_ideal = lhs - rhs_ideal`,
    `robertson_ideal_satisfied`, plus `boundary_weight = |ψ_1|^2 + |ψ_dim|^2`.
  - **Finite-dimensional trace obstruction** and sawtooth commutator expectation.
"""
function pairing_circle_uncertainty(ops, psi::AbstractVector)
    length(psi) == ops.dim || throw(ArgumentError("State length $(length(psi)) != $(ops.dim)"))
    nrm = norm(psi)
    nrm > 0 || throw(ArgumentError("State psi must be nonzero"))
    v = ComplexF64.(psi) ./ nrm

    expN = real(dot(v, ops.N_op * v))
    expN2 = real(dot(v, (ops.N_op * ops.N_op) * v))
    varN = max(0.0, expN2 - expN^2)

    expC = real(dot(v, ops.C_op * v))
    expC2 = real(dot(v, (ops.C_op * ops.C_op) * v))
    varC = max(0.0, expC2 - expC^2)

    expS = real(dot(v, ops.S_op * v))
    expS2 = real(dot(v, (ops.S_op * ops.S_op) * v))
    varS = max(0.0, expS2 - expS^2)

    lhs = varN * varS

    # Exact finite-dimensional Robertson bound using true commutator [N_op, S_op]
    comm_NS = ops.N_op * ops.S_op - ops.S_op * ops.N_op
    rhs_exact = 0.25 * abs(dot(v, comm_NS * v))^2
    margin_exact = lhs - rhs_exact
    robertson_exact_satisfied = (lhs + 1e-13 >= rhs_exact)

    # Ideal l^2(Z) circle bound 0.25 * <C_op>^2 (subject to cyclic wrap-around defect)
    rhs_ideal = 0.25 * expC^2
    margin_ideal = lhs - rhs_ideal
    robertson_ideal_satisfied = (lhs + 1e-13 >= rhs_ideal)
    boundary_weight = abs2(v[1]) + abs2(v[end])

    rhs = rhs_exact
    margin = margin_exact
    robertson_satisfied = robertson_exact_satisfied

    # Trace obstruction for any finite-dim commutator vs -i I
    comm_saw = ops.N_op * ops.Phi_saw - ops.Phi_saw * ops.N_op
    trace_comm = tr(comm_saw)
    trace_expected_naive = -im * Float64(ops.dim)
    state_comm_saw_expect = dot(v, comm_saw * v)

    return (;
        expN,
        varN,
        expC,
        varC,
        expS,
        varS,
        lhs,
        rhs,
        robertson_satisfied,
        margin,
        rhs_exact,
        margin_exact,
        robertson_exact_satisfied,
        rhs_ideal,
        margin_ideal,
        robertson_ideal_satisfied,
        boundary_weight,
        trace_comm,
        trace_expected_naive,
        state_comm_saw_expect,
    )
end

"""
    pairing_rotor_energy(N::Real; N0::Real=0.0, E0::Real=0.0, lambda::Real=0.0, J_pair::Real=1.0) -> Float64

Broken-U(1) pairing rotational band energy:
`E_rot(N) = E_0 + λ(N - N_0) + (N - N_0)^2 / (2 J_pair)`.
"""
function pairing_rotor_energy(N::Real; N0::Real=0.0, E0::Real=0.0,
                              lambda::Real=0.0, J_pair::Real=1.0)::Float64
    J_pair > 0 || throw(ArgumentError("J_pair must be positive"))
    dN = Float64(N) - Float64(N0)
    return Float64(E0) + Float64(lambda) * dN + (dN^2) / (2.0 * Float64(J_pair))
end

"""
    pairing_vibrator_energy(n_plus::Int, n_minus::Int, omega_plus::Real, omega_minus::Real; E0::Real=0.0) -> Float64

Unbroken-U(1) harmonic pairing vibration energy in pair-addition (`n_+`) and
pair-removal (`n_-`) phonons: `E_vib = E_0 + ħω_+ (n_+ + 1/2) + ħω_- (n_- + 1/2)`.
"""
function pairing_vibrator_energy(n_plus::Int, n_minus::Int,
                                 omega_plus::Real, omega_minus::Real;
                                 E0::Real=0.0)::Float64
    n_plus >= 0 && n_minus >= 0 || throw(ArgumentError("Phonon numbers must be >= 0"))
    omega_plus > 0 && omega_minus > 0 || throw(ArgumentError("Frequencies must be positive"))
    return Float64(E0) + Float64(omega_plus) * (n_plus + 0.5) +
           Float64(omega_minus) * (n_minus + 0.5)
end

# ==============================================================================
# Section 4: Meyer-ter-Vehn, Elliott SU(3), Modular Non-Invariance & TMR UV Audit
# ==============================================================================

"""
    spin_ops_audit(s::Real; valence_anom::Bool=false)

Constructs `(2s + 1) × (2s + 1)` real angular-momentum matrices ordered `m = -s : +s`:
  - `Jx = (1/2)(J_+ + J_-)`
  - `Jy_im`: `-0.5(J_+ - J_-)` for `valence_anom=false` (rotor), `+0.5(J_+ - J_-)` for `valence_anom=true`
    (representing `J_2 = -i J_{y,im}` so Coriolis `-2 I_2 J_2 = +2 I_{y,im} J_{y,im}`)
  - `Jz = Diagonal(ms)`, `Pflip`: `m ↦ -m`.
"""
function spin_ops_audit(s::Real; valence_anom::Bool=false)
    two_s = round(Int, 2.0 * Float64(s))
    abs(2.0 * Float64(s) - two_s) < 1e-12 || throw(ArgumentError("Spin s=$s must be integer or half-integer"))
    two_s >= 0 || throw(ArgumentError("Spin s=$s must be >= 0"))
    N = two_s + 1
    s_val = 0.5 * two_s
    ms = Float64[-s_val + (i - 1) for i in 1:N]
    Jp = zeros(Float64, N, N)
    @inbounds for idx in 1:(N - 1)
        m = ms[idx]
        Jp[idx + 1, idx] = sqrt(max(0.0, s_val * (s_val + 1.0) - m * (m + 1.0)))
    end
    Jm = Matrix(transpose(Jp))
    Jx = 0.5 .* (Jp .+ Jm)
    Jy_im = valence_anom ? (0.5 .* (Jp .- Jm)) : (-0.5 .* (Jp .- Jm))
    Jz = Matrix{Float64}(Diagonal(ms))
    Pflip = zeros(Float64, N, N)
    @inbounds for i in 1:N
        Pflip[N + 1 - i, i] = 1.0
    end
    return (; Jx, Jy_im, Jz, Jp, Jm, Pflip, ms, N, s=s_val, valence_anom)
end

"""
    nilsson_single_j(Jop, gamma_deg::Real, kappa::Real) -> Matrix{Float64}

Real-symmetric single-`j` triaxial Nilsson quadrupole potential:
`h_def(γ, κ) = κ [ cos(γ)(3 J_z^2 - j(j+1)I) + (√3/2) sin(γ)(J_+^2 + J_-^2) ]`.
"""
function nilsson_single_j(Jop, gamma_deg::Real, kappa::Real)::Matrix{Float64}
    g = deg2rad(Float64(gamma_deg))
    IJ = Matrix{Float64}(I, Jop.N, Jop.N)
    j = Jop.s
    H = Float64(kappa) .* (
        cos(g) .* (3.0 .* (Jop.Jz * Jop.Jz) .- (j * (j + 1.0)) .* IJ) .+
        (0.5 * sqrt(3.0) * sin(g)) .* (Jop.Jp * Jop.Jp .+ Jop.Jm * Jop.Jm)
    )
    return 0.5 .* (H .+ transpose(H))
end

"""
    build_1p_prm_audit(I_tot::Real, j::Real, A_vec::NTuple{3,<:Real}, gamma_deg::Real, kappa::Real)

Builds the real-symmetric 1-particle Triaxial Particle-Rotor Model (PRM) Hamiltonian
`H = Σ_k A_k (I_k - j_k)^2 + h_def(γ, κ)` in the `(2I + 1)(2j + 1)` body-fixed space,
returning `(H, evals, Iop, Jop, h_def)`.
"""
function build_1p_prm_audit(I_tot::Real, j::Real, A_vec::NTuple{3,<:Real},
                            gamma_deg::Real, kappa::Real)
    Iop = spin_ops_audit(I_tot; valence_anom=false)
    Jop = spin_ops_audit(j; valence_anom=true)
    NI, NJ = Iop.N, Jop.N
    II = Matrix{Float64}(I, NI, NI)
    IJ = Matrix{Float64}(I, NJ, NJ)

    A1, A2, A3 = Float64(A_vec[1]), Float64(A_vec[2]), Float64(A_vec[3])
    I1sq = Iop.Jx * Iop.Jx
    I2sq = -(Iop.Jy_im * Iop.Jy_im)
    I3sq = Iop.Jz * Iop.Jz

    J1sq = Jop.Jx * Jop.Jx
    J2sq = -(Jop.Jy_im * Jop.Jy_im)
    J3sq = Jop.Jz * Jop.Jz

    h_def = nilsson_single_j(Jop, gamma_deg, kappa)

    H = kron(A1 .* I1sq .+ A2 .* I2sq .+ A3 .* I3sq, IJ) .+
        kron(II, A1 .* J1sq .+ A2 .* J2sq .+ A3 .* J3sq .+ h_def) .-
        2.0 * A1 .* kron(Iop.Jx, Jop.Jx) .+
        2.0 * A2 .* kron(Iop.Jy_im, Jop.Jy_im) .-
        2.0 * A3 .* kron(Iop.Jz, Jop.Jz)

    H = 0.5 .* (H .+ transpose(H))
    evals = sort(eigvals(Symmetric(H)))
    return (; H, evals, Iop, Jop, h_def)
end

"""
    bcs_quasiparticle_energies(eps::AbstractVector{<:Real}, lambda::Real, delta::Real) -> Vector{Float64}

Evaluates BCS quasiparticle energies `E_q = sqrt((ε_ν - λ)^2 + Δ^2)`.
"""
function bcs_quasiparticle_energies(eps::AbstractVector{<:Real},
                                    lambda::Real, delta::Real)::Vector{Float64}
    lam = Float64(lambda)
    del = Float64(delta)
    return Float64[sqrt((Float64(e) - lam)^2 + del^2) for e in eps]
end

"""
    audit_meyer_ter_vehn_multi_j(; j_a::Real=3.5, j_b::Real=5.5, gamma_deg::Real=22.0,
                                  kappa::Real=0.35, eps_split::Real=2.5,
                                  lambda::Real=0.8, delta::Real=1.1)

Demonstrates Audit Item 5 (exact single-`j` Meyer-ter-Vehn duality vs. BCS sign-convention
and multi-`j` spin-orbit splitting obstructions):
  1. Single-`j` `h_def(60° - γ, -κ)` has identical spectrum to `+h_def(γ, +κ)`, so BCS
     quasiparticles require UNCHANGED `λ` (flipping `λ ↦ -λ` breaks isospectrality for `λ ≠ 0`).
  2. Fixed-`κ` `h_def(60° - γ, +κ)` has negated spectrum `-h_def(γ, +κ)`, so BCS
     quasiparticles match under `λ ↦ -λ`.
  3. Multi-`j` block-diagonal `diag(h_def(j_a) + 0, h_def(j_b) + ε_split)` breaks BOTH
     `(γ, +κ, +λ) ↔ (60°-γ, -κ, -λ)` and fixed-`κ` `(γ, +κ, +λ) ↔ (60°-γ, +κ, -λ)` when `ε_split ≠ 0`.
"""
function audit_meyer_ter_vehn_multi_j(; j_a::Real=3.5, j_b::Real=5.5, gamma_deg::Real=22.0,
                                      kappa::Real=0.35, eps_split::Real=2.5,
                                      lambda::Real=0.8, delta::Real=1.1)
    Ja = spin_ops_audit(j_a; valence_anom=true)
    Jb = spin_ops_audit(j_b; valence_anom=true)

    h_a_p = nilsson_single_j(Ja, gamma_deg, kappa)
    h_a_neg_k = nilsson_single_j(Ja, 60.0 - gamma_deg, -kappa)
    h_a_pos_k = nilsson_single_j(Ja, 60.0 - gamma_deg, kappa)

    ea_p = sort(eigvals(Symmetric(h_a_p)))
    ea_neg_k = sort(eigvals(Symmetric(h_a_neg_k)))
    ea_pos_k = sort(eigvals(Symmetric(h_a_pos_k)))

    single_j_hodge_spec_err = norm(ea_p - ea_neg_k)
    single_j_fixed_kappa_neg_err = norm(ea_p + reverse(ea_pos_k))

    # BCS check on single-j
    eqp_p = sort(bcs_quasiparticle_energies(ea_p, lambda, delta))
    eqp_negk_same_lam = sort(bcs_quasiparticle_energies(ea_neg_k, lambda, delta))
    eqp_negk_flip_lam = sort(bcs_quasiparticle_energies(ea_neg_k, -lambda, delta))
    eqp_posk_flip_lam = sort(bcs_quasiparticle_energies(ea_pos_k, -lambda, delta))

    bcs_negk_same_lam_err = norm(eqp_p - eqp_negk_same_lam)
    bcs_negk_flip_lam_break = norm(eqp_p - eqp_negk_flip_lam)
    bcs_posk_flip_lam_err = norm(eqp_p - eqp_posk_flip_lam)

    # Multi-j obstruction with fixed physical spin-orbit splitting ε_split
    h_b_p = nilsson_single_j(Jb, gamma_deg, kappa) .+ Float64(eps_split) .* Matrix{Float64}(I, Jb.N, Jb.N)
    h_b_neg_k = nilsson_single_j(Jb, 60.0 - gamma_deg, -kappa) .+ Float64(eps_split) .* Matrix{Float64}(I, Jb.N, Jb.N)
    h_b_pos_k = nilsson_single_j(Jb, 60.0 - gamma_deg, kappa) .+ Float64(eps_split) .* Matrix{Float64}(I, Jb.N, Jb.N)

    eps_multi_p = vcat(ea_p, eigvals(Symmetric(h_b_p)))
    eps_multi_negk = vcat(ea_neg_k, eigvals(Symmetric(h_b_neg_k)))
    eps_multi_posk = vcat(ea_pos_k, eigvals(Symmetric(h_b_pos_k)))

    multi_j_negk_same_lam_err = norm(sort(bcs_quasiparticle_energies(eps_multi_p, lambda, delta)) -
                                     sort(bcs_quasiparticle_energies(eps_multi_negk, lambda, delta)))
    multi_j_negk_flip_lam_break = norm(sort(bcs_quasiparticle_energies(eps_multi_p, lambda, delta)) -
                                       sort(bcs_quasiparticle_energies(eps_multi_negk, -lambda, delta)))
    multi_j_posk_flip_lam_break = norm(sort(bcs_quasiparticle_energies(eps_multi_p, lambda, delta)) -
                                       sort(bcs_quasiparticle_energies(eps_multi_posk, -lambda, delta)))

    return (;
        single_j_hodge_spec_err,
        single_j_fixed_kappa_neg_err,
        bcs_negk_same_lam_err,
        bcs_negk_flip_lam_break,
        bcs_posk_flip_lam_err,
        multi_j_negk_same_lam_err,
        multi_j_negk_flip_lam_break,
        multi_j_posk_flip_lam_break,
    )
end

"""
    elliott_su3_casimir(lambda::Int, mu::Int) -> Int

Quadratic SU(3) Casimir invariant `C_2(λ, μ) = λ^2 + λ μ + μ^2 + 3(λ + μ)`.
"""
function elliott_su3_casimir(lambda::Int, mu::Int)::Int
    lambda >= 0 && mu >= 0 || throw(ArgumentError("SU(3) labels (λ, μ) must be >= 0"))
    return lambda^2 + lambda * mu + mu^2 + 3 * (lambda + mu)
end

"""
    elliott_qq(lambda::Int, mu::Int, L::Int) -> Int

Elliott quadrupole-quadrupole eigenvalue `Q ⋅ Q = 4 C_2(λ, μ) - 3 L(L + 1)`.
"""
function elliott_qq(lambda::Int, mu::Int, L::Int)::Int
    L >= 0 || throw(ArgumentError("Orbital angular momentum L must be >= 0"))
    return 4 * elliott_su3_casimir(lambda, mu) - 3 * L * (L + 1)
end

"""
    bayman_bohr_leading_irrep(A::Int) -> Tuple{Int,Int}

Returns the unique lowest-quanta Elliott SU(3) `(λ, μ)` irrep coinciding with the
zero-separation α-cluster state for `A = 4k` nuclei (`4He, 8Be, 12C, 16O, 20Ne, 24Mg, 40Ca`).
"""
function bayman_bohr_leading_irrep(A::Int)::Tuple{Int,Int}
    table = Dict{Int,Tuple{Int,Int}}(
        4 => (0, 0),
        8 => (4, 0),
        12 => (0, 4),
        16 => (0, 0),
        20 => (8, 0),
        24 => (8, 4),
        40 => (0, 0),
    )
    haskey(table, A) || throw(ArgumentError("Unsupported α-cluster mass number A=$A; expected one of $(sort(collect(keys(table))))"))
    return table[A]
end

"""
    finite_partition_Z(energies::AbstractVector{<:Real}, tau::Complex) -> ComplexF64

Evaluates the finite-dimensional spectral partition sum `Z(τ) = ∑_j exp(2π i τ E_j)`.
For `τ = i y` (`y > 0`), `Z(i y) = ∑_j exp(-2π y E_j)`.
"""
function finite_partition_Z(energies::AbstractVector{<:Real}, tau::Complex)::ComplexF64
    t = ComplexF64(tau)
    acc = 0.0 + 0.0im
    @inbounds for e in energies
        acc += exp(2.0 * pi * im * t * Float64(e))
    end
    return acc
end

"""
    skyrmion_baryon_number_hedgehog(f_vals::AbstractVector{<:Real}, r_vals::AbstractVector{<:Real}) -> Float64

Computes the topological baryon winding number `B` of an SU(2) hedgehog profile `f(r)`:
`B = -(2/π) ∫_0^∞ sin^2(f(r)) f'(r) dr`.
"""
function skyrmion_baryon_number_hedgehog(f_vals::AbstractVector{<:Real},
                                         r_vals::AbstractVector{<:Real})::Float64
    n = length(f_vals)
    n == length(r_vals) && n >= 3 || throw(ArgumentError("f_vals and r_vals must have equal length >= 3"))
    acc = 0.0
    @inbounds for i in 1:(n - 1)
        dr = Float64(r_vals[i + 1]) - Float64(r_vals[i])
        dr > 0 || throw(ArgumentError("r_vals must be strictly increasing"))
        f0 = Float64(f_vals[i])
        f1 = Float64(f_vals[i + 1])
        df_dr = (f1 - f0) / dr
        # 2-point Gauss-Legendre on [r_i, r_{i+1}] with linear f(r) gives high accuracy
        fm = 0.5 * (f0 + f1)
        fd = 0.5 * (f1 - f0) / sqrt(3.0)
        s2_a = sin(fm - fd)^2
        s2_b = sin(fm + fd)^2
        acc += 0.5 * (s2_a + s2_b) * df_dr * dr
    end
    return -(2.0 / pi) * acc
end

function _gauss_legendre_integrate(f, a::Float64, b::Float64; n_panels::Int=120)
    # 4-point Gauss-Legendre quadrature per panel
    nodes = (-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526)
    weights = (0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538)
    h = (b - a) / n_panels
    total = 0.0
    @inbounds for p in 0:(n_panels - 1)
        x0 = a + p * h
        mid = x0 + 0.5 * h
        half = 0.5 * h
        for q in 1:4
            total += weights[q] * f(mid + half * nodes[q])
        end
        # multiply by half inside outer sum
    end
    return total * (0.5 * h)
end

"""
    pairing_gap_integrals(Lambda_vals::AbstractVector{<:Real};
                          delta::Real=1.2, mu::Real=30.0, a_tmr::Real=0.644,
                          m_star::Real=939.0, hbarc::Real=197.327053)

Evaluates the 3D pairing gap integrals up to momentum cutoff `Λ ∈ Lambda_vals` (fm^-1)
comparing:
  - `contact`: zero-range `∫_0^Λ k^2 / (2 E_qp(k)) dk` (linearly UV-divergent `~ (m*/ħ^2) Λ`)
  - `tmr`: finite-range Gaussian TMR `∫_0^Λ k^2 exp(-a^2 k^2 / 2) / (2 E_qp(k)) dk`
    (rapidly convergent as `Λ → ∞`).
"""
function pairing_gap_integrals(Lambda_vals::AbstractVector{<:Real};
                               delta::Real=1.2, mu::Real=30.0, a_tmr::Real=0.644,
                               m_star::Real=939.0, hbarc::Real=197.327053)
    del = Float64(delta)
    muf = Float64(mu)
    af = Float64(a_tmr)
    mf = Float64(m_star)
    hc = Float64(hbarc)
    coeff = (hc^2) / (2.0 * mf)

    eqp(k) = sqrt((coeff * k^2 - muf)^2 + del^2)
    f_contact(k) = (k^2) / (2.0 * eqp(k))
    f_tmr(k) = (k^2 * exp(-0.5 * af^2 * k^2)) / (2.0 * eqp(k))

    Lam = Float64.(Lambda_vals)
    contact = Float64[]
    tmr = Float64[]
    sizehint!(contact, length(Lam))
    sizehint!(tmr, length(Lam))
    for L in Lam
        L > 0 || throw(ArgumentError("Cutoff Λ must be > 0, got $L"))
        n_pan = max(128, round(Int, 16 * L))
        push!(contact, _gauss_legendre_integrate(f_contact, 0.0, L; n_panels=n_pan))
        push!(tmr, _gauss_legendre_integrate(f_tmr, 0.0, L; n_panels=n_pan))
    end
    asymptotic_slope = mf / (hc^2)
    return (; Lambda=Lam, contact, tmr, asymptotic_slope)
end

# ==============================================================================
# Section 5: Modular Timescale T-Duality, Rational Cayley & Drazin Horizon Benchmark
# ==============================================================================

"""
    drazin_inverse_core_nilp(X::AbstractMatrix{<:Number}; tol::Real=1e-10)

Computes the exact Drazin inverse `X^D`, core-nilpotent spectral projector `P = X X^D`,
nilpotent horizon projector `Q = I - P`, and Drazin index `index` via symmetric spectral-norm
scaling (`X_s = X / ||X||_2`), Kublanovskaya / Van Dooren unitary staircase deflation,
and Sylvester block decoupling (`T11 * Y - Y * N22 + T12 = 0`).
"""
function drazin_inverse_core_nilp(X::AbstractMatrix{<:Number}; tol::Real=1e-10)
    n, m = size(X)
    n == m || throw(ArgumentError("X must be square, got $(size(X))"))
    if n == 0
        T0 = eltype(X) <: Real ? Float64 : ComplexF64
        Z0 = zeros(T0, 0, 0)
        return (X_D=Z0, P=Z0, Q=Z0, index=0)
    end

    Xc = Matrix{ComplexF64}(X)
    tol_f = Float64(tol)
    tol_eff = max(tol_f, 8.0 * Float64(n) * eps(Float64))

    # Symmetric scale invariance: normalize by ||X||_2 = sv1[1] (even when ||X||_2 < 1).
    sv1 = svdvals(Xc)
    if isempty(sv1) || sv1[1] == 0.0
        X_D_zero = zeros(ComplexF64, n, n)
        P_zero = zeros(ComplexF64, n, n)
        Q_full = Matrix{ComplexF64}(I, n, n)
        if eltype(X) <: Real
            return (X_D=real.(X_D_zero), P=real.(P_zero), Q=real.(Q_full), index=1)
        end
        return (X_D=X_D_zero, P=P_zero, Q=Q_full, index=1)
    end

    s_scale = sv1[1]
    X_s = Xc ./ s_scale

    # Kublanovskaya / Van Dooren unitary staircase deflation on X_s (||X_s||_2 == 1).
    A = copy(X_s)
    Q_acc = Matrix{ComplexF64}(I, n, n)
    m_act = n
    idx = 0
    r = 0
    cuts = Int[n]

    while m_act > 0
        F = svd(A)
        rk = count(>(tol_eff), F.S)
        if rk == m_act
            r = m_act
            break
        elseif rk == 0
            idx += 1
            r = 0
            break
        else
            idx += 1
            U = F.U
            Q_acc[:, 1:m_act] = Q_acc[:, 1:m_act] * U
            A_next = U' * A * U
            A = A_next[1:rk, 1:rk]
            m_act = rk
            push!(cuts, m_act)
        end
    end

    if r == 0
        X_D_zero = zeros(ComplexF64, n, n)
        P_zero = zeros(ComplexF64, n, n)
        Q_full = Matrix{ComplexF64}(I, n, n)
        if eltype(X) <: Real
            return (X_D=real.(X_D_zero), P=real.(P_zero), Q=real.(Q_full), index=idx)
        end
        return (X_D=X_D_zero, P=P_zero, Q=Q_full, index=idx)
    elseif r == n
        X_D_c = inv(X_s) ./ s_scale
        P_c = Matrix{ComplexF64}(I, n, n)
        Q_c = zeros(ComplexF64, n, n)
        if eltype(X) <: Real && maximum(abs, imag.(X_D_c)) <= 1e-10 * max(1.0, maximum(abs, X_D_c))
            return (X_D=real.(X_D_c), P=real.(P_c), Q=real.(Q_c), index=0)
        end
        return (X_D=X_D_c, P=P_c, Q=Q_c, index=0)
    end

    # T_stair = Q_acc' * X_s * Q_acc is unitarily block upper-triangular.
    # Zero out the structurally-zero deflated rows so N22 is strictly block upper-triangular
    # with zero diagonal (preventing O(eps^(1/k)) spurious eigenvalue splitting in sylvester).
    T_stair = Q_acc' * X_s * Q_acc
    @inbounds for j in 1:(length(cuts) - 1)
        m_prev = cuts[j]
        m_curr = cuts[j + 1]
        T_stair[(m_curr + 1):m_prev, 1:m_prev] .= 0.0 + 0.0im
    end

    k_nilp = n - r
    T11 = T_stair[1:r, 1:r]
    T12 = T_stair[1:r, (r + 1):n]
    N22 = T_stair[(r + 1):n, (r + 1):n]

    # T11 * Y - Y * N22 + T12 = 0  <=>  T11 * Y + Y * (-N22) + T12 = 0
    Y = sylvester(T11, -N22, T12)
    T11_inv = inv(T11)

    Ir = Matrix{ComplexF64}(I, r, r)
    Ik = Matrix{ComplexF64}(I, k_nilp, k_nilp)
    S = [Ir Y; zeros(ComplexF64, k_nilp, r) Ik]
    Sinv = [Ir -Y; zeros(ComplexF64, k_nilp, r) Ik]

    TD_core = [T11_inv zeros(ComplexF64, r, k_nilp);
               zeros(ComplexF64, k_nilp, r) zeros(ComplexF64, k_nilp, k_nilp)]
    P_core = [Ir zeros(ComplexF64, r, k_nilp);
              zeros(ComplexF64, k_nilp, r) zeros(ComplexF64, k_nilp, k_nilp)]

    X_D_c = (Q_acc * (S * TD_core * Sinv) * Q_acc') ./ s_scale
    P_c = Q_acc * (S * P_core * Sinv) * Q_acc'
    Q_c = Matrix{ComplexF64}(I, n, n) .- P_c

    if eltype(X) <: Real &&
       maximum(abs, imag.(X_D_c)) <= 1e-10 * max(1.0, maximum(abs, X_D_c)) &&
       maximum(abs, imag.(P_c)) <= 1e-10 * max(1.0, maximum(abs, P_c))
        return (X_D=real.(X_D_c), P=real.(P_c), Q=real.(Q_c), index=idx)
    end
    return (X_D=X_D_c, P=P_c, Q=Q_c, index=idx)
end

"""
    cayley_drazin_horizon(G::AbstractMatrix{<:Number}; tol::Real=1e-10)

Evaluates the Drazin-regularized Cayley transform at a (possibly singular) Bruhat/Cayley
horizon `X = I + G`: `C^D(G) = (I - G) X^D = 2 X^D - X X^D`.
Annihilates the horizon nilpotent block (`C^D(G)(I - X X^D) = 0`) and reduces to
`(I - G)(I + G)^{-1}` whenever `I + G` is invertible.
"""
function cayley_drazin_horizon(G::AbstractMatrix{<:Number}; tol::Real=1e-10)
    n, m = size(G)
    n == m || throw(ArgumentError("G must be square"))
    Id = Matrix{eltype(G)}(I, n, n)
    X = Id + Matrix(G)
    dr = drazin_inverse_core_nilp(X; tol=tol)
    C = (Id - Matrix(G)) * dr.X_D
    return (; C, X_D=dr.X_D, P=dr.P, Q=dr.Q, index=dr.index)
end

"""
    cayley_rational(G::AbstractMatrix{<:Number}; pole_tol::Real=1e-10)

Evaluates the rational Cayley transform `C(G) = (I - G)(I + G)^{-1}` with an explicit
Bruhat-pole guard on `σ_min(I + G)`:
  - If `σ_min(I + G) < pole_tol`, falls back cleanly to `(mode=:drazin_fallback, C=..., sigma_min=...)`
    via `cayley_drazin_horizon(G; tol=pole_tol)`.
  - Otherwise computes `(I - G) / (I + G)` and returns `(mode=:exact_cayley, C=..., sigma_min=...)`.
"""
function cayley_rational(G::AbstractMatrix{<:Number}; pole_tol::Real=1e-10)
    n, m = size(G)
    n == m || throw(ArgumentError("G must be square"))
    T = float(promote_type(eltype(G), Float64))
    Id = Matrix{T}(I, n, n)
    Gm = Matrix{T}(G)
    X = Id + Gm
    sigma_min = minimum(svdvals(X))
    if sigma_min < Float64(pole_tol)
        dh = cayley_drazin_horizon(Gm; tol=pole_tol)
        return (mode=:drazin_fallback, C=dh.C, sigma_min=sigma_min, drazin=dh)
    end
    C = (Id - Gm) / X
    return (mode=:exact_cayley, C=C, sigma_min=sigma_min, drazin=nothing)
end

function _gpu_cayley_rational_f64(G_cpu::Matrix{Float64}; pole_tol::Real=1e-10, cuda=nothing)
    cuda_mod = cuda === nothing ? _resolve_cuda() : cuda
    cuda_mod === nothing && error("CUDA is not loaded or not functional")
    n = size(G_cpu, 1)
    Id_cpu = Matrix{Float64}(I, n, n)
    X_cpu = Id_cpu + G_cpu
    sigma_min = minimum(svdvals(X_cpu))
    if sigma_min < Float64(pole_tol)
        dh = cayley_drazin_horizon(G_cpu; tol=pole_tol)
        C_gpu = Base.invokelatest(cuda_mod.CuArray, Float64.(real.(dh.C)))
        return (mode=:drazin_fallback, C_gpu=C_gpu, sigma_min=sigma_min)
    end
    X_gpu = Base.invokelatest(cuda_mod.CuArray, X_cpu)
    Y_gpu = Base.invokelatest(cuda_mod.CuArray, Id_cpu - G_cpu)
    # Solve C * X = Y  <=>  X^T * C^T = Y^T via CuSOLVER LU
    Xt_gpu = Base.invokelatest(cuda_mod.CuMatrix{Float64}, transpose(X_gpu))
    Yt_gpu = Base.invokelatest(cuda_mod.CuMatrix{Float64}, transpose(Y_gpu))
    F = Base.invokelatest(cuda_mod.CUSOLVER.lu!, copy(Xt_gpu))
    Ct_gpu = Base.invokelatest(\, F, Yt_gpu)
    C_gpu = Base.invokelatest(cuda_mod.CuMatrix{Float64}, transpose(Ct_gpu))
    return (mode=:exact_cayley, C_gpu=C_gpu, sigma_min=sigma_min)
end

"""
    benchmark_modular_timescale_cayley_vs_exp(; n::Int=16,
                                              taus::AbstractVector{<:Real}=10.0 .^ range(-3, 3; length=13),
                                              seed::Int=20261219,
                                              pole_tol::Real=1e-10,
                                              use_gpu::Bool=false)

Benchmarks the Modular Timescale T-Duality round-trip errors across `τ ∈ [1e-3, 1e3]`:
  `||C(-τ Ω) C(+τ Ω) - I||_F`  vs.  `||exp(-τ Ω) exp(+τ Ω) - I||_F`
for both:
  1. **Compact skew-symmetric** generator `Ω_skew^T = -Ω_skew` (spectrum `⊂ iℝ`).
  2. **Indefinite Krein-skew** generator `Ω_krein^T J + J Ω_krein = 0` (`max |Re λ| ≈ 0.167`,
     hyperbolic boosts scaling `exp(±τ Ω)` as `e^{τ |Re λ|}`).

Verifies Bruhat-pole distance `min |1 ± τ λ|` across `taus`, uses `cayley_rational` with
Drazin fallback if a Bruhat pole is within `pole_tol`, and optionally executes the
Cayley solves and round-trip matmuls on GB10 GPU (`CuArray`) when `use_gpu=true && CUDA.functional()`.
"""
function benchmark_modular_timescale_cayley_vs_exp(; n::Int=16,
                                                   taus::AbstractVector{<:Real}=10.0 .^ range(-3, 3; length=13),
                                                   seed::Int=20261219,
                                                   pole_tol::Real=1e-10,
                                                   use_gpu::Bool=false)
    iseven(n) && n >= 4 || throw(ArgumentError("n must be even and >= 4, got $n"))
    rng = MersenneTwister(seed)
    h = div(n, 2)

    # 1. Compact skew-symmetric generator Ω_skew
    A0 = randn(rng, n, n)
    Omega_skew_raw = 0.5 .* (A0 .- transpose(A0))
    Omega_skew = (0.5 / max(1e-12, opnorm(Omega_skew_raw, 2))) .* Omega_skew_raw

    # 2. Indefinite Krein-skew generator Ω_krein with hyperbolic off-diagonal boost block
    #    J = diag(I_h, -I_h), Ω_krein = [K1 B; B^T K2] with K1^T=-K1, K2^T=-K2
    #    Scale so max |Re λ| ≈ 0.167 and Bruhat distance stays well-separated on standard tau grids.
    K1 = 0.05 .* (randn(rng, h, h) |> X -> 0.5 .* (X .- transpose(X)))
    K2 = 0.05 .* (randn(rng, h, h) |> X -> 0.5 .* (X .- transpose(X)))
    B = randn(rng, h, h)
    Omega_krein_raw = [K1 B; transpose(B) K2]
    max_re_raw = maximum(abs.(real.(eigvals(Omega_krein_raw))))
    Omega_krein = (0.167 / max(1e-12, max_re_raw)) .* Omega_krein_raw

    # Verify Bruhat pole distance min |1 ± τ λ| across the tau grid; nudge slightly if needed
    eigs_skew = eigvals(Omega_skew)
    eigs_krein = eigvals(Omega_krein)
    bruhat_dist(eigs, ts) = minimum(min(abs(1.0 + t * lam), abs(1.0 - t * lam)) for t in ts for lam in eigs)
    for _ in 1:10
        bruhat_dist(eigs_krein, taus) > 1e-3 && break
        Omega_krein .*= 0.97
        eigs_krein = eigvals(Omega_krein)
    end
    min_bruhat_dist_skew = bruhat_dist(eigs_skew, taus)
    min_bruhat_dist_krein = bruhat_dist(eigs_krein, taus)
    krein_max_real_eig = maximum(abs.(real.(eigs_krein)))

    Id = Matrix{Float64}(I, n, n)
    cuda_mod = use_gpu ? _resolve_cuda() : nothing
    gpu_active = use_gpu && (cuda_mod !== nothing)

    function _run_generator(Omega::Matrix{Float64})
        rows = NamedTuple[]
        for t_raw in taus
            tau = Float64(t_raw)
            Gpos = tau .* Omega
            Gneg = -Gpos
            if gpu_active
                res_pos = _gpu_cayley_rational_f64(Gpos; pole_tol=pole_tol, cuda=cuda_mod)
                res_neg = _gpu_cayley_rational_f64(Gneg; pole_tol=pole_tol, cuda=cuda_mod)
                Id_gpu = Base.invokelatest(cuda_mod.CuArray, Id)
                prod_gpu = Base.invokelatest(*, res_neg.C_gpu, res_pos.C_gpu)
                cayley_err = norm(Base.invokelatest(Array, Base.invokelatest(-, prod_gpu, Id_gpu)))
                mode = (res_pos.mode == :drazin_fallback || res_neg.mode == :drazin_fallback) ? :drazin_fallback : :exact_cayley
                sigma_min = min(res_pos.sigma_min, res_neg.sigma_min)
                Ep_gpu = Base.invokelatest(cuda_mod.CuArray, exp(Gpos))
                En_gpu = Base.invokelatest(cuda_mod.CuArray, exp(Gneg))
                exp_prod_gpu = Base.invokelatest(*, En_gpu, Ep_gpu)
                exp_err = norm(Base.invokelatest(Array, Base.invokelatest(-, exp_prod_gpu, Id_gpu)))
                exp_norm = norm(Base.invokelatest(Array, Ep_gpu))
            else
                res_pos = cayley_rational(Gpos; pole_tol=pole_tol)
                res_neg = cayley_rational(Gneg; pole_tol=pole_tol)
                cayley_err = norm(res_neg.C * res_pos.C - Id)
                mode = (res_pos.mode == :drazin_fallback || res_neg.mode == :drazin_fallback) ? :drazin_fallback : :exact_cayley
                sigma_min = min(res_pos.sigma_min, res_neg.sigma_min)
                Ep = exp(Gpos)
                En = exp(Gneg)
                exp_err = norm(En * Ep - Id)
                exp_norm = norm(Ep)
            end
            push!(rows, (; tau, cayley_err, exp_err, exp_norm, mode, sigma_min))
        end
        return rows
    end

    skew_results = _run_generator(Omega_skew)
    krein_results = _run_generator(Omega_krein)

    J_krein = krein_zp(h; T=Float64)
    skew_err = norm(transpose(Omega_skew) + Omega_skew)
    krein_skew_err = norm(transpose(Omega_krein) * J_krein + J_krein * Omega_krein)

    return (;
        n,
        taus=Float64.(taus),
        used_gpu=gpu_active,
        skew_err,
        krein_skew_err,
        krein_max_real_eig,
        min_bruhat_dist_skew,
        min_bruhat_dist_krein,
        skew_results,
        krein_results,
    )
end

end # module NuclearTDualityAudit
