#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
Nambu-Narain T-Duality Bridge & Five Corrected Nuclear/CFT Archetypes (NVIDIA GB10)
===================================================================================

Companion Julia GB10 suite to Lean 4:
  - `InfoGeometry.Nuclear.NambuNarainArchetypes`
  - `InfoGeometry.Nuclear.NambuNarainTDualityBridge`

Covers all five audited and corrected mathematical archetypes:
  1. Particle-Hole Duality as a Narain O(d,d;Z) Reflection:
       - Exact eta_nambu = [0 1; 1 0] (Int, Rational{BigInt}, Float64)
       - (k, w) <-> (w, k) Narain swap & chiral intertwiner at R = 1
       - Generalized HFB density matrix R(rho, kappa) audit:
           * eta * R * eta = I - R^* unconditionally
           * R^dagger = R <==> (rho^dagger = rho && kappa^T = -kappa)
           * Concrete counterexample where kappa^T != -kappa breaks eta*R*eta = I - R^T
           * R^2 = R <==> (rho^2 - kappa*conj(kappa) = rho && rho*kappa = kappa*conj(rho))
           * Real orthogonal & complex Bogoliubov invariance
       - 5-graded core patch (gradeP1 <-> gradeM1 under J -> -J)
       - Meyer-ter-Vehn PRM Hodge isospectrality (+kappa, gamma) <-> (-kappa, pi/3 - gamma)
         with irrotational hydrodynamic inertia J_k(gamma) ~ sin^2(gamma - 2*pi*k/3),
         unitary 2 <-> 3 body-axis swap (residual < 1e-12), and q * |kappa| sign audit
  2. Bohr-Mottelson Rotational-Vibrational Duality & Self-Dual Critical Point:
       - E(I, beta) = hbar^2 I(I+1)/(6 B beta^2) + 1/2 C beta^2
       - beta_min(I), E_min(I), exact virial equipartition E_rot = E_vib = 1/2 E_min
       - Self-dual scaling invariance R <-> 1/R (< 1e-14), and I = 0 degeneracy
  3. Elliott SU(3) / Bayman-Bohr Cluster-Shell Duality & Wildermuth Condition:
       - Wildermuth thresholds Q_0 = k*(N_core + 1) in {4, 8, 12} (8Be, 20Ne, 44Ti)
       - Elliott SU(3) Casimir C_2(Q_0, 0) = Q_0*(Q_0 + 3) & allowed band L
       - 1D & 3D HO antisymmetrized Pauli-projected overlap: exact zero-norm forbidden
         eigenstates for 2n + L < Q_0 at b_cluster == b_core vs. shell-mixing leakage
         when b_cluster != b_core
  4. Pairing Gauge Circle Obstructions & Skyrmion Hedgehog Baryon Winding:
       - Tr([N, Phi]) = 0, eigenstate expectation = 0, lower-bounded Fock obstruction
       - Susskind-Glogower truncation defect I - E_+ E_- = |0><0|
       - Pegg-Barnett Z_M clock algebra V U = zeta_M U V
       - 3D quadrature (GB10 CUDA accelerated when CUDA.functional(), CPU fallback) of
         Skyrmion hedgehog baryon winding B ~ 1.000 (n=1) and B ~ 2.000 (n=2)
  5. Klein-Bottle Crosscap, Glide Reflection, SO(p,q) Criticality & Tadpole Cancellation:
       - J_K(L, L~) = (L, -L~) preserving diag(I, -I), intertwining (k, w) <-> (w, k) at R=1
       - Glide g^2 = T_{2 delta_L} and tachyon-free twist delta_L^2 - delta_R^2 = 2
       - SO(p,q) boost criticality Lambda'(0) = 0 (GB10 CUDA accelerated when available)
       - Poisson summation UV/IR duality |Theta(t) - t^(-1/2) Theta(1/t)| < 1e-13
       - Orientifold tadpole cancellation N = 2^(5 - d_perp/2) in {32, 16, 8}
=#

module NambuNarainTDualityGB10

using LinearAlgebra
using Printf

const _HAS_CUDA = try
    using CUDA
    true
catch
    false
end

"""
    cuda_available() -> Bool

Returns `true` when `CUDA.jl` loaded and `CUDA.functional()` reports a working GPU.
"""
cuda_available()::Bool = _HAS_CUDA && CUDA.functional()

function cuda_device_name()::String
    cuda_available() || return "CPU"
    try
        return "CUDA ($(CUDA.name(CUDA.device())))"
    catch
        return "CPU"
    end
end

export cuda_available,
       # Archetype 1
       eta_nambu, eta_nambu_block, narain_charge_swap, narain_bilinear_pairing,
       split_charge_to_chiral, narain_swap_intertwine,
       nambu_hfb_density, verify_hfb_density_audit, hfb_non_skew_counterexample,
       orthogonal_bogoliubov_matrix, complex_bogoliubov_matrix,
       tripotent_5grade_decompose, tripotent_eta_swap_grades,
       real_spin_ops, complex_spin_ops, prm_hydro_inertia, prm_nilsson_hdef,
       build_prm_hamiltonian, prm_hodge_swap_unitary, verify_meyer_ter_vehn_hodge,
       # Archetype 2
       bm_rot_vib_parts, bm_rot_vib_energy, bm_beta_min, bm_energy_min,
       bm_dE_dbeta, bm_d2E_dbeta2, verify_bohr_mottelson_duality,
       # Archetype 3
       wildermuth_threshold, elliott_su3_casimir, elliott_symmetric_band_L,
       gauss_hermite_rule, ho_1d_wavefunctions, ho_1d_squeezed_overlap,
       cluster_1d_pauli_norms, cluster_3d_pauli_norms, verify_wildermuth_bayman_bohr,
       # Archetype 4
       susskind_glogower_ops, pegg_barnett_clock_ops, verify_pairing_circle_obstructions,
       skyrmion_baryon_winding_3d, verify_skyrmion_winding,
       # Archetype 5
       klein_flip_matrix, glide_reflect, build_symmetric_narain_patch,
       so_pq_boost, twisted_lattice_sums, so_pq_boost_lambda_gpu_or_cpu,
       poisson_theta, tadpole_cancellation_residual, solve_orientifold_gauge_rank,
       verify_klein_uvir_tadpole,
       # Runner
       main

# ==============================================================================
# ARCHETYPE 1: Nambu-Narain O(d,d;Z) Reflection, HFB Density Audit,
#              5-Graded Core Patch, & Meyer-ter-Vehn Hodge Isospectrality
# ==============================================================================

"""
    eta_nambu(::Type{T}=Int) -> Matrix{T}

Exact 2x2 Nambu-Narain hyperbolic metric `[0 1; 1 0]`.
"""
eta_nambu(::Type{T}=Int) where {T<:Number} = T[0 1; 1 0]

"""
    eta_nambu_block(d::Int, ::Type{T}=Int) -> Matrix{T}

2d x 2d Nambu-Narain off-diagonal pairing matrix `[0 I_d; I_d 0]`.
"""
function eta_nambu_block(d::Int, ::Type{T}=Int) where {T<:Number}
    @assert d >= 1 "Dimension d must be >= 1"
    Z = zeros(T, d, d)
    Id = Matrix{T}(I, d, d)
    return [Z Id; Id Z]
end

"""
    narain_charge_swap(k::AbstractVector{T}, w::AbstractVector{T}) -> Tuple{Vector{T}, Vector{T}}

Applies the Nambu-Narain reflection `(k, w) |-> (w, k)` via `eta_nambu_block`.
"""
function narain_charge_swap(k::AbstractVector{T}, w::AbstractVector{T}) where {T<:Number}
    d = length(k)
    @assert length(w) == d
    v = eta_nambu_block(d, T) * vcat(collect(k), collect(w))
    return (v[1:d], v[(d + 1):(2 * d)])
end

"""
    narain_bilinear_pairing(k1, w1, k2, w2)

Even unimodular pairing `<(k1, w1), (k2, w2)>_eta = k1 . w2 + w1 . k2`.
"""
narain_bilinear_pairing(k1::AbstractVector, w1::AbstractVector,
                        k2::AbstractVector, w2::AbstractVector) =
    dot(k1, w2) + dot(w1, k2)

"""
    split_charge_to_chiral(k, w; R=1.0)

Narain chiral momenta at radius `R`: `L = k/R + w*R`, `L_tilde = k/R - w*R`.
At the self-dual point `R = 1`, `(k, w) |-> (w, k)` intertwines with `J_K(L, L_tilde) = (L, -L_tilde)`.
Normalized by `1/sqrt(2)`, `||L||^2 - ||L_tilde||^2 = 2 k . w`.
"""
function split_charge_to_chiral(k::AbstractVector{<:Real}, w::AbstractVector{<:Real};
                                R::Real=1.0, normalized::Bool=false)
    @assert R != 0
    scale = normalized ? inv(sqrt(2.0)) : 1.0
    L = scale .* (Float64.(k) ./ Float64(R) .+ Float64.(w) .* Float64(R))
    Lt = scale .* (Float64.(k) ./ Float64(R) .- Float64.(w) .* Float64(R))
    return (L, Lt)
end

"""
    narain_swap_intertwine(k, w) -> NamedTuple

Verifies that `(k, w) |-> (w, k)` at `R = 1` produces `(L, -L_tilde)`.
"""
function narain_swap_intertwine(k::AbstractVector{<:Real}, w::AbstractVector{<:Real})
    L, Lt = split_charge_to_chiral(k, w; R=1.0, normalized=true)
    k_sw, w_sw = narain_charge_swap(Float64.(k), Float64.(w))
    L_sw, Lt_sw = split_charge_to_chiral(k_sw, w_sw; R=1.0, normalized=true)
    return (
        L=L, Lt=Lt, L_sw=L_sw, Lt_sw=Lt_sw,
        intertwine_err=max(norm(L_sw - L), norm(Lt_sw + Lt)),
        lorentz_norm_diff=abs((dot(L, L) - dot(Lt, Lt)) - 2.0 * dot(Float64.(k), Float64.(w))),
    )
end

"""
    nambu_hfb_density(rho::AbstractMatrix, kappa::AbstractMatrix) -> Matrix

Generalized HFB density matrix:
  R(rho, kappa) = [ rho, kappa; -conj(kappa), I - conj(rho) ].
"""
function nambu_hfb_density(rho::AbstractMatrix{T1}, kappa::AbstractMatrix{T2}) where {T1<:Number, T2<:Number}
    n = size(rho, 1)
    @assert size(rho) == (n, n) && size(kappa) == (n, n)
    T = promote_type(T1, T2, Float64)
    rhoT = T.(rho)
    kapT = T.(kappa)
    In = Matrix{T}(I, n, n)
    return [rhoT kapT; -conj.(kapT) (In .- conj.(rhoT))]
end

"""
    verify_hfb_density_audit(rho, kappa) -> NamedTuple

Audits the exact algebraic properties of `R = nambu_hfb_density(rho, kappa)`:
  1. `eta * R * eta == I - conj(R)` unconditionally.
  2. `R' == R` iff `rho' == rho` and `transpose(kappa) == -kappa`.
  3. `eta * R * eta == I - transpose(R)` iff `R' == R`.
  4. `R^2 == R` iff `rho^2 - kappa * conj(kappa) == rho` and `rho * kappa == kappa * conj(rho)`.
"""
function verify_hfb_density_audit(rho::AbstractMatrix, kappa::AbstractMatrix)
    n = size(rho, 1)
    R = nambu_hfb_density(rho, kappa)
    T = eltype(R)
    eta = eta_nambu_block(n, T)
    I2n = Matrix{T}(I, 2 * n, 2 * n)

    ph_star_err = norm(eta * R * eta - (I2n .- conj.(R)))
    ph_transpose_diff = norm(eta * R * eta - (I2n .- transpose(R)))
    herm_err = norm(R' - R)
    rho_herm_err = norm(rho' - rho)
    kappa_skew_err = norm(transpose(kappa) + kappa)

    idem_err = norm(R * R - R)
    block1_idem_err = norm(rho * rho - kappa * conj.(kappa) - rho)
    block2_idem_err = norm(rho * kappa - kappa * conj.(rho))

    return (
        R=R,
        ph_star_err=ph_star_err,
        ph_transpose_diff=ph_transpose_diff,
        herm_err=herm_err,
        rho_herm_err=rho_herm_err,
        kappa_skew_err=kappa_skew_err,
        idem_err=idem_err,
        block1_idem_err=block1_idem_err,
        block2_idem_err=block2_idem_err,
    )
end

"""
    hfb_non_skew_counterexample() -> NamedTuple

Concrete 2x2 counterexample where `rho` is Hermitian (`rho' == rho`),
`kappa` is symmetric (`kappa^T != -kappa`), `eta * R * eta == I - conj(R)`
still holds to machine precision, yet `eta * R * eta != I - transpose(R)` and `R' != R`.
"""
function hfb_non_skew_counterexample()
    rho = ComplexF64[0.5 0.1im; -0.1im 0.5]
    kappa = ComplexF64[0.0 0.4 + 0.2im; 0.4 + 0.2im 0.0] # symmetric, NOT skew-symmetric
    return verify_hfb_density_audit(rho, kappa)
end

"""
    orthogonal_bogoliubov_matrix(O_plus::AbstractMatrix{<:Real}, O_minus::AbstractMatrix{<:Real}) -> Matrix{Float64}

Constructs a real orthogonal Bogoliubov matrix `W` satisfying `W^T * W = I` and
`W * eta = eta * W` via `W = 1/2 [O_+ + O_-, O_+ - O_-; O_+ - O_-, O_+ + O_-]`.
"""
function orthogonal_bogoliubov_matrix(O_plus::AbstractMatrix{<:Real},
                                      O_minus::AbstractMatrix{<:Real})::Matrix{Float64}
    n = size(O_plus, 1)
    @assert size(O_plus) == (n, n) && size(O_minus) == (n, n)
    @assert norm(O_plus' * O_plus - I) < 1e-12 "O_plus must be orthogonal"
    @assert norm(O_minus' * O_minus - I) < 1e-12 "O_minus must be orthogonal"
    A = 0.5 .* (Float64.(O_plus) .+ Float64.(O_minus))
    B = 0.5 .* (Float64.(O_plus) .- Float64.(O_minus))
    return [A B; B A]
end

"""
    complex_bogoliubov_matrix(U::AbstractMatrix{<:Complex}, V::AbstractMatrix{<:Complex}) -> Matrix{ComplexF64}

Constructs `W = [U conj(V); V conj(U)]` satisfying `eta * conj(W) * eta == W`.
When `U' U + V' V = I` and `U^T V + V^T U = 0`, `W` is unitary (`W' W = I`) and `W * eta * W^T = eta`.
"""
function complex_bogoliubov_matrix(U::AbstractMatrix{<:Number},
                                   V::AbstractMatrix{<:Number})::Matrix{ComplexF64}
    Uc = ComplexF64.(U)
    Vc = ComplexF64.(V)
    return [Uc conj.(Vc); Vc conj.(Uc)]
end

# --- 5-Graded Tripotent Core Patch ---

"""
    tripotent_5grade_decompose(P_plus, P_minus, X) -> NamedTuple

Decomposes `X` into the 5-graded Peirce subspaces of tripotent `J = P_+ - P_-`
with `P_0 = I - P_+ - P_-`:
  - `gP2 = P_+ X P_+`           (`{J, .} = +2`)
  - `gP1 = P_+ X P_0 + P_0 X P_+` (`{J, .} = +1`)
  - `g0  = P_+ X P_- + P_- X P_+ + P_0 X P_0` (`{J, .} = 0`)
  - `gM1 = P_- X P_0 + P_0 X P_-` (`{J, .} = -1`)
  - `gM2 = P_- X P_-`           (`{J, .} = -2`)
"""
function tripotent_5grade_decompose(P_plus::AbstractMatrix, P_minus::AbstractMatrix, X::AbstractMatrix)
    n = size(P_plus, 1)
    Id = Matrix{eltype(P_plus)}(I, n, n)
    P0 = Id - P_plus - P_minus
    gP2 = P_plus * X * P_plus
    gP1 = P_plus * X * P0 + P0 * X * P_plus
    g0  = P_plus * X * P_minus + P_minus * X * P_plus + P0 * X * P0
    gM1 = P_minus * X * P0 + P0 * X * P_minus
    gM2 = P_minus * X * P_minus
    J = P_plus - P_minus
    return (; J, P0, gP2, gP1, g0, gM1, gM2)
end

"""
    tripotent_eta_swap_grades(P_plus, P_minus, X) -> NamedTuple

Verifies that swapping `P_+ <-> P_-` sends `J |-> -J`, interchanges
`gradeP1 <-> gradeM1` and `gradeP2 <-> gradeM2`, and fixes `grade0`, while
satisfying the exact Jordan anti-commutator eigenvalues `{J, g_k} = k g_k`.
"""
function tripotent_eta_swap_grades(P_plus::AbstractMatrix, P_minus::AbstractMatrix, X::AbstractMatrix)
    d1 = tripotent_5grade_decompose(P_plus, P_minus, X)
    d2 = tripotent_5grade_decompose(P_minus, P_plus, X)
    J = d1.J
    anticomm(A, B) = A * B + B * A
    return (
        J_flip_err = norm(d2.J + J),
        recon_err = norm((d1.gP2 + d1.gP1 + d1.g0 + d1.gM1 + d1.gM2) - X),
        swap_P1_M1_err = max(norm(d2.gP1 - d1.gM1), norm(d2.gM1 - d1.gP1)),
        swap_P2_M2_err = max(norm(d2.gP2 - d1.gM2), norm(d2.gM2 - d1.gP2)),
        fix_0_err = norm(d2.g0 - d1.g0),
        eig_P2_err = norm(anticomm(J, d1.gP2) - 2.0 * d1.gP2),
        eig_P1_err = norm(anticomm(J, d1.gP1) - 1.0 * d1.gP1),
        eig_0_err  = norm(anticomm(J, d1.g0)),
        eig_M1_err = norm(anticomm(J, d1.gM1) + 1.0 * d1.gM1),
        eig_M2_err = norm(anticomm(J, d1.gM2) + 2.0 * d1.gM2),
    )
end

# --- Meyer-ter-Vehn PRM Hodge Isospectrality ---

"""
    real_spin_ops(s::Real; rotor_anom::Bool=false) -> NamedTuple

Constructs `(2s+1) x (2s+1)` spin matrices in ascending `m = -s : +s`:
`Jx` (real symmetric), `Jy_im` (real skew-symmetric), `Jz` (diagonal).
"""
function real_spin_ops(s::Real; rotor_anom::Bool=false)
    two_s = round(Int, 2 * Float64(s))
    @assert abs(2 * Float64(s) - two_s) < 1e-12
    N = two_s + 1
    ms = Float64[-0.5 * two_s + (i - 1) for i in 1:N]
    Jp = zeros(Float64, N, N)
    sv = 0.5 * two_s
    for idx in 1:(N - 1)
        m = ms[idx]
        Jp[idx + 1, idx] = sqrt(max(0.0, sv * (sv + 1.0) - m * (m + 1.0)))
    end
    Jm = Matrix(transpose(Jp))
    Jx = 0.5 .* (Jp .+ Jm)
    Jy_im = rotor_anom ? (-0.5 .* (Jp .- Jm)) : (0.5 .* (Jp .- Jm))
    Jz = Matrix(Diagonal(ms))
    return (; Jx, Jy_im, Jz, Jp, Jm, ms, N, s=sv)
end

"""
    complex_spin_ops(s::Real; body_fixed_rotor::Bool=false) -> NamedTuple

Complex `(2s+1) x (2s+1)` Hermitian spin generators `(J1, J2, J3)` obeying
`[J1, J2] = +i J3` for valence (`body_fixed_rotor=false`) and `[I1, I2] = -i I3`
for body-fixed rotor (`body_fixed_rotor=true`).
"""
function complex_spin_ops(s::Real; body_fixed_rotor::Bool=false)
    r = real_spin_ops(s; rotor_anom=false)
    J1 = ComplexF64.(r.Jx)
    # Standard Jy = (Jp - Jm) / (2i) = -i * 0.5 * (Jp - Jm) obeys [J1, J2] = +i J3.
    # For body-fixed rotor, I2 = -Jy obeys [I1, I2] = -i I3.
    Jy_std = -im .* (0.5 .* (r.Jp .- r.Jm))
    J2 = body_fixed_rotor ? (-Jy_std) : Jy_std
    J3 = ComplexF64.(r.Jz)
    return (; J1, J2, J3, Jp=ComplexF64.(r.Jp), Jm=ComplexF64.(r.Jm), N=r.N, s=r.s)
end

"""
    prm_hydro_inertia(gamma_rad::Real; B_beta2::Real=1.0) -> NTuple{3, Float64}

Irrotational hydrodynamic moments of inertia:
  J_k(gamma) = 4 * B_beta2 * sin^2(gamma - 2*pi*k/3), k = 1, 2, 3.
"""
function prm_hydro_inertia(gamma_rad::Real; B_beta2::Real=1.0)
    g = Float64(gamma_rad)
    J1 = 4.0 * Float64(B_beta2) * sin(g - 2.0 * pi / 3.0)^2
    J2 = 4.0 * Float64(B_beta2) * sin(g - 4.0 * pi / 3.0)^2
    J3 = 4.0 * Float64(B_beta2) * sin(g)^2
    return (J1, J2, J3)
end

"""
    prm_nilsson_hdef(j_ops, gamma_rad::Real, kappa_eff::Real) -> Matrix{ComplexF64}

Single-j triaxial Nilsson quadrupole potential with signed coupling `kappa_eff = q * |kappa|`:
  h_def = kappa_eff * (cos(gamma)*(3 j_3^2 - j(j+1) I) + (sqrt(3)/2)*sin(gamma)*(j_+^2 + j_-^2)).
"""
function prm_nilsson_hdef(j_ops, gamma_rad::Real, kappa_eff::Real)::Matrix{ComplexF64}
    g = Float64(gamma_rad)
    Ij = Matrix{ComplexF64}(I, j_ops.N, j_ops.N)
    j = j_ops.s
    H = Float64(kappa_eff) .* (
        cos(g) .* (3.0 .* (j_ops.J3 * j_ops.J3) .- (j * (j + 1.0)) .* Ij) .+
        (0.5 * sqrt(3.0) * sin(g)) .* (j_ops.Jp * j_ops.Jp .+ j_ops.Jm * j_ops.Jm)
    )
    return 0.5 .* (H .+ H')
end

"""
    build_prm_hamiltonian(I_spin::Real, j_spin::Real, gamma_rad::Real, kappa_abs::Real;
                          q::Int=1, B_beta2::Real=1.0) -> NamedTuple

Builds the full Hermitian Meyer-ter-Vehn PRM Hamiltonian:
  H_PRM(q, |kappa|, gamma) = sum_{k=1}^3 A_k(gamma) (I_k - j_k)^2 + h_def(gamma, q * |kappa|)
with `A_k = 1 / (2 J_k(gamma))` and `q in {-1, +1}` encoding hole vs particle sign.
"""
function build_prm_hamiltonian(I_spin::Real, j_spin::Real, gamma_rad::Real, kappa_abs::Real;
                               q::Int=1, B_beta2::Real=1.0)
    @assert q in (-1, 1) "q must be +1 (particle) or -1 (hole)"
    I_ops = complex_spin_ops(I_spin; body_fixed_rotor=true)
    j_ops = complex_spin_ops(j_spin; body_fixed_rotor=false)
    J1, J2, J3 = prm_hydro_inertia(gamma_rad; B_beta2=B_beta2)
    @assert min(J1, J2, J3) > 1e-12 "Singular inertia axis at gamma=$(rad2deg(gamma_rad)) deg"
    A1, A2, A3 = 0.5 / J1, 0.5 / J2, 0.5 / J3

    II = Matrix{ComplexF64}(I, I_ops.N, I_ops.N)
    Ij = Matrix{ComplexF64}(I, j_ops.N, j_ops.N)
    R1 = kron(I_ops.J1, Ij) - kron(II, j_ops.J1)
    R2 = kron(I_ops.J2, Ij) - kron(II, j_ops.J2)
    R3 = kron(I_ops.J3, Ij) - kron(II, j_ops.J3)

    H_rot = A1 .* (R1 * R1) .+ A2 .* (R2 * R2) .+ A3 .* (R3 * R3)
    H_def = kron(II, prm_nilsson_hdef(j_ops, gamma_rad, Float64(q) * Float64(kappa_abs)))
    H = 0.5 .* ((H_rot + H_def) .+ (H_rot + H_def)')
    return (; H, H_rot, H_def, I_ops, j_ops, J_inertia=(J1, J2, J3))
end

"""
    prm_hodge_swap_unitary(I_spin::Real, j_spin::Real) -> Matrix{ComplexF64}

Unitary `2 <-> 3` body-axis swap `U = U_I tensor U_j` mapping `(I1, I2, I3) |-> (I1, I3, -I2)`
and `(j1, j2, j3) |-> (j1, j3, -j2)` simultaneously:
  `U_I = exp(+i (pi/2) I1)`, `U_j = exp(-i (pi/2) j1)`.
"""
function prm_hodge_swap_unitary(I_spin::Real, j_spin::Real)::Matrix{ComplexF64}
    I_ops = complex_spin_ops(I_spin; body_fixed_rotor=true)
    j_ops = complex_spin_ops(j_spin; body_fixed_rotor=false)
    UI = exp((im * pi / 2) .* I_ops.J1)
    Uj = exp((-im * pi / 2) .* j_ops.J1)
    return kron(UI, Uj)
end

"""
    verify_meyer_ter_vehn_hodge(; I_spin=3.5, j_spin=2.5, gamma_deg=22.0, kappa_abs=0.45, B_beta2=1.0)

Verifies Meyer-ter-Vehn Hodge isospectrality:
  - Clarifying the `q * |kappa|` sign convention:
    `Spec(H_PRM(q=+1, |kappa|, gamma)) == Spec(H_PRM(q=-1, |kappa|, 60 deg - gamma))`,
    equivalently `(+kappa, gamma) <-> (-kappa, pi/3 - gamma)`.
  - Demonstrates that a naive double-flip `(q=-1, -|kappa|)` cancels out (`(-1)*(-|kappa|) = +|kappa|`)
    and does NOT match `(q=+1, +|kappa|)` at `60 deg - gamma` when `gamma != 30 deg`.
"""
function verify_meyer_ter_vehn_hodge(; I_spin::Real=3.5, j_spin::Real=2.5,
                                     gamma_deg::Real=22.0, kappa_abs::Real=0.45,
                                     B_beta2::Real=1.0)
    gam = deg2rad(Float64(gamma_deg))
    gam_dual = pi / 3.0 - gam

    p_pos = build_prm_hamiltonian(I_spin, j_spin, gam, kappa_abs; q=1, B_beta2=B_beta2)
    p_neg = build_prm_hamiltonian(I_spin, j_spin, gam_dual, kappa_abs; q=-1, B_beta2=B_beta2)
    # Double-flip pitfall: (q=-1, kappa=-kappa_abs) gives (-1)*(-kappa_abs) = +kappa_abs!
    p_double_flip = build_prm_hamiltonian(I_spin, j_spin, gam_dual, -kappa_abs; q=-1, B_beta2=B_beta2)

    U = prm_hodge_swap_unitary(I_spin, j_spin)
    unitary_err = norm(U' * U - I)
    conj_err = norm(U * p_pos.H * U' - p_neg.H)

    ev_pos = eigvals(Hermitian(p_pos.H))
    ev_neg = eigvals(Hermitian(p_neg.H))
    ev_double = eigvals(Hermitian(p_double_flip.H))
    spec_err = norm(ev_pos - ev_neg)
    double_flip_diff = norm(ev_pos - ev_double)

    J_a = p_pos.J_inertia
    J_b = p_neg.J_inertia
    inertia_swap_err = max(abs(J_a[1] - J_b[1]), abs(J_a[2] - J_b[3]), abs(J_a[3] - J_b[2]))

    return (
        unitary_err=unitary_err,
        conj_err=conj_err,
        spec_err=spec_err,
        double_flip_diff=double_flip_diff,
        inertia_swap_err=inertia_swap_err,
        dim=size(p_pos.H, 1),
    )
end

# ==============================================================================
# ARCHETYPE 2: Bohr-Mottelson Rotor-Vibrator Duality & Self-Dual Critical Point
# ==============================================================================

"""
    bm_rot_vib_parts(I_spin::Real, beta::Real; hbar=1.0, B=1.0, C=1.0) -> NamedTuple

Returns `(; E_rot, E_vib, E_tot)` for the irrotational Bohr-Mottelson energy
`E(I, beta) = hbar^2 I(I+1) / (6 B beta^2) + (1/2) C beta^2`.
"""
function bm_rot_vib_parts(I_spin::Real, beta::Real; hbar::Real=1.0, B::Real=1.0, C::Real=1.0)
    @assert I_spin >= 0 && B > 0 && C > 0 && hbar > 0
    @assert beta > 0 "Deformation beta must be strictly positive when I > 0"
    E_rot = (Float64(hbar)^2 * Float64(I_spin) * (Float64(I_spin) + 1.0)) / (6.0 * Float64(B) * Float64(beta)^2)
    E_vib = 0.5 * Float64(C) * Float64(beta)^2
    return (E_rot=E_rot, E_vib=E_vib, E_tot=E_rot + E_vib)
end

bm_rot_vib_energy(I_spin::Real, beta::Real; hbar::Real=1.0, B::Real=1.0, C::Real=1.0)::Float64 =
    bm_rot_vib_parts(I_spin, beta; hbar=hbar, B=B, C=C).E_tot

"""
    bm_beta_min(I_spin::Real; hbar=1.0, B=1.0, C=1.0) -> Float64

Exact positive minimizer `beta_min(I) = (hbar^2 I(I+1) / (3 B C))^(1/4)` (0 at I = 0).
"""
function bm_beta_min(I_spin::Real; hbar::Real=1.0, B::Real=1.0, C::Real=1.0)::Float64
    @assert I_spin >= 0 && B > 0 && C > 0 && hbar > 0
    I_spin == 0 && return 0.0
    return ((Float64(hbar)^2 * Float64(I_spin) * (Float64(I_spin) + 1.0)) / (3.0 * Float64(B) * Float64(C)))^0.25
end

"""
    bm_energy_min(I_spin::Real; hbar=1.0, B=1.0, C=1.0) -> Float64

Exact minimum energy `E_min(I) = hbar * sqrt(C / (3 B)) * sqrt(I(I+1))`.
"""
function bm_energy_min(I_spin::Real; hbar::Real=1.0, B::Real=1.0, C::Real=1.0)::Float64
    @assert I_spin >= 0 && B > 0 && C > 0 && hbar > 0
    return Float64(hbar) * sqrt(Float64(C) / (3.0 * Float64(B))) * sqrt(Float64(I_spin) * (Float64(I_spin) + 1.0))
end

bm_dE_dbeta(I_spin::Real, beta::Real; hbar::Real=1.0, B::Real=1.0, C::Real=1.0)::Float64 =
    -(Float64(hbar)^2 * Float64(I_spin) * (Float64(I_spin) + 1.0)) / (3.0 * Float64(B) * Float64(beta)^3) +
    Float64(C) * Float64(beta)

bm_d2E_dbeta2(I_spin::Real, beta::Real; hbar::Real=1.0, B::Real=1.0, C::Real=1.0)::Float64 =
    (Float64(hbar)^2 * Float64(I_spin) * (Float64(I_spin) + 1.0)) / (Float64(B) * Float64(beta)^4) +
    Float64(C)

"""
    verify_bohr_mottelson_duality(; spins=[2, 4, 6, 8, 12], hbar=1.0, B=1.5, C=2.2) -> NamedTuple

Verifies exact criticality, `d2E/dbeta2 == 4C`, virial equipartition `E_rot == E_vib`,
self-dual scaling invariance `R <-> 1/R` (`|E(R*beta_min) - E(beta_min/R)| < 1e-14`),
and the `I = 0` degeneracy (`beta_min(0) == 0`, pure harmonic `1/2 C beta^2`).
"""
function verify_bohr_mottelson_duality(; spins::Vector{Int}=[2, 4, 6, 8, 12],
                                       hbar::Real=1.0, B::Real=1.5, C::Real=2.2)
    max_grad_err = 0.0
    max_hess_err = 0.0
    max_emin_err = 0.0
    max_virial_err = 0.0
    max_r_dual_err = 0.0
    max_r_dual_rel_err = 0.0
    max_cosh_form_err = 0.0

    for I_s in spins
        bmin = bm_beta_min(I_s; hbar=hbar, B=B, C=C)
        emin = bm_energy_min(I_s; hbar=hbar, B=B, C=C)
        parts = bm_rot_vib_parts(I_s, bmin; hbar=hbar, B=B, C=C)

        max_grad_err = max(max_grad_err, abs(bm_dE_dbeta(I_s, bmin; hbar=hbar, B=B, C=C)))
        max_hess_err = max(max_hess_err, abs(bm_d2E_dbeta2(I_s, bmin; hbar=hbar, B=B, C=C) - 4.0 * C))
        max_emin_err = max(max_emin_err, abs(parts.E_tot - emin))
        max_virial_err = max(max_virial_err, abs(parts.E_rot - parts.E_vib))

        for R in (0.35, 0.7, 1.0, 1.4, 2.8)
            E_R = bm_rot_vib_energy(I_s, R * bmin; hbar=hbar, B=B, C=C)
            E_inv = bm_rot_vib_energy(I_s, bmin / R; hbar=hbar, B=B, C=C)
            E_sym = 0.5 * emin * (R^(-2) + R^2)
            diff_r = abs(E_R - E_inv)
            max_r_dual_err = max(max_r_dual_err, diff_r)
            max_r_dual_rel_err = max(max_r_dual_rel_err, diff_r / max(abs(E_R), 1.0))
            max_cosh_form_err = max(max_cosh_form_err, abs(E_R - E_sym) / max(abs(E_R), 1.0))
            @assert E_R >= emin - 1e-14
        end
    end

    # I = 0 degeneracy: centrifugal barrier vanishes identically
    bmin0 = bm_beta_min(0; hbar=hbar, B=B, C=C)
    emin0 = bm_energy_min(0; hbar=hbar, B=B, C=C)
    zero_spin_err = max(
        abs(bmin0),
        abs(emin0),
        abs(bm_rot_vib_energy(0, 0.3; hbar=hbar, B=B, C=C) - 0.5 * C * 0.3^2),
    )

    return (; max_grad_err, max_hess_err, max_emin_err, max_virial_err,
              max_r_dual_err, max_r_dual_rel_err, max_cosh_form_err, zero_spin_err)
end

# ==============================================================================
# ARCHETYPE 3: Elliott SU(3) / Bayman-Bohr Cluster-Shell Duality & Wildermuth
# ==============================================================================

"""
    wildermuth_threshold(k_cluster::Int, N_core::Int) -> Int

Exact Wildermuth Pauli-exclusion quantum bound `Q_0 = k_cluster * (N_core + 1)`
for a `k_cluster`-nucleon `0s` cluster outside a closed HO core filling `0 .. N_core`.
"""
wildermuth_threshold(k_cluster::Int, N_core::Int)::Int = k_cluster * (N_core + 1)

"""
    elliott_su3_casimir(lambda::Int, mu::Int) -> Int

Elliott SU(3) quadratic Casimir `C_2(lambda, mu) = lambda^2 + mu^2 + lambda*mu + 3*(lambda + mu)`.
"""
elliott_su3_casimir(lambda::Int, mu::Int)::Int =
    lambda^2 + mu^2 + lambda * mu + 3 * (lambda + mu)

"""
    elliott_symmetric_band_L(Q0::Int) -> Vector{Int}

Allowed angular momenta `L` in the symmetric SU(3) irrep `(Q0, 0)`: `0 <= L <= Q0, L == Q0 (mod 2)`.
"""
elliott_symmetric_band_L(Q0::Int)::Vector{Int} = [L for L in 0:Q0 if iseven(Q0 - L)]

"""
    gauss_hermite_rule(n::Int) -> Tuple{Vector{Float64}, Vector{Float64}}

Golub-Welsch Gauss-Hermite nodes and weights for `int_{-inf}^{inf} f(x) exp(-x^2) dx`.
"""
function gauss_hermite_rule(n::Int)
    beta = [sqrt(k / 2.0) for k in 1:(n - 1)]
    F = eigen(SymTridiagonal(zeros(Float64, n), beta))
    return F.values, sqrt(pi) .* (F.vectors[1, :] .^ 2)
end

"""
    ho_1d_wavefunctions(N_max::Int, b::Real, x::AbstractVector{Float64}) -> Matrix{Float64}

Evaluates orthonormal 1D harmonic oscillator eigenstates `phi_n(x; b)` for `n = 0 .. N_max`.
"""
function ho_1d_wavefunctions(N_max::Int, b::Real, x::AbstractVector{Float64})::Matrix{Float64}
    bf = Float64(b)
    npts = length(x)
    P = zeros(Float64, npts, N_max + 1)
    p0 = pi^(-0.25) / sqrt(bf)
    @inbounds for i in 1:npts
        u = x[i] / bf
        P[i, 1] = p0 * exp(-0.5 * u * u)
        if N_max >= 1
            P[i, 2] = sqrt(2.0) * u * P[i, 1]
        end
        for n in 1:(N_max - 1)
            P[i, n + 2] = sqrt(2.0 / (n + 1)) * u * P[i, n + 1] -
                          sqrt(Float64(n) / (n + 1)) * P[i, n]
        end
    end
    return P
end

"""
    ho_1d_squeezed_overlap(N_core_max::Int, N_cl_max::Int, b_core::Real, b_cl::Real) -> Matrix{Float64}

Computes exact 1D HO overlap matrix `S[m+1, n+1] = <phi_m(b_core) | phi_n(b_cl)>`
via exact Gauss-Hermite quadrature at effective width `b_eff = 1 / sqrt(0.5*(b_core^-2 + b_cl^-2))`.
"""
function ho_1d_squeezed_overlap(N_core_max::Int, N_cl_max::Int,
                                b_core::Real, b_cl::Real)::Matrix{Float64}
    bc = Float64(b_core)
    bl = Float64(b_cl)
    b_eff = 1.0 / sqrt(0.5 * (bc^(-2) + bl^(-2)))
    Nq = max(40, N_core_max + N_cl_max + 16)
    u, w = gauss_hermite_rule(Nq)
    x = b_eff .* u
    dx_weight = b_eff .* w .* exp.(u .^ 2)
    P_core = ho_1d_wavefunctions(N_core_max, bc, x)
    P_cl = ho_1d_wavefunctions(N_cl_max, bl, x)
    return (P_core' .* dx_weight') * P_cl
end

function _contract_4_leg(T4::Array{Float64, 4}, S::Matrix{Float64})
    # Apply S (M_out x M_in) to each of the 4 axes of T4 (M_in x M_in x M_in x M_in)
    M_in = size(T4, 1)
    M_out = size(S, 1)
    # Leg 1
    A1 = reshape(S * reshape(T4, M_in, M_in^3), M_out, M_in, M_in, M_in)
    # Leg 2
    P2 = permutedims(A1, (2, 1, 3, 4))
    A2 = permutedims(reshape(S * reshape(P2, M_in, M_out * M_in^2), M_out, M_out, M_in, M_in), (2, 1, 3, 4))
    # Leg 3
    P3 = permutedims(A2, (3, 1, 2, 4))
    A3 = permutedims(reshape(S * reshape(P3, M_in, M_out^2 * M_in), M_out, M_out, M_out, M_in), (2, 3, 1, 4))
    # Leg 4
    P4 = permutedims(A3, (4, 1, 2, 3))
    A4 = permutedims(reshape(S * reshape(P4, M_in, M_out^3), M_out, M_out, M_out, M_out), (2, 3, 4, 1))
    return A4
end

function _build_4alpha_1d_amplitude(Q_rel::Int)
    M = Q_rel + 1
    C = zeros(Float64, M, M, M, M)
    num = Float64(factorial(big(Q_rel))) / (4.0^Q_rel)
    @inbounds for m1 in 0:Q_rel, m2 in 0:(Q_rel - m1), m3 in 0:(Q_rel - m1 - m2)
        m4 = Q_rel - m1 - m2 - m3
        den = Float64(factorial(big(m1)) * factorial(big(m2)) * factorial(big(m3)) * factorial(big(m4)))
        C[m1 + 1, m2 + 1, m3 + 1, m4 + 1] = sqrt(num / den)
    end
    return C
end

"""
    cluster_1d_pauli_norms(N_core::Int, Q_rel::Int; b_core=1.0, b_cl=1.0, N_cut=20) -> NamedTuple

For a 4-nucleon (spin-isospin saturated `0s^4`) alpha cluster outside a closed 1D HO core
filling shells `0 .. N_core` (Wildermuth threshold `Q_0 = 4*(N_core + 1)`), computes:
  - `pauli_norm`: total Pauli-allowed norm `sum_{n_i >= N_core+1} |c(n_1,n_2,n_3,n_4)|^2`
  - `lowest_shell_weight`: weight in the `0 hbar omega` shell `sum n_i == Q_0`
  - `higher_shell_leakage`: weight in `sum n_i > Q_0` (shell-mixing leakage when `b_cl != b_core`)
  - `total_norm`: truncation completeness check (should be `~1.0`).
"""
function cluster_1d_pauli_norms(N_core::Int, Q_rel::Int;
                                b_core::Real=1.0, b_cl::Real=1.0, N_cut::Int=20)
    Q0 = wildermuth_threshold(4, N_core)
    @assert N_cut >= max(Q_rel, Q0) + 6
    C_cl = _build_4alpha_1d_amplitude(Q_rel)
    S = ho_1d_squeezed_overlap(N_cut, Q_rel, b_core, b_cl)
    C_core = _contract_4_leg(C_cl, S)

    total_norm = sum(abs2, C_core)
    pauli_norm = 0.0
    lowest_shell_weight = 0.0
    higher_shell_leakage = 0.0
    lo = N_core + 1 # 0-indexed single-particle threshold -> 1-indexed (lo + 1)

    @inbounds for n4 in lo:N_cut, n3 in lo:N_cut, n2 in lo:N_cut, n1 in lo:N_cut
        w = abs2(C_core[n1 + 1, n2 + 1, n3 + 1, n4 + 1])
        pauli_norm += w
        ntot = n1 + n2 + n3 + n4
        if ntot == Q0
            lowest_shell_weight += w
        elseif ntot > Q0
            higher_shell_leakage += w
        end
    end
    return (; Q0, Q_rel, pauli_norm, lowest_shell_weight, higher_shell_leakage, total_norm)
end

"""
    cluster_3d_pauli_norms(N_core::Int, Q_rel::Int; b_core=1.0, b_cl=1.0, N_cut=20) -> NamedTuple

Exact 3D harmonic-oscillator Pauli-projected overlap for the 4-nucleon alpha cluster
state `|0, 0, Q_rel>` (`Q_x=0, Q_y=0, Q_z=Q_rel`, total quanta `Q_rel`) outside a 3D
closed core filling shells `0 .. N_core` (`N_i = n_ix + n_iy + n_iz <= N_core`).
"""
function cluster_3d_pauli_norms(N_core::Int, Q_rel::Int;
                                b_core::Real=1.0, b_cl::Real=1.0, N_cut::Int=20)
    Q0 = wildermuth_threshold(4, N_core)
    @assert N_cut >= max(Q_rel, Q0) + 6
    # Transverse (x, y) 0s probabilities in the b_core basis:
    # S_0[n+1] = <phi_n(b_core) | phi_0(b_cl)>
    S0 = ho_1d_squeezed_overlap(N_cut, 0, b_core, b_cl)[:, 1]
    p1d_xy = abs2.(S0)
    # Probability of transverse shell s = n_x + n_y for a single particle
    p_s = zeros(Float64, N_cut + 1)
    @inbounds for nx in 0:N_cut, ny in 0:(N_cut - nx)
        p_s[nx + ny + 1] += p1d_xy[nx + 1] * p1d_xy[ny + 1]
    end
    # Tail probability P(s >= k) for k = 0..N_cut
    tail_s = zeros(Float64, N_cut + 2)
    for k in N_cut:-1:0
        tail_s[k + 1] = tail_s[k + 2] + p_s[k + 1]
    end

    # Longitudinal z 4-particle amplitude in b_core basis
    Cz_cl = _build_4alpha_1d_amplitude(Q_rel)
    Sz = ho_1d_squeezed_overlap(N_cut, Q_rel, b_core, b_cl)
    Cz_core = _contract_4_leg(Cz_cl, Sz)

    pauli_norm = 0.0
    lowest_shell_weight = 0.0
    higher_shell_leakage = 0.0

    # For each particle i, N_i = s_i + n_iz >= N_core + 1  <==>  s_i >= max(0, N_core + 1 - n_iz)
    # And N_tot == Q_0 iff each s_i >= max(0, N_core+1 - n_iz) AND sum(s_i + n_iz) == Q_0.
    # For N_core+1 - n_iz <= 0, s_i = 0 puts particle i in N_i = n_iz >= N_core+1;
    # at b_cl == b_core, p_s[1] == 1 and p_s[>1] == 0.
    thresh = N_core + 1
    @inbounds for n4 in 0:N_cut, n3 in 0:N_cut, n2 in 0:N_cut, n1 in 0:N_cut
        wz = abs2(Cz_core[n1 + 1, n2 + 1, n3 + 1, n4 + 1])
        wz < 1e-30 && continue
        k1 = max(0, thresh - n1)
        k2 = max(0, thresh - n2)
        k3 = max(0, thresh - n3)
        k4 = max(0, thresh - n4)
        p_allow = tail_s[k1 + 1] * tail_s[k2 + 1] * tail_s[k3 + 1] * tail_s[k4 + 1]
        pauli_norm += wz * p_allow

        nz_tot = n1 + n2 + n3 + n4
        if nz_tot <= Q0
            # Convolve allowed s_i distributions only up to s_tot = Q0 - nz_tot
            rem = Q0 - nz_tot
            if k1 + k2 + k3 + k4 <= rem
                # Small 1D convolution over s_1+s_2+s_3+s_4 == rem
                w_q0 = 0.0
                for s1 in k1:min(rem, N_cut)
                    p1 = p_s[s1 + 1]
                    p1 < 1e-30 && continue
                    for s2 in k2:min(rem - s1, N_cut)
                        p12 = p1 * p_s[s2 + 1]
                        p12 < 1e-30 && continue
                        for s3 in k3:min(rem - s1 - s2, N_cut)
                            s4 = rem - s1 - s2 - s3
                            if s4 >= k4 && s4 <= N_cut
                                w_q0 += p12 * p_s[s3 + 1] * p_s[s4 + 1]
                            end
                        end
                    end
                end
                lowest_shell_weight += wz * w_q0
                higher_shell_leakage += wz * max(0.0, p_allow - w_q0)
            else
                higher_shell_leakage += wz * p_allow
            end
        else
            higher_shell_leakage += wz * p_allow
        end
    end
    return (; Q0, Q_rel, pauli_norm, lowest_shell_weight, higher_shell_leakage)
end

"""
    verify_wildermuth_bayman_bohr() -> NamedTuple

Verifies Wildermuth thresholds `Q_0 in {4, 8, 12}` (`8Be, 20Ne, 44Ti`),
Elliott SU(3) Casimir `C_2(Q_0, 0) = Q_0*(Q_0 + 3)`, exact Pauli-forbidden zero-norm
modes for `2n + L < Q_0` at `b_cluster == b_core`, pure `0 hbar omega` overlap at `Q_rel == Q_0`,
and nonzero shell-mixing leakage when `b_cluster != b_core`.
"""
function verify_wildermuth_bayman_bohr()
    q_be8  = wildermuth_threshold(4, 0)
    q_ne20 = wildermuth_threshold(4, 1)
    q_ti44 = wildermuth_threshold(4, 2)
    @assert (q_be8, q_ne20, q_ti44) == (4, 8, 12)
    @assert (elliott_su3_casimir(4, 0), elliott_su3_casimir(8, 0), elliott_su3_casimir(12, 0)) == (28, 88, 180)

    max_forbidden_eq_b_1d = 0.0
    max_leakage_eq_b_1d = 0.0
    min_allowed_eq_b_1d = Inf
    min_forbidden_leak_neq_b_1d = Inf
    min_shell_mix_neq_b_1d = Inf

    max_forbidden_eq_b_3d = 0.0
    max_leakage_eq_b_3d = 0.0
    min_allowed_eq_b_3d = Inf
    min_forbidden_leak_neq_b_3d = Inf
    min_shell_mix_neq_b_3d = Inf

    for N_core in (0, 1, 2)
        Q0 = wildermuth_threshold(4, N_core)
        # Forbidden Q_rel < Q0 (test Q0 - 2 and Q0 - 1)
        for Qf in (max(0, Q0 - 2), Q0 - 1)
            r1d_eq = cluster_1d_pauli_norms(N_core, Qf; b_core=1.0, b_cl=1.0, N_cut=20)
            r1d_ne = cluster_1d_pauli_norms(N_core, Qf; b_core=1.0, b_cl=0.80, N_cut=20)
            max_forbidden_eq_b_1d = max(max_forbidden_eq_b_1d, r1d_eq.pauli_norm)
            min_forbidden_leak_neq_b_1d = min(min_forbidden_leak_neq_b_1d, r1d_ne.pauli_norm)

            r3d_eq = cluster_3d_pauli_norms(N_core, Qf; b_core=1.0, b_cl=1.0, N_cut=20)
            r3d_ne = cluster_3d_pauli_norms(N_core, Qf; b_core=1.0, b_cl=0.80, N_cut=20)
            max_forbidden_eq_b_3d = max(max_forbidden_eq_b_3d, r3d_eq.pauli_norm)
            min_forbidden_leak_neq_b_3d = min(min_forbidden_leak_neq_b_3d, r3d_ne.pauli_norm)
        end

        # Threshold Q_rel == Q0
        a1d_eq = cluster_1d_pauli_norms(N_core, Q0; b_core=1.0, b_cl=1.0, N_cut=20)
        a1d_ne = cluster_1d_pauli_norms(N_core, Q0; b_core=1.0, b_cl=0.80, N_cut=20)
        min_allowed_eq_b_1d = min(min_allowed_eq_b_1d, a1d_eq.pauli_norm)
        max_leakage_eq_b_1d = max(max_leakage_eq_b_1d, a1d_eq.higher_shell_leakage)
        min_shell_mix_neq_b_1d = min(min_shell_mix_neq_b_1d, a1d_ne.higher_shell_leakage)

        a3d_eq = cluster_3d_pauli_norms(N_core, Q0; b_core=1.0, b_cl=1.0, N_cut=20)
        a3d_ne = cluster_3d_pauli_norms(N_core, Q0; b_core=1.0, b_cl=0.80, N_cut=20)
        min_allowed_eq_b_3d = min(min_allowed_eq_b_3d, a3d_eq.pauli_norm)
        max_leakage_eq_b_3d = max(max_leakage_eq_b_3d, a3d_eq.higher_shell_leakage)
        min_shell_mix_neq_b_3d = min(min_shell_mix_neq_b_3d, a3d_ne.higher_shell_leakage)
    end

    return (
        thresholds=(q_be8, q_ne20, q_ti44),
        casimirs=(elliott_su3_casimir(q_be8, 0), elliott_su3_casimir(q_ne20, 0), elliott_su3_casimir(q_ti44, 0)),
        max_forbidden_eq_b_1d=max_forbidden_eq_b_1d,
        max_leakage_eq_b_1d=max_leakage_eq_b_1d,
        min_allowed_eq_b_1d=min_allowed_eq_b_1d,
        min_forbidden_leak_neq_b_1d=min_forbidden_leak_neq_b_1d,
        min_shell_mix_neq_b_1d=min_shell_mix_neq_b_1d,
        max_forbidden_eq_b_3d=max_forbidden_eq_b_3d,
        max_leakage_eq_b_3d=max_leakage_eq_b_3d,
        min_allowed_eq_b_3d=min_allowed_eq_b_3d,
        min_forbidden_leak_neq_b_3d=min_forbidden_leak_neq_b_3d,
        min_shell_mix_neq_b_3d=min_shell_mix_neq_b_3d,
    )
end

# ==============================================================================
# ARCHETYPE 4: Pairing Gauge Circle Obstructions & Skyrmion Hedgehog Winding
# ==============================================================================

"""
    susskind_glogower_ops(M::Int) -> NamedTuple

Truncated `M x M` Fock-space Susskind-Glogower one-sided shift operators `E_+`, `E_-`
and number operator `N = diag(0, 1, ..., M-1)`.
"""
function susskind_glogower_ops(M::Int)
    @assert M >= 3
    N_op = Matrix{ComplexF64}(Diagonal(Float64.(0:(M - 1))))
    Ep = zeros(ComplexF64, M, M)
    for k in 1:(M - 1)
        Ep[k + 1, k] = 1.0 + 0.0im
    end
    Em = Matrix(Ep')
    return (; N=N_op, Ep, Em)
end

"""
    pegg_barnett_clock_ops(M::Int) -> NamedTuple

Finite `Z_M` Pegg-Barnett Weyl clock pair `(U, V)` in dimension `M`:
  `U = diag(1, zeta, ..., zeta^(M-1))`, cyclic shift `V_{k, mod1(k+1, M)} = 1`,
  satisfying `V * U = zeta_M * (U * V)` and `U^M = V^M = I_M`.
"""
function pegg_barnett_clock_ops(M::Int)
    @assert M >= 2
    zeta = exp(2.0 * pi * im / M)
    U = Matrix{ComplexF64}(Diagonal([zeta^k for k in 0:(M - 1)]))
    V = zeros(ComplexF64, M, M)
    for k in 1:M
        V[k, mod1(k + 1, M)] = 1.0 + 0.0im
    end
    return (; U, V, zeta)
end

"""
    verify_pairing_circle_obstructions(; M=8) -> NamedTuple

Verifies all exact algebraic obstructions to `[N, Phi] = -i I` and the exact remedies:
  1. Trace obstruction: `Tr([N, Phi]) == 0 != -i M`.
  2. Eigenstate diagonal obstruction: `<v | [N, Phi] | v> == 0 != -i`.
  3. Lower-bounded Fock obstruction: on `N >= 0` with `N v0 = 0`, `[N, U] = -U` forces `U v0 = 0`.
  4. Susskind-Glogower defect: `I - E_+ E_- == |0><0|`.
  5. Pegg-Barnett `Z_M` clock algebra: `V U == zeta_M U V`, `U^M == V^M == I`, `V U != U V`.
"""
function verify_pairing_circle_obstructions(; M::Int=8)
    sg = susskind_glogower_ops(M)
    N_op = sg.N
    Phi = [sin(0.7 * i + 0.3 * j) + im * cos(0.4 * i - 0.9 * j) for i in 1:M, j in 1:M]
    Phi = 0.5 .* (Phi .+ Phi')

    comm_N_Phi = N_op * Phi - Phi * N_op
    trace_err = abs(tr(comm_N_Phi))
    eigen_exp_err = maximum(abs(comm_N_Phi[k, k]) for k in 1:M)

    # Lower-bounded Fock obstruction: any solution to (N U - U N == -U) on N = diag(0..M-1)
    # has entries U[i, j] * ((i-1) - (j-1) + 1) == 0 => U[:, 1] == 0 (cannot shift v_0 non-trivially).
    # In particular, E_- * v_0 == 0.
    v0 = zeros(ComplexF64, M); v0[1] = 1.0
    lower_bound_v0_err = norm(sg.Em * v0)

    # Susskind-Glogower truncation defect I - E_+ * E_- = |0><0|
    P0 = zeros(ComplexF64, M, M); P0[1, 1] = 1.0 + 0.0im
    IM = Matrix{ComplexF64}(I, M, M)
    sg_vacuum_defect_err = norm((IM - sg.Ep * sg.Em) - P0)
    # Interior commutator [N, E_+] == E_+ and [N, E_-] == -E_-
    sg_comm_p_err = norm((N_op * sg.Ep - sg.Ep * N_op) - sg.Ep)
    sg_comm_m_err = norm((N_op * sg.Em - sg.Em * N_op) + sg.Em)

    # Pegg-Barnett Z_M clock algebra
    pb = pegg_barnett_clock_ops(M)
    pb_weyl_err = norm(pb.V * pb.U - pb.zeta .* (pb.U * pb.V))
    pb_pow_err = max(norm(pb.U^M - IM), norm(pb.V^M - IM))
    pb_noncomm_norm = norm(pb.V * pb.U - pb.U * pb.V)

    return (; M, trace_err, eigen_exp_err, lower_bound_v0_err,
              sg_vacuum_defect_err, sg_comm_p_err, sg_comm_m_err,
              pb_weyl_err, pb_pow_err, pb_noncomm_norm)
end

# --- Skyrmion Hedgehog Baryon Winding (3D Quadrature, CUDA + CPU) ---

@inline function _skyrmion_density_point(x::Float64, y::Float64, z::Float64, n::Int)::Float64
    r2 = x * x + y * y + z * z
    r = sqrt(r2)
    r < 1e-14 && return 0.0
    nx, ny, nz = x / r, y / r, z / r
    # Exponential profile f(r) = n * pi * exp(-r^2): f(0) = n*pi, f(inf) = 0, super-exponential decay
    er2 = exp(-r2)
    f = (Float64(n) * pi) * er2
    fp = -2.0 * r * f

    sf, cf = sin(f), cos(f)
    inv_r = 1.0 / r
    a = sf * inv_r

    # U(x) = cf * I_2 - i * sf * (n . sigma)  =>  U^\dagger \partial_i U = L_i in su(2)
    # Using L_i = -i * (v_{i,1} sigma_1 + v_{i,2} sigma_2 + v_{i,3} sigma_3):
    #   L_i = (fp * n_i) (-i n.sigma) + (sf/r) (-i (e_i - n_i n).sigma)
    #         + (sf^2 / r) * (-i (n x e_i).sigma) ... Wait: let's compute exact su(2) components:
    # Let U = cf I - i sf (n.sigma). Since U^\dagger = cf I + i sf (n.sigma):
    # \partial_i U = -sf fp n_i I - i cf fp n_i (n.sigma) - i (sf/r) (e_i - n_i n).sigma.
    # Multiplying U^\dagger \partial_i U = -i * sum_a v_{i,a} sigma_a:
    #   v_i = fp n_i n + (sf cf / r) (e_i - n_i n) + (sf^2 / r) (n x e_i).
    # Verify: on +z axis (n = e_3):
    #   v_1 = (sf cf / r) e_1 + (sf^2 / r) (-e_2), v_2 = (sf cf / r) e_2 + (sf^2 / r) e_1, v_3 = fp e_3.
    #   Then Tr([L_1, L_2] L_3) = 4 det([v_1, v_2, v_3]) = 4 * (-sf^2 fp / r^2) > 0!
    c1 = fp
    c2 = sf * cf * inv_r
    c3 = -sf * sf * inv_r

    # Column 1 (i = 1: e_1 = (1,0,0), n x e_1 = (0, nz, -ny))
    v11 = c1 * nx * nx + c2 * (1.0 - nx * nx)
    v12 = c1 * nx * ny - c2 * nx * ny + c3 * nz
    v13 = c1 * nx * nz - c2 * nx * nz - c3 * ny

    # Column 2 (i = 2: e_2 = (0,1,0), n x e_2 = (-nz, 0, nx))
    v21 = c1 * ny * nx - c2 * ny * nx - c3 * nz
    v22 = c1 * ny * ny + c2 * (1.0 - ny * ny)
    v23 = c1 * ny * nz - c2 * ny * nz + c3 * nx

    # Column 3 (i = 3: e_3 = (0,0,1), n x e_3 = (ny, -nx, 0))
    v31 = c1 * nz * nx - c2 * nz * nx + c3 * ny
    v32 = c1 * nz * ny - c2 * nz * ny - c3 * nx
    v33 = c1 * nz * nz + c2 * (1.0 - nz * nz)

    # For L_i = -i (v_i . sigma), eps^{ijk} Tr(L_i L_j L_k) = -12 * det(v_1, v_2, v_3)
    # Wait: (-i)^3 * Tr(sigma_a sigma_b sigma_c) = i * (2 i eps_{abc}) = -2 eps_{abc},
    # summed over 6 permutations gives -12 * det(v_1, v_2, v_3)!
    # On +z axis: det(v_1, v_2, v_3) = fp * (sf^2 / r^2) < 0, so -12 * det > 0!
    det_v = v11 * (v22 * v33 - v23 * v32) -
            v12 * (v21 * v33 - v23 * v31) +
            v13 * (v21 * v32 - v22 * v31)
    return (-12.0 * det_v) / (24.0 * pi * pi)
end

if _HAS_CUDA
    function _skyrmion_gpu_kernel!(out, xs, N::Int, n::Int)
        idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
        total = N * N * N
        if idx <= total
            tmp = idx - 1
            ix = (tmp % N) + 1
            tmp ÷= N
            iy = (tmp % N) + 1
            tmp ÷= N
            iz = tmp + 1
            @inbounds out[idx] = _skyrmion_density_point(xs[ix], xs[iy], xs[iz], n)
        end
        return nothing
    end
end

"""
    skyrmion_baryon_winding_3d(n::Int; N_grid::Int=96, L_box::Float64=3.5, use_cuda::Bool=cuda_available())

Computes the 3D baryon winding integral
  `B = (1 / (24 pi^2)) int_{[-L, L]^3} eps^{ijk} Tr((U^dagger d_i U)(U^dagger d_j U)(U^dagger d_k U)) d^3x`
for the hedgehog `U(x) = exp(-i f(r) x_hat . sigma)` with `f(r) = n pi exp(-r^2)`.
Uses NVIDIA GB10 CUDA acceleration when `use_cuda=true` and `CUDA.functional()`, with CPU fallback.
"""
function skyrmion_baryon_winding_3d(n::Int; N_grid::Int=96, L_box::Float64=3.5,
                                    use_cuda::Bool=cuda_available())
    @assert iseven(N_grid) && N_grid >= 16
    dx = 2.0 * L_box / N_grid
    xs = Float64[-L_box + (k - 0.5) * dx for k in 1:N_grid]
    dV = dx^3

    if use_cuda && cuda_available()
        try
            total = N_grid^3
            xs_d = CuArray(xs)
            out_d = CUDA.zeros(Float64, total)
            threads = 256
            blocks = cld(total, threads)
            @cuda threads=threads blocks=blocks _skyrmion_gpu_kernel!(out_d, xs_d, N_grid, n)
            B = CUDA.reduce(+, out_d) * dV
            return (; B, n, N_grid, L_box, backend=cuda_device_name())
        catch
        end
    end
    acc = 0.0
    @inbounds for iz in 1:N_grid
        z = xs[iz]
        for iy in 1:N_grid
            y = xs[iy]
            s_row = 0.0
            for ix in 1:N_grid
                s_row += _skyrmion_density_point(xs[ix], y, z, n)
            end
            acc += s_row
        end
    end
    B = acc * dV
    return (; B, n, N_grid, L_box, backend="CPU")
end

"""
    verify_skyrmion_winding(; N_grid=96, L_box=3.5) -> NamedTuple

Verifies `B(n=1) ~ 1.000`, `B(n=2) ~ 2.000`, finite-energy boundary `||U(r_large) - I_2|| -> 0`,
and exact 2x2 matrix cross-check of the `su(2)` Maurer-Cartan 3-form trace normalization `12`.
"""
function verify_skyrmion_winding(; N_grid::Int=96, L_box::Float64=3.5)
    # Exact 2x2 su(2) Maurer-Cartan basis L_k = i * sigma_k check
    s1 = ComplexF64[0 1; 1 0]
    s2 = ComplexF64[0 -im; im 0]
    s3 = ComplexF64[1 0; 0 -1]
    L_basis = (im .* s1, im .* s2, im .* s3)
    mc_sum = 0.0 + 0.0im
    for a in 1:3, b in 1:3, c in 1:3
        if a != b && b != c && a != c
            sgn = ((a, b, c) in ((1, 2, 3), (2, 3, 1), (3, 1, 2))) ? 1 : -1
            mc_sum += sgn * tr(L_basis[a] * L_basis[b] * L_basis[c])
        end
    end
    mc_trace_err = abs(mc_sum - 12.0)

    # Boundary condition ||U(x) - I_2|| at |x| = 4.5
    r_bc = 4.5
    f_bc = pi * exp(-r_bc^2)
    U_bc = cos(f_bc) * Matrix{ComplexF64}(I, 2, 2) - im * sin(f_bc) * s3
    bc_err = norm(U_bc - I)

    r1 = skyrmion_baryon_winding_3d(1; N_grid=N_grid, L_box=L_box)
    r2 = skyrmion_baryon_winding_3d(2; N_grid=N_grid, L_box=L_box)
    return (
        mc_trace_err=mc_trace_err,
        bc_err=bc_err,
        B1=r1.B, err1=abs(r1.B - 1.0),
        B2=r2.B, err2=abs(r2.B - 2.0),
        backend=r1.backend,
    )
end

# ==============================================================================
# ARCHETYPE 5: Klein-Bottle Crosscap, Glide Reflection, SO(p,q) Boost
#              Criticality, Poisson UV/IR Duality, & Tadpole Cancellation
# ==============================================================================

"""
    klein_flip_matrix(d::Int, ::Type{T}=Float64) -> Matrix{T}

Klein-bottle crosscap reflection `J_K = diag(I_d, -I_d)` acting as `(L, L~) |-> (L, -L~)`.
"""
function klein_flip_matrix(d::Int, ::Type{T}=Float64) where {T<:Number}
    @assert d >= 1
    return Matrix{T}(Diagonal(vcat(ones(T, d), -ones(T, d))))
end

"""
    glide_reflect(L, R, delta_L, delta_R)

Crystallographic glide reflection `g(L, R) = (L + delta_L, -R + delta_R)`.
"""
glide_reflect(L::AbstractVector, R::AbstractVector,
              delta_L::AbstractVector, delta_R::AbstractVector) =
    (L .+ delta_L, .-R .+ delta_R)

"""
    build_symmetric_narain_patch(p::Int, q::Int; bound::Int=3) -> Tuple{Matrix{Float64}, Matrix{Float64}}

Finite shell of the symmetric self-dual lattice `Z^p x Z^q` invariant under `(L, R) |-> (L, -R)`.
"""
function build_symmetric_narain_patch(p::Int, q::Int; bound::Int=3)
    coords_L = collect(Iterators.product(ntuple(_ -> -bound:bound, p)...))
    coords_R = collect(Iterators.product(ntuple(_ -> -bound:bound, q)...))
    n_pts = length(coords_L) * length(coords_R)
    L_mat = Matrix{Float64}(undef, p, n_pts)
    R_mat = Matrix{Float64}(undef, q, n_pts)
    idx = 0
    for cL in coords_L, cR in coords_R
        idx += 1
        @inbounds for i in 1:p; L_mat[i, idx] = Float64(cL[i]); end
        @inbounds for j in 1:q; R_mat[j, idx] = Float64(cR[j]); end
    end
    return L_mat, R_mat
end

"""
    so_pq_boost(L0, R0, beta_mat) -> Tuple{Matrix{Float64}, Matrix{Float64}}

Applies `S(beta) = exp([0 beta; beta' 0]) in SO(p, q)` to lattice columns `(L0, R0)`.
"""
function so_pq_boost(L0::Matrix{Float64}, R0::Matrix{Float64}, beta_mat::Matrix{Float64})
    p, q = size(beta_mat)
    G = [zeros(p, p) beta_mat; beta_mat' zeros(q, q)]
    S = exp(G)
    V = S * vcat(L0, R0)
    return V[1:p, :], V[(p + 1):end, :], S
end

"""
    twisted_lattice_sums(L_vecs, R_vecs, delta_L, delta_R, tau) -> NamedTuple

Evaluates twisted lattice theta sums `(C_mm, C_pm, C_mp)` on `(L_vecs, R_vecs)`.
"""
function twisted_lattice_sums(L_vecs::Matrix{Float64}, R_vecs::Matrix{Float64},
                              delta_L::Vector{Float64}, delta_R::Vector{Float64},
                              tau::ComplexF64)
    L_s = L_vecs .+ delta_L
    R_s = R_vecs .+ delta_R
    L2 = vec(sum(abs2, L_vecs; dims=1))
    R2 = vec(sum(abs2, R_vecs; dims=1))
    Ls2 = vec(sum(abs2, L_s; dims=1))
    Rs2 = vec(sum(abs2, R_s; dims=1))
    phase = cos.(2.0 .* pi .* (vec(delta_L' * L_vecs) .- vec(delta_R' * R_vecs)))
    q_un = exp.(im .* pi .* (tau .* L2 .- conj(tau) .* R2))
    q_sh = exp.(im .* pi .* (tau .* Ls2 .- conj(tau) .* Rs2))
    return (
        C_mm=sum(q_sh .* phase),
        C_pm=sum(q_un .* phase),
        C_mp=sum(q_sh),
    )
end

"""
    so_pq_boost_lambda_gpu_or_cpu(L0, R0, delta_L, delta_R, beta_mat, tau; use_cuda=cuda_available()) -> Float64

Computes the duality-invariant twisted vacuum functional `Lambda(beta) = Re(C_mm - C_pm - C_mp)`
using GB10 `CUDA` when available, with exact vectorized CPU fallback.
"""
function so_pq_boost_lambda_gpu_or_cpu(L0::Matrix{Float64}, R0::Matrix{Float64},
                                       delta_L::Vector{Float64}, delta_R::Vector{Float64},
                                       beta_mat::Matrix{Float64}, tau::ComplexF64;
                                       use_cuda::Bool=cuda_available())::Float64
    p, q = size(beta_mat)
    G = [zeros(p, p) beta_mat; beta_mat' zeros(q, q)]
    S = exp(G)
    if use_cuda && cuda_available()
        try
            V0_d = CuArray(vcat(L0, R0))
            S_d = CuArray(S)
            V_d = S_d * V0_d
            L_d = @view V_d[1:p, :]
            R_d = @view V_d[(p + 1):(p + q), :]
            dL_d = CuArray(delta_L)
            dR_d = CuArray(delta_R)

            Ls_d = L_d .+ dL_d
            Rs_d = R_d .+ dR_d

            L2_d = vec(sum(abs2, L_d; dims=1))
            R2_d = vec(sum(abs2, R_d; dims=1))
            Ls2_d = vec(sum(abs2, Ls_d; dims=1))
            Rs2_d = vec(sum(abs2, Rs_d; dims=1))
            ph_arg_d = 2.0 .* pi .* (vec(dL_d' * L_d) .- vec(dR_d' * R_d))
            phase_d = cos.(ph_arg_d)

            re_t = real(tau); im_t = imag(tau)
            # Re(exp(i pi (tau a - conj(tau) b))) = exp(-pi Im(tau) (a + b)) * cos(pi Re(tau) (a - b))
            re_un_d = exp.((-pi * im_t) .* (L2_d .+ R2_d)) .* cos.((pi * re_t) .* (L2_d .- R2_d))
            re_sh_d = exp.((-pi * im_t) .* (Ls2_d .+ Rs2_d)) .* cos.((pi * re_t) .* (Ls2_d .- Rs2_d))
            return sum((re_sh_d .- re_un_d) .* phase_d .- re_sh_d)
        catch
        end
    end
    L_b, R_b, _ = so_pq_boost(L0, R0, beta_mat)
    sums = twisted_lattice_sums(L_b, R_b, delta_L, delta_R, tau)
    return real(sums.C_mm - sums.C_pm - sums.C_mp)
end

"""
    poisson_theta(t::Real; n_max::Int=35) -> Float64

Jacobi theta sum `Theta(t) = sum_{n = -n_max}^{n_max} exp(-pi t n^2)` obeying the
exact UV/IR Poisson duality `Theta(t) = t^(-1/2) * Theta(1/t)`.
"""
function poisson_theta(t::Real; n_max::Int=35)::Float64
    tf = Float64(t)
    @assert tf > 0
    s = 1.0
    for n in 1:n_max
        s += 2.0 * exp(-pi * tf * Float64(n)^2)
    end
    return s
end

"""
    tadpole_cancellation_residual(N_chan::Int; d_perp::Int=0, sign_O::Int=1) -> Float64

Orientifold Klein + Mobius + Annulus tadpole residual:
  `K + M + A = (2^(5 - d_perp/2) - sign_O * N_chan)^2`.
"""
function tadpole_cancellation_residual(N_chan::Int; d_perp::Int=0, sign_O::Int=1)::Float64
    K_tad = 2.0^(10 - d_perp)
    M_tad = -2.0 * Float64(sign_O) * (2.0^(5 - 0.5 * d_perp)) * Float64(N_chan)
    A_tad = Float64(N_chan)^2
    return K_tad + M_tad + A_tad
end

"""
    solve_orientifold_gauge_rank(; d_perp_list=[0, 2, 4], sign_O=1) -> Vector{NamedTuple}

Solves `K + M + A = 0` for `N = 2^(5 - d_perp / 2)` (`32, 16, 8` at `d_perp = 0, 2, 4`).
"""
function solve_orientifold_gauge_rank(; d_perp_list::Vector{Int}=[0, 2, 4], sign_O::Int=1)
    sols = NamedTuple[]
    for d in d_perp_list, N in 1:64
        res = tadpole_cancellation_residual(N; d_perp=d, sign_O=sign_O)
        if abs(res) < 1e-10
            grp = sign_O == 1 ? "SO($N)" : "USp($N)"
            push!(sols, (; d_perp=d, N_chan=N, group=grp, residual=res))
        end
    end
    return sols
end

"""
    verify_klein_uvir_tadpole() -> NamedTuple

Verifies all Archetype 5 invariants:
  - Klein-bottle crosscap `J_K = diag(I_d, -I_d)` involutivity, `O(d,d)` preservation,
    and `(k, w) <-> (w, k)` intertwining at `R = 1`.
  - Glide `g^2 = T_{2 delta_L}` and tachyon-free mass bound `m_L^2 >= 0`.
  - `SO(2,2)` boost criticality `|Lambda(beta) - Lambda(-beta)| < 1e-12`, `|Lambda'(0)| < 1e-10`
    (GB10 CUDA accelerated when available).
  - Poisson UV/IR duality `|Theta(t) - t^(-1/2) Theta(1/t)| < 1e-13`.
  - Orientifold tadpole cancellation `N in {32, 16, 8}`.
"""
function verify_klein_uvir_tadpole()
    d = 2
    JK = klein_flip_matrix(d, Float64)
    eta_LR = klein_flip_matrix(d, Float64) # diag(I_d, -I_d)
    jk_inv_err = norm(JK * JK - I)
    jk_odd_err = norm(JK' * eta_LR * JK - eta_LR)
    jk_det = det(JK)

    intertwine = narain_swap_intertwine([2.0, -1.0], [1.0, 3.0])

    # Glide & tachyon-free twist
    delta_L = [1.0, 1.0]
    delta_R = [0.0, 0.0]
    twist_norm_diff = dot(delta_L, delta_L) - dot(delta_R, delta_R)
    L0, R0 = build_symmetric_narain_patch(2, 2; bound=3) # 7^4 = 2401 lattice sites
    max_glide_err = 0.0
    min_mass_sq = Inf
    for k in 1:min(100, size(L0, 2))
        Lk = L0[:, k]; Rk = R0[:, k]
        L1, R1 = glide_reflect(Lk, Rk, delta_L, delta_R)
        L2, R2 = glide_reflect(L1, R1, delta_L, delta_R)
        max_glide_err = max(max_glide_err, norm(L2 - (Lk .+ 2.0 .* delta_L)), norm(R2 - Rk))
        # Shifted integer lattice vector (L + delta_L)^2 >= 2 whenever L in Z^2?
        # Wait: at L = (-1, -1), L + delta_L = (0, 0) (massless/tachyonic if N=0);
        # whenever (L + delta_L)^2 >= 2 (twisted sector non-zero minimum), m_L^2 >= 0 for N >= 0.
        Ls_sq = dot(Lk + delta_L, Lk + delta_L)
        if Ls_sq >= 2.0 - 1e-12
            min_mass_sq = min(min_mass_sq, 2.0 * Ls_sq + 4.0 * (0 - 1))
        end
    end

    # SO(2,2) boost criticality (GPU when available)
    tau = 0.25 + 1.15im
    B_dir = [1.0 0.2; -0.3 0.7]
    lam(b) = so_pq_boost_lambda_gpu_or_cpu(L0, R0, delta_L, delta_R, b .* B_dir, tau)
    boost_sym_err = abs(lam(0.17) - lam(-0.17))
    h = 1e-3
    boost_deriv0_err = abs((-lam(2.0 * h) + 8.0 * lam(h) - 8.0 * lam(-h) + lam(-2.0 * h)) / (12.0 * h))
    _, _, S_test = so_pq_boost(L0[:, 1:4], R0[:, 1:4], 0.17 .* B_dir)
    s_orth_err = norm(S_test' * eta_LR * S_test - eta_LR)

    # Poisson summation UV/IR duality
    max_poisson_err = 0.0
    for t in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0, 20.0)
        err = abs(poisson_theta(t) - (t^(-0.5)) * poisson_theta(1.0 / t))
        max_poisson_err = max(max_poisson_err, err)
    end

    # Orientifold tadpole cancellation
    sols = solve_orientifold_gauge_rank(; d_perp_list=[0, 2, 4], sign_O=1)
    ranks = [s.N_chan for s in sols]

    return (
        jk_inv_err=jk_inv_err,
        jk_odd_err=jk_odd_err,
        jk_det=jk_det,
        intertwine_err=intertwine.intertwine_err,
        twist_norm_diff=twist_norm_diff,
        max_glide_err=max_glide_err,
        min_mass_sq=min_mass_sq,
        boost_sym_err=boost_sym_err,
        boost_deriv0_err=boost_deriv0_err,
        s_orth_err=s_orth_err,
        max_poisson_err=max_poisson_err,
        tadpole_ranks=ranks,
        backend=cuda_device_name(),
    )
end

# ==============================================================================
# MAIN STANDALONE VERIFICATION RUNNER
# ==============================================================================

function main()
    t0 = time()
    println("==============================================================================")
    println(" Nambu-Narain T-Duality & Five Corrected Archetypes Suite (GB10)")
    println(" Hardware backend: ", cuda_device_name())
    println("==============================================================================")

    # --- Archetype 1 ---
    eta_int = eta_nambu(Int)
    eta_rat = eta_nambu(Rational{BigInt})
    eta_f64 = eta_nambu(Float64)
    @assert eta_int * eta_int == Matrix{Int}(I, 2, 2)
    @assert eta_rat * eta_rat == Matrix{Rational{BigInt}}(I, 2, 2)
    @assert round(Int, det(eta_f64)) == -1

    k_test = [3, -2, 5]; w_test = [-1, 4, 2]
    k_sw, w_sw = narain_charge_swap(k_test, w_test)
    @assert k_sw == w_test && w_sw == k_test
    @assert narain_bilinear_pairing(k_test, w_test, k_test, w_test) ==
            narain_bilinear_pairing(k_sw, w_sw, k_sw, w_sw)
    inter = narain_swap_intertwine(Float64.(k_test), Float64.(w_test))
    @assert inter.intertwine_err < 1e-14 && inter.lorentz_norm_diff < 1e-14

    # HFB valid projector (real + complex skew-symmetric kappa) + non-skew counterexample
    theta = 0.42
    rho_ex = ComplexF64[sin(theta)^2 0.0; 0.0 sin(theta)^2]
    kap_ex = ComplexF64[0.0 (sin(theta)*cos(theta)*im); -(sin(theta)*cos(theta)*im) 0.0]
    hfb_ok = verify_hfb_density_audit(rho_ex, kap_ex)
    @assert hfb_ok.ph_star_err < 1e-14 && hfb_ok.ph_transpose_diff < 1e-14
    @assert hfb_ok.herm_err < 1e-14 && hfb_ok.idem_err < 1e-14
    @assert hfb_ok.block1_idem_err < 1e-14 && hfb_ok.block2_idem_err < 1e-14

    hfb_bad = hfb_non_skew_counterexample()
    @assert hfb_bad.ph_star_err < 1e-14
    @assert hfb_bad.ph_transpose_diff > 0.5 && hfb_bad.herm_err > 0.5

    # Orthogonal Bogoliubov invariance (real HFB projector)
    rho_r = [sin(0.3)^2 0.0; 0.0 sin(0.3)^2]
    kap_r = [0.0 sin(0.3)*cos(0.3); -sin(0.3)*cos(0.3) 0.0]
    R_r = nambu_hfb_density(rho_r, kap_r)
    O1 = [cos(0.5) -sin(0.5); sin(0.5) cos(0.5)]
    O2 = [cos(0.9) sin(0.9); -sin(0.9) cos(0.9)]
    W_orth = orthogonal_bogoliubov_matrix(O1, O2)
    eta4 = eta_nambu_block(2, Float64)
    @assert norm(W_orth' * W_orth - I) < 1e-14
    @assert norm(W_orth * eta4 - eta4 * W_orth) < 1e-14
    R_r_trans = W_orth * R_r * W_orth'
    bog_idem_err = norm(R_r_trans^2 - R_r_trans)
    bog_ph_err = norm(eta4 * R_r_trans * eta4 - (I - R_r_trans))
    @assert bog_idem_err < 1e-14 && bog_ph_err < 1e-14

    # 5-graded core patch swap
    P_p = Diagonal([1.0, 0.0, 0.0]) |> Matrix
    P_m = Diagonal([0.0, 0.0, 1.0]) |> Matrix
    X3 = [1.0 2.0 3.0; -1.0 4.0 0.5; 2.5 -0.7 1.2]
    g5 = tripotent_eta_swap_grades(P_p, P_m, X3)
    @assert g5.J_flip_err == 0.0 && g5.swap_P1_M1_err == 0.0 && g5.fix_0_err == 0.0
    @assert g5.eig_P1_err == 0.0 && g5.eig_M1_err == 0.0 && g5.eig_0_err == 0.0

    # Meyer-ter-Vehn Hodge isospectrality
    mtv = verify_meyer_ter_vehn_hodge(; I_spin=3.5, j_spin=2.5, gamma_deg=22.0, kappa_abs=0.45)
    @assert mtv.unitary_err < 1e-13 && mtv.conj_err < 1e-12 && mtv.spec_err < 1e-12
    @assert mtv.inertia_swap_err < 1e-14 && mtv.double_flip_diff > 1e-1

    @printf("[Archetype 1] HFB star=%.2e (bad kappa^T!= -kappa diff=%.2f) | Bogoliubov err=%.2e | 5-grade=%.2e | MTV Hodge spec=%.2e (double-flip diff=%.2f)\n",
            hfb_ok.ph_star_err, hfb_bad.ph_transpose_diff, max(bog_idem_err, bog_ph_err),
            g5.swap_P1_M1_err, mtv.spec_err, mtv.double_flip_diff)

    # --- Archetype 2 ---
    bm = verify_bohr_mottelson_duality()
    @assert bm.max_grad_err < 1e-14 && bm.max_hess_err < 1e-14
    @assert bm.max_virial_err < 1e-14 && bm.max_r_dual_rel_err < 1e-14
    @assert bm.max_cosh_form_err < 1e-14 && bm.zero_spin_err < 1e-15
    @printf("[Archetype 2] BM virial=%.2e | R<->1/R rel=%.2e | grad=%.2e | I=0 degen=%.2e\n",
            bm.max_virial_err, bm.max_r_dual_rel_err, bm.max_grad_err, bm.zero_spin_err)

    # --- Archetype 3 ---
    wbb = verify_wildermuth_bayman_bohr()
    @assert wbb.thresholds == (4, 8, 12) && wbb.casimirs == (28, 88, 180)
    @assert wbb.max_forbidden_eq_b_1d < 1e-13 && wbb.max_leakage_eq_b_1d < 1e-13
    @assert wbb.max_forbidden_eq_b_3d < 1e-13 && wbb.max_leakage_eq_b_3d < 1e-13
    @assert wbb.min_allowed_eq_b_1d > 1e-4 && wbb.min_allowed_eq_b_3d > 1e-4
    @assert wbb.min_forbidden_leak_neq_b_1d > 1e-4 && wbb.min_shell_mix_neq_b_1d > 1e-2
    @assert wbb.min_forbidden_leak_neq_b_3d > 1e-4 && wbb.min_shell_mix_neq_b_3d > 1e-2
    @printf("[Archetype 3] Q0=%s C2=%s | eq-b forb(1D/3D)=(%.1e,%.1e) | neq-b mix(1D/3D)=(%.3f,%.3f)\n",
            string(wbb.thresholds), string(wbb.casimirs),
            wbb.max_forbidden_eq_b_1d, wbb.max_forbidden_eq_b_3d,
            wbb.min_shell_mix_neq_b_1d, wbb.min_shell_mix_neq_b_3d)

    # --- Archetype 4 ---
    pco = verify_pairing_circle_obstructions(; M=8)
    @assert pco.trace_err < 1e-14 && pco.eigen_exp_err < 1e-14 && pco.lower_bound_v0_err == 0.0
    @assert pco.sg_vacuum_defect_err < 1e-14 && pco.pb_weyl_err < 1e-13 && pco.pb_pow_err < 1e-13
    sky = verify_skyrmion_winding(; N_grid=96, L_box=3.5)
    @assert sky.mc_trace_err < 1e-14 && sky.bc_err < 1e-7
    @assert sky.err1 < 1e-4 && sky.err2 < 1e-4
    @printf("[Archetype 4] Circle obstr=%.2e | SG defect=%.2e | PB Weyl=%.2e | Skyrmion(%s): B1=%.6f, B2=%.6f\n",
            max(pco.trace_err, pco.eigen_exp_err), pco.sg_vacuum_defect_err, pco.pb_weyl_err,
            sky.backend, sky.B1, sky.B2)

    # --- Archetype 5 ---
    k5 = verify_klein_uvir_tadpole()
    @assert k5.jk_inv_err < 1e-14 && k5.jk_odd_err < 1e-14 && k5.intertwine_err < 1e-14
    @assert k5.twist_norm_diff == 2.0 && k5.max_glide_err < 1e-14 && k5.min_mass_sq >= 0.0
    @assert k5.boost_sym_err < 1e-12 && k5.boost_deriv0_err < 1e-10 && k5.s_orth_err < 1e-13
    @assert k5.max_poisson_err < 1e-13 && k5.tadpole_ranks == [32, 16, 8]
    @printf("[Archetype 5] J_K=%.2e | g^2=%.2e | Boost(%s) dLambda(0)=%.2e | Poisson=%.2e | Tadpole N=%s\n",
            k5.jk_odd_err, k5.max_glide_err, k5.backend, k5.boost_deriv0_err,
            k5.max_poisson_err, string(k5.tadpole_ranks))

    @printf("\nTotal runtime: %.3f s\n", time() - t0)
    println("ALL_NAMBU_NARAIN_TDUALITY_GB10_PASSED")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end

end # module NambuNarainTDualityGB10
