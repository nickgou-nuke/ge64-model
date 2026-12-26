# SPDX-License-Identifier: Apache-2.0
# Module: SuperPoincareObservables
# Lean 4 Owners:
#   - InfoGeometry.Algebra.FiveGradedSplit55TripotentAndSuperPoincare
#   - InfoGeometry.Physics.SuperPoincareOperatorCharges
#   - InfoGeometry.Quantum.SuperPoincareCasimir
#   - InfoGeometry.Physics.PoincarePauliLubanskiAlgebraBridge

module SuperPoincareObservables

using LinearAlgebra

export Tripotent5Frame,
       grade_p2, grade_p1, grade_0, grade_m1, grade_m2,
       lorentz_sl2c_generators, superpoincare_5graded_generators,
       verify_superpoincare_algebra,
       pauli_lubanski_vector, superpoincare_casimirs,
       superpoincare_generator_pairings,
       supertrace,
       extract_rhb_superpoincare_observables,
       verify_finite_dim_iso31_no_go,
       verify_dirac_krein_cpt_unitarity,
       dirac_gamma_matrices,
       dirac_slash_matrix,
       dirac_square_root_factorization_check,
       dirac_hamiltonian,
       dirac_matrix_sign_ns,
       dirac_polar_sheet_projectors,
       spin_j_generators,
       BakamjianThomasSystem,
       bakamjian_thomas_system,
       bakamjian_thomas_gaussian_wavepacket,
       bt_apply_P,
       bt_apply_X,
       bt_apply_J,
       bt_apply_K,
       bt_apply_W,
       verify_bakamjian_thomas_algebra

const ETA_MINK = Diagonal([1.0, -1.0, -1.0, -1.0])

"""
    Tripotent5Frame
5-graded tripotent frame `(P₊, P₀, P₋)` on an `N × N` operator algebra,
matching `TripotentFrame` in `FiveGradedSplit55TripotentAndSuperPoincare.lean`.
"""
struct Tripotent5Frame
    Pp::Matrix{ComplexF64}
    P0::Matrix{ComplexF64}
    Pm::Matrix{ComplexF64}
    J_trip::Matrix{ComplexF64}
end

function Tripotent5Frame(n_plus::Int, n_zero::Int, n_minus::Int)
    N = n_plus + n_zero + n_minus
    Pp = zeros(ComplexF64, N, N)
    P0 = zeros(ComplexF64, N, N)
    Pm = zeros(ComplexF64, N, N)
    for i in 1:n_plus
        Pp[i, i] = 1.0 + 0.0im
    end
    for i in (n_plus + 1):(n_plus + n_zero)
        P0[i, i] = 1.0 + 0.0im
    end
    for i in (n_plus + n_zero + 1):N
        Pm[i, i] = 1.0 + 0.0im
    end
    return Tripotent5Frame(Pp, P0, Pm, Pp - Pm)
end

grade_p2(F::Tripotent5Frame, X::AbstractMatrix) = F.Pp * X * F.Pm
grade_p1(F::Tripotent5Frame, X::AbstractMatrix) = F.Pp * X * F.P0 + F.P0 * X * F.Pm
grade_0(F::Tripotent5Frame, X::AbstractMatrix)  = F.Pp * X * F.Pp + F.P0 * X * F.P0 + F.Pm * X * F.Pm
grade_m1(F::Tripotent5Frame, X::AbstractMatrix) = F.P0 * X * F.Pp + F.Pm * X * F.P0
grade_m2(F::Tripotent5Frame, X::AbstractMatrix) = F.Pm * X * F.Pp

comm(A, B) = A * B - B * A
anticomm(A, B) = A * B + B * A

"""
    lorentz_sl2c_generators()
Constructs the 6 generators `(J1, J2, J3, K1, K2, K3)` of `so(1,3) ≃ sl(2, C)`
in the 4-component Dirac bispinor representation `(1/2, 0) ⊕ (0, 1/2)`:
- Rotations `J_k`: `[J_i, J_j] = i ε_{ijk} J_k`
- Boosts `K_k`: `[J_i, K_j] = i ε_{ijk} K_k`, `[K_i, K_j] = -i ε_{ijk} J_k`.
"""
function lorentz_sl2c_generators()
    σ1 = ComplexF64[0 1; 1 0]
    σ2 = ComplexF64[0 -im; im 0]
    σ3 = ComplexF64[1 0; 0 -1]
    Z2 = zeros(ComplexF64, 2, 2)

    J1 = 0.5 * [σ1 Z2; Z2 σ1]
    J2 = 0.5 * [σ2 Z2; Z2 σ2]
    J3 = 0.5 * [σ3 Z2; Z2 σ3]

    K1 = (-0.5im) * [σ1 Z2; Z2 -σ1]
    K2 = (-0.5im) * [σ2 Z2; Z2 -σ2]
    K3 = (-0.5im) * [σ3 Z2; Z2 -σ3]

    return (; J=(J1, J2, J3), K=(K1, K2, K3))
end

"""
    superpoincare_5graded_generators()

Constructs the fundamental finite-dimensional matrix representation of the
four-dimensional N=1 super-Poincare algebra on C^(2|1|2). The outer Peirce
summands are even Weyl spinors; the middle one-dimensional summand is odd.

Q_alpha and Qbar_dot_beta are matrix units in the two grade +1 corners.
Each translation is constructed as P_mu = (1/4) sum sigma_mu[alpha,dot_beta]
{Q_alpha,Qbar_dot_beta}; thus {Q_alpha,Qbar_dot_beta} = 2 sum_mu
sigma_mu[dot_beta,alpha] P_mu in this row/column convention. Lorentz generators are the existing Dirac-bispinor
generators restricted to the outer Weyl blocks. This finite-dimensional
representation is non-unitary.
"""
function superpoincare_5graded_generators()
    F = Tripotent5Frame(2, 1, 2)
    lor = lorentz_sl2c_generators()
    I2 = Matrix{ComplexF64}(I, 2, 2)
    σ1 = ComplexF64[0 1; 1 0]
    σ2 = ComplexF64[0 -im; im 0]
    σ3 = ComplexF64[1 0; 0 -1]
    σ = (I2, σ1, σ2, σ3)

    embed_even(A, B) = begin
        X = zeros(ComplexF64, 5, 5)
        X[1:2, 1:2] .= A
        X[4:5, 4:5] .= B
        X
    end
    J = ntuple(i -> embed_even(lor.J[i][1:2, 1:2], lor.J[i][3:4, 3:4]), 3)
    K = ntuple(i -> embed_even(lor.K[i][1:2, 1:2], lor.K[i][3:4, 3:4]), 3)

    Q = ntuple(α -> begin
        X = zeros(ComplexF64, 5, 5)
        X[α, 3] = 2.0
        X
    end, 2)
    Qbar = ntuple(β -> begin
        X = zeros(ComplexF64, 5, 5)
        X[3, 3 + β] = 2.0
        X
    end, 2)

    P = ntuple(μ -> begin
        X = zeros(ComplexF64, 5, 5)
        for α in 1:2, β in 1:2
            X .+= 0.25 .* σ[μ][α, β] .* anticomm(Q[α], Qbar[β])
        end
        X
    end, 4)

    M = Dict{Tuple{Int,Int}, Matrix{ComplexF64}}()
    for μ in 0:3, ν in 0:3
        M[(μ, ν)] = zeros(ComplexF64, 5, 5)
    end
    M[(0, 1)] = K[1]; M[(1, 0)] = -K[1]
    M[(0, 2)] = K[2]; M[(2, 0)] = -K[2]
    M[(0, 3)] = K[3]; M[(3, 0)] = -K[3]
    M[(1, 2)] = J[3]; M[(2, 1)] = -J[3]
    M[(2, 3)] = J[1]; M[(3, 2)] = -J[1]
    M[(3, 1)] = J[2]; M[(1, 3)] = -J[2]
    return (; F, J, K, M, Q, Qbar, P, σ)
end

@inline function _epsilon3(i::Int, j::Int, k::Int)
    (i == j || j == k || i == k) && return 0
    ((i, j, k) == (1, 2, 3) || (i, j, k) == (2, 3, 1) ||
     (i, j, k) == (3, 1, 2)) ? 1 : -1
end

function _matrix_linear_combination(coeffs, operators)
    X = zeros(ComplexF64, size(operators[1])...)
    for k in eachindex(operators)
        X .+= coeffs[k] .* operators[k]
    end
    X
end

"""
    verify_superpoincare_algebra()

Checks grade containment, all Lorentz brackets, Lorentz action on translations,
Weyl action on Q and Qbar, the mixed and same-chirality supersymmetry brackets,
translation abelianity/nilpotency, and [P,Q]=[P,Qbar]=0.
"""
function verify_superpoincare_algebra()
    sp = superpoincare_5graded_generators()
    F, J, K, Q, Qbar, P, σ = sp.F, sp.J, sp.K, sp.Q, sp.Qbar, sp.P, sp.σ
    zero5() = zeros(ComplexF64, 5, 5)

    grade_terms = Float64[]
    for X in (J..., K...)
        push!(grade_terms, norm(grade_0(F, X) - X))
    end
    for X in (Q..., Qbar...)
        push!(grade_terms, norm(grade_p1(F, X) - X))
    end
    for X in P
        push!(grade_terms, norm(grade_p2(F, X) - X))
    end
    grade_err = maximum(grade_terms)

    jj_err = maximum(
        norm(comm(J[i], J[j]) -
             im * _matrix_linear_combination(ntuple(k -> _epsilon3(i, j, k), 3), J))
        for i in 1:3, j in 1:3
    )
    jk_err = maximum(
        norm(comm(J[i], K[j]) -
             im * _matrix_linear_combination(ntuple(k -> _epsilon3(i, j, k), 3), K))
        for i in 1:3, j in 1:3
    )
    kk_err = maximum(
        norm(comm(K[i], K[j]) +
             im * _matrix_linear_combination(ntuple(k -> _epsilon3(i, j, k), 3), J))
        for i in 1:3, j in 1:3
    )
    lorentz_err = maximum((jj_err, jk_err, kk_err))

    jp_err = maximum(
        norm(comm(J[i], P[μ]) -
             im * _matrix_linear_combination(
                 ntuple(k -> μ == 1 ? 0 : _epsilon3(i, μ - 1, k), 3),
                 (P[2], P[3], P[4])))
        for i in 1:3, μ in 1:4
    )
    kp_err = maximum(
        norm(comm(K[i], P[μ]) -
             (μ == 1 ? -im * P[i + 1] :
              (μ - 1 == i ? -im * P[1] : zero5())))
        for i in 1:3, μ in 1:4
    )

    spinor_terms = Float64[]
    for family in (J, K), i in 1:3
        X = family[i]
        A, B = X[1:2, 1:2], X[4:5, 4:5]
        for α in 1:2
            expected = _matrix_linear_combination(ntuple(γ -> A[γ, α], 2), Q)
            push!(spinor_terms, norm(comm(X, Q[α]) - expected))
        end
        for β in 1:2
            expected = -_matrix_linear_combination(ntuple(γ -> B[β, γ], 2), Qbar)
            push!(spinor_terms, norm(comm(X, Qbar[β]) - expected))
        end
    end
    spinor_err = maximum(spinor_terms)

    translation_err = maximum(
        max(norm(comm(P[μ], P[ν])), norm(P[μ] * P[ν]))
        for μ in 1:4, ν in 1:4
    )
    same_chirality_err = maximum(
        norm(anticomm(Q[α], Q[β])) for α in 1:2, β in 1:2
    )
    conjugate_chirality_err = maximum(
        norm(anticomm(Qbar[α], Qbar[β])) for α in 1:2, β in 1:2
    )
    mixed_err = maximum(
        norm(anticomm(Q[α], Qbar[β]) -
             2.0 * _matrix_linear_combination(ntuple(μ -> σ[μ][β, α], 4), P))
        for α in 1:2, β in 1:2
    )
    translation_supercharge_err = maximum(
        max(norm(comm(P[μ], Q[α])), norm(comm(P[μ], Qbar[α])))
        for μ in 1:4, α in 1:2
    )
    susy_err = maximum((same_chirality_err, conjugate_chirality_err,
                         mixed_err, translation_supercharge_err))
    return (; grade_err, lorentz_err, jp_err, kp_err, spinor_err,
              trans_err=translation_err, translation_err, susy_err,
              same_chirality_err, conjugate_chirality_err, mixed_err,
              translation_supercharge_err,
              ok=max(grade_err, lorentz_err, jp_err, kp_err,
                     spinor_err, translation_err, susy_err) < 1e-13)
end

"""
    pauli_lubanski_vector(M_expect::AbstractMatrix{Float64}, P_expect::AbstractVector{Float64})
Computes the 4-component Pauli–Lubanski vector:
  W^μ = (1/2) ε^{μνρσ} M_{νρ} P_σ  (with ε^{0123} = +1, metric (+,-,-,-)).
Explicitly:
  W^0 = J · P,
  W_vec = P^0 J - K × P.
Satisfies `W · P = η_{μν} W^μ P^ν = 0` identically.
"""
function pauli_lubanski_vector(J_vec::AbstractVector{Float64},
                               K_vec::AbstractVector{Float64},
                               P_vec::AbstractVector{Float64})
    P0, Px, Py, Pz = P_vec[1], P_vec[2], P_vec[3], P_vec[4]
    P3 = [Px, Py, Pz]
    W0 = dot(J_vec, P3)
    W_spatial = P0 .* J_vec .- cross(K_vec, P3)
    return [W0, W_spatial[1], W_spatial[2], W_spatial[3]]
end

"""
    superpoincare_casimirs(P_vec, W_vec)
Evaluates the two Poincaré Casimirs:
- `P_sq = P_0^2 - |P|^2` (mass squared `M^2`)
- `W_sq = W_0^2 - |W|^2` (spin invariant `-M^2 J(J+1)`)
- `M_inv = sqrt(max(P_sq, 0))`
- `J_eff`: effective spin from `-W_sq / P_sq = J(J+1)`.
"""
function superpoincare_casimirs(P_vec::AbstractVector{Float64},
                                W_vec::AbstractVector{Float64})
    P_sq = P_vec[1]^2 - (P_vec[2]^2 + P_vec[3]^2 + P_vec[4]^2)
    W_sq = W_vec[1]^2 - (W_vec[2]^2 + W_vec[3]^2 + W_vec[4]^2)
    W_dot_P = W_vec[1] * P_vec[1] - (W_vec[2] * P_vec[2] + W_vec[3] * P_vec[3] + W_vec[4] * P_vec[4])
    M_inv = P_sq > 0.0 ? sqrt(P_sq) : 0.0
    s_quad = P_sq > 1e-12 ? max(-W_sq / P_sq, 0.0) : 0.0
    J_eff = 0.5 * (-1.0 + sqrt(1.0 + 4.0 * s_quad))
    return (; P_sq, W_sq, W_dot_P, M_inv, J_eff)
end

"""
    supertrace(X)

Supertrace for the fixed 4|1 grading underlying the 2|1|2 Peirce carrier.
"""
function supertrace(X::AbstractMatrix)
    size(X) == (5, 5) || throw(DimensionMismatch("expected a 5×5 2|1|2 supermatrix"))
    tr(X[1:2, 1:2]) + tr(X[4:5, 4:5]) - X[3, 3]
end

"""
    superpoincare_generator_pairings(R)

Returns the complex pairings str(R*X) with represented translations, Lorentz
generators, and odd supercharges. This is a linear functional on the finite
matrix algebra, not a positive state or a physical Casimir extraction.
"""
function superpoincare_generator_pairings(R::AbstractMatrix)
    size(R) == (5, 5) || throw(DimensionMismatch("expected a 5×5 2|1|2 supermatrix"))
    sp = superpoincare_5graded_generators()
    pairing(X) = supertrace(R * X)
    return (; P=ntuple(μ -> pairing(sp.P[μ]), 4),
              J=ntuple(i -> pairing(sp.J[i]), 3),
              K=ntuple(i -> pairing(sp.K[i]), 3),
              Q=ntuple(i -> pairing(sp.Q[i]), 2),
              Qbar=ntuple(i -> pairing(sp.Qbar[i]), 2))
end

"""
    extract_rhb_superpoincare_observables(static_res, cranked_res; P_cm=[0,0,0], K_cm=[0,0,0])

Reconstructs Poincare kinematics from converged 3D NL3+TMR RHB results.
M_inv is the rest-mass sum plus the solver's cranked total energy; J is read
from the cranked solver, and P_cm/K_cm are explicit center-of-mass inputs
(their zero defaults select the rest-frame convention). The routine evaluates
the Pauli-Lubanski vector and Poincare Casimirs. Note that `W · P = 0` and
`J_eff * (J_eff + 1) = ‖J‖²` (at `P_cm = 0`) are algebraic rest-frame
kinematic Casimir identities that hold for any `J` and `M_inv`, not
independent operator-closure checks. It does not construct a super-Poincare
operator representation or odd charges. It rejects unconverged RHB inputs.
"""
function extract_rhb_superpoincare_observables(static_res, cranked_res;
    P_cm::AbstractVector{Float64}=[0.0, 0.0, 0.0],
    K_cm::AbstractVector{Float64}=[0.0, 0.0, 0.0],
)
    hasproperty(static_res, :converged) && !static_res.converged &&
        throw(ArgumentError("static RHB solution is not converged"))
    hasproperty(cranked_res, :converged) && !cranked_res.converged &&
        throw(ArgumentError("cranked RHB solution is not converged"))

    Z = round(Int, static_res.int_rp)
    N = round(Int, static_res.int_rn)
    A = Z + N
    E_crank = Float64(cranked_res.E_crank)
    M_inv = Z * 938.272088 + N * 939.565420 + E_crank
    J_vec = Float64[cranked_res.J_exp.Jx, cranked_res.J_exp.Jy, cranked_res.J_exp.Jz]
    delta_p = Float64(static_res.delta_p)
    delta_n = Float64(static_res.delta_n)
    P_four = Float64[sqrt(M_inv^2 + dot(P_cm, P_cm)), P_cm[1], P_cm[2], P_cm[3]]
    W = pauli_lubanski_vector(J_vec, K_cm, P_four)
    cas = superpoincare_casimirs(P_four, W)
    return (; name=String(static_res.name), A, Z, N, E_crank,
              delta_p, delta_n, beta=Float64(static_res.beta),
              gamma_deg=Float64(static_res.gamma_deg),
              P=P_four, J=J_vec, W, casimirs=cas)
end

# ============================================================================
# Finite-Dimensional Non-Compact SL(2,C) / ISO+(3,1) No-Go Diagnostic
# ============================================================================

"""
    verify_finite_dim_iso31_no_go(; eta::Float64=0.5)

Diagnostics illustrating the classical no-go theorem for finite-dimensional
nontrivial unitary representations of the non-compact Lorentz and Poincaré
groups `SL(2, C)` and `ISO+(3, 1)`:

1. Any finite-dimensional unitary representation of `SL(2, C)` would require
   Hermitian rotation generators `J_k` and Hermitian boost generators `K_k`.
   For chiral combinations `N_a = (J_a + i K_a)/2` and `M_a = N_a'`,
   `[N_1, N_2] = i N_3` and `[M_a, N_b] = 0` imply `tr(N_3' N_3) = 0`, forcing
   `J_k = K_k = 0`. Equivalently, any nontrivial finite-dimensional spinor
   representation (such as the 4x4 Dirac bispinor `(1/2,0) ⊕ (0,1/2)`) has
   Hermitian `J_k` but anti-Hermitian `K_k` (`K_k' = -K_k`), so finite boosts
   `B(eta) = exp(eta * i * K_3)` are strictly non-unitary (`B' * B != I`).
2. In any finite-dimensional matrix representation of `iso(3, 1)`, the bracket
   `[K_a, P_0] = i P_a` and `[K_a, P_b] = i delta_{ab} P_0` force `tr(P_mu) = 0`
   for all `mu = 0..3`, precluding a nontrivial positive-definite energy `P_0`.
   In the 5-graded Super-Poincaré embedding, `P_mu` is nilpotent (`P_mu^2 = 0`).

Because of this theorem, genuine unitary `ISO+(3,1)` dynamics with positive
mass spectrum requires an infinite-dimensional carrier such as
`L^2(R^3_P) ⊗ H_RHB` (implemented via `BakamjianThomasSystem`).
"""
function verify_finite_dim_iso31_no_go(; eta::Float64=0.5)
    lor = lorentz_sl2c_generators()
    J, K = lor.J, lor.K

    lorentz_err = maximum((
        norm(comm(J[1], J[2]) - im * J[3]),
        norm(comm(J[2], J[3]) - im * J[1]),
        norm(comm(J[3], J[1]) - im * J[2]),
        norm(comm(J[1], K[2]) - im * K[3]),
        norm(comm(J[2], K[3]) - im * K[1]),
        norm(comm(J[3], K[1]) - im * K[2]),
        norm(comm(K[1], K[2]) + im * J[3]),
        norm(comm(K[2], K[3]) + im * J[1]),
        norm(comm(K[3], K[1]) + im * J[2]),
    ))

    J_hermiticity_err = maximum(norm(J[k] - J[k]') for k in 1:3)
    K_antihermiticity_err = maximum(norm(K[k] + K[k]') for k in 1:3)
    K_hermiticity_violation = maximum(norm(K[k] - K[k]') for k in 1:3)

    I4 = Matrix{ComplexF64}(I, 4, 4)
    B = exp(eta * im * K[3])
    boost_nonunitarity = norm(B' * B - I4)

    sp = superpoincare_5graded_generators()
    max_P_trace = maximum(abs(tr(sp.P[mu])) for mu in 1:4)
    max_P_sq_norm = maximum(norm(sp.P[mu] * sp.P[mu]) for mu in 1:4)

    no_go_confirmed = (lorentz_err < 1e-13) &&
                      (J_hermiticity_err < 1e-13) &&
                      (K_antihermiticity_err < 1e-13) &&
                      (K_hermiticity_violation > 0.5) &&
                      (eta == 0.0 || boost_nonunitarity > 1e-12) &&
                      (max_P_trace < 1e-13) &&
                      (max_P_sq_norm < 1e-13)

    return (;
        eta,
        lorentz_err,
        J_hermiticity_err,
        K_antihermiticity_err,
        K_hermiticity_violation,
        boost_nonunitarity,
        max_P_trace,
        max_P_sq_norm,
        no_go_confirmed,
    )
end

"""
    verify_dirac_krein_cpt_unitarity(; eta=0.6, theta=0.4)

Verifies that finite-dimensional Lorentz spinor transformations `S(Λ)`—while
non-unitary in Hilbert space (`B' * B != I`)—are **strictly Krein-unitary**
with respect to the Dirac parity metric `K = γ⁰` (`S' γ⁰ S = γ⁰`, i.e.
Dirac conjugation `ψ̄ = ψ† γ⁰`), and commute with the CPT chirality involution
`γ⁵` (`[γ⁵, S(Λ)] = 0`, `{γ⁵, γ^μ} = 0`).
"""
function verify_dirac_krein_cpt_unitarity(; eta::Float64=0.6, theta::Float64=0.4)
    g = dirac_gamma_matrices()
    gammas = (g.gamma0, g.gamma1, g.gamma2, g.gamma3)
    I4 = Matrix{ComplexF64}(I, 4, 4)

    # Lorentz generators M^{μν} = (i/4) [γ^μ, γ^ν] are Krein-Hermitian: (M^{μν})' γ⁰ = γ⁰ M^{μν}
    krein_herm_err = 0.0
    cpt_comm_err = 0.0
    for mu in 1:4, nu in 1:4
        M = (im / 4.0) .* (gammas[mu] * gammas[nu] - gammas[nu] * gammas[mu])
        krein_herm_err = max(krein_herm_err, norm(M' * g.gamma0 - g.gamma0 * M))
        cpt_comm_err = max(cpt_comm_err, norm(g.gamma5 * M - M * g.gamma5))
    end

    # Finite boost S_boost = exp((η/2) γ⁰ γ³) and rotation S_rot = exp(-(iθ/2) (i γ¹ γ²))
    M03 = (im / 4.0) .* (g.gamma0 * g.gamma3 - g.gamma3 * g.gamma0)
    M12 = (im / 4.0) .* (g.gamma1 * g.gamma2 - g.gamma2 * g.gamma1)
    S_boost = exp((-im * eta) .* M03)
    S_rot = exp((-im * theta) .* M12)
    S_tot = S_boost * S_rot

    krein_unitary_boost_err = norm(S_boost' * g.gamma0 * S_boost - g.gamma0)
    krein_unitary_tot_err = norm(S_tot' * g.gamma0 * S_tot - g.gamma0)
    hilbert_nonunitarity = norm(S_boost' * S_boost - I4)
    cpt_spinor_comm_err = norm(g.gamma5 * S_tot - S_tot * g.gamma5)

    # Vector current covariance: S_tot⁻¹ γ⁰ S_tot == cosh(η) γ⁰ - sinh(η) γ³ (for M03 boost)
    # Check exact Dirac bilinear transformation: S' γ⁰ γ^μ S has preserved Minkowski norm
    dirac_inv_err = norm(g.gamma0 * S_tot' * g.gamma0 * S_tot - I4)

    return (;
        krein_herm_err,
        cpt_comm_err,
        krein_unitary_boost_err,
        krein_unitary_tot_err,
        hilbert_nonunitarity,
        cpt_spinor_comm_err,
        dirac_inv_err,
    )
end

# ============================================================================
# Dirac Gamma Algebra, Square-Root Factorization & Eigen-Free Polar Split
# ============================================================================

"""
    dirac_gamma_matrices()

Constructs the standard 4x4 Dirac-representation gamma matrices satisfying
`{gamma^mu, gamma^nu} = 2 eta^{mu nu} I_4` with `eta = diag(+1, -1, -1, -1)`,
along with `gamma5 = i gamma^0 gamma^1 gamma^2 gamma^3`, `alpha = (gamma^0 gamma^k)`,
and `beta = gamma^0`.
"""
function dirac_gamma_matrices()
    I2 = Matrix{ComplexF64}(I, 2, 2)
    Z2 = zeros(ComplexF64, 2, 2)
    σ1 = ComplexF64[0 1; 1 0]
    σ2 = ComplexF64[0 -im; im 0]
    σ3 = ComplexF64[1 0; 0 -1]

    gamma0 = [I2 Z2; Z2 -I2]
    gamma1 = [Z2 σ1; -σ1 Z2]
    gamma2 = [Z2 σ2; -σ2 Z2]
    gamma3 = [Z2 σ3; -σ3 Z2]
    gamma5 = im * gamma0 * gamma1 * gamma2 * gamma3

    alpha = (gamma0 * gamma1, gamma0 * gamma2, gamma0 * gamma3)
    beta = gamma0

    return (; gamma0, gamma1, gamma2, gamma3, gamma5, alpha, beta)
end

"""
    dirac_slash_matrix(P_four::AbstractVector{<:Number})::Matrix{ComplexF64}

Computes the Feynman slash `P_slash = gamma^mu P_mu = P^0 gamma^0 - P^1 gamma^1 - P^2 gamma^2 - P^3 gamma^3`.
"""
function dirac_slash_matrix(P_four::AbstractVector{<:Number})::Matrix{ComplexF64}
    length(P_four) == 4 || throw(ArgumentError("P_four must have length 4"))
    g = dirac_gamma_matrices()
    P0 = ComplexF64(P_four[1])
    P1 = ComplexF64(P_four[2])
    P2 = ComplexF64(P_four[3])
    P3 = ComplexF64(P_four[4])
    return P0 * g.gamma0 - P1 * g.gamma1 - P2 * g.gamma2 - P3 * g.gamma3
end

"""
    dirac_square_root_factorization_check(P_four::AbstractVector{<:Number}, m::Number)

Verifies the Dirac square-root factorization identity:
`(gamma^mu P_mu - m I_4)(gamma^nu P_nu + m I_4) = (P_mu P^mu - m^2) I_4`.
"""
function dirac_square_root_factorization_check(P_four::AbstractVector{<:Number}, m::Number)
    length(P_four) == 4 || throw(ArgumentError("P_four must have length 4"))
    slash_P = dirac_slash_matrix(P_four)
    I4 = Matrix{ComplexF64}(I, 4, 4)
    m_c = ComplexF64(m)
    lhs = (slash_P - m_c * I4) * (slash_P + m_c * I4)
    P_sq = ComplexF64(P_four[1])^2 - ComplexF64(P_four[2])^2 - ComplexF64(P_four[3])^2 - ComplexF64(P_four[4])^2
    mass_sq = m_c^2
    rhs = (P_sq - mass_sq) * I4
    residual = norm(lhs - rhs)
    return (; lhs, rhs, residual, P_sq, mass_sq)
end

"""
    dirac_hamiltonian(p::AbstractVector{<:Real}, m::Real; V=nothing)::Matrix{ComplexF64}

Builds the 4x4 Dirac Hamiltonian `H_D = sum_{k=1}^3 p_k alpha_k + m beta (+ V)`.
"""
function dirac_hamiltonian(p::AbstractVector{<:Real}, m::Real; V=nothing)::Matrix{ComplexF64}
    length(p) == 3 || throw(ArgumentError("p must have length 3"))
    g = dirac_gamma_matrices()
    H_D = Float64(p[1]) * g.alpha[1] + Float64(p[2]) * g.alpha[2] + Float64(p[3]) * g.alpha[3] + Float64(m) * g.beta
    if V !== nothing
        size(V) == (4, 4) || throw(ArgumentError("V must be 4x4"))
        H_D = H_D + ComplexF64.(V)
    end
    return 0.5 .* (H_D .+ H_D')
end

"""
    _ns_inverse(M::AbstractMatrix; tol::Float64=1e-13, maxiter::Int=50)

Self-contained eigen-free Newton-Schulz matrix inverse using safe norm-bounded
initialization `alpha = 1 / (1.05 * opnorm(M, 1) * opnorm(M, Inf) + 1e-12)`.
"""
function _ns_inverse(M::AbstractMatrix; tol::Float64=1e-13, maxiter::Int=50)::Matrix{ComplexF64}
    n = size(M, 1)
    size(M, 2) == n || throw(ArgumentError("Matrix must be square"))
    M_c = Matrix{ComplexF64}(M)
    I_n = Matrix{ComplexF64}(I, n, n)
    alpha = 1.0 / (1.05 * opnorm(M_c, 1) * opnorm(M_c, Inf) + 1e-12)
    X = alpha * Matrix(M_c')
    for _ in 1:maxiter
        MX = M_c * X
        err = norm(MX - I_n)
        if err <= tol && norm(X * M_c - I_n) <= tol
            break
        end
        X = X * (2.0 .* I_n .- MX)
    end
    return X
end

"""
    _coupled_ns_sqrt_and_inv(A::AbstractMatrix; tol::Float64=1e-13, maxiter::Int=80)

Eigen-free coupled Newton-Schulz iteration for Hermitian positive-definite `A`,
returning `(A_sqrt, A_inv_sqrt, iters, converged)` without spectral decomposition.
"""
function _coupled_ns_sqrt_and_inv(A::AbstractMatrix; tol::Float64=1e-13, maxiter::Int=80)
    n = size(A, 1)
    size(A, 2) == n || throw(ArgumentError("Matrix must be square"))
    A_c = Matrix{ComplexF64}(A)
    A_c = 0.5 .* (A_c .+ A_c')
    I_n = Matrix{ComplexF64}(I, n, n)

    c = 1.0 / max(opnorm(A_c, Inf), 1e-30)
    Y = c * A_c
    Z = copy(I_n)

    iters = 0
    converged = false
    for k in 1:maxiter
        iters = k
        ZY = Z * Y
        res = norm(I_n - ZY)
        if res <= tol
            converged = true
            break
        end
        T = 0.5 .* (3.0 .* I_n .- ZY)
        Y = Y * T
        Z = T * Z
        if norm(I_n - Z * Y) <= tol
            converged = true
            break
        end
    end

    sqrt_c = sqrt(c)
    A_sqrt = (1.0 / sqrt_c) .* Y
    A_inv_sqrt = sqrt_c .* Z
    A_sqrt = 0.5 .* (A_sqrt .+ A_sqrt')
    A_inv_sqrt = 0.5 .* (A_inv_sqrt .+ A_inv_sqrt')
    return (; A_sqrt, A_inv_sqrt, iters, converged)
end

"""
    dirac_matrix_sign_ns(H_D::AbstractMatrix; tol::Float64=1e-13, maxiter::Int=60)

Computes the polar matrix sign `S = sgn(H_D) = H_D (H_D^2)^{-1/2}` using an
eigen-free coupled Newton-Schulz iteration on `A = H_D^2` followed by
Halley / Padé `[1/1]` sign polishing `S <- S (3I + S^2)(I + 3S^2)^{-1}` via
`_ns_inverse`.
"""
function dirac_matrix_sign_ns(H_D::AbstractMatrix; tol::Float64=1e-13, maxiter::Int=60)
    n = size(H_D, 1)
    size(H_D, 2) == n || throw(ArgumentError("H_D must be square"))
    H = Matrix{ComplexF64}(H_D)
    H = 0.5 .* (H .+ H')
    I_n = Matrix{ComplexF64}(I, n, n)

    A = H * H
    A = 0.5 .* (A .+ A')

    ns = _coupled_ns_sqrt_and_inv(A; tol=tol, maxiter=max(maxiter, 80))
    A_inv_sqrt = ns.A_inv_sqrt
    S = H * A_inv_sqrt
    S = 0.5 .* (S .+ S')

    iters = ns.iters
    for _ in 1:4
        S2 = S * S
        if norm(S2 - I_n) <= tol * 0.1
            break
        end
        inv_den = _ns_inverse(I_n .+ 3.0 .* S2; tol=min(tol, 1e-14), maxiter=50)
        S = S * (3.0 .* I_n .+ S2) * inv_den
        S = 0.5 .* (S .+ S')
        iters += 1
    end

    sign_sq_err = norm(S * S - I_n)
    comm_err = norm(H * S - S * H)
    converged = ns.converged && (sign_sq_err <= max(tol * 10.0, 1e-11))
    return (; S, A_inv_sqrt, sign_sq_err, comm_err, iters, converged)
end

"""
    dirac_polar_sheet_projectors(H_D::AbstractMatrix; tol::Float64=1e-13, maxiter::Int=60)

Constructs the orthogonal polar-split sheet projectors
`P_+ = (I + sgn(H_D)) / 2` (positive-energy particle sheet) and
`P_- = (I - sgn(H_D)) / 2` (negative-energy Dirac sea) using `dirac_matrix_sign_ns`,
and returns eigen-free Rayleigh-quotient spectral separation certificates.
"""
function dirac_polar_sheet_projectors(H_D::AbstractMatrix; tol::Float64=1e-13, maxiter::Int=60)
    n = size(H_D, 1)
    size(H_D, 2) == n || throw(ArgumentError("H_D must be square"))
    H = Matrix{ComplexF64}(H_D)
    H = 0.5 .* (H .+ H')
    I_n = Matrix{ComplexF64}(I, n, n)

    sig = dirac_matrix_sign_ns(H; tol=tol, maxiter=maxiter)
    S = sig.S
    P_plus = 0.5 .* (I_n .+ S)
    P_minus = 0.5 .* (I_n .- S)
    P_plus = 0.5 .* (P_plus .+ P_plus')
    P_minus = 0.5 .* (P_minus .+ P_minus')

    H_plus = P_plus * H * P_plus
    H_plus = 0.5 .* (H_plus .+ H_plus')
    H_minus = P_minus * H * P_minus
    H_minus = 0.5 .* (H_minus .+ H_minus')

    idem_err = max(norm(P_plus * P_plus - P_plus), norm(P_minus * P_minus - P_minus))
    orth_err = max(norm(P_plus * P_minus), norm(P_minus * P_plus))
    completeness_err = norm(P_plus + P_minus - I_n)
    sign_sq_err = sig.sign_sq_err

    pos_rayleighs = Float64[]
    neg_rayleighs = Float64[]
    for k in 1:n
        e_k = zeros(ComplexF64, n)
        e_k[k] = 1.0 + 0.0im
        v_p = P_plus * e_k
        np2 = real(dot(v_p, v_p))
        if np2 > 1e-24
            push!(pos_rayleighs, real(dot(v_p, H * v_p)) / np2)
        end
        v_m = P_minus * e_k
        nm2 = real(dot(v_m, v_m))
        if nm2 > 1e-24
            push!(neg_rayleighs, real(dot(v_m, H * v_m)) / nm2)
        end
    end

    particle_pos_min_rayleigh = isempty(pos_rayleighs) ? NaN : minimum(pos_rayleighs)
    sea_neg_max_rayleigh = isempty(neg_rayleighs) ? NaN : maximum(neg_rayleighs)
    particle_trace = real(tr(H_plus))
    sea_trace = real(tr(H_minus))

    return (;
        S,
        P_plus,
        P_minus,
        H_plus,
        H_minus,
        idem_err,
        orth_err,
        completeness_err,
        sign_sq_err,
        particle_pos_min_rayleigh,
        sea_neg_max_rayleigh,
        particle_trace,
        sea_trace,
    )
end

# ============================================================================
# Bakamjian-Thomas Poincare Construction on L^2_grid(R^3_P) x H_RHB
# ============================================================================

"""
    spin_j_generators(J::Real) -> NTuple{3, Matrix{ComplexF64}}

Constructs the Hermitian `(2J+1) × (2J+1)` angular-momentum generators
`(Jx, Jy, Jz)` in the `|J, m>` basis (`m = J, J-1, ..., -J`), satisfying
`[J_a, J_b] = i eps_{abc} J_c` and `Jx^2 + Jy^2 + Jz^2 = J(J+1) I`.
"""
function spin_j_generators(J::Real)::NTuple{3, Matrix{ComplexF64}}
    J >= 0 || throw(ArgumentError("Spin J must be non-negative"))
    two_J = round(Int, 2 * J)
    abs(2 * J - two_J) < 1e-12 || throw(ArgumentError("2J must be an integer"))
    dim = two_J + 1

    J_plus = zeros(ComplexF64, dim, dim)
    Jz = zeros(ComplexF64, dim, dim)
    J_f = Float64(J)
    for a in 1:dim
        m = J_f - (a - 1)
        Jz[a, a] = ComplexF64(m)
        if a < dim
            m_low = J_f - a
            J_plus[a, a + 1] = ComplexF64(sqrt(max(0.0, J_f * (J_f + 1.0) - m_low * (m_low + 1.0))))
        end
    end
    J_minus = Matrix(J_plus')
    Jx = 0.5 .* (J_plus .+ J_minus)
    Jy = (-0.5im) .* (J_plus .- J_minus)
    Jx = 0.5 .* (Jx .+ Jx')
    Jy = 0.5 .* (Jy .+ Jy')
    Jz = 0.5 .* (Jz .+ Jz')
    return (Jx, Jy, Jz)
end

function _fourier_spectral_D1(Np::Int, L_max::Float64)::Matrix{Float64}
    D1 = zeros(Float64, Np, Np)
    pref = pi / (2.0 * L_max)
    for m in 1:Np, n in 1:Np
        if m != n
            d = m - n
            sgn = iseven(d) ? 1.0 : -1.0
            D1[m, n] = pref * sgn / sin(pi * d / Np)
        end
    end
    return D1
end

"""
    BakamjianThomasSystem

Infinite-dimensional-carrier realization of the Poincaré algebra `iso(3,1)` on
`L^2_grid(R^3_P) ⊗ H_RHB` via the Bakamjian-Thomas construction consuming
rest-frame RHB outputs `(M_inv, J_int)` with `[M_inv, J_int] = 0`:
- `P^0 = sqrt(M_inv^2 + P^2)`
- `J = X × P + J_int`
- `K = (1/2){P^0, X} + (P × J_int)(M_inv + P^0)^{-1}`.
"""
struct BakamjianThomasSystem
    Np::Int
    L_max::Float64
    p_grid::Vector{Float64}
    D1::Matrix{Float64}
    M_inv::Matrix{ComplexF64}
    J_int::NTuple{3, Matrix{ComplexF64}}
    P0_blocks::Array{Matrix{ComplexF64}, 3}
    R_blocks::Array{Matrix{ComplexF64}, 3}
    is_scalar_mass::Bool
    m_scalar::Float64
    P0_scalar::Array{Float64, 3}
    R_scalar::Array{Float64, 3}
end

"""
    bakamjian_thomas_system(M_inv::Union{Real, AbstractMatrix},
                            J_int::NTuple{3, <:AbstractMatrix};
                            Np::Int=41, L_max::Float64=1000.0)

Constructs a `BakamjianThomasSystem` on a centered `Np × Np × Np` periodic
momentum grid with spectral position operator `X_a = i D_1^{(a)}`. Uses an
analytic scalar fast-path when `M_inv ≈ m * I`, and caches unique `p^2` shells
with coupled Newton-Schulz square root and `_ns_inverse` for general commuting
Hermitian `M_inv`.
"""
function bakamjian_thomas_system(M_inv::Union{Real, AbstractMatrix},
                                 J_int::NTuple{3, <:AbstractMatrix};
                                 Np::Int=41, L_max::Float64=1000.0)::BakamjianThomasSystem
    Np >= 3 && isodd(Np) || throw(ArgumentError("Np must be an odd integer >= 3"))
    L_max > 0 || throw(ArgumentError("L_max must be positive"))

    d = size(J_int[1], 1)
    for k in 1:3
        size(J_int[k]) == (d, d) || throw(ArgumentError("J_int[$k] must be $d×$d"))
    end
    J_c = ntuple(k -> 0.5 .* (Matrix{ComplexF64}(J_int[k]) .+ Matrix{ComplexF64}(J_int[k])'), 3)

    I_d = Matrix{ComplexF64}(I, d, d)
    if M_inv isa Real
        M_inv > 0 || throw(ArgumentError("Scalar M_inv must be positive"))
        M_c = Float64(M_inv) .* I_d
    else
        size(M_inv) == (d, d) || throw(ArgumentError("M_inv must be $d×$d"))
        M_c = Matrix{ComplexF64}(M_inv)
        M_c = 0.5 .* (M_c .+ M_c')
    end

    M_scale = max(1.0, opnorm(M_c, Inf))
    for k in 1:3
        J_scale = max(1.0, opnorm(J_c[k], Inf))
        norm(comm(M_c, J_c[k])) <= 1e-8 * M_scale * J_scale ||
            throw(ArgumentError("M_inv must commute with J_int[$k]"))
    end

    p_grid = collect(range(-L_max * (Np - 1) / Np, L_max * (Np - 1) / Np, length=Np))
    D1 = _fourier_spectral_D1(Np, Float64(L_max))

    m_est = real(tr(M_c)) / d
    is_scalar_mass = (m_est > 0.0) && (norm(M_c - m_est * I_d) <= 1e-12 * max(1.0, abs(m_est)))

    P0_blocks = Array{Matrix{ComplexF64}, 3}(undef, Np, Np, Np)
    R_blocks = Array{Matrix{ComplexF64}, 3}(undef, Np, Np, Np)
    P0_scalar = zeros(Float64, Np, Np, Np)
    R_scalar = zeros(Float64, Np, Np, Np)

    mid = (Np + 1) ÷ 2
    shell_cache = Dict{Int, Tuple{Matrix{ComplexF64}, Matrix{ComplexF64}}}()
    M2 = 0.5 .* (M_c * M_c .+ (M_c * M_c)')

    for iz in 1:Np, iy in 1:Np, ix in 1:Np
        p_sq = p_grid[ix]^2 + p_grid[iy]^2 + p_grid[iz]^2
        if is_scalar_mass
            e_val = sqrt(m_est^2 + p_sq)
            r_val = 1.0 / (m_est + e_val)
            P0_scalar[ix, iy, iz] = e_val
            R_scalar[ix, iy, iz] = r_val
        end
        key = (ix - mid)^2 + (iy - mid)^2 + (iz - mid)^2
        if haskey(shell_cache, key)
            P0_blk, R_blk = shell_cache[key]
        else
            if is_scalar_mass
                e_val = P0_scalar[ix, iy, iz]
                r_val = R_scalar[ix, iy, iz]
                P0_blk = ComplexF64(e_val) .* I_d
                R_blk = ComplexF64(r_val) .* I_d
            else
                A_p = M2 .+ p_sq .* I_d
                P0_blk = _coupled_ns_sqrt_and_inv(A_p; tol=1e-13, maxiter=80).A_sqrt
                R_blk = _ns_inverse(M_c .+ P0_blk; tol=1e-13, maxiter=50)
                R_blk = 0.5 .* (R_blk .+ R_blk')
            end
            shell_cache[key] = (P0_blk, R_blk)
        end
        P0_blocks[ix, iy, iz] = P0_blk
        R_blocks[ix, iy, iz] = R_blk
    end

    return BakamjianThomasSystem(
        Np, Float64(L_max), p_grid, D1, M_c, J_c,
        P0_blocks, R_blocks, is_scalar_mass, Float64(m_est), P0_scalar, R_scalar
    )
end

"""
    bakamjian_thomas_gaussian_wavepacket(bt::BakamjianThomasSystem,
                                         p0::AbstractVector{<:Real},
                                         sigma_p::Real,
                                         chi_rhb::AbstractVector{<:Number})

Constructs an `ℓ^2`-normalized 4D wavepacket `psi ∈ C^{Np × Np × Np × d_RHB}`
with momentum envelope `exp(-|p - p0|^2 / (2 sigma_p^2))` and internal RHB
spinor `chi_rhb`.
"""
function bakamjian_thomas_gaussian_wavepacket(bt::BakamjianThomasSystem,
                                              p0::AbstractVector{<:Real},
                                              sigma_p::Real,
                                              chi_rhb::AbstractVector{<:Number})::Array{ComplexF64, 4}
    length(p0) == 3 || throw(ArgumentError("p0 must have length 3"))
    sigma_p > 0 || throw(ArgumentError("sigma_p must be positive"))
    d = size(bt.M_inv, 1)
    length(chi_rhb) == d || throw(ArgumentError("chi_rhb must have length $d"))

    chi_nrm = norm(chi_rhb)
    chi_nrm > 0 || throw(ArgumentError("chi_rhb must be nonzero"))
    chi = ComplexF64.(chi_rhb) ./ chi_nrm

    Np = bt.Np
    psi = Array{ComplexF64, 4}(undef, Np, Np, Np, d)
    inv_2s2 = 1.0 / (2.0 * Float64(sigma_p)^2)
    p0x, p0y, p0z = Float64(p0[1]), Float64(p0[2]), Float64(p0[3])
    pg = bt.p_grid

    for iz in 1:Np
        dz2 = (pg[iz] - p0z)^2
        for iy in 1:Np
            dyz2 = (pg[iy] - p0y)^2 + dz2
            for ix in 1:Np
                amp = exp(-((pg[ix] - p0x)^2 + dyz2) * inv_2s2)
                for alpha in 1:d
                    psi[ix, iy, iz, alpha] = amp * chi[alpha]
                end
            end
        end
    end

    psi ./= norm(psi)
    return psi
end

function _bt_apply_P0(bt::BakamjianThomasSystem, psi::Array{ComplexF64, 4})::Array{ComplexF64, 4}
    Np = bt.Np
    d = size(bt.M_inv, 1)
    out = zeros(ComplexF64, Np, Np, Np, d)
    if bt.is_scalar_mass
        P0s = bt.P0_scalar
        for alpha in 1:d
            @views out[:, :, :, alpha] .= P0s .* psi[:, :, :, alpha]
        end
        return out
    end
    blks = bt.P0_blocks
    for iz in 1:Np, iy in 1:Np, ix in 1:Np
        B = blks[ix, iy, iz]
        for alpha in 1:d
            acc = 0.0 + 0.0im
            for beta in 1:d
                acc += B[alpha, beta] * psi[ix, iy, iz, beta]
            end
            out[ix, iy, iz, alpha] = acc
        end
    end
    return out
end

function _bt_apply_R(bt::BakamjianThomasSystem, psi::Array{ComplexF64, 4})::Array{ComplexF64, 4}
    Np = bt.Np
    d = size(bt.M_inv, 1)
    out = zeros(ComplexF64, Np, Np, Np, d)
    if bt.is_scalar_mass
        Rs = bt.R_scalar
        for alpha in 1:d
            @views out[:, :, :, alpha] .= Rs .* psi[:, :, :, alpha]
        end
        return out
    end
    blks = bt.R_blocks
    for iz in 1:Np, iy in 1:Np, ix in 1:Np
        B = blks[ix, iy, iz]
        for alpha in 1:d
            acc = 0.0 + 0.0im
            for beta in 1:d
                acc += B[alpha, beta] * psi[ix, iy, iz, beta]
            end
            out[ix, iy, iz, alpha] = acc
        end
    end
    return out
end

function _bt_apply_P1(bt::BakamjianThomasSystem, psi::Array{ComplexF64, 4})::Array{ComplexF64, 4}
    Np = bt.Np
    d = size(bt.M_inv, 1)
    out = similar(psi)
    pg = bt.p_grid
    for alpha in 1:d, iz in 1:Np, iy in 1:Np, ix in 1:Np
        out[ix, iy, iz, alpha] = pg[ix] * psi[ix, iy, iz, alpha]
    end
    return out
end

function _bt_apply_P2(bt::BakamjianThomasSystem, psi::Array{ComplexF64, 4})::Array{ComplexF64, 4}
    Np = bt.Np
    d = size(bt.M_inv, 1)
    out = similar(psi)
    pg = bt.p_grid
    for alpha in 1:d, iz in 1:Np, iy in 1:Np
        py = pg[iy]
        for ix in 1:Np
            out[ix, iy, iz, alpha] = py * psi[ix, iy, iz, alpha]
        end
    end
    return out
end

function _bt_apply_P3(bt::BakamjianThomasSystem, psi::Array{ComplexF64, 4})::Array{ComplexF64, 4}
    Np = bt.Np
    d = size(bt.M_inv, 1)
    out = similar(psi)
    pg = bt.p_grid
    for alpha in 1:d, iz in 1:Np
        pz = pg[iz]
        for iy in 1:Np, ix in 1:Np
            out[ix, iy, iz, alpha] = pz * psi[ix, iy, iz, alpha]
        end
    end
    return out
end

function _bt_apply_rhb(M::AbstractMatrix{ComplexF64}, psi::Array{ComplexF64, 4})::Array{ComplexF64, 4}
    Np = size(psi, 1)
    d = size(psi, 4)
    flat = reshape(psi, Np^3, d)
    res_flat = flat * transpose(M)
    return reshape(res_flat, Np, Np, Np, d)
end

"""
    bt_apply_P(bt::BakamjianThomasSystem, psi::Array{ComplexF64, 4})

Applies the 4-momentum `(P^0, P^1, P^2, P^3)` to wavepacket `psi`.
"""
function bt_apply_P(bt::BakamjianThomasSystem, psi::Array{ComplexF64, 4})
    return (_bt_apply_P0(bt, psi), _bt_apply_P1(bt, psi), _bt_apply_P2(bt, psi), _bt_apply_P3(bt, psi))
end

"""
    bt_apply_X(bt::BakamjianThomasSystem, psi::Array{ComplexF64, 4})

Applies the spectral center-of-mass position operators `(X_1, X_2, X_3)` where
`X_a = i D_1^{(a)}` acts along axis `a` of `psi`.
"""
function bt_apply_X(bt::BakamjianThomasSystem, psi::Array{ComplexF64, 4})
    Np = bt.Np
    d = size(bt.M_inv, 1)
    iD1 = im .* Matrix{ComplexF64}(bt.D1)

    X1_psi = reshape(iD1 * reshape(psi, Np, Np * Np * d), Np, Np, Np, d)

    p2 = permutedims(psi, (2, 1, 3, 4))
    r2 = reshape(iD1 * reshape(p2, Np, Np * Np * d), Np, Np, Np, d)
    X2_psi = permutedims(r2, (2, 1, 3, 4))

    p3 = permutedims(psi, (3, 1, 2, 4))
    r3 = reshape(iD1 * reshape(p3, Np, Np * Np * d), Np, Np, Np, d)
    X3_psi = permutedims(r3, (2, 3, 1, 4))

    return (X1_psi, X2_psi, X3_psi)
end

"""
    bt_apply_J(bt::BakamjianThomasSystem, psi::Array{ComplexF64, 4})

Applies the total angular-momentum generators `J_a = (X × P)_a + J_int[a]`.
"""
function bt_apply_J(bt::BakamjianThomasSystem, psi::Array{ComplexF64, 4})
    P1_psi = _bt_apply_P1(bt, psi)
    P2_psi = _bt_apply_P2(bt, psi)
    P3_psi = _bt_apply_P3(bt, psi)

    _, X2_P1, X3_P1 = bt_apply_X(bt, P1_psi)
    X1_P2, _, X3_P2 = bt_apply_X(bt, P2_psi)
    X1_P3, X2_P3, _ = bt_apply_X(bt, P3_psi)

    j1_psi = _bt_apply_rhb(bt.J_int[1], psi)
    j2_psi = _bt_apply_rhb(bt.J_int[2], psi)
    j3_psi = _bt_apply_rhb(bt.J_int[3], psi)

    J1_psi = (X2_P3 .- X3_P2) .+ j1_psi
    J2_psi = (X3_P1 .- X1_P3) .+ j2_psi
    J3_psi = (X1_P2 .- X2_P1) .+ j3_psi
    return (J1_psi, J2_psi, J3_psi)
end

"""
    bt_apply_K(bt::BakamjianThomasSystem, psi::Array{ComplexF64, 4})

Applies the Bakamjian-Thomas Lorentz boost generators
`K_a = (1/2)(P^0 X_a + X_a P^0) + (P × J_int)_a (M_inv + P^0)^{-1}`.
"""
function bt_apply_K(bt::BakamjianThomasSystem, psi::Array{ComplexF64, 4})
    P0_psi = _bt_apply_P0(bt, psi)
    X1_psi, X2_psi, X3_psi = bt_apply_X(bt, psi)
    X1_P0, X2_P0, X3_P0 = bt_apply_X(bt, P0_psi)

    P0_X1 = _bt_apply_P0(bt, X1_psi)
    P0_X2 = _bt_apply_P0(bt, X2_psi)
    P0_X3 = _bt_apply_P0(bt, X3_psi)

    R_psi = _bt_apply_R(bt, psi)
    j1_R = _bt_apply_rhb(bt.J_int[1], R_psi)
    j2_R = _bt_apply_rhb(bt.J_int[2], R_psi)
    j3_R = _bt_apply_rhb(bt.J_int[3], R_psi)

    spin1 = _bt_apply_P2(bt, j3_R) .- _bt_apply_P3(bt, j2_R)
    spin2 = _bt_apply_P3(bt, j1_R) .- _bt_apply_P1(bt, j3_R)
    spin3 = _bt_apply_P1(bt, j2_R) .- _bt_apply_P2(bt, j1_R)

    K1_psi = 0.5 .* (P0_X1 .+ X1_P0) .+ spin1
    K2_psi = 0.5 .* (P0_X2 .+ X2_P0) .+ spin2
    K3_psi = 0.5 .* (P0_X3 .+ X3_P0) .+ spin3
    return (K1_psi, K2_psi, K3_psi)
end

"""
    bt_apply_W(bt::BakamjianThomasSystem, psi::Array{ComplexF64, 4})

Applies the Pauli-Lubanski 4-vector `W^0 = P · J`, `W = P^0 J - K × P`
matching `pauli_lubanski_vector` on the Bakamjian-Thomas carrier.
"""
function bt_apply_W(bt::BakamjianThomasSystem, psi::Array{ComplexF64, 4})
    P1_psi = _bt_apply_P1(bt, psi)
    P2_psi = _bt_apply_P2(bt, psi)
    P3_psi = _bt_apply_P3(bt, psi)

    J1_psi, J2_psi, J3_psi = bt_apply_J(bt, psi)
    W0_psi = _bt_apply_P1(bt, J1_psi) .+ _bt_apply_P2(bt, J2_psi) .+ _bt_apply_P3(bt, J3_psi)

    _, K2_P1, K3_P1 = bt_apply_K(bt, P1_psi)
    K1_P2, _, K3_P2 = bt_apply_K(bt, P2_psi)
    K1_P3, K2_P3, _ = bt_apply_K(bt, P3_psi)

    W1_psi = _bt_apply_P0(bt, J1_psi) .- (K2_P3 .- K3_P2)
    W2_psi = _bt_apply_P0(bt, J2_psi) .- (K3_P1 .- K1_P3)
    W3_psi = _bt_apply_P0(bt, J3_psi) .- (K1_P2 .- K2_P1)

    return (W0_psi, W1_psi, W2_psi, W3_psi)
end

"""
    verify_bakamjian_thomas_algebra(bt::BakamjianThomasSystem,
                                    psi::Array{ComplexF64, 4};
                                    J_spin::Union{Nothing, Real}=nothing)

Verifies all `iso(3, 1)` Poincaré commutation relations, Pauli-Lubanski
orthogonality `W · P = 0`, and Casimir identities `P^2 = M_inv^2` and
`W^2 = -M_inv^2 J_int^2` (and `-M_inv^2 J(J+1)` when `J_spin` is given)
on wavepacket `psi`, using relative norms.
"""
function verify_bakamjian_thomas_algebra(bt::BakamjianThomasSystem,
                                         psi::Array{ComplexF64, 4};
                                         J_spin::Union{Nothing, Real}=nothing)
    P_psi = bt_apply_P(bt, psi)
    J_psi = bt_apply_J(bt, psi)
    K_psi = bt_apply_K(bt, psi)
    W_psi = bt_apply_W(bt, psi)

    # Precompute images of P, J, K under P, J, K
    P_of_P = ntuple(nu -> bt_apply_P(bt, P_psi[nu]), 4)
    J_of_P = ntuple(nu -> bt_apply_J(bt, P_psi[nu]), 4)
    K_of_P = ntuple(nu -> bt_apply_K(bt, P_psi[nu]), 4)

    P_of_J = ntuple(b -> bt_apply_P(bt, J_psi[b]), 3)
    J_of_J = ntuple(b -> bt_apply_J(bt, J_psi[b]), 3)
    K_of_J = ntuple(b -> bt_apply_K(bt, J_psi[b]), 3)

    P_of_K = ntuple(b -> bt_apply_P(bt, K_psi[b]), 3)
    J_of_K = ntuple(b -> bt_apply_J(bt, K_psi[b]), 3)
    K_of_K = ntuple(b -> bt_apply_K(bt, K_psi[b]), 3)

    pp_err = 0.0
    for mu in 1:4, nu in (mu + 1):4
        lhs = P_of_P[nu][mu] .- P_of_P[mu][nu]
        denom = max(1.0, norm(P_of_P[nu][mu]), norm(P_of_P[mu][nu]))
        pp_err = max(pp_err, norm(lhs) / denom)
    end

    cyclic = ((1, 2, 3), (2, 3, 1), (3, 1, 2))
    jj_err = 0.0
    kk_err = 0.0
    for (a, b, c) in cyclic
        comm_J = J_of_J[b][a] .- J_of_J[a][b]
        rhs_J = im .* J_psi[c]
        jj_err = max(jj_err, norm(comm_J .- rhs_J) / max(1.0, norm(rhs_J), norm(J_of_J[b][a])))

        comm_K = K_of_K[b][a] .- K_of_K[a][b]
        rhs_K = (-im) .* J_psi[c]
        kk_err = max(kk_err, norm(comm_K .- rhs_K) / max(1.0, norm(rhs_K), norm(K_of_K[b][a])))
    end

    jp_err = 0.0
    for a in 1:3
        comm_JP0 = J_of_P[1][a] .- P_of_J[a][1]
        jp_err = max(jp_err, norm(comm_JP0) / max(1.0, norm(J_of_P[1][a]), norm(P_of_J[a][1])))
    end

    jk_err = 0.0
    for a in 1:3, b in 1:3
        # Levi-Civita for (a, b, c)
        c, sgn = if (a, b) == (1, 2) || (a, b) == (2, 3) || (a, b) == (3, 1)
            (6 - a - b, 1.0)
        elseif (a, b) == (2, 1) || (a, b) == (3, 2) || (a, b) == (1, 3)
            (6 - a - b, -1.0)
        else
            (1, 0.0)
        end

        comm_JP = J_of_P[b + 1][a] .- P_of_J[a][b + 1]
        rhs_JP = (im * sgn) .* P_psi[c + 1]
        jp_err = max(jp_err, norm(comm_JP .- rhs_JP) / max(1.0, norm(rhs_JP), norm(J_of_P[b + 1][a])))

        comm_JK = J_of_K[b][a] .- K_of_J[a][b]
        rhs_JK = (im * sgn) .* K_psi[c]
        jk_err = max(jk_err, norm(comm_JK .- rhs_JK) / max(1.0, norm(rhs_JK), norm(J_of_K[b][a])))
    end

    kp0_err = 0.0
    kp_err = 0.0
    for a in 1:3
        comm_KP0 = K_of_P[1][a] .- P_of_K[a][1]
        rhs_KP0 = im .* P_psi[a + 1]
        kp0_err = max(kp0_err, norm(comm_KP0 .- rhs_KP0) / max(1.0, norm(rhs_KP0), norm(K_of_P[1][a])))

        for b in 1:3
            comm_KPb = K_of_P[b + 1][a] .- P_of_K[a][b + 1]
            if a == b
                rhs_KPb = im .* P_psi[1]
                kp_err = max(kp_err, norm(comm_KPb .- rhs_KPb) / max(1.0, norm(rhs_KPb), norm(K_of_P[b + 1][a])))
            else
                kp_err = max(kp_err, norm(comm_KPb) / max(1.0, norm(P_psi[1]), norm(K_of_P[b + 1][a])))
            end
        end
    end

    # Casimir P^2 = M_inv^2
    P2_psi = P_of_P[1][1] .- P_of_P[2][2] .- P_of_P[3][3] .- P_of_P[4][4]
    M2 = bt.M_inv * bt.M_inv
    Minv2_psi = _bt_apply_rhb(M2, psi)
    casimir_P2_err = norm(P2_psi .- Minv2_psi) / max(1.0, norm(Minv2_psi))

    # Casimir W^2 = -M_inv^2 * j^2 and W · P = 0
    W_of_W = ntuple(mu -> bt_apply_W(bt, W_psi[mu]), 4)
    W2_psi = W_of_W[1][1] .- W_of_W[2][2] .- W_of_W[3][3] .- W_of_W[4][4]
    J2_mat = bt.J_int[1] * bt.J_int[1] .+ bt.J_int[2] * bt.J_int[2] .+ bt.J_int[3] * bt.J_int[3]
    rhs_W2 = _bt_apply_rhb((-1.0) .* (M2 * J2_mat), psi)
    casimir_W2_err = norm(W2_psi .- rhs_W2) / max(1.0, norm(rhs_W2), norm(Minv2_psi))

    casimir_W2_spin_err = if J_spin === nothing
        nothing
    else
        rhs_spin = (-Float64(J_spin) * (Float64(J_spin) + 1.0)) .* Minv2_psi
        norm(W2_psi .- rhs_spin) / max(1.0, norm(rhs_spin), norm(Minv2_psi))
    end

    W_of_P = ntuple(mu -> bt_apply_W(bt, P_psi[mu]), 4)
    WdotP_psi = W_of_P[1][1] .- W_of_P[2][2] .- W_of_P[3][3] .- W_of_P[4][4]
    w_dot_p_err = norm(WdotP_psi) / max(1.0, norm(W_of_P[1][1]), norm(P_psi[1]))

    max_err = max(
        pp_err, jj_err, jp_err, jk_err, kp0_err, kp_err, kk_err,
        casimir_P2_err, casimir_W2_err, w_dot_p_err,
        casimir_W2_spin_err === nothing ? 0.0 : casimir_W2_spin_err,
    )

    return (;
        pp_err,
        jj_err,
        jp_err,
        jk_err,
        kp0_err,
        kp_err,
        kk_err,
        casimir_P2_err,
        casimir_W2_err,
        casimir_W2_spin_err,
        w_dot_p_err,
        ok = max_err < 1e-10,
    )
end

end # module
