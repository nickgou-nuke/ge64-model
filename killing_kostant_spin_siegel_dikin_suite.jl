#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
killing_kostant_spin_siegel_dikin_suite.jl

Complementary Epistemic & Numerical Verification Suite paired with:
  - InfoGeometry.Canonical.KillingKostantCubicDiracSpinBridge (M1)
  - InfoGeometry.Canonical.SiegelCayleyBerezinianDikinBridge (M2)
  - Preexisting Suites: killing_kostant_cayley_siegel_gb10.jl,
    Suite #25 (KMS Thermal Hot GDR / Dikin-KMS),
    Suite #26 (Dual-FAM / FEAST / Cayley TD-RHB),
    Suite #27 (SO(2M) Cayley TDRHB, Majorana Stars, Dual-QGT, Dikin SCF),
    and osp_supergrassmannian_berezinian_gb10.jl.

Parts:
  Part 1: All 5 low-dimensional Cartan Spin coincidences
          sl(2,R)≅spin(2,1), sl(2,C)≅spin(3,1), sp(4,R)≅spin(3,2),
          sl(4,R)≅spin(3,3), su(2,2)≅spin(4,2)
          + universal Killing Clifford embedding Ad: G -> SO(g, kappa) -> Spin(g, kappa)
            and Spin lift g_tilde * gamma(v) * g_tilde^{-1} = gamma(Ad(g) v).
  Part 2: Kostant's cubic Dirac operator D_Kostant & Parthasarathy-Kostant formula
            D_Kostant^2 = C_g ⊗ I - Δ(C_k) + (‖ρ_g‖² - ‖ρ_k‖²) I
          with diagonal k-action Δ(X) = X ⊗ I + I ⊗ ad_spin(X) on:
            - su(2) spin j ∈ {1/2, 1, 3/2} (k = 0),
            - symmetric pairs (su(3), s(u(2)⊕u(1))) and (sp(4,R), u(2)),
            - non-symmetric reductive pair (su(3), t^2) with nontrivial cubic torsion f_{abc} != 0
            (plus negative controls: dropping cubic term & omitting ad_spin in Δ(C_k)).
  Part 3: Harish-Chandra / Siegel Cayley, automorphy cocycle & Dikin-Shilov-Bruhat unification
          across Suites #25, #26, #27:
            - T > 0 KMS Fermi-Dirac R_T = (I + exp(K/T))^{-1} (0 < R_T < I, Dikin interior)
              vs Cayley W_T = I - 2 R_T (||W_T||_2 < 1, I - W_T^2 = 4 R_T(I - R_T) > 0)
              vs T -> 0 Shilov boundary (R_0^2 = R_0, W_0^† W_0 = I).
            - Sp(2g, R) determinant cocycle & OSp(2n|2b) Λ(R²) Berezinian automorphy Ber(CZ+D)
              + crossing a Bruhat horizon Ber(CZ+D) -> 0.
            - Read-only cross-validation of Suite #25, #26, #27 & OSp reports in runs/.
=#

using LinearAlgebra
using Printf
using Random

const REPORT_PATH = joinpath(@__DIR__, "runs", "killing_kostant_spin_siegel_dikin_report.txt")

# ==============================================================================
# Shared Clifford Algebra Cl(p, q) Construction (Jordan-Wigner Realization)
# ==============================================================================

"""
Construct faithful matrix generators γ_1, ..., γ_{p+q} of Cl(p, q) satisfying:
  {γ_a, γ_b} = γ_a γ_b + γ_b γ_a = 2 * sign_val * η_{ab} I
where η = diag(+1^p, -1^q).
Default sign_val = +1.0 gives γ_a^2 = +η_{aa} I (used in Part 1 Spin lifts).
Setting sign_val = -1.0 gives γ_a^2 = -η_{aa} I (standard Parthasarathy-Kostant),
and sign_val = -0.5 gives {γ_a, γ_b} = -η_{ab} I (half-norm Kostant convention).
"""
function build_clifford_generators(p::Int, q::Int; sign_val::Float64=1.0)
    n = p + q
    n == 0 && return Matrix{ComplexF64}[]
    k = max(1, cld(n, 2))
    I2 = ComplexF64[1 0; 0 1]
    sx = ComplexF64[0 1; 1 0]
    sy = ComplexF64[0 -1im; 1im 0]
    sz = ComplexF64[1 0; 0 -1]

    function tensor_chain(mats::Vector{Matrix{ComplexF64}})
        acc = mats[1]
        for idx in 2:length(mats)
            acc = kron(acc, mats[idx])
        end
        return acc
    end

    e_mats = Matrix{ComplexF64}[]
    for j in 1:k
        factors_x = [m < j ? sz : (m == j ? sx : I2) for m in 1:k]
        factors_y = [m < j ? sz : (m == j ? sy : I2) for m in 1:k]
        push!(e_mats, tensor_chain(factors_x))
        push!(e_mats, tensor_chain(factors_y))
    end

    gammas = Matrix{ComplexF64}[]
    scale = sqrt(abs(sign_val))
    for a in 1:n
        eta_a = a <= p ? 1.0 : -1.0
        target_sq = sign_val * eta_a
        pref = target_sq >= 0 ? ComplexF64(scale, 0.0) : ComplexF64(0.0, scale)
        push!(gammas, pref .* e_mats[a])
    end
    return gammas
end

function verify_clifford_relations(gammas::Vector{Matrix{ComplexF64}}, eta_diag::Vector{Float64}, sign_val::Float64)
    n = length(gammas)
    n == 0 && return 0.0
    dim = size(gammas[1], 1)
    Id = Matrix{ComplexF64}(I, dim, dim)
    err = 0.0
    for a in 1:n, b in 1:n
        anti = gammas[a] * gammas[b] .+ gammas[b] * gammas[a]
        expected = (a == b ? 2.0 * sign_val * eta_diag[a] : 0.0) .* Id
        err = max(err, norm(anti .- expected))
    end
    return err
end

# ==============================================================================
# Part 1: 5 Low-Dimensional Cartan Spin Coincidences & Universal Spin Lift
# ==============================================================================

function gram_schmidt_real_matrices(mats::Vector{Matrix{Float64}})
    basis = Matrix{Float64}[]
    for M in mats
        V = copy(M)
        for B in basis
            V .-= dot(vec(B), vec(V)) .* B
        end
        nv = norm(vec(V))
        if nv > 1e-11
            push!(basis, V ./ nv)
        end
    end
    return basis
end

function gram_schmidt_complex_matrices(mats::Vector{Matrix{ComplexF64}})
    # Real inner product Re(Tr(A^† B)) for real Lie algebras realized as complex matrices
    basis = Matrix{ComplexF64}[]
    ip(A, B) = real(dot(vec(A), vec(B)))
    for M in mats
        V = copy(M)
        for B in basis
            V .-= ip(B, V) .* B
        end
        nv = sqrt(max(0.0, ip(V, V)))
        if nv > 1e-11
            push!(basis, V ./ nv)
        end
    end
    return basis
end

function levi_civita4(i::Int, j::Int, k::Int, l::Int)
    p = (i, j, k, l)
    length(unique(p)) < 4 && return 0.0
    inv_cnt = 0
    for a in 1:4, b in (a+1):4
        if p[a] > p[b]
            inv_cnt += 1
        end
    end
    return iseven(inv_cnt) ? 1.0 : -1.0
end

function hodge_dual_4(S::Matrix{T}) where T
    out = zeros(T, 4, 4)
    for i in 1:4, j in 1:4
        s = zero(T)
        for k in 1:4, l in 1:4
            eps = levi_civita4(i, j, k, l)
            if eps != 0.0
                s += 0.5 * eps * S[k, l]
            end
        end
        out[i, j] = s
    end
    return out
end

function pfaffian_pairing(S1::Matrix{T}, S2::Matrix{T}) where T
    # <S1, S2>_Pf = (1/8) sum_{ijkl} eps_{ijkl} S1[i,j] S2[k,l]
    val = zero(T)
    for i in 1:4, j in 1:4, k in 1:4, l in 1:4
        eps = levi_civita4(i, j, k, l)
        if eps != 0.0
            val += 0.125 * eps * S1[i, j] * S2[k, l]
        end
    end
    return val
end

"""
Construct an orthonormalized basis of a pseudo-Euclidean space V of dimension m
with symmetric bilinear form B_mat (real symmetric) -> returns (basis_vectors, eta_diag).
"""
function orthonormalize_bilinear_basis(B_mat::Matrix{Float64})
    F = eigen(Symmetric(0.5 .* (B_mat .+ B_mat')))
    # Put positive eigenvalues first (+1), negative eigenvalues second (-1)
    pos_idx = sort(findall(>(1e-9), F.values); rev=true)
    neg_idx = sort(findall(<(-1e-9), F.values))
    perm = vcat(pos_idx, neg_idx)
    @assert length(perm) == size(B_mat, 1) "Bilinear form is degenerate!"
    cols = Vector{Vector{Float64}}()
    eta = Float64[]
    for idx in perm
        lam = F.values[idx]
        push!(cols, F.vectors[:, idx] ./ sqrt(abs(lam)))
        push!(eta, lam > 0 ? 1.0 : -1.0)
    end
    T = hcat(cols...) # V[:, a] is a-th pseudo-orthonormal basis vector; T' * B_mat * T == Diagonal(eta)
    return T, eta
end

function build_coincidence_algebra(kind::Symbol)
    if kind == :sl2_R
        # sl(2, R) ≅ so(2, 1)
        bk = [ComplexF64[0 1; -1 0]]
        bp = [ComplexF64[1 0; 0 -1], ComplexF64[0 1; 1 0]]
        bk = gram_schmidt_complex_matrices(bk)
        bp = gram_schmidt_complex_matrices(bp)
        B_g = vcat(bp, bk) # p first, k second

        # Faithful 3D representation on sl(2, R) itself via Killing-orthonormal basis
        # Wait: use explicit traceless symmetric/skew representation on R^{2,1}
        # Map A ∈ sl(2, R) to action on symmetric 2x2 matrices? No: A * S + S * A^T on Sym_2(R) (dim 3)!
        # Let Sym_2(R) have metric <S1, S2> = Tr(S1 J2 S2 J2) where J2 = [0 1; -1 0]!
        # Let's check: Tr(S J2 S J2) = 2 det(S)! For g ∈ SL(2, R), det(g S g^T) = det(S)!
        # Signature of 2 det(S) on {[1 0; 0 1], [1 0; 0 -1], [0 1; 1 0]} is (+2, -4)? Wait:
        # det([1 0; 0 1]) = +1, det([1 0; 0 -1]) = -1, det([0 1; 1 0]) = -1 -> (-2, +1) -> flip sign -> (+2, -1)!
        V_basis = [
            ComplexF64[1 0; 0 -1],
            ComplexF64[0 1; 1 0],
            ComplexF64[1 0; 0 1],
        ]
        # Bilinear form B(S1, S2) = -Tr(S1 J2 S2 J2) = Tr(S1 * adj(S2))? Check:
        # For S = [a b; b c], det(S) = ac - b^2. Polarize: -((a1 c2 + c1 a2)/2 - b1 b2)
        # With J2 = [0 1; -1 0], -Tr(S1 J2 S2 J2) = a1 c2 + c1 a2 - 2 b1 b2:
        # On [1 0; 0 -1]: -2 < 0; on [0 1; 1 0]: -2 < 0; on [1 0; 0 1]: +2 > 0!
        # Flip overall sign: +Tr(S1 J2 S2 J2) gives (+2, -1)!
        J2 = ComplexF64[0 1; -1 0]
        form_fn = (S1, S2) -> real(tr(S1 * J2 * S2 * J2))
        act_fn = (X, S) -> X * S .+ S * transpose(X)
        p_so, q_so = 2, 1

    elseif kind == :sl2_C
        # sl(2, C) ≅ so(3, 1)
        # Cartan split: p = Hermitian traceless (3D), k = skew-Hermitian traceless (3D)
        s1 = ComplexF64[0 1; 1 0]
        s2 = ComplexF64[0 -1im; 1im 0]
        s3 = ComplexF64[1 0; 0 -1]
        bp = gram_schmidt_complex_matrices([s1, s2, s3])
        bk = gram_schmidt_complex_matrices([1im .* s1, 1im .* s2, 1im .* s3])
        B_g = vcat(bp, bk)

        # Minkowski space R^{3,1} realized as 2x2 Hermitian matrices H:
        # H = v4 I + v1 s1 + v2 s2 + v3 s3, det(H) = v4^2 - v1^2 - v2^2 - v3^2 = -<v, v>_{3,1}
        # Action: X . H = X * H + H * X^† preserves -det(H) polarized!
        V_basis = [s1, s2, s3, ComplexF64[1 0; 0 1]]
        # Polarized form: <H1, H2> = -(Tr(H1) Tr(H2) - Tr(H1 H2)) / 2?
        # Check: for H = v4 I + v.s: Tr(H) = 2 v4, Tr(H^2) = 2(v4^2 + |v|^2).
        # -(Tr(H)^2 - Tr(H^2))/2 = -(4 v4^2 - 2 v4^2 - 2|v|^2)/2 = |v|^2 - v4^2! Exact (+3, -1)!
        form_fn = (H1, H2) -> -0.5 * real(tr(H1) * tr(H2) - tr(H1 * H2))
        act_fn = (X, H) -> X * H .+ H * X'
        p_so, q_so = 3, 1

    elseif kind == :sp4_R
        # sp(4, R) ≅ so(3, 2)
        J4 = Float64[0 0 1 0; 0 0 0 1; -1 0 0 0; 0 -1 0 0]
        raw_k = Matrix{ComplexF64}[]
        raw_p = Matrix{ComplexF64}[]
        for i in 1:4, j in 1:4
            E = zeros(Float64, 4, 4); E[i, j] = 1.0
            X = J4 * (0.5 .* (E .+ E'))
            Xk = 0.5 .* (X .- X')
            Xp = 0.5 .* (X .+ X')
            norm(Xk) > 1e-12 && push!(raw_k, ComplexF64.(Xk))
            norm(Xp) > 1e-12 && push!(raw_p, ComplexF64.(Xp))
        end
        bk = gram_schmidt_complex_matrices(raw_k)
        bp = gram_schmidt_complex_matrices(raw_p)
        B_g = vcat(bp, bk)

        # V_5 = { skew 4x4 real S : Tr(J4 S) = 0 } with invariant form Tr(J4 S1 J4 S2) of sig (+3, -2)
        function E_skew(i, j)
            M = zeros(ComplexF64, 4, 4); M[i, j] = 1.0; M[j, i] = -1.0; return M
        end
        V_basis = [
            E_skew(1, 2),
            E_skew(3, 4),
            E_skew(1, 4),
            E_skew(2, 3),
            E_skew(1, 3) .- E_skew(2, 4),
        ]
        J4c = ComplexF64.(J4)
        form_fn = (S1, S2) -> real(tr(J4c * S1 * J4c * S2))
        act_fn = (X, S) -> X * S .+ S * transpose(X)
        p_so, q_so = 3, 2

    elseif kind == :sl4_R
        # sl(4, R) ≅ so(3, 3)
        raw_k = Matrix{ComplexF64}[]
        raw_p = Matrix{ComplexF64}[]
        for i in 1:4, j in 1:4
            E = zeros(Float64, 4, 4); E[i, j] = 1.0
            X = E .- (tr(E) / 4.0) .* Matrix{Float64}(I, 4, 4)
            Xk = 0.5 .* (X .- X')
            Xp = 0.5 .* (X .+ X')
            norm(Xk) > 1e-12 && push!(raw_k, ComplexF64.(Xk))
            norm(Xp) > 1e-12 && push!(raw_p, ComplexF64.(Xp))
        end
        bk = gram_schmidt_complex_matrices(raw_k)
        bp = gram_schmidt_complex_matrices(raw_p)
        B_g = vcat(bp, bk)

        # V_6 = Lambda^2(R^4) with invariant Pfaffian pairing (+3, -3)
        function E_skew4(i, j)
            M = zeros(ComplexF64, 4, 4); M[i, j] = 1.0; M[j, i] = -1.0; return M
        end
        V_basis = [E_skew4(i, j) for i in 1:4 for j in (i+1):4]
        form_fn = (S1, S2) -> real(pfaffian_pairing(S1, S2))
        act_fn = (X, S) -> X * S .+ S * transpose(X)
        p_so, q_so = 3, 3

    elseif kind == :su2_2
        # su(2, 2) ≅ so(4, 2)
        eta22 = ComplexF64.(Diagonal([1.0, 1.0, -1.0, -1.0]))
        raw_k = Matrix{ComplexF64}[]
        raw_p = Matrix{ComplexF64}[]
        # General X ∈ su(2,2): η22 X^† + X η22 = 0, Tr(X) = 0
        # Write X = [A B; B^† D] with A^† = -A, D^† = -D, Tr(A)+Tr(D)=0 (k) and B ∈ M_2(C) (p)
        for i in 1:4, j in 1:4, z in (1.0 + 0im, 0.0 + 1im)
            E = zeros(ComplexF64, 4, 4); E[i, j] = z
            # Project onto su(2,2): X_raw = E - η22 E^† η22, then subtract trace/4 * I if traceless
            X = E .- eta22 * E' * eta22
            # Wait: check η22 X^† + X η22 = η22 (E^† - η22 E η22) + (E - η22 E^† η22) η22 = 0!
            X .-= (tr(X) / 4.0) .* Matrix{ComplexF64}(I, 4, 4)
            # Cartan involution θ(X) = η22 X η22 = -X^†
            Xk = 0.5 .* (X .+ eta22 * X * eta22)
            Xp = 0.5 .* (X .- eta22 * X * eta22)
            norm(Xk) > 1e-12 && push!(raw_k, Xk)
            norm(Xp) > 1e-12 && push!(raw_p, Xp)
        end
        bk = gram_schmidt_complex_matrices(raw_k)
        bp = gram_schmidt_complex_matrices(raw_p)
        B_g = vcat(bp, bk)

        # V_6^R = { S ∈ Λ^2(C^4) : τ(S) = η22 (*conj(S)) η22 = S }
        # Form: -<S1, S2>_Pf has exact signature (+4, -2)!
        function E_sk(i, j)
            M = zeros(ComplexF64, 4, 4); M[i, j] = 1.0; M[j, i] = -1.0; return M
        end
        V_basis = [
            E_sk(1, 2) .+ E_sk(3, 4),
            1im .* (E_sk(1, 2) .- E_sk(3, 4)),
            E_sk(1, 3) .- E_sk(4, 2),
            1im .* (E_sk(1, 3) .+ E_sk(4, 2)),
            E_sk(1, 4) .- E_sk(2, 3),
            1im .* (E_sk(1, 4) .+ E_sk(2, 3)),
        ]
        # Verify τ(V) == V on all 6 basis elements
        for S in V_basis
            tau_S = eta22 * hodge_dual_4(conj.(S)) * eta22
            @assert norm(tau_S .- S) < 1e-14
        end
        form_fn = (S1, S2) -> -real(pfaffian_pairing(S1, S2))
        act_fn = (X, S) -> X * S .+ S * transpose(X)
        p_so, q_so = 4, 2
    else
        error("Unknown coincidence algebra $kind")
    end

    # Build raw bilinear matrix G_V on V_basis and orthonormalize to η_{p,q}
    mV = length(V_basis)
    G_V = [form_fn(V_basis[i], V_basis[j]) for i in 1:mV, j in 1:mV]
    T_V, eta_V = orthonormalize_bilinear_basis(G_V)
    @assert count(>(0), eta_V) == p_so && count(<(0), eta_V) == q_so

    # Express V_onb[a] in terms of V_basis
    V_onb = [sum(T_V[i, a] .* V_basis[i] for i in 1:mV) for a in 1:mV]
    # Check G_onb == Diagonal(eta_V)
    G_onb = [form_fn(V_onb[a], V_onb[b]) for a in 1:mV, b in 1:mV]
    @assert norm(G_onb .- Diagonal(eta_V)) < 1e-13

    # Map each generator T_a ∈ B_g to its mV x mV matrix in so(p_so, q_so)
    # Since (X . V_onb[b]) = sum_c phi_X[c, b] V_onb[c], extract phi_X[c, b] = eta_V[c] * form_fn(V_onb[c], X . V_onb[b])
    phi_gens = Matrix{Float64}[]
    for X in B_g
        M = zeros(Float64, mV, mV)
        for b in 1:mV
            W = act_fn(X, V_onb[b])
            for c in 1:mV
                M[c, b] = eta_V[c] * form_fn(V_onb[c], W)
            end
        end
        push!(phi_gens, M)
    end

    return (; kind, B_g, np=length(bp), nk=length(bk), p_so, q_so, eta_V, phi_gens)
end

function run_part1_coincidences_and_spin_lifts(rng::AbstractRNG, logline)
    logline("\n--- PART 1: All 5 Low-Dimensional Cartan Spin Coincidences & Universal Spin Lift ---")
    specs = [
        (:sl2_R, "sl(2,R) ≅ spin(2,1)",  3, 2, 1),
        (:sl2_C, "sl(2,C) ≅ spin(3,1)",  6, 3, 3),
        (:sp4_R, "sp(4,R) ≅ spin(3,2)", 10, 6, 4),
        (:sl4_R, "sl(4,R) ≅ spin(3,3)", 15, 9, 6),
        (:su2_2, "su(2,2) ≅ spin(4,2)", 15, 8, 7),
    ]

    max_sc_err = 0.0
    max_so_err = 0.0
    max_ad_inv_err = 0.0
    max_spin_so_err = 0.0
    max_spin_kill_err = 0.0

    for (kind, label, exp_dim, exp_np, exp_nk) in specs
        alg = build_coincidence_algebra(kind)
        d = length(alg.B_g)
        @assert d == exp_dim && alg.np == exp_np && alg.nk == exp_nk

        # 1. Adjoint matrices ad(T_a) and Killing form κ_ab = Tr(ad(T_a) ad(T_b))
        # Using real inner product Re(Tr(B_g[c]^† * comm)) on orthonormalized B_g
        ip(A, B) = real(dot(vec(A), vec(B)))
        ad_mats = [zeros(Float64, d, d) for _ in 1:d]
        for a in 1:d, b in 1:d
            comm = alg.B_g[a] * alg.B_g[b] .- alg.B_g[b] * alg.B_g[a]
            for c in 1:d
                ad_mats[a][c, b] = ip(alg.B_g[c], comm)
            end
        end
        kappa = [tr(ad_mats[a] * ad_mats[b]) for a in 1:d, b in 1:d]
        kevs = eigvals(Symmetric(0.5 .* (kappa .+ kappa')))
        n_pos = count(>(1e-9), kevs)
        n_neg = count(<(-1e-9), kevs)
        @assert n_pos == exp_np && n_neg == exp_nk

        # 2. Verify so(p,q) invariance & Lie bracket preservation φ([A,B]) = [φ(A), φ(B)]
        eta_so = Diagonal(alg.eta_V)
        mV = length(alg.eta_V)
        so_err = 0.0
        sc_so_err = 0.0
        for a in 1:d
            M = alg.phi_gens[a]
            so_err = max(so_err, norm(eta_so * M .+ M' * eta_so))
            for b in 1:d
                comm_so = alg.phi_gens[a] * alg.phi_gens[b] .- alg.phi_gens[b] * alg.phi_gens[a]
                expected_so = sum(ad_mats[a][c, b] .* alg.phi_gens[c] for c in 1:d)
                sc_so_err = max(sc_so_err, norm(comm_so .- expected_so))
            end
        end

        # 3. Cl(p,q) bivector embedding ψ: so(p,q) -> spin(p,q) ⊂ Cl(p,q)^even
        # ψ(M) = (1/4) ∑_{i,j} (η M)_{ij} γ^i γ^j, where {γ_i, γ_j} = +2 η_{ij} I, γ^i = η_{ii} γ_i
        gam_so = build_clifford_generators(alg.p_so, alg.q_so; sign_val=1.0)
        cl_so_err = verify_clifford_relations(gam_so, alg.eta_V, 1.0)
        @assert cl_so_err < 1e-13
        gam_so_up = [alg.eta_V[i] .* gam_so[i] for i in 1:mV]

        function so_to_spin_bivector(M::Matrix{Float64})
            XM = eta_so * M
            dim_cl = size(gam_so[1], 1)
            B = zeros(ComplexF64, dim_cl, dim_cl)
            for i in 1:mV, j in 1:mV
                abs(XM[i, j]) > 1e-15 && (B .+= (0.25 * XM[i, j]) .* (gam_so_up[i] * gam_so_up[j]))
            end
            return B
        end

        spin_gens = [so_to_spin_bivector(M) for M in alg.phi_gens]
        sc_spin_err = 0.0
        for a in 1:d, b in 1:d
            comm_cl = spin_gens[a] * spin_gens[b] .- spin_gens[b] * spin_gens[a]
            expected_cl = sum(ad_mats[a][c, b] .* spin_gens[c] for c in 1:d)
            sc_spin_err = max(sc_spin_err, norm(comm_cl .- expected_cl))
        end
        sc_err = max(sc_so_err, sc_spin_err)

        # 4. Verify Spin(p,q) lift on R^{p,q}: g_tilde γ(v) g_tilde^{-1} = γ(Λ v)
        coeffs = 0.25 .* randn(rng, d)
        X_so = sum(coeffs[a] .* alg.phi_gens[a] for a in 1:d)
        Lam = exp(X_so)
        so_group_err = norm(Lam' * eta_so * Lam .- eta_so)
        B_cl = so_to_spin_bivector(X_so)
        g_tilde_so = exp(B_cl)
        v_so = randn(rng, mV)
        gam_v = sum(v_so[i] .* gam_so[i] for i in 1:mV)
        v_rot = Lam * v_so
        gam_v_rot = sum(v_rot[i] .* gam_so[i] for i in 1:mV)
        spin_so_lift_err = norm(g_tilde_so * gam_v * inv(g_tilde_so) .- gam_v_rot) / max(1.0, norm(gam_v_rot))

        # 5. Universal Killing + Kostant Clifford Spin Lift on Cl(g, κ):
        # Orthonormalize κ -> T_k' κ T_k = η_g = diag(+1^np, -1^nk)
        T_k, eta_g = orthonormalize_bilinear_basis(kappa)
        T_k_inv = inv(T_k)
        # In κ-orthonormal basis: ad_k(x) = T_k_inv * ad_raw(x) * T_k ∈ so(np, nk)
        ad_x_raw = sum(coeffs[a] .* ad_mats[a] for a in 1:d)
        Ad_g_raw = exp(ad_x_raw)
        ad_inv_err = norm(Ad_g_raw' * kappa * Ad_g_raw .- kappa) / max(1.0, norm(kappa))

        X_kill_onb = T_k_inv * ad_x_raw * T_k
        @assert norm(Diagonal(eta_g) * X_kill_onb .+ X_kill_onb' * Diagonal(eta_g)) < 1e-12
        Ad_g_onb = exp(X_kill_onb)

        gam_g = build_clifford_generators(exp_np, exp_nk; sign_val=1.0)
        @assert verify_clifford_relations(gam_g, eta_g, 1.0) < 1e-13
        gam_g_up = [eta_g[i] .* gam_g[i] for i in 1:d]
        XM_k = Diagonal(eta_g) * X_kill_onb
        dim_cl_g = size(gam_g[1], 1)
        B_kill = zeros(ComplexF64, dim_cl_g, dim_cl_g)
        for i in 1:d, j in 1:d
            abs(XM_k[i, j]) > 1e-15 && (B_kill .+= (0.25 * XM_k[i, j]) .* (gam_g_up[i] * gam_g_up[j]))
        end
        g_tilde_kill = exp(B_kill)
        v_g = randn(rng, d)
        gam_vg = sum(v_g[i] .* gam_g[i] for i in 1:d)
        vg_rot = Ad_g_onb * v_g
        gam_vg_rot = sum(vg_rot[i] .* gam_g[i] for i in 1:d)
        spin_kill_lift_err = norm(g_tilde_kill * gam_vg * inv(g_tilde_kill) .- gam_vg_rot) / max(1.0, norm(gam_vg_rot))

        logline(@sprintf("  %-22s dim=%2d κ=(+%d,-%d) | struct_err=%.2e | Ad^TκAd-κ=%.2e | Spin(p,q)=%.2e | Spin(g,κ)=%.2e",
                         label, d, n_pos, n_neg, sc_err, ad_inv_err, spin_so_lift_err, spin_kill_lift_err))

        @assert sc_err < 1e-13
        @assert so_err < 1e-13 && so_group_err < 1e-13
        @assert ad_inv_err < 1e-13
        @assert spin_so_lift_err < 1e-13
        @assert spin_kill_lift_err < 1e-13

        max_sc_err = max(max_sc_err, sc_err)
        max_so_err = max(max_so_err, so_err, so_group_err)
        max_ad_inv_err = max(max_ad_inv_err, ad_inv_err)
        max_spin_so_err = max(max_spin_so_err, spin_so_lift_err)
        max_spin_kill_err = max(max_spin_kill_err, spin_kill_lift_err)
    end
    logline(@sprintf("  Summary max residuals: struct=%.2e | so_invar=%.2e | Ad_κ=%.2e | Spin(p,q)=%.2e | Spin(g,κ)=%.2e",
                     max_sc_err, max_so_err, max_ad_inv_err, max_spin_so_err, max_spin_kill_err))
end

# ==============================================================================
# Part 2: Kostant's Cubic Dirac Operator & Parthasarathy-Kostant Formula
# ==============================================================================

"""
Generic Kostant Cubic Dirac verifier for any reductive orthogonal pair (g, k) with g = k ⊕ p:
  - p_basis: basis {e_a} of p, k_basis: basis {e_i} of k
  - B_mat_basis: non-degenerate ad-invariant form B on B_g = vcat(p_basis, k_basis),
    diagonalized such that B(e_a, e_b) = η_p[a] δ_{ab} and B(e_i, e_j) = η_k[i] δ_{ij}.
  - rho_p, rho_k: representation matrices ρ(e_a), ρ(e_i) on representation space V_ρ.
  - cliff_mode: :standard ({γ^a, γ^b} = -2 η^{ab} I, cubic coeff = 1/12)
                or :half_norm ({γ^a, γ^b} = -η^{ab} I, cubic coeff = 1/6)
  - expected_rho_sq_diff: ||ρ_g||^2 - ||ρ_k||^2 (in the :standard B-norm; scaled by 1/2 in :half_norm)
"""
function check_kostant_cubic_dirac(
    label::String,
    p_mats::Vector{Matrix{ComplexF64}},
    k_mats::Vector{Matrix{ComplexF64}},
    eta_p::Vector{Float64},
    eta_k::Vector{Float64},
    rho_p::Vector{Matrix{ComplexF64}},
    rho_k::Vector{Matrix{ComplexF64}},
    form_fn,
    expected_rho_sq_diff::Float64;
    cliff_mode::Symbol = :half_norm,
    test_negative_controls::Bool = false,
)
    m_p = length(p_mats)
    r_k = length(k_mats)
    dim_rho = size(rho_p[1], 1)
    I_rho = Matrix{ComplexF64}(I, dim_rho, dim_rho)

    # Verify B-orthonormality & orthogonality B(k, p) = 0
    for a in 1:m_p, b in 1:m_p
        @assert abs(form_fn(p_mats[a], p_mats[b]) - (a == b ? eta_p[a] : 0.0)) < 1e-12
    end
    for i in 1:r_k, j in 1:r_k
        @assert abs(form_fn(k_mats[i], k_mats[j]) - (i == j ? eta_k[i] : 0.0)) < 1e-12
    end
    for a in 1:m_p, i in 1:r_k
        @assert abs(form_fn(p_mats[a], k_mats[i])) < 1e-12
    end

    # Structure constants:
    # f_{abc} = B([e_a, e_b], e_c) (totally antisymmetric on p)
    # f_{iab} = B([e_i, e_a], e_b) = B(e_i, [e_a, e_b])
    f_ppp = zeros(Float64, m_p, m_p, m_p)
    for a in 1:m_p, b in 1:m_p, c in 1:m_p
        comm = p_mats[a] * p_mats[b] .- p_mats[b] * p_mats[a]
        f_ppp[a, b, c] = real(form_fn(comm, p_mats[c]))
    end
    f_kpp = zeros(Float64, r_k, m_p, m_p)
    for i in 1:r_k, a in 1:m_p, b in 1:m_p
        comm = k_mats[i] * p_mats[a] .- p_mats[a] * k_mats[i]
        f_kpp[i, a, b] = real(form_fn(comm, p_mats[b]))
    end

    # Build Clifford algebra on p:
    # Under :half_norm: {γ_a, γ_b} = -η_p[a] δ_{ab} I => sign_val = -0.5, cubic coeff = 1/6, Casimir factor = 1/2
    # Under :standard:  {γ_a, γ_b} = -2 η_p[a] δ_{ab} I => sign_val = -1.0, cubic coeff = 1/12, Casimir factor = 1
    sign_val = cliff_mode == :half_norm ? -0.5 : -1.0
    cubic_c  = cliff_mode == :half_norm ? (1.0 / 6.0) : (1.0 / 12.0)
    cas_fac  = cliff_mode == :half_norm ? 0.5 : 1.0

    # Note: build_clifford_generators(p_count, q_count) assumes +1 entries first, -1 entries second.
    # Here we verify eta_p has all +1 first or build directly with matching signs:
    n_pos_p = count(>(0), eta_p)
    n_neg_p = count(<(0), eta_p)
    @assert eta_p == vcat(ones(n_pos_p), -ones(n_neg_p))
    gam = build_clifford_generators(n_pos_p, n_neg_p; sign_val=sign_val)
    @assert verify_clifford_relations(gam, eta_p, sign_val) < 1e-13
    dim_spin = size(gam[1], 1)
    I_spin = Matrix{ComplexF64}(I, dim_spin, dim_spin)
    gam_up = [eta_p[a] .* gam[a] for a in 1:m_p]

    # Kostant linear term D1 = ∑_a ρ(e_a) ⊗ γ^a
    D1 = zeros(ComplexF64, dim_rho * dim_spin, dim_rho * dim_spin)
    for a in 1:m_p
        D1 .+= kron(rho_p[a], gam_up[a])
    end

    # Kostant cubic torsion term D3 = c ∑_{a,b,c} f_{abc} I ⊗ γ^a γ^b γ^c
    G_cubic = zeros(ComplexF64, dim_spin, dim_spin)
    max_f_ppp = maximum(abs, f_ppp; init=0.0)
    for a in 1:m_p, b in 1:m_p, c in 1:m_p
        val = f_ppp[a, b, c]
        abs(val) > 1e-14 && (G_cubic .+= (cubic_c * val) .* (gam_up[a] * gam_up[b] * gam_up[c]))
    end
    D3 = kron(I_rho, G_cubic)
    D_kostant = D1 .+ D3

    # Spin representation ad_spin(e_i):
    # Under :half_norm ({γ^a, γ_b} = -δ^a_b I): ad_spin(e_i) = +(1/2) ∑_{a,b} f_{iab} γ^a γ^b
    # Under :standard  ({γ^a, γ_b} = -2 δ^a_b I): ad_spin(e_i) = +(1/4) ∑_{a,b} f_{iab} γ^a γ^b
    spin_c = cliff_mode == :half_norm ? 0.5 : 0.25
    ad_spin = Matrix{ComplexF64}[]
    spin_comm_err = 0.0
    for i in 1:r_k
        S_i = zeros(ComplexF64, dim_spin, dim_spin)
        for a in 1:m_p, b in 1:m_p
            val = f_kpp[i, a, b]
            abs(val) > 1e-14 && (S_i .+= (spin_c * val) .* (gam_up[a] * gam_up[b]))
        end
        # Check [S_i, γ_c] == γ([e_i, e_c]) = ∑_b f_{ic}^b γ_b
        for c in 1:m_p
            lhs = S_i * gam[c] .- gam[c] * S_i
            rhs = sum((f_kpp[i, c, b] * eta_p[b]) .* gam[b] for b in 1:m_p)
            spin_comm_err = max(spin_comm_err, norm(lhs .- rhs))
        end
        push!(ad_spin, S_i)
    end
    @assert spin_comm_err < 1e-12

    # Casimirs in B-convention (with positive-definite compact convention C = -∑ e_α e^α):
    C_p_rho = -sum(eta_p[a] .* (rho_p[a] * rho_p[a]) for a in 1:m_p)
    C_k_rho = r_k == 0 ? zeros(ComplexF64, dim_rho, dim_rho) : -sum(eta_k[i] .* (rho_k[i] * rho_k[i]) for i in 1:r_k)
    C_g_rho = C_p_rho .+ C_k_rho

    # Diagonal k-Casimir Δ(C_k) = -∑_i η_k[i] Δ(e_i)^2 where Δ(e_i) = ρ(e_i) ⊗ I + I ⊗ ad_spin(e_i)
    Delta_C_k = zeros(ComplexF64, dim_rho * dim_spin, dim_rho * dim_spin)
    for i in 1:r_k
        Delta_ei = kron(rho_k[i], I_spin) .+ kron(I_rho, ad_spin[i])
        Delta_C_k .-= eta_k[i] .* (Delta_ei * Delta_ei)
    end

    I_tot = Matrix{ComplexF64}(I, dim_rho * dim_spin, dim_rho * dim_spin)
    rhs = cas_fac .* (kron(C_g_rho, I_spin) .- Delta_C_k .+ expected_rho_sq_diff .* I_tot)
    res_err = norm(D_kostant * D_kostant .- rhs) / max(1.0, norm(rhs))

    # Optional negative controls (for non-symmetric reductive pair (su(3), t^2))
    no_cubic_err = 0.0
    no_adspin_err = 0.0
    if test_negative_controls
        no_cubic_err = norm(D1 * D1 .- rhs)
        Delta_C_k_naive = kron(C_k_rho, I_spin)
        rhs_naive = cas_fac .* (kron(C_g_rho, I_spin) .- Delta_C_k_naive .+ expected_rho_sq_diff .* I_tot)
        no_adspin_err = norm(D_kostant * D_kostant .- rhs_naive)
    end

    return (; label, dim_rho, dim_spin, max_f_ppp, spin_comm_err, res_err, no_cubic_err, no_adspin_err)
end

function build_su2_spin_j(j::Float64)
    # Spin-j representation of su(2) basis [e_a, e_b] = ∑ ε_{abc} e_c
    # J_z |m> = m |m>, J_+ |m> = sqrt(j(j+1) - m(m+1)) |m+1>
    dim = round(Int, 2 * j + 1)
    ms = [j - (idx - 1) for idx in 1:dim]
    Jp = zeros(ComplexF64, dim, dim)
    Jz = zeros(ComplexF64, dim, dim)
    for idx in 1:dim
        Jz[idx, idx] = ms[idx]
        if idx > 1
            m_low = ms[idx]
            Jp[idx - 1, idx] = sqrt(j * (j + 1) - m_low * (m_low + 1))
        end
    end
    Jm = Jp'
    Jx = 0.5 .* (Jp .+ Jm)
    Jy = -0.5im .* (Jp .- Jm)
    # Skew-Hermitian generators e_a = -i J_a satisfy [e_1, e_2] = e_3 etc.
    return [-1im .* Jx, -1im .* Jy, -1im .* Jz]
end

function build_su3_basis()
    # 8 skew-Hermitian generators of su(3) orthonormal w.r.t. B(X, Y) = -Tr(X Y)
    # Put t^2 (diagonal) or s(u(2)⊕u(1)) separately as needed.
    # Let λ_1..λ_8 be standard Gell-Mann matrices; T_a = (i / sqrt(2)) λ_a satisfies -Tr(T_a T_b) = δ_{ab}.
    L1 = ComplexF64[0 1 0; 1 0 0; 0 0 0]
    L2 = ComplexF64[0 -1im 0; 1im 0 0; 0 0 0]
    L3 = ComplexF64[1 0 0; 0 -1 0; 0 0 0]
    L4 = ComplexF64[0 0 1; 0 0 0; 1 0 0]
    L5 = ComplexF64[0 0 -1im; 0 0 0; 1im 0 0]
    L6 = ComplexF64[0 0 0; 0 0 1; 0 1 0]
    L7 = ComplexF64[0 0 0; 0 0 -1im; 0 1im 0]
    L8 = (1.0 / sqrt(3.0)) .* ComplexF64[1 0 0; 0 1 0; 0 0 -2]
    return [(1im / sqrt(2.0)) .* L for L in (L1, L2, L3, L4, L5, L6, L7, L8)]
end

function adjoint_rep_mats(p_mats::Vector{Matrix{ComplexF64}}, k_mats::Vector{Matrix{ComplexF64}},
                          eta_p::Vector{Float64}, eta_k::Vector{Float64}, form_fn)
    all_mats = vcat(p_mats, k_mats)
    eta_all = vcat(eta_p, eta_k)
    d = length(all_mats)
    ad_all = Matrix{ComplexF64}[]
    for X in all_mats
        M = zeros(ComplexF64, d, d)
        for b in 1:d
            comm = X * all_mats[b] .- all_mats[b] * X
            for c in 1:d
                M[c, b] = eta_all[c] * form_fn(all_mats[c], comm)
            end
        end
        push!(ad_all, M)
    end
    return ad_all[1:length(p_mats)], ad_all[(length(p_mats)+1):d]
end

function run_part2_kostant_cubic_dirac(logline)
    logline("\n--- PART 2: Kostant Cubic Dirac Operator & Parthasarathy-Kostant Formula ---")
    logline("  Conventions tested: half-norm {γ^a, γ^b} = -κ^{ab} I (cubic +1/6) & standard {γ^a, γ^b} = -2κ^{ab} I (cubic +1/12)")

    # 2A. su(2) spin j ∈ {1/2, 1, 3/2} with k = 0
    # Use fundamental rep matrices as ambient carrier for B(X, Y) = -2 Tr(X Y) so [e_a, e_b] = ∑ ε_{abc} e_c
    su2_fund = build_su2_spin_j(0.5)
    su2_form = (X, Y) -> -2.0 * real(tr(X * Y))
    for j in (0.5, 1.0, 1.5)
        rho_j = build_su2_spin_j(j)
        r_half = check_kostant_cubic_dirac("su(2) j=$j [half-norm +1/6]",
            su2_fund, Matrix{ComplexF64}[], [1.0, 1.0, 1.0], Float64[],
            rho_j, Matrix{ComplexF64}[], su2_form, 0.25; cliff_mode=:half_norm)
        r_std = check_kostant_cubic_dirac("su(2) j=$j [standard +1/12]",
            su2_fund, Matrix{ComplexF64}[], [1.0, 1.0, 1.0], Float64[],
            rho_j, Matrix{ComplexF64}[], su2_form, 0.25; cliff_mode=:standard)
        logline(@sprintf("  %-34s | f_max=%.2f | res(1/6)=%.2e | res(1/12)=%.2e | (j+1/2)^2=%.2f",
                         "su(2) spin j=$j (k=0)", r_half.max_f_ppp, r_half.res_err, r_std.res_err, (j + 0.5)^2))
        @assert r_half.res_err < 1e-12 && r_std.res_err < 1e-12
    end

    # 2B. Symmetric pair (su(3), s(u(2) ⊕ u(1))) on fundamental 3 and adjoint 8 reps
    # B(X, Y) = -Tr(X Y): ||ρ_g||^2 = 2, ||ρ_k||^2 = 1/2 => diff = 3/2
    T_su3 = build_su3_basis()
    su3_form = (X, Y) -> -real(tr(X * Y))
    k_sym = [T_su3[1], T_su3[2], T_su3[3], T_su3[8]] # s(u(2) ⊕ u(1))
    p_sym = [T_su3[4], T_su3[5], T_su3[6], T_su3[7]] # C^2 ⊕ C^2* (dim 4)
    r_su3_3 = check_kostant_cubic_dirac("(su(3), s(u(2)+u(1))) rep=3",
        p_sym, k_sym, ones(4), ones(4), p_sym, k_sym, su3_form, 1.5; cliff_mode=:half_norm)
    ad_p_sym, ad_k_sym = adjoint_rep_mats(p_sym, k_sym, ones(4), ones(4), su3_form)
    r_su3_8 = check_kostant_cubic_dirac("(su(3), s(u(2)+u(1))) rep=8(adj)",
        p_sym, k_sym, ones(4), ones(4), ad_p_sym, ad_k_sym, su3_form, 1.5; cliff_mode=:half_norm)
    logline(@sprintf("  %-34s | f_max=%.2f | res=%.2e | spin_comm_err=%.2e",
                     "(su(3), s(u(2)⊕u(1))) rep=3", r_su3_3.max_f_ppp, r_su3_3.res_err, r_su3_3.spin_comm_err))
    logline(@sprintf("  %-34s | f_max=%.2f | res=%.2e | spin_comm_err=%.2e",
                     "(su(3), s(u(2)⊕u(1))) rep=8", r_su3_8.max_f_ppp, r_su3_8.res_err, r_su3_8.spin_comm_err))
    @assert r_su3_3.max_f_ppp < 1e-14 && r_su3_3.res_err < 1e-12
    @assert r_su3_8.max_f_ppp < 1e-14 && r_su3_8.res_err < 1e-12

    # 2C. Symmetric pair (sp(4, R), u(2)) on 4D fundamental & 10D adjoint reps
    # B(X, Y) = Tr(X Y): B > 0 on p (dim 6), B < 0 on k = u(2) (dim 4).
    # What is ||ρ_g||^2 - ||ρ_k||^2 in B(X, Y) = Tr(X Y)?
    # Let's verify exact rational value: sp(4) positive roots (2e1, 2e2, e1±e2) -> ρ_g = 2e1 + e2.
    # For X = diag(i t1, i t2) in u(2) ⊂ sp(4): -Tr(X^2) = 2(t1^2 + t2^2), so ||e_a||_{-B}^2 = 1/2!
    # Wait: ||ρ_g||^2 = (1/2)(2^2 + 1^2) = 5/2 in -Tr(XY), u(2) ||ρ_k||^2 = 1/4 => 5/2 - 1/4 = +9/4 in -Tr(XY).
    # Since sp_form(X, Y) = +Tr(X Y) (positive on p, negative on k), the induced Casimir C = -∑ η ρ^2 is negated
    # relative to -Tr(XY), giving ||ρ_g||_B^2 - ||ρ_k||_B^2 = -9/4 = -2.25!
    J4 = Float64[0 0 1 0; 0 0 0 1; -1 0 0 0; 0 -1 0 0]
    raw_k_sp, raw_p_sp = Matrix{ComplexF64}[], Matrix{ComplexF64}[]
    for i in 1:4, j in 1:4
        E = zeros(Float64, 4, 4); E[i, j] = 1.0
        X = J4 * (0.5 .* (E .+ E'))
        Xk = 0.5 .* (X .- X')
        Xp = 0.5 .* (X .+ X')
        norm(Xk) > 1e-12 && push!(raw_k_sp, ComplexF64.(Xk))
        norm(Xp) > 1e-12 && push!(raw_p_sp, ComplexF64.(Xp))
    end
    # Orthonormalize w.r.t. +Tr(XY) on p and -Tr(XY) on k
    sp_form = (X, Y) -> real(tr(X * Y))
    p_sp = gram_schmidt_complex_matrices(raw_p_sp) # since X^T = X, Tr(XY) = dot(vec(X), vec(Y))!
    k_sp = gram_schmidt_complex_matrices(raw_k_sp) # since X^T = -X, -Tr(XY) = dot(vec(X), vec(Y))!
    r_sp4_4 = check_kostant_cubic_dirac("(sp(4,R), u(2)) rep=4",
        p_sp, k_sp, ones(6), -ones(4), p_sp, k_sp, sp_form, -2.25; cliff_mode=:half_norm)
    ad_p_sp, ad_k_sp = adjoint_rep_mats(p_sp, k_sp, ones(6), -ones(4), sp_form)
    r_sp4_10 = check_kostant_cubic_dirac("(sp(4,R), u(2)) rep=10(adj)",
        p_sp, k_sp, ones(6), -ones(4), ad_p_sp, ad_k_sp, sp_form, -2.25; cliff_mode=:half_norm)
    logline(@sprintf("  %-34s | f_max=%.2f | res=%.2e | spin_comm_err=%.2e",
                     "(sp(4,R), u(2)) rep=4", r_sp4_4.max_f_ppp, r_sp4_4.res_err, r_sp4_4.spin_comm_err))
    logline(@sprintf("  %-34s | f_max=%.2f | res=%.2e | spin_comm_err=%.2e",
                     "(sp(4,R), u(2)) rep=10(adj)", r_sp4_10.max_f_ppp, r_sp4_10.res_err, r_sp4_10.spin_comm_err))
    @assert r_sp4_4.res_err < 1e-12 && r_sp4_10.res_err < 1e-12

    # 2D. Non-symmetric reductive pair (su(3), t^2) with nontrivial cubic torsion f_{abc} != 0!
    # k = t^2 = span(T_3, T_8) (abelian, ||ρ_k||^2 = 0), p = span(T_1, T_2, T_4, T_5, T_6, T_7) (dim 6)
    # ||ρ_g||^2 - ||ρ_k||^2 = 2.0 - 0.0 = 2.0
    k_torus = [T_su3[3], T_su3[8]]
    p_torus = [T_su3[1], T_su3[2], T_su3[4], T_su3[5], T_su3[6], T_su3[7]]
    r_t2_3_h = check_kostant_cubic_dirac("(su(3), t^2) rep=3 [1/6]",
        p_torus, k_torus, ones(6), ones(2), p_torus, k_torus, su3_form, 2.0;
        cliff_mode=:half_norm, test_negative_controls=true)
    r_t2_3_s = check_kostant_cubic_dirac("(su(3), t^2) rep=3 [1/12]",
        p_torus, k_torus, ones(6), ones(2), p_torus, k_torus, su3_form, 2.0;
        cliff_mode=:standard, test_negative_controls=true)
    ad_p_t2, ad_k_t2 = adjoint_rep_mats(p_torus, k_torus, ones(6), ones(2), su3_form)
    r_t2_8_h = check_kostant_cubic_dirac("(su(3), t^2) rep=8(adj) [1/6]",
        p_torus, k_torus, ones(6), ones(2), ad_p_t2, ad_k_t2, su3_form, 2.0;
        cliff_mode=:half_norm, test_negative_controls=true)

    for r in (r_t2_3_h, r_t2_3_s, r_t2_8_h)
        logline(@sprintf("  %-34s | f_max=%.3f (!=0) | res=%.2e | no_cubic_err=%.3f | no_adspin_err=%.3f",
                         r.label, r.max_f_ppp, r.res_err, r.no_cubic_err, r.no_adspin_err))
        @assert r.max_f_ppp > 0.3 "Expected nontrivial cubic torsion f_{abc} != 0!"
        @assert r.res_err < 1e-12
        @assert r.no_cubic_err > 0.5 "Dropping cubic term MUST break identity on (su(3), t^2)!"
        @assert r.no_adspin_err > 0.5 "Omitting ad_spin from Δ(C_k) MUST leave nonzero cross-term!"
    end
end

# ==============================================================================
# Part 3: Harish-Chandra / Siegel Cayley, Berezinian Cocycle & Dikin-Shilov-Bruhat
# ==============================================================================

# 4D Grassmann Exterior Algebra Λ(ℝ²) (1, θ₁, θ₂, θ₁∧θ₂) matching osp_supergrassmannian_berezinian_gb10.jl
struct G2Scalar
    c0::Float64
    c1::Float64
    c2::Float64
    c12::Float64
end
G2Scalar(x::Real) = G2Scalar(Float64(x), 0.0, 0.0, 0.0)
Base.zero(::Type{G2Scalar}) = G2Scalar(0.0, 0.0, 0.0, 0.0)
Base.one(::Type{G2Scalar}) = G2Scalar(1.0, 0.0, 0.0, 0.0)
Base.:+(a::G2Scalar, b::G2Scalar) = G2Scalar(a.c0 + b.c0, a.c1 + b.c1, a.c2 + b.c2, a.c12 + b.c12)
Base.:-(a::G2Scalar, b::G2Scalar) = G2Scalar(a.c0 - b.c0, a.c1 - b.c1, a.c2 - b.c2, a.c12 - b.c12)
Base.:-(a::G2Scalar) = G2Scalar(-a.c0, -a.c1, -a.c2, -a.c12)
Base.:*(s::Float64, a::G2Scalar) = G2Scalar(s * a.c0, s * a.c1, s * a.c2, s * a.c12)
Base.:*(a::G2Scalar, b::G2Scalar) = G2Scalar(
    a.c0 * b.c0,
    a.c0 * b.c1 + a.c1 * b.c0,
    a.c0 * b.c2 + a.c2 * b.c0,
    a.c0 * b.c12 + a.c12 * b.c0 + a.c1 * b.c2 - a.c2 * b.c1,
)
g2_norm(a::G2Scalar) = sqrt(a.c0^2 + a.c1^2 + a.c2^2 + a.c12^2)

function g2_inv(a::G2Scalar)
    inv0 = 1.0 / a.c0
    inv2 = inv0 * inv0
    return G2Scalar(inv0, -a.c1 * inv2, -a.c2 * inv2, -a.c12 * inv2)
end

function g2_matmul(X::Matrix{G2Scalar}, Y::Matrix{G2Scalar})
    m, k = size(X)
    k2, n = size(Y)
    @assert k == k2
    Z = fill(zero(G2Scalar), m, n)
    for j in 1:n, i in 1:m
        s = zero(G2Scalar)
        for p in 1:k
            s = s + X[i, p] * Y[p, j]
        end
        Z[i, j] = s
    end
    return Z
end

function g2_matinv(X::Matrix{G2Scalar})
    n = size(X, 1)
    X0_inv = inv(map(x -> x.c0, X))
    X0_inv_g2 = map(v -> G2Scalar(v, 0.0, 0.0, 0.0), X0_inv)
    X_nil = map(x -> G2Scalar(0.0, x.c1, x.c2, x.c12), X)
    U = g2_matmul(X0_inv_g2, X_nil)
    U2 = g2_matmul(U, U)
    I_g2 = Matrix{G2Scalar}(I, n, n)
    return g2_matmul(I_g2 .- U .+ U2, X0_inv_g2)
end

function g2_even_det(A::Matrix{G2Scalar})
    A0 = map(x -> x.c0, A)
    A12 = map(x -> x.c12, A)
    d0 = det(A0)
    if abs(d0) > 1e-10
        return G2Scalar(d0, 0.0, 0.0, d0 * tr(A0 \ A12))
    else
        F = svd(A0)
        n = size(A0, 1)
        s = F.S
        pi_diag = [prod(s[k] for k in 1:n if k != i; init=1.0) for i in 1:n]
        sgn = det(F.U) * det(F.Vt)
        adj_A0 = sgn .* (F.V * Diagonal(pi_diag) * F.U')
        return G2Scalar(d0, 0.0, 0.0, tr(adj_A0 * A12))
    end
end

function g2_berezinian(M::Matrix{G2Scalar}, n2::Int)
    tot = size(M, 1)
    A = M[1:n2, 1:n2]
    B = M[1:n2, (n2+1):tot]
    C = M[(n2+1):tot, 1:n2]
    D = M[(n2+1):tot, (n2+1):tot]
    D_inv = g2_matinv(D)
    S_A = A .- g2_matmul(g2_matmul(B, D_inv), C)
    return g2_even_det(S_A) * g2_inv(g2_even_det(D))
end

function run_part3_siegel_berezinian_dikin(rng::AbstractRNG, logline)
    logline("\n--- PART 3: Harish-Chandra/Siegel Cayley, Automorphy Cocycle & Dikin-Shilov-Bruhat Unification ---")

    # 3A. T > 0 KMS Fermi-Dirac Dikin Interior vs T -> 0 Shilov Boundary
    n_orb = 12
    Xr = randn(rng, n_orb, n_orb)
    K_base = Hermitian(0.5 .* (Xr .+ Xr'))
    # Shift eigenvalues strictly away from 0 so T -> 0 limit has clean gap
    evK = eigen(K_base)
    vals_gapped = [v >= 0 ? clamp(v, 0.35, 2.0) : clamp(v, -2.0, -0.35) for v in evK.values]
    K_ham = Hermitian(evK.vectors * Diagonal(vals_gapped) * evK.vectors')
    Id_n = Matrix{ComplexF64}(I, n_orb, n_orb)
    R_0 = evK.vectors * Diagonal([v < 0 ? 1.0 : 0.0 for v in vals_gapped]) * evK.vectors'
    W_0 = Id_n .- 2.0 .* R_0

    logline("  3A. KMS Fermi-Dirac R_T = (I + exp(K/T))^-1 Dikin Interior vs T -> 0 Shilov Boundary:")
    max_defect_err = 0.0
    for T in (2.0, 1.0, 0.45, 0.25, 0.15)
        occ = [1.0 / (1.0 + exp(clamp(v / T, -500.0, 500.0))) for v in vals_gapped]
        R_T = evK.vectors * Diagonal(occ) * evK.vectors'
        R_T = 0.5 .* (R_T .+ R_T')
        exp_term = Id_n .+ exp(Matrix(K_ham) ./ T)
        kms_bw_err = norm(exp_term * R_T .- Id_n) / opnorm(exp_term, 2)
        @assert kms_bw_err < 1e-13
        W_T = Id_n .- 2.0 .* R_T
        defect_err = norm((Id_n .- W_T' * W_T) .- 4.0 .* (R_T * (Id_n .- R_T)))
        max_defect_err = max(max_defect_err, defect_err)

        lam_min_R = minimum(real.(eigvals(Hermitian(R_T))))
        lam_min_IR = minimum(real.(eigvals(Hermitian(Id_n .- R_T))))
        norm_W = opnorm(W_T, 2)
        gap_W = 1.0 - norm_W
        # Dikin metric g_{R_T}(X, X) = Tr(R_T^{-1} X (I - R_T)^{-1} X) and barrier Phi(R_T) = -logdet(R_T) - logdet(I-R_T)
        Xp = randn(rng, n_orb, n_orb); Xp = ComplexF64.(0.5 .* (Xp .+ Xp'))
        dikin_g = real(tr(inv(R_T) * Xp * inv(Id_n .- R_T) * Xp))
        dikin_barrier = -sum(log(p) + log(1.0 - p) for p in occ)

        @assert lam_min_R > 0.0 && lam_min_IR > 0.0
        @assert norm_W < 1.0 && gap_W > 0.0
        @assert dikin_g > 0.0 && dikin_barrier > 0.0
        logline(@sprintf("      T=%4.2f | 0 < λ_min(R)=%.3e, λ_min(I-R)=%.3e | 1-||W_T||_2=%.2e (>0) | Φ_Dikin=%6.2f | defect=%.2e | kms_bw=%.2e",
                         T, lam_min_R, lam_min_IR, gap_W, dikin_barrier, defect_err, kms_bw_err))
    end
    # T -> 0 Shilov limit check
    shilov_idem_err = norm(R_0 * R_0 .- R_0)
    shilov_unit_err = norm(W_0' * W_0 .- Id_n)
    shilov_norm = opnorm(W_0, 2)
    logline(@sprintf("      T=0.00 (Shilov boundary) | ||R_0^2 - R_0||=%.2e | ||W_0†W_0 - I||=%.2e | ||W_0||_2=%.6f",
                     shilov_idem_err, shilov_unit_err, shilov_norm))
    @assert max_defect_err < 1e-13
    @assert shilov_idem_err < 1e-13 && shilov_unit_err < 1e-13 && abs(shilov_norm - 1.0) < 1e-13

    # 3B. Sp(2g, R) Determinant Automorphy Cocycle & OSp(2n|2b) Λ(ℝ²) Berezinian Cocycle + Bruhat Horizon
    logline("  3B. Sp(2g, R) Determinant Cocycle & OSp(4|4) Λ(ℝ²) Berezinian Automorphy + Bruhat Horizon:")
    max_det_cocycle_err = 0.0
    max_aut_k_err = 0.0
    for g in (2, 4)
        Ig = Matrix{Float64}(I, g, g)
        J2g = [zeros(g, g) Ig; -Ig zeros(g, g)]
        rand_sp() = begin
            S = randn(rng, 2 * g, 2 * g); S = 0.25 .* (S .+ S')
            M = exp(J2g * S)
            A = ComplexF64.(M[1:g, 1:g]); B = ComplexF64.(M[1:g, (g+1):2g])
            C = ComplexF64.(M[(g+1):2g, 1:g]); D = ComplexF64.(M[(g+1):2g, (g+1):2g])
            return M, A, B, C, D
        end
        M1, A1, B1, C1, D1 = rand_sp()
        M2, A2, B2, C2, D2 = rand_sp()
        M12 = M1 * M2
        A12 = ComplexF64.(M12[1:g, 1:g]); B12 = ComplexF64.(M12[1:g, (g+1):2g])
        C12 = ComplexF64.(M12[(g+1):2g, 1:g]); D12 = ComplexF64.(M12[(g+1):2g, (g+1):2g])

        Xr = randn(rng, g, g); X = 0.5 .* (Xr .+ Xr')
        Yr = randn(rng, g, g); Y = 0.6 .* Ig .+ 0.2 .* (Yr * Yr')
        Z = ComplexF64.(X, Y)

        J2 = C2 * Z .+ D2
        W2 = (A2 * Z .+ B2) * inv(J2)
        J1 = C1 * W2 .+ D1
        J12 = C12 * Z .+ D12

        det_err = abs(det(J1) * det(J2) - det(J12)) / max(1.0, abs(det(J12)))
        k_wt = 3
        aut_err = abs((det(J1)^(-k_wt)) * (det(J2)^(-k_wt)) - (det(J12)^(-k_wt))) / max(1.0, abs(det(J12)^(-k_wt)))
        max_det_cocycle_err = max(max_det_cocycle_err, det_err)
        max_aut_k_err = max(max_aut_k_err, aut_err)
    end
    @assert max_det_cocycle_err < 1e-13 && max_aut_k_err < 1e-13

    # OSp(4|4) over Λ(ℝ²) Berezinian automorphy cocycle Ber(J(M1, M2·Z)) * Ber(J(M2, Z)) == Ber(J(M1 M2, Z))
    n_f, b_b = 2, 2
    n2, b2 = 2 * n_f, 2 * b_b
    tot = n2 + b2
    Sig_f = zeros(G2Scalar, n2, n2)
    for i in 1:n_f; Sig_f[i, n_f+i] = one(G2Scalar); Sig_f[n_f+i, i] = one(G2Scalar); end
    Omg_b = zeros(G2Scalar, b2, b2)
    for j in 1:b_b; Omg_b[j, b_b+j] = one(G2Scalar); Omg_b[b_b+j, j] = -one(G2Scalar); end

    function make_even_osp_block(scale::Float64)
        X = fill(zero(G2Scalar), tot, tot)
        P0 = scale .* randn(rng, n_f, n_f)
        Q0 = scale .* randn(rng, n_f, n_f); Q0 = 0.5 .* (Q0 .- Q0')
        R0 = scale .* randn(rng, n_f, n_f); R0 = 0.5 .* (R0 .- R0')
        A0 = [P0 Q0; R0 -P0']
        P12 = scale .* randn(rng, n_f, n_f)
        A12 = [P12 zeros(n_f, n_f); zeros(n_f, n_f) -P12']
        for j in 1:n2, i in 1:n2; X[i, j] = G2Scalar(A0[i, j], 0.0, 0.0, A12[i, j]); end
        U0 = scale .* randn(rng, b_b, b_b)
        V0 = scale .* randn(rng, b_b, b_b); V0 = 0.5 .* (V0 .+ V0')
        W0 = scale .* randn(rng, b_b, b_b); W0 = 0.5 .* (W0 .+ W0')
        D0 = [U0 V0; W0 -U0']
        U12 = scale .* randn(rng, b_b, b_b)
        D12 = [U12 zeros(b_b, b_b); zeros(b_b, b_b) -U12']
        for j in 1:b2, i in 1:b2; X[n2+i, n2+j] = G2Scalar(D0[i, j], 0.0, 0.0, D12[i, j]); end
        B = [G2Scalar(0.0, scale * randn(rng), scale * randn(rng), 0.0) for _ in 1:n2, _ in 1:b2]
        C = g2_matmul(g2_matmul(-Omg_b, permutedims(B)), Sig_f)
        X[1:n2, (n2+1):tot] .= B
        X[(n2+1):tot, 1:n2] .= C
        return X
    end

    # Build two invertible even supermatrices M1, M2 in the 2×2 super-Siegel group over Λ(ℝ²)
    # via super-Cayley / unipotent + body-invertible blocks (using block 8x8 A,B,C,D over G2Scalar):
    I_tot = Matrix{G2Scalar}(I, tot, tot)
    function make_super_sp_element()
        A = 1.2 .* I_tot .+ 0.25 .* make_even_osp_block(0.5)
        D = 1.3 .* I_tot .+ 0.25 .* make_even_osp_block(0.5)
        B = 0.15 .* make_even_osp_block(0.4)
        C = 0.15 .* make_even_osp_block(0.4)
        return A, B, C, D
    end
    A1s, B1s, C1s, D1s = make_super_sp_element()
    A2s, B2s, C2s, D2s = make_super_sp_element()
    A12s = g2_matmul(A1s, A2s) .+ g2_matmul(B1s, C2s)
    B12s = g2_matmul(A1s, B2s) .+ g2_matmul(B1s, D2s)
    C12s = g2_matmul(C1s, A2s) .+ g2_matmul(D1s, C2s)
    D12s = g2_matmul(C1s, B2s) .+ g2_matmul(D1s, D2s)

    Z_s = 0.4 .* I_tot .+ 0.2 .* make_even_osp_block(0.4)
    J2s = g2_matmul(C2s, Z_s) .+ D2s
    W2s = g2_matmul(g2_matmul(A2s, Z_s) .+ B2s, g2_matinv(J2s))
    J1s = g2_matmul(C1s, W2s) .+ D1s
    J12s = g2_matmul(C12s, Z_s) .+ D12s

    mat_cocycle_s_err = maximum(g2_norm, g2_matmul(J1s, J2s) .- J12s)
    ber_J1 = g2_berezinian(J1s, n2)
    ber_J2 = g2_berezinian(J2s, n2)
    ber_J12 = g2_berezinian(J12s, n2)
    ber_cocycle_err = g2_norm(ber_J1 * ber_J2 - ber_J12) / max(1.0, g2_norm(ber_J12))

    # Crossing a Bruhat Horizon Ber(C Z + D) -> 0:
    # (1) Real-body OSp(4|4) Bruhat crossing:
    #     - fermionic horizon at θ = π/2: det(A_0) = 0 while Schur S_A remains regular => Ber != 0
    #     - super-Bruhat horizon at θ = acos(0.25): Ber(CZ+D) = 0
    B_h = zeros(G2Scalar, n2, b2); B_h[1, 1] = G2Scalar(0.5, 0.0, 0.0, 0.0)
    C_bh = zeros(G2Scalar, b2, n2); C_bh[1, 1] = G2Scalar(0.5, 0.0, 0.0, 0.0)
    theta_ferm = 0.5 * pi
    theta_super = acos(0.25)
    function eval_J_bruhat(th::Float64)
        J = zeros(G2Scalar, tot, tot)
        for i in 1:tot; J[i, i] = one(G2Scalar); end
        J[1, 1] = G2Scalar(cos(th), 0.0, 0.0, 0.0)
        J[1:n2, (n2+1):tot] .= B_h
        J[(n2+1):tot, 1:n2] .= C_bh
        return J
    end
    J_reg   = eval_J_bruhat(0.0)
    J_ferm  = eval_J_bruhat(theta_ferm)
    J_super = eval_J_bruhat(theta_super)
    ber_reg   = g2_berezinian(J_reg, n2)
    ber_ferm  = g2_berezinian(J_ferm, n2)
    ber_super = g2_berezinian(J_super, n2)
    detA_ferm = g2_even_det(J_ferm[1:n2, 1:n2])
    @assert g2_norm(detA_ferm) < 1e-14
    @assert abs(ber_ferm.c0 - (-0.25)) < 1e-13
    @assert g2_norm(ber_super) < 1e-13

    # (2) Non-zero odd-Grassmann (c1, c2, c12 != 0 in Λ(ℝ²)) Bruhat horizon crossing:
    #     Odd blocks B_g, C_bg carry nonzero (θ₁, θ₂) Grassmann components while A, D carry c12 (θ₁∧θ₂).
    #     Note (0.5 θ₁ + 0.2 θ₂) * (-0.3 θ₁ + 0.6 θ₂) = (0.5*0.6 - 0.2*(-0.3)) θ₁∧θ₂ = +0.36 θ₁∧θ₂.
    #     So S_A[1,1] = (cos(θ) + a12 θ₁∧θ₂) - 0.36 θ₁∧θ₂:
    #       - regular (θ=0, a12=0):      c0 != 0 and c12 != 0
    #       - body-only horizon (π/2, 0):  c0 = 0, c12 = -0.36 != 0 (body vanishes, Grassmann soul resolves!)
    #       - super-Bruhat (π/2, +0.36):   |c0| < 1e-13 AND |c12| < 1e-13 (full Λ(ℝ²) Berezinian vanishes!)
    B_g2 = zeros(G2Scalar, n2, b2)
    B_g2[1, 1] = G2Scalar(0.0, 0.5, 0.2, 0.0)
    B_g2[2, 2] = G2Scalar(0.0, -0.3, 0.4, 0.0)
    C_bg2 = zeros(G2Scalar, b2, n2)
    C_bg2[1, 1] = G2Scalar(0.0, -0.3, 0.6, 0.0)
    C_bg2[2, 2] = G2Scalar(0.0, 0.2, 0.5, 0.0)
    function eval_J_bruhat_grassmann(th::Float64, a12::Float64)
        J = zeros(G2Scalar, tot, tot)
        J[1, 1] = G2Scalar(cos(th), 0.0, 0.0, a12)
        for i in 2:n2
            J[i, i] = G2Scalar(1.0, 0.0, 0.0, 0.1 * i)
        end
        J[n2 + 1, n2 + 1] = G2Scalar(1.0, 0.0, 0.0, 0.25)
        J[n2 + 2, n2 + 2] = G2Scalar(1.0, 0.0, 0.0, -0.15)
        for j in (n2 + 3):tot
            J[j, j] = one(G2Scalar)
        end
        J[1:n2, (n2+1):tot] .= B_g2
        J[(n2+1):tot, 1:n2] .= C_bg2
        return J
    end
    ber_g2_reg   = g2_berezinian(eval_J_bruhat_grassmann(0.0, 0.0), n2)
    ber_g2_body  = g2_berezinian(eval_J_bruhat_grassmann(0.5 * pi, 0.0), n2)
    ber_g2_super = g2_berezinian(eval_J_bruhat_grassmann(0.5 * pi, 0.36), n2)
    @assert abs(ber_g2_reg.c0 - 1.0) < 1e-13 && abs(ber_g2_reg.c12) > 0.1
    @assert abs(ber_g2_body.c0) < 1e-13 && abs(ber_g2_body.c12 - (-0.36)) < 1e-13
    @assert abs(ber_g2_super.c0) < 1e-13 && abs(ber_g2_super.c12) < 1e-13

    logline(@sprintf("      Sp(2g, R) g=2,4: det_cocycle_err=%.2e | weight-3_aut_err=%.2e",
                     max_det_cocycle_err, max_aut_k_err))
    logline(@sprintf("      OSp(4|4) Λ(ℝ²): J_cocycle_err=%.2e | Ber_cocycle_err=%.2e",
                     mat_cocycle_s_err, ber_cocycle_err))
    logline(@sprintf("      Bruhat Horizon (real body): reg Ber=%.3f | ferm-hor det(A)=%.2e, Ber=%.3f | super-hor Ber(CZ+D)=%.2e",
                     ber_reg.c0, g2_norm(detA_ferm), ber_ferm.c0, g2_norm(ber_super)))
    logline(@sprintf("      Bruhat Horizon (Λ(ℝ²) odd): reg=(%.3f, c12=%+.3f) | body-hor=(%.2e, c12=%+.3f) | super-hor=(%.2e, c12=%.2e)",
                     ber_g2_reg.c0, ber_g2_reg.c12, abs(ber_g2_body.c0), ber_g2_body.c12,
                     abs(ber_g2_super.c0), abs(ber_g2_super.c12)))
    @assert mat_cocycle_s_err < 1e-13 && ber_cocycle_err < 1e-13

    # 3C. Read-only Cross-Validation of Preexisting Suite #25, #26, #27 & OSp Reports
    logline("  3C. Read-Only Cross-Validation of Existing Runs Reports (Suites #25, #26, #27, OSp, KKCS):")
    expected_reports = [
        ("KKCS",      "killing_kostant_cayley_siegel_report.txt",   "ALL_KILLING_KOSTANT_CAYLEY_SIEGEL_PASSED"),
        ("Suite #25", "dirac_walecka_kms_thermal_hot_gdr_report.txt", "ALL_KMS_THERMAL_HOT_GDR_CHECKS_PASSED"),
        ("Suite #25b","dirac_walecka_dikin_kms_hot_rhb_report.txt",   "ALL_DIKIN_KMS_HOT_RHB_CHECKS_PASSED"),
        ("Suite #26", "dirac_walecka_dualfam_feast_tdrhb_report.txt", "ALL_DUALFAM_FEAST_HAYDOCK_TDRHB_PASSED"),
        ("Suite #27", "tdrhb_so2m_majorana_dualqgt_report.txt",       "ALL_TDRHB_SO2M_MAJORANA_DUALQGT_PASSED"),
        ("Suite #27b","dirac_walecka_dikin_cayley_tdrhb_report.txt",  "ALL_DIKIN_CAYLEY_TDRHB_CHECKS_PASSED"),
        ("OSp-Ber",   "osp_supergrassmannian_berezinian_report.txt",  "ALL_OSP_SUPERGRASSMANNIAN_BEREZINIAN_CHECKS_PASSED"),
    ]
    runs_dir = joinpath(@__DIR__, "runs")
    texts = Dict{String, String}()
    for (tag, fname, token) in expected_reports
        p = joinpath(runs_dir, fname)
        @assert isfile(p) "Missing required report: $p"
        txt = read(p, String)
        @assert occursin(token, txt) "Missing pass token $token in $fname"
        texts[tag] = txt
        logline(@sprintf("      [PASS] %-10s | %-48s | token=%s", tag, fname, token))
    end

    # Parse actual floating-point invariant metrics via regex and assert numeric bounds
    # 1. Suite #25: 120Sn Δ_n(T) pairing collapse and <N> = 70 conservation
    s25_pairs = [(parse(Float64, m.captures[1]), parse(Float64, m.captures[2]), parse(Float64, m.captures[3]))
                 for m in eachmatch(r"T\s*=\s*([0-9.]+)\s*MeV\s*\|\s*<N>\s*=\s*([0-9.]+)\s*\|\s*Δ_n\(T\)\s*=\s*([0-9.]+)\s*MeV", texts["Suite #25"])]
    @assert length(s25_pairs) >= 6
    delta_t0 = first(d for (t, _, d) in s25_pairs if t < 0.01)
    delta_thigh = maximum(d for (t, _, d) in s25_pairs if t >= 0.80)
    max_N_err_25 = maximum(abs(n - 70.0) for (_, n, _) in s25_pairs)
    @assert delta_t0 > 0.5 && delta_thigh < 1e-3 && max_N_err_25 < 1e-4

    # 2. Suite #25b: Finite-T Dikin interior occupation bounds 0 < n_min <= n_max < 1 for T >= 0.45 MeV
    s25b_occ = [(parse(Float64, m.captures[1]), parse(Float64, m.captures[2]), parse(Float64, m.captures[3]))
                for m in eachmatch(r"^\s*([0-9.]+)\s*\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|\s*\[([0-9.eE+-]+),\s*([0-9.eE+-]+)\]"m, texts["Suite #25b"])]
    @assert length(s25b_occ) >= 5
    min_occ_hiT = minimum(lo for (t, lo, _) in s25b_occ if t >= 0.45)
    min_gap_hiT = minimum(1.0 - hi for (t, _, hi) in s25b_occ if t >= 0.45)
    @assert min_occ_hiT > 0.0 && min_gap_hiT > 0.0

    # 3. Suite #26: Stage 26C Cayley TD-RHB idempotency, Hermiticity, [R,J]=0
    m26 = match(r"\|\|R\^2-R\|\|=([0-9.eE+-]+)\s*\|\s*\|\|R-R†\|\|=([0-9.eE+-]+)\s*\|\s*\|\|\[R,J\]\|\|=([0-9.eE+-]+)", texts["Suite #26"])
    @assert m26 !== nothing
    r2_err_26 = parse(Float64, m26.captures[1])
    herm_err_26 = parse(Float64, m26.captures[2])
    comm_err_26 = parse(Float64, m26.captures[3])
    @assert r2_err_26 < 1e-9 && herm_err_26 < 1e-12 && comm_err_26 < 1e-12

    # 4. Suite #27: SO(2M) Cayley TDRHB (64Ge & 120Sn), Majorana S^2 error & QGT Ω_12
    s27_idem = [parse(Float64, m.captures[1]) for m in eachmatch(r"\|\|R²-R\|\|=([0-9.eE+-]+)", texts["Suite #27"])]
    s27_bog  = [parse(Float64, m.captures[1]) for m in eachmatch(r"\|\|ΣₓRΣₓ-\(I-R\*\)\|\|=([0-9.eE+-]+)", texts["Suite #27"])]
    m27_s2   = match(r"max\|‖n_k‖-1\|=([0-9.eE+-]+)", texts["Suite #27"])
    @assert length(s27_idem) >= 2 && length(s27_bog) >= 2 && m27_s2 !== nothing
    @assert maximum(s27_idem) < 1e-9 && maximum(s27_bog) < 1e-9 && parse(Float64, m27_s2.captures[1]) < 1e-12

    # 5. Suite #27b: Dikin-Logit-DIIS vs Linear SCF & 64Ge Cayley TDHF idempotency
    m27b_scf = match(r"LinearSCF it=(\d+)[^|]+vs Dikin-Logit-DIIS it=(\d+)", texts["Suite #27b"])
    m27b_td  = match(r"64Ge Nonlinear Cayley TDHF[^:]+:\s*max \|\|R\^2-R\|\|=([0-9.eE+-]+)\s*\|\s*max \|Tr\(R\)-24\|=([0-9.eE+-]+)", texts["Suite #27b"])
    @assert m27b_scf !== nothing && m27b_td !== nothing
    it_lin_27b = parse(Int, m27b_scf.captures[1])
    it_dik_27b = parse(Int, m27b_scf.captures[2])
    r2_err_27b = parse(Float64, m27b_td.captures[1])
    tr_err_27b = parse(Float64, m27b_td.captures[2])
    @assert it_dik_27b < it_lin_27b && r2_err_27b < 1e-11 && tr_err_27b < 1e-11

    # 6. OSp-Ber & KKCS: Berezinian multiplicativity, Bruhat horizon crossing & Siegel defect
    m_osp_mul = match(r"\|Ber\(M₁M₂\) - Ber\(M₁\)Ber\(M₂\)\|\s*=\s*([0-9.eE+-]+)", texts["OSp-Ber"])
    m_osp_f   = match(r"\|\s*([0-9.eE+-]+)\s*\|\s*([0-9.eE+-]+)\s*\|\s*Inf \(div\)\s*\|\s*([0-9.eE+-]+)\s*\|[^|]+\|\s*FERM-BRUHAT", texts["OSp-Ber"])
    m_osp_s   = match(r"\|\s*([0-9.eE+-]+)\s*\|\s*([0-9.eE+-]+)\s*\|[^|]+\|\s*([0-9.eE+-]+)\s*\|[^|]+\|\s*SUPER-BRUHAT", texts["OSp-Ber"])
    @assert m_osp_mul !== nothing && m_osp_f !== nothing && m_osp_s !== nothing
    @assert parse(Float64, m_osp_mul.captures[1]) < 1e-12
    @assert parse(Float64, m_osp_f.captures[1]) < 1e-12 && parse(Float64, m_osp_f.captures[2]) > 1e-2 && abs(parse(Float64, m_osp_f.captures[3])) > 1e-10
    @assert parse(Float64, m_osp_s.captures[2]) < 1e-9 && abs(parse(Float64, m_osp_s.captures[3])) < 1e-14

    m_kkcs_def = match(r"defect_err=([0-9.eE+-]+)", texts["KKCS"])
    m_kkcs_shi = match(r"Shilov \|\|W'W-I\|\|=([0-9.eE+-]+)", texts["KKCS"])
    @assert m_kkcs_def !== nothing && m_kkcs_shi !== nothing
    @assert parse(Float64, m_kkcs_def.captures[1]) < 1e-12 && parse(Float64, m_kkcs_shi.captures[1]) < 1e-12

    logline(@sprintf("      Parsed invariants: #25 Δ_n(0)=%.3f->%.1e | #25b Dikin gap=%.2e | #26 R²-R=%.2e | #27 max(R²-R)=%.2e | #27b SCF %dx speedup, R²-R=%.2e | OSp Ber_hor=%.2e",
                     delta_t0, delta_thigh, min_gap_hiT, r2_err_26, maximum(s27_idem), round(Int, it_lin_27b / it_dik_27b), r2_err_27b, abs(parse(Float64, m_osp_s.captures[3]))))
end

function run_suite()
    rng = MersenneTwister(20261218)
    lines = String[]
    logline(s) = (println(s); flush(stdout); push!(lines, s))

    t0 = time()
    logline("==================================================================================")
    logline("Killing-Kostant Spin Coincidences, Cubic Dirac & Siegel-Berezinian-Dikin Suite")
    logline("==================================================================================")

    run_part1_coincidences_and_spin_lifts(rng, logline)
    run_part2_kostant_cubic_dirac(logline)
    run_part3_siegel_berezinian_dikin(rng, logline)

    elapsed = time() - t0
    logline(@sprintf("\nRuntime: %.2f s", elapsed))
    logline("ALL_KILLING_KOSTANT_SPIN_SIEGEL_DIKIN_PASSED")

    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_suite()
end
