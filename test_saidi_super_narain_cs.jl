#!/usr/bin/env julia
# ==============================================================================
# test_saidi_super_narain_cs.jl
#
# Self-contained, deterministic, stdlib-only exact integer, rational, and
# spectral verification suite for El Hassan Saidi,
#   "From Lie Superalgebra Root Lattices to Generalized Narain-Chern-Simons Theory"
#   (arXiv:2612.05626v1)
#
# Run:
#   julia /home/goutev/ge64-model/test_saidi_super_narain_cs.jl
# ==============================================================================

using LinearAlgebra
using Test
using Printf

# ------------------------------------------------------------------------------
# Exact Integer / Rational Linear Algebra Helpers (stdlib-only, no Float drift)
# ------------------------------------------------------------------------------

"""
    exact_det(A::AbstractMatrix{<:Integer}) -> BigInt

Compute the exact integer determinant via `Rational{BigInt}` elimination so
high-rank integer determinants never incur `Float64` rounding.
"""
function exact_det(A::AbstractMatrix{<:Integer})::BigInt
    d = det(Rational{BigInt}.(A))
    @assert denominator(d) == 1
    return numerator(d)
end

"""
    exact_inv(A::AbstractMatrix{<:Integer}) -> Matrix{Rational{BigInt}}

Exact rational matrix inverse over `Rational{BigInt}`.
"""
exact_inv(A::AbstractMatrix{<:Integer}) = inv(Rational{BigInt}.(A))

"""
    spectral_inertia(A::AbstractMatrix{<:Real}; tol::Float64=1e-11) -> Tuple{Int,Int,Int}

Return `(n_pos, n_zero, n_neg)` eigenvalue counts for a symmetric real matrix.
"""
function spectral_inertia(A::AbstractMatrix{<:Real}; tol::Float64=1e-11)
    M = Float64.(A)
    @assert isapprox(M, M'; atol=tol) "Matrix is not symmetric"
    evals = eigvals(Symmetric(M))
    n_pos = count(>(tol), evals)
    n_neg = count(<(-tol), evals)
    n_zero = length(evals) - n_pos - n_neg
    return (n_pos, n_zero, n_neg)
end

"""
    block_diag_int(blocks::AbstractVector{<:AbstractMatrix{Int}}) -> Matrix{Int}

Construct an integer block-diagonal matrix from a vector of square integer blocks.
"""
function block_diag_int(blocks::AbstractVector{<:AbstractMatrix{Int}})
    n = sum(size(B, 1) for B in blocks)
    M = zeros(Int, n, n)
    offset = 0
    for B in blocks
        m = size(B, 1)
        @assert size(B, 2) == m
        M[(offset + 1):(offset + m), (offset + 1):(offset + m)] .= B
        offset += m
    end
    return M
end

"""
    weyl_reflection(K::Matrix{Int}, alpha::Vector{Int}, c::Int=1) -> Matrix{Int}

General Weyl reflection `s_α = I - c * α ⊗ (K * α)` satisfying
`s_αᵀ K s_α = K` whenever `Kᵀ = K` and `c * (αᵀ K α) == 2`.
"""
function weyl_reflection(K::Matrix{Int}, alpha::Vector{Int}, c::Int=1)::Matrix{Int}
    n = length(alpha)
    @assert size(K) == (n, n)
    @assert c * dot(alpha, K * alpha) == 2
    return Matrix{Int}(I, n, n) - c * (alpha * (K * alpha)')
end

# ------------------------------------------------------------------------------
# Canonical Matrices from arXiv:2612.05626v1
# ------------------------------------------------------------------------------

const C1 = [2 -1; -1 0]
const C2 = [0  1;  1 0]   # hyperbolic cell U
const C3 = [0 -1; -1 2]

const SL21_ODD_GRAMS = [C1, C2, C3, -C1, -C2, -C3]

# Basis-ordered sl(1|2) matrices in §3.2.2 / Eq. (220)-(221):
# C_sl12^(1) = -C3, C_sl12^(2) = -C2, C_sl12^(3) = -C1
const SL12_ORDERED_GRAMS = [-C3, -C2, -C1]

const DIAG_TWO_MINUS_TWO = [2 0; 0 -2]

# Congruence matrices W_{(a)} with W_{(a)}ᵀ C^{(a)} W_{(a)} = diag(2, -2)
const SL21_CONGRUENCE_W = [
    [1  1;  0  2],
    [1  1;  1 -1],
    [0  2;  1  1],
    [1  1;  2  0],
    [1  1; -1  1],
    [2  0;  1  1],
]

# Generators of GL(2, ℤ) odd-reflection transitions T_{ab} = W_{(a)} W_{(b)}^{-1}
const T12 = [1 0;  1 -1]
const T13 = [0 1;  1  0]
const T23 = [0 1; -1  1]
const S_FLIP = [1 0; 0 -1]

# sl(3) / gl(3) and gl(1|1) Gram matrices
const SL3_CARTAN = [2 -1; -1 2]
const GL3_ROOT_GRAM = [3 0 0; 0 2 -1; 0 -1 2]
const GL11_ROOT_GRAM = [0 2; 2 0]

# ------------------------------------------------------------------------------
# Test Suite
# ------------------------------------------------------------------------------

@testset "Saidi arXiv:2612.05626v1 Super-Narain-CS Verification" begin

    @testset "1. Six sl(2|1)/sl(1|2) Odd-Reflection Gram Matrices & gl(1|1) Contrast" begin
        for (idx, C) in enumerate(SL21_ODD_GRAMS)
            @test C' == C
            @test all(iseven, diag(C))
            @test exact_det(C) == -1
            @test spectral_inertia(C) == (1, 0, 1)

            # Evenness of quadratic form xᵀ C x across Z^2 grid
            for x1 in -3:3, x2 in -3:3
                x = [x1, x2]
                @test iseven(dot(x, C * x))
            end
        end

        # Verify basis-swap relation between -C^{(a)} and basis-ordered sl(1|2)
        P_swap = [0 1; 1 0]
        @test P_swap' * (-C1) * P_swap == SL12_ORDERED_GRAMS[1]
        @test P_swap' * (-C2) * P_swap == SL12_ORDERED_GRAMS[2]
        @test P_swap' * (-C3) * P_swap == SL12_ORDERED_GRAMS[3]
        @test Set(SL21_ODD_GRAMS) == Set([C1, C2, C3, SL12_ORDERED_GRAMS...])

        # Quadratic form formulas of Models I, II, III (§4)
        for n1 in -4:4, n2 in -4:4
            n = [n1, n2]
            @test dot(n, C1 * n) == 2 * n1 * (n1 - n2)
            @test dot(n, C2 * n) == 2 * n1 * n2
            @test dot(n, C3 * n) == 2 * (n2^2 - n1 * n2)
        end

        # Contrast with non-unimodular gl(1|1) (det = -4, §3.1)
        @test GL11_ROOT_GRAM' == GL11_ROOT_GRAM
        @test all(iseven, diag(GL11_ROOT_GRAM))
        @test exact_det(GL11_ROOT_GRAM) == -4
        @test spectral_inertia(GL11_ROOT_GRAM) == (1, 0, 1)
        @test exact_inv(GL11_ROOT_GRAM) == [0 1//2; 1//2 0]
    end

    @testset "2. Index-2 Congruence Diagonalization W_{(a)}^T C^{(a)} W_{(a)} = diag(2, -2)" begin
        @test length(SL21_CONGRUENCE_W) == 6
        for a in 1:6
            W = SL21_CONGRUENCE_W[a]
            C = SL21_ODD_GRAMS[a]
            @test W' * C * W == DIAG_TWO_MINUS_TWO
            @test abs(exact_det(W)) == 2

            # Index-2 sublattice / Construction-A mod-4 parity property
            for z1 in -3:3, z2 in -3:3
                z = [z1, z2]
                v = W * z
                q = dot(v, C * v)
                @test q == dot(z, DIAG_TWO_MINUS_TWO * z) == 2 * (z1^2 - z2^2)
                if mod(z1 - z2, 2) == 0
                    @test mod(q, 4) == 0
                end
            end
        end
    end

    @testset "3. GL(2, Z) Transitions T_{ab} = W_{(a)} W_{(b)}^{-1} Across All 6x6 Pairs" begin
        # Exact match with canonical generators T12, T13, T23, S_flip
        W_inv = [exact_inv(W) for W in SL21_CONGRUENCE_W]
        @test SL21_CONGRUENCE_W[1] * W_inv[2] == T12
        @test SL21_CONGRUENCE_W[1] * W_inv[3] == T13
        @test SL21_CONGRUENCE_W[2] * W_inv[3] == T23
        @test SL21_CONGRUENCE_W[2] * W_inv[5] == S_FLIP

        # Non-commutativity of transition matrices
        @test T12 * T23 != T23 * T12

        # All 6x6 pairs form an exact GL(2, Z) groupoid connecting all 6 matrices
        T_mat = Matrix{Matrix{Int}}(undef, 6, 6)
        for a in 1:6, b in 1:6
            T_rat = SL21_CONGRUENCE_W[a] * W_inv[b]
            @test all(x -> denominator(x) == 1, T_rat)
            T_int = Int.(numerator.(T_rat))
            T_mat[a, b] = T_int
            @test abs(exact_det(T_int)) == 1
            @test T_int' * SL21_ODD_GRAMS[a] * T_int == SL21_ODD_GRAMS[b]
        end

        # Groupoid identity & cocycle composition T_{ab} * T_{bc} == T_{ac}
        for a in 1:6
            @test T_mat[a, a] == Matrix{Int}(I, 2, 2)
        end
        for a in 1:6, b in 1:6, c in 1:6
            @test T_mat[a, b] * T_mat[b, c] == T_mat[a, c]
        end
    end

    @testset "4. Rank-2r g_{2r}^{(n)} Balanced & Rank-3r G_{3r}^{(n)} Unbalanced Gram Matrices" begin
        # (A) Rank-2r balanced g_{2r}^{(n)} = sl(2|1)^{\oplus(r-n)} \oplus sl(1|2)^{\oplus n}
        for r in 1:4
            for n in 0:r
                # Pick realizations: first r-n from sl(2|1) (indices 1..3), next n from sl(1|2) (indices 4..6)
                blocks = Matrix{Int}[]
                U_blocks = Matrix{Int}[]
                T_blocks = Matrix{Int}[]
                for j in 1:r
                    a = j <= (r - n) ? mod1(j, 3) : 3 + mod1(j, 3)
                    push!(blocks, SL21_ODD_GRAMS[a])
                    push!(U_blocks, C2)
                    # T_{a, 2} maps C^{(a)} -> C2 = U
                    T_a2 = Int.(numerator.(SL21_CONGRUENCE_W[a] * exact_inv(SL21_CONGRUENCE_W[2])))
                    push!(T_blocks, T_a2)
                end
                K2r = block_diag_int(blocks)
                U_r = block_diag_int(U_blocks)
                T_glob = block_diag_int(T_blocks)

                @test K2r' == K2r
                @test all(iseven, diag(K2r))
                @test exact_det(K2r) == (-1)^r
                @test spectral_inertia(K2r) == (r, 0, r)
                @test abs(exact_det(T_glob)) == 1
                @test T_glob' * K2r * T_glob == U_r
            end
        end

        # Explicit r = 2 rank-4 examples K^{(1,1)}, K^{(1,2)}, K^{(1,3)} (Eq. 5.136)
        for b in 1:3
            K4 = block_diag_int([SL21_ODD_GRAMS[1], SL21_ODD_GRAMS[b]])
            @test K4' == K4
            @test all(iseven, diag(K4))
            @test exact_det(K4) == 1
            @test spectral_inertia(K4) == (2, 0, 2)
        end

        # (B) Rank-3 building blocks gl(2|1) and gl(1|2)
        gl21_unimod = [block_diag_int([[1;;], SL21_ODD_GRAMS[a]]) for a in 1:3]
        gl12_unimod = [block_diag_int([[-1;;], SL12_ORDERED_GRAMS[a]]) for a in 1:3]
        gl21_even2  = [block_diag_int([[2;;], SL21_ODD_GRAMS[a]]) for a in 1:3]
        gl12_even2  = [block_diag_int([[-2;;], SL12_ORDERED_GRAMS[a]]) for a in 1:3]

        for a in 1:3
            @test exact_det(gl21_unimod[a]) == -1
            @test spectral_inertia(gl21_unimod[a]) == (2, 0, 1)
            @test !all(iseven, diag(gl21_unimod[a]))  # odd unimodular

            @test exact_det(gl12_unimod[a]) == 1
            @test spectral_inertia(gl12_unimod[a]) == (1, 0, 2)
            @test !all(iseven, diag(gl12_unimod[a]))  # odd unimodular

            @test exact_det(gl21_even2[a]) == -2
            @test all(iseven, diag(gl21_even2[a]))    # even non-unimodular
            @test spectral_inertia(gl21_even2[a]) == (2, 0, 1)

            @test exact_det(gl12_even2[a]) == 2
            @test all(iseven, diag(gl12_even2[a]))    # even non-unimodular
            @test spectral_inertia(gl12_even2[a]) == (1, 0, 2)
        end

        # (C) Rank-3r unbalanced G_{3r}^{(n)} = GL(2|1)^{r-n} x GL(1|2)^n
        for r in 1:3
            for n in 0:r
                p_exp = 2 * r - n
                q_exp = r + n
                nu_exp = p_exp - q_exp
                @test nu_exp == r - 2 * n

                blocks_uni = Matrix{Int}[]
                blocks_ev2 = Matrix{Int}[]
                for j in 1:r
                    a = mod1(j, 3)
                    if j <= r - n
                        push!(blocks_uni, gl21_unimod[a])
                        push!(blocks_ev2, gl21_even2[a])
                    else
                        push!(blocks_uni, gl12_unimod[a])
                        push!(blocks_ev2, gl12_even2[a])
                    end
                end
                K_uni = block_diag_int(blocks_uni)
                K_ev2 = block_diag_int(blocks_ev2)

                @test K_uni' == K_uni
                @test exact_det(K_uni) == (-1)^(r - n)
                @test spectral_inertia(K_uni) == (p_exp, 0, q_exp)
                # Oddness witness (first basis vector has norm +-1)
                e1 = zeros(Int, 3 * r); e1[1] = 1
                @test isodd(dot(e1, K_uni * e1))

                # Central-norm-2 even non-unimodular companion
                @test K_ev2' == K_ev2
                @test all(iseven, diag(K_ev2))
                @test abs(exact_det(K_ev2)) == BigInt(2)^r
                @test exact_det(K_ev2) == (-1)^(r - n) * BigInt(2)^r
                @test spectral_inertia(K_ev2) == (p_exp, 0, q_exp)
            end
        end

        # Explicit r = 2 rank-6 witnesses: Lambda_{4,2}, Lambda_{3,3} (odd!), Lambda_{2,4}
        Lambda_42 = block_diag_int([gl21_unimod[1], gl21_unimod[2]])
        Lambda_33_odd = block_diag_int([gl21_unimod[1], gl12_unimod[1]])
        Lambda_24 = block_diag_int([gl12_unimod[1], gl12_unimod[2]])
        Lambda_33_even = block_diag_int([C1, C2, C3])

        @test spectral_inertia(Lambda_42) == (4, 0, 2)
        @test exact_det(Lambda_42) == 1

        @test spectral_inertia(Lambda_33_odd) == (3, 0, 3)
        @test exact_det(Lambda_33_odd) == -1
        @test !all(iseven, diag(Lambda_33_odd))  # odd unimodular signature (3,3)

        @test spectral_inertia(Lambda_33_even) == (3, 0, 3)
        @test exact_det(Lambda_33_even) == -1
        @test all(iseven, diag(Lambda_33_even))  # even unimodular Lambda_{1,1}^{\oplus 3}

        @test spectral_inertia(Lambda_24) == (2, 0, 4)
        @test exact_det(Lambda_24) == 1
    end

    @testset "5. Schur Complement Identity & Generalized O(p,q) Cayley Isometry" begin
        # Exact rational Schur complement identity on K_cal = [K M; Mᵀ L]
        K_int = block_diag_int([C1, C2])  # r = 2, det = 1
        M_int = [1 -2; 0 1; 2 -1; -1 3]
        L_int = [3 1; 1 -2]
        K_cal = [K_int M_int; M_int' L_int]

        @test K_cal' == K_cal
        K_rat = Rational{BigInt}.(K_int)
        M_rat = Rational{BigInt}.(M_int)
        L_rat = Rational{BigInt}.(L_int)
        K_cal_rat = Rational{BigInt}.(K_cal)
        @test det(K_cal_rat) == det(K_rat) * det(L_rat - M_rat' * inv(K_rat) * M_rat)

        # Eq. (300) specialization: Mᵀ K^{-1} M = ξ L => det(K_cal) = (-1)^r (1 - ξ)^q det(L)
        # Take r = 1, K = C2 = [0 1; 1 0] (det = -1), M = [2 1; 1 2], so Mᵀ K^{-1} M = [4 5; 5 4].
        # Choose L = [4 5; 5 4] / ξ with ξ = 1//2 => Mᵀ K^{-1} M = (1//2) * L.
        K2_rat = Rational{BigInt}.(C2)
        M2_rat = Rational{BigInt}.([2 1; 1 2])
        xi = 1 // 2
        L2_rat = (M2_rat' * inv(K2_rat) * M2_rat) / xi
        K_cal_300 = [K2_rat M2_rat; M2_rat' L2_rat]
        @test det(K_cal_300) == ((-1)^1) * ((1 - xi)^2) * det(L2_rat)

        # Generalized O(p, q) Cayley isometry preserving η_{p,q} = diag(I_p, -I_q)
        for (p, q) in [(2, 1), (4, 2), (5, 3), (8, 8)]
            N = p + q
            eta = Diagonal(vcat(ones(Float64, p), -ones(Float64, q))) |> Matrix
            # Deterministic pseudo-random skew-η generator (fixed seed-free trig matrix)
            A = [sin(0.37 * i + 0.71 * j) for i in 1:N, j in 1:N]
            Omega = 0.05 * (A - eta * A' * eta)
            @test norm(Omega' * eta + eta * Omega) < 1e-14

            Cay = (I - Omega) / (I + Omega)
            @test norm(Cay' * eta * Cay - eta) < 1e-13
            @test isapprox(det(Cay), 1.0; atol=1e-12)

            # Preservation of integer Z^{p,q} quadratic form
            v_int = Float64.([mod(3 * i + 1, 5) - 2 for i in 1:N])
            q_before = dot(v_int, eta * v_int)
            q_after = dot(Cay * v_int, eta * (Cay * v_int))
            @test abs(q_after - q_before) < 1e-12

            # Chiral boundary projector split on η_{p,q}: P_+ + P_- = I, P_+ P_- = 0, (η Θ)ᵀ = η Θ
            P_plus = Diagonal(vcat(ones(Float64, p), zeros(Float64, q))) |> Matrix
            P_minus = I - P_plus
            @test P_plus^2 == P_plus
            @test P_minus^2 == P_minus
            @test iszero(P_plus * P_minus)
            @test iszero(P_minus * P_plus)
            ups = 1.75
            Theta = ups * (P_plus - P_minus)
            @test isapprox((eta * Theta)', eta * Theta; atol=1e-14)
        end
    end

    @testset "6. Weyl-Reflection Invariance, W_{sl3}/R_{sl3} ≃ Z3 Cosets & Spectral Orbit" begin
        # (A) sl(3) Cartan & gl(3) Gram matrices
        @test SL3_CARTAN' == SL3_CARTAN
        @test exact_det(SL3_CARTAN) == 3
        @test spectral_inertia(SL3_CARTAN) == (2, 0, 0)
        @test GL3_ROOT_GRAM == block_diag_int([[3;;], SL3_CARTAN])
        @test exact_det(GL3_ROOT_GRAM) == 9
        @test exact_inv(SL3_CARTAN) == [2//3 1//3; 1//3 2//3]

        # Simple Weyl reflections s1, s2 preserving sl3Cartan
        s1 = weyl_reflection(SL3_CARTAN, [1, 0], 1)
        s2 = weyl_reflection(SL3_CARTAN, [0, 1], 1)
        @test s1 == [-1 1; 0 1]
        @test s2 == [1 0; 1 -1]
        for s in (s1, s2)
            @test s * s == Matrix{Int}(I, 2, 2)
            @test exact_det(s) == -1
            @test s' * SL3_CARTAN * s == SL3_CARTAN
        end
        # S_3 braid relation (s1 * s2)^3 == I and full 6-element Weyl group
        @test (s1 * s2)^3 == Matrix{Int}(I, 2, 2)
        I2 = Matrix{Int}(I, 2, 2)
        weyl_S3 = [I2, s1, s2, s1 * s2, s2 * s1, s1 * s2 * s1]
        @test length(unique(weyl_S3)) == 6
        for w in weyl_S3
            @test w' * SL3_CARTAN * w == SL3_CARTAN
            @test abs(exact_det(w)) == 1
        end

        # Weyl-orbit quadratic-norm invariance on W_{sl3}
        v0 = [2, -1]
        q0 = dot(v0, SL3_CARTAN * v0)
        orbit = unique([w * v0 for w in weyl_S3])
        @test length(orbit) == 6
        for v in orbit
            @test dot(v, SL3_CARTAN * v) == q0
        end

        # (B) Discriminant cosets W_{sl3} / R_{sl3} ≃ Z_3
        # Root lattice R_{sl3} = SL3_CARTAN * Z^2; coset invariant: mod(w[1] + 2*w[2], 3)
        sl3_coset(w::Vector{Int}) = mod(w[1] + 2 * w[2], 3)
        # Columns of SL3_CARTAN generate R_{sl3}, both lie in coset 0
        @test sl3_coset(SL3_CARTAN[:, 1]) == 0
        @test sl3_coset(SL3_CARTAN[:, 2]) == 0

        # Verify closure and exact equivalence: w ∈ R_{sl3} <=> sl3_coset(w) == 0
        K_sl3_inv = exact_inv(SL3_CARTAN)
        for w1 in -5:5, w2 in -5:5
            w = [w1, w2]
            c = sl3_coset(w)
            in_root_lattice = all(x -> denominator(x) == 1, K_sl3_inv * w)
            @test in_root_lattice == (c == 0)
            # Adding any root vector preserves the coset
            for n1 in -2:2, n2 in -2:2
                rvec = SL3_CARTAN * [n1, n2]
                @test sl3_coset(w + rvec) == c
            end
        end
        # Representatives of all 3 cosets: [0,0], [1,0], [0,1]
        @test [sl3_coset([0, 0]), sl3_coset([1, 0]), sl3_coset([0, 1])] == [0, 1, 2]

        # 2D honeycomb Z_2 point reflection x ↦ λ_2 - x on coset representatives
        lambda2 = [1//3, 2//3]
        @test SL3_CARTAN * lambda2 == [0//1, 1//1]
        honeycomb_refl(x) = lambda2 - x
        x_sample = [4//3, -1//3]
        @test honeycomb_refl(honeycomb_refl(x_sample)) == x_sample

        # (C) sl(2|1) even-root Weyl reflections preserving C^{(1)}, C^{(2)}, C^{(3)}
        # Model I: α_1 = [1, 0] is even (norm 2)
        s_C1 = weyl_reflection(C1, [1, 0], 1)
        @test s_C1 == [-1 1; 0 1]
        @test s_C1 * s_C1 == I2
        @test exact_det(s_C1) == -1
        @test s_C1' * C1 * s_C1 == C1

        # Model III: α_2 = [0, 1] is even (norm 2)
        s_C3 = weyl_reflection(C3, [0, 1], 1)
        @test s_C3 == [1 0; 1 -1]
        @test s_C3 * s_C3 == I2
        @test exact_det(s_C3) == -1
        @test s_C3' * C3 * s_C3 == C3

        # Model II (U = C2): simple roots are isotropic odd, while α_1 + α_2 = [1, 1] is even (norm 2)
        s_C2 = weyl_reflection(C2, [1, 1], 1)
        @test s_C2 == [0 -1; -1 0]
        @test s_C2 * s_C2 == I2
        @test exact_det(s_C2) == -1
        @test s_C2' * C2 * s_C2 == C2

        # Spectral invariance under both Weyl reflections and odd-reflection transitions
        evals_C2 = eigvals(Symmetric(Float64.(C2)))
        @test isapprox(sort(evals_C2), [-1.0, 1.0]; atol=1e-12)
        for (a, C) in enumerate(SL21_ODD_GRAMS)
            # Note: C1, C3 have eigenvalues 1 +- sqrt(2), whereas C2 has +-1;
            # all 6 share exact Sylvester inertia (1, 0, 1) and congruent diag(2,-2) spectrum!
            @test spectral_inertia(C) == (1, 0, 1)
            W = SL21_CONGRUENCE_W[a]
            @test isapprox(sort(eigvals(Symmetric(Float64.(W' * C * W)))), [-2.0, 2.0]; atol=1e-12)
        end
    end

    @testset "7. NSSW Twisted Narain & Klein Glide Reflection Checks" begin
        I2 = Matrix{Int}(I, 2, 2)
        P_R_diag = [1 0; 0 -1]
        eta11 = Float64.(P_R_diag)
        B_diag(beta) = [cosh(beta) sinh(beta); sinh(beta) cosh(beta)]

        # (A) Chamber reflections P_R^{(a)}, twists δ^{(a)}, and Klein glide reflections g_a
        for a in 1:6
            W = SL21_CONGRUENCE_W[a]
            W_inv = exact_inv(W)
            C = SL21_ODD_GRAMS[a]

            P_R_rat = W * P_R_diag * W_inv
            @test all(x -> denominator(x) == 1, P_R_rat)
            P_R = Int.(numerator.(P_R_rat))
            @test P_R * P_R == I2
            @test exact_det(P_R) == -1
            @test P_R' * C * P_R == C

            delta = W * [1, 0]
            @test dot(delta, C * delta) == 2
            @test all(isinteger, 2 .* delta)
            @test P_R * delta == delta

            g_a(x) = P_R * x + delta
            for x1 in -3:3, x2 in -3:3
                x = [x1, x2]
                @test g_a(g_a(x)) == x + 2 * delta
            end

            # 2D boost conjugation P_R^{(a)} * B_a(β) * P_R^{(a)} == B_a(-β)
            W_f = Float64.(W)
            W_inv_f = Float64.(W_inv)
            C_f = Float64.(C)
            P_R_f = Float64.(P_R)
            B_a(beta) = W_f * B_diag(beta) * W_inv_f
            H_a(beta) = W_inv_f' * (B_diag(beta)' * B_diag(beta)) * W_inv_f

            for beta in (-0.7, -0.25, 0.0, 0.25, 0.7)
                @test isapprox(B_a(beta)' * C_f * B_a(beta), C_f; atol=1e-12)
                @test isapprox(P_R_f * B_a(beta) * P_R_f, B_a(-beta); atol=1e-12)
            end

            # Symmetrized P_R-closed lattice shell => Λ(-β) == Λ(β) => Λ'(0) == 0
            base_pts = [[x1, x2] for x1 in -3:3 for x2 in -3:3]
            shell_pts = unique(vcat(base_pts, [P_R * x for x in base_pts]))
            delta_f = Float64.(delta)
            Lambda_a(beta) = sum(exp(-0.5 * dot(Float64.(x) + delta_f, H_a(beta) * (Float64.(x) + delta_f))) for x in shell_pts)
            for beta in (0.1, 0.35, 0.8)
                @test isapprox(Lambda_a(-beta), Lambda_a(beta); rtol=1e-13, atol=1e-14)
            end
            h_step = 1e-4
            dLambda0 = (Lambda_a(h_step) - Lambda_a(-h_step)) / (2 * h_step)
            @test abs(dLambda0) < 1e-10
        end

        # (B) gl(2|1) tachyon-free twist: δ_L = [1, 1], δ_R = [0] (δ_L^2 - δ_R^2 = 2)
        delta_L = [1, 1]
        delta_R = [0]
        @test dot(delta_L, delta_L) - dot(delta_R, delta_R) == 2

        # (C) Diagonal 2D boost conjugation & extremality
        for beta in (-0.65, 0.0, 0.65)
            @test isapprox(B_diag(beta)' * eta11 * B_diag(beta), eta11; atol=1e-13)
            @test isapprox(Float64.(P_R_diag) * B_diag(beta) * Float64.(P_R_diag), B_diag(-beta); atol=1e-13)
        end
        H_diag(beta) = B_diag(beta)' * B_diag(beta)
        diag_pts = [[Float64(x1), Float64(x2)] for x1 in -4:4 for x2 in -4:4]
        Lambda_diag(beta) = sum(exp(-0.5 * dot(x + [1.0, 0.0], H_diag(beta) * (x + [1.0, 0.0]))) for x in diag_pts)
        @test isapprox(Lambda_diag(-0.4), Lambda_diag(0.4); rtol=1e-13, atol=1e-14)
        @test abs((Lambda_diag(1e-4) - Lambda_diag(-1e-4)) / 2e-4) < 1e-10

        # (D) O(p, q) duality η * Sᵀ * η = S^{-1} for Cayley boosts
        for (p, q) in [(1, 1), (2, 1), (4, 2), (5, 3)]
            N = p + q
            eta = Diagonal(vcat(ones(Float64, p), -ones(Float64, q))) |> Matrix
            A = [cos(0.43 * i - 0.61 * j) for i in 1:N, j in 1:N]
            Omega = 0.05 * (A - eta * A' * eta)
            S = (I - Omega) / (I + Omega)
            @test isapprox(eta * S' * eta, inv(S); atol=1e-13)
        end
    end

end

@printf("All arXiv:2612.05626v1 Super-Narain-CS exact integer & spectral tests passed.\n")
