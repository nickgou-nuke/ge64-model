# SPDX-License-Identifier: Apache-2.0
"""
    MathArchetypes

Canonical pure-mathematics index covering Archetypes 1–8 and Lie-cocycle
induced bilinear forms, implemented with general-dimension algorithms and
zero domain-specific coupling.
"""
module MathArchetypes

using LinearAlgebra
using Random

# ============================================================================
# Exports
# ============================================================================

# Archetype 1: Split Clifford–Krein Algebras & 5-Graded Tripotent Orbits
export clifford_split_gammas,
       tripotent_sandwich_projectors,
       tripotent_ad_drazin,
       tripotent_tangent_projector,
       krein_involution,
       krein_cayley_chart,
       krein_householder_reflection,
       pin_reflection_atlas_factor,
       tripotent_cayley_retract

# Archetype 2: Symmetric Cones, Unified eps-Cayley Domains, & Legendre–Bregman Duality
export eps_cayley_transform,
       eps_cayley_defect,
       parakahler_peirce_split,
       cone_logdet_potential,
       cone_legendre_dual,
       cone_dual_potential,
       cone_hessian_metric,
       matrix_log_quadrature,
       bregman_logdet_divergence,
       dual_riccati_rhs,
       primal_mirror_descent_step,
       primal_mirror_descent_flow

# Archetype 3: Self-Concordant Barriers, Dikin Ellipsoids, & Hilbert–Birkhoff Contractions
export logdet_barrier,
       logdet_grad,
       logdet_hessian_apply,
       newton_decrement,
       damped_newton_barrier_step,
       path_following_ipm,
       randomized_dikin_walk,
       hilbert_projective_distance,
       birkhoff_contraction_bound,
       binary_prefix_partition

# Archetype 4: Singular Symmetric Response, Index-2 Drazin Splitting, & Symplectic Jordan Chains
export singular_symmetric_response,
       drazin_index2_schur_sylvester,
       symplectic_drazin_certificates,
       parabolic_symplectic_flow

# Archetype 5: Noncommutative Sp_2(A) Cocycle Actions & Metriplectic Double-Bracket Flows
export noncomm_sp2_mul,
       noncomm_sp2_inv,
       sp2_mobius_action,
       sp2_automorphy_cocycle,
       finite_abelian_dft,
       finite_abelian_idft,
       metriplectic_double_bracket_rhs,
       metriplectic_double_bracket_step,
       metriplectic_double_bracket_evolve,
       su11_element,
       su11_moment_coordinates,
       su11_moment_hyperboloid

# Follow-up (Archetypes 2, 4, 5): Lie Two-Cocycle Induced Bilinear Forms
export lie_cocycle_induced_form

# Archetype 6: Binary Forms on CP^1, Moduli M_{0,N}, & Confluent Gaudin / Bethe Systems
export companion_matrix_cp1_roots,
       stereographic_s2_from_c,
       ibr_tensor_residues,
       gaudin_commuting_family,
       confluent_bethe_residual,
       confluent_bethe_jacobian,
       confluent_bethe_newton_solve,
       confluent_bethe_homotopy_solve,
       root_constellation_moment_check

# Archetype 7: Involutive Z_2 Quotient Descent, Twisted Commutants, & Split Unimodular Lattices
export ParityBlockOperator,
       z2_twisted_commutant_check,
       z2_quotient_descent,
       exterior_hodge_star,
       split_hyperbolic_metric,
       split_lattice_theta,
       klein_cylinder_poisson_pair

# Archetype 8: Exact Modular/Radix Arithmetic (8a, 8b) & Hyperpower Drazin Identities (8c)
export radix_mantissa_slice,
       radix_split_matmul,
       crt_moduli_15,
       crt_moduli_16,
       smod,
       garner_reconstruct_exact,
       crt_exact_matmul,
       crt_triple_matmul,
       crt_complex_mul,
       hyperpower_step,
       iterative_drazin_hyperpower

# ============================================================================
# Shared Internal Helpers (Decomposition-Free Linear Algebra & Quadrature)
# ============================================================================

@inline _herm(A::AbstractMatrix{<:Real}) = 0.5 .* (Matrix{Float64}(A) .+ transpose(Matrix{Float64}(A)))
@inline _herm(A::AbstractMatrix{<:Complex}) = 0.5 .* (Matrix{ComplexF64}(A) .+ Matrix{ComplexF64}(A)')

function _gauss_legendre_unit_ef(n::Int)::Tuple{Vector{Float64},Vector{Float64}}
    n >= 1 || throw(ArgumentError("Gauss-Legendre order n must be >= 1, got $n"))
    if n == 1
        return Float64[0.5], Float64[1.0]
    end
    nodes = Vector{Float64}(undef, n)
    weights = Vector{Float64}(undef, n)
    m = div(n + 1, 2)
    nf = Float64(n)
    for i in 1:m
        theta = pi * (Float64(i) - 0.25) / (nf + 0.5)
        z = cos(theta)
        for _ in 1:64
            p1 = 1.0
            p2 = 0.0
            for j in 1:n
                p3 = p2
                p2 = p1
                p1 = ((2.0 * Float64(j) - 1.0) * z * p2 - Float64(j - 1) * p3) / Float64(j)
            end
            pp = nf * (z * p1 - p2) / (z * z - 1.0)
            dz = p1 / pp
            z -= dz
            if abs(dz) <= 1e-15 * max(1.0, abs(z))
                break
            end
        end
        p1 = 1.0
        p2 = 0.0
        for j in 1:n
            p3 = p2
            p2 = p1
            p1 = ((2.0 * Float64(j) - 1.0) * z * p2 - Float64(j - 1) * p3) / Float64(j)
        end
        pp = nf * (z * p1 - p2) / (z * z - 1.0)
        w = 1.0 / ((1.0 - z * z) * pp * pp)
        nodes[i] = 0.5 * (1.0 - z)
        nodes[n + 1 - i] = 0.5 * (1.0 + z)
        weights[i] = w
        weights[n + 1 - i] = w
    end
    return nodes, weights
end

function _coupled_ns_sqrt_herm(A::AbstractMatrix{<:Number}; maxiter::Int=60, tol::Float64=1e-13)
    n = size(A, 1)
    is_c = eltype(A) <: Complex
    T_el = is_c ? ComplexF64 : Float64
    In = Matrix{T_el}(I, n, n)
    Am = is_c ? _herm(A) : _herm(Float64.(A))
    c = max(sqrt(Float64(opnorm(Am, 1)) * Float64(opnorm(Am, Inf))), 1e-12)
    Y = is_c ? _herm(Am ./ c) : _herm(Am ./ c)
    Z = copy(In)
    for _ in 1:maxiter
        Tmat = 1.5 .* In .- 0.5 .* (Z * Y)
        Y_next = is_c ? _herm(Y * Tmat) : _herm(Y * Tmat)
        Z_next = is_c ? _herm(Tmat * Z) : _herm(Tmat * Z)
        err = norm(Y_next .- Y) / max(1.0, norm(Y_next))
        Y = Y_next
        Z = Z_next
        err <= tol && break
    end
    return (sqrt = sqrt(c) .* Y, inv_sqrt = Z ./ sqrt(c))
end

function _spd_lambda_max(Z::AbstractMatrix{<:Real}; squarings::Int=24)::Float64
    n = size(Z, 1)
    n == 0 && return 0.0
    Zm = _herm(Float64.(Z))
    tz = tr(Zm)
    tz <= 0.0 && return 0.0
    W = _herm(Zm ./ tz)
    for _ in 1:squarings
        W2 = _herm(W * W)
        tw = tr(W2)
        tw <= 0.0 && break
        W_next = W2 ./ tw
        diff = norm(W_next - W)
        W = W_next
        diff <= 1e-14 && break
    end
    return tr(Zm * W) / max(1e-300, tr(W))
end

function _qr_kernel_basis(A::AbstractMatrix{T}; tol::Float64=1e-10) where {T<:Number}
    m, n = size(A)
    F_el = T <: Complex ? ComplexF64 : Float64
    Am = Matrix{F_el}(A)
    n == 0 && return zeros(F_el, 0, 0)
    F = qr(Am, ColumnNorm())
    R = F.R
    p = F.p
    scale = isempty(R) ? 0.0 : maximum(abs, diag(R))
    thresh = tol * max(1.0, scale, Float64(opnorm(Am, Inf)))
    kmax = min(m, n)
    r = 0
    for k in 1:kmax
        if abs(R[k, k]) > thresh
            r = k
        else
            break
        end
    end
    null_dim = n - r
    null_dim == 0 && return zeros(F_el, n, 0)
    V = zeros(F_el, n, null_dim)
    R11 = UpperTriangular(R[1:r, 1:r])
    for j in 1:null_dim
        col = r + j
        x = zeros(F_el, n)
        if r > 0
            x[1:r] .= -(R11 \ R[1:r, col])
        end
        x[col] = one(F_el)
        V[p, j] .= x
    end
    Q_null = Matrix(qr(V).Q)[:, 1:null_dim]
    return Q_null
end

# ============================================================================
# Archetype 1: Split Clifford–Krein Algebras & 5-Graded Tripotent Orbits
# ============================================================================

const _CL_I2 = Float64[1 0; 0 1]
const _CL_X2 = Float64[0 1; 1 0]
const _CL_Z2 = Float64[1 0; 0 -1]
const _CL_E2 = Float64[0 -1; 1 0]

"""
    clifford_split_gammas(p::Int) -> Vector{Matrix{Float64}}

Construct the `2p` real `2^p × 2^p` generators `Γ₁, …, Γ_{2p}` of the split
Clifford algebra `Cl(p, p) ≅ M_{2^p}(ℝ)` satisfying `{Γ_a, Γ_b} = 2 η_{ab} I`
with `η = diag(+I_p, -I_p)`.
"""
function clifford_split_gammas(p::Int)::Vector{Matrix{Float64}}
    p >= 0 || throw(ArgumentError("Split signature parameter p must be >= 0, got $p"))
    p == 0 && return Matrix{Float64}[]
    gammas = Vector{Matrix{Float64}}(undef, 2 * p)
    for k in 1:p
        factors_pos = Matrix{Float64}[i < k ? _CL_Z2 : (i == k ? _CL_X2 : _CL_I2) for i in 1:p]
        factors_neg = Matrix{Float64}[i < k ? _CL_Z2 : (i == k ? _CL_E2 : _CL_I2) for i in 1:p]
        gammas[k] = foldl(kron, factors_pos)
        gammas[p + k] = foldl(kron, factors_neg)
    end
    return gammas
end

"""
    tripotent_sandwich_projectors(T::AbstractMatrix, X::AbstractMatrix)

Compute the coordinate-free 5-grading sandwich projectors of a tripotent `T`
(`T^3 = T`) acting on `X`:
- `P_pm2 = (1/2) * (T^2 * X * T^2 - T * X * T)`
- `P_pm1 = T^2 * X + X * T^2 - 2 * T^2 * X * T^2`
- `P_tan = P_pm2 + P_pm1`
- `P_0   = X - P_tan`

Returns `(P_pm2=..., P_pm1=..., P_0=..., P_tan=...)`.
"""
function tripotent_sandwich_projectors(T::AbstractMatrix, X::AbstractMatrix)
    n = size(T, 1)
    size(T) == (n, n) && size(X) == (n, n) ||
        throw(DimensionMismatch("T and X must be square matrices of equal size, got $(size(T)) and $(size(X))"))
    T2 = T * T
    T2XT2 = T2 * X * T2
    TXT = T * X * T
    P_pm2 = 0.5 .* (T2XT2 .- TXT)
    P_pm1 = (T2 * X .+ X * T2) .- 2.0 .* T2XT2
    P_tan = P_pm2 .+ P_pm1
    P_0 = X .- P_tan
    return (P_pm2=P_pm2, P_pm1=P_pm1, P_0=P_0, P_tan=P_tan)
end

"""
    tripotent_ad_drazin(T::AbstractMatrix, X::AbstractMatrix)

Evaluate the closed-form group inverse `(ad_T)^D(X) = [T, X] + (3/4) * T * [T, X] * T`
for a tripotent `T` (`T^3 = T`).
"""
function tripotent_ad_drazin(T::AbstractMatrix, X::AbstractMatrix)
    n = size(T, 1)
    size(T) == (n, n) && size(X) == (n, n) ||
        throw(DimensionMismatch("T and X must be square matrices of equal size"))
    adX = T * X - X * T
    return adX .+ 0.75 .* (T * adX * T)
end

"""
    tripotent_tangent_projector(T::AbstractMatrix, X::AbstractMatrix)

Evaluate the orbit tangent projector `Π_tan(X) = Π_{±2}(X) + Π_{±1}(X) = [T, (ad_T)^D(X)]`.
"""
function tripotent_tangent_projector(T::AbstractMatrix, X::AbstractMatrix)
    return tripotent_sandwich_projectors(T, X).P_tan
end

"""
    krein_involution(gamma::AbstractMatrix, X::AbstractMatrix)

Compute the Krein adjoint `X^♯ = γ X† γ⁻¹` for an invertible Hermitian involution `γ`.
Uses `γ X† γ` directly when `γ² ≈ I`, and linear solve otherwise.
"""
function krein_involution(gamma::AbstractMatrix, X::AbstractMatrix)
    n = size(gamma, 1)
    size(gamma) == (n, n) && size(X) == (n, n) ||
        throw(DimensionMismatch("gamma and X must be square matrices of equal size"))
    In = Matrix{eltype(gamma)}(I, n, n)
    if norm(gamma * gamma - In) <= 1e-13 * max(1.0, Float64(n))
        return gamma * Matrix(X') * gamma
    end
    return gamma * (Matrix(X') / gamma)
end

"""
    krein_cayley_chart(gamma::AbstractMatrix, B::AbstractMatrix)

Evaluate the Krein–Cayley chart `S = (I - B)(I + B)⁻¹`, `V = (I + B)⁻¹`, and the
exact identity `γ - S† γ S = 2 V† (B† γ + γ B) V`.
Returns `(S=S, V=V, lhs=lhs, rhs=rhs, defect_residual=norm(lhs - rhs))`.
"""
function krein_cayley_chart(gamma::AbstractMatrix, B::AbstractMatrix)
    n = size(gamma, 1)
    size(gamma) == (n, n) && size(B) == (n, n) ||
        throw(DimensionMismatch("gamma and B must be square matrices of equal size"))
    T_el = promote_type(Float64, float(eltype(gamma)), float(eltype(B)))
    In = Matrix{T_el}(I, n, n)
    gm = Matrix{T_el}(gamma)
    Bm = Matrix{T_el}(B)
    V = (In + Bm) \ In
    S = (In - Bm) * V
    lhs = gm - S' * gm * S
    rhs = 2.0 .* (V' * (Bm' * gm + gm * Bm) * V)
    return (S=S, V=V, lhs=lhs, rhs=rhs, defect_residual=norm(lhs - rhs))
end

"""
    krein_householder_reflection(gamma::AbstractMatrix, u::AbstractVector)

Construct the Krein Householder reflection `R_u = I - 2 (u u† γ) / (u† γ u)`
for a non-isotropic vector `u` (`u† γ u ≠ 0`). Satisfies `R_u² = I`, `R_u† γ R_u = γ`,
and `R_u u = -u`.
"""
function krein_householder_reflection(gamma::AbstractMatrix, u::AbstractVector)
    n = size(gamma, 1)
    size(gamma) == (n, n) && length(u) == n ||
        throw(DimensionMismatch("gamma must be n×n and u must have length n"))
    denom = dot(u, gamma * u)
    scale = max(1.0, Float64(norm(u))^2 * Float64(opnorm(gamma, 1)))
    abs(denom) > 1e-14 * scale ||
        throw(ArgumentError("Vector u is Krein-isotropic (u† γ u ≈ 0); cannot form reflection"))
    T_el = promote_type(Float64, float(eltype(gamma)), float(eltype(u)))
    In = Matrix{T_el}(I, n, n)
    ug = (u * (u' * gamma)) ./ denom
    return In - 2.0 .* ug
end

"""
    pin_reflection_atlas_factor(gamma::AbstractMatrix, S::AbstractMatrix; tol::Real=1e-10)

Factor a Krein isometry `S` (`S† γ S = γ`) across the `-1 ∈ σ(S)` chart boundary
by extracting a finite sequence of Krein Householder reflections `R = R_{u_1} ⋯ R_{u_k}`
in `Pin(p, p)` such that `S_chart = R * S` avoids `-1` and admits a Cayley chart
`B = (I - S_chart)(I + S_chart)⁻¹` with `S = R * S_chart`.
"""
function pin_reflection_atlas_factor(gamma::AbstractMatrix, S::AbstractMatrix; tol::Real=1e-10)
    n = size(gamma, 1)
    size(gamma) == (n, n) && size(S) == (n, n) ||
        throw(DimensionMismatch("gamma and S must be square matrices of equal size"))
    T_el = promote_type(Float64, float(eltype(gamma)), float(eltype(S)))
    In = Matrix{T_el}(I, n, n)
    gm = Matrix{T_el}(gamma)
    S_cur = Matrix{T_el}(S)
    R_prod = copy(In)
    reflections = Matrix{T_el}[]
    tol_f = Float64(tol)

    for _ in 1:n
        K_neg = _qr_kernel_basis(In + S_cur; tol=tol_f)
        kdim = size(K_neg, 2)
        kdim == 0 && break

        u_chosen = nothing
        best_q = 0.0
        # Search kernel basis and pairwise combinations for a non-isotropic vector
        for j in 1:kdim
            v = K_neg[:, j]
            q = abs(dot(v, gm * v))
            if q > best_q
                best_q = q
                u_chosen = v
            end
        end
        if best_q <= 1e-12 * max(1.0, Float64(opnorm(gm, 1)))
            for j1 in 1:kdim, j2 in (j1 + 1):kdim
                for coeff in (one(T_el), -one(T_el))
                    v = K_neg[:, j1] + coeff * K_neg[:, j2]
                    nv = norm(v)
                    nv == 0 && continue
                    v ./= nv
                    q = abs(dot(v, gm * v))
                    if q > best_q
                        best_q = q
                        u_chosen = v
                    end
                end
            end
        end
        if u_chosen === nothing || best_q <= 1e-12 * max(1.0, Float64(opnorm(gm, 1)))
            break
        end
        R_u = krein_householder_reflection(gm, u_chosen)
        push!(reflections, R_u)
        R_prod = R_prod * R_u
        S_cur = R_u * S_cur
    end

    A_chart = In + S_cur
    F_chart = lu(A_chart; check=false)
    chart_invertible = issuccess(F_chart) && minimum(abs, diag(F_chart.U)) > tol_f * max(1.0, Float64(opnorm(A_chart, Inf)))
    B = chart_invertible ? ((In - S_cur) / F_chart) : fill(T_el(NaN), n, n)
    return (
        reflections = reflections,
        reflection_product = R_prod,
        S_chart = S_cur,
        B = B,
        residual = norm(Matrix{T_el}(S) - R_prod * S_cur),
        chart_invertible = chart_invertible,
    )
end

"""
    tripotent_cayley_retract(T::AbstractMatrix, V::AbstractMatrix, gamma::AbstractMatrix; dt::Real=0.1)

Perform a drift-free Cayley retraction `T_next = S * T * S⁻¹` from tripotent `T`
(`T³ = T`) along the orbit tangent projection `V_tan = Π_tan(V)`, using the closed-form
group inverse generator `G = (dt / 2) * (ad_T)^D(V_tan)` (skew-projected in the Krein
involution when `T` is Krein-self-adjoint) with automatic `Pin(p, p)` reflection/step
fallback when `I + G` is ill-conditioned.
"""
function tripotent_cayley_retract(
    T::AbstractMatrix,
    V::AbstractMatrix,
    gamma::AbstractMatrix;
    dt::Real=0.1,
)
    n = size(T, 1)
    size(T) == (n, n) && size(V) == (n, n) && size(gamma) == (n, n) ||
        throw(DimensionMismatch("T, V, and gamma must be square matrices of equal size"))
    T_el = promote_type(Float64, float(eltype(T)), float(eltype(V)), float(eltype(gamma)))
    Tm = Matrix{T_el}(T)
    Vm = Matrix{T_el}(V)
    gm = Matrix{T_el}(gamma)
    In = Matrix{T_el}(I, n, n)

    V_tan = tripotent_tangent_projector(Tm, Vm)
    B0 = tripotent_ad_drazin(Tm, V_tan)
    is_krein_sa = norm(krein_involution(gm, Tm) - Tm) <= 1e-6 * max(1.0, Float64(norm(Tm)))
    # If T is Krein-self-adjoint, project generator onto Krein-skew Lie subalgebra
    if is_krein_sa
        B0 = 0.5 .* (B0 .- krein_involution(gm, B0))
    end

    dt_eff = Float64(dt)
    G = (0.5 * dt_eff) .* B0
    # Ensure G is inside the Cayley chart ball and I + G, S are well-conditioned; halve G if needed
    for _ in 1:32
        if Float64(opnorm(G, Inf)) <= 0.35
            ApG = In + G
            F = lu(ApG; check=false)
            scale_G = max(1.0, Float64(opnorm(ApG, Inf)))
            if issuccess(F) && minimum(abs, diag(F.U)) > 1e-2 * scale_G
                S = (In - G) / F
                if all(isfinite, S) && Float64(opnorm(S, Inf)) <= 10.0
                    F_S = lu(S; check=false)
                    scale_S = max(1.0, Float64(opnorm(S, Inf)))
                    if issuccess(F_S) && minimum(abs, diag(F_S.U)) > 1e-2 * scale_S
                        T_next = is_krein_sa ? (S * Tm * krein_involution(gm, S)) : ((S * Tm) / F_S)
                        if is_krein_sa
                            T_next = 0.5 .* (T_next .+ krein_involution(gm, T_next))
                        end
                        return (
                            T_next = T_next,
                            S = S,
                            B = G,
                            tangent_step = V_tan,
                            tripotent_residual = norm(T_next * T_next * T_next - T_next),
                        )
                    end
                end
            end
        end
        G .*= 0.5
    end
    throw(ArgumentError("tripotent_cayley_retract could not find a well-conditioned Cayley step after 32 halvings"))
end

# ============================================================================
# Archetype 2: Symmetric Cones, Unified eps-Cayley Domains, & Legendre–Bregman Duality
# ============================================================================

@inline function _spd_cholesky(X::AbstractMatrix{<:Number})
    n = size(X, 1)
    size(X, 2) == n || throw(DimensionMismatch("Cone element must be square, got $(size(X))"))
    H = eltype(X) <: Complex ? _herm(X) : _herm(Float64.(X))
    C = cholesky(Hermitian(H); check=false)
    issuccess(C) || throw(DomainError("Matrix is not strictly positive definite"))
    return C
end

"""
    eps_cayley_transform(X::AbstractMatrix, beta::AbstractMatrix; eps::Int=-1)

Unified `ε`-Cayley transform (`ε ∈ {-1, +1}`):
- `ε = -1` (Kähler/Bergman): `Z = X + i β`, `W = (Z - i I)(Z + i I)⁻¹` (`n × n` complex).
- `ε = +1` (Para-Kähler bi-Lagrangian): `2n × 2n` split-complex operator
  `Z = [X β; β X]`, `ι = [0 I; I 0]`, `W = (Z - ι)(Z + ι)⁻¹`.
"""
function eps_cayley_transform(X::AbstractMatrix{<:Number}, beta::AbstractMatrix{<:Number}; eps::Int=-1)
    n = size(X, 1)
    size(X) == (n, n) && size(beta) == (n, n) ||
        throw(DimensionMismatch("X and beta must be square matrices of equal size"))
    (eps == -1 || eps == 1) || throw(ArgumentError("eps must be -1 or +1, got $eps"))
    if eps == -1
        In = Matrix{ComplexF64}(I, n, n)
        Z = Matrix{ComplexF64}(X) + im * Matrix{ComplexF64}(beta)
        return (Z - im * In) / (Z + im * In)
    else
        T_el = promote_type(Float64, float(eltype(X)), float(eltype(beta)))
        In = Matrix{T_el}(I, n, n)
        Z0 = zeros(T_el, n, n)
        Xm = Matrix{T_el}(X)
        bm = Matrix{T_el}(beta)
        Z = vcat(hcat(Xm, bm), hcat(bm, Xm))
        iota = vcat(hcat(Z0, In), hcat(In, Z0))
        return (Z - iota) / (Z + iota)
    end
end

"""
    eps_cayley_defect(X::AbstractMatrix, beta::AbstractMatrix; eps::Int=-1)

Verify the unified `ε`-Cayley defect identity `I - W* W = (-4 ε) V* β V` for
`ε ∈ {-1, +1}`, returning `(W=W, V=V, lhs=lhs, rhs=rhs, defect_residual=norm(lhs - rhs))`.
"""
function eps_cayley_defect(X::AbstractMatrix{<:Number}, beta::AbstractMatrix{<:Number}; eps::Int=-1)
    n = size(X, 1)
    size(X) == (n, n) && size(beta) == (n, n) ||
        throw(DimensionMismatch("X and beta must be square matrices of equal size"))
    (eps == -1 || eps == 1) || throw(ArgumentError("eps must be -1 or +1, got $eps"))
    if eps == -1
        In = Matrix{ComplexF64}(I, n, n)
        Z = Matrix{ComplexF64}(X) + im * Matrix{ComplexF64}(beta)
        V = (Z + im * In) \ In
        W = (Z - im * In) * V
        lhs = In - W' * W
        rhs = 4.0 .* (V' * Matrix{ComplexF64}(beta) * V)
        return (W=W, V=V, lhs=lhs, rhs=rhs, defect_residual=norm(lhs - rhs))
    else
        T_el = promote_type(Float64, float(eltype(X)), float(eltype(beta)))
        In = Matrix{T_el}(I, n, n)
        I2n = Matrix{T_el}(I, 2 * n, 2 * n)
        Z0 = zeros(T_el, n, n)
        Xm = Matrix{T_el}(X)
        bm = Matrix{T_el}(beta)
        Z = vcat(hcat(Xm, bm), hcat(bm, Xm))
        iota = vcat(hcat(Z0, In), hcat(In, Z0))
        K = vcat(hcat(In, Z0), hcat(Z0, -In))
        V = (Z + iota) \ I2n
        W = (Z - iota) * V
        W_star = K * Matrix(W') * K
        V_star = K * Matrix(V') * K
        B_emb = vcat(hcat(bm, Z0), hcat(Z0, bm))
        lhs = I2n - W_star * W
        rhs = (-4.0 * eps) .* (V_star * B_emb * V)
        return (W=W, V=V, lhs=lhs, rhs=rhs, defect_residual=norm(lhs - rhs))
    end
end

"""
    parakahler_peirce_split(X::AbstractMatrix, beta::AbstractMatrix)

Decompose `Z = X + j β` (`j² = +1`, `j* = -j`) into Peirce null coordinates
`Z_+ = X + β`, `Z_- = X - β` along idempotents `e_+ = (1+j)/2`, `e_- = (1-j)/2`,
and return their Cayley transforms `W_+`, `W_-` and defect `W_-† W_+ - I = 4 V_-† β V_+`.
"""
function parakahler_peirce_split(X::AbstractMatrix{<:Number}, beta::AbstractMatrix{<:Number})
    n = size(X, 1)
    size(X) == (n, n) && size(beta) == (n, n) ||
        throw(DimensionMismatch("X and beta must be square matrices of equal size"))
    T_el = promote_type(Float64, float(eltype(X)), float(eltype(beta)))
    In = Matrix{T_el}(I, n, n)
    Xm = Matrix{T_el}(X)
    bm = Matrix{T_el}(beta)
    Zp = Xm + bm
    Zm = Xm - bm
    Vp = (Zp + In) \ In
    Vm = (Zm - In) \ In
    Wp = (Zp - In) * Vp
    Wm = (Zm + In) * Vm
    defect_lhs = Wm' * Wp - In
    defect_rhs = 4.0 .* (Vm' * bm * Vp)
    return (
        plus = Zp,
        minus = Zm,
        W_plus = Wp,
        W_minus = Wm,
        V_plus = Vp,
        V_minus = Vm,
        defect_residual = norm(defect_lhs - defect_rhs),
    )
end

"""
    cone_logdet_potential(x, nu) -> Float64

Symmetric-cone log-det potential `Ψ_ν(x) = -ν log det(x)` on `Sym⁺(n)` / `Herm⁺(n)`
(computed decomposition-free via Cholesky), positive orthant `ℝ₊ⁿ`, or `(0, ∞)`.
"""
function cone_logdet_potential(x::Real, nu::Real)::Float64
    x > 0 || throw(DomainError(x, "Scalar cone element must be > 0"))
    return -Float64(nu) * log(Float64(x))
end

function cone_logdet_potential(x::AbstractVector{<:Real}, nu::Real)::Float64
    all(>(0), x) || throw(DomainError("Vector cone element must have strictly positive entries"))
    return -Float64(nu) * sum(v -> log(Float64(v)), x)
end

function cone_logdet_potential(x::AbstractMatrix{<:Number}, nu::Real)::Float64
    C = _spd_cholesky(x)
    return -2.0 * Float64(nu) * sum(log, diag(C.U))
end

"""
    cone_legendre_dual(x, nu)

Legendre dual map `y(x) = -∇Ψ_ν(x) = ν x⁻¹` mapping the primal symmetric cone `Ω`
onto the dual cone `Ω*`.
"""
function cone_legendre_dual(x::Real, nu::Real)::Float64
    x > 0 || throw(DomainError(x, "Scalar cone element must be > 0"))
    return Float64(nu) / Float64(x)
end

function cone_legendre_dual(x::AbstractVector{<:Real}, nu::Real)::Vector{Float64}
    all(>(0), x) || throw(DomainError("Vector cone element must have strictly positive entries"))
    return Float64(nu) ./ Float64.(x)
end

function cone_legendre_dual(x::AbstractMatrix{<:Number}, nu::Real)
    n = size(x, 1)
    C = _spd_cholesky(x)
    T_el = eltype(x) <: Complex ? ComplexF64 : Float64
    return Float64(nu) .* (C \ Matrix{T_el}(I, n, n))
end

"""
    cone_dual_potential(y, nu) -> Float64

Legendre–Fenchel dual potential `S_ν(y) = inf_{x ∈ Ω} (⟨x, y⟩ + Ψ_ν(x)) = ν log det(y) + n ν (1 - log ν)`.
"""
function cone_dual_potential(y::Real, nu::Real)::Float64
    y > 0 && nu > 0 || throw(DomainError((y, nu), "y and nu must be > 0"))
    nuf = Float64(nu)
    return nuf * log(Float64(y)) + nuf * (1.0 - log(nuf))
end

function cone_dual_potential(y::AbstractVector{<:Real}, nu::Real)::Float64
    all(>(0), y) && nu > 0 || throw(DomainError("y entries and nu must be > 0"))
    nuf = Float64(nu)
    n = length(y)
    return nuf * sum(v -> log(Float64(v)), y) + n * nuf * (1.0 - log(nuf))
end

function cone_dual_potential(y::AbstractMatrix{<:Number}, nu::Real)::Float64
    nu > 0 || throw(DomainError(nu, "nu must be > 0"))
    n = size(y, 1)
    C = _spd_cholesky(y)
    nuf = Float64(nu)
    return 2.0 * nuf * sum(log, diag(C.U)) + n * nuf * (1.0 - log(nuf))
end

"""
    cone_hessian_metric(x, dx1, dx2, nu) -> Float64

Riemannian Hessian metric `g_x(dx₁, dx₂) = ∇²Ψ_ν(x)[dx₁, dx₂] = ν Tr(x⁻¹ dx₁ x⁻¹ dx₂)`.
"""
function cone_hessian_metric(x::Real, dx1::Real, dx2::Real, nu::Real)::Float64
    x > 0 || throw(DomainError(x, "x must be > 0"))
    return Float64(nu) * Float64(dx1) * Float64(dx2) / (Float64(x)^2)
end

function cone_hessian_metric(
    x::AbstractVector{<:Real},
    dx1::AbstractVector{<:Real},
    dx2::AbstractVector{<:Real},
    nu::Real,
)::Float64
    length(x) == length(dx1) == length(dx2) || throw(DimensionMismatch("Vector lengths must match"))
    all(>(0), x) || throw(DomainError("x must have strictly positive entries"))
    return Float64(nu) * sum(i -> Float64(dx1[i]) * Float64(dx2[i]) / (Float64(x[i])^2), eachindex(x))
end

function cone_hessian_metric(
    x::AbstractMatrix{<:Number},
    dx1::AbstractMatrix{<:Number},
    dx2::AbstractMatrix{<:Number},
    nu::Real,
)::Float64
    n = size(x, 1)
    size(x) == (n, n) && size(dx1) == (n, n) && size(dx2) == (n, n) ||
        throw(DimensionMismatch("x, dx1, dx2 must be square matrices of equal size"))
    C = _spd_cholesky(x)
    T_el = (eltype(x) <: Complex || eltype(dx1) <: Complex || eltype(dx2) <: Complex) ? ComplexF64 : Float64
    a1 = C \ Matrix{T_el}(dx1)
    a2 = C \ Matrix{T_el}(dx2)
    return Float64(nu) * Float64(real(tr(a1 * a2)))
end

"""
    matrix_log_quadrature(A::AbstractMatrix{<:Number}; gl_order::Int=16, max_sqrt::Int=12)

Decomposition-free matrix logarithm of a symmetric/Hermitian positive-definite matrix `A`
via coupled Newton–Schulz square-root reduction `R_k = A^{1/2^k}` and Gauss–Legendre
resolvent quadrature `log(A) = 2^k ∫₀¹ (R_k - I)((1 - s) I + s R_k)⁻¹ ds`.
"""
function matrix_log_quadrature(A::AbstractMatrix{<:Number}; gl_order::Int=16, max_sqrt::Int=12)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("matrix_log_quadrature requires square matrix"))
    is_c = eltype(A) <: Complex
    T_el = is_c ? ComplexF64 : Float64
    n == 0 && return zeros(T_el, 0, 0)
    _spd_cholesky(A)
    In = Matrix{T_el}(I, n, n)
    Rk = is_c ? _herm(A) : _herm(Float64.(A))
    k = 0
    while k < max_sqrt && norm(Rk .- In) > 0.35
        Rk = _coupled_ns_sqrt_herm(Rk; maxiter=60, tol=1e-14).sqrt
        k += 1
    end
    RmI = Rk .- In
    nodes, weights = _gauss_legendre_unit_ef(gl_order)
    acc = zeros(T_el, n, n)
    for i in eachindex(nodes)
        s = nodes[i]
        w = weights[i]
        Ms = is_c ? _herm((1.0 - s) .* In .+ s .* Rk) : _herm((1.0 - s) .* In .+ s .* Rk)
        C_ms = cholesky(Hermitian(Ms))
        acc .+= w .* (C_ms \ RmI)
    end
    res = ldexp(1.0, k) .* acc
    return is_c ? _herm(res) : _herm(res)
end

"""
    bregman_logdet_divergence(x, x0, nu) -> Float64

Nonnegative Bregman / Fenchel–Young divergence generated by `Ψ_ν(x) = -ν log det(x)`:
`D_{Ψ_ν}(x ‖ x₀) = ν [Tr(x x₀⁻¹) - n - log det(x x₀⁻¹)] ≥ 0`.
"""
function bregman_logdet_divergence(x::Real, x0::Real, nu::Real)::Float64
    x > 0 && x0 > 0 || throw(DomainError((x, x0), "x and x0 must be > 0"))
    r = Float64(x) / Float64(x0)
    return Float64(nu) * (r - 1.0 - log(r))
end

function bregman_logdet_divergence(x::AbstractVector{<:Real}, x0::AbstractVector{<:Real}, nu::Real)::Float64
    length(x) == length(x0) || throw(DimensionMismatch("Vector lengths must match"))
    all(>(0), x) && all(>(0), x0) || throw(DomainError("Vectors must have strictly positive entries"))
    return Float64(nu) * sum(i -> (r = Float64(x[i]) / Float64(x0[i]); r - 1.0 - log(r)), eachindex(x))
end

function bregman_logdet_divergence(x::AbstractMatrix{<:Number}, x0::AbstractMatrix{<:Number}, nu::Real)::Float64
    n = size(x, 1)
    size(x) == (n, n) && size(x0) == (n, n) ||
        throw(DimensionMismatch("x and x0 must be square matrices of equal size"))
    Cx = _spd_cholesky(x)
    Cx0 = _spd_cholesky(x0)
    T_el = (eltype(x) <: Complex || eltype(x0) <: Complex) ? ComplexF64 : Float64
    tr_term = Float64(real(tr(Cx0 \ Matrix{T_el}(x))))
    logdet_diff = 2.0 * (sum(log, diag(Cx.U)) - sum(log, diag(Cx0.U)))
    return Float64(nu) * (tr_term - Float64(n) - logdet_diff)
end

"""
    dual_riccati_rhs(y, x0, nu, gamma)

Dual Riccati vector field `dy/dt = γ (y - ν⁻¹ y x₀ y)` corresponding under Legendre
duality `y = ν x⁻¹` to the linear primal flow `dx/dt = γ (x₀ - x)`.
"""
function dual_riccati_rhs(y::Real, x0::Real, nu::Real, gamma::Real)::Float64
    return Float64(gamma) * (Float64(y) - (Float64(y) * Float64(x0) * Float64(y)) / Float64(nu))
end

function dual_riccati_rhs(y::AbstractVector{<:Real}, x0::AbstractVector{<:Real}, nu::Real, gamma::Real)
    length(y) == length(x0) || throw(DimensionMismatch("Vector lengths must match"))
    return Float64(gamma) .* (y .- (y .* x0 .* y) ./ Float64(nu))
end

function dual_riccati_rhs(y::AbstractMatrix{<:Number}, x0::AbstractMatrix{<:Number}, nu::Real, gamma::Real)
    n = size(y, 1)
    size(y) == (n, n) && size(x0) == (n, n) ||
        throw(DimensionMismatch("y and x0 must be square matrices of equal size"))
    return Float64(gamma) .* (y .- (y * x0 * y) ./ Float64(nu))
end

"""
    primal_mirror_descent_step(x, x0, gamma, dt)

Explicit primal mirror-descent convex step `x_next = (1 - γ dt) x + (γ dt) x₀`.
Validates `0 ≤ γ dt ≤ 1` and strict interiority of `x, x₀` so `x_next` stays
strictly inside the symmetric cone.
"""
function primal_mirror_descent_step(x, x0, gamma::Real, dt::Real)
    eta = Float64(gamma) * Float64(dt)
    0.0 <= eta <= 1.0 ||
        throw(DomainError(eta, "Step product gamma * dt must lie in [0, 1] for strict cone interiority, got $eta"))
    if x isa AbstractMatrix
        _spd_cholesky(x)
        _spd_cholesky(x0)
    elseif x isa AbstractVector
        all(>(0), x) && all(>(0), x0) || throw(DomainError("Vectors must lie in positive orthant"))
    else
        x > 0 && x0 > 0 || throw(DomainError("Scalars must be > 0"))
    end
    return (1.0 - eta) .* x .+ eta .* x0
end

"""
    primal_mirror_descent_flow(x_init, x0, gamma, t)

Exact closed-form primal mirror-descent trajectory `x(t) = x₀ + exp(-γ t)(x_init - x₀)`,
preserving strict cone interiority for all `γ t ≥ 0`.
"""
function primal_mirror_descent_flow(x_init, x0, gamma::Real, t::Real)
    gt = Float64(gamma) * Float64(t)
    gt >= 0.0 || throw(DomainError(gt, "Requires gamma * t >= 0 to stay in convex hull of x_init and x0"))
    if x_init isa AbstractMatrix
        _spd_cholesky(x_init)
        _spd_cholesky(x0)
    elseif x_init isa AbstractVector
        all(>(0), x_init) && all(>(0), x0) || throw(DomainError("Vectors must lie in positive orthant"))
    else
        x_init > 0 && x0 > 0 || throw(DomainError("Scalars must be > 0"))
    end
    w = exp(-gt)
    return (1.0 - w) .* x0 .+ w .* x_init
end

# ============================================================================
# Archetype 3: Self-Concordant Barriers, Dikin Ellipsoids, & Hilbert–Birkhoff Contractions
# ============================================================================

"""
    logdet_barrier(X) -> Float64

Self-concordant log-det barrier `F(X) = -log det(X)` on `Sym⁺(n)` / `Herm⁺(n)`
(or `-∑ log(x_i)` on `ℝ₊ⁿ`).
"""
logdet_barrier(X::AbstractMatrix{<:Number})::Float64 = cone_logdet_potential(X, 1.0)
logdet_barrier(x::AbstractVector{<:Real})::Float64 = cone_logdet_potential(x, 1.0)

"""
    logdet_grad(X)

Gradient `∇F(X) = -X⁻¹` of the log-det barrier (or `-1 ./ x` on `ℝ₊ⁿ`).
"""
logdet_grad(X::AbstractMatrix{<:Number}) = -cone_legendre_dual(X, 1.0)
logdet_grad(x::AbstractVector{<:Real}) = -cone_legendre_dual(x, 1.0)

"""
    logdet_hessian_apply(X, H)

Apply the Hessian `∇²F(X)[H] = X⁻¹ H X⁻¹` at `X ≻ 0` (or `H ./ x.^2` on `ℝ₊ⁿ`).
"""
function logdet_hessian_apply(X::AbstractMatrix{<:Number}, H::AbstractMatrix{<:Number})
    n = size(X, 1)
    size(X) == (n, n) && size(H) == (n, n) ||
        throw(DimensionMismatch("X and H must be square matrices of equal size"))
    C = _spd_cholesky(X)
    is_c = eltype(X) <: Complex || eltype(H) <: Complex
    T_el = is_c ? ComplexF64 : Float64
    Xinv = C \ Matrix{T_el}(I, n, n)
    res = Xinv * Matrix{T_el}(H) * Xinv
    return res
end

function logdet_hessian_apply(x::AbstractVector{<:Real}, h::AbstractVector{<:Real})
    length(x) == length(h) || throw(DimensionMismatch("Vector lengths must match"))
    all(>(0), x) || throw(DomainError("x must have strictly positive entries"))
    return Float64.(h) ./ (Float64.(x) .^ 2)
end

"""
    newton_decrement(X, g) -> Float64

Barrier local Newton decrement `λ(X, g) = ‖(∇²F(X))⁻¹ g‖_X = √⟨g, X g X⟩`.
"""
function newton_decrement(X::AbstractMatrix{<:Number}, g::AbstractMatrix{<:Number})::Float64
    n = size(X, 1)
    size(X) == (n, n) && size(g) == (n, n) ||
        throw(DimensionMismatch("X and g must be square matrices of equal size"))
    C = _spd_cholesky(X)
    is_c = eltype(X) <: Complex || eltype(g) <: Complex
    T_el = is_c ? ComplexF64 : Float64
    gm = is_c ? _herm(g) : _herm(Float64.(g))
    # X = C.U' * C.U => tr(X g X g) = || C.U * g * C.U' ||_F^2 >= 0
    M = C.U * Matrix{T_el}(gm) * C.U'
    return Float64(norm(M))
end

function newton_decrement(x::AbstractVector{<:Real}, g::AbstractVector{<:Real})::Float64
    length(x) == length(g) || throw(DimensionMismatch("Vector lengths must match"))
    all(>(0), x) || throw(DomainError("x must have strictly positive entries"))
    return Float64(norm(Float64.(x) .* Float64.(g)))
end

"""
    damped_newton_barrier_step(X::AbstractMatrix, c::AbstractMatrix; mu::Real=1.0)

Damped Newton step for `min_{X ≻ 0} ⟨c, X⟩ - μ log det(X)` using the Nesterov–Nemirovskii
damped step `α = 1 / (1 + λ)` where `λ` is the barrier Newton decrement, guaranteeing
`X_next ≻ 0` via Dikin ellipsoid containment.
"""
function damped_newton_barrier_step(X::AbstractMatrix{<:Number}, c::AbstractMatrix{<:Number}; mu::Real=1.0)
    n = size(X, 1)
    size(X) == (n, n) && size(c) == (n, n) ||
        throw(DimensionMismatch("X and c must be square matrices of equal size"))
    muf = Float64(mu)
    muf > 0.0 || throw(DomainError(muf, "Barrier parameter mu must be > 0"))
    C = _spd_cholesky(X)
    is_c = eltype(X) <: Complex || eltype(c) <: Complex
    T_el = is_c ? ComplexF64 : Float64
    Xm = is_c ? _herm(X) : _herm(Float64.(X))
    cm = is_c ? _herm(c) : _herm(Float64.(c))
    Xinv = C \ Matrix{T_el}(I, n, n)
    # g = c - mu X^{-1}; Newton direction dX = X - (1/mu) X c X
    dX = Xm .- (1.0 / muf) .* (Xm * cm * Xm)
    dX = is_c ? _herm(dX) : _herm(dX)
    # Local norm in the barrier metric F(X) = -log det(X): ||X^{-1/2} dX X^{-1/2}||_F
    # Using X = C.U' * C.U, compute || C.L^{-1} dX C.L^{-T} ||_F = || I - (1/mu) C.U c C.U' ||_F
    S_c = C.U * cm * C.U'
    In = Matrix{T_el}(I, n, n)
    lam = Float64(norm(In .- (1.0 / muf) .* S_c))
    alpha = 1.0 / (1.0 + lam)
    step = alpha .* dX
    X_next = is_c ? _herm(Xm .+ step) : _herm(Xm .+ step)
    return (X_next=X_next, step=step, direction=dX, lambda=lam, alpha=alpha, grad=(cm .- muf .* Xinv))
end

"""
    path_following_ipm(c::AbstractMatrix, X0::AbstractMatrix; mu0=1.0, mu_min=1e-8, tau=0.6, inner_tol=1e-10, max_outer=40, max_inner=25)

Short/long-step interior-point central-path solver for `min_{X ≻ 0} ⟨c, X⟩`
with log-det self-concordant barrier `-μ log det(X)` and damped Newton updates.
"""
function path_following_ipm(
    c::AbstractMatrix{<:Number},
    X0::AbstractMatrix{<:Number};
    mu0::Real=1.0,
    mu_min::Real=1e-8,
    tau::Real=0.6,
    inner_tol::Real=1e-10,
    max_outer::Int=40,
    max_inner::Int=25,
)
    n = size(X0, 1)
    size(X0) == (n, n) && size(c) == (n, n) ||
        throw(DimensionMismatch("c and X0 must be square matrices of equal size"))
    _spd_cholesky(X0)
    mu = Float64(mu0)
    mu_tgt = Float64(mu_min)
    tau_f = Float64(tau)
    0.0 < tau_f < 1.0 || throw(ArgumentError("tau must be in (0, 1), got $tau_f"))
    mu > 0.0 && mu_tgt > 0.0 || throw(ArgumentError("mu0 and mu_min must be positive"))

    X = eltype(X0) <: Complex || eltype(c) <: Complex ? _herm(ComplexF64.(X0)) : _herm(Float64.(X0))
    lam = Inf
    total_inner = 0
    outer = 0

    while outer < max_outer
        outer += 1
        tol_here = mu <= mu_tgt ? Float64(inner_tol) : min(0.25, Float64(inner_tol) * 100.0 + 0.05)
        for _ in 1:max_inner
            total_inner += 1
            res = damped_newton_barrier_step(X, c; mu=mu)
            X = res.X_next
            lam = res.lambda
            lam <= tol_here && break
        end
        mu <= mu_tgt && break
        mu = max(mu_tgt, mu * tau_f)
    end
    # Final polish at mu_tgt
    for _ in 1:max_inner
        lam <= Float64(inner_tol) && break
        total_inner += 1
        res = damped_newton_barrier_step(X, c; mu=mu)
        X = res.X_next
        lam = res.lambda
    end
    return (
        X = X,
        mu = mu,
        obj = Float64(real(tr(c * X))),
        lambda = lam,
        outer_iters = outer,
        total_inner_iters = total_inner,
        converged = (lam <= Float64(inner_tol)),
    )
end

"""
    randomized_dikin_walk(x0, A, b, n_steps; r=0.5, rng=Random.default_rng())

Metropolis–Hastings Dikin walk over the interior of the polytope `{x : A x < b}`
using the log-barrier Hessian `H(x) = Aᵀ diag(1 / (b - A x)²) A` factored via
`cholesky(Hermitian(H))`, with strict `A x' < b` feasibility rejection.
Returns `(samples=samples, final=x, accepted=accepted, acceptance_rate=...)`.
"""
function randomized_dikin_walk(
    x0::AbstractVector{<:Real},
    A::AbstractMatrix{<:Real},
    b::AbstractVector{<:Real},
    n_steps::Int;
    r::Real=0.5,
    rng::AbstractRNG=Random.default_rng(),
)
    m, n = size(A)
    length(x0) == n && length(b) == m ||
        throw(DimensionMismatch("Dimensions must satisfy size(A) == (length(b), length(x0))"))
    n_steps >= 0 || throw(ArgumentError("n_steps must be >= 0, got $n_steps"))
    rf = Float64(r)
    rf > 0.0 || throw(ArgumentError("Dikin radius r must be > 0, got $rf"))

    Af = Matrix{Float64}(A)
    bf = Vector{Float64}(b)
    x = Vector{Float64}(x0)
    s = bf .- Af * x
    all(>(0.0), s) || throw(ArgumentError("Initial point x0 must strictly satisfy A*x0 < b"))

    @inline function _barrier_chol(slack::Vector{Float64})
        w = 1.0 ./ (slack .^ 2)
        H = transpose(Af) * (w .* Af)
        H = _herm(H)
        C = cholesky(Hermitian(H))
        return H, C, sum(log, diag(C.U))
    end

    H, C, logdet_half = _barrier_chol(s)
    samples = Matrix{Float64}(undef, n, n_steps)
    accepted = 0
    scale = rf / sqrt(Float64(n))
    quad_coeff = Float64(n) / (2.0 * rf * rf)

    for k in 1:n_steps
        z = randn(rng, n)
        step = scale .* (C.U \ z)
        x_prop = x .+ step
        s_prop = bf .- Af * x_prop
        if all(>(0.0), s_prop)
            H_prop, C_prop, logdet_half_prop = _barrier_chol(s_prop)
            q_fwd = 0.5 * dot(z, z)
            q_bwd = quad_coeff * dot(step, H_prop * step)
            log_alpha = (logdet_half_prop - logdet_half) - (q_bwd - q_fwd)
            if log_alpha >= 0.0 || rand(rng) < exp(log_alpha)
                x = x_prop
                s = s_prop
                H = H_prop
                C = C_prop
                logdet_half = logdet_half_prop
                accepted += 1
            end
        end
        samples[:, k] .= x
    end

    return (
        samples = samples,
        final = x,
        accepted = accepted,
        acceptance_rate = accepted / max(1, n_steps),
    )
end

"""
    hilbert_projective_distance(x, y) -> Float64

Hilbert projective metric `d_H(x, y) = log(M(x/y) / m(x/y))` on `ℝ₊ⁿ` or `Sym⁺(n)`.
For SPD matrices, `M(X/Y)` and `m(X/Y)` are computed decomposition-free via Cholesky
congruence `Z = L_Y⁻¹ X L_Y⁻ᵀ`, normalized matrix squaring for `λ_max(Z)`, and
`λ_min(Z) = 1 / λ_max(Z⁻¹)`.
"""
function hilbert_projective_distance(x::AbstractVector{<:Real}, y::AbstractVector{<:Real})::Float64
    length(x) == length(y) || throw(DimensionMismatch("Vector lengths must match"))
    isempty(x) && return 0.0
    all(>(0), x) && all(>(0), y) || throw(DomainError("Vectors must lie in strictly positive orthant"))
    ratios = Float64.(x) ./ Float64.(y)
    return log(maximum(ratios) / minimum(ratios))
end

function hilbert_projective_distance(X::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real})::Float64
    n = size(X, 1)
    size(X) == (n, n) && size(Y) == (n, n) ||
        throw(DimensionMismatch("X and Y must be square matrices of equal size"))
    n == 0 && return 0.0
    _spd_cholesky(X)
    CY = _spd_cholesky(Y)
    Xm = _herm(Float64.(X))
    # Z = L^{-1} X L^{-T} has identical eigenvalues to Y^{-1/2} X Y^{-1/2}
    L = CY.L
    Z = _herm(transpose(L \ (L \ Xm)'))
    M_gauge = _spd_lambda_max(Z)
    CZ = _spd_cholesky(Z)
    Zinv = _herm(CZ \ Matrix{Float64}(I, n, n))
    inv_m_gauge = _spd_lambda_max(Zinv)
    m_gauge = 1.0 / inv_m_gauge
    return max(0.0, log(M_gauge / m_gauge))
end

"""
    birkhoff_contraction_bound(L, x, y; diameter=nothing)

Compute the Birkhoff projective contraction check `d_H(L(x), L(y)) ≤ tanh(Δ(L)/4) d_H(x, y)`
for a strictly positive matrix `L` acting on `ℝ₊ⁿ` or a positive cone endomorphism `L`
(with exact projective diameter `Δ(L)` computed from columns when `L` is a matrix, or from
rank-1 rays / user-supplied `diameter` when `L` is callable).
"""
function birkhoff_contraction_bound(
    L::AbstractMatrix{<:Real},
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    diameter::Union{Nothing,Real}=nothing,
)
    m, n = size(L)
    length(x) == n && length(y) == n || throw(DimensionMismatch("Vector lengths must match columns of L"))
    all(>(0), L) || throw(DomainError("Matrix L must have strictly positive entries for finite diameter"))
    Lf = Matrix{Float64}(L)
    Delta = if diameter === nothing
        dmax = 0.0
        for j1 in 1:n, j2 in (j1 + 1):n
            dmax = max(dmax, hilbert_projective_distance(view(Lf, :, j1), view(Lf, :, j2)))
        end
        dmax
    else
        Float64(diameter)
    end
    d_before = hilbert_projective_distance(x, y)
    Lx = Lf * Float64.(x)
    Ly = Lf * Float64.(y)
    d_after = hilbert_projective_distance(Lx, Ly)
    kappa = tanh(Delta / 4.0)
    bound = kappa * d_before
    return (
        d_before = d_before,
        d_after = d_after,
        diameter = Delta,
        kappa = kappa,
        bound = bound,
        satisfied = (d_after <= bound + 1e-12 * max(1.0, d_before)),
    )
end

function birkhoff_contraction_bound(
    L::Function,
    x,
    y;
    diameter::Union{Nothing,Real}=nothing,
)
    d_before = hilbert_projective_distance(x, y)
    Lx = L(x)
    Ly = L(y)
    d_after = hilbert_projective_distance(Lx, Ly)
    Delta = if diameter !== nothing
        Float64(diameter)
    elseif x isa AbstractVector
        n = length(x)
        dmax = 0.0
        for i in 1:n, j in (i + 1):n
            ei = zeros(Float64, n); ei[i] = 1.0
            ej = zeros(Float64, n); ej[j] = 1.0
            dmax = max(dmax, hilbert_projective_distance(L(ei), L(ej)))
        end
        dmax
    elseif x isa AbstractMatrix
        n = size(x, 1)
        dmax = 0.0
        In_eps = 1e-12 .* Matrix{Float64}(I, n, n)
        rays = Matrix{Float64}[]
        for i in 1:n
            Ei = copy(In_eps); Ei[i, i] += 1.0
            push!(rays, L(Ei))
        end
        for i in 1:n, j in (i + 1):n
            for sgn in (1.0, -1.0)
                v = zeros(Float64, n)
                v[i] = inv(sqrt(2.0))
                v[j] = sgn * inv(sqrt(2.0))
                push!(rays, L(In_eps .+ v * transpose(v)))
            end
        end
        for a in eachindex(rays), b in (a + 1):length(rays)
            dmax = max(dmax, hilbert_projective_distance(rays[a], rays[b]))
        end
        dmax
    else
        error("Unsupported state type for callable birkhoff_contraction_bound")
    end
    kappa = tanh(Delta / 4.0)
    bound = kappa * d_before
    return (
        d_before = d_before,
        d_after = d_after,
        diameter = Delta,
        kappa = kappa,
        bound = bound,
        satisfied = (d_after <= bound + 1e-12 * max(1.0, d_before)),
    )
end

"""
    binary_prefix_partition(lengths, beta)

Evaluate the canonical partition function `Z(β) = ∑_i exp(-β ℓ_i)`, Gibbs distribution
`p_i = exp(-β ℓ_i) / Z(β)`, Shannon entropy `H(p) = -∑ p_i log p_i`, expected length
`⟨ℓ⟩ = ∑ p_i ℓ_i`, and binary Kraft sum `∑ 2^{-ℓ_i} = Z(log 2)`.
"""
function binary_prefix_partition(lengths::AbstractVector{<:Real}, beta::Real)
    isempty(lengths) && throw(ArgumentError("lengths must be non-empty"))
    lf = Float64.(lengths)
    bf = Float64(beta)
    exps = exp.(-bf .* lf)
    Z = sum(exps)
    probs = exps ./ Z
    entropy = -sum(p -> p > 0.0 ? p * log(p) : 0.0, probs)
    mean_len = dot(probs, lf)
    kraft_sum = sum(l -> 2.0^(-l), lf)
    return (
        Z = Z,
        probs = probs,
        entropy = entropy,
        mean_length = mean_len,
        kraft_sum = kraft_sum,
        log2_Z = log2(Z),
    )
end

# ============================================================================
# Archetype 4: Singular Symmetric Response, Index-2 Drazin Splitting, & Symplectic Jordan Chains
# NOTE: `schur`, `ordschur`, `sylvester` are permitted ONLY in this Archetype 4 section.
# ============================================================================

"""
    singular_symmetric_response(S::AbstractMatrix, b::AbstractVector; tol::Real=1e-12)

Solve the singular symmetric linear response system `S x = b` (`S = Sᵀ`) via orthogonal
Schur range/kernel splitting, checking compatibility `b ⊥ ker(S)` and returning
the unique range-projected solution, paired response `bᵀ x`, and residual certificates.
"""
function singular_symmetric_response(S::AbstractMatrix{<:Real}, b::AbstractVector{<:Real}; tol::Real=1e-12)
    n = size(S, 1)
    size(S, 2) == n && length(b) == n ||
        throw(DimensionMismatch("S must be n×n and b must have length n"))
    Sm = _herm(Float64.(S))
    bv = Vector{Float64}(b)
    n == 0 && return (
        x = Float64[],
        compatible = true,
        ker_component = 0.0,
        residual = 0.0,
        projected_residual = 0.0,
        response = 0.0,
        rank = 0,
        nullity = 0,
    )
    F = schur(Sm)
    d = diag(F.T)
    scale = max(1.0, Float64(opnorm(Sm, Inf)))
    thresh = Float64(tol) * scale
    range_idx = findall(v -> abs(v) > thresh, d)
    ker_idx = findall(v -> abs(v) <= thresh, d)

    Z_r = F.Z[:, range_idx]
    Z_k = F.Z[:, ker_idx]
    b_r = transpose(Z_r) * bv
    b_k = transpose(Z_k) * bv
    x = isempty(range_idx) ? zeros(Float64, n) : Z_r * (b_r ./ d[range_idx])
    b_proj = Z_r * b_r
    ker_norm = norm(b_k)
    return (
        x = x,
        compatible = (ker_norm <= Float64(tol) * max(1.0, norm(bv))),
        ker_component = ker_norm,
        residual = norm(Sm * x - bv),
        projected_residual = norm(Sm * x - b_proj),
        response = dot(bv, x),
        rank = length(range_idx),
        nullity = length(ker_idx),
    )
end

"""
    drazin_index2_schur_sylvester(L::AbstractMatrix; tol::Real=1e-6)

Compute the ordered Schur + Sylvester core–radical Drazin decomposition of `L`:
`P_core = L L^D`, `Q_rad = I - P_core`, `L_core = L P_core`, `N_rad = L Q_rad`,
solving `T₁₁ X - X T₂₂ = T₁₂` via `sylvester(T₁₁, -T₂₂, -T₁₂)`.
"""
function drazin_index2_schur_sylvester(L::AbstractMatrix{T}; tol::Real=1e-6) where {T<:Number}
    n = size(L, 1)
    size(L, 2) == n || throw(DimensionMismatch("L must be square, got $(size(L))"))
    F_T = promote_type(Float64, float(T))
    Lm = Matrix{F_T}(L)
    Z0 = zeros(F_T, n, n)
    Id = Matrix{F_T}(I, n, n)
    if n == 0
        return (L=Lm, L_D=Z0, P_core=Z0, Q_rad=Id, L_core=Z0, N_rad=Lm, core_dim=0, rad_dim=0)
    end

    F = schur(Matrix{ComplexF64}(Lm))
    thresh = Float64(tol) * max(1.0, Float64(opnorm(Lm, Inf)))
    select = abs.(F.values) .> thresh
    ordschur!(F, select)
    r = count(select)
    Z = F.Z
    S = F.T

    if r == 0
        return (L=Lm, L_D=Z0, P_core=Z0, Q_rad=Id, L_core=Z0, N_rad=Lm, core_dim=0, rad_dim=n)
    elseif r == n
        L_D = Lm \ Id
        return (L=Lm, L_D=L_D, P_core=Id, Q_rad=Z0, L_core=Lm, N_rad=Z0, core_dim=n, rad_dim=0)
    end

    T11 = S[1:r, 1:r]
    T12 = S[1:r, (r + 1):n]
    T22 = S[(r + 1):n, (r + 1):n]
    X = sylvester(T11, -T22, -T12)
    T11_inv = T11 \ Matrix{ComplexF64}(I, r, r)

    P_schur = zeros(ComplexF64, n, n)
    P_schur[1:r, 1:r] .= Matrix{ComplexF64}(I, r, r)
    P_schur[1:r, (r + 1):n] .= X

    LD_schur = zeros(ComplexF64, n, n)
    LD_schur[1:r, 1:r] .= T11_inv
    LD_schur[1:r, (r + 1):n] .= T11_inv * X

    P_core_c = Z * P_schur * Z'
    L_D_c = Z * LD_schur * Z'
    cast = F_T <: Real ? (M -> Matrix{F_T}(real.(M))) : (M -> Matrix{F_T}(M))
    P_core = cast(P_core_c)
    L_D = cast(L_D_c)
    Q_rad = Id - P_core
    L_core = Lm * P_core
    N_rad = Lm * Q_rad

    return (
        L = Lm,
        L_D = L_D,
        P_core = P_core,
        Q_rad = Q_rad,
        L_core = L_core,
        N_rad = N_rad,
        core_dim = r,
        rad_dim = n - r,
    )
end

"""
    symplectic_drazin_certificates(L::AbstractMatrix, J::AbstractMatrix; tol::Real=1e-10)

Compute the Schur–Sylvester Drazin split of `L` and certify all index-2 symplectic
invariants with respect to skew-symmetric `J` (`Jᵀ = -J`, `J² = -I`):
Drazin commutation, reflexivity, index-2 power law, projector idempotence/commutation,
`N_rad² = 0`, symplectic orthogonality `P_coreᵀ J Q_rad = 0`, and `J L_D + L_Dᵀ J = 0`.
"""
function symplectic_drazin_certificates(L::AbstractMatrix, J::AbstractMatrix; tol::Real=1e-6)
    split = drazin_index2_schur_sylvester(L; tol=tol)
    Lm, LD, P, Q, N = split.L, split.L_D, split.P_core, split.Q_rad, split.N_rad
    drazin_comm = norm(Lm * LD - LD * Lm)
    drazin_reflexive = norm(LD * Lm * LD - LD)
    drazin_power = norm(Lm * Lm * Lm * LD - Lm * Lm)
    projector_idempotent = norm(P * P - P)
    projector_comm = norm(Lm * P - P * Lm)
    split_reconstruction = norm(Lm - split.L_core - N)
    index2_nilpotent = norm(N * N)
    core_rad_orth = norm(transpose(P) * J * Q)
    L_symplectic = norm(J * Lm + transpose(Lm) * J)
    LD_symplectic = norm(J * LD + transpose(LD) * J)
    core_rad_comm = norm(split.L_core * N) + norm(N * split.L_core)
    scale = max(1.0, norm(Lm), norm(LD))
    max_err = max(
        drazin_comm, drazin_reflexive, drazin_power,
        projector_idempotent, projector_comm, split_reconstruction,
        index2_nilpotent, core_rad_orth, LD_symplectic, core_rad_comm,
    )
    return (
        split = split,
        drazin_comm = drazin_comm,
        drazin_reflexive = drazin_reflexive,
        drazin_power = drazin_power,
        projector_idempotent = projector_idempotent,
        projector_comm = projector_comm,
        split_reconstruction = split_reconstruction,
        index2_nilpotent = index2_nilpotent,
        core_rad_orth = core_rad_orth,
        L_symplectic = L_symplectic,
        LD_symplectic = LD_symplectic,
        core_rad_comm = core_rad_comm,
        all_valid = (max_err <= 1e-8 * scale),
    )
end

"""
    parabolic_symplectic_flow(N::AbstractMatrix, t::Real)

Exact parabolic unipotent symplectic 1-parameter group `Φ(t) = I + t N` for a
square-zero radical `N` (`N² = 0`).
"""
function parabolic_symplectic_flow(N::AbstractMatrix{T}, t::Real) where {T<:Number}
    n = size(N, 1)
    size(N, 2) == n || throw(DimensionMismatch("N must be square, got $(size(N))"))
    F_T = promote_type(Float64, float(T))
    return Matrix{F_T}(I, n, n) .+ F_T(t) .* Matrix{F_T}(N)
end

# ============================================================================
# Archetype 5: Noncommutative Sp_2(A) Cocycle Actions & Metriplectic Double-Bracket Flows
# ============================================================================

"""
    noncomm_sp2_mul(g1, g2)

Group multiplication in two-sided noncommutative `Sp₂(A)` represented as `(a, b, c, d)`
block entries over a `*-ring` `A`.
"""
function noncomm_sp2_mul(g1, g2)
    return (
        a = g1.a * g2.a + g1.b * g2.c,
        b = g1.a * g2.b + g1.b * g2.d,
        c = g1.c * g2.a + g1.d * g2.c,
        d = g1.c * g2.b + g1.d * g2.d,
    )
end

@inline _star_val(x::Number) = conj(x)
@inline _star_val(x::AbstractMatrix) = Matrix(x')

"""
    noncomm_sp2_inv(g)

Exact group inverse in noncommutative `Sp₂(A)`: `(d*, -b*; -c*, a*)`.
"""
function noncomm_sp2_inv(g)
    return (
        a = _star_val(g.d),
        b = -_star_val(g.b),
        c = -_star_val(g.c),
        d = _star_val(g.a),
    )
end

"""
    sp2_automorphy_cocycle(g, Z)

Noncommutative automorphy factor `j(g, Z) = c Z + d` satisfying the 1-cocycle law
`j(g₁ g₂, Z) = j(g₁, g₂ ⋅ Z) j(g₂, Z)`.
"""
function sp2_automorphy_cocycle(g, Z)
    return g.c * Z + g.d
end

"""
    sp2_mobius_action(g, Z)

Noncommutative Möbius action `g ⋅ Z = (a Z + b)(c Z + d)⁻¹`.
"""
function sp2_mobius_action(g, Z)
    num = g.a * Z + g.b
    den = sp2_automorphy_cocycle(g, Z)
    return num / den
end

function _dft_1d_matrix(n::Int, sign::Int)::Matrix{ComplexF64}
    angle = sign * 2.0 * pi / Float64(n)
    W = Matrix{ComplexF64}(undef, n, n)
    @inbounds for j in 0:(n - 1), i in 0:(n - 1)
        W[i + 1, j + 1] = cis(angle * Float64(i * j))
    end
    return W
end

function _apply_separable_dft(arr::AbstractArray{<:Number}, sign::Int)::Array{ComplexF64}
    out = Array{ComplexF64}(arr)
    dims = size(out)
    for d in eachindex(dims)
        n = dims[d]
        n == 0 && return out
        W = _dft_1d_matrix(n, sign)
        perm = collect(1:ndims(out))
        perm[1], perm[d] = perm[d], perm[1]
        tmp = permutedims(out, perm)
        mat = reshape(tmp, n, :)
        res = W * mat
        out = permutedims(reshape(res, size(tmp)), perm)
    end
    return out
end

"""
    finite_abelian_dft(f::AbstractArray{<:Number}) -> Array{ComplexF64}

Exact Discrete Fourier Transform over any finite abelian group `G ≅ ∏_r (ℤ / n_r ℤ)`
represented as an array `f` of arbitrary dimension `d ≥ 1`.
"""
function finite_abelian_dft(f::AbstractArray{<:Number})
    return _apply_separable_dft(f, -1)
end

"""
    finite_abelian_idft(F::AbstractArray{<:Number}) -> Array{ComplexF64}

Exact Inverse Discrete Fourier Transform over any finite abelian group `G ≅ ∏_r (ℤ / n_r ℤ)`,
normalized by `1 / |G|` so `finite_abelian_idft(finite_abelian_dft(f)) == f`.
"""
function finite_abelian_idft(F::AbstractArray{<:Number})
    isempty(F) && return Array{ComplexF64}(F)
    return _apply_separable_dft(F, +1) ./ Float64(length(F))
end

"""
    metriplectic_double_bracket_rhs(R::AbstractMatrix, H::AbstractMatrix, gradS::AbstractMatrix; project_energy::Bool=false)

Metriplectic `(f, S)` double-bracket vector field combining the skew-symmetric
Poisson bracket `{R, H} = -i [H, R]` with the positive-semidefinite metric bracket
`(R, S) = [R, [R, gradS_eff]]`:
`dR/dt = -i [H, R] + [R, [R, gradS_eff]] = [R, i H + [R, gradS_eff]]`.

When `project_energy=true`, `gradS_eff` is projected orthogonal to `H` in the
double-bracket metric `g_R(A, B) = Re Tr(A [R, [R, B]])` so that `Re Tr(H dR/dt) = 0`
(exact Hamiltonian conservation) and `Re Tr(gradS [R, [R, gradS_eff]]) = ‖[R, gradS_eff]‖_F² ≥ 0`.
"""
function _project_gradS_perp(
    R::AbstractMatrix{<:Number},
    H::AbstractMatrix{<:Number},
    gradS::AbstractMatrix{<:Number},
)
    CH = R * H - H * R
    DBH = R * CH - CH * R
    denom = Float64(real(tr(H * DBH)))
    if denom <= 1e-14 * max(1.0, Float64(norm(H))^2 * Float64(norm(R))^2)
        return gradS
    end
    num = Float64(real(tr(gradS * DBH)))
    return gradS .- (num / denom) .* H
end

function metriplectic_double_bracket_rhs(
    R::AbstractMatrix{<:Number},
    H::AbstractMatrix{<:Number},
    gradS::AbstractMatrix{<:Number};
    project_energy::Bool=false,
)
    n = size(R, 1)
    size(R) == (n, n) && size(H) == (n, n) && size(gradS) == (n, n) ||
        throw(DimensionMismatch("R, H, and gradS must be square matrices of equal size"))
    gS_eff = project_energy ? _project_gradS_perp(R, H, gradS) : gradS
    C = R * gS_eff - gS_eff * R
    diss = R * C - C * R
    if iszero(H) && !(eltype(R) <: Complex || eltype(gS_eff) <: Complex)
        return diss
    end
    ham = -im .* (H * R - R * H)
    return ham .+ diss
end

"""
    metriplectic_double_bracket_step(R::AbstractMatrix, H::AbstractMatrix, gradS::AbstractMatrix, dt::Real; project_energy::Bool=false)

Isospectral Cayley step for the metriplectic `(f, S)` double-bracket flow using the
skew-adjoint generator `G = i H + [R, gradS_eff]`, `U = (I - (dt/2) G)(I + (dt/2) G)⁻¹`,
`R_next = U R U†`. Preserves trace, Hermiticity, spectrum, and projector idempotence `R² = R`.
"""
function metriplectic_double_bracket_step(
    R::AbstractMatrix{<:Number},
    H::AbstractMatrix{<:Number},
    gradS::AbstractMatrix{<:Number},
    dt::Real;
    project_energy::Bool=false,
)
    n = size(R, 1)
    size(R) == (n, n) && size(H) == (n, n) && size(gradS) == (n, n) ||
        throw(DimensionMismatch("R, H, and gradS must be square matrices of equal size"))
    dt_f = Float64(dt)
    gS_eff = project_energy ? _project_gradS_perp(R, H, gradS) : gradS
    C = R * gS_eff - gS_eff * R
    if iszero(H) && !(eltype(R) <: Complex || eltype(gS_eff) <: Complex)
        In = Matrix{Float64}(I, n, n)
        G = (0.5 * dt_f) .* Float64.(C)
        U = (In - G) / (In + G)
        return _herm(U * Float64.(R) * transpose(U))
    else
        In = Matrix{ComplexF64}(I, n, n)
        G = (0.5 * dt_f) .* (im .* ComplexF64.(H) .+ ComplexF64.(C))
        U = (In - G) / (In + G)
        return _herm(U * ComplexF64.(R) * U')
    end
end

"""
    metriplectic_double_bracket_evolve(R0::AbstractMatrix, H::AbstractMatrix, gradS_fn; dt::Real=0.02, n_steps::Int=50, project_energy::Bool=true, entropy_fn=nothing)

Integrate the metriplectic `(f, S)` double-bracket flow via structure-preserving Cayley steps,
returning `(R=R, states=states, energies=energies, rhs_norms=rhs_norms, dS_bracket=dS_bracket, entropies=entropies, conserves_H=..., monotone_S=...)`.
"""
function metriplectic_double_bracket_evolve(
    R0::AbstractMatrix{<:Number},
    H::AbstractMatrix{<:Number},
    gradS_fn;
    dt::Real=0.02,
    n_steps::Int=50,
    project_energy::Bool=true,
    entropy_fn::Union{Nothing,Function}=nothing,
)
    n_steps >= 0 || throw(ArgumentError("n_steps must be >= 0, got $n_steps"))
    R = iszero(H) && !(eltype(R0) <: Complex) ? _herm(Float64.(R0)) : _herm(ComplexF64.(R0))
    states = Any[copy(R)]
    energies = Float64[Float64(real(tr(H * R)))]
    entropies = entropy_fn === nothing ? Float64[] : Float64[Float64(entropy_fn(R))]
    rhs_norms = Float64[]
    dS_bracket = Float64[]
    dE_rhs_max = 0.0
    for _ in 1:n_steps
        gS = gradS_fn isa Function ? gradS_fn(R) : gradS_fn
        gS_eff = project_energy ? _project_gradS_perp(R, H, gS) : gS
        rhs = metriplectic_double_bracket_rhs(R, H, gS; project_energy=project_energy)
        push!(rhs_norms, Float64(norm(rhs)))
        dE_rhs_max = max(dE_rhs_max, abs(Float64(real(tr(H * rhs)))))
        C = R * gS_eff - gS_eff * R
        diss = R * C - C * R
        push!(dS_bracket, Float64(real(tr(gS * diss))))
        R = metriplectic_double_bracket_step(R, H, gS, dt; project_energy=project_energy)
        push!(states, copy(R))
        push!(energies, Float64(real(tr(H * R))))
        if entropy_fn !== nothing
            push!(entropies, Float64(entropy_fn(R)))
        end
    end
    energy_drift = maximum(e -> abs(e - energies[1]), energies; init=0.0)
    conserves_H = (dE_rhs_max <= 1e-11 * max(1.0, norm(H))) &&
                  (energy_drift <= 1e-2 * max(1.0, abs(energies[1]), norm(H)))
    monotone_bracket = all(v -> v >= -1e-12, dS_bracket)
    monotone_ent = entropy_fn === nothing ? true : all(v -> v >= -1e-10, diff(entropies))
    return (
        R = R,
        states = states,
        energies = energies,
        rhs_norms = rhs_norms,
        dS_bracket = dS_bracket,
        entropies = entropies,
        dE_rhs_max = dE_rhs_max,
        energy_drift = energy_drift,
        conserves_H = conserves_H,
        monotone_S = (monotone_bracket && monotone_ent),
    )
end

"""
    su11_element(r::Real, eta::Number) -> Matrix{ComplexF64}

Construct the `2×2` complex `su(1, 1)` Lie-algebra generator
`B = [i r  η; conj(η)  -i r]` satisfying `B² = (|η|² - r²) I₂`.
- Elliptic convergence cone: `r² - |η|² > 0` (`B² = -(r² - |η|²) I₂`).
- Nilpotent index-2 boundary: `|η|² == r²` (`B² = 0`, generating a parabolic flow `I + t B`).
"""
function su11_element(r::Real, eta::Number)::Matrix{ComplexF64}
    rf = Float64(r)
    ec = ComplexF64(eta)
    return ComplexF64[im * rf ec; conj(ec) -im * rf]
end

"""
    su11_moment_coordinates(r::Real, eta::Number, rho::Real)

Map an element `(r, η)` in the elliptic `su(1, 1)` convergence cone (`r² - |η|² > 0`)
with scale `ρ` to its coadjoint hyperboloid coordinates:
`J₁ = ρ r / √(r² - |η|²)`, `J₂ = ρ Re(η) / √(r² - |η|²)`, `J₃ = ρ Im(η) / √(r² - |η|²)`,
satisfying `J₁² - J₂² - J₃² = ρ²`.
"""
function su11_moment_coordinates(r::Real, eta::Number, rho::Real)
    rf = Float64(r)
    ec = ComplexF64(eta)
    rhof = Float64(rho)
    delta = rf * rf - abs2(ec)
    delta > 0.0 || throw(DomainError(delta, "Element (r, eta) must lie in elliptic convergence cone r^2 - |eta|^2 > 0"))
    kappa = sqrt(delta)
    J1 = rhof * rf / kappa
    J2 = rhof * real(ec) / kappa
    J3 = rhof * imag(ec) / kappa
    casimir = J1 * J1 - J2 * J2 - J3 * J3
    rho_sq = rhof * rhof
    return (
        J1 = J1,
        J2 = J2,
        J3 = J3,
        casimir = casimir,
        rho_sq = rho_sq,
        residual = abs(casimir - rho_sq),
        in_elliptic_cone = true,
    )
end

"""
    su11_moment_hyperboloid(r::Real, eta::Number, rho::Real)
    su11_moment_hyperboloid(J1::Real, J2::Real, J3::Real, rho::Real)

Verify the `su(1, 1)` coadjoint hyperboloid identity `J₁² - J₂² - J₃² = ρ²` either
from Lie-algebra parameters `(r, η, ρ)` in the elliptic cone `r² - |η|² > 0` or directly
from `(J₁, J₂, J₃, ρ)`.
"""
function su11_moment_hyperboloid(r::Real, eta::Number, rho::Real)
    return su11_moment_coordinates(r, eta, rho)
end

function su11_moment_hyperboloid(J1::Real, J2::Real, J3::Real, rho::Real)
    j1, j2, j3, rhof = Float64(J1), Float64(J2), Float64(J3), Float64(rho)
    casimir = j1 * j1 - j2 * j2 - j3 * j3
    rho_sq = rhof * rhof
    return (
        J1 = j1,
        J2 = j2,
        J3 = j3,
        casimir = casimir,
        rho_sq = rho_sq,
        residual = abs(casimir - rho_sq),
    )
end

# ============================================================================
# Follow-up (Archetypes 2, 4, 5): Lie Two-Cocycle Induced Bilinear Forms
# ============================================================================

"""
    lie_cocycle_induced_form(bracket, f, Q, beta, basis)

Evaluate the shifted Lie two-cocycle `f_Q(x, y) = f(x, y) + Q(bracket(x, y))` and its
induced bilinear form `G[i, j] = f_Q(e_i, [β, e_j])` on `basis`, returning
`(G=G, f_Q=f_Q, ker_res=ker_res, sym_res=sym_res, ker_ad_vanish_res=ker_ad_vanish_res)`.

Mathematical validity note (Barbaresco 2014 & Lie-cocycle coadjoint form):
- When `β ∈ ker(f_Q)`, the skew bilinear form `Θ_β(dH/dQ, β)` vanishes identically
  and `G[i, j] = f_Q(e_i, [β, e_j])` is symmetric and vanishes on `ker(ad_β)`.
- Equations (19)–(23) of Barbaresco (2014) ("Barycenter of Koszul Entropy = Koszul
  Entropy of Barycenter") are FALSE in general (the 1D cone `Ω = (0, ∞)` fails Eq. 19
  by divergence and Eq. 21–22 by Euler–Mascheroni `γ`). Only Jensen's inequality
  `E[Φ*(ξ)] ≤ Φ*(E[ξ])` and the Lie-cocycle Hessian identities Eq. (35)–(40) hold.
"""
function lie_cocycle_induced_form(
    bracket::Function,
    f::Function,
    Q,
    beta::AbstractVector,
    basis::AbstractVector{<:AbstractVector},
)
    d = length(basis)
    d >= 1 || throw(ArgumentError("basis must be non-empty"))
    Q_fn = Q isa Function ? Q : (v -> dot(Q, v))
    f_Q = (x, y) -> f(x, y) + Q_fn(bracket(x, y))

    T_el = promote_type(Float64, float(eltype(beta)), typeof(f_Q(basis[1], basis[1])))
    G = zeros(T_el, d, d)
    ad_cols = Vector{Vector{T_el}}(undef, d)
    B_mat = hcat([Vector{T_el}(e) for e in basis]...)

    for j in 1:d
        ad_ej = Vector{T_el}(bracket(beta, basis[j]))
        ad_cols[j] = B_mat \ ad_ej
        for i in 1:d
            G[i, j] = T_el(f_Q(basis[i], ad_ej))
        end
    end

    ad_mat = hcat(ad_cols...)
    ker_res = norm([f_Q(beta, e) for e in basis])
    sym_res = norm(G - transpose(G))

    K_ad = _qr_kernel_basis(ad_mat; tol=1e-10)
    ker_ad_vanish_res = if size(K_ad, 2) == 0
        0.0
    else
        max(norm(G * K_ad), norm(transpose(G) * K_ad))
    end

    return (
        G = G,
        f_Q = f_Q,
        ker_res = ker_res,
        sym_res = sym_res,
        ker_ad_vanish_res = ker_ad_vanish_res,
    )
end

# ============================================================================
# Archetype 6: Binary Forms on CP^1, Moduli M_{0,N}, & Confluent Gaudin / Bethe Systems
# ============================================================================

function _aberth_ehrlich_roots_desc(sub::AbstractVector{ComplexF64}; tol::Float64=1e-13, maxiter::Int=400)::Vector{ComplexF64}
    roots = ComplexF64[]
    deg = length(sub) - 1
    deg <= 0 && return roots
    max_c = maximum(abs, sub)
    while deg >= 1 && abs(sub[deg + 1]) <= 1e-14 * max_c
        push!(roots, 0.0 + 0.0im)
        deg -= 1
    end
    deg == 0 && return roots
    if deg == 1
        push!(roots, -sub[2] / sub[1])
        return roots
    end
    if deg == 2
        b = sub[2] / sub[1]
        c = sub[3] / sub[1]
        disc = sqrt(b * b - 4.0 * c)
        s = real(conj(b) * disc) >= 0.0 ? -0.5 * (b + disc) : -0.5 * (b - disc)
        push!(roots, s)
        push!(roots, abs(s) > 0.0 ? c / s : (0.0 + 0.0im))
        return roots
    end

    a = ComplexF64.(sub[1:(deg + 1)]) ./ sub[1]
    # Cauchy and Gershgorin companion radius bounds
    r_cauchy = 1.0 + maximum(j -> abs(a[j + 1]), 1:deg)
    r_fujiwara = 2.0 * maximum(j -> abs(a[j + 1])^(1.0 / j), 1:deg)
    R_hi = max(min(r_cauchy, r_fujiwara), 1e-6)
    c_last = abs(a[end])
    R_lo = if c_last > 1e-30
        d_inv = 2.0 * maximum(j -> abs(a[deg + 1 - j] / a[end])^(1.0 / j), 1:deg)
        1.0 / max(1e-12, d_inv)
    else
        0.0
    end
    center = -a[2] / Float64(deg)
    z = Vector{ComplexF64}(undef, deg)
    for k in 1:deg
        rk = (0.35 * R_lo + 0.65 * R_hi) * (0.75 + 0.35 * ((k - 1) / max(1, deg - 1)))
        theta = 2.0 * pi * (k - 1) / deg + 0.17319
        z[k] = center + rk * cis(theta)
    end

    for _ in 1:maxiter
        max_rel = 0.0
        for k in 1:deg
            zk = z[k]
            pval = a[1]
            dpval = 0.0 + 0.0im
            pscale = abs(a[1]) * (abs(zk)^deg)
            for j in 2:(deg + 1)
                dpval = dpval * zk + pval
                pval = pval * zk + a[j]
                pscale += abs(a[j]) * (abs(zk)^(deg + 1 - j))
            end
            abs(pval) <= 1e-15 * max(1.0, pscale) && continue
            s_rep = 0.0 + 0.0im
            for j in 1:deg
                j == k && continue
                diff = zk - z[j]
                if abs(diff) > 1e-30
                    s_rep += 1.0 / diff
                end
            end
            if abs(dpval) <= 1e-30 * max(1.0, pscale)
                dk_den = 1.0 + 0.0im
                for j in 1:deg
                    j == k && continue
                    diff = zk - z[j]
                    dk_den *= (abs(diff) > 1e-30 ? diff : (1e-12 * cis(0.37 * k)))
                end
                step = pval / dk_den
            else
                w = pval / dpval
                den = 1.0 - w * s_rep
                step = abs(den) > 1e-30 ? (w / den) : w
            end
            max_step = 2.0 * max(1.0, abs(zk), R_hi)
            if abs(step) > max_step
                step *= max_step / abs(step)
            end
            z[k] = zk - step
            max_rel = max(max_rel, abs(step) / max(1.0, abs(z[k])))
        end
        max_rel < tol && break
    end
    append!(roots, z)
    return roots
end

"""
    companion_matrix_cp1_roots(coeffs::AbstractVector{<:Number}; tol::Float64=1e-13, lead_tol::Float64=1e-12, maxiter::Int=400) -> Vector{ComplexF64}

Extract all `d` roots on `ℂℙ¹` of the homogeneous binary form with descending
coefficients `coeffs[1] z^d + coeffs[2] z^{d-1} + ... + coeffs[d+1] = 0` using
decomposition-free Aberth–Ehrlich iteration with Cauchy/Gershgorin radius bounds.
Leading near-zero coefficients are trimmed as poles at `Inf` on `ℂℙ¹`.
"""
function companion_matrix_cp1_roots(
    coeffs::AbstractVector{<:Number};
    tol::Float64=1e-13,
    lead_tol::Float64=1e-12,
    maxiter::Int=400,
)::Vector{ComplexF64}
    isempty(coeffs) && throw(ArgumentError("Polynomial coefficient vector cannot be empty"))
    cvec = ComplexF64.(collect(coeffs))
    max_c = maximum(abs, cvec)
    max_c > 0.0 || throw(ArgumentError("Zero polynomial has indeterminate roots on CP^1"))
    lead = findfirst(x -> abs(x) > lead_tol * max_c, cvec)
    lead === nothing && throw(ArgumentError("Zero polynomial has indeterminate roots on CP^1"))
    n_inf = lead - 1
    roots = fill(ComplexF64(Inf, 0.0), n_inf)
    sub = cvec[lead:end]
    if length(sub) > 1
        append!(roots, _aberth_ehrlich_roots_desc(sub; tol=tol, maxiter=maxiter))
    end
    return roots
end

"""
    stereographic_s2_from_c(z::Number) -> Vector{Float64}
    stereographic_s2_from_c(zs::AbstractVector) -> Vector{Vector{Float64}}

Stereographic projection from `ℂℙ¹ = ℂ ∪ {∞}` onto the unit sphere `S² ⊂ ℝ³`:
`z ↦ (2 Re(z), 2 Im(z), |z|² - 1) / (1 + |z|²)`, mapping `Inf` to `(0, 0, 1)`.
"""
function stereographic_s2_from_c(z::Number)::Vector{Float64}
    zc = ComplexF64(z)
    if !isfinite(zc)
        return Float64[0.0, 0.0, 1.0]
    end
    r2 = abs2(zc)
    denom = 1.0 + r2
    return Float64[2.0 * real(zc) / denom, 2.0 * imag(zc) / denom, (r2 - 1.0) / denom]
end

stereographic_s2_from_c(zs::AbstractVector) = [stereographic_s2_from_c(z) for z in zs]

const _SU2_S1 = ComplexF64[0 1; 1 0] / 2
const _SU2_S2 = ComplexF64[0 -im; im 0] / 2
const _SU2_S3 = ComplexF64[1 0; 0 -1] / 2
const _SU2_I2 = Matrix{ComplexF64}(I, 2, 2)

"""
    ibr_tensor_residues()

Construct the 3-site `su(2)` tensor Casimir residues `Ω_{ab} = ∑_{k=1}^3 J_a^{(k)} J_b^{(k)}`
on `(ℂ²)⊗³ = ℂ⁸` and evaluate the Infinitesimal Braid Relations
`[Ω_{ab}, Ω_{ac} + Ω_{bc}] = 0` for distinct `(a, b, c)`.
"""
function ibr_tensor_residues()
    J1 = [kron(_SU2_S1, kron(_SU2_I2, _SU2_I2)), kron(_SU2_I2, kron(_SU2_S1, _SU2_I2)), kron(_SU2_I2, kron(_SU2_I2, _SU2_S1))]
    J2 = [kron(_SU2_S2, kron(_SU2_I2, _SU2_I2)), kron(_SU2_I2, kron(_SU2_S2, _SU2_I2)), kron(_SU2_I2, kron(_SU2_I2, _SU2_S2))]
    J3 = [kron(_SU2_S3, kron(_SU2_I2, _SU2_I2)), kron(_SU2_I2, kron(_SU2_S3, _SU2_I2)), kron(_SU2_I2, kron(_SU2_I2, _SU2_S3))]
    Omega = [J1[a] * J1[b] + J2[a] * J2[b] + J3[a] * J3[b] for a in 1:3, b in 1:3]
    for a in 1:3
        Omega[a, a] = zeros(ComplexF64, 8, 8)
    end
    comm(A, B) = A * B - B * A
    max_res = 0.0
    for a in 1:3, b in 1:3, c in 1:3
        if a != b && b != c && a != c
            max_res = max(max_res, Float64(norm(comm(Omega[a, b], Omega[a, c] + Omega[b, c]))))
        end
    end
    return (generators=(J1=J1, J2=J2, J3=J3), Omega=Omega, ibr_residual=max_res)
end

"""
    gaudin_commuting_family(Omega::AbstractMatrix{<:AbstractMatrix}, z::AbstractVector{<:Number}) -> Vector{Matrix{ComplexF64}}

Construct the commuting rational Gaudin operators `H_a(z) = ∑_{b ≠ a} Ω_{ab} / (z_a - z_b)`.
"""
function gaudin_commuting_family(Omega::AbstractMatrix{<:AbstractMatrix}, z::AbstractVector{<:Number})::Vector{Matrix{ComplexF64}}
    n = length(z)
    size(Omega) == (n, n) || throw(DimensionMismatch("Omega must be an n×n matrix of operators"))
    d = size(Omega[1, 1])
    H = Vector{Matrix{ComplexF64}}(undef, n)
    for a in 1:n
        Ha = zeros(ComplexF64, d)
        for b in 1:n
            b == a && continue
            dz = ComplexF64(z[a]) - ComplexF64(z[b])
            dz != 0 || throw(ArgumentError("Poles z[$a] and z[$b] must be distinct"))
            Ha .+= ComplexF64.(Omega[a, b]) ./ dz
        end
        H[a] = Ha
    end
    return H
end

"""
    confluent_bethe_residual(t::AbstractVector, poles::AbstractVector{<:Real}, weights::AbstractVector{<:Real}, coupling::Real) -> Vector{ComplexF64}

Confluent Bethe ansatz residual vector:
`r_i(t) = 1/g - ∑_a (w_a / 2) / (t_i - p_a) + ∑_{j ≠ i} 1 / (t_i - t_j)`.
"""
function confluent_bethe_residual(
    t::AbstractVector{<:Number},
    poles::AbstractVector{<:Real},
    weights::AbstractVector{<:Real},
    coupling::Real,
)::Vector{ComplexF64}
    length(poles) == length(weights) || throw(DimensionMismatch("poles and weights must have equal length"))
    coupling != 0 || throw(ArgumentError("coupling must be nonzero"))
    M = length(t)
    r = Vector{ComplexF64}(undef, M)
    inv_g = 1.0 / Float64(coupling)
    tc = ComplexF64.(t)
    for i in 1:M
        s = ComplexF64(inv_g)
        for a in eachindex(poles)
            s -= (0.5 * Float64(weights[a])) / (tc[i] - Float64(poles[a]))
        end
        for j in 1:M
            j == i && continue
            s += 1.0 / (tc[i] - tc[j])
        end
        r[i] = s
    end
    return r
end

"""
    confluent_bethe_jacobian(t::AbstractVector, poles::AbstractVector{<:Real}, weights::AbstractVector{<:Real}) -> Matrix{ComplexF64}

Analytical Jacobian `∂r_i / ∂t_j` of the confluent Bethe equations.
"""
function confluent_bethe_jacobian(
    t::AbstractVector{<:Number},
    poles::AbstractVector{<:Real},
    weights::AbstractVector{<:Real},
)::Matrix{ComplexF64}
    length(poles) == length(weights) || throw(DimensionMismatch("poles and weights must have equal length"))
    M = length(t)
    J = zeros(ComplexF64, M, M)
    tc = ComplexF64.(t)
    for i in 1:M
        diag_sum = ComplexF64(0.0)
        for a in eachindex(poles)
            diag_sum += (0.5 * Float64(weights[a])) / (tc[i] - Float64(poles[a]))^2
        end
        for j in 1:M
            j == i && continue
            off = 1.0 / (tc[i] - tc[j])^2
            diag_sum -= off
            J[i, j] = off
        end
        J[i, i] = diag_sum
    end
    return J
end

"""
    confluent_bethe_newton_solve(t0, poles, weights, coupling; tol=1e-12, maxiter=120)

Damped Newton solver with backtracking line search for the confluent Bethe equations.
Returns `(t=t, residual=res, root_sum=2*real(sum(t)), iters=iters, converged=converged)`.
"""
function confluent_bethe_newton_solve(
    t0::AbstractVector{<:Number},
    poles::AbstractVector{<:Real},
    weights::AbstractVector{<:Real},
    coupling::Real;
    tol::Float64=1e-12,
    maxiter::Int=120,
)
    t = ComplexF64.(collect(t0))
    for it in 1:maxiter
        r = confluent_bethe_residual(t, poles, weights, coupling)
        all(isfinite, r) || break
        res = Float64(norm(r))
        if res <= tol
            return (t=t, residual=res, root_sum=2.0 * real(sum(t)), iters=it, converged=true)
        end
        J = confluent_bethe_jacobian(t, poles, weights)
        all(isfinite, J) || break
        F_J = lu(J; check=false)
        issuccess(F_J) || break
        step = -(F_J \ r)
        alpha = 1.0
        accepted = false
        while alpha > 1e-6
            t_try = t .+ alpha .* step
            r_try = confluent_bethe_residual(t_try, poles, weights, coupling)
            if all(isfinite, r_try) && norm(r_try) < res
                t = t_try
                accepted = true
                break
            end
            alpha *= 0.5
        end
        if !accepted
            t = t .+ 0.05 .* step
        end
    end
    r = confluent_bethe_residual(t, poles, weights, coupling)
    res = all(isfinite, r) ? Float64(norm(r)) : Inf
    return (t=t, residual=res, root_sum=2.0 * real(sum(t)), iters=maxiter, converged=(res <= tol))
end

"""
    confluent_bethe_homotopy_solve(poles, weights, target_coupling; n_steps=40, num_roots=div(length(poles), 2), tol=1e-12)

Homotopy continuation solver for the confluent Bethe equations from weak coupling
`g₀ → 0⁺` to `target_coupling`, seeding `num_roots` roots near the lowest poles with
small complex symmetry-breaking detour to traverse branch-point collisions cleanly.
"""
function confluent_bethe_homotopy_solve(
    poles::AbstractVector{<:Real},
    weights::AbstractVector{<:Real},
    target_coupling::Real;
    n_steps::Int=40,
    num_roots::Int=div(length(poles), 2),
    tol::Float64=1e-12,
    t0::Union{Nothing,AbstractVector{<:Number}}=nothing,
)
    length(poles) == length(weights) || throw(DimensionMismatch("poles and weights must have equal length"))
    num_roots >= 1 || throw(ArgumentError("num_roots must be >= 1"))
    num_roots <= length(poles) || throw(ArgumentError("num_roots exceeds number of poles"))
    n_steps >= 1 || throw(ArgumentError("n_steps must be >= 1"))
    g_tgt = Float64(target_coupling)
    g_tgt != 0.0 || throw(ArgumentError("target_coupling must be nonzero"))

    perm = sortperm(Float64.(poles))
    p_sorted = Float64.(poles)[perm]
    min_gap = length(p_sorted) >= 2 ? minimum(diff(p_sorted)) : 1.0
    g0 = sign(g_tgt) * min(0.05 * abs(g_tgt), 0.05 * max(min_gap, 1e-3))

    # Weak-coupling asymptotic seed: 1/g - (w_i / 2) / (t_i - p_i) = 0 => t_i ≈ p_i + (w_i / 2) g₀
    t = if t0 !== nothing
        ComplexF64.(collect(t0))
    else
        ComplexF64[
            p_sorted[i] + 0.5 * Float64(weights[perm[i]]) * g0 + im * (1e-5 * (isodd(i) ? 1.0 : -1.0))
            for i in 1:num_roots
        ]
    end

    for s in 1:n_steps
        frac = Float64(s) / Float64(n_steps)
        g_cur = g0 + frac * (g_tgt - g0)
        sol = confluent_bethe_newton_solve(t, poles, weights, g_cur; tol=tol, maxiter=80)
        if !sol.converged
            # Imaginary detour around real-axis branch-point collision
            t_detour = t .+ im .* (1e-3 * max(1.0, abs(g_cur)) .* ComplexF64[(isodd(i) ? 1.0 : -1.0) for i in 1:num_roots])
            sol = confluent_bethe_newton_solve(t_detour, poles, weights, g_cur; tol=tol, maxiter=120)
        end
        t = sol.t
    end
    return confluent_bethe_newton_solve(t, poles, weights, g_tgt; tol=tol, maxiter=160)
end

"""
    root_constellation_moment_check()

Evaluate the canonical degree-5 binary form `p(z) = z² (z³ - 5√5) = z⁵ - 5√5 z²`
on `ℂℙ¹`, demonstrating separation between the vanishing stereographic barycenter
`‖∑ n_k‖ ≈ 0` and the nonzero `SU(2)` Kempf–Ness moment map `μ_z = 5/18`.
"""
function root_constellation_moment_check()
    coeffs = ComplexF64[1.0, 0.0, 0.0, -5.0 * sqrt(5.0), 0.0, 0.0]
    roots = companion_matrix_cp1_roots(coeffs)
    stars = stereographic_s2_from_c(roots)
    bary = sum(stars)
    # Binomial-normalized moment weight |a_k|^2 / C(5, k) with m_k = 5/2 - k
    w_k2 = abs2(-5.0 * sqrt(5.0)) / binomial(5, 2)
    w_k5 = abs2(1.0) / binomial(5, 5)
    m_k2 = 2.5 - 2.0
    m_k5 = 2.5 - 5.0
    moment_z = (w_k2 * m_k2 + w_k5 * m_k5) / (w_k2 + w_k5)
    return (
        roots = roots,
        stars = stars,
        barycenter = bary,
        barycenter_norm = norm(bary),
        moment_z = moment_z,
        exact_moment_z = 5.0 / 18.0,
    )
end

# ============================================================================
# Archetype 7: Involutive Z_2 Quotient Descent, Twisted Commutants, & Split Unimodular Lattices
# ============================================================================

"""
    ParityBlockOperator{T<:Number} <: AbstractMatrix{T}

`ℤ₂`-graded block-diagonal matrix operator storing square blocks along the diagonal.
"""
struct ParityBlockOperator{T<:Number} <: AbstractMatrix{T}
    blocks::Vector{Matrix{T}}
    offsets::Vector{Int}
    dim::Int
end

function ParityBlockOperator(blocks::Vector{Matrix{T}}) where {T<:Number}
    offsets = Vector{Int}(undef, length(blocks))
    acc = 0
    for (i, B) in enumerate(blocks)
        size(B, 1) == size(B, 2) || throw(DimensionMismatch("ParityBlockOperator requires square blocks"))
        offsets[i] = acc
        acc += size(B, 1)
    end
    return ParityBlockOperator{T}(blocks, offsets, acc)
end

function ParityBlockOperator(blocks::AbstractVector{<:AbstractMatrix{T}}) where {T<:Number}
    return ParityBlockOperator(Matrix{T}[Matrix{T}(B) for B in blocks])
end

function ParityBlockOperator(A::AbstractMatrix, B::AbstractMatrix)
    T = promote_type(eltype(A), eltype(B))
    return ParityBlockOperator(Matrix{T}[Matrix{T}(A), Matrix{T}(B)])
end

Base.size(A::ParityBlockOperator) = (A.dim, A.dim)

Base.copy(A::ParityBlockOperator{T}) where {T} =
    ParityBlockOperator{T}([copy(B) for B in A.blocks], copy(A.offsets), A.dim)

function Base.getindex(A::ParityBlockOperator{T}, i::Int, j::Int) where {T}
    @boundscheck (1 <= i <= A.dim && 1 <= j <= A.dim) || throw(BoundsError(A, (i, j)))
    for k in eachindex(A.blocks)
        off = A.offsets[k]
        B = A.blocks[k]
        bk = size(B, 1)
        if off < i <= off + bk && off < j <= off + bk
            return B[i - off, j - off]
        end
    end
    return zero(T)
end

function Base.setindex!(A::ParityBlockOperator{T}, val, i::Int, j::Int) where {T}
    @boundscheck (1 <= i <= A.dim && 1 <= j <= A.dim) || throw(BoundsError(A, (i, j)))
    for k in eachindex(A.blocks)
        off = A.offsets[k]
        B = A.blocks[k]
        bk = size(B, 1)
        if off < i <= off + bk && off < j <= off + bk
            B[i - off, j - off] = convert(T, val)
            return val
        end
    end
    throw(ArgumentError("Cannot set off-block entry ($i, $j) in ParityBlockOperator"))
end

Base.similar(A::ParityBlockOperator{T}, ::Type{S}=T) where {T,S} =
    ParityBlockOperator{S}([similar(B, S) for B in A.blocks], copy(A.offsets), A.dim)

Base.zero(A::ParityBlockOperator{T}) where {T} =
    ParityBlockOperator{T}([zeros(T, size(B)) for B in A.blocks], copy(A.offsets), A.dim)

function _check_block_compat(A::ParityBlockOperator, B::ParityBlockOperator)
    length(A.blocks) == length(B.blocks) || throw(DimensionMismatch("ParityBlockOperator block counts differ"))
    for i in eachindex(A.blocks)
        size(A.blocks[i]) == size(B.blocks[i]) || throw(DimensionMismatch("ParityBlockOperator block $i sizes differ"))
    end
end

function Base.:+(A::ParityBlockOperator, B::ParityBlockOperator)
    _check_block_compat(A, B)
    return ParityBlockOperator([A.blocks[i] + B.blocks[i] for i in eachindex(A.blocks)], copy(A.offsets), A.dim)
end

function Base.:-(A::ParityBlockOperator, B::ParityBlockOperator)
    _check_block_compat(A, B)
    return ParityBlockOperator([A.blocks[i] - B.blocks[i] for i in eachindex(A.blocks)], copy(A.offsets), A.dim)
end

Base.:-(A::ParityBlockOperator) =
    ParityBlockOperator([-B for B in A.blocks], copy(A.offsets), A.dim)

function Base.:*(A::ParityBlockOperator, B::ParityBlockOperator)
    _check_block_compat(A, B)
    return ParityBlockOperator([A.blocks[i] * B.blocks[i] for i in eachindex(A.blocks)], copy(A.offsets), A.dim)
end

Base.:*(c::Number, A::ParityBlockOperator) =
    ParityBlockOperator([c .* B for B in A.blocks], copy(A.offsets), A.dim)
Base.:*(A::ParityBlockOperator, c::Number) = c * A
Base.:/(A::ParityBlockOperator, c::Number) =
    ParityBlockOperator([B ./ c for B in A.blocks], copy(A.offsets), A.dim)
Base.:+(A::ParityBlockOperator, J::UniformScaling) =
    ParityBlockOperator([B + J for B in A.blocks], copy(A.offsets), A.dim)
Base.:+(J::UniformScaling, A::ParityBlockOperator) = A + J
Base.:-(A::ParityBlockOperator, J::UniformScaling) =
    ParityBlockOperator([B - J for B in A.blocks], copy(A.offsets), A.dim)
Base.:-(J::UniformScaling, A::ParityBlockOperator) =
    ParityBlockOperator([J - B for B in A.blocks], copy(A.offsets), A.dim)

Base.inv(A::ParityBlockOperator) =
    ParityBlockOperator([B \ Matrix{float(eltype(B))}(I, size(B, 1), size(B, 1)) for B in A.blocks], copy(A.offsets), A.dim)

Base.adjoint(A::ParityBlockOperator) =
    ParityBlockOperator([Matrix(B') for B in A.blocks], copy(A.offsets), A.dim)
Base.transpose(A::ParityBlockOperator) =
    ParityBlockOperator([Matrix(transpose(B)) for B in A.blocks], copy(A.offsets), A.dim)
Base.conj(A::ParityBlockOperator) =
    ParityBlockOperator([conj.(B) for B in A.blocks], copy(A.offsets), A.dim)
LinearAlgebra.tr(A::ParityBlockOperator) = sum(tr, A.blocks)
LinearAlgebra.norm(A::ParityBlockOperator) = sqrt(sum(B -> abs2(norm(B)), A.blocks))

"""
    z2_twisted_commutant_check(alpha, S, x, y)

Verify the `ℤ₂`-graded twisted-commutant multiplication law:
if `x, y` lie in the `α`-twisted commutant (`x s = α(s) x` for `s ∈ S`) and `α² = id`,
then `x * y` lies in the ordinary commutant (`(x y) s = s (x y)`).
"""
function z2_twisted_commutant_check(alpha, S::AbstractVector, x, y)
    alpha_fn = alpha isa Function ? alpha : (s -> alpha * s / alpha)
    alpha_sq_res = maximum(s -> Float64(norm(alpha_fn(alpha_fn(s)) - s)), S; init=0.0)
    x_tw_res = maximum(s -> Float64(norm(x * s - alpha_fn(s) * x)), S; init=0.0)
    y_tw_res = maximum(s -> Float64(norm(y * s - alpha_fn(s) * y)), S; init=0.0)
    xy = x * y
    xy_ord_res = maximum(s -> Float64(norm(xy * s - s * xy)), S; init=0.0)
    return (
        alpha_sq_res = alpha_sq_res,
        x_twisted_res = x_tw_res,
        y_twisted_res = y_tw_res,
        xy_ordinary_res = xy_ord_res,
        graded_product_ok = (xy_ord_res <= 1e-10 * max(1.0, Float64(norm(xy)))),
    )
end

"""
    z2_quotient_descent(T_op::AbstractMatrix, involution::AbstractMatrix; tol::Real=1e-10)

Perform `ℤ₂` quotient descent along an involution `σ` (`σ² = I`), returning the
even/odd projectors `P_± = (I ± σ)/2`, even/odd components `T_even`, `T_odd`,
the reduced quotient matrix `T_quot` on `im(P_+)`, and `descent_residual = ‖[T, σ]‖`.
"""
function z2_quotient_descent(T_op::AbstractMatrix, involution::AbstractMatrix; tol::Real=1e-10)
    n = size(T_op, 1)
    size(T_op) == (n, n) && size(involution) == (n, n) ||
        throw(DimensionMismatch("T_op and involution must be square matrices of equal size"))
    T_el = promote_type(Float64, float(eltype(T_op)), float(eltype(involution)))
    In = Matrix{T_el}(I, n, n)
    Tm = Matrix{T_el}(T_op)
    sig = Matrix{T_el}(involution)
    P_plus = 0.5 .* (In + sig)
    P_minus = 0.5 .* (In - sig)
    T_even = 0.5 .* (Tm + sig * Tm * sig)
    T_odd = 0.5 .* (Tm - sig * Tm * sig)

    # Orthonormal basis for im(P_+) = ker(P_-) via decomposition-free pivoted QR
    B_plus = _qr_kernel_basis(P_minus; tol=Float64(tol))
    T_quot = B_plus' * Tm * B_plus
    return (
        P_plus = P_plus,
        P_minus = P_minus,
        T_even = T_even,
        T_odd = T_odd,
        T_quot = T_quot,
        basis_plus = B_plus,
        involution_sq_residual = Float64(norm(sig * sig - In)),
        descent_residual = Float64(norm(Tm * sig - sig * Tm)),
    )
end

function _k_subsets(n::Int, k::Int)::Vector{Vector{Int}}
    k == 0 && return [Int[]]
    res = Vector{Vector{Int}}()
    cur = Int[]
    function _bt(start::Int)
        if length(cur) == k
            push!(res, copy(cur))
            return
        end
        for x in start:n
            push!(cur, x)
            _bt(x + 1)
            pop!(cur)
        end
    end
    _bt(1)
    return res
end

function _perm_sign(p::Vector{Int})::Float64
    inv_cnt = 0
    @inbounds for i in 1:length(p), j in (i + 1):length(p)
        if p[i] > p[j]
            inv_cnt += 1
        end
    end
    return iseven(inv_cnt) ? 1.0 : -1.0
end

"""
    exterior_hodge_star(n::Int, k::Int) -> Matrix{Float64}

Construct the exact matrix of the Euclidean Hodge star `⋆ : Λ^k(ℝⁿ) → Λ^{n-k}(ℝⁿ)`
in the lexicographically ordered `k`-blade basis (`0 ≤ k ≤ n`). Satisfies
`exterior_hodge_star(n, n - k) * exterior_hodge_star(n, k) == (-1)^(k * (n - k)) * I`.
"""
function exterior_hodge_star(n::Int, k::Int)::Matrix{Float64}
    n >= 0 && 0 <= k <= n || throw(ArgumentError("Must satisfy 0 <= k <= n, got n=$n, k=$k"))
    src = _k_subsets(n, k)
    dst = _k_subsets(n, n - k)
    idx_dst = Dict{Vector{Int},Int}(dst[i] => i for i in eachindex(dst))
    M = zeros(Float64, length(dst), length(src))
    for (j, subset) in enumerate(src)
        comp = sort(setdiff(1:n, subset))
        i = idx_dst[comp]
        M[i, j] = _perm_sign(vcat(subset, comp))
    end
    return M
end

"""
    split_hyperbolic_metric(n::Int; T::Type{<:Number}=Float64) -> Matrix{T}

Construct the `2n × 2n` even unimodular split-signature `(n, n)` hyperbolic Gram matrix
`η = [0 I_n; I_n 0]`.
"""
function split_hyperbolic_metric(n::Int; T::Type{<:Number}=Float64)::Matrix{T}
    n >= 0 || throw(ArgumentError("n must be >= 0, got $n"))
    Z = zeros(T, n, n)
    In = Matrix{T}(I, n, n)
    return vcat(hcat(Z, In), hcat(In, Z))
end

"""
    split_lattice_theta(tau::Number, gram_matrix::AbstractMatrix{<:Real}; majorant=nothing, nmax=nothing) -> ComplexF64

Evaluate the generalized lattice theta series for symmetric nondegenerate `gram_matrix` `G`
at upper-half-plane parameter `τ` (`Im(τ) > 0`):
`Θ_{G, H}(τ) = ∑_{v ∈ ℤᵈ} exp(i π Re(τ) (vᵀ G v) - π Im(τ) (vᵀ H v))`.
For positive-definite `G`, `H = G` gives `∑ exp(i π τ vᵀ G v)`. For indefinite `G`,
defaults to `H = I` if `G² = I` or the commuting positive-definite polar majorant `(G²)¹/²`.
"""
function split_lattice_theta(
    tau::Number,
    gram_matrix::AbstractMatrix{<:Real};
    majorant::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
    nmax::Union{Nothing,Int}=nothing,
)::ComplexF64
    d = size(gram_matrix, 1)
    size(gram_matrix, 2) == d || throw(DimensionMismatch("gram_matrix must be square"))
    tc = ComplexF64(tau)
    tau1 = real(tc)
    tau2 = imag(tc)
    tau2 > 0.0 || throw(DomainError(tau2, "Im(tau) must be > 0 for theta convergence"))
    Gm = _herm(Float64.(gram_matrix))
    d == 0 && return 1.0 + 0.0im

    Hm = if majorant !== nothing
        size(majorant) == (d, d) || throw(DimensionMismatch("majorant must match gram_matrix size"))
        _spd_cholesky(majorant)
        _herm(Float64.(majorant))
    else
        C = cholesky(Hermitian(Gm); check=false)
        if issuccess(C)
            Gm
        elseif norm(Gm * Gm - Matrix{Float64}(I, d, d)) <= 1e-12 * max(1.0, Float64(d))
            Matrix{Float64}(I, d, d)
        else
            _coupled_ns_sqrt_herm(Gm * Gm).sqrt
        end
    end

    N = nmax === nothing ? max(3, min(20, floor(Int, 10.0^(3.0 / d)))) : nmax
    N >= 0 || throw(ArgumentError("nmax must be >= 0"))

    acc = 0.0 + 0.0im
    v = zeros(Float64, d)
    function _sum_rec(idx::Int)
        if idx > d
            qg = dot(v, Gm * v)
            qh = dot(v, Hm * v)
            acc += exp(im * pi * tau1 * qg - pi * tau2 * qh)
            return
        end
        for k in (-N):N
            v[idx] = Float64(k)
            _sum_rec(idx + 1)
        end
    end
    _sum_rec(1)
    return acc
end

function _dedekind_eta_imag(y::Float64, nterms::Int)::Float64
    prod_val = 1.0
    for m in 1:nterms
        prod_val *= (1.0 - exp(-2.0 * pi * y * m))
    end
    return exp(-pi * y / 12.0) * prod_val
end

"""
    klein_cylinder_poisson_pair(t::Real, R::Real; Kmax::Integer=30)

Evaluate the direct non-orientable Klein-bottle loop sum `K(t, R)` and its
Poisson-dual cylinder sum `C(t, R)`:
- `K(t, R) = (1 / η(2 i t)) ∑_{n ∈ ℤ} exp(-π t (n / R)²)`
- `C(t, R) = (√2 R / η(i / (2t))) ∑_{w ∈ ℤ} exp(-π (w R)² / t)`

Returns `(direct=K, dual=C, residual=abs(K - C))`.
"""
function klein_cylinder_poisson_pair(t::Real, R::Real; Kmax::Integer=30)
    tf = Float64(t)
    Rf = Float64(R)
    tf > 0.0 && Rf > 0.0 || throw(DomainError((t, R), "t and R must be positive"))
    Kmax >= 1 || throw(ArgumentError("Kmax must be >= 1"))
    nterms = max(2 * Int(Kmax), 60)
    direct = sum(n -> exp(-pi * tf * (n / Rf)^2), (-Kmax):Kmax) / _dedekind_eta_imag(2.0 * tf, nterms)
    dual = (sqrt(2.0) * Rf * sum(w -> exp(-pi * (w * Rf)^2 / tf), (-Kmax):Kmax)) / _dedekind_eta_imag(0.5 / tf, nterms)
    return (direct=direct, dual=dual, residual=abs(direct - dual))
end

# ============================================================================
# Archetype 8: Exact Modular/Radix Arithmetic (8a, 8b) & Hyperpower Drazin (8c)
# ============================================================================

# --- Archetype 8a: Dyadic Radix Splitting (Ozaki Scheme I) ---

"""
    radix_mantissa_slice(A::AbstractMatrix{<:Real}; k::Int=7, S::Int=8)

Archetype 8a (Ozaki Scheme I): Dyadic non-overlapping `k`-bit mantissa slicing of `A`
into `S` integer-scaled slices.
Returns `(slices=slices, q_slices=q_slices, scales=scales, remainder=R)`.
"""
function radix_mantissa_slice(A::AbstractMatrix{<:Real}; k::Int=7, S::Int=8)
    1 <= k <= 52 || throw(ArgumentError("Slice bit width k must be in 1..52, got $k"))
    S >= 1 || throw(ArgumentError("Number of slices S must be >= 1, got $S"))
    m, n = size(A)
    R = Matrix{Float64}(A)
    slices = Vector{Matrix{Float64}}(undef, S)
    q_slices = Vector{Matrix{Int64}}(undef, S)
    scales = Vector{Float64}(undef, S)
    limit = (Int64(1) << k) - 1

    for s in 1:S
        max_abs = isempty(R) ? 0.0 : maximum(abs, R)
        if max_abs == 0.0
            slices[s] = zeros(Float64, m, n)
            q_slices[s] = zeros(Int64, m, n)
            scales[s] = 0.0
            continue
        end
        e = floor(Int, log2(max_abs))
        delta = ldexp(1.0, e - (k - 1))
        Q = trunc.(Int64, R ./ delta)
        maximum(abs, Q) <= limit || error("Radix slice $s exceeded k=$k bound")
        Sl = Float64.(Q) .* delta
        slices[s] = Sl
        q_slices[s] = Q
        scales[s] = delta
        R .-= Sl
    end
    return (slices=slices, q_slices=q_slices, scales=scales, remainder=R)
end

"""
    radix_split_matmul(A::AbstractMatrix{<:Real}, B::AbstractMatrix{<:Real}; k::Int=7, S::Int=8, triangular::Bool=false) -> Matrix{Float64}

Archetype 8a (Ozaki Scheme I): Matrix multiplication via dyadic `k`-bit radix splitting.
When `triangular=true`, keeps slice pairs `s_A + s_B ≤ S + 1`; otherwise sums all `S²` pairs.
"""
function radix_split_matmul(
    A::AbstractMatrix{<:Real},
    B::AbstractMatrix{<:Real};
    k::Int=7,
    S::Int=8,
    triangular::Bool=false,
)::Matrix{Float64}
    m, k1 = size(A)
    k2, n = size(B)
    k1 == k2 || throw(DimensionMismatch("Cannot multiply $(size(A)) by $(size(B))"))
    (m == 0 || k1 == 0 || n == 0) && return zeros(Float64, m, n)

    spA = radix_mantissa_slice(A; k=k, S=S)
    spB = radix_mantissa_slice(B; k=k, S=S)
    C = zeros(Float64, m, n)
    tmp = Matrix{Float64}(undef, m, n)
    for sa in 1:S
        spA.scales[sa] == 0.0 && continue
        qA = Float64.(spA.q_slices[sa])
        for sb in 1:S
            triangular && (sa + sb > S + 1) && continue
            spB.scales[sb] == 0.0 && continue
            qB = Float64.(spB.q_slices[sb])
            mul!(tmp, qA, qB)
            C .+= (spA.scales[sa] * spB.scales[sb]) .* tmp
        end
    end
    return C
end

# --- Archetype 8b: Single Scaling + CRT Modular GEMM (Ozaki Scheme II) ---

const _CRT_MODULI_15 = Int[256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193]
const _CRT_MODULI_16 = vcat(_CRT_MODULI_15, [191])

"""
    crt_moduli_15() -> Vector{Int}

Return the 15 pairwise-coprime CRT moduli bounded by 256 (`OS II` 15-modulus bank).
"""
crt_moduli_15()::Vector{Int} = copy(_CRT_MODULI_15)

"""
    crt_moduli_16() -> Vector{Int}

Return the 16 pairwise-coprime CRT moduli bounded by 256 (`OS II` 16-modulus bank).
"""
crt_moduli_16()::Vector{Int} = copy(_CRT_MODULI_16)

"""
    smod(a::Integer, m::Integer) -> Int64

Symmetric modulo mapping `a` into `[-m/2, m/2 - 1]` for even `m` and
`[-(m-1)/2, (m-1)/2]` for odd `m`.
"""
@inline function smod(a::Integer, m::Integer)::Int64
    mi = Int64(m)
    mi > 0 || throw(DomainError(m, "Modulus m must be positive"))
    r = mod(Int64(a), mi)
    half = mi >> 1
    return (r > half || (iseven(mi) && r == half)) ? r - mi : r
end

function _precompute_garner_u128(ms::Vector{Int})
    L = length(ms)
    invP = Vector{Int64}(undef, L)
    P_vec = Vector{UInt128}(undef, L)
    P = UInt128(1)
    for k in 1:L
        m = Int64(ms[k])
        P_vec[k] = P
        invP[k] = invmod(Int64(P % UInt128(m)), m)
        P *= UInt128(m)
    end
    return (ms=Tuple(Int64.(ms)), invP=Tuple(invP), P_vec=Tuple(P_vec), P_tot=P, half_P=(P >> 1))
end

const _GARNER_15 = _precompute_garner_u128(_CRT_MODULI_15)
const _GARNER_16 = _precompute_garner_u128(_CRT_MODULI_16)

@inline function _garner_table_eval(table, rs::AbstractVector{<:Integer})::Int128
    ms = table.ms
    invP = table.invP
    P_vec = table.P_vec
    acc = UInt128(0)
    @inbounds for k in eachindex(ms)
        m = ms[k]
        r = Int64(mod(rs[k], m))
        acc_m = Int64(acc % UInt128(m))
        u = mod((r - acc_m) * invP[k], m)
        acc += UInt128(u) * P_vec[k]
    end
    P = table.P_tot
    return acc > table.half_P ? -Int128(P - acc) : Int128(acc)
end

"""
    garner_reconstruct_exact(ms::AbstractVector{<:Integer}, rs::AbstractVector{<:Integer})

Exact Garner mixed-radix CRT reconstruction with symmetric centering into `[-⌊P/2⌋, ⌊P/2⌋]`.
Uses fast `UInt128`/`Int128` tables when `∏ m_k` fits in `UInt128`, and `BigInt` otherwise.
"""
function garner_reconstruct_exact(ms::AbstractVector{<:Integer}, rs::AbstractVector{<:Integer})
    length(ms) == length(rs) || throw(DimensionMismatch("Moduli and residues must have equal length"))
    isempty(ms) && throw(ArgumentError("Moduli vector cannot be empty"))
    if length(ms) == 15 && ms == _CRT_MODULI_15
        return _garner_table_eval(_GARNER_15, rs)
    elseif length(ms) == 16 && ms == _CRT_MODULI_16
        return _garner_table_eval(_GARNER_16, rs)
    end
    # Check if product fits in UInt128
    P_big = prod(big.(ms))
    if P_big <= big(typemax(UInt128))
        P = UInt128(1)
        acc = UInt128(0)
        @inbounds for k in eachindex(ms)
            m = Int64(ms[k])
            r = Int64(mod(rs[k], m))
            acc_m = Int64(acc % UInt128(m))
            P_m = Int64(P % UInt128(m))
            invP = invmod(P_m, m)
            u = Int64(mod(Int128(r - acc_m) * Int128(invP), Int128(m)))
            acc += UInt128(u) * P
            P *= UInt128(m)
        end
        return acc > (P >> 1) ? -Int128(P - acc) : Int128(acc)
    else
        P = big(1)
        acc = big(0)
        for k in eachindex(ms)
            m = big(ms[k])
            r = mod(big(rs[k]), m)
            invP = invmod(mod(P, m), m)
            u = mod((r - mod(acc, m)) * invP, m)
            acc += u * P
            P *= m
        end
        return acc > (P >> 1) ? -(P - acc) : acc
    end
end

function _resolve_os2_moduli(mode::Symbol, num_moduli::Union{Nothing,Int})::Vector{Int}
    mode in (:accu, :fast) || throw(ArgumentError("mode must be :accu or :fast, got :$mode"))
    L = num_moduli === nothing ? (mode == :accu ? 16 : 10) : num_moduli
    2 <= L <= 16 || throw(ArgumentError("num_moduli must be in 2..16, got $L"))
    return _CRT_MODULI_16[1:L]
end

"""
    crt_exact_matmul(A::AbstractMatrix{<:Real}, B::AbstractMatrix{<:Real}; mode::Symbol=:accu, num_moduli::Union{Nothing,Int}=nothing) -> Matrix{Float64}

Archetype 8b (Ozaki Scheme II): Single-scaling + CRT modular matrix multiplication.
- `mode = :accu` (`OS II-accu`, default 16 moduli): full FP64 mantissa accumulation.
- `mode = :fast` (`OS II-fast`, default 10 moduli or explicit `num_moduli`): reduced-modulus
  fast CRT mode trading moduli count for throughput.
"""
function crt_exact_matmul(
    A::AbstractMatrix{<:Real},
    B::AbstractMatrix{<:Real};
    mode::Symbol=:accu,
    num_moduli::Union{Nothing,Int}=nothing,
)::Matrix{Float64}
    M, K = size(A)
    K2, N = size(B)
    K == K2 || throw(DimensionMismatch("Cannot multiply $(size(A)) by $(size(B))"))
    (M == 0 || N == 0) && return zeros(Float64, M, N)
    K == 0 && return zeros(Float64, M, N)
    K <= (1 << 38) || throw(ArgumentError("Inner dimension K=$K exceeds exact Float64 accumulation bound"))

    ms = _resolve_os2_moduli(mode, num_moduli)
    L = length(ms)
    P_bits = floor(Int, sum(log2, ms))
    k_bits = K <= 1 ? 0 : ceil(Int, log2(K))
    s_bits = min(52, fld(P_bits - k_bits - 3, 2))
    s_bits >= 1 || throw(ArgumentError("K=$K too large for $L-modulus CRT budget"))

    eA = Vector{Int}(undef, M)
    @inbounds for i in 1:M
        ma = 0.0
        for k in 1:K
            v = abs(Float64(A[i, k]))
            isfinite(v) || throw(DomainError(v, "Non-finite entry in A"))
            v > ma && (ma = v)
        end
        eA[i] = ma == 0.0 ? 0 : floor(Int, log2(ma))
    end

    eB = Vector{Int}(undef, N)
    @inbounds for j in 1:N
        ma = 0.0
        for k in 1:K
            v = abs(Float64(B[k, j]))
            isfinite(v) || throw(DomainError(v, "Non-finite entry in B"))
            v > ma && (ma = v)
        end
        eB[j] = ma == 0.0 ? 0 : floor(Int, log2(ma))
    end

    qA = Matrix{Int64}(undef, M, K)
    @inbounds for k in 1:K, i in 1:M
        qA[i, k] = round(Int64, ldexp(Float64(A[i, k]), s_bits - eA[i]))
    end

    qB = Matrix{Int64}(undef, K, N)
    @inbounds for j in 1:N, k in 1:K
        qB[k, j] = round(Int64, ldexp(Float64(B[k, j]), s_bits - eB[j]))
    end

    rA_f64 = Matrix{Float64}(undef, M, K)
    rB_f64 = Matrix{Float64}(undef, K, N)
    acc_f64 = Matrix{Float64}(undef, M, N)
    rem_mat = Array{Int64,3}(undef, L, M, N)

    @inbounds for idx in 1:L
        m = ms[idx]
        for k in 1:K, i in 1:M
            rA_f64[i, k] = Float64(smod(qA[i, k], m))
        end
        for j in 1:N, k in 1:K
            rB_f64[k, j] = Float64(smod(qB[k, j], m))
        end
        mul!(acc_f64, rA_f64, rB_f64)
        for j in 1:N, i in 1:M
            rem_mat[idx, i, j] = mod(round(Int64, acc_f64[i, j]), m)
        end
    end

    C = Matrix{Float64}(undef, M, N)
    rs = Vector{Int64}(undef, L)
    shift_base = -2 * s_bits
    use_fast16 = (L == 16 && ms == _CRT_MODULI_16)
    use_fast15 = (L == 15 && ms == _CRT_MODULI_15)
    @inbounds for j in 1:N
        eb = eB[j] + shift_base
        for i in 1:M
            for idx in 1:L
                rs[idx] = rem_mat[idx, i, j]
            end
            val = if use_fast16
                _garner_table_eval(_GARNER_16, rs)
            elseif use_fast15
                _garner_table_eval(_GARNER_15, rs)
            else
                garner_reconstruct_exact(ms, rs)
            end
            C[i, j] = ldexp(Float64(val), eA[i] + eb)
        end
    end
    return C
end

"""
    crt_triple_matmul(A::AbstractMatrix{<:Real}, B::AbstractMatrix{<:Real}, C::AbstractMatrix{<:Real}; mode::Symbol=:accu, num_moduli::Union{Nothing,Int}=nothing) -> Matrix{Float64}

Archetype 8b (Ozaki Scheme II): Evaluate the triple matrix product `A * B * C` in a
single modular CRT pass across all three factors without intermediate floating-point
rounding between `A * B` and `(A * B) * C`.
"""
function crt_triple_matmul(
    A::AbstractMatrix{<:Real},
    B::AbstractMatrix{<:Real},
    C::AbstractMatrix{<:Real};
    mode::Symbol=:accu,
    num_moduli::Union{Nothing,Int}=nothing,
)::Matrix{Float64}
    M, K1 = size(A)
    K1b, K2 = size(B)
    K2b, N = size(C)
    K1 == K1b && K2 == K2b ||
        throw(DimensionMismatch("Incompatible dimensions for A*B*C: $(size(A)), $(size(B)), $(size(C))"))
    (M == 0 || N == 0) && return zeros(Float64, M, N)
    (K1 == 0 || K2 == 0) && return zeros(Float64, M, N)

    ms = _resolve_os2_moduli(mode, num_moduli)
    L = length(ms)
    P_bits = floor(Int, sum(log2, ms))
    k_bits = (K1 * K2) <= 1 ? 0 : ceil(Int, log2(Float64(K1) * Float64(K2)))
    s_bits = min(38, fld(P_bits - k_bits - 5, 3))
    s_bits >= 1 || throw(ArgumentError("Inner dimensions ($K1, $K2) too large for $L-modulus triple CRT"))

    eA = Vector{Int}(undef, M)
    for i in 1:M
        ma = maximum(k -> abs(Float64(A[i, k])), 1:K1)
        eA[i] = ma == 0.0 ? 0 : floor(Int, log2(ma))
    end
    maxB = maximum(abs ∘ Float64, B)
    eB = maxB == 0.0 ? 0 : floor(Int, log2(maxB))
    eC = Vector{Int}(undef, N)
    for j in 1:N
        ma = maximum(k -> abs(Float64(C[k, j])), 1:K2)
        eC[j] = ma == 0.0 ? 0 : floor(Int, log2(ma))
    end

    qA = Matrix{Int64}(undef, M, K1)
    for k in 1:K1, i in 1:M
        qA[i, k] = round(Int64, ldexp(Float64(A[i, k]), s_bits - eA[i]))
    end
    qB = Matrix{Int64}(undef, K1, K2)
    for l in 1:K2, k in 1:K1
        qB[k, l] = round(Int64, ldexp(Float64(B[k, l]), s_bits - eB))
    end
    qC = Matrix{Int64}(undef, K2, N)
    for j in 1:N, l in 1:K2
        qC[l, j] = round(Int64, ldexp(Float64(C[l, j]), s_bits - eC[j]))
    end

    rA_f = Matrix{Float64}(undef, M, K1)
    rB_f = Matrix{Float64}(undef, K1, K2)
    rC_f = Matrix{Float64}(undef, K2, N)
    rAB_f = Matrix{Float64}(undef, M, K2)
    rABC_f = Matrix{Float64}(undef, M, N)
    rem_mat = Array{Int64,3}(undef, L, M, N)

    for idx in 1:L
        m = ms[idx]
        for k in 1:K1, i in 1:M
            rA_f[i, k] = Float64(smod(qA[i, k], m))
        end
        for l in 1:K2, k in 1:K1
            rB_f[k, l] = Float64(smod(qB[k, l], m))
        end
        for j in 1:N, l in 1:K2
            rC_f[l, j] = Float64(smod(qC[l, j], m))
        end
        mul!(rAB_f, rA_f, rB_f)
        for l in 1:K2, i in 1:M
            rAB_f[i, l] = Float64(smod(round(Int64, rAB_f[i, l]), m))
        end
        mul!(rABC_f, rAB_f, rC_f)
        for j in 1:N, i in 1:M
            rem_mat[idx, i, j] = mod(round(Int64, rABC_f[i, j]), m)
        end
    end

    out = Matrix{Float64}(undef, M, N)
    rs = Vector{Int64}(undef, L)
    shift_base = eB - 3 * s_bits
    for j in 1:N
        ec = eC[j] + shift_base
        for i in 1:M
            for idx in 1:L
                rs[idx] = rem_mat[idx, i, j]
            end
            val = garner_reconstruct_exact(ms, rs)
            out[i, j] = ldexp(Float64(val), eA[i] + ec)
        end
    end
    return out
end

"""
    crt_complex_mul(A::AbstractMatrix{<:Number}, B::AbstractMatrix{<:Number}; mode::Symbol=:accu, num_moduli::Union{Nothing,Int}=nothing) -> Matrix{ComplexF64}

Archetype 8b (Ozaki Scheme II): Exact complex matrix multiplication via doubled-real
embedding `[Ar -Ai; Ai Ar]` and `crt_exact_matmul`.
"""
function crt_complex_mul(
    A::AbstractMatrix{<:Number},
    B::AbstractMatrix{<:Number};
    mode::Symbol=:accu,
    num_moduli::Union{Nothing,Int}=nothing,
)::Matrix{ComplexF64}
    M, K = size(A)
    K2, N = size(B)
    K == K2 || throw(DimensionMismatch("Cannot multiply $(size(A)) by $(size(B))"))
    (M == 0 || K == 0 || N == 0) && return zeros(ComplexF64, M, N)

    Ar = Float64.(real.(A))
    Ai = Float64.(imag.(A))
    Br = Float64.(real.(B))
    Bi = Float64.(imag.(B))

    A_dbl = vcat(hcat(Ar, -Ai), hcat(Ai, Ar))
    B_dbl = vcat(hcat(Br, -Bi), hcat(Bi, Br))
    C_dbl = crt_exact_matmul(A_dbl, B_dbl; mode=mode, num_moduli=num_moduli)
    return ComplexF64.(view(C_dbl, 1:M, 1:N), view(C_dbl, (M + 1):(2 * M), 1:N))
end

# --- Archetype 8c: Finite Noncommutative Hyperpower Drazin ---

"""
    hyperpower_step(p::Int, M::AbstractMatrix, X::AbstractMatrix; mul=*)

Order-`p` (`p ≥ 2`) hyperpower step `X * ∑_{j=0}^{p-1} (I - M * X)^j` computed
via Horner's rule using custom matrix multiplication `mul`.
"""
function hyperpower_step(p::Int, M::AbstractMatrix, X::AbstractMatrix; mul=*)
    p >= 2 || throw(ArgumentError("Hyperpower order p must be >= 2, got $p"))
    m, k1 = size(M)
    k2, n = size(X)
    k1 == k2 && m == n || throw(DimensionMismatch("Incompatible dimensions for M*X: $(size(M)) and $(size(X))"))
    T_el = promote_type(Float64, float(eltype(M)), float(eltype(X)))
    Im = Matrix{T_el}(I, m, m)
    R = Im .- mul(M, X)
    S = copy(Im)
    for _ in 1:(p - 1)
        S = Im .+ mul(R, S)
    end
    return mul(X, S)
end

function _matpow_custom(A::AbstractMatrix, p::Int, mul)
    n = size(A, 1)
    T_el = promote_type(Float64, float(eltype(A)))
    res = Matrix{T_el}(I, n, n)
    base = Matrix{T_el}(A)
    e = p
    while e > 0
        isodd(e) && (res = mul(res, base))
        e ÷= 2
        e > 0 && (base = mul(base, base))
    end
    return res
end

function _est_norm_sq_mul(A::AbstractMatrix, mul)::Float64
    m, n = size(A)
    (m == 0 || n == 0) && return 0.0
    fro2 = Float64(real(sum(abs2, A)))
    fro2 == 0.0 && return 0.0
    T_el = eltype(A) <: Complex ? ComplexF64 : Float64
    v = if T_el === ComplexF64
        ComplexF64[cos(0.713 * i + 0.19) + im * sin(0.317 * i) for i in 1:n]
    else
        Float64[cos(0.713 * i + 0.19) + 0.31 * sin(0.419 * i) for i in 1:n]
    end
    v ./= norm(v)
    s2 = 0.0
    for _ in 1:12
        u = A * v
        nu = norm(u)
        nu == 0.0 && break
        w = A' * (u ./ nu)
        nw = norm(w)
        nw == 0.0 && break
        v = w ./ nw
        s2 = nw * nu
    end
    if s2 <= 1e-24 * fro2
        best_j = argmax([Float64(real(sum(abs2, view(A, :, j)))) for j in 1:n])
        vb = zeros(T_el, n)
        vb[best_j] = one(T_el)
        for _ in 1:12
            u = A * vb
            nu = norm(u)
            nu == 0.0 && break
            w = A' * (u ./ nu)
            nw = norm(w)
            nw == 0.0 && break
            vb = w ./ nw
            s2 = max(s2, nw * nu)
        end
    end
    return s2 <= 1e-24 * fro2 ? fro2 : s2
end

function _hyperpower_invert_fullrank(
    A::AbstractMatrix{T},
    p::Int,
    tol::Float64,
    maxiter::Int,
    mul,
) where {T<:Number}
    r = size(A, 1)
    r == 0 && return zeros(T, 0, 0), 0
    Ir = Matrix{T}(I, r, r)
    s2_bound = max(_est_norm_sq_mul(A, mul), eps(Float64))
    X = (1.0 / (1.05 * s2_bound)) .* Matrix{T}(A')
    iters = 0
    for it in 1:maxiter
        iters = it
        X_next = hyperpower_step(p, A, X; mul=mul)
        rel = norm(X_next - X) / max(1.0, norm(X_next))
        X = X_next
        if rel <= tol && norm(mul(A, X) - Ir) <= max(tol, 1e-12) * max(1.0, Float64(r), Float64(norm(A)) * Float64(norm(X)) * 1e-11)
            break
        end
    end
    return X, iters
end

"""
    iterative_drazin_hyperpower(M::AbstractMatrix; p::Int=2, index_k::Int=2, tol::Float64=1e-11, maxiter::Int=100, mul=*)

Decomposition-free order-`p` hyperpower Drazin solver for an operator `M` of
index `≤ index_k`:
- Forms `B = M^k` (index `≤ 1`) and extracts orthonormal bases `Q_R` for `range(B)`
  and `Q_L` for `range(B*)` via pivoted QR (`qr(..., ColumnNorm())`).
- When full-rank (`r == n`), runs order-`p` hyperpower directly on `M`.
- When rank-deficient (`0 < r < n`), runs order-`p` hyperpower on the `r × r`
  invertible core restrictions `B̃ = Q_R* B Q_R` and `W = Q_L* Q_R` (eliminating
  nullspace roundoff amplification) and reconstructs `B^# = Q_R B̃⁻¹ W⁻¹ Q_L*`
  and `M^D = M^{k-1} B^#`.
"""
function iterative_drazin_hyperpower(
    M::AbstractMatrix{T};
    p::Int=2,
    index_k::Int=2,
    tol::Float64=1e-11,
    maxiter::Int=100,
    mul=*,
) where {T<:Number}
    n = size(M, 1)
    size(M, 2) == n || throw(DimensionMismatch("M must be square, got $(size(M))"))
    p >= 2 || throw(ArgumentError("Hyperpower order p must be >= 2, got $p"))
    index_k >= 1 || throw(ArgumentError("index_k must be >= 1, got $index_k"))
    F_T = promote_type(Float64, float(T))
    Mm = Matrix{F_T}(M)
    Z0 = zeros(F_T, n, n)
    Id = Matrix{F_T}(I, n, n)

    if n == 0
        return (M_D=Z0, P_core=Z0, Q_rad=Id, M_core=Z0, N_rad=Z0, iters=0, drazin_err=0.0, radical_pow_err=0.0, converged=true)
    end

    B = _matpow_custom(Mm, index_k, mul)
    if norm(B) == 0.0
        return (M_D=Z0, P_core=Z0, Q_rad=Id, M_core=Z0, N_rad=Mm, iters=0, drazin_err=0.0, radical_pow_err=0.0, converged=true)
    end

    F_R = qr(B, ColumnNorm())
    F_L = qr(Matrix(B'), ColumnNorm())
    R_R = F_R.R
    R_L = F_L.R
    tol_rank = 1e-10
    r_R = abs(R_R[1, 1]) == 0.0 ? 0 : count(i -> abs(R_R[i, i]) > tol_rank * abs(R_R[1, 1]), 1:n)
    r_L = abs(R_L[1, 1]) == 0.0 ? 0 : count(i -> abs(R_L[i, i]) > tol_rank * abs(R_L[1, 1]), 1:n)
    r = min(r_R, r_L)

    iters = 0
    M_D = Z0

    if r == 0
        return (M_D=Z0, P_core=Z0, Q_rad=Id, M_core=Z0, N_rad=Mm, iters=0, drazin_err=0.0, radical_pow_err=0.0, converged=true)
    elseif r == n
        M_D, iters = _hyperpower_invert_fullrank(Mm, p, tol, maxiter, mul)
    else
        Q_R = Matrix{F_T}(Matrix(F_R.Q)[:, 1:r])
        Q_L = Matrix{F_T}(Matrix(F_L.Q)[:, 1:r])
        Q_R_adj = Matrix{F_T}(Q_R')
        Q_L_adj = Matrix{F_T}(Q_L')

        B_tilde = mul(Q_R_adj, mul(B, Q_R))
        W = mul(Q_L_adj, Q_R)

        B_tilde_inv, it_B = _hyperpower_invert_fullrank(B_tilde, p, tol, maxiter, mul)
        W_inv, it_W = _hyperpower_invert_fullrank(W, p, tol, maxiter, mul)
        iters = max(it_B, it_W)

        B_sharp = mul(Q_R, mul(B_tilde_inv, mul(W_inv, Q_L_adj)))
        M_D = index_k == 1 ? B_sharp : mul(_matpow_custom(Mm, index_k - 1, mul), B_sharp)
    end

    P_core = mul(Mm, M_D)
    Q_rad = Id - P_core
    M_core = mul(Mm, P_core)
    N_rad = mul(Mm, Q_rad)

    Bk1 = mul(B, Mm)
    d1 = norm(mul(Bk1, M_D) - B)
    d2 = norm(mul(mul(M_D, Mm), M_D) - M_D)
    d3 = norm(mul(Mm, M_D) - mul(M_D, Mm))
    drazin_err = max(d1, d2, d3)
    rad_err = norm(_matpow_custom(N_rad, index_k, mul))
    scale = max(1.0, norm(B), norm(M_D))
    converged = (drazin_err <= 1e-6 * scale) && (rad_err <= 1e-6 * max(1.0, norm(Mm)^index_k))

    return (
        M_D = M_D,
        P_core = P_core,
        Q_rad = Q_rad,
        M_core = M_core,
        N_rad = N_rad,
        iters = iters,
        drazin_err = drazin_err,
        radical_pow_err = rad_err,
        converged = converged,
    )
end

end # module MathArchetypes
