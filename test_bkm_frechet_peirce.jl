#!/usr/bin/env julia
"""
Numerical Verification Suite for:
  1. BKM Fréchet Hessian & Inverse-Differential Identity (D_H exp, D_rho log, D^2_H Psi)
  2. Peirce-Tower Pythagorean Split & Petz Monotonicity (3-shell -> 5-subshell)
  3. Pure-State Boundary Resolvent-Pole Scaling (epsilon^-1 diagonal & log(1/epsilon) cross-block)
  4. Positive-Cone Weyl-Gauge Scaling & Global AN/KAN Factorization

Tested on the live 60x60 40Ca-core 64Ge model:
  - Ge64_Ca40core_chiEFT.snt (N = 60 m-orbitals)
  - runs/64Ge/hfb_ca40_rho.jls (converged rank-24 HFB density projector)
"""

using Test
using LinearAlgebra
using Printf
using Serialization
using Random

BLAS.set_num_threads(1)

include(joinpath(@__DIR__, "snt_mscheme.jl"))

# ==============================================================================
# Core Quadrature, Divided-Difference, and Fréchet Derivative Primitives
# ==============================================================================

"""
    gauss_legendre_01(n::Int) -> (nodes, weights)

Golub-Welsch Gauss-Legendre quadrature nodes and weights on [0, 1].
"""
function gauss_legendre_01(n::Int)
    beta = [k / sqrt(4.0 * k^2 - 1.0) for k in 1:(n - 1)]
    J = SymTridiagonal(zeros(Float64, n), beta)
    F = eigen(J)
    nodes = 0.5 .* (F.values .+ 1.0)
    weights = F.vectors[1, :] .^ 2
    return nodes, weights
end

"""
    exp_divdiff(a::Float64, b::Float64) -> Float64

Exponential divided difference (exp(a) - exp(b)) / (a - b), with Taylor
stabilization around the midpoint when |a - b| < 1e-7.
"""
@inline function exp_divdiff(a::Float64, b::Float64)::Float64
    d = a - b
    if abs(d) < 1e-7
        m = 0.5 * (a + b)
        return exp(m) * (1.0 + d^2 / 24.0 + d^4 / 1920.0)
    else
        return (exp(a) - exp(b)) / d
    end
end

"""
    log_divdiff(p::Float64, q::Float64) -> Float64

Logarithmic divided difference (log(p) - log(q)) / (p - q) for p, q > 0,
with Taylor stabilization when |p - q| < 1e-7 * max(p, q).
Matches InfoGeometry.Analysis.logDividedDifference.
"""
@inline function log_divdiff(p::Float64, q::Float64)::Float64
    d = p - q
    if abs(d) < 1e-7 * max(p, q)
        m = 0.5 * (p + q)
        r = d / (2.0 * m)
        return (1.0 / m) * (1.0 + r^2 / 3.0 + r^4 / 5.0)
    else
        return (log(p) - log(q)) / d
    end
end

"""
    log_mean(p::Float64, q::Float64) -> Float64

Spectral logarithmic mean Lambda(p, q) = (p - q) / (log(p) - log(q)) = 1 / log_divdiff(p, q).
"""
@inline function log_mean(p::Float64, q::Float64)::Float64
    d = p - q
    if abs(d) < 1e-7 * max(p, q)
        m = 0.5 * (p + q)
        r = d / (2.0 * m)
        return m * (1.0 - r^2 / 3.0 - 4.0 * r^4 / 45.0)
    else
        return d / (log(p) - log(q))
    end
end

"""
    frechet_exp_spectral(H, X)

Spectral Daleckii-Krein Fréchet derivative D_H exp(X).
"""
function frechet_exp_spectral(H::AbstractMatrix, X::AbstractMatrix)
    F = eigen(Hermitian(0.5 .* (H .+ H')))
    h = real.(F.values)
    U = F.vectors
    Xt = U' * X * U
    n = length(h)
    D = similar(Xt)
    @inbounds for j in 1:n, i in 1:n
        D[i, j] = exp_divdiff(h[i], h[j]) * Xt[i, j]
    end
    res = U * D * U'
    return 0.5 .* (res .+ res')
end

"""
    frechet_exp_gl(H, X; nquad=64)

64-point Gauss-Legendre Duhamel integral int_0^1 exp((1-s)*H) * X * exp(s*H) ds.
"""
function frechet_exp_gl(H::AbstractMatrix, X::AbstractMatrix; nquad::Int=64)
    nodes, weights = gauss_legendre_01(nquad)
    Hm = Hermitian(0.5 .* (H .+ H'))
    acc = zeros(promote_type(eltype(H), eltype(X), Float64), size(H)...)
    for (s, w) in zip(nodes, weights)
        E_left = exp(Hermitian((1.0 - s) .* Matrix(Hm)))
        E_right = exp(Hermitian(s .* Matrix(Hm)))
        acc .+= w .* (E_left * X * E_right)
    end
    return 0.5 .* (acc .+ acc')
end

"""
    frechet_log_spectral(A, Y)

Spectral Daleckii-Krein Fréchet derivative D_A log(Y) for A > 0.
"""
function frechet_log_spectral(A::AbstractMatrix, Y::AbstractMatrix)
    F = eigen(Hermitian(0.5 .* (A .+ A')))
    lam = real.(F.values)
    @assert minimum(lam) > 0.0 "A must be strictly positive definite"
    U = F.vectors
    Yt = U' * Y * U
    n = length(lam)
    D = similar(Yt)
    @inbounds for j in 1:n, i in 1:n
        D[i, j] = log_divdiff(lam[i], lam[j]) * Yt[i, j]
    end
    res = U * D * U'
    return 0.5 .* (res .+ res')
end

"""
    frechet_log_gl(A, Y; tmin=-45.0, tmax=45.0, npanels=19, nquad=32)

Composite Gauss-Legendre quadrature for the resolvent integral
  D_A log(Y) = int_0^infty (A + sI)^-1 Y (A + sI)^-1 ds
             = int_{-infty}^{infty} e^t (A + e^t I)^-1 Y (A + e^t I)^-1 dt
over `npanels` log-spaced panels in [tmin, tmax] with `nquad` points per panel.
"""
function frechet_log_gl(A::AbstractMatrix, Y::AbstractMatrix;
                        tmin::Float64=-45.0, tmax::Float64=45.0,
                        npanels::Int=19, nquad::Int=32)
    nodes01, weights01 = gauss_legendre_01(nquad)
    Am = 0.5 .* (A .+ A')
    n = size(Am, 1)
    I_n = Matrix{Float64}(I, n, n)
    edges = range(tmin, tmax; length=npanels + 1)
    acc = zeros(promote_type(eltype(A), eltype(Y), Float64), n, n)

    for p in 1:npanels
        a = edges[p]
        b = edges[p + 1]
        len = b - a
        for (u, w) in zip(nodes01, weights01)
            t = a + len * u
            s = exp(t)
            wt = len * w * s
            C = cholesky(Hermitian(Am .+ s .* I_n))
            Z = C \ Y
            term = (C \ Z')'
            acc .+= wt .* term
        end
    end
    return 0.5 .* (acc .+ acc')
end

"""
    grad_Psi(H, X)

First-order directional derivative d/dt|_{t=0} log Tr(exp(H + t*X)) = Tr(exp(H) * X) / Tr(exp(H)).
"""
function grad_Psi(H::AbstractMatrix, X::AbstractMatrix)::Float64
    E = exp(Hermitian(0.5 .* (H .+ H')))
    return real(tr(E * X)) / real(tr(E))
end

"""
    D2_Psi_cs(H, X, Y; h=1e-30)

Complex-step second derivative D^2_H Psi(X, Y) for real symmetric H and Y.
"""
function D2_Psi_cs(H::AbstractMatrix{<:Real}, X::AbstractMatrix, Y::AbstractMatrix{<:Real};
                   h::Float64=1e-30)::Float64
    Hc = ComplexF64.(H) .+ (1im * h) .* ComplexF64.(Y)
    E = exp(Hc)
    val = tr(E * ComplexF64.(X)) / tr(E)
    return imag(val) / h
end

"""
    D2_Psi_fd4(H, X, Y; h=1e-3)

4th-order central finite difference of grad_Psi(H + t * Y, X) at t = 0.
"""
function D2_Psi_fd4(H::AbstractMatrix, X::AbstractMatrix, Y::AbstractMatrix; h::Float64=1e-3)::Float64
    g_m2 = grad_Psi(H .- 2h .* Y, X)
    g_m1 = grad_Psi(H .- h .* Y, X)
    g_p1 = grad_Psi(H .+ h .* Y, X)
    g_p2 = grad_Psi(H .+ 2h .* Y, X)
    return (-g_p2 + 8.0 * g_p1 - 8.0 * g_m1 + g_m2) / (12.0 * h)
end

"""
    D_H_normalized_exp(H, B)

Differential of the normalized Gibbs map H -> exp(H) / tr(exp(H)) along B.
"""
function D_H_normalized_exp(H::AbstractMatrix, B::AbstractMatrix)
    E = exp(Hermitian(0.5 .* (H .+ H')))
    Z = real(tr(E))
    dE = frechet_exp_spectral(H, B)
    return (dE .- (real(tr(E * B)) / Z) .* E) ./ Z
end

"""
    g_bkm_cov(rho, A, B)

BKM covariance (eta-coordinate) bilinear form on observables:
  g^BKM_cov_rho(A, B) = sum_{i,j} Lambda(rho_i, rho_j) conj((U' A U)_{ij}) (U' B U)_{ij}
                      = real(tr(A' * D_{log rho} exp(B))).
"""
function g_bkm_cov(rho::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix)::Float64
    F = eigen(Hermitian(0.5 .* (rho .+ rho')))
    lam = real.(F.values)
    @assert minimum(lam) > 0.0 "rho must be strictly positive definite"
    U = F.vectors
    At = U' * A * U
    Bt = U' * B * U
    n = length(lam)
    acc = 0.0
    @inbounds for j in 1:n, i in 1:n
        acc += log_mean(lam[i], lam[j]) * real(conj(At[i, j]) * Bt[i, j])
    end
    return acc
end

"""
    g_bkm_fisher(rho, U, V)

BKM quantum Fisher (theta-coordinate) metric on density perturbations:
  g^BKM_Fisher_rho(U, V) = real(tr(U' * D_rho log(V)))
                         = sum_{i,j} log_divdiff(rho_i, rho_j) conj((Q' U Q)_{ij}) (Q' V Q)_{ij}.
"""
function g_bkm_fisher(rho::AbstractMatrix, U::AbstractMatrix, V::AbstractMatrix)::Float64
    F = eigen(Hermitian(0.5 .* (rho .+ rho')))
    lam = real.(F.values)
    @assert minimum(lam) > 0.0 "rho must be strictly positive definite"
    Q = F.vectors
    Ut = Q' * U * Q
    Vt = Q' * V * Q
    n = length(lam)
    acc = 0.0
    @inbounds for j in 1:n, i in 1:n
        acc += log_divdiff(lam[i], lam[j]) * real(conj(Ut[i, j]) * Vt[i, j])
    end
    return acc
end

"""
    g_bkm_fisher_spectral(lam, Q, X)

Exact spectral-basis evaluation of g_bkm_fisher(Q * Diagonal(lam) * Q', X, X).
"""
function g_bkm_fisher_spectral(lam::AbstractVector{Float64}, Q::AbstractMatrix, X::AbstractMatrix)::Float64
    Xt = Q' * X * Q
    n = length(lam)
    acc = 0.0
    @inbounds for j in 1:n, i in 1:n
        acc += log_divdiff(lam[i], lam[j]) * abs2(Xt[i, j])
    end
    return acc
end

"""
    g_bkm_cov_uncentered(rho_tilde, X, Y)

Uncentered BKM bilinear form on the positive cone P_+:
  g_tilde^BKM_{rho_tilde}(X, Y) = int_0^1 tr(rho_tilde^s X' rho_tilde^(1-s) Y) ds.
"""
const g_bkm_cov_uncentered = g_bkm_cov

# ==============================================================================
# Live 64Ge (40Ca-core, N=60) Physics Helpers
# ==============================================================================

function build_Jx_matrix(data)
    N = length(data.morbs)
    Jx = zeros(Float64, N, N)
    for p in 1:N, q in 1:N
        mp = data.morbs[p]; mq = data.morbs[q]
        mp.orbit != mq.orbit && continue
        if mp.m2 == mq.m2 + 2
            Jx[p, q] = 0.25 * sqrt(Float64(mq.j2 * (mq.j2 + 2) - mq.m2 * (mq.m2 + 2)))
        elseif mp.m2 + 2 == mq.m2
            Jx[p, q] = 0.25 * sqrt(Float64(mp.j2 * (mp.j2 + 2) - mp.m2 * (mp.m2 + 2)))
        end
    end
    return 0.5 .* (Jx .+ Jx')
end

function build_octupole_coupling(data)
    N = length(data.morbs)
    O = zeros(Float64, N, N)
    for p in 1:N, q in 1:N
        mp = data.morbs[p]; mq = data.morbs[q]
        op = data.orbits[mp.orbit]; oq = data.orbits[mq.orbit]
        # Connect odd-parity fp shells to even-parity 0g9/2 shell (|Delta m| <= 3)
        if (op.l % 2) != (oq.l % 2) && mp.tz == mq.tz
            dm = abs(mp.m2 - mq.m2)
            if dm <= 6
                val = 1.0 / (1.0 + 0.5 * dm)
                O[p, q] = val
            end
        end
    end
    return 0.5 .* (O .+ O')
end

function peirce_pinch(projectors::Tuple{Vararg{AbstractMatrix}}, A::AbstractMatrix)
    acc = zeros(promote_type(Float64, eltype(A)), size(A)...)
    for P in projectors
        acc .+= P * A * P
    end
    return 0.5 .* (acc .+ acc')
end

# ==============================================================================
# Load Live 64Ge (40Ca-core, N = 60) Operators & Converged Density
# ==============================================================================

const SNT_PATH = joinpath(@__DIR__, "Ge64_Ca40core_chiEFT.snt")
const RHO_PATH = joinpath(@__DIR__, "runs", "64Ge", "hfb_ca40_rho.jls")

data = load_snt_mscheme(SNT_PATH; A_target=64)
const d = length(data.morbs)
@assert d == 60 "Expected N = 60 m-orbitals for 40Ca-core 64Ge, got $d"

R_pure_raw = Matrix{Float64}(deserialize(RHO_PATH))
const R_pure = 0.5 .* (R_pure_raw .+ R_pure_raw')
@assert size(R_pure) == (d, d)

V_hf_mat = reshape(permutedims(data.V, (1, 3, 4, 2)), d * d, d * d)
Gamma_mf = reshape(V_hf_mat * vec(R_pure'), d, d)
Gamma_mf = 0.5 .* (Gamma_mf .+ Gamma_mf')
const H_MF = 0.5 .* ((Matrix(Diagonal(data.spe)) .+ Gamma_mf) .+
                     (Matrix(Diagonal(data.spe)) .+ Gamma_mf)')

const Jx_mat = build_Jx_matrix(data)
const O_oct = build_octupole_coupling(data)
const I_d = Matrix{Float64}(I, d, d)

const beta = 0.05
const H0 = -beta .* H_MF
const rho_tilde = let E = exp(Hermitian(H0)); 0.5 .* (E .+ E') end
const Z_tilde = real(tr(rho_tilde))
const rho = rho_tilde ./ Z_tilde

# Normalized Hermitian tangent observables
const X = let M = H_MF .+ Jx_mat; M ./ norm(M) end
const Y = let M = Gamma_mf .+ 0.5 .* Matrix(Diagonal(data.spe)) .+ 1.5 .* Jx_mat; M ./ norm(M) end
const X_perp = X .- real(tr(rho * X)) .* I_d
const Y_perp = Y .- real(tr(rho * Y)) .* I_d

@printf("================================================================================\n")
@printf("  64Ge (40Ca-core, N = %d) BKM Fréchet / Peirce / Pole / Weyl-AN Verification\n", d)
@printf("================================================================================\n")
@printf("  Tr(R_pure) = %.12f, ||R_pure^2 - R_pure||_F = %.3e\n", tr(R_pure), norm(R_pure^2 - R_pure))
@printf("  rho_tilde = exp(-%.2f H_MF): Tr = %.6f, cond = %.4f\n",
        beta, Z_tilde, maximum(eigvals(Hermitian(rho_tilde))) / minimum(eigvals(Hermitian(rho_tilde))))

# ==============================================================================
# Test Suites
# ==============================================================================

@testset "64Ge BKM Fréchet, Peirce Tower, Pure-State Pole & Weyl-AN Suite" begin

    @testset "Suite 1: Fréchet Hessian & Inverse-Differential Identity (< 1e-12)" begin
        d_exp_spec = frechet_exp_spectral(H0, X)
        d_exp_gl   = frechet_exp_gl(H0, X; nquad=64)
        err_exp_spec_gl = norm(d_exp_spec - d_exp_gl)

        d_log_spec = frechet_log_spectral(rho_tilde, Y)
        d_log_gl   = frechet_log_gl(rho_tilde, Y; tmin=-45.0, tmax=45.0, npanels=19, nquad=32)
        err_log_spec_gl = norm(d_log_spec - d_log_gl)

        d_log_of_exp = frechet_log_gl(rho_tilde, d_exp_gl; tmin=-45.0, tmax=45.0, npanels=19, nquad=32)
        err_inv_left = norm(d_log_of_exp - X)

        d_exp_of_log = frechet_exp_spectral(H0, d_log_spec)
        err_inv_right = norm(d_exp_of_log - Y)

        d2_cs  = D2_Psi_cs(H0, X, Y; h=1e-30)
        d2_fd4 = D2_Psi_fd4(H0, X, Y; h=1e-3)
        g_cov_perp = g_bkm_cov(rho, X_perp, Y_perp)
        d_norm_exp_Y = D_H_normalized_exp(H0, Y)
        g_cov_from_norm_exp = real(tr(X_perp' * d_norm_exp_Y))

        err_hess_cs       = abs(d2_cs - g_cov_perp)
        err_hess_fd4      = abs(d2_fd4 - g_cov_perp)
        err_cov_norm_exp  = abs(g_cov_from_norm_exp - g_cov_perp)

        U_tan = d_exp_spec
        V_tan = frechet_exp_spectral(H0, Y)
        err_dual_fisher = abs(real(tr(U_tan' * frechet_log_spectral(rho, V_tan))) -
                              g_bkm_fisher(rho, U_tan, V_tan))
        d_norm_exp_X = D_H_normalized_exp(H0, X)
        err_dual_inv = abs(g_bkm_fisher(rho, d_norm_exp_X, d_norm_exp_Y) - g_cov_perp)

        @printf("\n[Suite 1 Residuals]\n")
        @printf("  ||D_H exp (spec - GL64)||_F            = %.3e\n", err_exp_spec_gl)
        @printf("  ||D_rho~ log (spec - GL19x32)||_F      = %.3e\n", err_log_spec_gl)
        @printf("  ||D_rho~ log(D_H exp(X)) - X||_F       = %.3e\n", err_inv_left)
        @printf("  ||D_H exp(D_rho~ log(Y)) - Y||_F       = %.3e\n", err_inv_right)
        @printf("  |D2_Psi_cs - g_bkm_cov(X_perp,Y_perp)| = %.3e\n", err_hess_cs)
        @printf("  |D2_Psi_fd4 - g_bkm_cov|               = %.3e\n", err_hess_fd4)
        @printf("  |tr(X_perp' D_norm_exp Y) - g_cov|     = %.3e\n", err_cov_norm_exp)
        @printf("  |tr(U' D_rho log(V)) - g_fisher(U,V)|  = %.3e\n", err_dual_fisher)
        @printf("  |g_fisher(D_norm X, D_norm Y) - g_cov| = %.3e\n", err_dual_inv)

        @test err_exp_spec_gl < 1e-12
        @test err_log_spec_gl < 1e-12
        @test err_inv_left < 1e-12
        @test err_inv_right < 1e-12
        @test err_hess_cs < 1e-12
        @test err_hess_fd4 < 1e-12
        @test err_cov_norm_exp < 1e-12
        @test err_dual_fisher < 1e-12
        @test err_dual_inv < 1e-12
    end

    @testset "Suite 2: Peirce-Tower Pythagorean Split & Petz Contraction (< 1e-12)" begin
        P_0f72 = zeros(Float64, d, d)
        P_1p32 = zeros(Float64, d, d)
        P_0f52 = zeros(Float64, d, d)
        P_1p12 = zeros(Float64, d, d)
        P_0g92 = zeros(Float64, d, d)

        for m in data.morbs
            i = m.idx
            orb = data.orbits[m.orbit]
            if orb.l == 3 && orb.j2 == 7
                P_0f72[i, i] = 1.0
            elseif orb.l == 1 && orb.j2 == 3
                P_1p32[i, i] = 1.0
            elseif orb.l == 3 && orb.j2 == 5
                P_0f52[i, i] = 1.0
            elseif orb.l == 1 && orb.j2 == 1
                P_1p12[i, i] = 1.0
            elseif orb.l == 4 && orb.j2 == 9
                P_0g92[i, i] = 1.0
            else
                error("Unexpected orbital (l=$(orb.l), j2=$(orb.j2)) at index $i")
            end
        end
        P_fp = P_1p32 .+ P_0f52 .+ P_1p12

        # Cross-check exact index ranges 1:16 | 17:24 | 25:36 | 37:40 | 41:60
        @test diag(P_0f72) == Float64.(1:d .∈ Ref(1:16))
        @test diag(P_1p32) == Float64.(1:d .∈ Ref(17:24))
        @test diag(P_0f52) == Float64.(1:d .∈ Ref(25:36))
        @test diag(P_1p12) == Float64.(1:d .∈ Ref(37:40))
        @test diag(P_0g92) == Float64.(1:d .∈ Ref(41:60))

        P_3shell = (P_0f72, P_fp, P_0g92)
        P_5sub   = (P_0f72, P_1p32, P_0f52, P_1p12, P_0g92)

        # Completeness, idempotency, orthogonality, Refines absorption
        @test norm(sum(P_3shell) - I_d) < 1e-13
        @test norm(sum(P_5sub) - I_d) < 1e-13
        for P in (P_3shell..., P_5sub...)
            @test norm(P * P - P) < 1e-13
        end
        for a in eachindex(P_3shell), b in eachindex(P_3shell)
            a != b && @test norm(P_3shell[a] * P_3shell[b]) < 1e-13
        end
        for a in eachindex(P_5sub), b in eachindex(P_5sub)
            a != b && @test norm(P_5sub[a] * P_5sub[b]) < 1e-13
        end
        @test norm(P_fp * P_1p32 - P_1p32) < 1e-13
        @test norm(P_fp * P_0f52 - P_0f52) < 1e-13
        @test norm(P_fp * P_1p12 - P_1p12) < 1e-13
        @test norm(P_0f72 * P_1p32) < 1e-13
        @test norm(P_0g92 * P_1p32) < 1e-13

        # Subshell-commuting faithful density state rho_tower
        H_tower = -beta .* peirce_pinch(P_5sub, H_MF)
        rho_tower_tilde = let E = exp(Hermitian(H_tower)); 0.5 .* (E .+ E') end
        rho_tower = rho_tower_tilde ./ real(tr(rho_tower_tilde))
        for P in (P_3shell..., P_5sub...)
            @test norm(rho_tower * P - P * rho_tower) < 1e-14
        end

        # Full non-commuting tangent operator with inter-shell & intra-fp couplings
        X_full = let M = H_MF .+ Jx_mat .+ 2.0 .* O_oct; M ./ norm(M) end
        @test norm(P_0f72 * X_full * P_fp) > 1e-2
        @test norm(P_1p32 * X_full * P_0f52) > 1e-2
        @test norm(P_fp   * X_full * P_0g92) > 1e-2

        E3(A) = peirce_pinch(P_3shell, A)
        E5(A) = peirce_pinch(P_5sub, A)
        X_3 = E3(X_full)
        X_5 = E5(X_full)

        # Martingale identities
        err_mart_53 = norm(E5(X_3) - X_5)
        err_mart_35 = norm(E3(X_5) - X_5)
        @test err_mart_53 < 1e-13
        @test err_mart_35 < 1e-13

        @printf("\n[Suite 2 Residuals & Petz Monotonicity]\n")
        @printf("  Martingale ||E5(E3(X)) - E5(X)||_F = %.3e, ||E3(E5(X)) - E5(X)||_F = %.3e\n",
                err_mart_53, err_mart_35)

        for (label, gfn) in (("g_bkm_fisher", g_bkm_fisher), ("g_bkm_cov", g_bkm_cov))
            g_X  = gfn(rho_tower, X_full, X_full)
            g_3  = gfn(rho_tower, X_3, X_3)
            g_3p = gfn(rho_tower, X_full - X_3, X_full - X_3)
            g_5  = gfn(rho_tower, X_5, X_5)
            g_5p = gfn(rho_tower, X_full - X_5, X_full - X_5)

            pyth_3 = abs(g_X - (g_3 + g_3p))
            pyth_5 = abs(g_X - (g_5 + g_5p))
            @printf("  %-13s: g(E5)=%.8f < g(E3)=%.8f < g(X)=%.8f | pyth_3=%.3e, pyth_5=%.3e\n",
                    label, g_5, g_3, g_X, pyth_3, pyth_5)

            @test pyth_3 < 1e-12
            @test pyth_5 < 1e-12
            @test g_5 <= g_3 + 1e-13
            @test g_3 <= g_X + 1e-13
            @test g_5 < g_3
            @test g_3 < g_X
        end
    end

    @testset "Suite 3: Pure-State Boundary Scaling (eps in {1e-2, 1e-4, 1e-6, 1e-8})" begin
        r = 24
        F_pure = eigen(Hermitian(R_pure))
        perm = sortperm(real.(F_pure.values); rev=true)
        occ = perm[1:r]
        ker = perm[(r + 1):d]
        U_occ = F_pure.vectors[:, occ]
        U_ker = F_pure.vectors[:, ker]
        R_pure_proj = let R = U_occ * U_occ'; 0.5 .* (R .+ R') end

        err_proj = norm(R_pure - R_pure_proj)
        @test err_proj < 1e-12
        rho_0 = R_pure_proj ./ r

        # Normalized Hermitian tangent vectors in ker(R_pure_proj) and cross(im, ker)
        M_ker = let M = U_ker' * H_MF * U_ker; 0.5 .* (M .+ M') end
        X_diag0 = let M = U_ker * M_ker * U_ker'; M = 0.5 .* (M .+ M'); M ./ norm(M) end

        M_cross = U_occ' * (H_MF .+ Jx_mat) * U_ker
        X_cross = let M = U_occ * M_cross * U_ker' .+ U_ker * M_cross' * U_occ'
            M = 0.5 .* (M .+ M')
            M ./ norm(M)
        end

        @test norm(U_occ' * X_diag0 * U_occ) < 1e-14
        @test norm(U_occ' * X_diag0 * U_ker) < 1e-14
        @test norm(U_occ' * X_cross * U_occ) < 1e-14
        @test norm(U_ker' * X_cross * U_ker) < 1e-14

        p_occ = 1.0 / r
        log_cross_analytic(p, eps) = (log((1.0 - eps) * p + eps / d) - log(eps / d)) / ((1.0 - eps) * p)

        @printf("\n[Suite 3 Pure-State Boundary Scaling]\n")
        @printf("  ||R_pure - R_pure_proj||_F = %.3e (r = %d, d = %d)\n", err_proj, r, d)

        for eps in (1e-2, 1e-4, 1e-6, 1e-8)
            lam_eps = zeros(Float64, d)
            lam_eps[occ] .= (1.0 - eps) * p_occ + eps / d
            lam_eps[ker] .= eps / d

            diag_spec = g_bkm_fisher_spectral(lam_eps, F_pure.vectors, X_diag0)
            diag_anal = d / eps
            rel_diag_spec = abs(diag_spec - diag_anal) / diag_anal

            cross_spec = g_bkm_fisher_spectral(lam_eps, F_pure.vectors, X_cross)
            cross_anal = log_cross_analytic(p_occ, eps)
            rel_cross_spec = abs(cross_spec - cross_anal) / cross_anal

            rho_eps = let M = (1.0 - eps) .* rho_0 .+ (eps / d) .* I_d; 0.5 .* (M .+ M') end
            diag_dense  = g_bkm_fisher(rho_eps, X_diag0, X_diag0)
            cross_dense = g_bkm_fisher(rho_eps, X_cross, X_cross)
            rel_diag_dense  = abs(diag_dense - diag_anal) / diag_anal
            rel_cross_dense = abs(cross_dense - cross_anal) / cross_anal

            @printf("  eps=%.0e | diag=%.4e (spec=%.2e, dense=%.2e) | cross=%.4f (spec=%.2e, dense=%.2e)\n",
                    eps, diag_anal, rel_diag_spec, rel_diag_dense, cross_anal, rel_cross_spec, rel_cross_dense)

            @test rel_diag_spec < 1e-12
            @test rel_cross_spec < 1e-12
            @test rel_diag_dense < 1e-6
            @test rel_cross_dense < 1e-6
        end
    end

    @testset "Suite 4: Positive-Cone Weyl-Gauge Scaling & Global AN Factorization" begin
        # 4a. Global AN Cholesky / Iwasawa factorization
        U_chol = Matrix(cholesky(Hermitian(rho_tilde)).U)
        A_an = Diagonal(real.(diag(U_chol)))
        N_an = inv(A_an) * U_chol

        rng = MersenneTwister(20261217)
        K_u = Matrix(qr(randn(rng, ComplexF64, d, d)).Q)
        g_kan = K_u * A_an * N_an

        err_kan_an   = norm(g_kan' * g_kan - N_an' * (A_an * A_an) * N_an) / norm(rho_tilde)
        err_kan_rho  = norm(g_kan' * g_kan - rho_tilde) / norm(rho_tilde)
        err_K_unit   = norm(K_u' * K_u - I_d)
        err_N_diag   = norm(diag(N_an) .- 1.0)
        err_N_tri    = norm(tril(N_an, -1))

        @test err_kan_an < 1e-14
        @test err_kan_rho < 1e-14
        @test err_K_unit < 1e-14
        @test err_N_diag < 1e-14
        @test err_N_tri < 1e-14

        @printf("\n[Suite 4 Positive-Cone Weyl Gauge & Global AN Factorization]\n")
        @printf("  AN/KAN errs: rel(g'g, N'A^2N)=%.3e, rel(g'g, rho~)=%.3e, ||K'K-I||=%.3e, ||diag(N)-1||=%.3e\n",
                err_kan_an, err_kan_rho, err_K_unit, err_N_diag)

        # Tangent velocities for affine-invariant metric (V_k = D_H exp(X_k))
        V1 = frechet_exp_spectral(H0, X)
        V2 = frechet_exp_spectral(H0, Y)
        rho_tilde_inv = inv(Hermitian(rho_tilde))
        g_ai_base = real(tr(rho_tilde_inv * V1 * rho_tilde_inv * V2))
        g_bkm_uncent_base = g_bkm_cov_uncentered(rho_tilde, X, Y)

        phis = (-0.7, 0.3, 1.4)
        for phi in phis
            s_phi = exp(phi)
            # AN Weyl covariance under A -> exp(phi/2) * A
            A_phi = exp(0.5 * phi) * A_an
            g_phi = K_u * A_phi * N_an
            err_an_weyl = norm(g_phi' * g_phi - s_phi .* (N_an' * (A_an * A_an) * N_an)) / norm(s_phi .* rho_tilde)
            @test err_an_weyl < 1e-14

            # Generator-shift Weyl covariance H -> H + phi * I
            rho_shift = exp(Hermitian(H0 .+ phi .* I_d))
            err_gen_shift = norm(rho_shift - s_phi .* rho_tilde) / norm(s_phi .* rho_tilde)
            @test err_gen_shift < 1e-14

            # Uncentered BKM Weyl weight +1
            rho_tilde_phi = s_phi .* rho_tilde
            g_bkm_phi = g_bkm_cov_uncentered(rho_tilde_phi, X, Y)
            err_bkm_w1 = abs(g_bkm_phi - s_phi * g_bkm_uncent_base) / abs(s_phi * g_bkm_uncent_base)
            @test err_bkm_w1 < 1e-13

            # Affine-invariant metric Weyl weight 0
            V1_phi = s_phi .* V1
            V2_phi = s_phi .* V2
            rho_phi_inv = inv(Hermitian(rho_tilde_phi))
            g_ai_phi = real(tr(rho_phi_inv * V1_phi * rho_phi_inv * V2_phi))
            err_ai_w0 = abs(g_ai_phi - g_ai_base)
            @test err_ai_w0 < 1e-13

            @printf("  phi=%+4.1f | AN_weyl=%.2e | gen_shift=%.2e | BKM_w1=%.2e | AI_w0=%.2e\n",
                    phi, err_an_weyl, err_gen_shift, err_bkm_w1, err_ai_w0)
        end

        # Horizontal projection recovery & Weyl-ray orthogonality
        X_h = X .- (real(tr(rho_tilde * X)) / Z_tilde) .* I_d
        Y_h = Y .- (real(tr(rho_tilde * Y)) / Z_tilde) .* I_d
        @test norm(X_h - X_perp) < 1e-14
        @test norm(Y_h - Y_perp) < 1e-14

        err_weyl_orthog = abs(g_bkm_cov_uncentered(rho_tilde, I_d, X_h))
        g_uncent_XX     = g_bkm_cov_uncentered(rho_tilde, X, X)
        g_uncent_XhXh   = g_bkm_cov_uncentered(rho_tilde, X_h, X_h)
        ray_term        = (real(tr(rho_tilde * X)) / Z_tilde)^2 * Z_tilde
        err_weyl_pyth   = abs(g_uncent_XX - (g_uncent_XhXh + ray_term))

        g_uncent_XhYh   = g_bkm_cov_uncentered(rho_tilde, X_h, Y_h)
        g_norm_XhYh     = g_bkm_cov(rho, X_h, Y_h)
        err_norm_recov  = abs(g_uncent_XhYh / Z_tilde - g_norm_XhYh)

        @printf("  Weyl ray orthog=%.3e | Weyl pyth=%.3e | Norm BKM recov=%.3e\n",
                err_weyl_orthog, err_weyl_pyth, err_norm_recov)

        @test err_weyl_orthog < 1e-13
        @test err_weyl_pyth < 1e-13
        @test err_norm_recov < 1e-13
    end
end
