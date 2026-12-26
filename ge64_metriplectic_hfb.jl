#!/usr/bin/env julia
# Structure-Preserving Lie-Algebraic Metriplectic HFB Solver on
# SO(2N)/U(N) (Pure) & Majorana Lie Algebra so(2N, R) (Mixed Interior Cone)
#
# Realizes the Majorana <-> Nambu isomorphism and Kubo-Mori-Bogoliubov (BKM)
# metriplectic geometry formalized in UnifiedKreinHFB/MetriplecticLieKuboMori.lean
# and UnifiedKreinHFB/DissipativeMajoranaKrein.lean for 64Ge (fp + g9/2):
#   1. Experiment 1 (Closed-System GENERIC): mixed Nambu state R0 (0 < R < I)
#      parameterized by K in so(2N, R) via R(K) = 1/2 (I + OmM (i tanh(K/2)) OmM').
#      Pure real Schur-basis BKM mobility J_K and Gram/Schur-complement constraint
#      projection conserve E_HFB, <Np>, <Nn>, Tr(R), Hermiticity, and PH symmetry
#      by construction while strictly increasing von Neumann entropy S(R).
#   2. Experiment 2 (Open-System Yrast Cascade): pure Majorana covariance
#      G in SO(2N) cap so(2N, R) (G^T = -G, G^2 = -I) evolved directly by real
#      orthogonal Lie-group / Cayley conjugation G <- Q_tot G Q_tot^T.
#   3. run_metriplectic_relaxation!: Spectral Peirce / Lie-algebraic solver in
#      so(2N, R) with optional constraint list (always including H_prime),
#      radiative congruence Q_step = exp(dt (B' + 0.5 gamma_rad [B_off, G(K)])),
#      and centralizer projection Pi_K[B'] for open occupation cooling.

using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "ge64_hfb_grassmann.jl"))
include(joinpath(@__DIR__, "peirce_projectors.jl"))

const HBAR_MEV_S = 6.582119569e-22

"""
Complex-capable HFB energy & generalized Hamiltonian evaluator preserving
E_hfb = E_sp + E_hf + E_pair, particle numbers, and H_gen.
"""
function eval_hfb_complex(R::AbstractMatrix{<:Number}, spe::Vector{Float64},
                          V_hf_mat::Matrix{Float64}, V_pair_mat::Matrix{Float64},
                          idx_p::Vector{Int}, idx_n::Vector{Int};
                          Np_target::Float64=4.0, Nn_target::Float64=4.0,
                          pen::Float64=25.0, mu_p::Float64=0.0, mu_n::Float64=0.0,
                          omega::Float64=0.0, Jx::Matrix{Float64}=zeros(Float64, length(spe), length(spe)),
                          g92_idx::Vector{Int}=Int[])
    N = length(spe)
    R_c = Matrix{ComplexF64}(R)
    rho = R_c[1:N, 1:N]
    kappa = R_c[1:N, (N+1):2N]

    Gamma = reshape(ComplexF64.(V_hf_mat) * vec(transpose(rho)), N, N)
    Gamma = 0.5 .* (Gamma .+ Gamma')

    Delta = 0.5 .* reshape(ComplexF64.(V_pair_mat) * vec(kappa), N, N)
    Delta = 0.5 .* (Delta .- transpose(Delta))

    E_sp = real(sum(spe[i] * rho[i, i] for i in 1:N))
    E_hf_int = 0.5 * real(sum(conj(rho) .* Gamma))
    E_pair = 0.5 * real(sum(conj(kappa) .* Delta))
    E_hfb = E_sp + E_hf_int + E_pair
    jx_exp = real(sum(ComplexF64.(Jx) .* rho))
    E_routh = E_hfb - omega * jx_exp

    Np = real(sum(rho[i, i] for i in idx_p))
    Nn = real(sum(rho[i, i] for i in idx_n))
    n_g92 = isempty(g92_idx) ? 0.0 : real(sum(rho[i, i] for i in g92_idx))

    h_bare = Matrix{ComplexF64}(Diagonal(spe)) .+ Gamma
    H_bare = zeros(ComplexF64, 2N, 2N)
    H_bare[1:N, 1:N] .= h_bare
    H_bare[1:N, (N+1):2N] .= Delta
    H_bare[(N+1):2N, 1:N] .= -conj.(Delta)
    H_bare[(N+1):2N, (N+1):2N] .= -conj.(h_bare)
    H_bare = 0.5 .* (H_bare .+ H_bare')

    mu_eff = zeros(Float64, N)
    mu_eff[idx_p] .= mu_p - pen * (Np - Np_target)
    mu_eff[idx_n] .= mu_n - pen * (Nn - Nn_target)
    h_eff = h_bare .- Matrix{ComplexF64}(Diagonal(mu_eff)) .- omega .* ComplexF64.(Jx)
    H_gen = zeros(ComplexF64, 2N, 2N)
    H_gen[1:N, 1:N] .= h_eff
    H_gen[1:N, (N+1):2N] .= Delta
    H_gen[(N+1):2N, 1:N] .= -conj.(Delta)
    H_gen[(N+1):2N, (N+1):2N] .= -conj.(h_eff)
    H_gen = 0.5 .* (H_gen .+ H_gen')

    return (E_hfb=E_hfb, E_routh=E_routh, jx_exp=jx_exp, Np=Np, Nn=Nn, n_g92=n_g92,
            H_bare=H_bare, H_gen=H_gen)
end

function build_ph_number_ops(N::Int, idx_p::Vector{Int}, idx_n::Vector{Int})
    Op_p = zeros(ComplexF64, 2N, 2N)
    Op_n = zeros(ComplexF64, 2N, 2N)
    for i in idx_p
        Op_p[i, i] = 1.0
        Op_p[N + i, N + i] = -1.0
    end
    for i in idx_n
        Op_n[i, i] = 1.0
        Op_n[N + i, N + i] = -1.0
    end
    return Op_p, Op_n
end

# =============================================================================
# Majorana Lie-Algebraic Parameterization & Real Schur-Basis BKM Mobility
# =============================================================================

"""
    majorana_to_nambu_matrix(N::Int)

Unitary Majorana-to-Nambu transform
`Ω_M = (1 / √2) [I_N  i I_N; I_N  -i I_N]`.
"""
function majorana_to_nambu_matrix(N::Int)
    IN = Matrix{ComplexF64}(I, N, N)
    return (1.0 / sqrt(2.0)) .* [IN (1im .* IN); IN (-1im .* IN)]
end

"""
    majorana_skew_to_nambu(B::AbstractMatrix{<:Real}; OmM=nothing)

Bijection `so(2N, R) -> k_PH`: `X = Ω_M (i B) Ω_M†` is Hermitian and
particle-hole-odd (`Σ_x conj(X) Σ_x = -X`).
"""
function majorana_skew_to_nambu(B::AbstractMatrix{<:Real};
                                OmM::Union{Nothing, Matrix{ComplexF64}}=nothing)
    N2 = size(B, 1)
    @assert size(B, 2) == N2 && iseven(N2)
    O = OmM === nothing ? majorana_to_nambu_matrix(N2 ÷ 2) : OmM
    return O * (1im .* ComplexF64.(B)) * O'
end

"""
    nambu_to_majorana_skew(X::AbstractMatrix{<:Number}; OmM=nothing)

Inverse bijection `k_PH -> so(2N, R)`: `B = -i Ω_M† X Ω_M` (real skew-symmetric).
"""
function nambu_to_majorana_skew(X::AbstractMatrix{<:Number};
                                OmM::Union{Nothing, Matrix{ComplexF64}}=nothing)
    N2 = size(X, 1)
    @assert size(X, 2) == N2 && iseven(N2)
    O = OmM === nothing ? majorana_to_nambu_matrix(N2 ÷ 2) : OmM
    B_raw = real.(-1im .* (O' * ComplexF64.(X) * O))
    return 0.5 .* (B_raw .- B_raw')
end

"""
    nambu_of_majorana_cov(G::AbstractMatrix{<:Real}; OmM=nothing)

Constructs the complex Nambu density `R(G) = 1/2 (I_{2N} + Ω_M (i G) Ω_M†)`
from a real skew-symmetric Majorana covariance `G ∈ so(2N, R)`.
Hermiticity, particle-hole complementarity, and `Tr(R) = N` hold by construction.
"""
function nambu_of_majorana_cov(G::AbstractMatrix{<:Real};
                               OmM::Union{Nothing, Matrix{ComplexF64}}=nothing)
    N2 = size(G, 1)
    @assert size(G, 2) == N2 && iseven(N2)
    O = OmM === nothing ? majorana_to_nambu_matrix(N2 ÷ 2) : OmM
    I2N = Matrix{ComplexF64}(I, N2, N2)
    return 0.5 .* (I2N .+ O * (1im .* ComplexF64.(G)) * O')
end

"""
    majorana_cov_of_nambu(R::AbstractMatrix{<:Number}; OmM=nothing)

Extracts the real skew-symmetric Majorana covariance `G = -i Ω_M† (2 R - I) Ω_M`.
"""
function majorana_cov_of_nambu(R::AbstractMatrix{<:Number};
                               OmM::Union{Nothing, Matrix{ComplexF64}}=nothing)
    N2 = size(R, 1)
    @assert size(R, 2) == N2 && iseven(N2)
    I2N = Matrix{ComplexF64}(I, N2, N2)
    return nambu_to_majorana_skew(2.0 .* ComplexF64.(R) .- I2N; OmM=OmM)
end

@inline function _fermi_sigmoid(x::Float64)
    return x >= 0.0 ? 1.0 / (1.0 + exp(-x)) : exp(x) / (1.0 + exp(x))
end

@inline function _divdiff_fermi_sigmoid(x::Float64, y::Float64)
    d = x - y
    if abs(d) < 1e-6
        s = _fermi_sigmoid(0.5 * (x + y))
        return s * (1.0 - s) * (1.0 + (d * d / 24.0) * (1.0 - 6.0 * s + 6.0 * s * s))
    end
    return (_fermi_sigmoid(x) - _fermi_sigmoid(y)) / d
end

"""
    majorana_schur_blocks(K::Matrix{Float64})

Real Schur decomposition `K = Q T Q^T` of `K ∈ so(2N, R)` together with the
parsed `2x2` skew blocks `(ra, theta)` (and `1x1` zero blocks if present).
"""
function majorana_schur_blocks(K::Matrix{Float64})
    n = size(K, 1)
    S = schur(K)
    Q = S.Z
    T = S.T
    blocks = Tuple{UnitRange{Int}, Float64}[]
    k = 1
    while k <= n
        if k < n && abs(T[k + 1, k]) > 0.0
            th = 0.5 * (T[k, k + 1] - T[k + 1, k])
            push!(blocks, (k:(k + 1), th))
            k += 2
        else
            push!(blocks, (k:k, 0.0))
            k += 1
        end
    end
    return (Q=Q, blocks=blocks)
end

function majorana_tanh_cov_from_schur(sc)
    Q = sc.Q
    n = size(Q, 1)
    TG = zeros(Float64, n, n)
    for (ra, th) in sc.blocks
        if length(ra) == 2
            g = tanh(0.5 * th)
            i1, i2 = first(ra), last(ra)
            TG[i1, i2] = g
            TG[i2, i1] = -g
        end
    end
    return Q * TG * Q'
end

majorana_tanh_cov(K::Matrix{Float64}) = majorana_tanh_cov_from_schur(majorana_schur_blocks(K))

function nambu_from_majorana_log(K::Matrix{Float64};
                                 OmM::Union{Nothing, Matrix{ComplexF64}}=nothing)
    sc = majorana_schur_blocks(K)
    G = majorana_tanh_cov_from_schur(sc)
    R = nambu_of_majorana_cov(G; OmM=OmM)
    return (R=R, G=G, sc=sc)
end

"""
    majorana_log_of_cov(G::Matrix{Float64})

Inverse of `G(K) = tanh(K/2)` for strict interior covariance `||G||_2 < 1`:
maps each `2x2` Schur block angle `g_m ∈ (-1, 1)` to `θ_m = 2 atanh(g_m)`.
"""
function majorana_log_of_cov(G::Matrix{Float64})
    sc = majorana_schur_blocks(G)
    Q = sc.Q
    n = size(Q, 1)
    TK = zeros(Float64, n, n)
    for (ra, gm) in sc.blocks
        if length(ra) == 2
            abs(gm) < 1.0 || throw(DomainError(gm, "Majorana covariance eigenvalue reached ±1 (pure boundary)"))
            th = 2.0 * atanh(gm)
            i1, i2 = first(ra), last(ra)
            TK[i1, i2] = th
            TK[i2, i1] = -th
        end
    end
    return Q * TK * Q'
end

function majorana_log_of_nambu(R::AbstractMatrix{<:Number};
                               OmM::Union{Nothing, Matrix{ComplexF64}}=nothing)
    G = majorana_cov_of_nambu(R; OmM=OmM)
    return majorana_log_of_cov(G)
end

"""
    bkm_mobility_schur(sc, X::Matrix{Float64})

Exact Kubo-Mori-Bogoliubov (BKM) Fréchet mobility `J_K[X] ∈ so(2N, R)` evaluated
in the pure real Schur basis `Q ∈ O(2N, R)` of `K` with zero complex roundoff:
for each `(2x2) x (2x2)` block `B = (Q^T X Q)[ra, rb]`,
`Y_ab = c_diff(θ_a, θ_b) B_+ + c_sum(θ_a, θ_b) B_-`.
"""
function bkm_mobility_schur(sc, X::Matrix{Float64})
    Q = sc.Q
    n = size(Q, 1)
    Xt = Q' * X * Q
    Yt = zeros(Float64, n, n)
    for (ra, tha) in sc.blocks, (rb, thb) in sc.blocks
        if length(ra) == 2 && length(rb) == 2
            i1, i2 = first(ra), last(ra)
            j1, j2 = first(rb), last(rb)
            b11 = Xt[i1, j1]
            b12 = Xt[i1, j2]
            b21 = Xt[i2, j1]
            b22 = Xt[i2, j2]
            cd = _divdiff_fermi_sigmoid(tha, thb)
            cs = _divdiff_fermi_sigmoid(tha, -thb)
            bp11 = 0.5 * (b11 + b22)
            bp12 = 0.5 * (b12 - b21)
            bm11 = 0.5 * (b11 - b22)
            bm12 = 0.5 * (b12 + b21)
            Yt[i1, j1] = cd * bp11 + cs * bm11
            Yt[i1, j2] = cd * bp12 + cs * bm12
            Yt[i2, j1] = -cd * bp12 + cs * bm12
            Yt[i2, j2] = cd * bp11 - cs * bm11
        else
            c = _divdiff_fermi_sigmoid(tha, thb)
            for i in ra, j in rb
                Yt[i, j] = c * Xt[i, j]
            end
        end
    end
    return Q * Yt * Q'
end

"""
    centralizer_project_schur(sc, B::Matrix{Float64}; tol=1e-10)

Projects `B ∈ so(2N, R)` onto the centralizer `{Y ∈ so(2N, R) | [K, Y] = 0}` in
the real Schur basis `Q` of `K`. On non-degenerate blocks, this preserves the
diagonal `2x2` skew blocks (`α̇_m = -γ_open ε_m`).
"""
function centralizer_project_schur(sc, B::Matrix{Float64}; tol::Float64=1e-10)
    Q = sc.Q
    n = size(Q, 1)
    Bt = Q' * B * Q
    Yt = zeros(Float64, n, n)
    for (ra, tha) in sc.blocks, (rb, thb) in sc.blocks
        if length(ra) == 2 && length(rb) == 2
            i1, i2 = first(ra), last(ra)
            j1, j2 = first(rb), last(rb)
            b11 = Bt[i1, j1]
            b12 = Bt[i1, j2]
            b21 = Bt[i2, j1]
            b22 = Bt[i2, j2]
            if abs(tha - thb) <= tol
                bp11 = 0.5 * (b11 + b22)
                bp12 = 0.5 * (b12 - b21)
                Yt[i1, j1] += bp11
                Yt[i1, j2] += bp12
                Yt[i2, j1] -= bp12
                Yt[i2, j2] += bp11
            end
            if abs(tha + thb) <= tol
                bm11 = 0.5 * (b11 - b22)
                bm12 = 0.5 * (b12 + b21)
                Yt[i1, j1] += bm11
                Yt[i1, j2] += bm12
                Yt[i2, j1] += bm12
                Yt[i2, j2] -= bm11
            end
        elseif abs(tha) <= tol && abs(thb) <= tol
            for i in ra, j in rb
                Yt[i, j] = Bt[i, j]
            end
        end
    end
    return Q * Yt * Q'
end

"""
    bkm_gram_project_flow(sc, K, B_constraints, gamma_metric)

Solves the positive-definite `m x m` Gram system
`G_{μν} = ⟨B_μ, J_K[B_ν]⟩_F`, `∑_ν G_{μν} λ_ν = ⟨B_μ, J_K[K]⟩_F`,
returning `dK_diss = -γ_metric (K - ∑_ν λ_ν B_ν) ∈ so(2N, R)`.
"""
function bkm_gram_project_flow(sc, K::Matrix{Float64},
                               B_constraints::Vector{Matrix{Float64}},
                               gamma_metric::Float64)
    m = length(B_constraints)
    if m == 0
        return (dK_diss=-gamma_metric .* K, K_perp=copy(K), lambda=Float64[])
    end
    JK = bkm_mobility_schur(sc, K)
    JB = [bkm_mobility_schur(sc, B) for B in B_constraints]
    G_gram = zeros(Float64, m, m)
    rhs = zeros(Float64, m)
    for mu in 1:m
        Bmu = B_constraints[mu]
        rhs[mu] = dot(Bmu, JK)
        for nu in mu:m
            val = dot(Bmu, JB[nu])
            G_gram[mu, nu] = val
            G_gram[nu, mu] = val
        end
    end
    lambda = pinv(G_gram; rtol=1e-12) * rhs
    K_perp = copy(K)
    for nu in 1:m
        K_perp .-= lambda[nu] .* B_constraints[nu]
    end
    return (dK_diss=-gamma_metric .* K_perp, K_perp=K_perp, lambda=lambda)
end

"""
    bkm_newton_manifold_project(K_trial, B_mats, C_mats, targets; OmM=nothing, max_iter=6, tol=1e-14)

Projects `K_trial ∈ so(2N, R)` onto the exact constraint manifold
`{K | Re(Tr(C_μ R(K))) = targets[μ]}` along `span(B_ν) ⊂ so(2N, R)` using
Newton iterations with the exact BKM Jacobian `G_{μν} = ⟨B_μ, J_K[B_ν]⟩_F`.
"""
function bkm_newton_manifold_project(K_trial::Matrix{Float64},
                                     B_mats::Vector{Matrix{Float64}},
                                     C_mats::Vector{Matrix{ComplexF64}},
                                     targets::Vector{Float64};
                                     OmM::Union{Nothing, Matrix{ComplexF64}}=nothing,
                                     max_iter::Int=6,
                                     tol::Float64=1e-14)
    isempty(B_mats) && return copy(K_trial)
    N2 = size(K_trial, 1)
    O = OmM === nothing ? majorana_to_nambu_matrix(N2 ÷ 2) : OmM
    K_proj = copy(K_trial)
    m = length(B_mats)
    for _ in 1:max_iter
        sc_t = majorana_schur_blocks(K_proj)
        R_t = nambu_of_majorana_cov(majorana_tanh_cov_from_schur(sc_t); OmM=O)
        res = Float64[real(tr(C_mats[mu] * R_t)) - targets[mu] for mu in 1:m]
        maximum(abs, res) <= tol && break
        JB = [bkm_mobility_schur(sc_t, B) for B in B_mats]
        G_jac = zeros(Float64, m, m)
        for mu in 1:m, nu in mu:m
            val = dot(B_mats[mu], JB[nu])
            G_jac[mu, nu] = val
            G_jac[nu, mu] = val
        end
        dl = pinv(G_jac; rtol=1e-12) * res
        for nu in 1:m
            K_proj .-= dl[nu] .* B_mats[nu]
        end
    end
    return K_proj
end

function von_neumann_entropy_nambu(R::AbstractMatrix{<:Number})
    vals = real.(eigvals(Hermitian(Matrix{ComplexF64}(R))))
    s = 0.0
    for p in vals
        if p > 0.0 && p < 1.0
            s -= p * log(p) + (1.0 - p) * log(1.0 - p)
        end
    end
    return s
end

function run_metriplectic_suite(; A_target::Int=TARGET_A, snt_path::String=SNT_PATH,
                                Np_target::Float64=Float64(Z_VAL),
                                Nn_target::Float64=Float64(N_VAL),
                                T_init::Float64=0.65)
    data = load_snt_mscheme(snt_path; A_target=A_target)
    N = length(data.morbs)
    N2 = 2 * N
    spe = data.spe
    V = data.V
    Jx = build_Jx_matrix(data)
    V_hf_mat = reshape(permutedims(V, (1, 3, 4, 2)), N * N, N * N)
    V_pair_mat = reshape(V, N * N, N * N)
    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]
    g92_idx = [m.idx for m in data.morbs if m.orbit in (4, 8)]
    I2N = Matrix{ComplexF64}(I, N2, N2)
    I2N_r = Matrix{Float64}(I, N2, N2)
    OmM = majorana_to_nambu_matrix(N)
    SigX = ComplexF64.([zeros(N, N) Matrix{Float64}(I, N, N); Matrix{Float64}(I, N, N) zeros(N, N)])
    Op_p, Op_n = build_ph_number_ops(N, idx_p, idx_n)
    B_p = nambu_to_majorana_skew(Op_p; OmM=OmM)
    B_n = nambu_to_majorana_skew(Op_n; OmM=OmM)
    PS = build_nuclear_peirce_system(data, Jx)
    println("Peirce projector system (Shell + Parity + Signature ±i) axioms verified (< 1e-12).")

    println("Generating cranked HFB seed at ħω = 0.40 MeV...")
    crank = solve_hfb_grassmann(; max_iter=1500, tol=1e-7, break_parity=false,
                                omega=0.40, mu_init=(-3.0, -3.0), verbose=false,
                                A_target=A_target, snt_path=snt_path,
                                Np_target=Np_target, Nn_target=Nn_target)
    @printf("Cranked seed: E_HFB = %.5f MeV, <Jx> = %.4f ħ, <n(0g9/2)> = %.4f, ||Δ||_F = %.4f\n",
            crank.E_hfb, crank.jx_exp, crank.n_g92, crank.delta_norm)

    # =========================================================================
    # EXPERIMENT 1: Closed-System GENERIC Laws on Mixed Nambu State (0 < R < I)
    # =========================================================================
    println("\n==========================================================================================")
    println("  EXPERIMENT 1: Closed-System GENERIC Flow (Lie-Algebraic BKM Metric, γ_open = 0)")
    println("==========================================================================================")
    st_crank = eval_hfb_complex(ComplexF64.(crank.R), spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                                Np_target=Np_target, Nn_target=Nn_target,
                                mu_p=crank.mu[1], mu_n=crank.mu[2],
                                omega=0.40, Jx=Jx, g92_idx=g92_idx)
    K_thermal = -(1.0 / T_init) .* nambu_to_majorana_skew(st_crank.H_gen; OmM=OmM)
    # Note: Tr(Op_p R) = 2 <N_p> - |idx_p|, Tr(Op_n R) = 2 <N_n> - |idx_n|
    tr_Op_p = 2.0 * Np_target - Float64(length(idx_p))
    tr_Op_n = 2.0 * Nn_target - Float64(length(idx_n))
    K_cur = bkm_newton_manifold_project(K_thermal, [B_p, B_n], [Op_p, Op_n],
                                        [tr_Op_p, tr_Op_n]; OmM=OmM, max_iter=15)
    R_mix = nambu_from_majorana_log(K_cur; OmM=OmM).R

    # Check pure/spectral commutator obstruction theorem ([R, [R, gradS]] = 0)
    # Notice gradS(R_mix) = -A(K_cur) = -OmM (i K_cur) OmM'
    gradS0 = -majorana_skew_to_nambu(K_cur; OmM=OmM)
    comm1 = R_mix * gradS0 - gradS0 * R_mix
    double_comm = R_mix * comm1 - comm1 * R_mix
    @printf("Spectral Commutator Obstruction check: ||[R_mix, [R_mix, ∇S]]||_F = %.3e (== 0!)\n",
            norm(double_comm))

    st0 = eval_hfb_complex(R_mix, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                           Np_target=Np_target, Nn_target=Nn_target,
                           mu_p=crank.mu[1], mu_n=crank.mu[2], omega=0.0, Jx=Jx, g92_idx=g92_idx)
    E0 = st0.E_hfb
    S0 = von_neumann_entropy_nambu(R_mix)
    dt_closed = 0.015
    gamma_metric = 0.08
    S_prev = S0
    monotone_entropy = true
    max_dE = 0.0
    max_ph_err = 0.0
    max_herm_err = 0.0
    max_dNp = 0.0
    max_dNn = 0.0

    function exp1_bare_generator(K_state::Matrix{Float64})
        res_K = nambu_from_majorana_log(K_state; OmM=OmM)
        st_K = eval_hfb_complex(res_K.R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                                Np_target=Np_target, Nn_target=Nn_target,
                                mu_p=0.0, mu_n=0.0, omega=0.0, Jx=Jx, g92_idx=g92_idx)
        B_bare = nambu_to_majorana_skew(st_K.H_bare; OmM=OmM)
        return (B_bare=B_bare, sc=res_K.sc, R=res_K.R, st=st_K)
    end

    function exp1_rev_step(K_state::Matrix{Float64}, h::Float64)
        g0 = exp1_bare_generator(K_state)
        Q_half = exp((0.5 * h) .* g0.B_bare)
        K_mid = Q_half * K_state * Q_half'
        g_mid = exp1_bare_generator(K_mid)
        Q_rev = exp(h .* g_mid.B_bare)
        return Q_rev * K_state * Q_rev'
    end

    function exp1_diss_rhs(K_state::Matrix{Float64})
        g_K = exp1_bare_generator(K_state)
        return bkm_gram_project_flow(g_K.sc, K_state, [g_K.B_bare, B_p, B_n], gamma_metric).dK_diss
    end

    println("  Step │  E_HFB (MeV) │   ΔE_HFB   │  S_ent (nat) │   ΔS_step  │ <Np> / <Nn> │ ||ΣₓR*Σₓ-(I-R)||")
    println("  ─────┼──────────────┼────────────┼──────────────┼────────────┼─────────────┼─────────────────")
    for step in 0:60
        res_cur = nambu_from_majorana_log(K_cur; OmM=OmM)
        R_cur = res_cur.R
        st = eval_hfb_complex(R_cur, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                              Np_target=Np_target, Nn_target=Nn_target,
                              mu_p=0.0, mu_n=0.0, omega=0.0, Jx=Jx, g92_idx=g92_idx)
        S_cur = von_neumann_entropy_nambu(R_cur)
        dS = S_cur - S_prev
        if step > 0 && dS < -1e-12
            monotone_entropy = false
        end
        dE = st.E_hfb - E0
        max_dE = max(max_dE, abs(dE))
        max_dNp = max(max_dNp, abs(st.Np - Np_target))
        max_dNn = max(max_dNn, abs(st.Nn - Nn_target))
        ph_err = norm(SigX * conj.(R_cur) * SigX .- (I2N .- R_cur))
        herm_err = norm(R_cur .- R_cur')
        max_ph_err = max(max_ph_err, ph_err)
        max_herm_err = max(max_herm_err, herm_err)

        if step % 10 == 0
            @printf("  %4d │ %12.6f │ %+10.2e │ %12.6f │ %+10.3e │ %.4f/%.4f │ %.3e\n",
                    step, st.E_hfb, dE, S_cur, dS, st.Np, st.Nn, ph_err)
        end
        S_prev = S_cur
        step == 60 && break

        # Symmetric Strang splitting: Rev(dt/2) ∘ Diss_Midpoint(dt) ∘ Rev(dt/2)
        K_1 = exp1_rev_step(K_cur, 0.5 * dt_closed)
        k1_d = exp1_diss_rhs(K_1)
        # 2-iteration implicit midpoint inside so(2N, R)
        K_next_d = K_1 .+ dt_closed .* exp1_diss_rhs(K_1 .+ (0.5 * dt_closed) .* k1_d)
        K_next_d = K_1 .+ dt_closed .* exp1_diss_rhs(0.5 .* (K_1 .+ K_next_d))
        K_cur = exp1_rev_step(K_next_d, 0.5 * dt_closed)
    end
    @printf("Summary Exp 1: max|ΔE_HFB| = %.3e MeV | max|ΔNp|=%.2e | max|ΔNn|=%.2e | max ph_err=%.2e | max herm_err=%.2e | ΔS_total = %+.6f nat | monotone = %s\n",
            max_dE, max_dNp, max_dNn, max_ph_err, max_herm_err, S_prev - S0, string(monotone_entropy))

    # =========================================================================
    # EXPERIMENT 2: Open-System Yrast Radiative Cascade on SO(88)/U(44)
    # =========================================================================
    println("\n==========================================================================================")
    println("  EXPERIMENT 2: Open-System Yrast Cascade on SO(88)/U(44) (ω_drive = 0, γ_open > 0)")
    println("==========================================================================================")
    G_open = majorana_cov_of_nambu(ComplexF64.(crank.R); OmM=OmM)
    mu_p, mu_n = crank.mu
    pen = 30.0
    gamma_open = 0.12
    dt_open = 0.20

    println("  Step │  E_HFB (MeV) │  <Jx> (ħ) │ <n(0g9/2)> │  ||R²-R||_F │ <Np> / <Nn> │ dE/dt_nat")
    println("  ─────┼──────────────┼────────────┼────────────┼─────────────┼─────────────┼───────────")
    R_open = nambu_of_majorana_cov(G_open; OmM=OmM)
    E_prev_o = eval_hfb_complex(R_open, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                                Np_target=Np_target, Nn_target=Nn_target,
                                mu_p=mu_p, mu_n=mu_n, g92_idx=g92_idx).E_hfb
    for step in 0:180
        R_open = nambu_of_majorana_cov(G_open; OmM=OmM)
        st = eval_hfb_complex(R_open, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                              Np_target=Np_target, Nn_target=Nn_target,
                              pen=pen, mu_p=mu_p, mu_n=mu_n, omega=0.0, Jx=Jx, g92_idx=g92_idx)
        idem_err = norm(R_open * R_open .- R_open)
        dEdt = (st.E_hfb - E_prev_o) / dt_open
        if step % 20 == 0 || step == 180
            @printf("  %4d │ %12.5f │ %10.4f │ %10.4f │ %11.3e │ %.4f/%.4f │ %+9.4f\n",
                    step, st.E_hfb, st.jx_exp, st.n_g92, idem_err, st.Np, st.Nn, dEdt)
        end
        E_prev_o = st.E_hfb
        step == 180 && break

        # 1. Reversible Lie-group rotation in SO(2N, R): Q_rev = exp(dt B_gen)
        B_gen = nambu_to_majorana_skew(st.H_gen; OmM=OmM)
        Q_rev = exp(dt_open .* B_gen)
        G_rev = Q_rev * G_open * Q_rev'

        # 2. Dissipative gradient descent via exact Cayley conjugation in SO(2N, R)
        R_rev = nambu_of_majorana_cov(G_rev; OmM=OmM)
        st_rev = eval_hfb_complex(R_rev, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                                  Np_target=Np_target, Nn_target=Nn_target,
                                  pen=pen, mu_p=mu_p, mu_n=mu_n, omega=0.0, Jx=Jx, g92_idx=g92_idx)
        B_gen_rev = nambu_to_majorana_skew(st_rev.H_gen; OmM=OmM)
        A_cay = (0.25 * dt_open * gamma_open) .* (B_gen_rev * G_rev .- G_rev * B_gen_rev)
        Q_cay = (I2N_r .- A_cay) \ (I2N_r .+ A_cay)
        G_open = Q_cay * G_rev * Q_cay'

        if step % 10 == 0
            R_upd = nambu_of_majorana_cov(G_open; OmM=OmM)
            st_upd = eval_hfb_complex(R_upd, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                                      Np_target=Np_target, Nn_target=Nn_target,
                                      pen=pen, mu_p=mu_p, mu_n=mu_n, omega=0.0, Jx=Jx, g92_idx=g92_idx)
            mu_p -= pen * (st_upd.Np - Np_target)
            mu_n -= pen * (st_upd.Nn - Nn_target)
        end
    end
    R_open = nambu_of_majorana_cov(G_open; OmM=OmM)

    # =========================================================================
    # EXPERIMENT 3: Shell/Signature Peirce Blocks & Continuous-Phase Z_M PNP
    # =========================================================================
    println("\n==========================================================================================")
    println("  EXPERIMENT 3: Peirce Shell/Signature Decomposition & Z_16 x Z_16 Particle-Number PNP")
    println("==========================================================================================")
    crank_pair = solve_hfb_grassmann(; max_iter=1500, tol=1e-7, break_parity=false,
                                     omega=0.20, mu_init=(-3.0, -3.0), verbose=false,
                                     A_target=A_target, snt_path=snt_path,
                                     Np_target=Np_target, Nn_target=Nn_target)
    zt = Int(round(Np_target))
    nt = Int(round(Nn_target))
    states_diag = [
        ("Paired ħω=0.20 MeV", ComplexF64.(crank_pair.R)),
        ("Aligned ħω=0.40 MeV", ComplexF64.(crank.R)),
        ("Relaxed Step 180", R_open),
    ]
    for (lbl, R_st) in states_diag
        rho_st = R_st[1:N, 1:N]
        bn = peirce_block_norms(rho_st, PS)
        pnp = peirce_pnp_energy(R_st, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                                Z_target=zt, N_target=nt, M_p=16, M_n=16)
        @printf("\n[%s]\n", lbl)
        @printf("  Shell Peirce ||P_a ρ P_b||_F : f72=%.4f  fp=%.4f  g92=%.4f  f72-g92=%.4f  fp-g92=%.4f\n",
                bn.f72_f72, bn.fp_fp, bn.g92_g92, bn.f72_g92, bn.fp_g92)
        @printf("  Signature    ||P_s ρ P_t||_F : (+i,+i)=%.4f  (-i,-i)=%.4f  (+i,-i)=%.4f\n",
                bn.sig_pp, bn.sig_mm, bn.sig_pm)
        @printf("  Z_16xZ_16 PNP Energy         : E_HFB = %10.5f MeV -> E_PNP = %10.5f MeV (ΔE_PNP = %+8.4f MeV)\n",
                pnp.E_hfb, pnp.E_pnp, pnp.E_corr_pnp)
        @printf("  PNP Norm & Projected Numbers : norm = %.5f | <Np>_PNP = %.5f (Var=%.4f) | <Nn>_PNP = %.5f (Var=%.4f)\n",
                pnp.norm_pnp, pnp.Np_proj, pnp.var_Np, pnp.Nn_proj, pnp.var_Nn)
    end
end

"""
    extract_spectral_peirce(R::AbstractMatrix{<:Number})

Diagonalizes the Hermitian Nambu density matrix `R` into eigenvalues `p ∈ (0, 1)`
and unitary eigenframe `U`.
"""
function extract_spectral_peirce(R::AbstractMatrix{<:Number})
    Rc = 0.5 .* (Matrix{ComplexF64}(R) .+ Matrix{ComplexF64}(R)')
    F = eigen(Hermitian(Rc))
    p = clamp.(real.(F.values), 1e-10, 1.0 - 1e-10)
    return (p=p, U=ComplexF64.(F.vectors))
end

"""
    reconstruct_from_peirce(p::AbstractVector{Float64}, U::AbstractMatrix{ComplexF64})

Reconstructs the Hermitian density matrix `R = ∑_k p_k |ψ_k⟩⟨ψ_k| = U diag(p) U†`.
"""
function reconstruct_from_peirce(p::AbstractVector{Float64}, U::AbstractMatrix{ComplexF64})
    M = U * Diagonal(p) * U'
    return 0.5 .* (M .+ M')
end

"""
    run_metriplectic_relaxation!(R0, hfb_eval, Jx_mat, PS; ...)

Evolves `R(t)` in the Majorana Lie algebra `so(2N, R)` via `R(K) = 1/2(I + Ω_M (i tanh(K/2)) Ω_M†)`:
- unitary + radiative shell-damping congruence `K <- Q_step K Q_step^T` with
  `Q_step = exp(dt (B' + 0.5 γ_rad [B_off, G(K)]))`,
- pure real Schur-basis BKM GENERIC ascent projected onto `[B'; B_constraints]`
  plus centralizer cooling `-γ_open Π_K[B']`.
"""
function run_metriplectic_relaxation!(R0::AbstractMatrix{<:Number},
                                    hfb_eval::Function,
                                    Jx_mat::AbstractMatrix{<:Number},
                                    PS::NuclearPeirceSystem;
                                    dt::Float64=0.05,
                                    n_steps::Int=100,
                                    omega_drive::Float64=0.0,
                                    gamma_metric::Float64=0.08,
                                    gamma_rad::Float64=0.05,
                                    gamma_open::Float64=0.0,
                                    constraints::Vector{<:AbstractMatrix{<:Number}}=Matrix{ComplexF64}[])
    N = size(PS.P_g92, 1)
    N2 = size(R0, 1)
    @assert N2 == 2 * N "Expected R0 to have size $(2N)x$(2N), got $(N2)x$(size(R0, 2))"
    OmM = majorana_to_nambu_matrix(N)

    Jx_2N = if size(Jx_mat, 1) == N
        [ComplexF64.(Jx_mat) zeros(ComplexF64, N, N);
         zeros(ComplexF64, N, N) -ComplexF64.(Jx_mat)]
    elseif size(Jx_mat, 1) == N2
        ComplexF64.(Jx_mat)
    else
        throw(DimensionMismatch("Jx_mat must be $(N)x$(N) or $(N2)x$(N2), got $(size(Jx_mat))"))
    end
    B_jx = nambu_to_majorana_skew(Jx_2N; OmM=OmM)

    P_g92_2N = [ComplexF64.(PS.P_g92) zeros(ComplexF64, N, N);
                zeros(ComplexF64, N, N) ComplexF64.(PS.P_g92)]
    P_fp_2N  = [ComplexF64.(PS.P_fp) zeros(ComplexF64, N, N);
                zeros(ComplexF64, N, N) ComplexF64.(PS.P_fp)]

    B_extra = [nambu_to_majorana_skew(C; OmM=OmM) for C in constraints]
    C_extra = Matrix{ComplexF64}[Matrix{ComplexF64}(C) for C in constraints]

    K = majorana_log_of_nambu(R0; OmM=OmM)
    R = nambu_from_majorana_log(K; OmM=OmM).R

    history = NamedTuple{(:step, :E_hfb, :S_ent, :Gamma_rad, :orth_err),
                         Tuple{Int, Float64, Float64, Float64, Float64}}[]

    function eval_rot_and_obs(K_state::Matrix{Float64})
        res_K = nambu_from_majorana_log(K_state; OmM=OmM)
        st_K = hfb_eval(res_K.R)
        B_gen = nambu_to_majorana_skew(st_K.H_gen; OmM=OmM)
        B_prime = B_gen .- omega_drive .* B_jx
        H_prime_c = ComplexF64.(st_K.H_gen) .- omega_drive .* Jx_2N
        H_off = P_g92_2N * st_K.H_gen * P_fp_2N .+ P_fp_2N * st_K.H_gen * P_g92_2N
        Gamma_rad = 2.0 * gamma_rad * real(tr(H_off' * H_off))
        B_rot = if gamma_rad != 0.0
            B_off = nambu_to_majorana_skew(H_off; OmM=OmM)
            B_prime .+ (0.5 * gamma_rad) .* (B_off * res_K.G .- res_K.G * B_off)
        else
            B_prime
        end
        return (B_rot=B_rot, Bp=B_prime, Hp=H_prime_c, st=st_K, R=res_K.R, sc=res_K.sc,
                Gamma_rad=Gamma_rad)
    end

    function rot_step(K_state::Matrix{Float64}, h::Float64)
        g0 = eval_rot_and_obs(K_state)
        Q_half = exp((0.5 * h) .* g0.B_rot)
        K_mid = Q_half * K_state * Q_half'
        g_mid = eval_rot_and_obs(K_mid)
        Q_full = exp(h .* g_mid.B_rot)
        return Q_full * K_state * Q_full'
    end

    function diss_rhs_from_obs(K_arg::Matrix{Float64}, sc_arg, Bp_arg::Matrix{Float64})
        B_list = isempty(B_extra) ? Matrix{Float64}[Bp_arg] : vcat(Matrix{Float64}[Bp_arg], B_extra)
        proj = bkm_gram_project_flow(sc_arg, K_arg, B_list, gamma_metric)
        dK_gen = proj.dK_diss
        orth = 0.5 * abs(dot(Bp_arg, bkm_mobility_schur(sc_arg, dK_gen)))
        dK_tot = gamma_open != 0.0 ? (dK_gen .- gamma_open .* centralizer_project_schur(sc_arg, Bp_arg)) : dK_gen
        return (dK_tot=dK_tot, orth_err=orth)
    end

    function diss_rhs(K_arg::Matrix{Float64})
        res_arg = nambu_from_majorana_log(K_arg; OmM=OmM)
        st_arg = hfb_eval(res_arg.R)
        Bp_arg = nambu_to_majorana_skew(st_arg.H_gen; OmM=OmM) .- omega_drive .* B_jx
        return diss_rhs_from_obs(K_arg, res_arg.sc, Bp_arg)
    end

    closed_conservative = (gamma_open == 0.0 && gamma_rad == 0.0)

    for step in 1:n_steps
        obs0 = eval_rot_and_obs(K)

        # Symmetric Strang splitting: rot_step(dt/2) -> implicit_midpoint_diss(dt) -> rot_step(dt/2)
        Q_half1 = exp((0.25 * dt) .* obs0.B_rot)
        K_mid1 = Q_half1 * K * Q_half1'
        g_mid1 = eval_rot_and_obs(K_mid1)
        Q_full1 = exp((0.5 * dt) .* g_mid1.B_rot)
        K_1 = Q_full1 * K * Q_full1'

        if closed_conservative
            obs1 = eval_rot_and_obs(K_1)
            B_man = isempty(B_extra) ? Matrix{Float64}[obs1.Bp] : vcat(Matrix{Float64}[obs1.Bp], B_extra)
            C_man = isempty(C_extra) ? Matrix{ComplexF64}[obs1.Hp] : vcat(Matrix{ComplexF64}[obs1.Hp], C_extra)
            targets = Float64[real(tr(C * obs1.R)) for C in C_man]

            d1 = diss_rhs_from_obs(K_1, obs1.sc, obs1.Bp)
            K_mid_d = bkm_newton_manifold_project(K_1 .+ (0.5 * dt) .* d1.dK_tot, B_man, C_man, targets; OmM=OmM)
            d2 = diss_rhs(K_mid_d)
            K_pred = bkm_newton_manifold_project(K_1 .+ dt .* d2.dK_tot, B_man, C_man, targets; OmM=OmM)
            K_mid_imp = bkm_newton_manifold_project(0.5 .* (K_1 .+ K_pred), B_man, C_man, targets; OmM=OmM)
            d3 = diss_rhs(K_mid_imp)
            K_next_d = bkm_newton_manifold_project(K_1 .+ dt .* d3.dK_tot, B_man, C_man, targets; OmM=OmM)
        else
            d1 = diss_rhs(K_1)
            d2 = diss_rhs(K_1 .+ (0.5 * dt) .* d1.dK_tot)
            K_next_d = K_1 .+ dt .* d2.dK_tot
            d3 = diss_rhs(0.5 .* (K_1 .+ K_next_d))
            K_next_d = K_1 .+ dt .* d3.dK_tot
        end

        K = rot_step(K_next_d, 0.5 * dt)
        R = nambu_from_majorana_log(K; OmM=OmM).R

        push!(history, (
            step=step,
            E_hfb=Float64(obs0.st.E_hfb),
            S_ent=von_neumann_entropy_nambu(R),
            Gamma_rad=Float64(obs0.Gamma_rad),
            orth_err=Float64(d3.orth_err)
        ))
    end

    sp_final = extract_spectral_peirce(R)
    return (R=R, p=sp_final.p, U=sp_final.U, history=history)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_metriplectic_suite()
end
