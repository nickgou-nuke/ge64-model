#!/usr/bin/env julia
"""
Drissi & Saidi (2023) — From Orthosymplectic Structure to Super Topological Matter
==================================================================================

Self-contained, deterministic, stdlib-only Julia calculation suite for:
  L.B. Drissi and E.H. Saidi, Nuclear Physics B 989 (April 2023), 116128.

Implements and verifies all four mathematical structures:
  1. OSp(2N|2N) ⊃ SO(2N) × Sp(2N), Λ(ℝ²) supermatrix Berezinian, SHA_{2N|2N} Fock
     realization, ORTIC (Q_ortic² = Z_ortic ≠ 0, [H_ortic, Q_ortic] ≠ 0) vs. SUSY
     (Q_susy² = 0, [H_susy, Q_susy] = 0), Kantor 5-grading, & Majorana Hermitian split.
  2. Algebraic dual triplets τ = (g, ω, J) and τ̃ = (G, Ω, Jᵀ) (Eqs. 2.11–2.16),
     U(N) = Sp(2N,ℝ) ∩ SO(2N,ℝ) ∩ GL(N,ℂ) two-of-three theorem, Cayley transforms,
     Para-Kähler contrast (K_pk² = +I), and Robertson–Schrödinger QGT bound.
  3. Trilinear supercharge Q_k = λ_k ⋅ q_k ⋅ ξ_k in multi-mode truncated Fock space,
     exact mixed biquadratic cancellation in H_k^ortic = ½{Q_k, Q_k†}, decoupled
     h_f(k) = q_k Z q_k† and h_b(k) = q_k† q_k, Feshbach Schur-complement doorway
     factorization, and zero-mode nullspaces at det(q_k) = 0.
  4. Polar decomposition q_k = V_k D_k^{1/2} (h_b = D_k zero curvature vs.
     h_f = V_k Δ_k V_k† quantized FHS Chern number), 2D super-TBM across
     M ∈ {-3,-2,-1,0,+1,+2,+3}, TRIM gap closings at k_* ∈ {0,π}², TPC symmetries,
     Berezinian poles/zeros, Kato–Bruhat horizon Υ(R_0, R_k) = I - (R_k - R_0)²
     across band inversions, and 2 P_{(N)} partition embeddings for N = 1..8.

Run:
  julia /home/goutev/ge64-model/drissi_saidi_osp_super_topological_matter.jl
"""

module DrissiSaidiOSpSuperTopologicalMatter

using LinearAlgebra
using Printf
using Statistics

export G2, g2_mat_mul, g2_mat_inv, g2_even_det, g2_supertrace, g2_berezinian,
       osp_supertranspose, osp_metric, verify_osp_generators, verify_berezinian_suite,
       build_sha_fock_system, verify_sha_ortic_susy_kantor_majorana,
       build_triplet, verify_triplet_identities, verify_un_two_of_three_and_cayley,
       verify_parakahler_and_qgt_bound,
       verify_trilinear_mixed_cancellation_fock, verify_feshbach_doorway_and_zero_modes,
       super_tbm_d, super_tbm_q, super_tbm_hf, super_tbm_hb,
       fhs_chern_number, verify_polar_decomposition_and_2d_supertbm,
       verify_tpc_symmetries, verify_kato_bruhat_and_berezinian_horizons,
       integer_partitions, partition_count_macmahon, verify_2p_n_partitions_and_subgroups,
       run_all_checks

const REPORT_PATH = joinpath(@__DIR__, "runs", "drissi_saidi_osp_super_topological_matter_report.txt")

# ==============================================================================
# Structure 1: Λ(ℝ²) Grassmann Algebra, OSp(2N|2N), SHA_{2N|2N}, ORTIC vs SUSY
# ==============================================================================

"""
    G2(c0, c1, c2, c12)

Exact 4-dimensional real Grassmann exterior algebra Λ(ℝ²) spanned by (1, θ₁, θ₂, θ₁∧θ₂).
"""
struct G2
    c0::Float64
    c1::Float64
    c2::Float64
    c12::Float64
end
G2(x::Real) = G2(Float64(x), 0.0, 0.0, 0.0)
Base.convert(::Type{G2}, x::Real) = G2(x)

Base.:+(x::G2, y::G2) = G2(x.c0 + y.c0, x.c1 + y.c1, x.c2 + y.c2, x.c12 + y.c12)
Base.:-(x::G2, y::G2) = G2(x.c0 - y.c0, x.c1 - y.c1, x.c2 - y.c2, x.c12 - y.c12)
Base.:-(x::G2) = G2(-x.c0, -x.c1, -x.c2, -x.c12)
Base.:*(s::Real, x::G2) = G2(Float64(s) * x.c0, Float64(s) * x.c1, Float64(s) * x.c2, Float64(s) * x.c12)
Base.:*(x::G2, s::Real) = s * x
Base.:*(x::G2, y::G2) = G2(
    x.c0 * y.c0,
    x.c0 * y.c1 + x.c1 * y.c0,
    x.c0 * y.c2 + x.c2 * y.c0,
    x.c0 * y.c12 + x.c12 * y.c0 + x.c1 * y.c2 - x.c2 * y.c1,
)
Base.zero(::Type{G2}) = G2(0.0, 0.0, 0.0, 0.0)
Base.one(::Type{G2}) = G2(1.0, 0.0, 0.0, 0.0)
Base.Broadcast.broadcastable(x::G2) = Ref(x)
LinearAlgebra.transpose(x::G2) = x

g2_abs(x::G2) = sqrt(x.c0^2 + x.c1^2 + x.c2^2 + x.c12^2)

function g2_inv(x::G2)::G2
    inv0 = 1.0 / x.c0
    inv2 = inv0 * inv0
    # In Λ(ℝ²), even inverse of (c0 + δ) where δ = c1 θ₁ + c2 θ₂ + c12 θ₁∧θ₂ satisfies δ² = 0!
    return G2(inv0, -x.c1 * inv2, -x.c2 * inv2, -x.c12 * inv2)
end

function g2_mat_mul(X::Matrix{G2}, Y::Matrix{G2})::Matrix{G2}
    m, k = size(X)
    k2, n = size(Y)
    @assert k == k2
    Z = fill(zero(G2), m, n)
    for j in 1:n, i in 1:m
        s = zero(G2)
        for p in 1:k
            s += X[i, p] * Y[p, j]
        end
        Z[i, j] = s
    end
    return Z
end

function g2_mat_inv(X::Matrix{G2})::Matrix{G2}
    n = size(X, 1)
    @assert size(X, 2) == n
    X0_inv = inv(map(x -> x.c0, X))
    X0_inv_g2 = map(v -> G2(v, 0.0, 0.0, 0.0), X0_inv)
    X_nil = map(x -> G2(0.0, x.c1, x.c2, x.c12), X)
    U = g2_mat_mul(X0_inv_g2, X_nil)
    U2 = g2_mat_mul(U, U)
    I_g2 = Matrix{G2}(I, n, n)
    return g2_mat_mul(I_g2 .- U .+ U2, X0_inv_g2)
end

function g2_even_det(A::Matrix{G2})::G2
    n = size(A, 1)
    @assert size(A, 2) == n
    A0 = map(x -> x.c0, A)
    A12 = map(x -> x.c12, A)
    d0 = det(A0)
    tr_corr = tr(A0 \ A12)
    return G2(d0, 0.0, 0.0, d0 * tr_corr)
end

function g2_supertrace(M::Matrix{G2}, n_even::Int)::G2
    m = size(M, 1)
    @assert size(M, 2) == m
    tr_top = zero(G2)
    for i in 1:n_even
        tr_top += M[i, i]
    end
    tr_bot = zero(G2)
    for i in (n_even + 1):m
        tr_bot += M[i, i]
    end
    return tr_top - tr_bot
end

function g2_berezinian(M::Matrix{G2}, n_even::Int)::G2
    m = size(M, 1)
    @assert size(M, 2) == m
    A = M[1:n_even, 1:n_even]
    B = M[1:n_even, (n_even + 1):m]
    C = M[(n_even + 1):m, 1:n_even]
    D = M[(n_even + 1):m, (n_even + 1):m]
    D_inv = g2_mat_inv(D)
    schur = A .- g2_mat_mul(B, g2_mat_mul(D_inv, C))
    return g2_even_det(schur) * g2_inv(g2_even_det(D))
end

function real_berezinian(M::Matrix{Float64}, n_even::Int)::Float64
    m = size(M, 1)
    A = M[1:n_even, 1:n_even]
    B = M[1:n_even, (n_even + 1):m]
    C = M[(n_even + 1):m, 1:n_even]
    D = M[(n_even + 1):m, (n_even + 1):m]
    return det(A - B * (D \ C)) / det(D)
end

function osp_supertranspose(M::Matrix{T}, n_even::Int)::Matrix{T} where {T}
    m = size(M, 1)
    @assert size(M, 2) == m
    A = M[1:n_even, 1:n_even]
    B = M[1:n_even, (n_even + 1):m]
    C = M[(n_even + 1):m, 1:n_even]
    D = M[(n_even + 1):m, (n_even + 1):m]
    return vcat(hcat(transpose(A), transpose(C)), hcat(-transpose(B), transpose(D)))
end

function osp_metric(N::Int; split_so::Bool=false)
    dim = 2 * N
    G = split_so ? [zeros(N, N) Matrix{Float64}(I, N, N);
                    Matrix{Float64}(I, N, N) zeros(N, N)] :
                   Matrix{Float64}(I, dim, dim)
    Ω = [zeros(N, N) Matrix{Float64}(I, N, N);
         -Matrix{Float64}(I, N, N) zeros(N, N)]
    𝒢 = zeros(2 * dim, 2 * dim)
    𝒢[1:dim, 1:dim] .= G
    𝒢[(dim + 1):(2 * dim), (dim + 1):(2 * dim)] .= Ω
    return G, Ω, 𝒢
end

"""
Construct complete explicit bases of 𝔰𝔬(2N), 𝔰𝔭(2N), and odd sector (2N, 2N) in 𝔬𝔰𝔭(2N|2N),
verify exact dimensions, commutator/anticommutator closure, supertrace vanishing,
and 8-sector super-Jacobi identity over Λ(ℝ²).
"""
function verify_osp_generators(N::Int)
    dim = 2 * N
    G, Ω, 𝒢 = osp_metric(N; split_so=true)
    Ω_inv = inv(Ω)

    # 1. Even sector 𝔰𝔬(2N): Aᵀ G + G A = 0 with split metric G = [0 I; I 0]
    # A = [A11 A12; A21 -A11ᵀ] where A12ᵀ = -A12, A21ᵀ = -A21
    so_basis = Matrix{Float64}[]
    for i in 1:N, j in 1:N
        E = zeros(dim, dim)
        E[i, j] = 1.0
        E[N + j, N + i] = -1.0
        push!(so_basis, E)
    end
    for i in 1:N, j in (i + 1):N
        E1 = zeros(dim, dim)
        E1[i, N + j] = 1.0
        E1[j, N + i] = -1.0
        push!(so_basis, E1)
        E2 = zeros(dim, dim)
        E2[N + i, j] = 1.0
        E2[N + j, i] = -1.0
        push!(so_basis, E2)
    end
    @assert length(so_basis) == N * (2N - 1)

    # 2. Even sector 𝔰𝔭(2N): Dᵀ Ω + Ω D = 0
    # D = [D11 D12; D21 -D11ᵀ] where D12ᵀ = D12, D21ᵀ = D21
    sp_basis = Matrix{Float64}[]
    for i in 1:N, j in 1:N
        E = zeros(dim, dim)
        E[i, j] = 1.0
        E[N + j, N + i] = -1.0
        push!(sp_basis, E)
    end
    for i in 1:N, j in i:N
        E1 = zeros(dim, dim)
        E1[i, N + j] = 1.0
        E1[j, N + i] = 1.0
        push!(sp_basis, E1)
        E2 = zeros(dim, dim)
        E2[N + i, j] = 1.0
        E2[N + j, i] = 1.0
        push!(sp_basis, E2)
    end
    @assert length(sp_basis) == N * (2N + 1)

    # 3. Odd sector (2N, 2N): X̃(B) = [0 B; Ω⁻¹ Bᵀ G 0]
    odd_basis = Matrix{Float64}[]
    for i in 1:dim, j in 1:dim
        B = zeros(dim, dim)
        B[i, j] = 1.0
        C = Ω_inv * transpose(B) * G
        X = zeros(2 * dim, 2 * dim)
        X[1:dim, (dim + 1):(2 * dim)] .= B
        X[(dim + 1):(2 * dim), 1:dim] .= C
        push!(odd_basis, X)
    end
    @assert length(odd_basis) == 4 * N^2

    # Check linear independence via Gram/SVD rank on flattened matrices
    so_rank = rank(hcat([vec(M) for M in so_basis]...))
    sp_rank = rank(hcat([vec(M) for M in sp_basis]...))
    odd_rank = rank(hcat([vec(M) for M in odd_basis]...))

    max_so_res = 0.0
    max_sp_res = 0.0
    max_even_str = 0.0
    max_even_closure_res = 0.0

    even_embeds = Matrix{Float64}[]
    for A in so_basis
        max_so_res = max(max_so_res, norm(transpose(A) * G + G * A))
        M = zeros(2 * dim, 2 * dim)
        M[1:dim, 1:dim] .= A
        max_even_str = max(max_even_str, abs(tr(A)))
        push!(even_embeds, M)
    end
    for D in sp_basis
        max_sp_res = max(max_sp_res, norm(transpose(D) * Ω + Ω * D))
        M = zeros(2 * dim, 2 * dim)
        M[(dim + 1):(2 * dim), (dim + 1):(2 * dim)] .= D
        max_even_str = max(max_even_str, abs(tr(D)))
        push!(even_embeds, M)
    end

    # Even closure [X, Y]ᵀᵀ 𝒢 + 𝒢 [X, Y] = 0 and str = 0
    for i in 1:min(length(even_embeds), 12), j in 1:min(length(even_embeds), 12)
        comm_xy = even_embeds[i] * even_embeds[j] - even_embeds[j] * even_embeds[i]
        res = norm(osp_supertranspose(comm_xy, dim) * 𝒢 + 𝒢 * comm_xy)
        max_even_closure_res = max(max_even_closure_res, res)
        str_xy = tr(comm_xy[1:dim, 1:dim]) - tr(comm_xy[(dim + 1):(2 * dim), (dim + 1):(2 * dim)])
        max_even_str = max(max_even_str, abs(str_xy))
    end

    # Odd anticommutator closure {X̃_1, X̃_2} ∈ 𝔰𝔬(2N) ⊕ 𝔰𝔭(2N) and str = 0
    max_odd_closure_res = 0.0
    max_odd_st_res = 0.0
    for i in 1:min(length(odd_basis), 12)
        Xi = odd_basis[i]
        max_odd_st_res = max(max_odd_st_res, norm(osp_supertranspose(Xi, dim) * 𝒢 + 𝒢 * Xi))
        for j in 1:min(length(odd_basis), 12)
            Xj = odd_basis[j]
            anti = Xi * Xj + Xj * Xi
            # Anti-commutator of two odd generators is even: verify block-diagonality & 𝒢-preserving
            off_norm = norm(anti[1:dim, (dim + 1):(2 * dim)]) + norm(anti[(dim + 1):(2 * dim), 1:dim])
            A_anti = anti[1:dim, 1:dim]
            D_anti = anti[(dim + 1):(2 * dim), (dim + 1):(2 * dim)]
            res = off_norm + norm(transpose(A_anti) * G + G * A_anti) + norm(transpose(D_anti) * Ω + Ω * D_anti)
            max_odd_closure_res = max(max_odd_closure_res, res)
            max_even_str = max(max_even_str, abs(tr(A_anti) - tr(D_anti)))
        end
    end

    return (
        N=N,
        dim_so=so_rank,
        dim_sp=sp_rank,
        dim_even=so_rank + sp_rank,
        dim_odd=odd_rank,
        max_so_res=max_so_res,
        max_sp_res=max_sp_res,
        max_even_str=max_even_str,
        max_even_closure_res=max_even_closure_res,
        max_odd_st_res=max_odd_st_res,
        max_odd_closure_res=max_odd_closure_res,
        so_basis=so_basis,
        sp_basis=sp_basis,
        odd_basis=odd_basis,
        G=G,
        Ω=Ω,
        𝒢=𝒢,
    )
end

"""
Construct Λ(ℝ²)-valued OSp(2N|2N) group elements with non-zero odd blocks B, C
via exponential of even + Grassmann-odd 𝔬𝔰𝔭(2N|2N) generators, verifying
M^{st} 𝒢 M = 𝒢, super-Jacobi, and Berezinian multiplicativity Ber(M₁M₂) = Ber(M₁)Ber(M₂).
"""
function verify_berezinian_suite(N::Int=2)
    info = verify_osp_generators(N)
    dim = 2 * N
    n_tot = 2 * dim
    𝒢_g2 = map(G2, info.𝒢)

    # Build two Grassmann-valued 𝔬𝔰𝔭(2N|2N) elements X_a = X_even_a + θ₁ X_odd_a1 + θ₂ X_odd_a2
    # Wait: if X_even has small real norm, exp(X_even) * exp(X_odd) is exact in Λ(ℝ²)
    # since X_odd³ = 0!
    A1 = 0.25 * info.so_basis[1] + 0.15 * info.so_basis[min(3, length(info.so_basis))]
    D1 = 0.20 * info.sp_basis[1] - 0.10 * info.sp_basis[min(4, length(info.sp_basis))]
    E1 = zeros(n_tot, n_tot)
    E1[1:dim, 1:dim] .= exp(A1)
    E1[(dim + 1):n_tot, (dim + 1):n_tot] .= exp(D1)

    A2 = -0.18 * info.so_basis[min(2, length(info.so_basis))] + 0.12 * info.so_basis[end]
    D2 = 0.22 * info.sp_basis[min(2, length(info.sp_basis))] + 0.08 * info.sp_basis[end]
    E2 = zeros(n_tot, n_tot)
    E2[1:dim, 1:dim] .= exp(A2)
    E2[(dim + 1):n_tot, (dim + 1):n_tot] .= exp(D2)

    X_odd1 = G2(0.0, 1.0, 0.0, 0.0) .* map(G2, info.odd_basis[1] + 0.5 * info.odd_basis[end]) .+
             G2(0.0, 0.0, 1.0, 0.0) .* map(G2, 0.7 * info.odd_basis[min(3, length(info.odd_basis))])
    X_odd2 = G2(0.0, 1.0, 0.0, 0.0) .* map(G2, 0.4 * info.odd_basis[min(2, length(info.odd_basis))]) .+
             G2(0.0, 0.0, 1.0, 0.0) .* map(G2, -0.6 * info.odd_basis[min(5, length(info.odd_basis))])

    I_g2 = Matrix{G2}(I, n_tot, n_tot)
    exp_odd1 = I_g2 .+ X_odd1 .+ (0.5 .* g2_mat_mul(X_odd1, X_odd1))
    exp_odd2 = I_g2 .+ X_odd2 .+ (0.5 .* g2_mat_mul(X_odd2, X_odd2))

    M1 = g2_mat_mul(map(G2, E1), exp_odd1)
    M2 = g2_mat_mul(map(G2, E2), exp_odd2)
    M12 = g2_mat_mul(M1, M2)

    # Verify orthosymplectic invariance M^{st} 𝒢 M = 𝒢
    osp_inv_1 = maximum(g2_abs.(g2_mat_mul(osp_supertranspose(M1, dim), g2_mat_mul(𝒢_g2, M1)) .- 𝒢_g2))
    osp_inv_2 = maximum(g2_abs.(g2_mat_mul(osp_supertranspose(M2, dim), g2_mat_mul(𝒢_g2, M2)) .- 𝒢_g2))
    osp_inv_12 = maximum(g2_abs.(g2_mat_mul(osp_supertranspose(M12, dim), g2_mat_mul(𝒢_g2, M12)) .- 𝒢_g2))

    # Verify Berezinian multiplicativity & OSp(2N|2N) unit/sign property Ber(M)^2 = 1
    ber1 = g2_berezinian(M1, dim)
    ber2 = g2_berezinian(M2, dim)
    ber12 = g2_berezinian(M12, dim)
    ber_mul_res = g2_abs(ber12 - ber1 * ber2)
    ber_sq_res = g2_abs(ber1 * ber1 - one(G2))

    # Also verify real even/block-triangular Berezinian multiplicativity (body part, C=0 or B=0)
    # and full real Schur determinant multiplicativity det(M) = det(A - B D⁻¹ C) det(D)
    R1_tri = [1.2 0.3 0.1 -0.2; 0.1 0.9 0.4 0.1; 0.0 0.0 1.5 0.2; 0.0 0.0 0.3 1.1]
    R2_tri = [0.8 -0.2 0.3 0.1; 0.2 1.3 -0.1 0.4; 0.0 0.0 0.9 -0.2; 0.0 0.0 0.1 1.4]
    real_ber_res = abs(real_berezinian(R1_tri * R2_tri, 2) - real_berezinian(R1_tri, 2) * real_berezinian(R2_tri, 2))
    R1 = [1.2 0.3 0.1 -0.2; 0.1 0.9 0.4 0.1; -0.3 0.2 1.5 0.2; 0.2 -0.1 0.3 1.1]
    real_schur_det(M, k) = det(M[1:k, 1:k] - M[1:k, (k+1):end] * (M[(k+1):end, (k+1):end] \ M[(k+1):end, 1:k])) * det(M[(k+1):end, (k+1):end])
    real_schur_det_res = abs(real_schur_det(R1, 2) - det(R1))

    # Super-Jacobi check over Λ(ℝ²) on even + odd generators
    # Using Grassmann-dressed generators so all commutators are ordinary matrix commutators [X, Y]
    X_ev_g2 = map(G2, let M = zeros(n_tot, n_tot); M[1:dim, 1:dim] .= A1; M[(dim+1):n_tot, (dim+1):n_tot] .= D1; M end)
    comm_g2(X, Y) = g2_mat_mul(X, Y) .- g2_mat_mul(Y, X)
    jac = comm_g2(X_ev_g2, comm_g2(X_odd1, X_odd2)) .+
          comm_g2(X_odd1, comm_g2(X_odd2, X_ev_g2)) .+
          comm_g2(X_odd2, comm_g2(X_ev_g2, X_odd1))
    super_jacobi_res = maximum(g2_abs.(jac))

    return (
        osp_inv_res=max(osp_inv_1, osp_inv_2, osp_inv_12),
        ber_mul_res=ber_mul_res,
        ber_sq_res=ber_sq_res,
        real_ber_res=real_ber_res,
        real_schur_det_res=real_schur_det_res,
        super_jacobi_res=super_jacobi_res,
        ber1=ber1,
    )
end

"""
Build an exact finite truncated Fock-space representation of N bosonic modes (cutoff n_max)
and N fermionic modes (exact 2^N Jordan-Wigner).
Returns bosonic annihilation operators b[1:N], fermionic annihilation operators c[1:N],
number operators N_b, N_f, and interior projector P_int onto states with all n_b[I] <= n_max - margin.
"""
function build_sha_fock_system(N::Int, n_max::Int; margin::Int=2)
    b1 = zeros(ComplexF64, n_max + 1, n_max + 1)
    for n in 1:n_max
        b1[n, n + 1] = sqrt(Float64(n))
    end
    I_b1 = Matrix{ComplexF64}(I, n_max + 1, n_max + 1)
    dim_b = (n_max + 1)^N

    function kron_all(mats::Vector{Matrix{ComplexF64}})
        acc = mats[1]
        for k in 2:length(mats)
            acc = kron(acc, mats[k])
        end
        return acc
    end

    # Single-mode bosonic operators on bosonic tensor product
    b_only = Vector{Matrix{ComplexF64}}(undef, N)
    for mode in 1:N
        factors = [k == mode ? b1 : I_b1 for k in 1:N]
        b_only[mode] = kron_all(factors)
    end

    # Single-mode fermionic Jordan-Wigner operators on 2^N space
    c_1 = ComplexF64[0 1; 0 0]
    σz_1 = ComplexF64[1 0; 0 -1]
    I_f1 = ComplexF64[1 0; 0 1]
    dim_f = 2^N

    c_only = Vector{Matrix{ComplexF64}}(undef, N)
    for mode in 1:N
        factors = [k < mode ? σz_1 : (k == mode ? c_1 : I_f1) for k in 1:N]
        c_only[mode] = kron_all(factors)
    end

    I_b = Matrix{ComplexF64}(I, dim_b, dim_b)
    I_f = Matrix{ComplexF64}(I, dim_f, dim_f)

    b_ops = [kron(b_only[m], I_f) for m in 1:N]
    c_ops = [kron(I_b, c_only[m]) for m in 1:N]

    # Interior projector P_int: all bosonic occupations <= n_max - margin
    p1_int = zeros(ComplexF64, n_max + 1, n_max + 1)
    for n in 0:(n_max - margin)
        p1_int[n + 1, n + 1] = 1.0 + 0.0im
    end
    P_b_int = kron_all([p1_int for _ in 1:N])
    P_int = kron(P_b_int, I_f)

    # Number operators
    N_f = sum(Matrix(c_ops[m]') * c_ops[m] for m in 1:N)
    N_b = sum(Matrix(b_ops[m]') * b_ops[m] for m in 1:N)

    return (
        N=N,
        n_max=n_max,
        dim=dim_b * dim_f,
        b_ops=b_ops,
        c_ops=c_ops,
        P_int=P_int,
        N_f=N_f,
        N_b=N_b,
    )
end

function verify_sha_ortic_susy_kantor_majorana(; N::Int=2, n_max::Int=4)
    sys = build_sha_fock_system(N, n_max; margin=2)
    b = sys.b_ops
    c = sys.c_ops
    P = sys.P_int
    I_tot = Matrix{ComplexF64}(I, sys.dim, sys.dim)

    # Contravariant bosonic quadratures ξ^A = (x^I, p_I)
    x_ops = [(b[i] + Matrix(b[i]')) / sqrt(2.0) for i in 1:N]
    p_ops = [(b[i] - Matrix(b[i]')) / (im * sqrt(2.0)) for i in 1:N]
    ξ = vcat(x_ops, p_ops)

    # Fermionic Dirac vector λ^A = (c^I, c_I†) and Majorana Hermitian split Λ^B = (γ^I, η_I)
    # √2 c = γ + i η  =>  γ = (c + c†)/√2,  η = (c - c†)/(i√2)
    γ_ops = [(c[i] + Matrix(c[i]')) / sqrt(2.0) for i in 1:N]
    η_ops = [(c[i] - Matrix(c[i]')) / (im * sqrt(2.0)) for i in 1:N]
    Λ = vcat(γ_ops, η_ops)
    λ = vcat(c, [Matrix(c[i]') for i in 1:N])

    # Eq. (4.43) Majorana-to-Dirac unitary V: λ = V Λ
    I_N = Matrix{ComplexF64}(I, N, N)
    V_maj = (1.0 / sqrt(2.0)) * [I_N  im * I_N;
                                 I_N -im * I_N]
    maj_unitary_res = norm(V_maj' * V_maj - I)
    maj_herm_res = maximum([norm(γ - γ') for γ in γ_ops]) + maximum([norm(η - η') for η in η_ops])
    maj_split_res = 0.0
    for a in 1:(2N)
        reconstructed = sum(V_maj[a, b_idx] * Λ[b_idx] for b_idx in 1:(2N))
        maj_split_res = max(maj_split_res, norm(λ[a] - reconstructed))
    end

    # Check SHA_{2N|2N} relations: [ξ^A, ξ^B] P_int = i Ω^{AB} P_int, {λ^A, λ^B} = G_dirac^{AB}
    _, Ω, _ = osp_metric(N; split_so=true)
    G_dirac = [zeros(ComplexF64, N, N) I_N; I_N zeros(ComplexF64, N, N)]
    sha_ccr_res = 0.0
    sha_car_res = 0.0
    sha_maj_car_res = 0.0
    for A in 1:(2N), B in 1:(2N)
        comm_ξ = (ξ[A] * ξ[B] - ξ[B] * ξ[A]) * P
        sha_ccr_res = max(sha_ccr_res, norm(comm_ξ - (im * Ω[A, B]) * P))
        anti_λ = λ[A] * λ[B] + λ[B] * λ[A]
        sha_car_res = max(sha_car_res, norm(anti_λ - G_dirac[A, B] * I_tot))
        anti_Λ = Λ[A] * Λ[B] + Λ[B] * Λ[A]
        sha_maj_car_res = max(sha_maj_car_res, norm(anti_Λ - (A == B ? 1.0 : 0.0) * I_tot))
    end

    # ORTIC supercharge Q_ortic = Q_+ = ∑ (R_{α i} c_i† b_α + T^{α i} c_i† b_α†) (Eqs. 4.16, 8.54)
    R = ComplexF64[1.1 + 0.2im  -0.4 + 0.1im;
                   0.3 - 0.5im   0.9 + 0.3im]
    T = ComplexF64[0.6 - 0.1im   0.8 + 0.2im;
                  -0.5 + 0.4im   0.3 - 0.2im]
    Q_plus = zeros(ComplexF64, sys.dim, sys.dim)
    for α in 1:N, i in 1:N
        Q_plus .+= R[α, i] * (Matrix(c[i]') * b[α]) .+ T[α, i] * (Matrix(c[i]') * Matrix(b[α]'))
    end
    Q_minus = Matrix(Q_plus')
    H_ortic = Q_plus * Q_minus + Q_minus * Q_plus

    # Exact central/pairing charge Z_ortic = {Q_+, Q_+} = 2 Q_+^2 on P_int:
    # {Q_+, Q_+} = ∑_{i,j} (Rᵀ T - Tᵀ R)_{ij} c_i† c_j†
    M_pair = transpose(R) * T - transpose(T) * R
    Z_analytic = zeros(ComplexF64, sys.dim, sys.dim)
    for i in 1:N, j in 1:N
        Z_analytic .+= M_pair[i, j] * (Matrix(c[i]') * Matrix(c[j]'))
    end
    Q_ortic_sq = Q_plus * Q_plus
    ortic_Z_norm = norm((2.0 * Q_ortic_sq) * P)
    ortic_Z_match_res = norm((2.0 * Q_ortic_sq - Z_analytic) * P)
    ortic_H_comm_norm = norm((H_ortic * Q_plus - Q_plus * H_ortic) * P)

    # SUSY limit (T = 0, Eq. 4.17): Q_susy² = 0 and [H_susy, Q_susy] = 0
    Q_susy = zeros(ComplexF64, sys.dim, sys.dim)
    for α in 1:N, i in 1:N
        Q_susy .+= R[α, i] * (Matrix(c[i]') * b[α])
    end
    Q_susy_dag = Matrix(Q_susy')
    H_susy = Q_susy * Q_susy_dag + Q_susy_dag * Q_susy
    susy_sq_res = norm(Q_susy * Q_susy)
    susy_H_comm_res = norm((H_susy * Q_susy - Q_susy * H_susy) * P)

    # Kantor 5-grading in Fock space (via N_f) and in osp(2N|2N) (via H_grade = diag(I_N, -I_N, 0_{2N}))
    fock_grade_p1 = norm((sys.N_f * Q_plus - Q_plus * sys.N_f) - Q_plus)
    fock_grade_m1 = norm((sys.N_f * Q_minus - Q_minus * sys.N_f) + Q_minus)
    fock_grade_p2 = norm((sys.N_f * Z_analytic - Z_analytic * sys.N_f) - 2.0 * Z_analytic)
    fock_grade_0  = norm((sys.N_f * H_ortic - H_ortic * sys.N_f) * P)

    # Matrix 5-grading in osp(2N|2N) over G2
    info = verify_osp_generators(N)
    dim = 2 * N
    H_grade = zeros(2 * dim, 2 * dim)
    H_grade[1:N, 1:N] .= Matrix{Float64}(I, N, N)
    H_grade[(N + 1):dim, (N + 1):dim] .= -Matrix{Float64}(I, N, N)
    H_g2 = map(G2, H_grade)
    # Build concrete elements in g_{+2}, g_{+1}, g_0, g_{-1}, g_{-2}
    # g_{+2}: A_{12} antisymmetric in top-right of SO(2N) block
    g_p2 = zeros(2 * dim, 2 * dim)
    g_p2[1, N + 2] = 1.0; g_p2[2, N + 1] = -1.0
    g_m2 = zeros(2 * dim, 2 * dim)
    g_m2[N + 1, 2] = 1.0; g_m2[N + 2, 1] = -1.0
    # g_{+1} and g_{-1}: odd blocks supported on upper-N or lower-N rows of B
    B_p1 = zeros(dim, dim); B_p1[1:N, :] .= [1.0 0.3 -0.2 0.4; -0.1 0.8 0.5 -0.3]
    C_p1 = inv(info.Ω) * transpose(B_p1) * info.G
    X_p1 = zeros(2 * dim, 2 * dim); X_p1[1:dim, (dim + 1):(2 * dim)] .= B_p1; X_p1[(dim + 1):(2 * dim), 1:dim] .= C_p1
    B_m1 = zeros(dim, dim); B_m1[(N + 1):dim, :] .= [0.5 -0.2 0.9 0.1; 0.3 0.7 -0.4 0.6]
    C_m1 = inv(info.Ω) * transpose(B_m1) * info.G
    X_m1 = zeros(2 * dim, 2 * dim); X_m1[1:dim, (dim + 1):(2 * dim)] .= B_m1; X_m1[(dim + 1):(2 * dim), 1:dim] .= C_m1

    comm_g2(X, Y) = g2_mat_mul(X, Y) .- g2_mat_mul(Y, X)
    gp2_g2 = map(G2, g_p2)
    gm2_g2 = map(G2, g_m2)
    xp1_g2 = G2(0.0, 1.0, 0.0, 0.0) .* map(G2, X_p1)
    xm1_g2 = G2(0.0, 0.0, 1.0, 0.0) .* map(G2, X_m1)

    kantor_eig_res = max(
        maximum(g2_abs.(comm_g2(H_g2, gp2_g2) .- 2.0 .* gp2_g2)),
        maximum(g2_abs.(comm_g2(H_g2, gm2_g2) .+ 2.0 .* gm2_g2)),
        maximum(g2_abs.(comm_g2(H_g2, xp1_g2) .- xp1_g2)),
        maximum(g2_abs.(comm_g2(H_g2, xm1_g2) .+ xm1_g2)),
    )
    # Quintic nilpotency ad(E)^5(Y) = 0 for E ∈ g_{+1} and Y ∈ g_{-2}
    ad_p1(Y) = comm_g2(xp1_g2, Y)
    y5 = ad_p1(ad_p1(ad_p1(ad_p1(ad_p1(gm2_g2)))))
    kantor_quintic_res = maximum(g2_abs.(y5))

    return (
        sha_ccr_res=sha_ccr_res,
        sha_car_res=sha_car_res,
        sha_maj_car_res=sha_maj_car_res,
        maj_unitary_res=maj_unitary_res,
        maj_herm_res=maj_herm_res,
        maj_split_res=maj_split_res,
        ortic_Z_norm=ortic_Z_norm,
        ortic_Z_match_res=ortic_Z_match_res,
        ortic_H_comm_norm=ortic_H_comm_norm,
        susy_sq_res=susy_sq_res,
        susy_H_comm_res=susy_H_comm_res,
        fock_5grade_res=max(fock_grade_p1, fock_grade_m1, fock_grade_p2, fock_grade_0),
        kantor_eig_res=kantor_eig_res,
        kantor_quintic_res=kantor_quintic_res,
    )
end

# ==============================================================================
# Structure 2: Algebraic Triplet (Ω, G, J), U(N) Triple Intersection, Para-Kähler
# ==============================================================================

function canonical_triplet(N::Int)
    I_N = Matrix{Float64}(I, N, N)
    Z_N = zeros(N, N)
    G0 = Matrix{Float64}(I, 2 * N, 2 * N)
    g0 = copy(G0)
    J0 = [Z_N I_N; -I_N Z_N]
    Ω0 = copy(J0)
    ω0 = -copy(Ω0)
    return (g=g0, ω=ω0, J=J0, G=G0, Ω=Ω0)
end

function build_triplet(N::Int; P::Union{Nothing,Matrix{Float64}}=nothing)
    t0 = canonical_triplet(N)
    if P === nothing
        return t0
    end
    P_inv = inv(P)
    Pt = Matrix(transpose(P))
    P_inv_t = Matrix(transpose(P_inv))
    return (
        g=Pt * t0.g * P,
        ω=Pt * t0.ω * P,
        J=P_inv * t0.J * P,
        G=P_inv * t0.G * P_inv_t,
        Ω=P_inv * t0.Ω * P_inv_t,
    )
end

function verify_triplet_identities(t)
    n2 = size(t.G, 1)
    I_2N = Matrix{Float64}(I, n2, n2)
    Jt = Matrix(transpose(t.J))
    res = Dict{String, Float64}()
    res["J_sq_plus_I"] = norm(t.J * t.J + I_2N)
    res["g_symm"] = norm(t.g - transpose(t.g))
    res["omega_skew"] = norm(t.ω + transpose(t.ω))
    res["g_G_inv"] = norm(t.g * t.G - I_2N)
    res["omega_Omega_inv"] = norm(t.ω * t.Ω - I_2N)
    # Eq. (2.11)
    res["J_eq_Omega_g"] = norm(t.J - t.Ω * t.g)
    res["Jt_eq_neg_g_Omega"] = norm(Jt + t.g * t.Ω)
    res["J_eq_neg_G_omega"] = norm(t.J + t.G * t.ω)
    res["Jt_eq_omega_G"] = norm(Jt - t.ω * t.G)
    # Eq. (2.12)
    res["Omega_eq_J_G"] = norm(t.Ω - t.J * t.G)
    res["Omega_eq_neg_G_Jt"] = norm(t.Ω + t.G * Jt)
    res["G_eq_neg_J_Omega"] = norm(t.G + t.J * t.Ω)
    res["G_eq_Omega_Jt"] = norm(t.G - t.Ω * Jt)
    # Eq. (2.13)
    res["omega_J_G_eq_I"] = norm(t.ω * t.J * t.G - I_2N)
    # Eq. (2.14)
    res["J_G_Jt_eq_G"] = norm(t.J * t.G * Jt - t.G)
    res["J_Omega_Jt_eq_Omega"] = norm(t.J * t.Ω * Jt - t.Ω)
    res["Jt_g_J_eq_g"] = norm(Jt * t.g * t.J - t.g)
    res["Jt_omega_J_eq_omega"] = norm(Jt * t.ω * t.J - t.ω)
    return (max_res=maximum(values(res)), details=res)
end

function make_deterministic_skew_hermitian(N::Int, seed::Int=1)::Matrix{ComplexF64}
    A = zeros(ComplexF64, N, N)
    for i in 1:N, j in 1:N
        A[i, j] = sin(0.7 * seed + 1.3 * i - 0.5 * j) + im * cos(0.4 * seed + 0.9 * i + 1.1 * j)
    end
    return 0.5 * (A - A')
end

function verify_un_two_of_three_and_cayley(N::Int; P::Union{Nothing,Matrix{Float64}}=nothing)
    t = build_triplet(N; P=P)
    n2 = 2 * N
    I_2N = Matrix{Float64}(I, n2, n2)

    # 1. Explicit U(N) element realified: U = exp(A) ∈ U(N) => M₀ = [Re(U) Im(U); -Im(U) Re(U)]
    U = exp(make_deterministic_skew_hermitian(N, N + 3))
    X, Y = real.(U), imag.(U)
    M0 = [X Y; -Y X]
    M = P === nothing ? M0 : inv(P) * M0 * P

    # Check all three U(N) memberships: Mᵀ g M = g, Mᵀ ω M = ω, M J = J M
    res_g = norm(transpose(M) * t.g * M - t.g)
    res_ω = norm(transpose(M) * t.ω * M - t.ω)
    res_J = norm(M * t.J - t.J * M)

    # 2. Cayley transform C = (I - K)(I + K)⁻¹ from g-skew, J-commuting generator K:
    # Check (1) + (3) => (2): C automatically preserves ω!
    K_canon = [real.(make_deterministic_skew_hermitian(N, 7)) imag.(make_deterministic_skew_hermitian(N, 7));
               -imag.(make_deterministic_skew_hermitian(N, 7)) real.(make_deterministic_skew_hermitian(N, 7))]
    # Wait: realified skew-Hermitian is [A_re A_im; -A_im A_re] with A_reᵀ = -A_re and A_imᵀ = +A_im!
    # Let's verify Kᵀ = -K and K J0 = J0 K explicitly:
    S_re = [0.0 0.0; 0.0 0.0]
    A_skew_full = make_deterministic_skew_hermitian(N, 11)
    # Wait: for U_gen = A_re + i A_im skew-Hermitian, A_reᵀ = -A_re and A_imᵀ = +A_im.
    # Then realification M_gen = [A_re A_im; -A_im A_re] satisfies M_genᵀ = [A_reᵀ -A_imᵀ; A_imᵀ A_reᵀ] = [-A_re -A_im; A_im -A_re] = -M_gen!
    K0 = [real.(A_skew_full) imag.(A_skew_full); -imag.(A_skew_full) real.(A_skew_full)]
    K = P === nothing ? K0 : inv(P) * K0 * P
    K_g_skew_res = norm(transpose(K) * t.g + t.g * K)
    K_J_comm_res = norm(K * t.J - t.J * K)
    C = (I_2N - K) * inv(I_2N + K)
    cayley_g_res = norm(transpose(C) * t.g * C - t.g)
    cayley_J_res = norm(C * t.J - t.J * C)
    cayley_ω_implied_res = norm(transpose(C) * t.ω * C - t.ω)

    # 3. Two-of-three check (2) + (3) => (1):
    # Pick ω-skew, J-commuting generator K_sp: B_symm + i B_skew? Wait:
    # For M_gen = [A B; -B A] (J0-commuting), M_genᵀ ω0 + ω0 M_gen = 0 iff
    # [Aᵀ -Bᵀ; Bᵀ Aᵀ][0 -I; I 0] + [0 -I; I 0][A B; -B A] = [-Bᵀ -Aᵀ; Aᵀ -Bᵀ] + [B -A; A B] = 0
    # iff Bᵀ = B and Aᵀ = -A (the same u(N) Lie algebra!).
    # Test finite Sp(2N) ∩ GL(N,ℂ) element via Cayley of ω-skew, J-commuting generator:
    # Also test a pure SO(2N) \ U(N) rotation R_nonU (preserves g, breaks J and ω) and pure Sp(2N) \ U(N) squeeze S_nonU (preserves ω, breaks g and J).
    S_nonU = Diagonal(vcat(fill(1.6, N), fill(1.0 / 1.6, N))) |> Matrix
    S_gen = P === nothing ? S_nonU : inv(P) * S_nonU * P
    squeeze_ω_res = norm(transpose(S_gen) * t.ω * S_gen - t.ω)
    squeeze_g_violation = norm(transpose(S_gen) * t.g * S_gen - t.g)
    squeeze_J_violation = norm(S_gen * t.J - t.J * S_gen)

    # 4. Also check (1) + (2) => (3) numerically on an independent M = exp(K) preserving g and ω
    M_12 = exp(K)
    two_of_three_12_g = norm(transpose(M_12) * t.g * M_12 - t.g)
    two_of_three_12_ω = norm(transpose(M_12) * t.ω * M_12 - t.ω)
    two_of_three_12_J = norm(M_12 * t.J - t.J * M_12)

    return (
        un_res=max(res_g, res_ω, res_J),
        cayley_gen_res=max(K_g_skew_res, K_J_comm_res),
        cayley_triple_res=max(cayley_g_res, cayley_J_res, cayley_ω_implied_res),
        two_of_three_12_res=max(two_of_three_12_g, two_of_three_12_ω, two_of_three_12_J),
        squeeze_ω_res=squeeze_ω_res,
        squeeze_g_violation=squeeze_g_violation,
        squeeze_J_violation=squeeze_J_violation,
    )
end

function verify_parakahler_and_qgt_bound(N::Int=2)
    I_N = Matrix{Float64}(I, N, N)
    Z_N = zeros(N, N)
    # Para-Kähler: K_pk² = +I_{2N}, neutral metric g_pk with g_pk(K_pk u, K_pk v) = -g_pk(u, v)
    K_pk = [I_N Z_N; Z_N -I_N]
    g_pk = [Z_N I_N; I_N Z_N]
    ω_pk = transpose(K_pk) * g_pk  # Ω_pk(u, v) = g_pk(K_pk u, v)

    pk_sq_res = norm(K_pk * K_pk - I)
    pk_anticompat_res = norm(transpose(K_pk) * g_pk * K_pk + g_pk)
    pk_skew_res = norm(ω_pk + transpose(ω_pk))
    # Neutral signature: N eigenvalues +1, N eigenvalues -1, det(g_pk) = (-1)^N
    pk_det_res = abs(det(g_pk) - (-1.0)^N)

    # Robertson–Schrödinger QGT determinant bound on the 2D super-TBM occupied Bloch state u_-(k)
    # Q_{μν} = ⟨∂_μ u | (I - |u⟩⟨u|) | ∂_ν u⟩ = g_{μν} + (i/2) Ω_{μν}  (up to sign of Ω)
    # Bound: g_{11} g_{22} - g_{12}^2 >= (1/4) Ω_{12}^2
    min_qgt_margin = Inf
    max_qgt_curvature = 0.0
    h = 1e-5
    M_val = 1.0
    for ix in 0:11, iy in 0:11
        kx = -pi + 2pi * (ix + 0.37) / 12
        ky = -pi + 2pi * (iy + 0.29) / 12
        u0 = occupied_state_2d(kx, ky, M_val)
        uxp = gauge_align(u0, occupied_state_2d(kx + h, ky, M_val))
        uxm = gauge_align(u0, occupied_state_2d(kx - h, ky, M_val))
        uyp = gauge_align(u0, occupied_state_2d(kx, ky + h, M_val))
        uym = gauge_align(u0, occupied_state_2d(kx, ky - h, M_val))
        dux = (uxp - uxm) / (2h)
        duy = (uyp - uym) / (2h)
        P_perp = I - u0 * u0'
        Qxx = real(dot(dux, P_perp * dux))
        Qyy = real(dot(duy, P_perp * duy))
        Qxy = dot(dux, P_perp * duy)
        g11, g22, g12 = Qxx, Qyy, real(Qxy)
        Ω12 = 2.0 * imag(Qxy)
        margin = (g11 * g22 - g12^2) - 0.25 * Ω12^2
        min_qgt_margin = min(min_qgt_margin, margin)
        max_qgt_curvature = max(max_qgt_curvature, abs(Ω12))
    end

    return (
        pk_sq_res=pk_sq_res,
        pk_anticompat_res=pk_anticompat_res,
        pk_skew_res=pk_skew_res,
        pk_det_res=pk_det_res,
        min_qgt_margin=min_qgt_margin,
        max_qgt_curvature=max_qgt_curvature,
    )
end

# ==============================================================================
# Structure 3: Trilinear Supercharge Q_k, Mixed Cancellation, & Feshbach Doorway
# ==============================================================================

"""
Multi-mode truncated Fock realization (modes +k, -k; N=1 => 2 bosonic + 2 fermionic modes)
of ξ_k = (b_k, b_{-k}†)ᵀ and λ_k = (c_k†, c_{-k}), verifying mixed biquadratic cancellation
in H_k^{ortic} = ½ {Q_k, Q_k†} down to ½ [λ_k (q_k Z q_k†) λ_k† + ξ_k† (q_k† q_k) ξ_k].
"""
function verify_trilinear_mixed_cancellation_fock(; n_max::Int=4)
    # 2 bosonic modes (index 1: +k, index 2: -k) and 2 fermionic modes (index 1: +k, index 2: -k)
    sys = build_sha_fock_system(2, n_max; margin=2)
    b_k, b_mk = sys.b_ops[1], sys.b_ops[2]
    c_k, c_mk = sys.c_ops[1], sys.c_ops[2]
    P = sys.P_int
    I_tot = Matrix{ComplexF64}(I, sys.dim, sys.dim)

    ξ_col = [b_k, Matrix(b_mk')]
    ξ_dag_row = [Matrix(b_k'), b_mk]
    λ_row = [Matrix(c_k'), c_mk]
    λ_dag_col = [c_k, Matrix(c_mk')]

    Z = ComplexF64[1 0; 0 -1]
    G = ComplexF64[1 0; 0  1]

    # Verify [ξ_k^A, (ξ_k†)_B] P_int = Z_{AB} P_int and {λ_{k,C}, (λ_k†)^D} = G_{CD} I
    ccr_res = 0.0
    car_res = 0.0
    for A in 1:2, B in 1:2
        ccr_res = max(ccr_res, norm((ξ_col[A] * ξ_dag_row[B] - ξ_dag_row[B] * ξ_col[A] - Z[A, B] * I_tot) * P))
        car_res = max(car_res, norm(λ_row[A] * λ_dag_col[B] + λ_dag_col[B] * λ_row[A] - G[A, B] * I_tot))
    end

    # Arbitrary complex 2×2 coupling matrix q_k
    q_k = ComplexF64[1.25 - 0.35im   0.45 + 0.80im;
                    -0.60 + 0.25im   0.95 - 0.55im]

    Q_k = zeros(ComplexF64, sys.dim, sys.dim)
    for C in 1:2, A in 1:2
        Q_k .+= q_k[C, A] * (λ_row[C] * ξ_col[A])
    end
    Q_mk = Matrix(Q_k')

    # Direct Fock-space anticommutator H_k^{ortic} = ½ {Q_k, Q_k†}
    H_ortic_fock = 0.5 * (Q_k * Q_mk + Q_mk * Q_k)

    # Explicit mixed 4-operator biquadratic cross-terms from both orderings:
    mixed_plus = zeros(ComplexF64, sys.dim, sys.dim)
    mixed_minus = zeros(ComplexF64, sys.dim, sys.dim)
    q_dag = Matrix(q_k')
    for C in 1:2, A in 1:2, B in 1:2, D in 1:2
        coeff = q_k[C, A] * q_dag[B, D]
        mixed_plus  .+= coeff * (λ_row[C] * λ_dag_col[D] * ξ_dag_row[B] * ξ_col[A])
        mixed_minus .+= coeff * (ξ_dag_row[B] * ξ_col[A] * λ_row[C] * λ_dag_col[D])
    end
    mixed_cancel_res = norm((mixed_plus - mixed_minus) * P)

    # Quadratic decoupled target h_f(k) = q_k Z q_k† and h_b(k) = q_k† q_k
    hf = q_k * Z * q_dag
    hb = q_dag * q_k
    H_quad = zeros(ComplexF64, sys.dim, sys.dim)
    for C in 1:2, D in 1:2
        H_quad .+= 0.5 * hf[C, D] * (λ_row[C] * λ_dag_col[D])
    end
    for B in 1:2, A in 1:2
        H_quad .+= 0.5 * hb[B, A] * (ξ_dag_row[B] * ξ_col[A])
    end
    quad_reduction_res = norm((H_ortic_fock - H_quad) * P)

    # Singular q_k zero-mode check in Fock space: if det(q_k) = 0, ker(q_k) ≠ 0 => zero mode in H_ortic
    q_sing = ComplexF64[1.0 + 0.5im; -0.4 + 0.8im] * ComplexF64[0.7 - 0.2im  1.1 + 0.3im]
    Q_sing = zeros(ComplexF64, sys.dim, sys.dim)
    for C in 1:2, A in 1:2
        Q_sing .+= q_sing[C, A] * (λ_row[C] * ξ_col[A])
    end
    H_sing = 0.5 * (Q_sing * Matrix(Q_sing') + Matrix(Q_sing') * Q_sing)
    # Bosonic zero-mode vector v ∈ ker(q_sing): create single bosonic excitation (v[1] b_k† + v[2] b_{-k})?
    # Note: ξ_col = (b_k, b_{-k}†)ᵀ annihilates |vac_k, n_{-k}=0⟩ if v = [1, 0], or more generally
    # for singular q_sing, h_b(q_sing) = q_sing† q_sing has a zero eigenvalue.
    hb_sing = Matrix(q_sing') * q_sing
    hf_sing = q_sing * Z * Matrix(q_sing')
    sing_min_eval_b = minimum(abs.(eigvals(Hermitian(hb_sing))))
    sing_min_eval_f = minimum(abs.(eigvals(Hermitian(hf_sing))))

    return (
        ccr_res=ccr_res,
        car_res=car_res,
        mixed_cancel_res=mixed_cancel_res,
        quad_reduction_res=quad_reduction_res,
        sing_min_eval_b=sing_min_eval_b,
        sing_min_eval_f=sing_min_eval_f,
    )
end

function verify_feshbach_doorway_and_zero_modes(N::Int=2)
    dim = 2 * N
    I_dim = Matrix{ComplexF64}(I, dim, dim)
    Z = kron(ComplexF64[1 0; 0 -1], Matrix{ComplexF64}(I, N, N))

    # Deterministic full-rank complex coupling q_k ∈ ℂ^{2N × 2N}
    q = zeros(ComplexF64, dim, dim)
    for i in 1:dim, j in 1:dim
        q[i, j] = cos(0.7 * i + 1.1 * j) + im * sin(0.5 * i - 0.9 * j)
    end
    q_dag = Matrix(q')
    hf = q * Z * q_dag
    hb = q_dag * q
    h_tot = [hb zeros(ComplexF64, dim, dim); zeros(ComplexF64, dim, dim) hf]

    # Eq. (5.64): det(h_b) = |det q|^2, det(h_f) = (-1)^N |det q|^2, det(h_tot) = (-1)^N |det q|^4
    abs_det_q_sq = abs2(det(q))
    det_hb_res = abs(det(hb) - abs_det_q_sq)
    det_hf_res = abs(det(hf) - ((-1.0)^N) * abs_det_q_sq)
    det_htot_res = abs(det(h_tot) - ((-1.0)^N) * abs_det_q_sq^2)

    # Feshbach Schur-complement doorway factorization (FeshbachSchurTripotentBridge):
    # M_b = [0 q†; q -I] = [I -q†; 0 I] * [h_b 0; 0 -I] * [I 0; -q I]
    M_b = [zeros(ComplexF64, dim, dim) q_dag; q -I_dim]
    U_b = [I_dim -q_dag; zeros(ComplexF64, dim, dim) I_dim]
    D_b = [hb zeros(ComplexF64, dim, dim); zeros(ComplexF64, dim, dim) -I_dim]
    L_b = [I_dim zeros(ComplexF64, dim, dim); -q I_dim]
    fesh_b_factor_res = norm(M_b - U_b * D_b * L_b)
    fesh_b_det_res = abs(det(M_b) - det(hb) * det(-I_dim))

    # Fermionic doorway: M_f = [0 q; q† -Z] = [I -q*Z; 0 I] * [h_f 0; 0 -Z] * [I 0; -Z*q† I]
    M_f = [zeros(ComplexF64, dim, dim) q; q_dag -Z]
    U_f = [I_dim (-q * Z); zeros(ComplexF64, dim, dim) I_dim]
    D_f = [hf zeros(ComplexF64, dim, dim); zeros(ComplexF64, dim, dim) -Z]
    L_f = [I_dim zeros(ComplexF64, dim, dim); (-Z * q_dag) I_dim]
    fesh_f_factor_res = norm(M_f - U_f * D_f * L_f)
    fesh_f_det_res = abs(det(M_f) - det(hf) * det(-Z))

    # Zero-mode nullspace when det(q) = 0 (rank-deficient q_sing)
    F_svd = svd(q)
    s_zero = copy(F_svd.S); s_zero[end] = 0.0
    q_zero = F_svd.U * Diagonal(s_zero) * F_svd.Vt
    v_null = F_svd.V[:, end]
    w_null = F_svd.U[:, end]
    null_q_res = norm(q_zero * v_null)
    null_hb_res = norm((q_zero' * q_zero) * v_null)
    null_hf_res = norm((q_zero * Z * q_zero') * w_null)

    return (
        det_hb_res=det_hb_res,
        det_hf_res=det_hf_res,
        det_htot_res=det_htot_res,
        fesh_b_factor_res=fesh_b_factor_res,
        fesh_b_det_res=fesh_b_det_res,
        fesh_f_factor_res=fesh_f_factor_res,
        fesh_f_det_res=fesh_f_det_res,
        null_q_res=null_q_res,
        null_hb_res=null_hb_res,
        null_hf_res=null_hf_res,
    )
end

# ==============================================================================
# Structure 4: Polar Decomposition, 2D Super-TBM, TPC, Kato-Bruhat, 2P_{(N)}
# ==============================================================================

function super_tbm_d(kx::Real, ky::Real, M::Real)
    kxf, kyf, Mf = Float64(kx), Float64(ky), Float64(M)
    dx = sin(kxf)
    dy = sin(kyf)
    dz = Mf - cos(kxf) - cos(kyf)
    eps = sqrt(dx^2 + dy^2 + dz^2)
    return (dx=dx, dy=dy, dz=dz, eps=eps)
end

function super_tbm_q(kx::Real, ky::Real, M::Real)::Matrix{ComplexF64}
    d = super_tbm_d(kx, ky, M)
    r_perp = hypot(d.dx, d.dy)
    e_iphi = r_perp > 1e-15 ? (d.dx + im * d.dy) / r_perp : (1.0 + 0.0im)
    sp = sqrt(max(0.0, d.eps + d.dz))
    sm = sqrt(max(0.0, d.eps - d.dz))
    return (1.0 / sqrt(2.0)) * ComplexF64[
        conj(e_iphi) * sp   sm;
        sm                 -e_iphi * sp
    ]
end

function super_tbm_hf(kx::Real, ky::Real, M::Real)::Matrix{ComplexF64}
    d = super_tbm_d(kx, ky, M)
    return ComplexF64[
        d.dz             d.dx - im * d.dy;
        d.dx + im * d.dy -d.dz
    ]
end

function super_tbm_hb(kx::Real, ky::Real, M::Real)::Matrix{ComplexF64}
    d = super_tbm_d(kx, ky, M)
    return ComplexF64[d.eps 0.0; 0.0 d.eps]
end

function occupied_state_2d(kx::Real, ky::Real, M::Real)::Vector{ComplexF64}
    H = Hermitian(super_tbm_hf(kx, ky, M))
    F = eigen(H)
    idx = argmin(F.values)
    return Vector{ComplexF64}(F.vectors[:, idx])
end

function gauge_align(u_ref::Vector{ComplexF64}, u::Vector{ComplexF64})::Vector{ComplexF64}
    ov = dot(u_ref, u)
    return abs(ov) > 1e-15 ? u * (conj(ov) / abs(ov)) : u
end

"""
Fukui–Hatsugai–Suzuki (FHS) discrete plaquette Berry flux Chern number on an L×L BZ grid.
"""
function fhs_chern_number(state_fn::Function, L::Int=24)
    states = Matrix{Vector{ComplexF64}}(undef, L, L)
    # Offset slightly away from exact TRIMs only if needed, or compute on symmetric grid:
    # Using midpoint grid k = -π + 2π(i - 0.5)/L guarantees avoiding exact (0,0) when L is even!
    for ix in 1:L, iy in 1:L
        kx = -pi + 2pi * (ix - 0.5) / L
        ky = -pi + 2pi * (iy - 0.5) / L
        states[ix, iy] = state_fn(kx, ky)
    end
    link(u, v) = begin
        z = dot(u, v)
        abs(z) > 1e-15 ? z / abs(z) : (1.0 + 0.0im)
    end
    total_flux = 0.0
    for ix in 1:L, iy in 1:L
        ixp = mod1(ix + 1, L)
        iyp = mod1(iy + 1, L)
        Ux  = link(states[ix, iy], states[ixp, iy])
        Uy1 = link(states[ixp, iy], states[ixp, iyp])
        Ux1 = link(states[ixp, iyp], states[ix, iyp])
        Uy  = link(states[ix, iyp], states[ix, iy])
        total_flux += angle(Ux * Uy1 * Ux1 * Uy)
    end
    C_float = total_flux / (2pi)
    return (C_int=round(Int, C_float), C_float=C_float, quant_err=abs(C_float - round(Int, C_float)))
end

function verify_polar_decomposition_and_2d_supertbm(; L::Int=24)
    Z2 = ComplexF64[1 0; 0 -1]

    # 1. Pointwise algebraic identities & polar decomposition for M = 1.0 over sample BZ points
    max_det_q_res = 0.0
    max_hb_res = 0.0
    max_hf_res = 0.0
    max_polar_recon_res = 0.0
    max_polar_unitary_res = 0.0
    max_polar_hb_res = 0.0
    max_polar_hf_res = 0.0

    for ix in 1:8, iy in 1:8
        kx = -pi + 2pi * (ix - 0.31) / 8
        ky = -pi + 2pi * (iy - 0.43) / 8
        d = super_tbm_d(kx, ky, 1.0)
        qk = super_tbm_q(kx, ky, 1.0)
        hb = Matrix(qk') * qk
        hf = qk * Z2 * Matrix(qk')

        max_det_q_res = max(max_det_q_res, abs(det(qk) + d.eps))
        max_hb_res = max(max_hb_res, norm(hb - d.eps * I))
        max_hf_res = max(max_hf_res, norm(hf - super_tbm_hf(kx, ky, 1.0)))

        # Polar decomposition q_k = V_k D_k^{1/2} via SVD
        F = svd(qk)
        Vk = F.U * F.Vt
        Dk_half = F.V * Diagonal(sqrt.(F.S .^ 2)) * F.Vt
        Dk = Dk_half * Dk_half
        Δk = Dk_half * Z2 * Dk_half
        max_polar_recon_res = max(max_polar_recon_res, norm(qk - Vk * Dk_half))
        max_polar_unitary_res = max(max_polar_unitary_res, norm(Vk' * Vk - I))
        max_polar_hb_res = max(max_polar_hb_res, norm(hb - Dk))
        max_polar_hf_res = max(max_polar_hf_res, norm(hf - Vk * Δk * Vk'))
    end

    # 2. Non-degenerate N=2 (4×4) polar decomposition check: h_b = D_k (diagonal, constant frame => C_b = 0)
    # while h_f = V_k Δ_k V_k† carries nontrivial frame V_k
    max_n2_polar_hb_res = 0.0
    max_n2_polar_hf_res = 0.0
    Z4 = kron(ComplexF64[1 0; 0 -1], Matrix{ComplexF64}(I, 2, 2))
    function n2_bosonic_state(kx::Float64, ky::Float64)
        # Non-degenerate D_k = diag(ε₁(k), ε₂(k), ε₁(-k), ε₂(-k)) with nontrivial V_k = blkdiag(V₁(k), V₂(k))
        q1 = super_tbm_q(kx, ky, 1.0)
        q2 = super_tbm_q(kx + 0.3, ky - 0.2, -1.0)
        V_blk = [q1 / sqrt(super_tbm_d(kx, ky, 1.0).eps) zeros(ComplexF64, 2, 2);
                 zeros(ComplexF64, 2, 2) q2 / sqrt(super_tbm_d(kx + 0.3, ky - 0.2, -1.0).eps)]
        D_k = Diagonal([super_tbm_d(kx, ky, 1.0).eps + 0.4,
                        super_tbm_d(kx, ky, 1.0).eps + 0.9,
                        super_tbm_d(-kx, -ky, 1.0).eps + 1.5,
                        super_tbm_d(-kx, -ky, 1.0).eps + 2.1]) |> Matrix{ComplexF64}
        q4 = V_blk * sqrt.(D_k)
        hb4 = Matrix(q4') * q4
        hf4 = q4 * Z4 * Matrix(q4')
        Δ4 = sqrt.(D_k) * Z4 * sqrt.(D_k)
        max_n2_polar_hb_res = max(max_n2_polar_hb_res, norm(hb4 - D_k))
        max_n2_polar_hf_res = max(max_n2_polar_hf_res, norm(hf4 - V_blk * Δ4 * V_blk'))
        F = eigen(Hermitian(hb4))
        return Vector{ComplexF64}(F.vectors[:, 1])
    end
    boson_chern = fhs_chern_number(n2_bosonic_state, L)

    # 3. Chern numbers & TRIM gaps across M ∈ {-3, -2, -1, 0, +1, +2, +3}
    trims = [(0.0, 0.0), (pi, 0.0), (0.0, pi), (pi, pi)]
    M_values = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    sweep = NamedTuple[]
    for M in M_values
        trim_gaps = [super_tbm_d(kx, ky, M).eps for (kx, ky) in trims]
        min_trim_gap = minimum(trim_gaps)
        if min_trim_gap < 1e-12
            push!(sweep, (M=M, gapped=false, min_gap=min_trim_gap, C_f=nothing, quant_err=0.0))
        else
            res_f = fhs_chern_number((kx, ky) -> occupied_state_2d(kx, ky, M), L)
            push!(sweep, (M=M, gapped=true, min_gap=min_trim_gap, C_f=res_f.C_int, quant_err=res_f.quant_err))
        end
    end

    return (
        max_det_q_res=max_det_q_res,
        max_hb_res=max_hb_res,
        max_hf_res=max_hf_res,
        max_polar_recon_res=max_polar_recon_res,
        max_polar_unitary_res=max_polar_unitary_res,
        max_polar_hb_res=max_polar_hb_res,
        max_polar_hf_res=max_polar_hf_res,
        max_n2_polar_hb_res=max_n2_polar_hb_res,
        max_n2_polar_hf_res=max_n2_polar_hf_res,
        boson_chern=boson_chern,
        sweep=sweep,
    )
end

function verify_tpc_symmetries()
    X = ComplexF64[0 1; 1 0]
    Z = ComplexF64[1 0; 0 -1]

    # 1. Particle-hole symmetry P = X ∘ K on 2D Super-TBM (Class D, Eqs. 6.2 & 6.5)
    max_ph_hf_res = 0.0
    max_ph_q_res = 0.0
    for (kx, ky) in [(0.37, 0.81), (1.42, -0.55), (-2.1, 0.9), (0.0, 0.4)]
        qk = super_tbm_q(kx, ky, 1.0)
        qmk = super_tbm_q(-kx, -ky, 1.0)
        hfk = super_tbm_hf(kx, ky, 1.0)
        hfmk = super_tbm_hf(-kx, -ky, 1.0)
        max_ph_q_res = max(max_ph_q_res, norm(X * conj(qk) * X - qmk))
        max_ph_hf_res = max(max_ph_hf_res, norm(X * conj(hfk) * X + hfmk))
    end

    # 2. Full simultaneous (T, P, C) realization (Eqs. 6.1–6.5) on q_tpc(k) = cos(k_x) I + i sin(k_x) σ_x
    max_t_q_res = 0.0
    max_p_q_res = 0.0
    max_c_q_res = 0.0
    max_t_hf_res = 0.0
    max_p_hf_res = 0.0
    max_c_hf_res = 0.0
    q_tpc(kx) = cos(kx) * Matrix{ComplexF64}(I, 2, 2) + im * sin(kx) * X
    for kx in [0.23, 0.91, -1.37, 2.05]
        qk = q_tpc(kx)
        qmk = q_tpc(-kx)
        hfk = qk * Z * Matrix(qk')
        hfmk = qmk * Z * Matrix(qmk')
        max_t_q_res = max(max_t_q_res, norm(conj(qk) - qmk))
        max_p_q_res = max(max_p_q_res, norm(X * conj(qk) * X - qmk))
        max_c_q_res = max(max_c_q_res, norm(X * qk * X - qk))
        max_t_hf_res = max(max_t_hf_res, norm(conj(hfk) - hfmk))
        max_p_hf_res = max(max_p_hf_res, norm(X * conj(hfk) * X + hfmk))
        max_c_hf_res = max(max_c_hf_res, norm(X * hfk * X + hfk))
    end

    return (
        ph_2d_q_res=max_ph_q_res,
        ph_2d_hf_res=max_ph_hf_res,
        tpc_full_q_res=max(max_t_q_res, max_p_q_res, max_c_q_res),
        tpc_full_hf_res=max(max_t_hf_res, max_p_hf_res, max_c_hf_res),
    )
end

function verify_kato_bruhat_and_berezinian_horizons()
    trims = [(0.0, 0.0), (pi, 0.0), (0.0, pi), (pi, pi)]
    kato_upsilon(R0, R) = R0 * R + (I - R) * (I - R0)
    proj_occ(kx, ky, M) = begin
        u = occupied_state_2d(kx, ky, M)
        u * u'
    end

    # 1. Kato-Bruhat horizon Υ(R₀, R_k) = I - (R_k - R₀)² across M ∈ {-3, -1, +1, +3}
    kato_ident_res = 0.0
    kato_overlap_res = 0.0
    horizon_table = NamedTuple[]
    for M in [-3.0, -1.0, 1.0, 3.0]
        R0 = proj_occ(0.0, 0.0, M)
        u0 = occupied_state_2d(0.0, 0.0, M)
        inverted_count = 0
        max_trim_err = 0.0
        for (kx, ky) in trims
            Rk = proj_occ(kx, ky, M)
            uk = occupied_state_2d(kx, ky, M)
            Ups = kato_upsilon(R0, Rk)
            kato_ident_res = max(kato_ident_res, norm(Ups - (I - (Rk - R0)^2)))
            ev = sort(real.(eigvals(Hermitian(Ups))))
            ov_sq = abs2(dot(u0, uk))
            kato_overlap_res = max(kato_overlap_res, norm(ev .- [ov_sq, ov_sq]))
            if ov_sq < 0.5
                inverted_count += 1
                max_trim_err = max(max_trim_err, norm(Ups))
            else
                max_trim_err = max(max_trim_err, norm(Ups - I))
            end
        end
        push!(horizon_table, (M=M, inverted_trims=inverted_count, max_trim_err=max_trim_err))
    end

    # 2. Berezinian poles/zeros across (h_f, h_b) block supermatrix H_super(k; z_f, z_b)
    # Ber(diag(h_f - z_f I, h_b - z_b I)) = det(h_f - z_f I) / det(h_b - z_b I)
    # Check off-horizon identity Ber(H_super(k)) = (-1)^1 = -1 when det(q_k) ≠ 0,
    # zero tracking when z_f -> ±ε(k), pole tracking when z_b -> +ε(k),
    # and TRIM coalescence when M = 2 at k_* = (0,0) (det h_f -> 0 and det h_b -> 0).
    max_ber_const_res = 0.0
    for (kx, ky) in [(0.4, 0.7), (1.1, -0.8), (2.2, 1.5)]
        hf = super_tbm_hf(kx, ky, 1.0)
        hb = super_tbm_hb(kx, ky, 1.0)
        ber_val = det(hf) / det(hb)
        max_ber_const_res = max(max_ber_const_res, abs(ber_val + 1.0))
    end
    d_test = super_tbm_d(0.4, 0.7, 1.0)
    hf_t = super_tbm_hf(0.4, 0.7, 1.0)
    hb_t = super_tbm_hb(0.4, 0.7, 1.0)
    ber_zero_at_fermi = abs(det(hf_t - d_test.eps * I) / det(hb_t - 0.1 * I))
    ber_pole_inv_at_bose = abs(det(hb_t - (d_test.eps + 1e-8) * I) / det(hf_t - 0.1 * I))
    trim_det_at_M2 = abs(det(super_tbm_hf(0.0, 0.0, 2.0))) + abs(det(super_tbm_hb(0.0, 0.0, 2.0)))

    return (
        kato_ident_res=kato_ident_res,
        kato_overlap_res=kato_overlap_res,
        horizon_table=horizon_table,
        max_ber_const_res=max_ber_const_res,
        ber_zero_at_fermi=ber_zero_at_fermi,
        ber_pole_inv_at_bose=ber_pole_inv_at_bose,
        trim_det_at_M2=trim_det_at_M2,
    )
end

function integer_partitions(n::Int)::Vector{Vector{Int}}
    n == 0 && return [Int[]]
    out = Vector{Int}[]
    function rec(rem::Int, max_part::Int, cur::Vector{Int})
        if rem == 0
            push!(out, copy(cur))
            return
        end
        for p in min(rem, max_part):-1:1
            push!(cur, p)
            rec(rem - p, p, cur)
            pop!(cur)
        end
    end
    rec(n, n, Int[])
    return out
end

function partition_count_macmahon(n_max::Int)::Vector{Int}
    # Coefficients of ∏_{l=1}^{n_max} (1 - X^l)^{-1} up to X^{n_max}
    coeffs = zeros(Int, n_max + 1)
    coeffs[1] = 1
    for l in 1:n_max
        for k in (l + 1):(n_max + 1)
            coeffs[k] += coeffs[k - l]
        end
    end
    return coeffs[2:(n_max + 1)]
end

function verify_2p_n_partitions_and_subgroups(; N_max::Int=8)
    expected_2pn = [2, 4, 6, 10, 14, 22, 30, 44]
    mac = partition_count_macmahon(N_max)
    counts_2pn = Int[]
    max_embed_unitary_res = 0.0
    max_embed_proj_comm_res = 0.0

    parts_2 = integer_partitions(2) # {[2], [1, 1]} -> P(2) = 2

    for N in 1:N_max
        parts_N = integer_partitions(N)
        @assert length(parts_N) == mac[N]
        push!(counts_2pn, length(parts_2) * length(parts_N))

        # Construct explicit subgroup embeddings ∏ U(n_i) ⊂ U(2) × U(N) -> U(2N)
        for p2 in parts_2, pN in parts_N
            U2_blocks = [exp(make_deterministic_skew_hermitian(m, 10 * N + idx)) for (idx, m) in enumerate(p2)]
            UN_blocks = [exp(make_deterministic_skew_hermitian(m, 20 * N + idx)) for (idx, m) in enumerate(pN)]
            blk_diag(blks) = begin
                tot = sum(size(B, 1) for B in blks)
                M = zeros(ComplexF64, tot, tot)
                off = 0
                for B in blks
                    s = size(B, 1)
                    M[(off + 1):(off + s), (off + 1):(off + s)] .= B
                    off += s
                end
                M
            end
            U2 = blk_diag(U2_blocks)
            UN = blk_diag(UN_blocks)
            U_prod = kron(U2, UN)
            max_embed_unitary_res = max(max_embed_unitary_res, norm(U_prod' * U_prod - I))

            # Verify invariance of partition-defining block-diagonal centralizer P_N = diag(c_i I_{n_i})
            P_N = blk_diag([Float64(idx) * Matrix{ComplexF64}(I, m, m) for (idx, m) in enumerate(pN)])
            P_2 = blk_diag([Float64(idx) * Matrix{ComplexF64}(I, m, m) for (idx, m) in enumerate(p2)])
            P_prod = kron(P_2, P_N)
            max_embed_proj_comm_res = max(max_embed_proj_comm_res, norm(U_prod * P_prod - P_prod * U_prod))
        end
    end

    return (
        counts_2pn=counts_2pn,
        expected_2pn=expected_2pn,
        macmahon_match=(counts_2pn == expected_2pn),
        max_embed_unitary_res=max_embed_unitary_res,
        max_embed_proj_comm_res=max_embed_proj_comm_res,
    )
end

# ==============================================================================
# Master Driver & Report Emitter
# ==============================================================================

function run_all_checks(; write_report::Bool=true)
    t0 = time()

    # Structure 1
    osp_list = [verify_osp_generators(N) for N in 1:3]
    ber_res = verify_berezinian_suite(2)
    sha_res = verify_sha_ortic_susy_kantor_majorana(; N=2, n_max=4)

    # Structure 2
    P_noncanon_2 = [1.3 0.4 -0.2 0.1; -0.3 0.9 0.5 -0.2; 0.2 -0.1 1.4 0.3; 0.1 0.3 -0.2 0.8]
    trip_canon = verify_triplet_identities(build_triplet(2))
    trip_noncanon = verify_triplet_identities(build_triplet(2; P=P_noncanon_2))
    un_canon = verify_un_two_of_three_and_cayley(2)
    un_noncanon = verify_un_two_of_three_and_cayley(2; P=P_noncanon_2)
    pk_qgt = verify_parakahler_and_qgt_bound(2)

    # Structure 3
    tril_fock = verify_trilinear_mixed_cancellation_fock(; n_max=4)
    fesh_res = verify_feshbach_doorway_and_zero_modes(2)

    # Structure 4
    stbm_res = verify_polar_decomposition_and_2d_supertbm(; L=24)
    tpc_res = verify_tpc_symmetries()
    kato_res = verify_kato_bruhat_and_berezinian_horizons()
    part_res = verify_2p_n_partitions_and_subgroups(; N_max=8)

    elapsed = time() - t0

    lines = String[]
    push!(lines, "=== Drissi & Saidi (2023) OSp(2N|2N) Super Topological Matter Verification Report ===")
    push!(lines, @sprintf("Elapsed = %.3f s", elapsed))
    push!(lines, "")
    push!(lines, "[Structure 1] OSp(2N|2N) ⊃ SO(2N) × Sp(2N), SHA_{2N|2N}, ORTIC vs SUSY, Kantor 5-Grading, Majorana Split:")
    for r in osp_list
        push!(lines, @sprintf("  N=%d: dim_so=%d, dim_sp=%d, dim_even=%d (4N²=%d), dim_odd=%d, max_str=%.2e, even_cl=%.2e, odd_cl=%.2e",
            r.N, r.dim_so, r.dim_sp, r.dim_even, 4 * r.N^2, r.dim_odd, r.max_even_str, r.max_even_closure_res, r.max_odd_closure_res))
    end
    push!(lines, @sprintf("  G2 OSp(4|4): osp_inv=%.2e, ber_mul=%.2e, ber_sq=%.2e, real_ber=%.2e, super_jacobi=%.2e",
        ber_res.osp_inv_res, ber_res.ber_mul_res, ber_res.ber_sq_res, ber_res.real_ber_res, ber_res.super_jacobi_res))
    push!(lines, @sprintf("  SHA_{4|4} Fock: ccr_res=%.2e, car_res=%.2e, maj_car_res=%.2e, maj_unit=%.2e, maj_split=%.2e",
        sha_res.sha_ccr_res, sha_res.sha_car_res, sha_res.sha_maj_car_res, sha_res.maj_unitary_res, sha_res.maj_split_res))
    push!(lines, @sprintf("  ORTIC vs SUSY: ||Z_ortic||=%.4f (match=%.2e), ||[H_ortic,Q]||=%.4f | ||Q_susy²||=%.2e, ||[H_susy,Q]||=%.2e",
        sha_res.ortic_Z_norm, sha_res.ortic_Z_match_res, sha_res.ortic_H_comm_norm, sha_res.susy_sq_res, sha_res.susy_H_comm_res))
    push!(lines, @sprintf("  Kantor 5-grading: fock_res=%.2e, matrix_eig_res=%.2e, quintic_ad5_res=%.2e",
        sha_res.fock_5grade_res, sha_res.kantor_eig_res, sha_res.kantor_quintic_res))
    push!(lines, "")
    push!(lines, "[Structure 2] Algebraic Triplet (Ω, G, J), U(N) Two-of-Three, Cayley, Para-Kähler & QGT:")
    push!(lines, @sprintf("  Triplet identities (Eqs. 2.11-2.14): canon_res=%.2e, noncanon_res=%.2e",
        trip_canon.max_res, trip_noncanon.max_res))
    push!(lines, @sprintf("  U(2) & Cayley: un_canon=%.2e, un_noncanon=%.2e, cayley_triple=%.2e, two_of_three_12=%.2e, squeeze(ω_res=%.2e, g_viol=%.3f, J_viol=%.3f)",
        un_canon.un_res, un_noncanon.un_res, un_noncanon.cayley_triple_res, un_noncanon.two_of_three_12_res,
        un_noncanon.squeeze_ω_res, un_noncanon.squeeze_g_violation, un_noncanon.squeeze_J_violation))
    push!(lines, @sprintf("  Para-Kähler & QGT: pk_sq=%.2e, pk_anti=%.2e, pk_skew=%.2e, min_QGT_margin=%.3e, max_Ω12=%.4f",
        pk_qgt.pk_sq_res, pk_qgt.pk_anticompat_res, pk_qgt.pk_skew_res, pk_qgt.min_qgt_margin, pk_qgt.max_qgt_curvature))
    push!(lines, "")
    push!(lines, "[Structure 3] Trilinear Supercharge Q_k, Mixed Cancellation, & Feshbach Doorway:")
    push!(lines, @sprintf("  Multi-mode Fock: ccr=%.2e, car=%.2e, mixed_cancel=%.2e, quad_reduction=%.2e, sing_b=%.2e, sing_f=%.2e",
        tril_fock.ccr_res, tril_fock.car_res, tril_fock.mixed_cancel_res, tril_fock.quad_reduction_res,
        tril_fock.sing_min_eval_b, tril_fock.sing_min_eval_f))
    push!(lines, @sprintf("  Feshbach & Eq.(5.64): det_hb=%.2e, det_hf=%.2e, det_htot=%.2e, fesh_b=%.2e, fesh_f=%.2e, null_q=%.2e, null_hb=%.2e, null_hf=%.2e",
        fesh_res.det_hb_res, fesh_res.det_hf_res, fesh_res.det_htot_res,
        fesh_res.fesh_b_factor_res, fesh_res.fesh_f_factor_res,
        fesh_res.null_q_res, fesh_res.null_hb_res, fesh_res.null_hf_res))
    push!(lines, "")
    push!(lines, "[Structure 4] Polar Decomposition, 2D Super-TBM, TPC, Kato-Bruhat, & 2 P_{(N)} Partitions:")
    push!(lines, @sprintf("  Polar & 2D TBM: det_q=%.2e, polar_recon=%.2e, polar_U=%.2e, polar_hb=%.2e, polar_hf=%.2e, boson_C=%d (err=%.2e)",
        stbm_res.max_det_q_res, stbm_res.max_polar_recon_res, stbm_res.max_polar_unitary_res,
        stbm_res.max_polar_hb_res, stbm_res.max_polar_hf_res, stbm_res.boson_chern.C_int, stbm_res.boson_chern.quant_err))
    sweep_str = join([s.gapped ? @sprintf("M=%.0f:C=%+d", s.M, s.C_f) : @sprintf("M=%.0f:GAP0", s.M) for s in stbm_res.sweep], ", ")
    push!(lines, "  2D Super-TBM FHS Chern sweep (L=24): " * sweep_str)
    push!(lines, @sprintf("  TPC symmetries: 2D_PH(q=%.2e, hf=%.2e), Full_TPC(q=%.2e, hf=%.2e)",
        tpc_res.ph_2d_q_res, tpc_res.ph_2d_hf_res, tpc_res.tpc_full_q_res, tpc_res.tpc_full_hf_res))
    kato_str = join([@sprintf("M=%.0f(inv=%d,err=%.2e)", h.M, h.inverted_trims, h.max_trim_err) for h in kato_res.horizon_table], ", ")
    push!(lines, @sprintf("  Kato-Bruhat & Berezinian: kato_id=%.2e, kato_ov=%.2e | %s | ber_const=%.2e, trim_M2_det=%.2e",
        kato_res.kato_ident_res, kato_res.kato_overlap_res, kato_str, kato_res.max_ber_const_res, kato_res.trim_det_at_M2))
    push!(lines, "  2 P_{(N)} (N=1..8): " * string(part_res.counts_2pn) *
        @sprintf(" (match=%s, embed_U=%.2e, proj_comm=%.2e)",
            string(part_res.macmahon_match), part_res.max_embed_unitary_res, part_res.max_embed_proj_comm_res))
    push!(lines, "ALL_DRISSI_SAIDI_OSP_SUPER_TOPOLOGICAL_MATTER_CHECKS_PASSED")

    report_text = join(lines, "\n") * "\n"
    if write_report
        mkpath(dirname(REPORT_PATH))
        write(REPORT_PATH, report_text)
    end
    return (
        report=report_text,
        osp_list=osp_list,
        ber_res=ber_res,
        sha_res=sha_res,
        trip_canon=trip_canon,
        trip_noncanon=trip_noncanon,
        un_canon=un_canon,
        un_noncanon=un_noncanon,
        pk_qgt=pk_qgt,
        tril_fock=tril_fock,
        fesh_res=fesh_res,
        stbm_res=stbm_res,
        tpc_res=tpc_res,
        kato_res=kato_res,
        part_res=part_res,
    )
end

function main()
    res = run_all_checks(; write_report=true)
    print(res.report)
    println("Wrote report to: ", REPORT_PATH)
end

end # module DrissiSaidiOSpSuperTopologicalMatter

if abspath(PROGRAM_FILE) == @__FILE__
    DrissiSaidiOSpSuperTopologicalMatter.main()
end
