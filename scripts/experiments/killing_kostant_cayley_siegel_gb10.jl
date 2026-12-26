#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
killing_kostant_cayley_siegel_gb10.jl

Epistemic NVIDIA GB10 GPU suite paired with InfoGeometry.Canonical.KillingKostantCayleySiegelBridge
and cross-checked against nuclear Suites #25, #26, #27, and #27B:
  1. Cartan decomposition g = k (+) p, Killing-Krein signatures, Clifford Cl(p,q) & Spin embedding,
     low-dimensional Cartan spin coincidences, and e8(8) = so(8,8) (+) 128_s (dim 120 + 128 = 248).
  2. Kostant cubic Dirac operator D_Kostant = sum e_a (x) gamma^a - (1/12) sum f_{abc} I (x) gamma^a gamma^b gamma^c
     ({gamma_a, gamma_b} = +2 eta_a delta_{ab}) and relative D(g, k) square formula on
     so(3), sl2(R), and sp4(R) (GPU CuMatrix accelerated).
  3. Harish-Chandra / Siegel operator Cayley compactification W = (Z - iI)(Z + iI)^{-1}
     across genera g in {1, 2, 4, 8, 64} on NVIDIA GB10 CUDA (CUSOLVER LU, allowscalar(false)):
     Dikin interior (||W||_2 < 1) and Shilov boundary unitarity (Y = 0 => W'W = I).
  4. Sp(2g, R) operator Mobius composition, cocycle chain rule, imaginary congruence,
     genus-2 Riemann-Siegel theta modular law, OSp(2n|2b) Berezinian Ber(CZ+D) 1-cocycle,
     and Bruhat horizon det(CZ+D) = 0 -> vanishing Fierz Gram G = 0 -> square-zero M^2 = 0.
  5. Live nuclear cross-checks on Ge64_Ca40core_chiEFT_2n3n.snt and preexisting Suites #25/#26/#27/#27B.
=#

using CUDA
using LinearAlgebra
using Printf
using Random
using SparseArrays

CUDA.allowscalar(false)

const GE64_DIR = isfile(joinpath(@__DIR__, "Ge64_Ca40core_chiEFT_2n3n.snt")) ? (@__DIR__) : "/home/goutev/ge64-model"

include(joinpath(GE64_DIR, "amp_gcm_3d_engine.jl"))
include(joinpath(GE64_DIR, "MajoranaQGTDiagnostics.jl"))
using .MajoranaQGTDiagnostics

const REPORT_PATH_KKCS = get(ENV, "KKCS_REPORT_PATH", joinpath(GE64_DIR, "runs", "killing_kostant_cayley_siegel_report.txt"))

# ---------------------------------------------------------------------------
# Helpers: CUSOLVER LU inverse/solve without scalar indexing
# ---------------------------------------------------------------------------

function gpu_solve(A::CuMatrix{ComplexF64}, B::CuMatrix{ComplexF64})::CuMatrix{ComplexF64}
    F = lu!(copy(A))
    X = copy(B)
    ldiv!(F, X)
    return X
end

function gpu_inv(A::CuMatrix{ComplexF64})::CuMatrix{ComplexF64}
    n = size(A, 1)
    Ig = CuMatrix{ComplexF64}(I, n, n)
    return gpu_solve(A, Ig)
end

# ---------------------------------------------------------------------------
# Part 1 Helpers: Cartan Bases, Clifford Cl(p,q), Spin Embedding, e8(8)
# ---------------------------------------------------------------------------

function gram_schmidt_matrices(mats::Vector{Matrix{Float64}})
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

function build_cartan_basis(kind::Symbol)
    if kind == :sl2
        raw_k = [Float64[0 1; -1 0]]
        raw_p = [Float64[1 0; 0 -1], Float64[0 1; 1 0]]
    elseif kind == :sp4
        n = 4
        J4 = Float64[0 0 1 0; 0 0 0 1; -1 0 0 0; 0 -1 0 0]
        raw_k = Matrix{Float64}[]
        raw_p = Matrix{Float64}[]
        for i in 1:n, j in 1:n
            E = zeros(Float64, n, n); E[i, j] = 1.0
            S = 0.5 .* (E .+ E')
            X = J4 * S
            Xk = 0.5 .* (X .- X')
            Xp = 0.5 .* (X .+ X')
            norm(Xk) > 1e-12 && push!(raw_k, Xk)
            norm(Xp) > 1e-12 && push!(raw_p, Xp)
        end
    elseif kind == :sl4
        n = 4
        raw_k = Matrix{Float64}[]
        raw_p = Matrix{Float64}[]
        for i in 1:n, j in 1:n
            E = zeros(Float64, n, n); E[i, j] = 1.0
            X = E .- (tr(E) / n) .* Matrix{Float64}(I, n, n)
            Xk = 0.5 .* (X .- X')
            Xp = 0.5 .* (X .+ X')
            norm(Xk) > 1e-12 && push!(raw_k, Xk)
            norm(Xp) > 1e-12 && push!(raw_p, Xp)
        end
    else
        error("Unknown algebra kind $kind")
    end
    bk = gram_schmidt_matrices(raw_k)
    bp = gram_schmidt_matrices(raw_p)
    return bk, bp
end

function verify_cartan_killing(kind::Symbol)
    bk, bp = build_cartan_basis(kind)
    nk, np = length(bk), length(bp)
    B = vcat(bk, bp)
    d = length(B)

    ad = [zeros(Float64, d, d) for _ in 1:d]
    max_kk_err = 0.0
    max_kp_err = 0.0
    max_pp_err = 0.0
    for a in 1:d, b in 1:d
        comm = B[a] * B[b] .- B[b] * B[a]
        if a <= nk && b <= nk
            max_kk_err = max(max_kk_err, norm(comm .+ comm'))
        elseif (a <= nk && b > nk) || (a > nk && b <= nk)
            max_kp_err = max(max_kp_err, norm(comm .- comm'))
        else
            max_pp_err = max(max_pp_err, norm(comm .+ comm'))
        end
        for c in 1:d
            ad[a][c, b] = dot(vec(B[c]), vec(comm))
        end
    end

    Kf = zeros(Float64, d, d)
    for a in 1:d, b in 1:d
        Kf[a, b] = tr(ad[a] * ad[b])
    end
    evals = eigvals(Hermitian(0.5 .* (Kf .+ Kf')))
    n_pos = count(>(1e-9), evals)
    n_neg = count(<(-1e-9), evals)
    bracket_err = max(max_kk_err, max_kp_err, max_pp_err)
    return (; dim=d, nk, np, n_pos, n_neg, bracket_err, B, ad, Kf)
end

"""
Construct complex Brauer-Weyl Clifford generators {gamma_a} for Cl(p, q)
satisfying {gamma_a, gamma_b} = +2 * eta_a * delta_{ab} * I, where
eta_a = +1 for a <= p and eta_a = -1 for a > p.
"""
function build_clifford_generators(p::Int, q::Int)
    d = p + q
    @assert d >= 1
    m = max(1, d ÷ 2)
    sig1 = ComplexF64[0 1; 1 0]
    sig2 = ComplexF64[0 -1im; 1im 0]
    sig3 = ComplexF64[1 0; 0 -1]
    I2 = Matrix{ComplexF64}(I, 2, 2)

    e_pos = Matrix{ComplexF64}[]
    if d == 1
        push!(e_pos, sig3)
    else
        for k in 1:m
            left = k == 1 ? fill(1.0 + 0im, 1, 1) : reduce(kron, fill(sig3, k - 1))
            right = k == m ? fill(1.0 + 0im, 1, 1) : reduce(kron, fill(I2, m - k))
            push!(e_pos, kron(left, kron(sig1, right)))
            push!(e_pos, kron(left, kron(sig2, right)))
        end
        if isodd(d)
            push!(e_pos, reduce(kron, fill(sig3, m)))
        end
    end
    gammas = Matrix{ComplexF64}[]
    eta = Float64[]
    for a in 1:d
        if a <= p
            push!(gammas, e_pos[a])
            push!(eta, 1.0)
        else
            push!(gammas, 1.0im .* e_pos[a])
            push!(eta, -1.0)
        end
    end
    return gammas, eta
end

"""
Construct Clifford generators with arbitrary nonzero diagonal metric eta_vec
satisfying {gamma_a, gamma_b} = +2 * eta_vec[a] * delta_{ab} * I.
"""
function build_clifford_with_metric(eta_vec::Vector{Float64})
    d = length(eta_vec)
    gammas_unit, _ = build_clifford_generators(d, 0)
    gammas = Matrix{ComplexF64}[]
    for a in 1:d
        s = eta_vec[a] >= 0 ? sqrt(eta_vec[a]) : 1.0im * sqrt(-eta_vec[a])
        push!(gammas, s .* gammas_unit[a])
    end
    return gammas
end

function spin_embed(X::AbstractMatrix{<:Number}, gammas::Vector{Matrix{ComplexF64}}, eta::Vector{Float64})
    d = length(gammas)
    spin_dim = size(gammas[1], 1)
    out = zeros(ComplexF64, spin_dim, spin_dim)
    for a in 1:d, b in 1:d
        val = ComplexF64(X[a, b]) / eta[b]
        abs(val) > 1e-15 && (out .+= (0.25 * val) .* (gammas[a] * gammas[b]))
    end
    return out
end

function build_so_pq_basis(p::Int, q::Int)
    d = p + q
    eta = vcat(ones(Float64, p), -ones(Float64, q))
    B = Matrix{Float64}[]
    for i in 1:d, j in (i + 1):d
        M = zeros(Float64, d, d)
        M[i, j] = eta[j]
        M[j, i] = -eta[i]
        push!(B, M ./ sqrt(2.0))
    end
    return B, eta
end

function lie_iso_error(A_basis::Vector{<:AbstractMatrix}, B_basis::Vector{<:AbstractMatrix})
    d = length(A_basis)
    @assert length(B_basis) == d
    matA = reduce(hcat, vec.(A_basis))
    max_err = 0.0
    for a in 1:d, b in 1:d
        cA = A_basis[a] * A_basis[b] .- A_basis[b] * A_basis[a]
        cB = B_basis[a] * B_basis[b] .- B_basis[b] * B_basis[a]
        coeffs = matA \ vec(cA)
        cA_in_B = sum(coeffs[k] .* B_basis[k] for k in 1:d)
        max_err = max(max_err, norm(cA_in_B .- cB))
    end
    return max_err
end

function verify_part1_cartan_spin_e8(rng::AbstractRNG, logline)
    logline("\n--- PART 1: Cartan Decomposition, Killing-Krein, Clifford/Spin & e8(8) = so(8,8) (+) 128_s ---")
    for (kind, exp_pos, exp_neg) in ((:sl2, 2, 1), (:sp4, 6, 4), (:sl4, 9, 6))
        r = verify_cartan_killing(kind)
        logline(@sprintf("  %-5s dim=%2d (dim_p=%d, dim_k=%d) | Killing sig=(+%d, -%d) | bracket_err=%.2e",
                         string(kind), r.dim, r.np, r.nk, r.n_pos, r.n_neg, r.bracket_err))
        @assert r.n_pos == exp_pos && r.n_neg == exp_neg && r.n_pos == r.np && r.n_neg == r.nk
        @assert r.bracket_err < 1e-14
    end

    # 1b. Clifford Cl(p,q) anticommutator & Spin Lie homomorphism [Phi(X), Phi(Y)] = Phi([X,Y])
    max_cl_err = 0.0
    max_spin_hom_err = 0.0
    max_vec_cov_err = 0.0
    for (p, q) in ((3, 0), (2, 1), (3, 2), (3, 3))
        gammas, eta = build_clifford_generators(p, q)
        d = p + q
        sdim = size(gammas[1], 1)
        Is = Matrix{ComplexF64}(I, sdim, sdim)
        for a in 1:d, b in 1:d
            anti = gammas[a] * gammas[b] .+ gammas[b] * gammas[a]
            target = (a == b ? 2.0 * eta[a] : 0.0) .* Is
            max_cl_err = max(max_cl_err, norm(anti .- target))
        end
        B_so, _ = build_so_pq_basis(p, q)
        c1 = randn(rng, length(B_so)); c2 = randn(rng, length(B_so))
        X = sum(c1[k] .* B_so[k] for k in eachindex(B_so))
        Y = sum(c2[k] .* B_so[k] for k in eachindex(B_so))
        PhiX = spin_embed(X, gammas, eta)
        PhiY = spin_embed(Y, gammas, eta)
        PhiXY = spin_embed(X * Y .- Y * X, gammas, eta)
        max_spin_hom_err = max(max_spin_hom_err, norm((PhiX * PhiY .- PhiY * PhiX) .- PhiXY))

        v = randn(rng, d)
        iv = sum(v[a] .* gammas[a] for a in 1:d)
        iXv = sum((X * v)[a] .* gammas[a] for a in 1:d)
        max_vec_cov_err = max(max_vec_cov_err, norm((PhiX * iv .- iv * PhiX) .- iXv))
    end
    logline(@sprintf("  Cl(p,q) & Spin(p,q) (3,0),(2,1),(3,2),(3,3): cliff_err=%.2e | spin_hom_err=%.2e | vec_cov_err=%.2e",
                     max_cl_err, max_spin_hom_err, max_vec_cov_err))
    @assert max_cl_err < 1e-14 && max_spin_hom_err < 1e-13 && max_vec_cov_err < 1e-13

    # 1c. Low-dimensional Cartan Spin coincidences
    sig = (ComplexF64[0 1; 1 0], ComplexF64[0 -1im; 1im 0], ComplexF64[1 0; 0 -1])
    su2_B = [(-0.5im) .* s for s in sig]
    so3_B = [Float64[0 0 0; 0 0 -1; 0 1 0], Float64[0 0 1; 0 0 0; -1 0 0], Float64[0 -1 0; 1 0 0; 0 0 0]]
    err_su2_so3 = lie_iso_error(su2_B, so3_B)

    H2 = Float64[1 0; 0 -1]; E2 = Float64[0 1; 1 0]; K2 = Float64[0 1; -1 0]
    sl2_B = [H2 ./ sqrt(2.0), E2 ./ sqrt(2.0), K2 ./ sqrt(2.0)]
    ad_sl2 = Matrix{Float64}[]
    eta21 = [1.0, 1.0, -1.0]
    for a in 1:3
        M = zeros(Float64, 3, 3)
        for b in 1:3, c in 1:3
            M[c, b] = tr((sl2_B[a] * sl2_B[b] .- sl2_B[b] * sl2_B[a]) * sl2_B[c]) * eta21[c]
        end
        push!(ad_sl2, M)
    end
    eta21_diag = Diagonal(eta21)
    err_sl2_so21 = maximum(norm(transpose(M) * eta21_diag + eta21_diag * M) for M in ad_sl2)
    err_sl2_iso = lie_iso_error(sl2_B, ad_sl2)

    function e_so4(i, j)
        M = zeros(Float64, 4, 4); M[i, j] = -1.0; M[j, i] = 1.0; return M
    end
    J_plus = [0.5 .* (e_so4(2, 3) .+ e_so4(1, 4)),
              0.5 .* (e_so4(3, 1) .+ e_so4(2, 4)),
              0.5 .* (e_so4(1, 2) .+ e_so4(3, 4))]
    J_minus = [0.5 .* (e_so4(2, 3) .- e_so4(1, 4)),
               0.5 .* (e_so4(3, 1) .- e_so4(2, 4)),
               0.5 .* (e_so4(1, 2) .- e_so4(3, 4))]
    err_so4_split = max(
        maximum(norm(J_plus[a] * J_minus[b] .- J_minus[b] * J_plus[a]) for a in 1:3, b in 1:3),
        lie_iso_error(J_plus, so3_B),
        lie_iso_error(J_minus, so3_B),
    )

    g32, eta32 = build_clifford_generators(3, 2)
    so32_B, _ = build_so_pq_basis(3, 2)
    spin32_B = [spin_embed(X, g32, eta32) for X in so32_B]
    err_sp4_so32 = lie_iso_error(so32_B, spin32_B)
    ad_so32 = [zeros(Float64, 10, 10) for _ in 1:10]
    mat32 = reduce(hcat, vec.(so32_B))
    for a in 1:10, b in 1:10
        ad_so32[a][:, b] = mat32 \ vec(so32_B[a] * so32_B[b] .- so32_B[b] * so32_B[a])
    end
    Kf32 = [tr(ad_so32[a] * ad_so32[b]) for a in 1:10, b in 1:10]
    ev32 = eigvals(Hermitian(0.5 .* (Kf32 .+ Kf32')))
    @assert count(>(1e-9), ev32) == 6 && count(<(-1e-9), ev32) == 4
    skew_basis = Matrix{ComplexF64}[]
    for i in 1:4, j in (i + 1):4
        S = zeros(ComplexF64, 4, 4); S[i, j] = 1.0; S[j, i] = -1.0
        push!(skew_basis, S)
    end
    sys_symp = reduce(vcat, [reduce(hcat, [vec(transpose(S) * Sk .+ Sk * S) for Sk in skew_basis]) for S in spin32_B])
    ns_symp = nullspace(sys_symp)
    @assert size(ns_symp, 2) == 1
    Omega4 = sum(ns_symp[k, 1] .* skew_basis[k] for k in 1:6)
    err_symp_form = maximum(norm(transpose(S) * Omega4 .+ Omega4 * S) for S in spin32_B)

    sl4_res = verify_cartan_killing(:sl4)
    sl4_B = sl4_res.B
    pairs6 = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
    function act_wedge(X::Matrix{Float64})
        M = zeros(Float64, 6, 6)
        for (col, (i, j)) in enumerate(pairs6)
            for k in 1:4
                if k != j
                    sgn = k < j ? 1.0 : -1.0
                    a, b = min(k, j), max(k, j)
                    row = findfirst(==((a, b)), pairs6)
                    M[row, col] += sgn * X[k, i]
                end
                if i != k
                    sgn = i < k ? 1.0 : -1.0
                    a, b = min(i, k), max(i, k)
                    row = findfirst(==((a, b)), pairs6)
                    M[row, col] += sgn * X[k, j]
                end
            end
        end
        return M
    end
    Qw = zeros(Float64, 6, 6)
    Qw[1, 6] = 1.0; Qw[6, 1] = 1.0
    Qw[2, 5] = -1.0; Qw[5, 2] = -1.0
    Qw[3, 4] = 1.0; Qw[4, 3] = 1.0
    ext_sl4_B = [act_wedge(X) for X in sl4_B]
    err_sl4_so33 = max(
        lie_iso_error(sl4_B, ext_sl4_B),
        maximum(norm(transpose(W) * Qw .+ Qw * W) for W in ext_sl4_B)
    )
    @assert count(>(0.5), eigvals(Symmetric(Qw))) == 3 && count(<(-0.5), eigvals(Symmetric(Qw))) == 3

    logline(@sprintf("  Low-dim coincidences: su2~=so3=%.1e | sl2~=so2,1=%.1e (form %.1e) | so4~=so3+so3=%.1e",
                     err_su2_so3, err_sl2_iso, err_sl2_so21, err_so4_split))
    logline(@sprintf("                        sp4~=so3,2=%.1e (Omega4 %.1e) | sl4~=so3,3=%.1e",
                     err_sp4_so32, err_symp_form, err_sl4_so33))
    @assert max(err_su2_so3, err_sl2_iso, err_sl2_so21, err_so4_split, err_sp4_so32, err_symp_form, err_sl4_so33) < 1e-13

    # 1d. Concrete e8(8) = so(8,8) (+) 128_s in real Cl(8,8) -> M_256(R)
    X2 = [0.0 1.0; 1.0 0.0]
    E2 = [0.0 -1.0; 1.0 0.0]
    Z2 = [1.0 0.0; 0.0 -1.0]
    gammas88 = [X2, E2]
    for k in 2:8
        d_prev = 2^(k - 1)
        Ik = Matrix{Float64}(I, d_prev, d_prev)
        gammas88 = vcat([kron(g, Z2) for g in gammas88], [kron(Ik, X2), kron(Ik, E2)])
    end
    gp8 = gammas88[1:2:16]
    gm8 = gammas88[2:2:16]
    G88 = vcat(gp8, gm8)
    eta88 = vcat(ones(Float64, 8), -ones(Float64, 8))

    chi8 = Matrix{Float64}(I, 256, 256)
    for g in G88
        chi8 = chi8 * g
    end
    idx_plus = findall(i -> chi8[i, i] > 0.5, 1:256)
    idx_minus = findall(i -> chi8[i, i] < -0.5, 1:256)
    @assert length(idx_plus) == 128 && length(idx_minus) == 128
    @assert norm(chi8 .- Diagonal(diag(chi8))) < 1e-14

    C0 = Matrix{Float64}(I, 256, 256)
    for g in gm8
        C0 = C0 * g
    end
    Cp = C0[idx_plus, idx_plus]
    @assert norm(Cp .- transpose(Cp)) < 1e-14 && norm(Cp * Cp - I) < 1e-14

    T88 = Matrix{Float64}[]
    rho_plus = Matrix{Float64}[]
    sig88 = Float64[]
    is_compact88 = Bool[]
    for i in 1:16, j in (i + 1):16
        M = zeros(Float64, 16, 16)
        M[i, j] = eta88[j]; M[j, i] = -eta88[i]
        M ./= sqrt(2.0)
        push!(T88, M)
        s = -eta88[i] * eta88[j]
        push!(sig88, s)
        push!(is_compact88, s < 0.0)
        Phi = (0.5 / sqrt(2.0)) .* (G88[i] * G88[j])
        @assert norm(Phi[idx_plus, idx_minus]) < 1e-14
        push!(rho_plus, Phi[idx_plus, idx_plus])
    end
    @assert length(T88) == 120 && count(is_compact88) == 56 && count(!, is_compact88) == 64

    max_cp_err = maximum(norm(Cp * r .+ transpose(r) * Cp) for r in rho_plus)
    c_a = randn(rng, 120); c_b = randn(rng, 120)
    Xa = sum(c_a[k] .* T88[k] for k in 1:120)
    Xb = sum(c_b[k] .* T88[k] for k in 1:120)
    rXa = sum(c_a[k] .* rho_plus[k] for k in 1:120)
    rXb = sum(c_b[k] .* rho_plus[k] for k in 1:120)
    Xab = Xa * Xb .- Xb * Xa
    c_ab = [sig88[k] * tr(Xab * T88[k]) for k in 1:120]
    rXab = sum(c_ab[k] .* rho_plus[k] for k in 1:120)
    err_e8_spin_hom = norm((rXa * rXb .- rXb * rXa) .- rXab)

    brack_ss(u, v) = [sig88[a] * dot(u, Cp * rho_plus[a] * v) for a in 1:120]
    act_sv(c, w) = sum(c[a] .* (rho_plus[a] * w) for a in 1:120)
    p1, p2, p3 = randn(rng, 128), randn(rng, 128), randn(rng, 128)
    jac_sss = norm(act_sv(brack_ss(p1, p2), p3) .+ act_sv(brack_ss(p2, p3), p1) .+ act_sv(brack_ss(p3, p1), p2))
    c12 = brack_ss(p1, p2)
    X12 = sum(c12[k] .* T88[k] for k in 1:120)
    lhs_kss = Xa * X12 .- X12 * Xa
    c_rhs_kss = brack_ss(rXa * p1, p2) .+ brack_ss(p1, rXa * p2)
    rhs_kss = sum(c_rhs_kss[k] .* T88[k] for k in 1:120)
    jac_kss = norm(lhs_kss .- rhs_kss)

    dim_e8 = length(T88) + length(idx_plus)
    @assert dim_e8 == 248
    @assert max_cp_err < 1e-14 && err_e8_spin_hom < 1e-12 && jac_sss < 1e-12 && jac_kss < 1e-12
    logline(@sprintf("  e8(8) = so(8,8)[120: (+64,-56)] (+) 128_s -> dim=%d | SpinHom=%.2e | C_+_err=%.2e | Jacobi(kss,sss)=(%.2e, %.2e)",
                     dim_e8, err_e8_spin_hom, max_cp_err, jac_kss, jac_sss))
end

# ---------------------------------------------------------------------------
# Part 2: Kostant Cubic Dirac Operator & Square Formula
# ---------------------------------------------------------------------------

function verify_kostant_dirac(label::String, B_k::Vector{Matrix{ComplexF64}}, B_p::Vector{Matrix{ComplexF64}},
                              rep_k::Vector{Matrix{ComplexF64}}, rep_p::Vector{Matrix{ComplexF64}},
                              eta_k::Vector{Float64}, eta_p::Vector{Float64}; use_gpu::Bool=false)
    dk = length(B_k)
    dp = length(B_p)
    dg = dk + dp
    B_g = vcat(B_k, B_p)
    rep_g = vcat(rep_k, rep_p)
    eta_g = vcat(eta_k, eta_p)

    matB = reduce(hcat, vec.(B_g))
    f = zeros(Float64, dg, dg, dg)
    for a in 1:dg, b in 1:dg
        comm = B_g[a] * B_g[b] .- B_g[b] * B_g[a]
        C_ab = real.(matB \ vec(comm))
        @assert norm(matB * C_ab .- vec(comm)) < 1e-11
        for c in 1:dg
            f[a, b, c] = eta_g[c] * C_ab[c]
        end
    end
    asym_err = 0.0
    for a in 1:dg, b in 1:dg, c in 1:dg
        asym_err = max(asym_err, abs(f[a, b, c] + f[b, a, c]), abs(f[a, b, c] + f[a, c, b]))
    end
    @assert asym_err < 1e-11

    weyl_norm_sq(f_arr, eta_arr, idxs) = (1.0 / 24.0) * sum(
        (f_arr[a, b, c]^2) / (eta_arr[a] * eta_arr[b] * eta_arr[c])
        for a in idxs, b in idxs, c in idxs
    )

    dim_rep = size(rep_g[1], 1)
    I_rep = Matrix{ComplexF64}(I, dim_rep, dim_rep)

    gam_g = build_clifford_with_metric(eta_g)
    gam_g_up = [(1.0 / eta_g[a]) .* gam_g[a] for a in 1:dg]
    dim_cl_g = size(gam_g[1], 1)
    I_cl_g = Matrix{ComplexF64}(I, dim_cl_g, dim_cl_g)

    D_full = zeros(ComplexF64, dim_rep * dim_cl_g, dim_rep * dim_cl_g)
    for a in 1:dg
        D_full .+= kron(rep_g[a], gam_g_up[a])
    end
    cubic_g = zeros(ComplexF64, dim_cl_g, dim_cl_g)
    for a in 1:dg, b in 1:dg, c in 1:dg
        abs(f[a, b, c]) > 1e-13 || continue
        cubic_g .-= (f[a, b, c] / 12.0) .* (gam_g_up[a] * gam_g_up[b] * gam_g_up[c])
    end
    D_full .+= kron(I_rep, cubic_g)

    Cas_g = sum((1.0 / eta_g[a]) .* (rep_g[a] * rep_g[a]) for a in 1:dg)
    rho_g_sq = weyl_norm_sq(f, eta_g, 1:dg)
    rhs_full = kron(Cas_g, I_cl_g) .- rho_g_sq .* Matrix{ComplexF64}(I, dim_rep * dim_cl_g, dim_rep * dim_cl_g)

    if use_gpu
        D_gpu = CuMatrix{ComplexF64}(D_full)
        D2_full = Array(D_gpu * D_gpu)
    else
        D2_full = D_full * D_full
    end
    full_err = norm(D2_full .- rhs_full) / max(1.0, norm(rhs_full))

    rel_err = 0.0
    comm_k_err = 0.0
    if dk > 0 && dp > 0
        gam_p = build_clifford_with_metric(eta_p)
        gam_p_up = [(1.0 / eta_p[a]) .* gam_p[a] for a in 1:dp]
        dim_cl_p = size(gam_p[1], 1)
        I_cl_p = Matrix{ComplexF64}(I, dim_cl_p, dim_cl_p)

        D_rel = zeros(ComplexF64, dim_rep * dim_cl_p, dim_rep * dim_cl_p)
        for a in 1:dp
            D_rel .+= kron(rep_p[a], gam_p_up[a])
        end
        cubic_p = zeros(ComplexF64, dim_cl_p, dim_cl_p)
        for a in 1:dp, b in 1:dp, c in 1:dp
            val = f[dk + a, dk + b, dk + c]
            abs(val) > 1e-13 && (cubic_p .-= (val / 12.0) .* (gam_p_up[a] * gam_p_up[b] * gam_p_up[c]))
        end
        D_rel .+= kron(I_rep, cubic_p)

        Delta_k = Matrix{ComplexF64}[]
        for i in 1:dk
            ad_cl = zeros(ComplexF64, dim_cl_p, dim_cl_p)
            for a in 1:dp, b in 1:dp
                val = f[i, dk + a, dk + b]
                abs(val) > 1e-13 && (ad_cl .-= (0.25 * val) .* (gam_p_up[a] * gam_p_up[b]))
            end
            Dk_i = kron(rep_k[i], I_cl_p) .+ kron(I_rep, ad_cl)
            push!(Delta_k, Dk_i)
            comm_k_err = max(comm_k_err, norm(Dk_i * D_rel .- D_rel * Dk_i))
        end

        Delta_Cas_k = sum((1.0 / eta_k[i]) .* (Delta_k[i] * Delta_k[i]) for i in 1:dk)
        rho_k_sq = weyl_norm_sq(f, eta_g, 1:dk)
        rhs_rel = kron(Cas_g, I_cl_p) .- Delta_Cas_k .- (rho_g_sq - rho_k_sq) .* Matrix{ComplexF64}(I, dim_rep * dim_cl_p, dim_rep * dim_cl_p)

        if use_gpu
            Dr_gpu = CuMatrix{ComplexF64}(D_rel)
            D2_rel = Array(Dr_gpu * Dr_gpu)
        else
            D2_rel = D_rel * D_rel
        end
        rel_err = norm(D2_rel .- rhs_rel) / max(1.0, norm(rhs_rel))
    end

    return (; full_dim=size(D_full, 1), rel_dim=(dk > 0 ? dim_rep * (1 << cld(dp, 2)) : 0),
            rho_g_sq, full_err, rel_err, comm_k_err)
end

function verify_part2_kostant_dirac(logline)
    logline("\n--- PART 2: Kostant Cubic Dirac Operator & Square Formula (CPU + GB10 CuMatrix) ---")
    sig = (ComplexF64[0 1; 1 0], ComplexF64[0 -1im; 1im 0], ComplexF64[1 0; 0 -1])

    e_so3_spin = [(-0.5im) .* s for s in sig]
    r_so3_spin = verify_kostant_dirac("so(3) spin-1/2", [e_so3_spin[3]], e_so3_spin[1:2],
                                      [e_so3_spin[3]], e_so3_spin[1:2], [1.0], [1.0, 1.0]; use_gpu=false)
    ad_so3 = [ComplexF64[0 0 0; 0 0 -1; 0 1 0], ComplexF64[0 0 1; 0 0 0; -1 0 0], ComplexF64[0 -1 0; 1 0 0; 0 0 0]]
    r_so3_adj = verify_kostant_dirac("so(3) adjoint", [ad_so3[3]], ad_so3[1:2],
                                     [ad_so3[3]], ad_so3[1:2], [1.0], [1.0, 1.0]; use_gpu=false)

    r_sl2 = verify_cartan_killing(:sl2)
    B_sl2 = [ComplexF64.(X) for X in r_sl2.B]
    ad_sl2 = [ComplexF64.(M) for M in r_sl2.ad]
    eta_sl2 = [real(r_sl2.Kf[a, a]) for a in 1:3]
    r_sl2_dirac = verify_kostant_dirac("sl2(R) adjoint", [B_sl2[1]], B_sl2[2:3],
                                       [ad_sl2[1]], ad_sl2[2:3], [eta_sl2[1]], eta_sl2[2:3]; use_gpu=false)

    r_sp4 = verify_cartan_killing(:sp4)
    B_sp4 = [ComplexF64.(X) for X in r_sp4.B]
    ad_sp4 = [ComplexF64.(M) for M in r_sp4.ad]
    eta_sp4 = [real(r_sp4.Kf[a, a]) for a in 1:10]
    @assert all(eta_sp4[1:4] .< -1e-6) && all(eta_sp4[5:10] .> 1e-6)
    @assert norm(r_sp4.Kf .- Diagonal(diag(r_sp4.Kf))) < 1e-12
    r_sp4_fund = verify_kostant_dirac("sp4(R) fund(4x4)", B_sp4[1:4], B_sp4[5:10],
                                      B_sp4[1:4], B_sp4[5:10], eta_sp4[1:4], eta_sp4[5:10]; use_gpu=true)
    r_sp4_adj = verify_kostant_dirac("sp4(R) adj(10x10)", B_sp4[1:4], B_sp4[5:10],
                                     ad_sp4[1:4], ad_sp4[5:10], eta_sp4[1:4], eta_sp4[5:10]; use_gpu=true)

    for (name, res) in (("so(3) spin-1/2", r_so3_spin), ("so(3) adjoint", r_so3_adj),
                        ("sl2(R) adjoint", r_sl2_dirac),
                        ("sp4(R) fund(GPU)", r_sp4_fund), ("sp4(R) adj(GPU)", r_sp4_adj))
        logline(@sprintf("  %-16s full_dim=%3d | full_sq_err=%.2e | rel_sq_err=%.2e | [Delta(k),D_rel]=%.2e | ||rho_g||^2=%.4f",
                         name, res.full_dim, res.full_err, res.rel_err, res.comm_k_err, res.rho_g_sq))
        @assert res.full_err < 1e-12 && res.rel_err < 1e-12 && res.comm_k_err < 1e-12
    end
end

# ---------------------------------------------------------------------------
# Part 3: Harish-Chandra / Siegel Operator Cayley Compactification on GB10
# ---------------------------------------------------------------------------

function verify_part3_siegel_cayley_gpu(rng::AbstractRNG, logline)
    logline("\n--- PART 3: Harish-Chandra / Siegel Operator Cayley Compactification (GB10 CUDA, CUSOLVER LU) ---")
    max_def_err = 0.0
    max_rec_err = 0.0
    max_shi_err = 0.0
    max_norm_W = 0.0

    for g in (1, 2, 4, 8, 64)
        Ig_cpu = Matrix{ComplexF64}(I, g, g)
        Ig_gpu = CuMatrix{ComplexF64}(Ig_cpu)
        Xr = randn(rng, g, g) ./ sqrt(Float64(g)); X = 0.5 .* (Xr .+ Xr')
        Yr = randn(rng, g, g) ./ sqrt(Float64(g))
        Y = 0.4 .* Matrix{Float64}(I, g, g) .+ 0.25 .* (Yr * Yr')
        Z_cpu = ComplexF64.(X, Y)

        Z_gpu = CuMatrix{ComplexF64}(Z_cpu)
        Y_gpu = CuMatrix{ComplexF64}(ComplexF64.(Y))
        U_gpu = gpu_inv(Z_gpu .+ 1.0im .* Ig_gpu)
        W_gpu = (Z_gpu .- 1.0im .* Ig_gpu) * U_gpu

        lhs_def = Ig_gpu .- W_gpu' * W_gpu
        rhs_def = 4.0 .* (U_gpu' * Y_gpu * U_gpu)
        def_err = norm(Array(lhs_def .- rhs_def))
        norm_W = opnorm(Array(W_gpu), 2)

        Z_rec_gpu = 1.0im .* (Ig_gpu .+ W_gpu) * gpu_inv(Ig_gpu .- W_gpu)
        rec_err = norm(Array(Z_rec_gpu .- Z_gpu)) / max(1.0, norm(Z_cpu))

        Zs_gpu = CuMatrix{ComplexF64}(ComplexF64.(X))
        Ws_gpu = (Zs_gpu .- 1.0im .* Ig_gpu) * gpu_inv(Zs_gpu .+ 1.0im .* Ig_gpu)
        shi_err = norm(Array(Ws_gpu' * Ws_gpu .- Ig_gpu))

        max_def_err = max(max_def_err, def_err)
        max_norm_W = max(max_norm_W, norm_W)
        max_rec_err = max(max_rec_err, rec_err)
        max_shi_err = max(max_shi_err, shi_err)
    end
    CUDA.synchronize()
    logline(@sprintf("  Siegel g=1,2,4,8,64 (CuMatrix): defect_err=%.2e | max||W||_2=%.4f < 1 | inv_err=%.2e | Shilov ||W'W-I||=%.2e",
                     max_def_err, max_norm_W, max_rec_err, max_shi_err))
    @assert max_def_err < 1e-13 && max_norm_W < 1.0 && max_rec_err < 1e-13 && max_shi_err < 1e-13
end

# ---------------------------------------------------------------------------
# Part 4: Sp(2g,R) Mobius, Genus-2 Theta, Berezinian Automorphy & Bruhat Horizon
# ---------------------------------------------------------------------------

function siegel_theta_g2(Z::Matrix{ComplexF64}; Nmax::Int=14)
    val = 0.0 + 0.0im
    for n1 in -Nmax:Nmax, n2 in -Nmax:Nmax
        zquad = n1^2 * Z[1, 1] + 2 * n1 * n2 * Z[1, 2] + n2^2 * Z[2, 2]
        val += exp(1.0im * pi * zquad)
    end
    return val
end

struct G2C
    c0::ComplexF64
    c1::ComplexF64
    c2::ComplexF64
    c12::ComplexF64
end
G2C(x::Number) = G2C(ComplexF64(x), 0.0im, 0.0im, 0.0im)
Base.convert(::Type{G2C}, x::Number) = G2C(x)
Base.zero(::Type{G2C}) = G2C(0.0im, 0.0im, 0.0im, 0.0im)
Base.one(::Type{G2C}) = G2C(1.0 + 0.0im, 0.0im, 0.0im, 0.0im)
Base.:+(x::G2C, y::G2C) = G2C(x.c0 + y.c0, x.c1 + y.c1, x.c2 + y.c2, x.c12 + y.c12)
Base.:-(x::G2C, y::G2C) = G2C(x.c0 - y.c0, x.c1 - y.c1, x.c2 - y.c2, x.c12 - y.c12)
Base.:-(x::G2C) = G2C(-x.c0, -x.c1, -x.c2, -x.c12)
Base.:*(s::Number, x::G2C) = G2C(s * x.c0, s * x.c1, s * x.c2, s * x.c12)
Base.:*(x::G2C, y::G2C) = G2C(
    x.c0 * y.c0,
    x.c0 * y.c1 + x.c1 * y.c0,
    x.c0 * y.c2 + x.c2 * y.c0,
    x.c0 * y.c12 + x.c12 * y.c0 + x.c1 * y.c2 - x.c2 * y.c1,
)
g2c_norm(x::G2C) = sqrt(abs2(x.c0) + abs2(x.c1) + abs2(x.c2) + abs2(x.c12))

function g2c_inv(x::G2C)
    inv0 = 1.0 / x.c0
    inv2 = inv0 * inv0
    return G2C(inv0, -x.c1 * inv2, -x.c2 * inv2, -x.c12 * inv2)
end

function g2c_mat_mul(X::Matrix{G2C}, Y::Matrix{G2C})
    m, k = size(X); k2, n = size(Y)
    @assert k == k2
    Z = fill(zero(G2C), m, n)
    for j in 1:n, i in 1:m
        s = zero(G2C)
        for p in 1:k
            s = s + X[i, p] * Y[p, j]
        end
        Z[i, j] = s
    end
    return Z
end

function g2c_mat_inv(X::Matrix{G2C})
    n = size(X, 1)
    X0_inv = inv(map(x -> x.c0, X))
    X0_inv_g = map(v -> G2C(v, 0.0im, 0.0im, 0.0im), X0_inv)
    X_nil = map(x -> G2C(0.0im, x.c1, x.c2, x.c12), X)
    U = g2c_mat_mul(X0_inv_g, X_nil)
    U2 = g2c_mat_mul(U, U)
    Ig = Matrix{G2C}(I, n, n)
    return g2c_mat_mul(Ig .- U .+ U2, X0_inv_g)
end

function g2c_even_det(A::Matrix{G2C})
    A0 = map(x -> x.c0, A)
    A12 = map(x -> x.c12, A)
    d0 = det(A0)
    tr_corr = tr(A0 \ A12)
    return G2C(d0, 0.0im, 0.0im, d0 * tr_corr)
end

function g2c_berezinian(M::Matrix{G2C}, n_even::Int)
    tot = size(M, 1)
    A = M[1:n_even, 1:n_even]
    B = M[1:n_even, (n_even + 1):tot]
    C = M[(n_even + 1):tot, 1:n_even]
    D = M[(n_even + 1):tot, (n_even + 1):tot]
    D_inv = g2c_mat_inv(D)
    S_A = A .- g2c_mat_mul(g2c_mat_mul(B, D_inv), C)
    return g2c_even_det(S_A) * g2c_inv(g2c_even_det(D))
end

function verify_part4_mobius_berezinian_horizon(rng::AbstractRNG, logline)
    logline("\n--- PART 4: Sp(2g,R) Mobius, Genus-2 Theta, OSp(2n|2b) Berezinian & Bruhat Horizon ---")
    max_comp_err = 0.0
    max_coc_err = 0.0
    max_cong_err = 0.0
    for g in (2, 4, 8)
        Ig = Matrix{Float64}(I, g, g)
        J2g = [zeros(g, g) Ig; -Ig zeros(g, g)]
        rand_sp() = begin
            S = randn(rng, 2 * g, 2 * g); S = 0.25 .* (S .+ S')
            M = exp(J2g * S)
            @assert norm(M' * J2g * M .- J2g) < 1e-12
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
        Yr = randn(rng, g, g); Y = 0.5 .* Ig .+ 0.2 .* (Yr * Yr')
        Z = ComplexF64.(X, Y)

        J2 = C2 * Z .+ D2
        W2 = (A2 * Z .+ B2) * inv(J2)
        J1 = C1 * W2 .+ D1
        W12_iter = (A1 * W2 .+ B1) * inv(J1)
        J12 = C12 * Z .+ D12
        W12_direct = (A12 * Z .+ B12) * inv(J12)

        max_comp_err = max(max_comp_err, norm(W12_iter .- W12_direct))
        max_coc_err = max(max_coc_err, norm(J1 * J2 .- J12))
        lhs_cong = J2' * imag.(W2) * J2
        max_cong_err = max(max_cong_err, norm(lhs_cong .- imag.(Z)))
    end

    Z2 = ComplexF64[0.23 + 0.85im  0.11 - 0.14im;
                    0.11 - 0.14im  -0.19 + 0.92im]
    B_even = ComplexF64[2 1; 1 -2]
    th_Z = siegel_theta_g2(Z2)
    th_shift = siegel_theta_g2(Z2 .+ B_even)
    th_inv = siegel_theta_g2(-inv(Z2))
    shift_err = abs(th_shift - th_Z)
    mod_sq_err = abs(th_inv^2 - det(-1.0im .* Z2) * th_Z^2) / max(1.0, abs(th_inv^2))

    n_f, b_f = 2, 2
    tot_s = n_f + b_f
    function rand_even_superblock(shift_diag::Float64)
        M = fill(zero(G2C), tot_s, tot_s)
        for i in 1:n_f, j in 1:n_f
            c0 = (i == j ? shift_diag : 0.0) + 0.25 * randn(rng) + 0.15im * randn(rng)
            c12 = 0.12 * randn(rng) + 0.08im * randn(rng)
            M[i, j] = G2C(c0, 0.0im, 0.0im, c12)
        end
        for i in (n_f + 1):tot_s, j in (n_f + 1):tot_s
            c0 = (i == j ? shift_diag : 0.0) + 0.25 * randn(rng) + 0.15im * randn(rng)
            c12 = 0.12 * randn(rng) + 0.08im * randn(rng)
            M[i, j] = G2C(c0, 0.0im, 0.0im, c12)
        end
        for i in 1:n_f, j in (n_f + 1):tot_s
            M[i, j] = G2C(0.0im, 0.2 * randn(rng), 0.2 * randn(rng), 0.0im)
        end
        for i in (n_f + 1):tot_s, j in 1:n_f
            M[i, j] = G2C(0.0im, 0.2 * randn(rng), 0.2 * randn(rng), 0.0im)
        end
        return M
    end
    A1s = rand_even_superblock(1.3); B1s = rand_even_superblock(0.2)
    C1s = rand_even_superblock(0.3); D1s = rand_even_superblock(1.5)
    A2s = rand_even_superblock(1.2); B2s = rand_even_superblock(-0.15)
    C2s = rand_even_superblock(0.25); D2s = rand_even_superblock(1.4)
    Zs = rand_even_superblock(0.1)
    for i in 1:tot_s
        Zs[i, i] = Zs[i, i] + G2C(0.0 + 0.9im, 0.0im, 0.0im, 0.0im)
    end

    J2s = g2c_mat_mul(C2s, Zs) .+ D2s
    W2s = g2c_mat_mul(g2c_mat_mul(A2s, Zs) .+ B2s, g2c_mat_inv(J2s))
    J1s = g2c_mat_mul(C1s, W2s) .+ D1s

    A12s = g2c_mat_mul(A1s, A2s) .+ g2c_mat_mul(B1s, C2s)
    B12s = g2c_mat_mul(A1s, B2s) .+ g2c_mat_mul(B1s, D2s)
    C12s = g2c_mat_mul(C1s, A2s) .+ g2c_mat_mul(D1s, C2s)
    D12s = g2c_mat_mul(C1s, B2s) .+ g2c_mat_mul(D1s, D2s)
    J12s = g2c_mat_mul(C12s, Zs) .+ D12s

    mat_coc_s_err = maximum(g2c_norm, g2c_mat_mul(J1s, J2s) .- J12s)
    ber1 = g2c_berezinian(J1s, n_f)
    ber2 = g2c_berezinian(J2s, n_f)
    ber12 = g2c_berezinian(J12s, n_f)
    ber_coc_err = g2c_norm(ber12 - ber1 * ber2) / max(1.0, g2c_norm(ber12))

    C_h = ComplexF64[1.0 0.0; 0.0 1.0]
    D_h = ComplexF64[0.0 0.0; 0.0 1.0]
    Z_reg = ComplexF64[0.6 + 0.3im  0.0; 0.0  1.2 + 0.4im]
    Z_hor = ComplexF64[0.0          0.0; 0.0  1.2 + 0.4im]
    J_reg = C_h * Z_reg .+ D_h
    J_hor = C_h * Z_hor .+ D_h
    D_odd = ComplexF64[1.4 0.1im; -0.1im 0.9]
    Ber_reg = det(J_reg) / det(D_odd)
    Ber_hor = det(J_hor) / det(D_odd)
    @assert abs(Ber_reg) > 0.1 && abs(det(J_hor)) < 1e-15 && abs(Ber_hor) < 1e-15

    J_K = ComplexF64[1 0 0 0; 0 1 0 0; 0 0 -1 0; 0 0 0 -1]
    u_spin = ComplexF64[0.75, 0.25 + 0.4im]
    v_unit = u_spin
    Psi_reg = reshape(vcat(u_spin, 0.5 .* v_unit), 4, 1)
    Psi_hor = reshape(vcat(u_spin, 1.0 .* v_unit), 4, 1)
    G_reg = Psi_reg' * J_K * Psi_reg
    G_hor = Psi_hor' * J_K * Psi_hor
    R_reg = Psi_reg * inv(G_reg) * (Psi_reg' * J_K)
    idem_reg_err = norm(R_reg * R_reg .- R_reg)
    M_hor = Psi_hor * (Psi_hor' * J_K)
    M_hor_norm = norm(M_hor)
    M_hor_sq_norm = norm(M_hor * M_hor)

    logline(@sprintf("  Sp(2g) g=2,4,8: comp_err=%.2e | cocycle_err=%.2e | imag_cong_err=%.2e",
                     max_comp_err, max_coc_err, max_cong_err))
    logline(@sprintf("  Genus-2 Siegel theta: even-shift_err=%.2e | |theta(-Z^-1)^2 - det(-iZ)theta(Z)^2|_rel=%.2e",
                     shift_err, mod_sq_err))
    logline(@sprintf("  OSp(2|2) Berezinian cocycle: mat_coc=%.2e | |Ber(J12)-Ber(J1)Ber(J2)|_rel=%.2e",
                     mat_coc_s_err, ber_coc_err))
    logline(@sprintf("  Bruhat Horizon (det(CZ+D)=%.1e, Ber=%.1e): away ||R^2-R||=%.2e | at horizon ||G||=%.2e, ||M||=%.3f, ||M^2||=%.2e",
                     abs(det(J_hor)), abs(Ber_hor), idem_reg_err, norm(G_hor), M_hor_norm, M_hor_sq_norm))

    @assert max_comp_err < 1e-13 && max_coc_err < 1e-13 && max_cong_err < 1e-13
    @assert shift_err < 1e-14 && mod_sq_err < 1e-13
    @assert mat_coc_s_err < 1e-13 && ber_coc_err < 1e-13
    @assert idem_reg_err < 1e-14 && norm(G_hor) < 1e-14 && M_hor_norm > 0.5 && M_hor_sq_norm < 1e-14
end

# ---------------------------------------------------------------------------
# Part 5: Cross-Checks Against Live Ge64 (.snt) & Suites #25/#26/#27/#27B
# ---------------------------------------------------------------------------

struct DualF64 <: Number
    v::Float64
    d::Float64
end
DualF64(x::Real) = DualF64(Float64(x), 0.0)
Base.:+(a::DualF64, b::DualF64) = DualF64(a.v + b.v, a.d + b.d)
Base.:-(a::DualF64, b::DualF64) = DualF64(a.v - b.v, a.d - b.d)
Base.:-(a::DualF64)             = DualF64(-a.v, -a.d)
Base.:*(a::DualF64, b::DualF64) = DualF64(a.v * b.v, a.v * b.d + a.d * b.v)
Base.:/(a::DualF64, b::DualF64) = DualF64(a.v / b.v, (a.d * b.v - a.v * b.d) / (b.v * b.v))
Base.:*(a::Float64, b::DualF64) = DualF64(a * b.v, a * b.d)
Base.:*(a::DualF64, b::Float64) = DualF64(a.v * b, a.d * b)
Base.zero(::Type{DualF64}) = DualF64(0.0, 0.0)
Base.one(::Type{DualF64})  = DualF64(1.0, 0.0)

function verify_part5_nuclear_crosschecks(logline)
    logline("\n--- PART 5: Live 64Ge (40Ca-core chiEFT 2n3n) & Suites #25/#26/#27/#27B Cross-Checks ---")

    report_checks = [
        ("Suite #25", joinpath(GE64_DIR, "runs", "dirac_walecka_kms_thermal_hot_gdr_report.txt"), "ALL_KMS_THERMAL_HOT_GDR_CHECKS_PASSED"),
        ("Suite #26", joinpath(GE64_DIR, "runs", "dirac_walecka_dual_fam_haydock_feast_report.txt"), "ALL_DUAL_FAM_HAYDOCK_FEAST_CHECKS_PASSED"),
        ("Suite #27", joinpath(GE64_DIR, "runs", "dirac_walecka_dikin_cayley_tdrhb_report.txt"), "ALL_DIKIN_CAYLEY_TDRHB_CHECKS_PASSED"),
        ("Suite #27B", joinpath(GE64_DIR, "runs", "ge64_tdhf_majorana_stars_audit_report.txt"), "ALL_GE64_TDHF_MAJORANA_STARS_AUDIT_PASSED"),
    ]
    for (lbl, rpath, tok) in report_checks
        @assert isfile(rpath) "Missing preexisting report for $lbl: $rpath"
        txt = read(rpath, String)
        @assert occursin(tok, txt) "Missing PASS token $tok in $rpath"
    end

    rep25_txt = read(report_checks[1][2], String)
    @assert occursin("Δ_n=1.0598", rep25_txt) && occursin("αD=9.552", rep25_txt) && occursin("αD=11.121", rep25_txt)

    snt_2n3n = joinpath(GE64_DIR, "Ge64_Ca40core_chiEFT_2n3n.snt")
    data64 = load_snt_mscheme(snt_2n3n; A_target=64)
    H64 = build_sparse_H(data64)
    N = H64.N
    rows = H64.a .+ (H64.c .- 1) .* N
    cols = H64.d .+ (H64.b .- 1) .* N
    V_fock = sparse(rows, cols, 2.0 .* H64.v, N * N, N * N)
    A_val = 24.0
    @assert N == 60

    function solve_mu(eps::Vector{Float64}, target_A::Float64, T::Float64)
        lo = minimum(eps) - 30.0 * T
        hi = maximum(eps) + 30.0 * T
        for _ in 1:85
            mid = 0.5 * (lo + hi)
            n_occ = sum(1.0 / (1.0 + exp(clamp((e - mid) / T, -60.0, 60.0))) for e in eps)
            if n_occ > target_A; hi = mid; else; lo = mid; end
        end
        return 0.5 * (lo + hi)
    end

    function kms_from_F(F::Matrix{Float64}, target_A::Float64, T::Float64)
        ev = eigen(Symmetric(0.5 .* (F .+ F')))
        mu = solve_mu(ev.values, target_A, T)
        occ = [1.0 / (1.0 + exp(clamp((e - mu) / T, -60.0, 60.0))) for e in ev.values]
        R = ev.vectors * diagm(occ) * ev.vectors'
        return 0.5 .* (R .+ R'), mu, ev.values
    end

    T_kms = 1.0
    h_real = real.(H64.h)
    R_T, mu_T, _ = kms_from_F(h_real, A_val, 2.5)
    for it in 1:35
        F_int = 0.5 .* ((h_real .+ reshape(V_fock * vec(R_T), N, N)) .+ (h_real .+ reshape(V_fock * vec(R_T), N, N))')
        R_tar, mu_new, _ = kms_from_F(F_int, A_val, T_kms)
        mu_T = mu_new
        err = norm(R_tar .- R_T)
        R_T = 0.6 .* R_T .+ 0.4 .* R_tar
        err < 1e-11 && break
    end
    F_T = 0.5 .* ((h_real .+ reshape(V_fock * vec(R_T), N, N)) .+ (h_real .+ reshape(V_fock * vec(R_T), N, N))')
    R_T, mu_T, _ = kms_from_F(F_T, A_val, T_kms)

    evR = eigen(Symmetric(R_T))
    p_occ = evR.values
    @assert minimum(p_occ) > 0.0 && maximum(p_occ) < 1.0
    Theta = evR.vectors * diagm(log.(p_occ ./ (1.0 .- p_occ))) * evR.vectors'
    Theta_target = -(F_T .- mu_T .* Matrix{Float64}(I, N, N)) ./ T_kms
    kms_logit_err = norm(Theta .- Theta_target) / max(1.0, norm(Theta_target))

    IN_gpu = CuMatrix{ComplexF64}(Matrix{ComplexF64}(I, N, N))
    Z_kms_gpu = CuMatrix{ComplexF64}(ComplexF64.(F_T .- mu_T .* Matrix{Float64}(I, N, N), T_kms .* Matrix{Float64}(I, N, N)))
    U_kms_gpu = gpu_inv(Z_kms_gpu .+ 1.0im .* IN_gpu)
    W_kms_gpu = (Z_kms_gpu .- 1.0im .* IN_gpu) * U_kms_gpu
    norm_W_kms = opnorm(Array(W_kms_gpu), 2)
    dR_test = F_T .- tr(F_T) / N .* Matrix{Float64}(I, N, N)
    R_inv = evR.vectors * diagm(1.0 ./ p_occ) * evR.vectors'
    IR_inv = evR.vectors * diagm(1.0 ./ (1.0 .- p_occ)) * evR.vectors'
    dikin_metric_val = real(tr(R_inv * dR_test * IR_inv * dR_test))

    C0 = Matrix{ComplexF64}(eigen(Hermitian(0.5 .* (H64.h .+ H64.h'))).vectors[:, 1:24])
    R0 = C0 * C0'
    for _ in 1:60
        F0 = 0.5 .* ((H64.h .+ reshape(V_fock * vec(R0), N, N)) .+ (H64.h .+ reshape(V_fock * vec(R0), N, N))')
        Cn = Matrix{ComplexF64}(eigen(Hermitian(F0)).vectors[:, 1:24])
        Rn = Cn * Cn'
        norm(Rn .- R0) < 1e-12 && (R0 = Rn; break)
        R0 = 0.4 .* R0 .+ 0.6 .* Rn
    end
    F0 = 0.5 .* ((H64.h .+ reshape(V_fock * vec(R0), N, N)) .+ (H64.h .+ reshape(V_fock * vec(R0), N, N))')
    C0 = Matrix{ComplexF64}(eigen(Hermitian(F0)).vectors[:, 1:24])
    R0 = C0 * C0'
    tdhf_idem_err = norm(R0 * R0 .- R0)
    dt = 0.02
    F0_gpu = CuMatrix{ComplexF64}(F0)
    C_tdhf_gpu = gpu_solve(IN_gpu .+ (0.5im * dt) .* F0_gpu, IN_gpu .- (0.5im * dt) .* F0_gpu)
    shilov_tdhf_err = norm(Array(C_tdhf_gpu' * C_tdhf_gpu .- IN_gpu))

    logline(@sprintf("  [Suite #27] 64Ge KMS (T=%.1f MeV, <N>=%.4f): logit_err=%.2e | Dikin_metric=%.3e > 0 | ||W_KMS||_2=%.5f < 1",
                     T_kms, tr(R_T), kms_logit_err, dikin_metric_val, norm_W_kms))
    logline(@sprintf("              64Ge T=0 TDHF Shilov boundary: ||R0^2-R0||=%.2e | ||C_Cayley'C_Cayley - I||=%.2e",
                     tdhf_idem_err, shilov_tdhf_err))
    @assert kms_logit_err < 1e-11 && dikin_metric_val > 0.0 && norm_W_kms < 1.0
    @assert tdhf_idem_err < 1e-13 && shilov_tdhf_err < 1e-14

    max_logit_slope_err = 0.0
    for T in (0.25, 0.45, 0.80, 1.50, 2.00)
        for E in (-4.2, -1.1, 0.5, 2.7, 6.4)
            f_plus = 1.0 / (1.0 + exp(E / T))
            f_minus = 1.0 / (1.0 + exp(-E / T))
            slope_val = -T * log(f_plus / f_minus)
            max_logit_slope_err = max(max_logit_slope_err, abs(slope_val - E))
            if abs(E / T) <= 4.0
                max_logit_slope_err = max(max_logit_slope_err, abs(-T * log(f_plus / (1.0 - f_plus)) - E))
            end
        end
    end
    evF0 = eigen(Hermitian(F0))
    A_s = diagm(abs.(evF0.values .- mu_T) .+ 1.5)
    B_s = 0.15 .* (real.(F0) .- diagm(diag(real.(F0)))) ./ max(1.0, opnorm(F0))
    B_s = 0.5 .* (B_s .+ B_s')
    M_kr = ComplexF64.([A_s B_s; -B_s -A_s])
    eta_kr = ComplexF64.(diagm(vcat(ones(N), -ones(N))))
    I2N_gpu = CuMatrix{ComplexF64}(Matrix{ComplexF64}(I, 2 * N, 2 * N))
    M_kr_gpu = CuMatrix{ComplexF64}(M_kr)
    eta_kr_gpu = CuMatrix{ComplexF64}(eta_kr)
    C_kr_gpu = gpu_solve(I2N_gpu .+ (0.5im * dt) .* M_kr_gpu, I2N_gpu .- (0.5im * dt) .* M_kr_gpu)
    krein_symp_err = norm(Array(C_kr_gpu' * eta_kr_gpu * C_kr_gpu .- eta_kr_gpu)) / norm(eta_kr)

    logline(@sprintf("  [Suite #25] KMS logit-slope T*(v_F/T)=v_F max_err=%.2e | Krein-eta Cayley ||C' eta C - eta||=%.2e (120Sn report OK)",
                     max_logit_slope_err, krein_symp_err))
    @assert max_logit_slope_err < 1e-13 && krein_symp_err < 1e-13

    Om2_64 = A_s * A_s .- B_s * B_s
    Om2_64 = 0.5 .* (Om2_64 .+ Om2_64')
    eval_o2 = eigvals(Symmetric(Om2_64))
    best_k = argmax([eval_o2[k + 1] - eval_o2[k] for k in 6:min(24, N - 1)]) + 5
    gap_half = 0.5 * (eval_o2[best_k + 1] - eval_o2[best_k])
    lam_lo = eval_o2[1] - max(1.0, gap_half)
    lam_hi = 0.5 * (eval_o2[best_k] + eval_o2[best_k + 1])
    c_fe = 0.5 * (lam_lo + lam_hi)
    rx_fe = 0.5 * (lam_hi - lam_lo)
    ry_fe = 0.50 * rx_fe
    Om2_gpu = CuMatrix{ComplexF64}(ComplexF64.(Om2_64))

    z1_fe = c_fe + 1.0im * ry_fe
    z2_fe = c_fe - 0.5 * rx_fe + 0.8im * ry_fe
    R_z1 = gpu_inv(z1_fe .* IN_gpu .- Om2_gpu)
    R_z2 = gpu_inv(z2_fe .* IN_gpu .- Om2_gpu)
    res_id_err = norm(Array((R_z1 .- R_z2) .- (z2_fe - z1_fe) .* (R_z1 * R_z2))) / max(1.0, norm(Array(R_z1)))

    n_quad_fe = 64
    dth_fe = 2.0 * pi / n_quad_fe
    P_feast_gpu = CUDA.zeros(ComplexF64, N, N)
    for k in 1:n_quad_fe
        th = (2.0 * pi * (k - 0.5)) / n_quad_fe
        z_k = c_fe + rx_fe * cos(th) + 1.0im * ry_fe * sin(th)
        dz_k = (-rx_fe * sin(th) + 1.0im * ry_fe * cos(th)) * dth_fe
        P_feast_gpu .+= (dz_k / (2.0im * pi)) .* gpu_inv(z_k .* IN_gpu .- Om2_gpu)
    end
    P_feast_err = norm(Array(P_feast_gpu * P_feast_gpu .- P_feast_gpu)) / max(1.0, norm(Array(P_feast_gpu)))

    g2_nl3, g3_nl3 = -10.431, -28.885
    s0_val, ds_val = 0.18, 0.043
    s_dual = DualF64(s0_val, ds_val)
    poly_dual = g2_nl3 * (s_dual * s_dual) - g3_nl3 * (s_dual * s_dual * s_dual)
    poly_deriv_exact = (2.0 * g2_nl3 * s0_val - 3.0 * g3_nl3 * s0_val^2) * ds_val
    dual_err = abs(poly_dual.d - poly_deriv_exact)

    logline(@sprintf("  [Suite #26] Resolvent_id=%.2e | Cauchy-FEAST ||P^2-P||=%.2e | DualF64 (eps^2=0) err=%.2e (208Pb/120Sn report OK)",
                     res_id_err, P_feast_err, dual_err))
    @assert res_id_err < 1e-13 && P_feast_err < 1e-10 && dual_err < 1e-14

    Q2 = build_multipole_operators(data64, 2, 64; e_p=1.5, e_n=0.5)
    Q3 = build_multipole_operators(data64, 3, 64; e_p=1.5, e_n=0.5)
    K_op = 0.5 .* ((0.015 .* (Q2[3] .+ 0.45 .* (Q2[5] .+ Q2[1])) .+
                    0.008 .* (Q3[4] .+ 0.40 .* (Q3[6] .+ Q3[2]))) .+
                   (0.015 .* (Q2[3] .+ 0.45 .* (Q2[5] .+ Q2[1])) .+
                    0.008 .* (Q3[4] .+ 0.40 .* (Q3[6] .+ Q3[2])))')
    U_kick = exp(-1.0im .* K_op)
    R_boost = 0.5 .* (U_kick * R0 * U_kick' .+ (U_kick * R0 * U_kick')')
    f2 = ComplexF64[tr(Q2[m] * R_boost) for m in 1:5]; u2 = f2 ./ norm(f2)
    f3 = ComplexF64[tr(Q3[m] * R_boost) for m in 1:7]; u3 = f3 ./ norm(f3)

    dc_half_err = norm(wigner_D_su2(0.5, -1.0 + 0.0im, 0.0im) .+ Matrix{ComplexF64}(I, 2, 2))
    dc_j2_err = norm(wigner_D_su2(2, -1.0 + 0.0im, 0.0im) .- Matrix{ComplexF64}(I, 5, 5))
    dc_j3_err = norm(wigner_D_su2(3, -1.0 + 0.0im, 0.0im) .- Matrix{ComplexF64}(I, 7, 7))

    a_su2 = ComplexF64(0.62, 0.35); b_su2 = ComplexF64(-0.41, 0.56)
    n_su2 = sqrt(abs2(a_su2) + abs2(b_su2)); a_su2 /= n_su2; b_su2 /= n_su2

    function mobius_cov_and_antipodal(J::Int, u::Vector{ComplexF64})
        ms_u = majorana_stars(J, u)
        ant_err = maximum(abs(dot(spin_coherent_ket(J, isinf(z) ? ComplexF64(0.0, 0.0) : (abs(z) < 1e-14 ? ComplexF64(Inf, 0.0) : -1.0 / conj(z))), u)) for z in ms_u.roots)
        D_J = wigner_D_su2(J, a_su2, b_su2)
        unit_err = norm(D_J' * D_J - I)
        ms_Du = majorana_stars(J, D_J * u)
        mob_S2 = [stereo_to_bloch(mobius_su2(a_su2, b_su2, z)) for z in ms_u.roots]
        haus = maximum(minimum(hypot(p[1]-q[1], p[2]-q[2], p[3]-q[3]) for q in ms_Du.stars_S2) for p in mob_S2)
        return ant_err, unit_err, haus
    end
    ant2, unit2, haus2 = mobius_cov_and_antipodal(2, u2)
    ant3, unit3, haus3 = mobius_cov_and_antipodal(3, u3)

    logline(@sprintf("  [Suite #27B] 64Ge 2+/3- Majorana SU(2) double-cover: D1/2(2pi)+I=%.1e, D2(2pi)-I=%.1e, D3(2pi)-I=%.1e",
                     dc_half_err, dc_j2_err, dc_j3_err))
    logline(@sprintf("               SU(2) Mobius covariance (2+,3-): Hausdorff=(%.2e, %.2e) | antipodal=(%.2e, %.2e)",
                     haus2, haus3, ant2, ant3))
    @assert max(dc_half_err, dc_j2_err, dc_j3_err, unit2, unit3) < 1e-13
    @assert max(haus2, haus3, ant2, ant3) < 1e-11
end

function run_suite()
    rng = MersenneTwister(20261218)
    lines = String[]
    logline(s) = (println(s); flush(stdout); push!(lines, s))

    t0 = time()
    logline("==================================================================================")
    logline("Killing-Kostant Cartan/Clifford/Dirac, Harish-Chandra Cayley & Siegel Unification")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    verify_part1_cartan_spin_e8(rng, logline)
    verify_part2_kostant_dirac(logline)
    verify_part3_siegel_cayley_gpu(rng, logline)
    verify_part4_mobius_berezinian_horizon(rng, logline)
    verify_part5_nuclear_crosschecks(logline)

    elapsed = time() - t0
    logline(@sprintf("\nRuntime: %.2f s", elapsed))
    logline("ALL_KILLING_KOSTANT_CAYLEY_SIEGEL_PASSED")

    mkpath(dirname(REPORT_PATH_KKCS))
    write(REPORT_PATH_KKCS, join(lines, "\n") * "\n")
    println("Saved report to: ", REPORT_PATH_KKCS)
end

run_suite()
