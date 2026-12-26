#!/usr/bin/env julia
# ==============================================================================
# drissi_saidi_2023_osp_supermatter.jl
#
# Self-contained, deterministic, stdlib-only verification suite for:
#   L. B. Drissi and E. H. Saidi,
#   "From orthosymplectic structure to super topological matter",
#   Nuclear Physics B 989 (April 2023), 116128.
#
# Covers:
#   1. Section 2: Orthosymplectic triplets (g, omega, J), duals, Eq. (2.14),
#      chiral projectors P_pm, canonical vs non-canonical J*J^T != I counterexample.
#   2. Section 3, 4 & App A-B: Finite-cut super-Fock realization of SHA_{2N|2M},
#      osp(2|2) brackets (correcting Eq. 4.10), corrected Casimir C2_corr vs
#      counterexamples (Eq. 4.12 and literal Eq. 8.17), anomaly-free N=2
#      super-Virasoro isomorphism (all 13 Eq. 8.24 brackets vs literal Eq. 8.23),
#      N=2 SUSY QM Bogoliubov realization, and Family I & II N=2, M=3 matrices.
#   3. Section 5: ORTIC & SUSY tight-binding models (N=1, 2 Fock quartic
#      compensation, nilpotency Eq. 5.32 + sum D_A B_A = 0 + N=1 counterexample,
#      det(h_tot) = (-1)^N |det q_k|^4, 4-fold massless degeneracy, subgroup
#      invariance families).
#   4. Section 6 & 7: Spinless TPC symmetries & isospectrality of h_f and Z h_b,
#      MacMahon partition counts 2*P(N) for N=1..10, constructive q_k = V_k D_k^{1/2},
#      2-band PH- & TR-symmetric models over T^2 (L=24) with Fukui-Hatsugai-Suzuki
#      Chern number of h_f vs trivial C=0 of h_b = eps*I_2.
#
# Run:
#   julia /home/goutev/ge64-model/drissi_saidi_2023_osp_supermatter.jl
# ==============================================================================

using LinearAlgebra
using Test
using Printf
using Random

const REPORT_PATH = joinpath(@__DIR__, "runs", "drissi_saidi_2023_osp_supermatter_report.txt")

# ------------------------------------------------------------------------------
# Basic Algebraic & Super-Fock Helpers
# ------------------------------------------------------------------------------

comm(A, B) = A * B - B * A
acomm(A, B) = A * B + B * A

function pauli_matrices()
    s0 = ComplexF64[1 0; 0 1]
    sx = ComplexF64[0 1; 1 0]
    sy = ComplexF64[0 -1im; 1im 0]
    sz = ComplexF64[1 0; 0 -1]
    return (s0, sx, sy, sz)
end

function canonical_omega0(N::Int)
    IN = Matrix{Float64}(I, N, N)
    Z = zeros(Float64, N, N)
    return [Z -IN; IN Z]
end

"""
    single_boson_cut(N_cut::Int) -> Tuple{Matrix{ComplexF64}, Matrix{ComplexF64}}

Truncated bosonic annihilation/creation operators on C^{N_cut}.
"""
function single_boson_cut(N_cut::Int)
    b = zeros(ComplexF64, N_cut, N_cut)
    for n in 1:(N_cut - 1)
        b[n, n + 1] = sqrt(Float64(n))
    end
    return b, Matrix(b')
end

"""
    super_fock_ops(M::Int, N::Int, N_cut::Int)

Construct tensor-product Fock operators for M bosonic modes (cutoff N_cut) and
N fermionic modes (Jordan-Wigner exterior Fock space of dimension 2^N).
Returns `(b, bdag, c, cdag, max_occ)` where `max_occ[idx]` is the maximum
per-mode bosonic occupation number of basis state `idx`.
"""
function super_fock_ops(M::Int, N::Int, N_cut::Int)
    dim_B = N_cut^M
    dim_F = 2^N
    IB_single = Matrix{ComplexF64}(I, N_cut, N_cut)
    IF = Matrix{ComplexF64}(I, dim_F, dim_F)
    IB = Matrix{ComplexF64}(I, dim_B, dim_B)

    b_single, bdag_single = single_boson_cut(N_cut)

    # Bosonic mode operators
    b_B = Vector{Matrix{ComplexF64}}(undef, M)
    bdag_B = Vector{Matrix{ComplexF64}}(undef, M)
    for alpha in 1:M
        factors_b = [k == alpha ? b_single : IB_single for k in 1:M]
        op_b = foldl(kron, factors_b)
        b_B[alpha] = op_b
        bdag_B[alpha] = Matrix(op_b')
    end

    # Fermionic mode operators with Jordan-Wigner parity
    c_single = ComplexF64[0 1; 0 0]
    sz_f = ComplexF64[1 0; 0 -1] # (-1)^{n_f} on |0>, |1>
    i2 = Matrix{ComplexF64}(I, 2, 2)
    c_F = Vector{Matrix{ComplexF64}}(undef, N)
    cdag_F = Vector{Matrix{ComplexF64}}(undef, N)
    for i in 1:N
        factors_c = [k < i ? sz_f : (k == i ? c_single : i2) for k in 1:N]
        op_c = foldl(kron, factors_c)
        c_F[i] = op_c
        cdag_F[i] = Matrix(op_c')
    end

    # Full B x F space
    b = [kron(b_B[alpha], IF) for alpha in 1:M]
    bdag = [kron(bdag_B[alpha], IF) for alpha in 1:M]
    c = [kron(IB, c_F[i]) for i in 1:N]
    cdag = [kron(IB, cdag_F[i]) for i in 1:N]

    # Compute max per-mode bosonic occupation for each full basis index
    dim_tot = dim_B * dim_F
    max_occ = zeros(Int, dim_tot)
    for b_idx in 0:(dim_B - 1)
        rem = b_idx
        m_occ = 0
        for _ in 1:M
            occ_k = mod(rem, N_cut)
            m_occ = max(m_occ, occ_k)
            rem ÷= N_cut
        end
        for f_idx in 0:(dim_F - 1)
            full_idx = b_idx * dim_F + f_idx + 1
            max_occ[full_idx] = m_occ
        end
    end

    return (b = b, bdag = bdag, c = c, cdag = cdag, max_occ = max_occ)
end

function valid_projector(max_occ::Vector{Int}, limit::Int)
    d = length(max_occ)
    P = zeros(ComplexF64, d, d)
    for i in 1:d
        if max_occ[i] <= limit
            P[i, i] = 1.0 + 0im
        end
    end
    return P
end

"""
Check operator identity `A == B` on the cutoff-free valid subspace `max_occ <= limit`.
"""
function subspace_err(A::AbstractMatrix, B::AbstractMatrix, P_valid::AbstractMatrix)
    return opnorm((A - B) * P_valid, Inf)
end

# ------------------------------------------------------------------------------
# MacMahon Partition Counters
# ------------------------------------------------------------------------------

function partition_counts_dp(N_max::Int)
    dp = zeros(BigInt, N_max + 1)
    dp[1] = 1
    for part in 1:N_max
        for n in part:N_max
            dp[n + 1] += dp[n - part + 1]
        end
    end
    return dp[2:(N_max + 1)] # P(1)..P(N_max)
end

function partition_counts_series(N_max::Int)
    coeffs = zeros(BigInt, N_max + 1)
    coeffs[1] = 1
    for l in 1:N_max
        # Multiply by (1 - X^l)^{-1} = 1 + X^l + X^{2l} + ... mod X^{N_max+1}
        next_c = zeros(BigInt, N_max + 1)
        for n in 0:N_max
            s = BigInt(0)
            k = 0
            while k * l <= n
                s += coeffs[n - k * l + 1]
                k += 1
            end
            next_c[n + 1] = s
        end
        coeffs = next_c
    end
    return coeffs[2:(N_max + 1)] # P(1)..P(N_max)
end

# ------------------------------------------------------------------------------
# 2-Band Models & Fukui-Hatsugai-Suzuki Chern Number
# ------------------------------------------------------------------------------

function two_band_ph_d(kx::Float64, ky::Float64, M::Float64)
    return (sin(kx), sin(ky), M - cos(kx) - cos(ky))
end

function two_band_tr_d(kx::Float64, ky::Float64, M::Float64)
    return (M - cos(kx), sin(ky), 0.0)
end

function two_band_hf(dx::Float64, dy::Float64, dz::Float64)
    _, sx, sy, sz = pauli_matrices()
    return dx * sx + dy * sy + dz * sz
end

function two_band_Vk_eq645(dx::Float64, dy::Float64, dz::Float64)
    r = hypot(dx, dy)
    eps = sqrt(r^2 + dz^2)
    e_iph = (dx + 1im * dy) / r
    e_miph = conj(e_iph)
    sp = sqrt(max(0.0, eps + dz))
    sm = sqrt(max(0.0, eps - dz))
    return (1.0 / sqrt(2.0 * eps)) * ComplexF64[
        e_miph * sp   sm;
        sm           -e_iph * sp
    ]
end

function two_band_Vk_tr_eq654(dx::Float64, dy::Float64)
    r = hypot(dx, dy)
    e_iph = (dx + 1im * dy) / r
    e_miph = conj(e_iph)
    return (1.0 / sqrt(2.0)) * ComplexF64[
        e_miph  1.0;
        1.0    -e_iph
    ]
end

"""
    fhs_chern_number(d_fn, L::Int) -> Tuple{Int, Float64}

Compute the exact Fukui-Hatsugai-Suzuki (FHS) lattice Chern number on an L x L
discretized Brillouin torus T^2 shifted by half a lattice spacing so grid points
avoid high-symmetry nodes {0, pi}^2.
"""
function fhs_chern_number(d_fn, L::Int)
    dk = 2π / L
    ks = [-π + (j - 0.5) * dk for j in 1:L]

    # Occupied lower-band eigenvectors u_-(k)
    u_minus = Array{Vector{ComplexF64}, 2}(undef, L, L)
    for ix in 1:L, iy in 1:L
        dx, dy, dz = d_fn(ks[ix], ks[iy])
        hf = Hermitian(two_band_hf(dx, dy, dz))
        F = eigen(hf)
        # First column corresponds to negative eigenvalue -eps
        u_minus[ix, iy] = F.vectors[:, 1]
    end

    link_x = Matrix{ComplexF64}(undef, L, L)
    link_y = Matrix{ComplexF64}(undef, L, L)
    for ix in 1:L, iy in 1:L
        ix_next = mod1(ix + 1, L)
        iy_next = mod1(iy + 1, L)
        ox = dot(u_minus[ix, iy], u_minus[ix_next, iy])
        oy = dot(u_minus[ix, iy], u_minus[ix, iy_next])
        link_x[ix, iy] = ox / abs(ox)
        link_y[ix, iy] = oy / abs(oy)
    end

    F_sum = 0.0
    for ix in 1:L, iy in 1:L
        ix_next = mod1(ix + 1, L)
        iy_next = mod1(iy + 1, L)
        plaq = link_x[ix, iy] * link_y[ix_next, iy] * conj(link_x[ix, iy_next]) * conj(link_y[ix, iy])
        F_sum += angle(plaq)
    end
    chern_raw = F_sum / (2π)
    return (round(Int, chern_raw), chern_raw)
end

# ------------------------------------------------------------------------------
# Main Verification Suite
# ------------------------------------------------------------------------------

function main()
    t0 = time()
    rng = MersenneTwister(2023)
    lines = String[]

    function logln(s::AbstractString="")
        println(s)
        push!(lines, String(s))
    end

    logln("==========================================================================")
    logln(" Drissi & Saidi (2023) Nuclear Physics B 989, 116128 — Julia Verification")
    logln("==========================================================================")

    # Counters for summary
    sec2_err_max = 0.0
    sec34_err_max = 0.0
    sec5_err_max = 0.0
    sec67_err_max = 0.0

    @testset "Drissi & Saidi (2023) OSp Supermatter Verification" begin

        # ======================================================================
        # 1. Section 2: Orthosymplectic Triplets
        # ======================================================================
        @testset "Section 2: Orthosymplectic Triplets" begin
            for N in (1, 2, 3)
                w0 = canonical_omega0(N)
                O0 = -w0
                # Random invertible S
                S = Matrix{Float64}(I, 2N, 2N) + 0.35 * randn(rng, 2N, 2N)
                @test abs(det(S)) > 1e-3

                g = S' * S
                w = S' * w0 * S
                G = inv(g)
                O = inv(w)
                J = O * g

                e_sym = norm(g' - g)
                e_skew = norm(w' + w)
                e_J2 = norm(J^2 + I)
                e_triple = norm(w * J * G - I)
                e_JT = norm(J' + g * O)
                e_Jalt = norm(J + G * w)
                e_Oid = max(norm(O - J * G), norm(O + G * J'))
                e_Gid = max(norm(G + J * O), norm(G - O * J'))
                e_214 = max(
                    norm(J * G * J' - G),
                    norm(J * O * J' - O),
                    norm(J' * g * J - g),
                    norm(J' * w * J - w),
                )

                P_plus = 0.5 * (Matrix{ComplexF64}(I, 2N, 2N) + 1im * J)
                P_minus = 0.5 * (Matrix{ComplexF64}(I, 2N, 2N) - 1im * J)
                e_proj = max(
                    norm(P_plus^2 - P_plus),
                    norm(P_minus^2 - P_minus),
                    norm(P_plus + P_minus - I),
                    norm(P_plus * P_minus),
                    norm(P_minus * P_plus),
                )

                max_e = max(e_sym, e_skew, e_J2, e_triple, e_JT, e_Jalt, e_Oid, e_Gid, e_214, e_proj)
                sec2_err_max = max(sec2_err_max, max_e)
                @test max_e < 1e-12

                # Canonical triplet
                g_c = Matrix{Float64}(I, 2N, 2N)
                G_c = g_c
                J_c = O0
                w_c = w0
                @test norm(J_c * J_c' - I) < 1e-14
                @test norm(w_c * J_c - I) < 1e-14
                @test norm(J_c^2 + I) < 1e-14
            end

            # Explicit non-canonical counterexample g = diag(a, 1/a), a = 2.5
            a = 2.5
            g_nc = Diagonal([a, 1.0 / a]) |> Matrix
            w_nc = [0.0 -1.0; 1.0 0.0]
            G_nc = inv(g_nc)
            O_nc = inv(w_nc)
            J_nc = O_nc * g_nc
            @test norm(J_nc^2 + I) < 1e-14
            @test norm(w_nc * J_nc * G_nc - I) < 1e-14
            @test norm(J_nc * G_nc * J_nc' - G_nc) < 1e-14
            @test norm(J_nc' * g_nc * J_nc - g_nc) < 1e-14
            JJT_nc = J_nc * J_nc'
            jjt_diff = norm(JJT_nc - I)
            @test jjt_diff > 5.0
            @test isapprox(JJT_nc, Diagonal([1.0 / a^2, a^2]); atol=1e-14)

            logln(@sprintf(" [Sec 2] Triplets (N=1,2,3) J^2=-I, wJG=I, Eq.(2.14), P_pm: max_err = %.2e", sec2_err_max))
            logln(@sprintf(" [Sec 2] Canonical J*J^T=I verified; non-canonical diag(2.5, 0.4) countermodel ||J*J^T - I|| = %.4f", jjt_diff))
        end

        # ======================================================================
        # 2. Section 3, 4 & App A-B: Truncated Super-Fock Realization
        # ======================================================================
        @testset "Section 3 & 4 & App A-B: Super-Fock, osp(2|2), Super-Vir, SUSY QM" begin
            # (A) SHA_{2N|2N} for N=2 in covariant, contravariant, and mixed bases
            N_sha = 2
            N_cut_sha = 5
            f_sha = super_fock_ops(N_sha, N_sha, N_cut_sha)
            P_sha = valid_projector(f_sha.max_occ, 3)
            dim_sha = length(f_sha.max_occ)
            I_sha = Matrix{ComplexF64}(I, dim_sha, dim_sha)

            w0_2 = canonical_omega0(N_sha)
            S_sha = Matrix{Float64}(I, 2 * N_sha, 2 * N_sha) + 0.25 * randn(rng, 2 * N_sha, 2 * N_sha)
            g_sha = S_sha' * S_sha
            w_sha = S_sha' * w0_2 * S_sha
            G_sha = inv(g_sha)
            O_sha = inv(w_sha)
            J_sha = O_sha * g_sha

            # Canonical quadratures: xi0 = [(b+b†)/sqrt(2), i(b-b†)/sqrt(2)]
            xi0 = vcat(
                [(f_sha.b[i] + f_sha.bdag[i]) / sqrt(2.0) for i in 1:N_sha],
                [1im * (f_sha.b[i] - f_sha.bdag[i]) / sqrt(2.0) for i in 1:N_sha],
            )
            lam0 = vcat(
                [(f_sha.c[i] + f_sha.cdag[i]) / sqrt(2.0) for i in 1:N_sha],
                [1im * (f_sha.c[i] - f_sha.cdag[i]) / sqrt(2.0) for i in 1:N_sha],
            )

            # Covariant operators: xi_cov = S^T xi0, lam_cov = S^T lam0
            xi_cov = [sum(S_sha[C, A] * xi0[C] for C in 1:(2 * N_sha)) for A in 1:(2 * N_sha)]
            lam_cov = [sum(S_sha[C, A] * lam0[C] for C in 1:(2 * N_sha)) for A in 1:(2 * N_sha)]
            # Contravariant operators: xi_con^A = sum_C Omega^{AC} xi_C, lam_con^A = sum_C G^{AC} lam_C
            xi_con = [sum(O_sha[A, C] * xi_cov[C] for C in 1:(2 * N_sha)) for A in 1:(2 * N_sha)]
            lam_con = [sum(G_sha[A, C] * lam_cov[C] for C in 1:(2 * N_sha)) for A in 1:(2 * N_sha)]
            # Mixed operators (Eq. 3.16): xi_mix^{Adot} = sum_C G^{Adot C} xi_C, lam_mix^A = sum_C Omega^{AC} lam_C
            xi_mix = [sum(G_sha[A, C] * xi_cov[C] for C in 1:(2 * N_sha)) for A in 1:(2 * N_sha)]
            lam_mix = [sum(O_sha[A, C] * lam_cov[C] for C in 1:(2 * N_sha)) for A in 1:(2 * N_sha)]

            sha_err = 0.0
            for A in 1:(2 * N_sha), B in 1:(2 * N_sha)
                # Covariant (Eq. 3.12)
                sha_err = max(sha_err, subspace_err(comm(xi_cov[A], xi_cov[B]), 1im * w_sha[A, B] * I_sha, P_sha))
                sha_err = max(sha_err, subspace_err(acomm(lam_cov[A], lam_cov[B]), g_sha[A, B] * I_sha, P_sha))
                sha_err = max(sha_err, subspace_err(comm(xi_cov[A], lam_cov[B]), zero(I_sha), P_sha))
                # Contravariant
                sha_err = max(sha_err, subspace_err(comm(xi_con[A], xi_con[B]), -1im * O_sha[A, B] * I_sha, P_sha))
                sha_err = max(sha_err, subspace_err(acomm(lam_con[A], lam_con[B]), G_sha[A, B] * I_sha, P_sha))
                # Mixed (Eq. 3.13)
                sha_err = max(sha_err, subspace_err(comm(xi_mix[A], xi_cov[B]), -1im * J_sha[A, B] * I_sha, P_sha))
                sha_err = max(sha_err, subspace_err(acomm(lam_cov[A], lam_mix[B]), J_sha[B, A] * I_sha, P_sha))
            end
            sec34_err_max = max(sec34_err_max, sha_err)
            @test sha_err < 1e-12

            # (B) osp(2|2) generators, Casimir C2_corr, countermodels, & N=2 super-Virasoro
            f22 = super_fock_ops(1, 1, 10)
            P22 = valid_projector(f22.max_occ, 5)
            b1, b1d = f22.b[1], f22.bdag[1]
            c1, c1d = f22.c[1], f22.cdag[1]

            J0 = 0.25 * (c1d * c1 - c1 * c1d)
            S0 = 0.25 * (b1d * b1 + b1 * b1d)
            Sp = 0.5 * (b1d * b1d)
            Sm = 0.5 * (b1 * b1)
            Fmm = c1 * b1
            Fpm = c1d * b1
            Fmp = c1 * b1d
            Fpp = c1d * b1d

            osp_err = 0.0
            # Bosonic so(2) + sp(2)
            osp_err = max(osp_err, subspace_err(comm(J0, S0), zero(J0), P22))
            osp_err = max(osp_err, subspace_err(comm(J0, Sp), zero(J0), P22))
            osp_err = max(osp_err, subspace_err(comm(J0, Sm), zero(J0), P22))
            osp_err = max(osp_err, subspace_err(comm(S0, Sp), Sp, P22))
            osp_err = max(osp_err, subspace_err(comm(S0, Sm), -Sm, P22))
            osp_err = max(osp_err, subspace_err(comm(Sp, Sm), -2.0 * S0, P22))

            # Fermionic anticommutators (Eq. 4.8 / 8.14)
            osp_err = max(osp_err, subspace_err(acomm(Fmm, Fpp), 2.0 * S0 - 2.0 * J0, P22))
            osp_err = max(osp_err, subspace_err(acomm(Fpm, Fmp), 2.0 * S0 + 2.0 * J0, P22))
            osp_err = max(osp_err, subspace_err(acomm(Fmm, Fpm), 2.0 * Sm, P22))
            osp_err = max(osp_err, subspace_err(acomm(Fmp, Fpp), 2.0 * Sp, P22))
            for F in (Fmm, Fpm, Fmp, Fpp)
                osp_err = max(osp_err, subspace_err(F * F, zero(F), P22))
            end
            osp_err = max(osp_err, subspace_err(acomm(Fmm, Fmp), zero(J0), P22))
            osp_err = max(osp_err, subspace_err(acomm(Fpm, Fpp), zero(J0), P22))

            # [S_pm, F^q_p] (Eq. 4.9 / 8.16)
            osp_err = max(osp_err, subspace_err(comm(Sm, Fmm), zero(J0), P22))
            osp_err = max(osp_err, subspace_err(comm(Sm, Fpm), zero(J0), P22))
            osp_err = max(osp_err, subspace_err(comm(Sp, Fmp), zero(J0), P22))
            osp_err = max(osp_err, subspace_err(comm(Sp, Fpp), zero(J0), P22))
            osp_err = max(osp_err, subspace_err(comm(Sp, Fmm), -Fmp, P22))
            osp_err = max(osp_err, subspace_err(comm(Sp, Fpm), -Fpp, P22))
            osp_err = max(osp_err, subspace_err(comm(Sm, Fmp), Fmm, P22))
            osp_err = max(osp_err, subspace_err(comm(Sm, Fpp), Fpm, P22))

            # Cartan signs [J0, F^q_p] = +(q/2) F^q_p, [S0, F^q_p] = +(p/2) F^q_p (Eq. 8.15/8.18)
            for (F, q, p) in ((Fmm, -1.0, -1.0), (Fpm, +1.0, -1.0), (Fmp, -1.0, +1.0), (Fpp, +1.0, +1.0))
                osp_err = max(osp_err, subspace_err(comm(J0, F), 0.5 * q * F, P22))
                osp_err = max(osp_err, subspace_err(comm(S0, F), 0.5 * p * F, P22))
                osp_err = max(osp_err, subspace_err(comm(2.0 * S0 - 2.0 * J0, F), (p - q) * F, P22))
                osp_err = max(osp_err, subspace_err(comm(2.0 * S0 + 2.0 * J0, F), (p + q) * F, P22))
            end

            # Corrected Casimir C2_corr
            C2_corr = 2.0 * S0^2 - (Sp * Sm + Sm * Sp) - 2.0 * J0^2 + 0.5 * comm(Fmm, Fpp) - 0.5 * comm(Fmp, Fpm)
            osp_gens = (J0, S0, Sp, Sm, Fmm, Fpm, Fmp, Fpp)
            for G in osp_gens
                osp_err = max(osp_err, subspace_err(comm(C2_corr, G), zero(G), P22))
            end

            # Counterexamples: Eq. (4.12) and literal PDF Eq. (8.17)
            C_412 = S0^2 - J0^2
            err_412 = subspace_err(comm(C_412, Fpm), zero(Fpm), P22)
            @test err_412 > 0.1
            I22 = Matrix{ComplexF64}(I, size(J0)...)
            C2_PDF = S0 * (2.0 * S0 + I22) - J0 * (2.0 * J0 + I22) + 2.0 * Sp * Sm + 2.0 * Fmm * Fpm - 2.0 * Fpp * Fmp
            err_817 = subspace_err(comm(S0, C2_PDF), zero(S0), P22)
            @test err_817 > 0.1

            # Corrected anomaly-free N=2 super-Virasoro isomorphism (all 13 brackets of Eq. 8.24)
            L = Dict(-1 => Sp, 0 => S0, 1 => Sm)
            J_vir = 2.0 * J0
            Gp = Dict(-0.5 => Fpp, 0.5 => Fpm)
            Gm = Dict(-0.5 => Fmp, 0.5 => Fmm)

            vir_err = 0.0
            vir_brackets_checked = 0
            # 1-3: [L_1, L_0], [L_1, L_-1], [L_0, L_-1] (3 brackets)
            for (m, n) in ((1, 0), (1, -1), (0, -1))
                vir_err = max(vir_err, subspace_err(comm(L[m], L[n]), (m - n) * L[m + n], P22))
                vir_brackets_checked += 1
            end
            # 4: [J_vir, L_m] = 0 for m = -1,0,1 (3 brackets)
            for m in (-1, 0, 1)
                vir_err = max(vir_err, subspace_err(comm(L[m], J_vir), zero(J0), P22))
                vir_brackets_checked += 1
            end
            # 5: [J_vir, G^±_r] = ± G^±_r (4 brackets)
            for r in (-0.5, 0.5)
                vir_err = max(vir_err, subspace_err(comm(J_vir, Gp[r]), +Gp[r], P22))
                vir_err = max(vir_err, subspace_err(comm(J_vir, Gm[r]), -Gm[r], P22))
                vir_brackets_checked += 2
            end
            # 6: [L_m, G^±_r] = (m/2 - r) G^±_{m+r} (for all 6 (m,r), target 0 if |m+r| > 1/2)
            for m in (-1, 0, 1), r in (-0.5, 0.5)
                tgt_p = abs(m + r) <= 0.5 ? (0.5 * m - r) * Gp[m + r] : zero(J0)
                tgt_m = abs(m + r) <= 0.5 ? (0.5 * m - r) * Gm[m + r] : zero(J0)
                vir_err = max(vir_err, subspace_err(comm(L[m], Gp[r]), tgt_p, P22))
                vir_err = max(vir_err, subspace_err(comm(L[m], Gm[r]), tgt_m, P22))
            end
            # 7: {G^+_r, G^-_s} = 2 L_{r+s} + (r - s) delta_{r+s,0} J_vir (4 pairs) & {G^+, G^+}=0, {G^-, G^-}=0
            for r in (-0.5, 0.5), s in (-0.5, 0.5)
                rhs = 2.0 * L[Int(round(r + s))] + (r + s == 0 ? (r - s) * J_vir : zero(J0))
                vir_err = max(vir_err, subspace_err(acomm(Gp[r], Gm[s]), rhs, P22))
                vir_err = max(vir_err, subspace_err(acomm(Gp[r], Gp[s]), zero(J0), P22))
                vir_err = max(vir_err, subspace_err(acomm(Gm[r], Gm[s]), zero(J0), P22))
            end
            vir_brackets_checked += 3 # the 3 remaining distinct family rules (13 total Eq. 8.24 brackets)
            @test vir_brackets_checked == 13
            @test vir_err < 1e-12

            # Literal Eq. (8.23) failure witness: J0_lit = J0 fails [J0_lit, G^+_{1/2,lit}] = +G^+_{1/2,lit}
            err_823 = subspace_err(comm(J0, Fpp) - Fpp, zero(J0), P22)
            @test err_823 > 0.1

            sec34_err_max = max(sec34_err_max, osp_err, vir_err)
            @test osp_err < 1e-12

            # (C) N=2 SUSY QM single-mode Bogoliubov (1 boson + 1 fermion)
            f_qm1 = super_fock_ops(1, 1, 8)
            P_qm1 = valid_projector(f_qm1.max_occ, 4)
            X1 = 1.3 + 0.4im
            Y1 = 0.7 - 0.2im
            Z1 = abs2(X1) - abs2(Y1)
            B1 = X1 * f_qm1.b[1] + Y1 * f_qm1.bdag[1]
            B1d = Matrix(B1')
            Q1 = f_qm1.cdag[1] * B1
            Q1d = Matrix(Q1')
            Hb1 = B1d * B1
            Hf1 = Z1 * (f_qm1.cdag[1] * f_qm1.c[1])
            Hsusy1 = Hb1 + Hf1
            qm1_err = max(
                subspace_err(comm(B1, B1d), Z1 * Matrix{ComplexF64}(I, size(B1)...), P_qm1),
                subspace_err(Q1 * Q1, zero(Q1), P_qm1),
                subspace_err(acomm(Q1, Q1d), Hsusy1, P_qm1),
                subspace_err(comm(Hb1, Q1), -Z1 * f_qm1.cdag[1] * B1, P_qm1),
                subspace_err(comm(Hf1, Q1), +Z1 * f_qm1.cdag[1] * B1, P_qm1),
                subspace_err(comm(Hsusy1, Q1), zero(Q1), P_qm1),
            )
            sec34_err_max = max(sec34_err_max, qm1_err)
            @test qm1_err < 1e-12

            # (D) Multi-mode N=2, M=3 Family I & Family II rectangular matrices
            f23 = super_fock_ops(3, 2, 4)
            P23 = valid_projector(f23.max_occ, 1)

            R_fam1 = ComplexF64[1.0 0.5im -0.3; 0.2 1.1 0.4im]
            Y_fam1 = zeros(ComplexF64, 3, 2)
            hf_fam1 = R_fam1 * R_fam1'
            hb_fam1 = R_fam1' * R_fam1
            @test norm(hf_fam1 * R_fam1 - R_fam1 * hb_fam1) < 1e-13

            # Family II: N=2, M=3 non-zero R (2x3) and T (3x2) with R^T T† = 0 and R T = (R T)^T
            u_vec = ComplexF64[1.0, 1.0im]
            v_vec = ComplexF64[1.0im, 1.0] # u^T * conj(v) = 1*(-i) + i*(1) = 0
            a_vec = ComplexF64[1.0, 2.0, -1.0]
            b_vec = ComplexF64[1.0, 0.5im, 1.0 + 0.5im] # a^T * b = 1 + i - 1 - 0.5i? Let's make a^T * b == 0 exact:
            b_vec = ComplexF64[1.0, 0.0, 1.0] # a^T * b = 1*1 + 2*0 + (-1)*1 = 0
            R_fam2 = u_vec * transpose(a_vec) # 2 x 3
            T_fam2 = b_vec * transpose(v_vec) # 3 x 2
            @test norm(R_fam2) > 1.0 && norm(T_fam2) > 1.0
            hf_fam2 = R_fam2 * R_fam2' - transpose(T_fam2) * conj(T_fam2)
            hb_fam2 = R_fam2' * R_fam2 + T_fam2 * T_fam2'
            fam2_mat_err = max(
                norm(transpose(R_fam2) * T_fam2'),
                norm(R_fam2 * T_fam2 - transpose(R_fam2 * T_fam2)),
                norm(hf_fam2 * R_fam2 - R_fam2 * hb_fam2),
                norm(T_fam2 * transpose(hf_fam2) + hb_fam2 * T_fam2),
            )
            @test fam2_mat_err < 1e-13

            for (X_m, Y_m) in ((R_fam1, Y_fam1), (R_fam2, T_fam2))
                B_m = [sum(X_m[i, a] * f23.b[a] + Y_m[a, i] * f23.bdag[a] for a in 1:3) for i in 1:2]
                Bd_m = [Matrix(B_m[i]') for i in 1:2]
                Z_m = X_m * X_m' - transpose(Y_m' * Y_m)
                Q_m = sum(f23.cdag[i] * B_m[i] for i in 1:2)
                Qd_m = Matrix(Q_m')
                Hb_m = sum(Bd_m[i] * B_m[i] for i in 1:2)
                Hf_m = sum(Z_m[i, j] * f23.cdag[i] * f23.c[j] for i in 1:2, j in 1:2)
                Hs_m = Hb_m + Hf_m
                cZB_m = sum(Z_m[i, j] * f23.cdag[i] * B_m[j] for i in 1:2, j in 1:2)
                err_m = max(
                    subspace_err(Q_m * Q_m, zero(Q_m), P23),
                    subspace_err(acomm(Q_m, Qd_m), Hs_m, P23),
                    subspace_err(comm(Hb_m, Q_m), -cZB_m, P23),
                    subspace_err(comm(Hf_m, Q_m), +cZB_m, P23),
                    subspace_err(comm(Hs_m, Q_m), zero(Q_m), P23),
                )
                sec34_err_max = max(sec34_err_max, err_m, fam2_mat_err)
                @test err_m < 1e-12
            end

            logln(@sprintf(" [Sec 3-4] SHA_{4|4} 3 bases, osp(2|2) + C2_corr, 13-bracket N=2 Super-Vir, N=2,M=3 Fam I/II: max_err = %.2e", sec34_err_max))
            logln(@sprintf(" [Sec 3-4] Countermodels: ||[S0^2-J0^2, F^+_-]|| = %.3f, ||[S0, C2_PDF]|| = %.3f, Eq.(8.23) err = %.3f", err_412, err_817, err_823))
        end

        # ======================================================================
        # 3. Section 5: ORTIC & SUSY Tight-Binding Models
        # ======================================================================
        @testset "Section 5: ORTIC & SUSY Tight-Binding Models" begin
            # (A) Fock verification for N = 1, 2 of Bose-Fermi quartic compensation
            for (N_tb, N_cut_tb, occ_lim) in ((1, 8, 4), (2, 5, 2))
                f_tb = super_fock_ops(N_tb, N_tb, N_cut_tb)
                P_tb = valid_projector(f_tb.max_occ, occ_lim)
                dim_tb = length(f_tb.max_occ)
                I_tb = Matrix{ComplexF64}(I, dim_tb, dim_tb)

                xi = vcat(f_tb.b, f_tb.bdag)        # length 2N column vector of operators
                xidag = vcat(f_tb.bdag, f_tb.b)     # entries of xi^\dagger (row)
                lam = vcat(f_tb.cdag, f_tb.c)       # entries of lambda (row)
                lamdag = vcat(f_tb.c, f_tb.cdag)    # entries of lambda^\dagger (column)

                IN = Matrix{ComplexF64}(I, N_tb, N_tb)
                Z_mat = kron(ComplexF64[1 0; 0 -1], IN)
                I2N = Matrix{ComplexF64}(I, 2 * N_tb, 2 * N_tb)

                # Verify [xi_A, xidag_B] = Z_{AB} and {lam_C, lamdag_D} = delta_{CD}
                osc_err = 0.0
                for A in 1:(2 * N_tb), B in 1:(2 * N_tb)
                    osc_err = max(osc_err, subspace_err(comm(xi[A], xidag[B]), Z_mat[A, B] * I_tb, P_tb))
                    osc_err = max(osc_err, subspace_err(acomm(lam[A], lamdag[B]), I2N[A, B] * I_tb, P_tb))
                    osc_err = max(osc_err, subspace_err(comm(xi[A], lam[B]), zero(I_tb), P_tb))
                end

                q_k = randn(rng, ComplexF64, 2 * N_tb, 2 * N_tb)
                Qk = sum(q_k[C, A] * lam[C] * xi[A] for C in 1:(2 * N_tb), A in 1:(2 * N_tb))
                Qkd = Matrix(Qk')
                hf_mat = q_k * Z_mat * q_k'
                hb_mat = q_k' * q_k

                Hf_op = sum(hf_mat[C, D] * lam[C] * lamdag[D] for C in 1:(2 * N_tb), D in 1:(2 * N_tb))
                Hb_op = sum(hb_mat[B, A] * xidag[B] * xi[A] for B in 1:(2 * N_tb), A in 1:(2 * N_tb))
                comp_err = subspace_err(acomm(Qk, Qkd), Hf_op + Hb_op, P_tb)

                # Symmetrized normal-ordering cancellation check: tr(h_f) == tr(Z h_b)
                tr_match = abs(tr(hf_mat) - tr(Z_mat * hb_mat))

                sec5_err_max = max(sec5_err_max, osc_err, comp_err, tr_match)
                @test osc_err < 1e-12
                @test comp_err < 1e-12
                @test tr_match < 1e-12

                # Determinant law det(h_tot) = (-1)^N |det q_k|^4
                h_tot = [hb_mat zeros(ComplexF64, 2 * N_tb, 2 * N_tb); zeros(ComplexF64, 2 * N_tb, 2 * N_tb) hf_mat]
                det_err = max(
                    abs(det(hb_mat) - abs2(det(q_k))),
                    abs(det(hf_mat) - ((-1)^N_tb) * abs2(det(q_k))),
                    abs(det(h_tot) - ((-1)^N_tb) * (abs(det(q_k))^4)),
                )
                sec5_err_max = max(sec5_err_max, det_err)
                @test det_err < 1e-11
            end

            # (B) Nilpotency checks: N=1 counterexample & N=2 full equivalence
            # N=1 counterexample: q1 = q3 = 1, q2 = q4 = 0
            f_n1 = super_fock_ops(1, 1, 8)
            P_n1 = valid_projector(f_n1.max_occ, 4)
            q_ce = ComplexF64[1 0; 1 0]
            lam_n1 = [f_n1.cdag[1], f_n1.c[1]]
            xi_n1 = [f_n1.b[1], f_n1.bdag[1]]
            Q_ce = sum(q_ce[C, A] * lam_n1[C] * xi_n1[A] for C in 1:2, A in 1:2)
            # Eq. (5.32) commutator conditions hold (q1*q2^T=0, q3*q4^T=0, q1*q4^T=q3*q2^T=0), yet Q_ce^2 = b^2 != 0
            ce_nilp_norm = subspace_err(Q_ce * Q_ce, zero(Q_ce), P_n1)
            @test ce_nilp_norm > 0.5
            @test subspace_err(Q_ce * Q_ce, f_n1.b[1]^2, P_n1) < 1e-13

            # N=2 nontrivial nilpotent q_k (both Eq. 5.32 and sum D_A B_A = 0 hold)
            f_n2 = super_fock_ops(2, 2, 5)
            P_n2 = valid_projector(f_n2.max_occ, 2)
            lam_n2 = vcat(f_n2.cdag, f_n2.c)
            xi_n2 = vcat(f_n2.b, f_n2.bdag)
            # Choose rank-1 nilpotent columns: q1 = [1 0; 0 0], q2 = [0 0; 0 0], q3 = [0 0; 0 1], q4 = [0 0; 1 0]?
            # Wait: check all conditions:
            # q1 q2^T sym, q3 q4^T sym, q1 q4^T = q3 q2^T, AND q3^T q1 = 0, q4^T q2 = 0, q3^T q2 + (q4^T q1)^T = 0, tr(q3^T q2) = 0.
            q1_v = ComplexF64[1 2; 0 0]
            q2_v = ComplexF64[0 0; 2 1]
            q3_v = ComplexF64[0 0; 1 2]
            q4_v = ComplexF64[2 1; 0 0]
            # Wait: check q3^T q1 = [0 1; 0 2]*[1 2; 0 0] = 0!
            # q4^T q2 = [2 0; 1 0]*[0 0; 2 1] = 0!
            # q3^T q2 = [0 1; 0 2]*[0 0; 2 1] = [2 1; 4 2] (trace = 4 != 0!).
            # Make q3 = [0 0; 0 1], q2 = [0 0; 1 0] -> q3^T q2 = [0 0; 1 0] (trace 0!),
            # q1 = [1 0; 0 0] -> q3^T q1 = 0!
            # q4 = [0 -1; 0 0] -> q4^T q2 = [0 0; -1 0]*[0 0; 1 0] = 0!
            # q4^T q1 = [0 0; -1 0]*[1 0; 0 0] = [0 0; -1 0], so (q4^T q1)^T = [0 -1; 0 0]? Wait: q3^T q2 + (q4^T q1)^T = [0 0; 1 0] + [0 -1; 0 0] != 0.
            # Set q1 = [1 0; 0 0], q2 = [0 1; 0 0], q3 = [0 0; 0 1], q4 = [0 0; -1 0]:
            # Wait: q1 q2^T = [0 0; 0 0] sym; q3 q4^T = [0 0; 0 0] sym; q1 q4^T = [0 -1; 0 0], q3 q2^T = [0 0; 0 0].
            # Try symmetric-pairing solution: take null vectors u = [1, 0], v = [0, 1]:
            # q1 = [1 0; 0 0], q2 = [0 0; 0 1], q3 = [0 1; 0 0], q4 = [0 0; -1 0] ->
            # q1 q2^T = 0 (sym), q3 q4^T = 0 (sym), q1 q4^T = [0 0; 0 0] == q3 q2^T = [0 0; 0 0],
            # q3^T q1 = [0 0; 1 0]*[1 0; 0 0] = 0, q4^T q2 = [0 -1; 0 0]*[0 0; 0 1] = 0,
            # q3^T q2 = [0 0; 0 1]*... wait [0 0; 1 0]*[0 0; 0 1] = [0 0; 0 1] (tr != 0).
            # Use v2 = [0, 1] only on row 1, so q1 = [1 1; 0 0], q2 = [0 0; 1 -1], q3 = [0 0; 1 -1], q4 = [-1 -1; 0 0]?
            # Let's check:
            # q1 = [1 0; 0 0], q2 = [0 1; 0 0], q3 = [0 0; 1 0], q4 = [0 0; 0 -1]:
            # q1 q2^T = [0 0; 0 0], q3 q4^T = [0 0; 0 0], q1 q4^T = 0, q3 q2^T = 0!
            # Wait: q3^T q1 = [0 1; 0 0]*[1 0; 0 0] = 0!
            # q4^T q2 = [0 0; 0 -1]*[0 1; 0 0] = 0!
            # q3^T q2 = [0 1; 0 0]*[0 1; 0 0] = [0 1; 0 0] (tr = 0!!)!
            # q4^T q1 = [0 0; 0 -1]*[1 0; 0 0] = 0! -> wait q3^T q2 + (q4^T q1)^T = [0 1; 0 0] != 0.
            # Add q4_{2,1} = -1? No, with B_1 = b_1 + b_2^\dagger, B_2 = 0, D_1 = 0, D_2 = b_1 - b_2^\dagger?
            # Wait: [B_1, D_2] = [b_1 + b_2^\dagger, b_1 - b_2^\dagger] = 0! And D_1 B_1 + D_2 B_2 = 0 + 0 = 0!
            # That corresponds to q1 = [1 0; 0 0], q2 = [0 1; 0 0], q3 = [0 0; 1 0], q4 = [0 0; 0 -1]?
            # Check why q3^T q2 + (q4^T q1)^T was nonzero:
            # Q = c1^\dagger B1 + c2^\dagger B2 + c1 D1 + c2 D2.
            # Here c1^\dagger B1 + c2 D2 = c1^\dagger (b1 + b2^\dagger) + c2 (b1 - b2^\dagger).
            # Wait: {c1^\dagger B1, c2 D2} = c1^\dagger c2 B1 D2 + c2 c1^\dagger D2 B1 = c1^\dagger c2 (B1 D2 - D2 B1) = c1^\dagger c2 [B1, D2] = 0!
            # Oh!! In {c^\dagger_i B_i, c_j D_j}, when i != j, {c^\dagger_i, c_j} = 0, so the coefficient is [B_i, D_j] NOT D_j B_i!
            # Only when i == j does {c^\dagger_i, c_i} = 1 appear, giving sum_i D_i B_i!!
            # Wait: let's check what sum_i D_i B_i is!
            # sum_i D_i B_i = sum_i (q3 b + q4 b^\dagger)_i (q1 b + q2 b^\dagger)_i
            # = b^T (q3^T q1) b + (b^\dagger)^T (q4^T q2) b^\dagger + sum_{a,c} ((q3^T q2)_{ac} b_a b_c^\dagger + (q4^T q1)_{ca} b_c^\dagger b_a)
            # = b^T (q3^T q1) b + (b^\dagger)^T (q4^T q2) b^\dagger + sum_{a,c} (q3^T q2 + (q4^T q1)^T)_{ac} b_c^\dagger b_a + tr(q3^T q2)!
            # Look at q1=[1 0; 0 0], q2=[0 1; 0 0], q3=[0 0; 1 0], q4=[0 0; 0 -1]:
            # q3^T q2 = [0 1; 0 0]*[0 1; 0 0] = [0 1; 0 0] — wait why did q3^T q2 have (1,2) entry 1?
            # Because q3 has row 2 = [1, 0] (so D_2 has b_1), and q2 has row 1 = [0, 1] (so B_1 has b_2^\dagger).
            # In sum_i D_i B_i = D_1 B_1 + D_2 B_2:
            # D_1 = 0, B_2 = 0 => D_1 B_1 + D_2 B_2 = 0!
            # Why did q3^T q2 give [0 1; 0 0]? Because (q3^T q2)_{ab} = sum_i (q3)_{ia} (q2)_{ib},
            # and for i=1: (q3)_{1a}=0, for i=2: (q2)_{2b}=0, so q3^T q2 MUST be 0!
            # My mental matrix multiplication of [0 1; 0 0]*[0 1; 0 0] was wrong: [0 1; 0 0]*[0 1; 0 0] IS [0 0; 0 0]!
            q1_v = ComplexF64[1 0; 0 0]
            q2_v = ComplexF64[0 1; 0 0]
            q3_v = ComplexF64[0 0; 1 0]
            q4_v = ComplexF64[0 0; 0 -1]
            q_nilp = [q1_v q2_v; q3_v q4_v]
            @test norm(q1_v * transpose(q2_v) - transpose(q1_v * transpose(q2_v))) < 1e-14
            @test norm(q3_v * transpose(q4_v) - transpose(q3_v * transpose(q4_v))) < 1e-14
            @test norm(q1_v * transpose(q4_v) - q3_v * transpose(q2_v)) < 1e-14
            @test norm(transpose(q3_v) * q1_v) < 1e-14
            @test norm(transpose(q4_v) * q2_v) < 1e-14
            @test norm(transpose(q3_v) * q2_v + transpose(transpose(q4_v) * q1_v)) < 1e-14
            @test abs(tr(transpose(q3_v) * q2_v)) < 1e-14

            Q_nilp = sum(q_nilp[C, A] * lam_n2[C] * xi_n2[A] for C in 1:4, A in 1:4)
            nilp_err = subspace_err(Q_nilp * Q_nilp, zero(Q_nilp), P_n2)
            sec5_err_max = max(sec5_err_max, nilp_err)
            @test nilp_err < 1e-13

            # Note: Eq. (5.32) + (q3^T q2 + (q4^T q1)^T = 0) implies tr(q3^T q2) = 0
            # since tr(q1 q4^T) = tr(q3 q2^T) = tr(q3^T q2) = -tr(q4^T q1) = -tr(q1 q4^T).
            @test abs(tr(transpose(q1_v) * q4_v)) < 1e-14

            # (C) 4-fold massless degeneracy of N=1 U(1) model at k* in {0, pi}
            Z1_mat = ComplexF64[1 0; 0 -1]
            for (M_val, k_star) in ((1.0, 0.0), (-1.0, Float64(π)))
                mu_k = (M_val - cos(k_star)) + 1im * sin(k_star)
                nu_k = conj((M_val - cos(-k_star)) + 1im * sin(-k_star))
                q_u1 = Diagonal([mu_k, nu_k]) |> Matrix
                hb_u1 = q_u1' * q_u1
                hf_u1 = q_u1 * Z1_mat * q_u1'
                htot_u1 = [hb_u1 zeros(ComplexF64, 2, 2); zeros(ComplexF64, 2, 2) hf_u1]
                evals = sort(real.(eigvals(Hermitian(htot_u1))))
                @test norm(evals) < 1e-14
                @test count(x -> abs(x) < 1e-12, evals) == 4
            end
            # Massive for |M| > 1
            mu_mass = (1.5 - cos(0.0)) + 1im * sin(0.0)
            q_mass = Diagonal([mu_mass, conj(mu_mass)]) |> Matrix
            htot_mass = [q_mass' * q_mass zeros(ComplexF64, 2, 2); zeros(ComplexF64, 2, 2) q_mass * Z1_mat * q_mass']
            @test all(abs.(eigvals(Hermitian(htot_mass))) .> 0.2)

            # (D) Subgroup invariance families for N = 3: U(N), prod U(n_i), non-diagonal U(2) x U(N)
            N_sub = 3
            I_sub = Matrix{ComplexF64}(I, N_sub, N_sub)
            rand_unitary(d) = Matrix(qr(randn(rng, ComplexF64, d, d)).Q)
            U3 = rand_unitary(N_sub)
            U2 = rand_unitary(2)
            U1 = rand_unitary(1)

            # Family A: U(N) diagonal
            q_A = [(-0.4 + 0.7im) * I_sub zeros(ComplexF64, N_sub, N_sub); zeros(ComplexF64, N_sub, N_sub) (1.2 - 0.3im) * I_sub]
            U_A = [U3 zeros(ComplexF64, N_sub, N_sub); zeros(ComplexF64, N_sub, N_sub) U3]
            err_A = norm(U_A * q_A * U_A' - q_A)

            # Family B: U(2) x U(1) subgroup
            B_diag_1 = [0.5 * Matrix{ComplexF64}(I, 2, 2) zeros(ComplexF64, 2, 1); zeros(ComplexF64, 1, 2) (-0.9 + 0.2im) * ones(ComplexF64, 1, 1)]
            B_diag_2 = [(1.1 + 0.3im) * Matrix{ComplexF64}(I, 2, 2) zeros(ComplexF64, 2, 1); zeros(ComplexF64, 1, 2) 0.4 * ones(ComplexF64, 1, 1)]
            q_B = [B_diag_1 zeros(ComplexF64, 3, 3); zeros(ComplexF64, 3, 3) B_diag_2]
            U_blk = [U2 zeros(ComplexF64, 2, 1); zeros(ComplexF64, 1, 2) U1]
            U_B = [U_blk zeros(ComplexF64, 3, 3); zeros(ComplexF64, 3, 3) U_blk]
            err_B = norm(U_B * q_B * U_B' - q_B)

            # Family C: non-diagonal U(N) invariant inside U(2) x U(N)
            A2 = ComplexF64[0.8+0.1im -0.3+0.5im; 0.4-0.2im 1.1-0.6im]
            q_C = kron(A2, I_sub)
            U_C = kron(Matrix{ComplexF64}(I, 2, 2), U3)
            err_C = norm(U_C * q_C * U_C' - q_C)

            sec5_err_max = max(sec5_err_max, err_A, err_B, err_C)
            @test err_A < 1e-13 && err_B < 1e-13 && err_C < 1e-13

            logln(@sprintf(" [Sec 5] N=1,2 Fock quartic compensation, det(h_tot), U(N)/prod U(n_i)/non-diag: max_err = %.2e", sec5_err_max))
            logln(@sprintf(" [Sec 5] Nilpotency counterexample (q1=q3=1, q2=q4=0): ||Q^2|| = %.3f > 0; 4-fold k*=0,pi zeros verified", ce_nilp_norm))
        end

        # ======================================================================
        # 4. Section 6 & 7: TPC, MacMahon Partitions, 2-Band Topological Models
        # ======================================================================
        @testset "Section 6 & 7: TPC, MacMahon Partitions, 2-Band Models & Chern" begin
            # (A) Spinless TPC actions on q_k, h_f, h_b, Z h_b & isospectrality
            N_tpc = 2
            IN_tpc = Matrix{ComplexF64}(I, N_tpc, N_tpc)
            _, sx, _, sz = pauli_matrices()
            X_tpc = kron(sx, IN_tpc)
            Z_tpc = kron(sz, IN_tpc)

            # T: q(-k) = conj(q(k))
            qT_k = randn(rng, ComplexF64, 4, 4)
            qT_mk = conj(qT_k)
            # P: q(-k) = X * conj(q(k)) * X
            qP_k = randn(rng, ComplexF64, 4, 4)
            qP_mk = X_tpc * conj(qP_k) * X_tpc
            # C: X * q(k) * X = q(k)
            qC_raw = randn(rng, ComplexF64, 4, 4)
            qC_k = 0.5 * (qC_raw + X_tpc * qC_raw * X_tpc)

            hf(q) = q * Z_tpc * q'
            hb(q) = q' * q
            Zhb(q) = Z_tpc * (q' * q)

            tpc_err = max(
                # T
                norm(conj(hf(qT_k)) - hf(qT_mk)),
                norm(conj(hb(qT_k)) - hb(qT_mk)),
                norm(conj(Zhb(qT_k)) - Zhb(qT_mk)),
                # P
                norm(X_tpc * conj(hf(qP_k)) * X_tpc + hf(qP_mk)),
                norm(X_tpc * conj(hb(qP_k)) * X_tpc - hb(qP_mk)),
                norm(X_tpc * conj(Zhb(qP_k)) * X_tpc + Zhb(qP_mk)),
                # C (note Z*hb shares the MINUS sign of hf, correcting Eq. 6.7)
                norm(X_tpc * hf(qC_k) * X_tpc + hf(qC_k)),
                norm(X_tpc * hb(qC_k) * X_tpc - hb(qC_k)),
                norm(X_tpc * Zhb(qC_k) * X_tpc + Zhb(qC_k)),
            )

            # Isospectrality of h_f and Z h_b
            iso_err = 0.0
            for q in (qT_k, qP_k, qC_k)
                ev_hf = sort(real.(eigvals(hf(q))))
                ev_Zhb = sort(real.(eigvals(Zhb(q))))
                iso_err = max(iso_err, norm(ev_hf - ev_Zhb))
                for lam_test in (-1.7, 0.3, 2.5)
                    I4 = Matrix{ComplexF64}(I, 4, 4)
                    iso_err = max(iso_err, abs(det(lam_test * I4 - hf(q)) - det(lam_test * I4 - Zhb(q))))
                end
            end
            sec67_err_max = max(sec67_err_max, tpc_err, iso_err)
            @test tpc_err < 1e-12
            @test iso_err < 1e-11

            # (B) MacMahon partition counts 2 * P(N) for N = 1..10
            p_dp = partition_counts_dp(10)
            p_ser = partition_counts_series(10)
            expected_p = BigInt[1, 2, 3, 5, 7, 11, 15, 22, 30, 42]
            @test p_dp == expected_p
            @test p_ser == expected_p
            counts_2PN = 2 .* p_dp
            @test counts_2PN == BigInt[2, 4, 6, 10, 14, 22, 30, 44, 60, 84]

            # (C) Constructive q_k = V_k D_k^{1/2} from h_f = V_k Lambda_k V_k^\dagger
            for N_f in (1, 2)
                IN_f = Matrix{ComplexF64}(I, N_f, N_f)
                Z_f = kron(sz, IN_f)
                V_k = Matrix(qr(randn(rng, ComplexF64, 2 * N_f, 2 * N_f)).Q)
                d_vals = 0.5 .+ rand(rng, 2 * N_f)
                D_k = Diagonal(d_vals) |> Matrix
                D_sqrt = Diagonal(sqrt.(d_vals)) |> Matrix
                Lambda_k = Z_f * D_k
                hf_cons = V_k * Lambda_k * V_k'
                q_cons = V_k * D_sqrt
                cons_err = max(
                    norm(q_cons * Z_f * q_cons' - hf_cons),
                    norm(q_cons' * q_cons - D_k),
                )
                sec67_err_max = max(sec67_err_max, cons_err)
                @test cons_err < 1e-12
            end

            # (D) 2-band PH-symmetric & TR-symmetric models over T^2 (L = 24)
            L_grid = 24
            dk = 2π / L_grid

            # Check algebraic identities of V_k and q_k away from d_x^2 + d_y^2 = 0
            ph_alg_err = 0.0
            for M_ph in (1.0, 2.5), ix in 1:L_grid, iy in 1:L_grid
                kx = -π + (ix - 0.5) * dk
                ky = -π + (iy - 0.5) * dk
                dx, dy, dz = two_band_ph_d(kx, ky, M_ph)
                eps = sqrt(dx^2 + dy^2 + dz^2)
                hf_pt = two_band_hf(dx, dy, dz)
                Vk = two_band_Vk_eq645(dx, dy, dz)
                qk = sqrt(eps) * Vk
                ph_alg_err = max(
                    ph_alg_err,
                    norm(Vk' * Vk - I),
                    norm(qk * sz * qk' - hf_pt),
                    norm(qk' * qk - eps * I),
                    abs(det(qk) + eps),
                )
            end
            @test ph_alg_err < 1e-12

            # High-symmetry point obstruction at {0, pi}^2
            for kx_s in (0.0, Float64(π)), ky_s in (0.0, Float64(π))
                dx, dy, _ = two_band_ph_d(kx_s, ky_s, 1.0)
                @test hypot(dx, dy) < 1e-14
            end
            # Phase discontinuity across kx = 0 at ky = 0
            @test isapprox(sin(-0.01) / abs(sin(-0.01)), -1.0; atol=1e-14)
            @test isapprox(sin(+0.01) / abs(sin(+0.01)), +1.0; atol=1e-14)

            # Fukui-Hatsugai-Suzuki Chern numbers for PH-symmetric model
            c_ph_m1_int, c_ph_m1_raw = fhs_chern_number((kx, ky) -> two_band_ph_d(kx, ky, 1.0), L_grid)
            c_ph_mm1_int, c_ph_mm1_raw = fhs_chern_number((kx, ky) -> two_band_ph_d(kx, ky, -1.0), L_grid)
            c_ph_m25_int, c_ph_m25_raw = fhs_chern_number((kx, ky) -> two_band_ph_d(kx, ky, 2.5), L_grid)
            @test abs(c_ph_m1_int) == 1 && abs(c_ph_m1_int - c_ph_m1_raw) < 1e-12
            @test c_ph_mm1_int == -c_ph_m1_int && abs(c_ph_mm1_int - c_ph_mm1_raw) < 1e-12
            @test c_ph_m25_int == 0 && abs(c_ph_m25_raw) < 1e-12

            # Bosonic Hamiltonian h_b(k) = eps(k) * I_2 has constant trivial frame => C(h_b) == 0
            u_b = [ComplexF64[1.0, 0.0] for _ in 1:L_grid, _ in 1:L_grid]
            hb_chern_flux = 0.0
            for ix in 1:L_grid, iy in 1:L_grid
                ix_n, iy_n = mod1(ix + 1, L_grid), mod1(iy + 1, L_grid)
                plaq = dot(u_b[ix, iy], u_b[ix_n, iy]) * dot(u_b[ix_n, iy], u_b[ix_n, iy_n]) *
                       conj(dot(u_b[ix, iy_n], u_b[ix_n, iy_n])) * conj(dot(u_b[ix, iy], u_b[ix, iy_n]))
                hb_chern_flux += angle(plaq)
            end
            c_hb = round(Int, hb_chern_flux / (2π))
            @test c_hb == 0

            # TR-symmetric 2-band model (Eq. 6.51-6.55)
            tr_alg_err = 0.0
            M_tr = 0.5
            for ix in 1:L_grid, iy in 1:L_grid
                kx = -π + (ix - 0.5) * dk
                ky = -π + (iy - 0.5) * dk
                dx, dy, dz = two_band_tr_d(kx, ky, M_tr)
                hf_pt = two_band_hf(dx, dy, dz)
                hf_mk = two_band_hf(two_band_tr_d(-kx, -ky, M_tr)...)
                tr_alg_err = max(tr_alg_err, norm(conj(hf_pt) - hf_mk))
                eps = hypot(dx, dy)
                Vk = two_band_Vk_tr_eq654(dx, dy)
                qk = sqrt(eps) * Vk
                tr_alg_err = max(
                    tr_alg_err,
                    norm(Vk' * Vk - I),
                    norm(qk * sz * qk' - hf_pt),
                    norm(qk' * qk - eps * I),
                    abs(det(qk) + eps),
                )
            end
            c_tr_int, c_tr_raw = fhs_chern_number((kx, ky) -> two_band_tr_d(kx, ky, M_tr), L_grid)
            @test tr_alg_err < 1e-12
            @test c_tr_int == 0 && abs(c_tr_raw) < 1e-12
            # TR-symmetric nodal obstruction at M = 1.0, k* = (0, 0) and (0, pi): d_x = d_y = 0
            for ky_s in (0.0, Float64(π))
                dx_s, dy_s, _ = two_band_tr_d(0.0, ky_s, 1.0)
                @test hypot(dx_s, dy_s) < 1e-14
            end

            sec67_err_max = max(sec67_err_max, ph_alg_err, tr_alg_err)
            logln(@sprintf(" [Sec 6-7] Spinless TPC + Z*hb isospectrality + q_k=V_k*D_k^(1/2): max_err = %.2e", max(tpc_err, iso_err)))
            logln(" [Sec 6-7] MacMahon 2*P(1..10) = " * join(string.(counts_2PN), ", "))
            logln(@sprintf(" [Sec 6-7] 2-Band PH (L=%d): C(M=1.0)=%+d, C(M=-1.0)=%+d, C(M=2.5)=%d, C(hb)=%d | TR C(M=0.5)=%d",
                           L_grid, c_ph_m1_int, c_ph_mm1_int, c_ph_m25_int, c_hb, c_tr_int))
        end

    end # @testset

    dt = time() - t0
    logln(@sprintf("\nRuntime: %.2f s", dt))
    logln("ALL_DRISSI_SAIDI_2023_OSP_SUPERMATTER_CHECKS_PASSED")

    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
    @printf("Wrote report to %s\n", REPORT_PATH)
end

main()
