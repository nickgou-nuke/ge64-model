#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
Root-Weight Lattice Hamiltonians on sl(3) (Euclidean, Z_3 Honeycomb) & sl(2|1) (Indefinite)
with Weyl-Reflection Gram Invariance (s^T K s = K), BCH-Free Cayley-IMSRG, and
Finite-Δt Gonzales Discrete-Gradient Metriplectic Evolution.
Companion to Lean 4: InfoGeometry.Algebraic.SaidiSuperNarainOddReflectionBridge
=#

using LinearAlgebra
using Printf
using Random

# ==============================================================================
# 1. Root-Lattice Gram Matrices & Exact Weyl-Reflection Invariance (s^T K s = K)
# ==============================================================================

function weyl_reflection_matrix(K::Matrix{Float64}, alpha::Vector{Float64})
    q = dot(alpha, K * alpha)
    @assert abs(q) > 1e-12 "Root must be non-isotropic (⟨α, K α⟩ ≠ 0) for Weyl reflection"
    c = 2.0 / q
    n = length(alpha)
    return Matrix{Float64}(I, n, n) - c .* (alpha * (K * alpha)')
end

function verify_root_lattice_weyl_and_odd_reflections()
    println("[1] Root-Lattice Gram Matrices & Weyl-Reflection Invariance (s^T K s = K):")
    K_sl3 = [2.0 -1.0; -1.0 2.0]
    for idx in 1:2
        e = zeros(2); e[idx] = 1.0
        S = weyl_reflection_matrix(K_sl3, e)
        err = norm(S' * K_sl3 * S - K_sl3)
        inv_err = norm(S * S - I)
        @printf("  sl(3) simple root α_%d: ||s^T K s - K||=%.2e | ||s^2 - I||=%.2e\n", idx, err, inv_err)
        @assert err < 1e-14 && inv_err < 1e-14
    end

    # sl(2|1) odd-reflection realization C1 = [2 -1; -1 0] (one even root, one isotropic odd root)
    K_sl21_C1 = [2.0 -1.0; -1.0 0.0]
    e1 = [1.0, 0.0]
    e2 = [0.0, 1.0]
    @assert abs(dot(e2, K_sl21_C1 * e2)) == 0.0  # Isotropic odd root light-cone condition
    S_even = weyl_reflection_matrix(K_sl21_C1, e1)
    err_sl21 = norm(S_even' * K_sl21_C1 * S_even - K_sl21_C1)
    @printf("  sl(2|1) C1 even root α_1: ||s^T K s - K||=%.2e | odd root ⟨α_2,K α_2⟩=%.1f (isotropic)\n",
            err_sl21, dot(e2, K_sl21_C1 * e2))
    @assert err_sl21 < 1e-14
end

# ==============================================================================
# 2. Tight-Binding / Many-Body Hamiltonians on sl(3) & sl(2|1) Root-Weight Lattices
# ==============================================================================

function build_sl3_bloch_hamiltonian(k::Vector{Float64}; t_hop::Float64=1.0, m_sub::Float64=0.35)
    # 3 nearest-neighbor vectors in sl(3) weight-coset (Z_3 honeycomb: 2 sublattices A, B)
    # Simple roots α1, α2 and -(α1 + α2) projected to 2D
    deltas = [[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]]
    f_k = sum(exp(im * dot(k, d)) for d in deltas)
    H = [ m_sub        t_hop * f_k;
          t_hop * conj(f_k)  -m_sub ]
    return ComplexF64.(H)
end

function build_root_lattice_chain_H(K::Matrix{Float64}; L::Int=6, t_hop::Float64=0.6, U_int::Float64=0.25)
    # Multi-orbital tight-binding + interaction on LxL root-lattice patch (dim = 2*L^2)
    sites = [(i, j) for i in 0:(L-1) for j in 0:(L-1)]
    N_sites = length(sites)
    dim = 2 * N_sites
    H = zeros(Float64, dim, dim)
    idx_of = Dict(s => n for (n, s) in enumerate(sites))

    # On-site energies modulated by root-lattice quadratic form v^T K v
    for (n, (i, j)) in enumerate(sites)
        v = [Float64(i - div(L, 2)), Float64(j - div(L, 2))]
        q_val = dot(v, K * v)
        H[2n-1, 2n-1] = -1.2 + 0.12 * q_val + 0.05 * n
        H[2n,   2n]   =  1.2 + 0.12 * q_val + 0.05 * n
        # Sublattice / parity-sector hybridization
        H[2n-1, 2n] = U_int
        H[2n,   2n-1] = U_int
    end
    # Nearest-neighbor root hops along α1 = (1,0) and α2 = (0,1)
    for (n, (i, j)) in enumerate(sites)
        for (di, dj) in ((1, 0), (0, 1))
            nb = (mod(i + di, L), mod(j + dj, L))
            m = idx_of[nb]
            if n != m
                for orb in 0:1
                    H[2n - 1 + orb, 2m - 1 + orb] -= t_hop * (orb == 0 ? 1.0 : 0.7)
                    H[2m - 1 + orb, 2n - 1 + orb] -= t_hop * (orb == 0 ? 1.0 : 0.7)
                end
                # Cross-sector coupling
                H[2n-1, 2m] += 0.15 * U_int
                H[2m, 2n-1] += 0.15 * U_int
            end
        end
    end
    return 0.5 .* (H + H')
end

# ==============================================================================
# 3. Cayley-IMSRG & Gonzales Discrete-Gradient Evolution on Root-Lattice Blocks
# ==============================================================================

function cayley_imsrg_decouple(H0::Matrix{Float64}; ds::Float64=0.25, nsteps::Int=120, tol::Float64=1e-12)
    n = size(H0, 1)
    H = copy(H0)
    U_tot = Matrix{Float64}(I, n, n)
    evals_ref = sort(eigvals(Symmetric(H0)))
    max_unit_err = 0.0
    od_init = norm(H - Diagonal(diag(H)))

    for _ in 1:nsteps
        Hd = Diagonal(diag(H))
        Hod = H - Matrix(Hd)
        norm(Hod) < tol * max(od_init, 1.0) && break

        # White canonical skew-symmetric generator Ω_{ij} = Hod_{ij} / (H_{ii} - H_{jj})
        Ω = zeros(Float64, n, n)
        for i in 1:n, j in (i+1):n
            Δ = H[i, i] - H[j, j]
            denom = abs(Δ) > 0.15 ? Δ : copysign(0.15, Δ == 0.0 ? 1.0 : Δ)
            val = Hod[i, j] / denom
            Ω[i, j] = val
            Ω[j, i] = -val
        end
        scale = min(ds, 0.35 / max(norm(Ω), 1e-12))
        half_s = -(0.5 * scale) .* Ω
        C = (I - half_s) / (I + half_s)
        max_unit_err = max(max_unit_err, norm(C' * C - I))
        H = 0.5 .* (C * H * C' + (C * H * C')')
        U_tot = C * U_tot
    end
    od_final = norm(H - Diagonal(diag(H)))
    spec_err = maximum(abs.(sort(diag(H)) .- evals_ref))
    return (; od_init, od_final, spec_err, max_unit_err)
end

function gonzales_metriplectic_evolve(H_op::Matrix{Float64}; dt::Float64=0.05, nsteps::Int=30, gamma_fric::Float64=0.25)
    n = size(H_op, 1)
    n_occ = div(n, 2)
    eig = eigen(Symmetric(H_op))
    # Start from a non-stationary mixed/tilted Grassmannian density R (R^2 = R)
    U0 = eig.vectors * exp(0.25 .* (triu(ones(n, n), 1) - tril(ones(n, n), -1)) ./ n)
    Q0, _ = qr(U0)
    R = Matrix(Q0) * Diagonal([ones(n_occ); zeros(n - n_occ)]) * Matrix(Q0)'
    R = 0.5 .* (R + R')

    S_op = Symmetric(Diagonal([1.0 + 0.15 * cos(0.7 * i) for i in 1:n]))
    E_fn(X) = tr(H_op * X)
    gradE_fn(X) = H_op
    S_fn(X) = tr(S_op * X) - 0.10 * tr(X * S_op * X)
    gradS_fn(X) = Matrix(S_op) .- 0.10 .* (S_op * X .+ X * S_op)

    max_dE = 0.0
    min_dS = Inf
    max_idem = 0.0

    for _ in 1:nsteps
        E0 = E_fn(R); S0 = S_fn(R)
        R_next = copy(R)
        half_dt = zeros(Float64, n, n)
        for _ in 1:30
            R_mid = 0.5 .* (R .+ R_next)
            dR = R_next .- R
            dR2 = sum(abs2, dR)
            gE = gradE_fn(R_mid)
            gS_mid = gradS_fn(R_mid)
            gS = dR2 > 1e-28 ? (gS_mid .+ ((S_fn(R_next) - S0 - dot(gS_mid, dR)) / dR2) .* dR) : gS_mid

            # Exact Cayley pullback: tr(gF * (C R C' - R)) = 2 tr(gF_hat * [R, half_dt]) = 2 tr([gF_hat, R] * half_dt)
            inv_m = inv(I - half_dt)
            inv_p = inv(I + half_dt)
            gE_hat = 0.5 .* (inv_m * gE * inv_p .+ (inv_m * gE * inv_p)')
            gS_hat = 0.5 .* (inv_m * gS * inv_p .+ (inv_m * gS * inv_p)')
            uE = gE_hat * R - R * gE_hat
            uS = gS_hat * R - R * gS_hat
            e2 = sum(abs2, uE)
            uS_perp = e2 > 1e-28 ? (uS .- (dot(uE, uS) / e2) .* uE) : uS
            # Since uE, uS_perp are skew-symmetric, tr(uE * (-uS_perp)) = 0 (ΔE = 0)
            # and tr(uS * (-uS_perp)) = ||uS_perp||^2 >= 0 (ΔS >= 0) identically at finite dt!
            Ω_new = -gamma_fric .* uS_perp
            Ω_new .= 0.5 .* (Ω_new .- Ω_new')
            half_dt_new = 0.5 * dt .* Ω_new
            C = (I - half_dt_new) / (I + half_dt_new)
            R_trial = 0.5 .* (C * R * C' + (C * R * C')')
            half_dt = half_dt_new
            if norm(R_trial - R_next) < 1e-14
                R_next = R_trial; break
            end
            R_next = R_trial
        end
        max_dE = max(max_dE, abs(E_fn(R_next) - E0))
        min_dS = min(min_dS, S_fn(R_next) - S0)
        max_idem = max(max_idem, opnorm(R_next^2 - R_next, Inf))
        R = R_next
    end
    return (; max_dE, min_dS, max_idem)
end

function main()
    t0 = time()
    verify_root_lattice_weyl_and_odd_reflections()

    println("\n[2] sl(3) Honeycomb Weyl-Alcove Bloch Spectrum (Dirac Cone at K-point):")
    K_pt = [2pi / 3, -2pi / 3]
    H_K = build_sl3_bloch_hamiltonian(K_pt; t_hop=1.0, m_sub=0.0)
    @printf("  Gap at K-point (m_sub=0): |E_+ - E_-| = %.2e\n", abs(eigvals(Hermitian(H_K))[2] - eigvals(Hermitian(H_K))[1]))
    @assert abs(eigvals(Hermitian(H_K))[2] - eigvals(Hermitian(H_K))[1]) < 1e-14

    println("\n[3] Cayley-IMSRG + Gonzales Discrete-Gradient on Root-Weight Lattice Patches (dim=32):")
    for (label, K_mat) in (("sl(3) Euclidean", [2.0 -1.0; -1.0 2.0]),
                           ("sl(2|1) Indefinite C1", [2.0 -1.0; -1.0 0.0]))
        H_lat = build_root_lattice_chain_H(K_mat; L=4)
        res_c = cayley_imsrg_decouple(H_lat; ds=0.35, nsteps=1000, tol=1e-13)
        res_m = gonzales_metriplectic_evolve(H_lat; dt=0.05, nsteps=30, gamma_fric=0.25)
        @printf("  %-22s | Cayley-IMSRG: ||Hod|| %.2e->%.2e, spec_err=%.2e, ||U'U-I||=%.2e\n",
                label, res_c.od_init, res_c.od_final, res_c.spec_err, res_c.max_unit_err)
        @printf("  %-22s | Metriplectic: max|ΔE|=%.2e, min(ΔS)=%.2e, max||R^2-R||=%.2e\n",
                "", res_m.max_dE, res_m.min_dS, res_m.max_idem)
        @assert res_c.max_unit_err < 1e-13
        @assert res_c.spec_err < 1e-12
        @assert res_c.od_final < 1e-10
        @assert res_m.max_dE < 1e-13
        @assert res_m.min_dS >= -1e-14
        @assert res_m.max_idem < 1e-13
    end
    @printf("\nTotal runtime: %.2f s\n", time() - t0)
    println("ALL_ROOT_LATTICE_SL21_SL3_CHECKS_PASSED")
end

main()
