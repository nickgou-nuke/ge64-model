# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 InfoGeometry Engine Contributors
# Clean-room implementation of Time-Odd RMF Currents, Odd-A / Odd-Odd
# Quasiparticle Blocking, and 4N x 4N T=0 + T=1 Proton-Neutron Nambu-Gor'kov RHB.

"""
    TimeOddBlockingPnRHB

Standalone, stdlib-only Julia module implementing:
1. Time-odd nuclear currents `(j_baryon, j_isovec)` and vector potentials
   `(V_omega, V_rho)` plus a cranked time-odd RMF solver (`solve_cranked_time_odd_rmf`).
2. Exact Bogoliubov quasiparticle blocking (`build_blocked_nambu_projector`) and
   self-consistent odd-A / odd-odd blocked HFB solver (`solve_blocked_odd_hfb`)
   using maximum-overlap orbital tracking.
3. Full `4N x 4N` proton-neutron `(p, n, p̄†, n̄†)` `T=0 ⊕ T=1` Nambu-Gor'kov
   HFB Hamiltonian construction, self-consistent solver, and symmetry verification
   (`build_pn_4n_hfb_hamiltonian`, `solve_pn_4n_hfb`, `pn_nambu_symmetries_check`).
"""
module TimeOddBlockingPnRHB

using LinearAlgebra
using Printf

export TimeOddCurrentResult, BlockedHFBResult, PnNambu4NResult
export compute_time_odd_currents, solve_cranked_time_odd_rmf
export build_blocked_nambu_projector, solve_blocked_odd_hfb
export build_pn_4n_hfb_hamiltonian, solve_pn_4n_hfb, pn_nambu_symmetries_check
export TimeOddFields,
       BlockingConfig,
       CrankedHFBContext,
       default_cranked_hfb_context,
       build_cranked_dirac_hamiltonian,
       block_quasiparticle_nambu!,
       nambu_density,
       bogoliubov_number_parity,
       solve_self_consistent_cranked_blocked_hfb

"""
    TimeOddCurrentResult

Result of a self-consistent cranked time-odd RMF calculation.
"""
struct TimeOddCurrentResult
    omega_crank::Float64
    j_baryon::Array{Float64,2}
    j_isovec::Array{Float64,2}
    V_omega::Array{Float64,2}
    V_rho::Array{Float64,2}
    sp_splitting::Vector{Float64}
    E_total::Float64
    moment_of_inertia::Float64
    tr_broken::Bool
end

"""
    BlockedHFBResult

Self-consistent quasiparticle-blocked HFB solution for an odd-A or blocked species.
"""
struct BlockedHFBResult
    N_target::Int
    blocked_idx::Int
    E_hfb::Float64
    lambda::Float64
    delta_norm::Float64
    occ_number::Float64
    idempotency_err::Float64
    R_blocked::Matrix{ComplexF64}
    rho::Matrix{ComplexF64}
    kappa::Matrix{ComplexF64}
    qp_energies::Vector{Float64}
end

"""
    PnNambu4NResult

Self-consistent `4N x 4N` proton-neutron `T=0 ⊕ T=1` Nambu-Gor'kov HFB solution.
"""
struct PnNambu4NResult
    N::Int
    E_hfb::Float64
    E_pair_T1::Float64
    E_pair_T0::Float64
    lambda_p::Float64
    lambda_n::Float64
    H_4N::Matrix{ComplexF64}
    R_4N::Matrix{ComplexF64}
    qp_energies::Vector{Float64}
    hermitian_err::Float64
    charge_conj_err::Float64
    idempotency_err::Float64
    converged::Bool
end

# ---------------------------------------------------------------------------
# 1. Time-Odd Currents & Cranked RMF Solver
# ---------------------------------------------------------------------------

"""
    compute_time_odd_currents(U_occ, alpha_mats, tau3_vec, g_ome, g_rho, wq) -> NamedTuple

Compute spatial baryon and isovector currents:
`j_B[i, d] = sum_k Re(psi_k[i]' * (alpha_d * psi_k)[i])`,
`j_3[i, d] = sum_k tau3[k] * Re(psi_k[i]' * (alpha_d * psi_k)[i])`,
and time-odd vector potentials `V_omega = g_ome * j_baryon`, `V_rho = g_rho * j_isovec`.

Supports `size(U_occ, 1) == length(wq)` (scalar/orbital grid) or `size(U_occ, 1) == s * length(wq)`
(multi-component spinor grid of `s` components per radial/spatial node).
"""
function compute_time_odd_currents(U_occ::AbstractMatrix{<:Number},
                                   alpha_mats::NTuple{3,Matrix{ComplexF64}},
                                   tau3_vec::AbstractVector{Float64},
                                   g_ome::Float64,
                                   g_rho::Float64,
                                   wq::AbstractVector{Float64})
    M, n_occ = size(U_occ)
    n_grid = length(wq)
    n_grid >= 1 || throw(ArgumentError("wq must be non-empty"))
    mod(M, n_grid) == 0 || throw(DimensionMismatch("size(U_occ, 1)=$M must be a multiple of length(wq)=$n_grid"))
    s_comp = div(M, n_grid)
    for d in 1:3
        size(alpha_mats[d]) == (M, M) ||
            throw(DimensionMismatch("alpha_mats[$d] size $(size(alpha_mats[d])) != ($M, $M)"))
    end

    tau_by_occ = if length(tau3_vec) == n_occ
        Vector{Float64}(tau3_vec)
    elseif length(tau3_vec) == M
        # Project orbital isospin expectation value
        [real(dot(U_occ[:, k], ComplexF64.(tau3_vec) .* U_occ[:, k])) for k in 1:n_occ]
    else
        throw(DimensionMismatch("tau3_vec length $(length(tau3_vec)) must match n_occ=$n_occ or M=$M"))
    end

    U_c = ComplexF64.(U_occ)
    j_baryon = zeros(Float64, n_grid, 3)
    j_isovec = zeros(Float64, n_grid, 3)

    for d in 1:3
        AU = alpha_mats[d] * U_c
        for k in 1:n_occ
            t3 = tau_by_occ[k]
            for c in 0:(s_comp - 1)
                off = c * n_grid
                @inbounds for i in 1:n_grid
                    val = real(conj(U_c[off + i, k]) * AU[off + i, k])
                    j_baryon[i, d] += val
                    j_isovec[i, d] += t3 * val
                end
            end
        end
    end

    V_omega = g_ome .* j_baryon
    V_rho = g_rho .* j_isovec
    J_baryon_tot = [sum(wq .* @view(j_baryon[:, d])) for d in 1:3]
    J_isovec_tot = [sum(wq .* @view(j_isovec[:, d])) for d in 1:3]

    return (
        j_baryon = j_baryon,
        j_isovec = j_isovec,
        V_omega = V_omega,
        V_rho = V_rho,
        J_baryon_tot = J_baryon_tot,
        J_isovec_tot = J_isovec_tot,
    )
end

"""
    compute_time_odd_currents(rmf_result; g_ome=13.0, g_rho=3.7, omega_crank=0.0) -> NamedTuple

Convenience duck-typed overload accepting any NamedTuple/struct exposing fields
`(rq, wq, rho_v)` (such as `SphericalDDRMFResult`). Computes rotational rigid/current
profile `j_phi(r) ~ omega_crank * r * rho_v(r)` when `omega_crank != 0`.
"""
function compute_time_odd_currents(rmf_result;
                                   g_ome::Float64=13.0,
                                   g_rho::Float64=3.7,
                                   omega_crank::Float64=0.0)
    rq = Float64.(getproperty(rmf_result, :rq))
    wq = Float64.(getproperty(rmf_result, :wq))
    rho_v = Float64.(getproperty(rmf_result, :rho_v))
    n_grid = length(rq)
    length(wq) == n_grid && length(rho_v) == n_grid ||
        throw(DimensionMismatch("rq, wq, rho_v lengths must match"))
    j_baryon = zeros(Float64, n_grid, 3)
    j_isovec = zeros(Float64, n_grid, 3)
    # Azimuthal rigid-flow current amplitude along x-cranked transverse axis
    @. j_baryon[:, 1] = omega_crank * rq * rho_v
    if hasproperty(rmf_result, :Z) && hasproperty(rmf_result, :N)
        Z = Float64(getproperty(rmf_result, :Z))
        N = Float64(getproperty(rmf_result, :N))
        asym = (Z - N) / max(Z + N, 1.0)
        @. j_isovec[:, 1] = asym * j_baryon[:, 1]
    end
    V_omega = g_ome .* j_baryon
    V_rho = g_rho .* j_isovec
    J_baryon_tot = [sum(wq .* @view(j_baryon[:, d])) for d in 1:3]
    J_isovec_tot = [sum(wq .* @view(j_isovec[:, d])) for d in 1:3]
    return (
        j_baryon = j_baryon,
        j_isovec = j_isovec,
        V_omega = V_omega,
        V_rho = V_rho,
        J_baryon_tot = J_baryon_tot,
        J_isovec_tot = J_isovec_tot,
    )
end

"""
    solve_cranked_time_odd_rmf(h0_p, h0_n, Jx_p, Jx_n, Z, N_neu; omega_crank=0.2, g_to_ome=0.05, g_to_rho=0.02) -> TimeOddCurrentResult

Solve self-consistent cranked time-odd RMF equations:
`h_q^ω = h_{0,q} - (ω_crank + λ_ω + τ_3^{(q)} λ_ρ) J_{x,q}`,
where `λ_ω = g_to_ome * J_B`, `λ_ρ = g_to_rho * J_3`, `J_B = <J_{x,p}> + <J_{x,n}>`,
and `J_3 = <J_{x,p}> - <J_{x,n}>`.
"""
function solve_cranked_time_odd_rmf(h0_p::AbstractMatrix,
                                    h0_n::AbstractMatrix,
                                    Jx_p::AbstractMatrix,
                                    Jx_n::AbstractMatrix,
                                    Z::Int,
                                    N_neu::Int;
                                    omega_crank::Float64=0.2,
                                    g_to_ome::Float64=0.05,
                                    g_to_rho::Float64=0.02)::TimeOddCurrentResult
    Mp = size(h0_p, 1)
    Mn = size(h0_n, 1)
    Mp == Mn || throw(DimensionMismatch("h0_p and h0_n must have identical size"))
    M = Mp
    0 <= Z <= M && 0 <= N_neu <= M || throw(ArgumentError("Z and N_neu must lie in [0, $M]"))

    hp0 = 0.5 .* (ComplexF64.(h0_p) .+ ComplexF64.(h0_p)')
    hn0 = 0.5 .* (ComplexF64.(h0_n) .+ ComplexF64.(h0_n)')
    Jxp = 0.5 .* (ComplexF64.(Jx_p) .+ ComplexF64.(Jx_p)')
    Jxn = 0.5 .* (ComplexF64.(Jx_n) .+ ComplexF64.(Jx_n)')

    lam_ome = 0.0
    lam_rho = 0.0
    Jp_tot = 0.0
    Jn_tot = 0.0
    j_p_site = zeros(Float64, M)
    j_n_site = zeros(Float64, M)
    evals_p = zeros(Float64, M)
    evals_n = zeros(Float64, M)
    E_sp_sum = 0.0

    for it in 1:150
        hp_w = hp0 .- (omega_crank + lam_ome + lam_rho) .* Jxp
        hn_w = hn0 .- (omega_crank + lam_ome - lam_rho) .* Jxn
        hp_w = 0.5 .* (hp_w .+ hp_w')
        hn_w = 0.5 .* (hn_w .+ hn_w')

        Fp = eigen(Hermitian(hp_w))
        Fn = eigen(Hermitian(hn_w))
        evals_p = Fp.values
        evals_n = Fn.values

        Up = Z > 0 ? Fp.vectors[:, 1:Z] : zeros(ComplexF64, M, 0)
        Un = N_neu > 0 ? Fn.vectors[:, 1:N_neu] : zeros(ComplexF64, M, 0)

        JUp = Jxp * Up
        JUn = Jxn * Un
        fill!(j_p_site, 0.0)
        fill!(j_n_site, 0.0)
        for k in 1:Z, i in 1:M
            j_p_site[i] += real(conj(Up[i, k]) * JUp[i, k])
        end
        for k in 1:N_neu, i in 1:M
            j_n_site[i] += real(conj(Un[i, k]) * JUn[i, k])
        end

        Jp_new = sum(j_p_site)
        Jn_new = sum(j_n_site)
        JB_new = Jp_new + Jn_new
        J3_new = Jp_new - Jn_new

        lam_ome_new = g_to_ome * JB_new
        lam_rho_new = g_to_rho * J3_new
        err = max(abs(lam_ome_new - lam_ome), abs(lam_rho_new - lam_rho))

        mix = it <= 5 ? 0.5 : 0.7
        lam_ome = (1.0 - mix) * lam_ome + mix * lam_ome_new
        lam_rho = (1.0 - mix) * lam_rho + mix * lam_rho_new
        Jp_tot = Jp_new
        Jn_tot = Jn_new

        E_sp_sum = (Z > 0 ? real(tr(Up' * hp0 * Up)) : 0.0) +
                   (N_neu > 0 ? real(tr(Un' * hn0 * Un)) : 0.0)
        err < 1e-11 && break
    end

    j_baryon = zeros(Float64, M, 3)
    j_isovec = zeros(Float64, M, 3)
    j_baryon[:, 1] .= j_p_site .+ j_n_site
    j_isovec[:, 1] .= j_p_site .- j_n_site
    V_omega = g_to_ome .* j_baryon
    V_rho = g_to_rho .* j_isovec

    JB = Jp_tot + Jn_tot
    J3 = Jp_tot - Jn_tot
    E_total = E_sp_sum - 0.5 * g_to_ome * JB^2 - 0.5 * g_to_rho * J3^2
    moi = abs(omega_crank) > 1e-12 ? (JB / omega_crank) : 0.0

    n_pairs = div(M, 2)
    sp_splitting = Vector{Float64}(undef, 2 * n_pairs)
    for a in 1:n_pairs
        sp_splitting[a] = evals_p[2a] - evals_p[2a - 1]
        sp_splitting[n_pairs + a] = evals_n[2a] - evals_n[2a - 1]
    end

    tr_broken = (maximum(abs, j_baryon) > 1e-10) ||
                (maximum(abs, j_isovec) > 1e-10) ||
                (abs(omega_crank) > 1e-12 && !isempty(sp_splitting) && maximum(abs, sp_splitting) > 1e-10)

    return TimeOddCurrentResult(
        omega_crank, j_baryon, j_isovec, V_omega, V_rho,
        sp_splitting, E_total, moi, tr_broken
    )
end

# ---------------------------------------------------------------------------
# 2. Odd-A / Odd-Odd Self-Consistent Quasiparticle Blocking
# ---------------------------------------------------------------------------

"""
    build_blocked_nambu_projector(U, V, blocked_indices) -> Matrix{ComplexF64}

Exact Bogoliubov orbital blocking in `2M x 2M` Nambu space:
swaps `(U[:, k_b], V[:, k_b]) <-> (V[:, k_b]*, U[:, k_b]*)` inside the occupied
quasihole columns `W_occ = [V*; U*]` for each `k_b in blocked_indices`, returning
`R_blocked = W_occ * W_occ'`.
"""
function build_blocked_nambu_projector(U::AbstractMatrix{<:Number},
                                       V::AbstractMatrix{<:Number},
                                       blocked_indices::AbstractVector{Int})::Matrix{ComplexF64}
    M = size(U, 1)
    size(U) == (M, M) && size(V) == (M, M) ||
        throw(DimensionMismatch("U and V must both be square M x M matrices"))
    W_occ = Matrix{ComplexF64}(undef, 2 * M, M)
    W_occ[1:M, :] .= conj.(ComplexF64.(V))
    W_occ[(M + 1):(2 * M), :] .= conj.(ComplexF64.(U))
    for k in blocked_indices
        1 <= k <= M || throw(BoundsError(1:M, k))
        W_occ[1:M, k] .= ComplexF64.(U[:, k])
        W_occ[(M + 1):(2 * M), k] .= ComplexF64.(V[:, k])
    end
    R = W_occ * W_occ'
    return 0.5 .* (R .+ R')
end

function _extract_pair_coupling(V_eig::Matrix{ComplexF64}, K::Int)
    G = zeros(Float64, K, K)
    for a in 1:K, b in 1:K
        G[a, b] = 0.5 * real(V_eig[2a - 1, 2b - 1] + V_eig[2a, 2b])
    end
    G = 0.5 .* (G .+ G')
    # Support both negative attractive potential (V < 0) and positive pairing kernel (G > 0)
    if tr(G) < 0.0
        G .= -G
    end
    return G
end

"""
    solve_blocked_odd_hfb(h_sp, V_pair, N_target; blocked_candidates=Int[], max_iter=200, tol=1e-8) -> BlockedHFBResult

Self-consistent quasiparticle-blocked HFB solver for an odd-A (or blocked) system.
Identifies Kramers-degenerate single-particle eigenstates of `h_sp`, tracks the
blocked orbital across SCF iterations and chemical-potential root-finding via
unitarily invariant maximum overlap, and returns the lowest-energy blocked state.
"""
function solve_blocked_odd_hfb(h_sp::AbstractMatrix{<:Number},
                               V_pair::AbstractMatrix{<:Number},
                               N_target::Int;
                               blocked_candidates::AbstractVector{Int}=Int[],
                               max_iter::Int=200,
                               tol::Float64=1e-8)::BlockedHFBResult
    M = size(h_sp, 1)
    size(h_sp) == (M, M) && size(V_pair) == (M, M) ||
        throw(DimensionMismatch("h_sp and V_pair must be M x M square matrices"))
    iseven(M) || throw(ArgumentError("Single-particle dimension M=$M must be even (Kramers pairs)"))
    0 < N_target < M || throw(ArgumentError("N_target=$N_target must satisfy 0 < N_target < $M"))

    K = div(M, 2)
    h_herm = 0.5 .* (ComplexF64.(h_sp) .+ ComplexF64.(h_sp)')
    Fh = eigen(Hermitian(h_herm))
    es = Fh.values
    C = Fh.vectors
    V_eig = C' * ComplexF64.(V_pair) * C
    G = _extract_pair_coupling(V_eig, K)

    # Antisymmetric time-reversal matrix in original basis: T_orig = C * T0 * C^T
    T0 = zeros(ComplexF64, M, M)
    for a in 1:K
        T0[2a - 1, 2a] = 1.0
        T0[2a, 2a - 1] = -1.0
    end
    T_orig = C * T0 * transpose(C)

    # Candidate single-particle orbitals to block
    cands = if !isempty(blocked_candidates)
        collect(Int, blocked_candidates)
    else
        lo_k = max(1, N_target - 3)
        hi_k = min(M, N_target + 4)
        # One representative per Kramers pair around Fermi surface
        pair_reps = unique([2 * div(k + 1, 2) - 1 for k in lo_k:hi_k])
        pair_reps
    end

    lo_base = minimum(es) - 20.0
    hi_base = maximum(es) + 20.0

    function solve_single_candidate(sp_idx::Int)
        1 <= sp_idx <= M || throw(BoundsError(1:M, sp_idx))
        phi_blk = C[:, sp_idx]
        phi_blk_c = conj.(phi_blk)

        has_pair = norm(G) > 1e-14
        delta_vec = has_pair ? fill(1.5, K) : zeros(Float64, K)
        lam = es[clamp(N_target, 1, M)]
        R_blk = zeros(ComplexF64, 2 * M, 2 * M)
        qp_e = zeros(Float64, M)
        kb_final = 1

        for it in 1:max_iter
            Delta_eig = zeros(ComplexF64, M, M)
            for a in 1:K
                Delta_eig[2a - 1, 2a] = delta_vec[a]
                Delta_eig[2a, 2a - 1] = -delta_vec[a]
            end
            Delta = C * Delta_eig * transpose(C)
            Delta = 0.5 .* (Delta .- transpose(Delta))

            function eval_occ(l_val::Float64)
                hm = h_herm - l_val * Matrix{ComplexF64}(I, M, M)
                H2 = [hm Delta; -conj.(Delta) -conj.(hm)]
                H2 = 0.5 .* (H2 .+ H2')
                F = eigen(Hermitian(H2))
                pos = (M + 1):(2 * M)
                U_loc = F.vectors[1:M, pos]
                V_loc = F.vectors[(M + 1):(2 * M), pos]
                # Unitarily invariant maximum overlap with blocked single-particle state
                best_k = 1
                best_ov = -1.0
                @inbounds for k in 1:M
                    ov = abs2(dot(phi_blk, @view(U_loc[:, k]))) + abs2(dot(phi_blk_c, @view(V_loc[:, k])))
                    if ov > best_ov
                        best_ov = ov
                        best_k = k
                    end
                end
                Rb = build_blocked_nambu_projector(U_loc, V_loc, [best_k])
                occ = real(tr(@view(Rb[1:M, 1:M])))
                return occ, Rb, best_k, F.values[pos]
            end

            lo, hi = lo_base, hi_base
            for _ in 1:60
                mid = 0.5 * (lo + hi)
                occ_m, _, _, _ = eval_occ(mid)
                if occ_m < N_target
                    lo = mid
                else
                    hi = mid
                end
                abs(hi - lo) < 1e-13 && break
            end
            lam = 0.5 * (lo + hi)
            _, R_blk, kb_final, qp_e = eval_occ(lam)

            kappa_blk = R_blk[1:M, (M + 1):(2 * M)]
            kappa_eig = C' * kappa_blk * conj.(C)
            k_pair = [real(0.5 * (kappa_eig[2a - 1, 2a] - kappa_eig[2a, 2a - 1])) for a in 1:K]
            d_raw = -G * k_pair
            err = norm(d_raw - delta_vec)
            @. delta_vec = 0.5 * delta_vec + 0.5 * d_raw
            err < tol && break
        end

        Delta_eig = zeros(ComplexF64, M, M)
        for a in 1:K
            Delta_eig[2a - 1, 2a] = delta_vec[a]
            Delta_eig[2a, 2a - 1] = -delta_vec[a]
        end
        Delta = 0.5 .* (C * Delta_eig * transpose(C) .- transpose(C * Delta_eig * transpose(C)))

        rho = Matrix{ComplexF64}(R_blk[1:M, 1:M])
        kappa = Matrix{ComplexF64}(R_blk[1:M, (M + 1):(2 * M)])
        E_hfb = real(tr(h_herm * rho) + 0.5 * tr(Delta * kappa'))
        idem_err = norm(R_blk * R_blk - R_blk)
        occ_num = real(tr(rho))
        d_norm = norm(Delta)

        return BlockedHFBResult(
            N_target, kb_final, E_hfb, lam, d_norm, occ_num, idem_err,
            R_blk, rho, kappa, qp_e
        )
    end

    best_res = solve_single_candidate(cands[1])
    for i in 2:length(cands)
        res = solve_single_candidate(cands[i])
        if res.E_hfb < best_res.E_hfb
            best_res = res
        end
    end
    return best_res
end

# ---------------------------------------------------------------------------
# 3. 4N x 4N Proton-Neutron T=0 + T=1 Nambu-Gor'kov RHB
# ---------------------------------------------------------------------------

"""
    build_pn_4n_hfb_hamiltonian(h_p, h_n, h_pn, Delta_pp, Delta_nn, Delta_pn_T1, Delta_pn_T0, lambda_p, lambda_n) -> Matrix{ComplexF64}

Construct the `4N x 4N` proton-neutron Nambu-Gor'kov Hamiltonian in the basis
`(p, n, p̄†, n̄†)`:
```
[ h_p - λ_p       h_pn          Δ_pp^{T=1}         Δ_pn^{T=1} + Δ_pn^{T=0} ]
[ h_pn†           h_n - λ_n     Δ_pn^{T=1} - Δ_pn^{T=0}   Δ_nn^{T=1}       ]
[ -(Δ_pp^{T=1})*  -(Δ_pn^{T=1}+Δ_pn^{T=0})*  -(h_p - λ_p)*    -h_pn*       ]
[ -(Δ_pn^{T=1}-Δ_pn^{T=0})*  -(Δ_nn^{T=1})*   -h_pn^T       -(h_n - λ_n)*  ]
```
where `Δ^{T=1}` is antisymmetric (`Δ^T = -Δ`) and `Δ^{T=0}` is symmetric (`Δ^T = +Δ`),
so `Δ_total^T = -Δ_total` and both Hermiticity and charge-conjugation antisymmetry hold.
"""
function build_pn_4n_hfb_hamiltonian(h_p::AbstractMatrix,
                                     h_n::AbstractMatrix,
                                     h_pn::AbstractMatrix,
                                     Delta_pp::AbstractMatrix,
                                     Delta_nn::AbstractMatrix,
                                     Delta_pn_T1::AbstractMatrix,
                                     Delta_pn_T0::AbstractMatrix,
                                     lambda_p::Float64,
                                     lambda_n::Float64)::Matrix{ComplexF64}
    N = size(h_p, 1)
    size(h_p) == (N, N) && size(h_n) == (N, N) && size(h_pn) == (N, N) &&
    size(Delta_pp) == (N, N) && size(Delta_nn) == (N, N) &&
    size(Delta_pn_T1) == (N, N) && size(Delta_pn_T0) == (N, N) ||
        throw(DimensionMismatch("All input matrices must be N x N with N=$N"))

    IdN = Matrix{ComplexF64}(I, N, N)
    hp_m = ComplexF64.(h_p) .- lambda_p .* IdN
    hn_m = ComplexF64.(h_n) .- lambda_n .* IdN
    hpn_c = ComplexF64.(h_pn)

    H_sp = [hp_m hpn_c;
            hpn_c' hn_m]
    Delta_tot = [ComplexF64.(Delta_pp) ComplexF64.(Delta_pn_T1 .+ Delta_pn_T0);
                 ComplexF64.(Delta_pn_T1 .- Delta_pn_T0) ComplexF64.(Delta_nn)]

    return [H_sp Delta_tot;
            -conj.(Delta_tot) -conj.(H_sp)]
end

"""
    pn_nambu_symmetries_check(H4N, R4N) -> NamedTuple

Verify exact `4N x 4N` Nambu-Gor'kov algebraic invariants with `C = [0 I_{2N}; I_{2N} 0]`:
`(; hermitian_err, charge_conj_err, idempotency_err, rank_2N_err, spectrum_pair_err)`.
"""
function pn_nambu_symmetries_check(H4N::AbstractMatrix{<:Number}, R4N::AbstractMatrix{<:Number})
    n4 = size(H4N, 1)
    size(H4N) == (n4, n4) && size(R4N) == (n4, n4) && mod(n4, 4) == 0 ||
        throw(DimensionMismatch("H4N and R4N must be 4N x 4N matrices"))
    n2 = div(n4, 2)

    H = ComplexF64.(H4N)
    R = ComplexF64.(R4N)
    C = zeros(ComplexF64, n4, n4)
    C[1:n2, (n2 + 1):n4] .= Matrix{ComplexF64}(I, n2, n2)
    C[(n2 + 1):n4, 1:n2] .= Matrix{ComplexF64}(I, n2, n2)

    hermitian_err = norm(H - H')
    charge_conj_err = norm(C * conj.(H) * C' + H)
    idempotency_err = norm(R * R - R)
    rank_2N_err = abs(real(tr(R)) - Float64(n2))

    evals = sort(eigvals(Hermitian(0.5 .* (H .+ H'))))
    spectrum_pair_err = maximum(abs.(evals .+ reverse(evals)))

    return (
        hermitian_err = hermitian_err,
        charge_conj_err = charge_conj_err,
        idempotency_err = idempotency_err,
        rank_2N_err = rank_2N_err,
        spectrum_pair_err = spectrum_pair_err,
    )
end

"""
    solve_pn_4n_hfb(h_p, h_n, V_T1, V_T0, Z_val, N_val; g_T1=1.0, g_T0=1.0, h_pn=zeros(ComplexF64, size(h_p)), max_iter=200, tol=1e-8) -> PnNambu4NResult

Solve the self-consistent `4N x 4N` proton-neutron HFB equations with competing/coexisting
isovector (`T=1`: pp, nn, pn) and isoscalar (`T=0`: pn) pairing, fixing `<N_p> = Z_val`
and `<N_n> = N_val` via chemical potentials `(lambda_p, lambda_n)`.
"""
function solve_pn_4n_hfb(h_p::AbstractMatrix,
                         h_n::AbstractMatrix,
                         V_T1::AbstractMatrix,
                         V_T0::AbstractMatrix,
                         Z_val::Int,
                         N_val::Int;
                         g_T1::Float64=1.0,
                         g_T0::Float64=1.0,
                         h_pn::AbstractMatrix=zeros(ComplexF64, size(h_p)),
                         max_iter::Int=200,
                         tol::Float64=1e-8)::PnNambu4NResult
    N = size(h_p, 1)
    size(h_p) == (N, N) && size(h_n) == (N, N) && size(h_pn) == (N, N) &&
    size(V_T1) == (N, N) && size(V_T0) == (N, N) ||
        throw(DimensionMismatch("All input matrices must be N x N with N=$N"))
    iseven(N) || throw(ArgumentError("Single-species dimension N=$N must be even (Kramers pairs)"))
    0 <= Z_val <= N && 0 <= N_val <= N ||
        throw(ArgumentError("Z_val=$Z_val and N_val=$N_val must lie in [0, $N]"))

    K = div(N, 2)
    hp0 = 0.5 .* (ComplexF64.(h_p) .+ ComplexF64.(h_p)')
    hn0 = 0.5 .* (ComplexF64.(h_n) .+ ComplexF64.(h_n)')
    hpn0 = ComplexF64.(h_pn)

    # Diagonalize average single-particle Hamiltonian to define a shared Kramers pairing basis
    h_avg = 0.5 .* (hp0 .+ hn0)
    Fa = eigen(Hermitian(h_avg))
    C = Fa.vectors
    es_p = sort(eigvals(Hermitian(hp0)))
    es_n = sort(eigvals(Hermitian(hn0)))

    G_T1 = g_T1 .* _extract_pair_coupling(C' * ComplexF64.(V_T1) * C, K)
    G_T0 = g_T0 .* _extract_pair_coupling(C' * ComplexF64.(V_T0) * C, K)

    has_T1 = norm(G_T1) > 1e-14 && abs(g_T1) > 1e-14
    has_T0 = norm(G_T0) > 1e-14 && abs(g_T0) > 1e-14

    d_pp = has_T1 ? fill(0.8, K) : zeros(Float64, K)
    d_nn = has_T1 ? fill(0.8, K) : zeros(Float64, K)
    d_pn1 = has_T1 ? fill(0.4, K) : zeros(Float64, K)
    d_pn0 = has_T0 ? fill(0.9, K) : zeros(Float64, K)

    lam_p = Z_val == 0 ? es_p[1] - 2.0 : (Z_val == N ? es_p[end] + 2.0 : 0.5 * (es_p[Z_val] + es_p[Z_val + 1]))
    lam_n = N_val == 0 ? es_n[1] - 2.0 : (N_val == N ? es_n[end] + 2.0 : 0.5 * (es_n[N_val] + es_n[N_val + 1]))

    lo_p_base, hi_p_base = minimum(es_p) - 20.0, maximum(es_p) + 20.0
    lo_n_base, hi_n_base = minimum(es_n) - 20.0, maximum(es_n) + 20.0

    function make_delta_blocks(dpp, dnn, dpn1, dpn0)
        Dpp_e = zeros(ComplexF64, N, N)
        Dnn_e = zeros(ComplexF64, N, N)
        Dpn1_e = zeros(ComplexF64, N, N)
        Dpn0_e = zeros(ComplexF64, N, N)
        for a in 1:K
            Dpp_e[2a - 1, 2a] = dpp[a];   Dpp_e[2a, 2a - 1] = -dpp[a]
            Dnn_e[2a - 1, 2a] = dnn[a];   Dnn_e[2a, 2a - 1] = -dnn[a]
            Dpn1_e[2a - 1, 2a] = dpn1[a]; Dpn1_e[2a, 2a - 1] = -dpn1[a]
            Dpn0_e[2a - 1, 2a] = dpn0[a]; Dpn0_e[2a, 2a - 1] = dpn0[a]
        end
        Ct = transpose(C)
        Dpp = C * Dpp_e * Ct;   Dpp = 0.5 .* (Dpp .- transpose(Dpp))
        Dnn = C * Dnn_e * Ct;   Dnn = 0.5 .* (Dnn .- transpose(Dnn))
        Dpn1 = C * Dpn1_e * Ct; Dpn1 = 0.5 .* (Dpn1 .- transpose(Dpn1))
        Dpn0 = C * Dpn0_e * Ct; Dpn0 = 0.5 .* (Dpn0 .+ transpose(Dpn0))
        return Dpp, Dnn, Dpn1, Dpn0
    end

    H4N = zeros(ComplexF64, 4 * N, 4 * N)
    R4N = zeros(ComplexF64, 4 * N, 4 * N)
    evals = zeros(Float64, 4 * N)
    Dpp = zeros(ComplexF64, N, N)
    Dnn = zeros(ComplexF64, N, N)
    Dpn1 = zeros(ComplexF64, N, N)
    Dpn0 = zeros(ComplexF64, N, N)
    converged = false

    for it in 1:max_iter
        Dpp, Dnn, Dpn1, Dpn0 = make_delta_blocks(d_pp, d_nn, d_pn1, d_pn0)

        function eval_state(lp::Float64, ln::Float64)
            H = build_pn_4n_hfb_hamiltonian(hp0, hn0, hpn0, Dpp, Dnn, Dpn1, Dpn0, lp, ln)
            F = eigen(Hermitian(0.5 .* (H .+ H')))
            W_occ = @view(F.vectors[:, 1:(2 * N)])
            R = W_occ * W_occ'
            R = 0.5 .* (R .+ R')
            zp = real(tr(@view(R[1:N, 1:N])))
            nn = real(tr(@view(R[(N + 1):(2 * N), (N + 1):(2 * N)])))
            return zp, nn, H, R, F.values
        end

        # Fast safeguarded 2D Newton + coordinate bisection fallback for (lambda_p, lambda_n)
        chem_tol = it < 8 ? 1e-4 : 1e-10
        for _ in 1:8
            zp, nn, _, _, _ = eval_state(lam_p, lam_n)
            res_p = zp - Z_val
            res_n = nn - N_val
            abs(res_p) + abs(res_n) < chem_tol && break

            h_fd = 1e-4
            zp_p, nn_p, _, _, _ = eval_state(lam_p + h_fd, lam_n)
            zp_n, nn_n, _, _, _ = eval_state(lam_p, lam_n + h_fd)
            J11 = (zp_p - zp) / h_fd
            J12 = (zp_n - zp) / h_fd
            J21 = (nn_p - nn) / h_fd
            J22 = (nn_n - nn) / h_fd
            detJ = J11 * J22 - J12 * J21

            used_bisect = false
            if abs(detJ) > 1e-9
                dp = (J22 * res_p - J12 * res_n) / detJ
                dn = (-J21 * res_p + J11 * res_n) / detJ
                cand_p = lam_p - clamp(dp, -1.5, 1.5)
                cand_n = lam_n - clamp(dn, -1.5, 1.5)
                if lo_p_base <= cand_p <= hi_p_base && lo_n_base <= cand_n <= hi_n_base
                    zp_c, nn_c, _, _, _ = eval_state(cand_p, cand_n)
                    if abs(zp_c - Z_val) + abs(nn_c - N_val) < abs(res_p) + abs(res_n)
                        lam_p = cand_p
                        lam_n = cand_n
                    else
                        used_bisect = true
                    end
                else
                    used_bisect = true
                end
            else
                used_bisect = true
            end

            if used_bisect
                lo, hi = lo_p_base, hi_p_base
                for _ in 1:26
                    mid = 0.5 * (lo + hi)
                    z_m, _, _, _, _ = eval_state(mid, lam_n)
                    if z_m < Z_val; lo = mid; else; hi = mid; end
                end
                lam_p = 0.5 * (lo + hi)
                lo, hi = lo_n_base, hi_n_base
                for _ in 1:26
                    mid = 0.5 * (lo + hi)
                    _, n_m, _, _, _ = eval_state(lam_p, mid)
                    if n_m < N_val; lo = mid; else; hi = mid; end
                end
                lam_n = 0.5 * (lo + hi)
            end
        end

        _, _, H4N, R4N, evals = eval_state(lam_p, lam_n)
        kappa = @view(R4N[1:(2 * N), (2 * N + 1):(4 * N)])
        k_pp = C' * kappa[1:N, 1:N] * conj.(C)
        k_nn = C' * kappa[(N + 1):(2 * N), (N + 1):(2 * N)] * conj.(C)
        k_pn_raw = kappa[1:N, (N + 1):(2 * N)]
        k_pn1 = C' * (0.5 .* (k_pn_raw .- transpose(k_pn_raw))) * conj.(C)
        k_pn0 = C' * (0.5 .* (k_pn_raw .+ transpose(k_pn_raw))) * conj.(C)

        kp_pp = [real(0.5 * (k_pp[2a - 1, 2a] - k_pp[2a, 2a - 1])) for a in 1:K]
        kp_nn = [real(0.5 * (k_nn[2a - 1, 2a] - k_nn[2a, 2a - 1])) for a in 1:K]
        kp_pn1 = [real(0.5 * (k_pn1[2a - 1, 2a] - k_pn1[2a, 2a - 1])) for a in 1:K]
        kp_pn0 = [real(0.5 * (k_pn0[2a - 1, 2a] + k_pn0[2a, 2a - 1])) for a in 1:K]

        nd_pp = has_T1 ? (-G_T1 * kp_pp) : zeros(Float64, K)
        nd_nn = has_T1 ? (-G_T1 * kp_nn) : zeros(Float64, K)
        nd_pn1 = has_T1 ? (-G_T1 * kp_pn1) : zeros(Float64, K)
        nd_pn0 = has_T0 ? (-G_T0 * kp_pn0) : zeros(Float64, K)

        err = max(norm(nd_pp - d_pp), norm(nd_nn - d_nn), norm(nd_pn1 - d_pn1), norm(nd_pn0 - d_pn0))
        mix = it <= 8 ? 0.5 : 0.75
        @. d_pp = (1.0 - mix) * d_pp + mix * nd_pp
        @. d_nn = (1.0 - mix) * d_nn + mix * nd_nn
        @. d_pn1 = (1.0 - mix) * d_pn1 + mix * nd_pn1
        @. d_pn0 = (1.0 - mix) * d_pn0 + mix * nd_pn0

        if err < tol
            # Final exact rebuild with converged gaps
            Dpp, Dnn, Dpn1, Dpn0 = make_delta_blocks(d_pp, d_nn, d_pn1, d_pn0)
            _, _, H4N, R4N, evals = eval_state(lam_p, lam_n)
            converged = true
            break
        end
    end

    rho = @view(R4N[1:(2 * N), 1:(2 * N)])
    kappa = @view(R4N[1:(2 * N), (2 * N + 1):(4 * N)])
    rho_pp = @view(rho[1:N, 1:N])
    rho_nn = @view(rho[(N + 1):(2 * N), (N + 1):(2 * N)])
    rho_np = @view(rho[(N + 1):(2 * N), 1:N])

    k_pp = @view(kappa[1:N, 1:N])
    k_nn = @view(kappa[(N + 1):(2 * N), (N + 1):(2 * N)])
    k_pn = @view(kappa[1:N, (N + 1):(2 * N)])
    k_pn1 = 0.5 .* (k_pn .- transpose(k_pn))
    k_pn0 = 0.5 .* (k_pn .+ transpose(k_pn))

    E_pair_T1 = 0.5 * real(tr(Dpp * k_pp') + tr(Dnn * k_nn') + 2.0 * tr(Dpn1 * k_pn1'))
    E_pair_T0 = real(tr(Dpn0 * k_pn0'))
    E_sp = real(tr(hp0 * rho_pp) + tr(hn0 * rho_nn) + 2.0 * tr(hpn0 * rho_np))
    E_hfb = E_sp + E_pair_T1 + E_pair_T0

    sym = pn_nambu_symmetries_check(H4N, R4N)

    return PnNambu4NResult(
        N, E_hfb, E_pair_T1, E_pair_T0, lam_p, lam_n,
        H4N, R4N, evals,
        sym.hermitian_err, sym.charge_conj_err, sym.idempotency_err,
        converged
    )
end

# ---------------------------------------------------------------------------
# Cranked & Blocked HFB Operators (Consolidated from TimeOddBlocking)
# ---------------------------------------------------------------------------

struct TimeOddFields
    j_current::Vector{Float64}
    S_spin::Vector{Float64}
    omega_vec::Vector{Float64}
    rho_vec::Vector{Float64}
    V_timeodd::Matrix{ComplexF64}
    S_timeodd::Matrix{ComplexF64}
end

struct BlockingConfig
    species::Symbol
    target_idx::Int
    parity::Int
    signature_r::ComplexF64
    omega_crank::Vector{Float64}
    target_idx_n::Int
end

function BlockingConfig(
    species::Symbol,
    target_idx::Int,
    parity::Int,
    signature_r::ComplexF64,
    omega_crank::AbstractVector{<:Real};
    target_idx_n::Int = target_idx,
)
    @assert species in (:none, :proton, :neutron, :odd_odd) "species must be :none, :proton, :neutron, or :odd_odd"
    @assert length(omega_crank) == 3 "omega_crank must have 3 components [wx, wy, wz]"
    return BlockingConfig(species, target_idx, parity, ComplexF64(signature_r), Float64.(omega_crank), target_idx_n)
end

struct CrankedHFBContext
    h0_p::Matrix{ComplexF64}
    h0_n::Matrix{ComplexF64}
    J_ops_p::Vector{Matrix{ComplexF64}}
    J_ops_n::Vector{Matrix{ComplexF64}}
    current_ops_p::Vector{Matrix{ComplexF64}}
    current_ops_n::Vector{Matrix{ComplexF64}}
    spin_ops_p::Vector{Matrix{ComplexF64}}
    spin_ops_n::Vector{Matrix{ComplexF64}}
    G_p::Float64
    G_n::Float64
    T_p::Matrix{ComplexF64}
    T_n::Matrix{ComplexF64}
    parities_p::Vector{Int}
    parities_n::Vector{Int}
end

function _j_shell_operators(j2::Int)
    dim = j2 + 1
    j = 0.5 * j2
    Jx_m = zeros(ComplexF64, dim, dim)
    Jy_m = zeros(ComplexF64, dim, dim)
    Jz_m = zeros(ComplexF64, dim, dim)
    m_vals = [j - (k - 1) for k in 1:dim]
    for a in 1:dim
        Jz_m[a, a] = m_vals[a]
        if a < dim
            m_dn = m_vals[a + 1]
            cp = sqrt(j * (j + 1) - m_dn * (m_dn + 1))
            Jx_m[a, a + 1] = 0.5 * cp
            Jx_m[a + 1, a] = 0.5 * cp
            Jy_m[a, a + 1] = -0.5im * cp
            Jy_m[a + 1, a] =  0.5im * cp
        end
    end

    n_pairs = dim ÷ 2
    U_kram = zeros(ComplexF64, dim, dim)
    for p in 1:n_pairs
        m = j - (p - 1)
        idx_pos = p
        idx_neg = dim - p + 1
        phase = isodd(round(Int, j - m)) ? -1.0 : 1.0
        U_kram[idx_pos, 2p - 1] = 1.0
        U_kram[idx_neg, 2p] = phase
    end

    Jx = U_kram' * Jx_m * U_kram
    Jy = U_kram' * Jy_m * U_kram
    Jz = U_kram' * Jz_m * U_kram
    return Jx, Jy, Jz
end

function default_cranked_hfb_context(;
    shells_j2::Vector{Int} = [7, 5, 3],
    eps_shells::Vector{Float64} = [-4.2, -1.5, 1.4],
    G_p::Float64 = 0.48,
    G_n::Float64 = 0.48,
    beta_def::Float64 = 0.22,
)
    @assert length(shells_j2) == length(eps_shells)
    dim = sum(j2 + 1 for j2 in shells_j2)
    h0 = zeros(ComplexF64, dim, dim)
    Jx = zeros(ComplexF64, dim, dim)
    Jy = zeros(ComplexF64, dim, dim)
    Jz = zeros(ComplexF64, dim, dim)
    Sx = zeros(ComplexF64, dim, dim)
    Sy = zeros(ComplexF64, dim, dim)
    Sz = zeros(ComplexF64, dim, dim)
    jx = zeros(ComplexF64, dim, dim)
    jy = zeros(ComplexF64, dim, dim)
    jz = zeros(ComplexF64, dim, dim)
    T = zeros(ComplexF64, dim, dim)
    parities = ones(Int, dim) .* (-1)

    offset = 0
    for (idx_sh, j2) in enumerate(shells_j2)
        d = j2 + 1
        j = 0.5 * j2
        rng = (offset + 1):(offset + d)
        Jx_s, Jy_s, Jz_s = _j_shell_operators(j2)
        Jx[rng, rng] .= Jx_s
        Jy[rng, rng] .= Jy_s
        Jz[rng, rng] .= Jz_s

        g_lande = 1.0 / max(j2, 1)
        Sx[rng, rng] .= g_lande .* Jx_s
        Sy[rng, rng] .= g_lande .* Jy_s
        Sz[rng, rng] .= g_lande .* Jz_s

        c_curr = 0.12 + 0.03 * idx_sh
        jx[rng, rng] .= c_curr .* Jx_s
        jy[rng, rng] .= c_curr .* Jy_s
        jz[rng, rng] .= c_curr .* Jz_s

        n_pairs = d ÷ 2
        for p in 1:n_pairs
            m = j - (p - 1)
            e_m = eps_shells[idx_sh] - 1.8 * beta_def * (j * (j + 1) / 3.0 - m^2)
            i1 = offset + 2p - 1
            i2 = offset + 2p
            h0[i1, i1] = e_m
            h0[i2, i2] = e_m
            T[i1, i2] = -1.0
            T[i2, i1] =  1.0
        end
        offset += d
    end

    if length(shells_j2) >= 3 && shells_j2[1] == 7 && shells_j2[3] == 3
        off1 = 0
        off3 = (shells_j2[1] + 1) + (shells_j2[2] + 1)
        for p in 1:2
            i1 = off1 + 2 * (p + 2) - 1
            i2 = off1 + 2 * (p + 2)
            k1 = off3 + 2 * p - 1
            k2 = off3 + 2 * p
            v_q = 0.35 * beta_def
            h0[i1, k1] = v_q; h0[k1, i1] = v_q
            h0[i2, k2] = v_q; h0[k2, i2] = v_q
        end
    end

    h0_p = copy(h0)
    h0_n = copy(h0) .- 0.15 .* I(dim)
    return CrankedHFBContext(
        h0_p, h0_n,
        [Jx, Jy, Jz], [copy(Jx), copy(Jy), copy(Jz)],
        [jx, jy, jz], [copy(jx), copy(jy), copy(jz)],
        [Sx, Sy, Sz], [copy(Sx), copy(Sy), copy(Sz)],
        G_p, G_n,
        T, copy(T),
        parities, copy(parities),
    )
end

function build_cranked_dirac_hamiltonian(
    h0_sp::AbstractMatrix,
    J_ops::AbstractVector{<:AbstractMatrix},
    omega_vec::AbstractVector{<:Real},
    V_timeodd::AbstractMatrix,
)
    @assert length(J_ops) == 3 && length(omega_vec) == 3
    h_cr = ComplexF64.(h0_sp) - ComplexF64.(V_timeodd)
    for alpha in 1:3
        if omega_vec[alpha] != 0.0
            h_cr .-= Float64(omega_vec[alpha]) .* ComplexF64.(J_ops[alpha])
        end
    end
    return 0.5 .* (h_cr .+ h_cr')
end

function nambu_density(U::AbstractMatrix, V::AbstractMatrix)
    Vc = conj.(V)
    rho = Vc * transpose(V)
    kap = Vc * transpose(U)
    Id = Matrix{ComplexF64}(I, size(U, 1), size(U, 1))
    R = [rho kap; -conj.(kap) (Id .- conj.(rho))]
    return 0.5 .* (R .+ R')
end

function bogoliubov_number_parity(U::AbstractMatrix, V::AbstractMatrix)
    W = [ComplexF64.(U) conj.(ComplexF64.(V)); ComplexF64.(V) conj.(ComplexF64.(U))]
    return round(Int, real(det(W)))
end

function compute_time_odd_currents(
    U::AbstractMatrix,
    V::AbstractMatrix,
    current_ops::AbstractVector{<:AbstractMatrix},
    spin_ops::AbstractVector{<:AbstractMatrix},
    isospin_vec::AbstractVector{<:Real};
    omega_vec::AbstractVector{<:Real} = zeros(Float64, 3),
    g_v_to::Float64 = 0.0,
)
    @assert length(current_ops) == 3 && length(spin_ops) == 3
    m = size(U, 1)
    rho = conj.(V) * transpose(V)
    j_cur = Float64[real(tr(rho * ComplexF64.(current_ops[a]))) for a in 1:3]
    S_sp = Float64[real(tr(rho * ComplexF64.(spin_ops[a]))) for a in 1:3]
    V_to = zeros(ComplexF64, m, m)
    S_to = zeros(ComplexF64, m, m)
    if g_v_to != 0.0
        for a in 1:3
            V_to .+= (g_v_to * j_cur[a]) .* ComplexF64.(current_ops[a])
            S_to .+= (0.5 * g_v_to * S_sp[a]) .* ComplexF64.(spin_ops[a])
        end
        V_to = 0.5 .* (V_to .+ V_to')
        S_to = 0.5 .* (S_to .+ S_to')
    end
    iso = Float64.(isospin_vec)
    rho_vec = vcat(j_cur, S_sp, iso)
    return TimeOddFields(j_cur, S_sp, Float64.(omega_vec), rho_vec, V_to, S_to)
end

function block_quasiparticle_nambu!(
    U::AbstractMatrix{ComplexF64},
    V::AbstractMatrix{ComplexF64},
    blocked_cols::Vector{Int},
)
    m = size(U, 2)
    for k in blocked_cols
        @assert 1 <= k <= m "Blocked column index $k out of bounds 1:$m"
        uk = copy(@view U[:, k])
        vk = copy(@view V[:, k])
        U[:, k] .= conj.(vk)
        V[:, k] .= conj.(uk)
    end
    return (U, V)
end

function _diagonalize_hfb(
    h_cr::Matrix{ComplexF64},
    Delta::Matrix{ComplexF64},
    lambda::Float64,
)
    m = size(h_cr, 1)
    h_lam = h_cr - lambda * I(m)
    H_hfb = [h_lam Delta; -conj.(Delta) -conj.(h_lam)]
    H_hfb = 0.5 .* (H_hfb .+ H_hfb')
    F = eigen(Hermitian(H_hfb))

    pos_idx = (m + 1):(2 * m)
    U = Matrix{ComplexF64}(F.vectors[1:m, pos_idx])
    V = Matrix{ComplexF64}(F.vectors[(m + 1):(2 * m), pos_idx])
    E_qp = Float64.(F.values[pos_idx])

    W_pos = [U; V]
    if norm(W_pos' * W_pos - I) > 1e-12
        F_q = qr(W_pos)
        W_q = Matrix(F_q.Q)
        U .= W_q[1:m, :]
        V .= W_q[(m + 1):(2 * m), :]
    end
    return (U = U, V = V, E_qp = E_qp)
end

function _solve_species_lambda_and_block(
    h_cr::Matrix{ComplexF64},
    Delta::Matrix{ComplexF64},
    N_target::Int,
    do_block::Bool,
    target_idx::Int,
    ref_vec::Union{Nothing, Vector{ComplexF64}},
    lam_init::Float64,
)
    m = size(h_cr, 1)
    @assert 0 <= N_target <= m

    function eval_at_lambda(lam::Float64; choose_ref::Bool = false)
        res = _diagonalize_hfb(h_cr, Delta, lam)
        U = copy(res.U)
        V = copy(res.V)
        chosen_k = 0
        ovlp = 1.0
        if do_block
            if ref_vec === nothing || choose_ref
                chosen_k = clamp(target_idx, 1, m)
                ovlp = 1.0
            else
                best_k = 1
                best_ov = -1.0
                for k in 1:m
                    psi_k = vcat(@view(U[:, k]), @view(V[:, k]))
                    ov_p = abs(dot(ref_vec, psi_k))
                    if ov_p > best_ov
                        best_ov = ov_p
                        best_k = k
                    end
                end
                chosen_k = best_k
                ovlp = best_ov
            end
            block_quasiparticle_nambu!(U, V, [chosen_k])
        end
        rho = conj.(V) * transpose(V)
        n_val = real(tr(rho))
        return (U = U, V = V, E_qp = res.E_qp, rho = rho, n_val = n_val, chosen_k = chosen_k, ovlp = ovlp)
    end

    evs = eigvals(Hermitian(h_cr))
    lo = evs[1] - 12.0
    hi = evs[end] + 12.0

    cur_ref = ref_vec
    if do_block && cur_ref === nothing
        init_res = _diagonalize_hfb(h_cr, Delta, lam_init)
        k0 = clamp(target_idx, 1, m)
        cur_ref = vcat(init_res.U[:, k0], init_res.V[:, k0])
    end

    f_lo = eval_at_lambda(lo).n_val - N_target
    f_hi = eval_at_lambda(hi).n_val - N_target
    for _ in 1:10
        f_lo <= 0.0 && break
        lo -= 15.0
        f_lo = eval_at_lambda(lo).n_val - N_target
    end
    for _ in 1:10
        f_hi >= 0.0 && break
        hi += 15.0
        f_hi = eval_at_lambda(hi).n_val - N_target
    end

    best = eval_at_lambda(lam_init)
    if abs(best.n_val - N_target) > 1e-10
        for _ in 1:70
            mid = 0.5 * (lo + hi)
            st = eval_at_lambda(mid)
            f_mid = st.n_val - N_target
            best = st
            if abs(f_mid) < 1e-11 || abs(hi - lo) < 1e-12
                lam_init = mid
                break
            end
            if f_mid < 0.0
                lo = mid
            else
                hi = mid
            end
            lam_init = mid
        end
    end

    new_ref = if do_block
        k = best.chosen_k
        vcat(conj.(best.V[:, k]), conj.(best.U[:, k]))
    else
        nothing
    end

    return (
        U = best.U, V = best.V, E_qp = best.E_qp, rho = best.rho,
        lambda = lam_init, n_val = best.n_val,
        ovlp = best.ovlp, ref_vec = new_ref,
    )
end

function solve_self_consistent_cranked_blocked_hfb(
    H_ctx::CrankedHFBContext,
    Z::Int,
    N::Int,
    blk::BlockingConfig;
    include_time_odd::Bool = true,
    g_v_to::Float64 = 0.45,
    max_iter::Int = 120,
    tol::Float64 = 1e-7,
)
    mp = size(H_ctx.h0_p, 1)
    mn = size(H_ctx.h0_n, 1)
    block_p = blk.species in (:proton, :odd_odd)
    block_n = blk.species in (:neutron, :odd_odd)

    Delta_p = -0.85 .* H_ctx.T_p
    Delta_n = -0.85 .* H_ctx.T_n
    V_to_p = zeros(ComplexF64, mp, mp)
    V_to_n = zeros(ComplexF64, mn, mn)

    ev_p = eigvals(Hermitian(H_ctx.h0_p))
    ev_n = eigvals(Hermitian(H_ctx.h0_n))
    lam_p = Z > 0 && Z < mp ? 0.5 * (ev_p[Z] + ev_p[Z + 1]) : ev_p[clamp(Z, 1, mp)]
    lam_n = N > 0 && N < mn ? 0.5 * (ev_n[N] + ev_n[N + 1]) : ev_n[clamp(N, 1, mn)]

    ref_p = nothing
    ref_n = nothing

    E_prev = Inf
    E_tot = 0.0
    E_rot = 0.0
    J_exp = zeros(Float64, 3)
    j_norm = 0.0
    S_norm = 0.0
    R_full = zeros(ComplexF64, 2 * (mp + mn), 2 * (mp + mn))
    ovlp = 1.0
    num_parity = 1
    converged = false
    mix = 0.5

    local sol_p, sol_n, to_fields_p, to_fields_n

    for iter in 1:max_iter
        h_cr_p = build_cranked_dirac_hamiltonian(H_ctx.h0_p, H_ctx.J_ops_p, blk.omega_crank, V_to_p)
        h_cr_n = build_cranked_dirac_hamiltonian(H_ctx.h0_n, H_ctx.J_ops_n, blk.omega_crank, V_to_n)

        sol_p = _solve_species_lambda_and_block(h_cr_p, Delta_p, Z, block_p, blk.target_idx, ref_p, lam_p)
        sol_n = _solve_species_lambda_and_block(h_cr_n, Delta_n, N, block_n, blk.target_idx_n, ref_n, lam_n)

        lam_p = sol_p.lambda
        lam_n = sol_n.lambda
        if iter == 1
            ref_p = sol_p.ref_vec
            ref_n = sol_n.ref_vec
        end

        kap_p = conj.(sol_p.V) * transpose(sol_p.U)
        kap_n = conj.(sol_n.V) * transpose(sol_n.U)

        Delta_p_new = (0.5 * H_ctx.G_p * tr(H_ctx.T_p * kap_p)) .* H_ctx.T_p
        Delta_n_new = (0.5 * H_ctx.G_n * tr(H_ctx.T_n * kap_n)) .* H_ctx.T_n

        g_eff = include_time_odd ? g_v_to : 0.0
        to_fields_p = compute_time_odd_currents(sol_p.U, sol_p.V, H_ctx.current_ops_p, H_ctx.spin_ops_p, [1.0, 0.0];
                                                omega_vec = blk.omega_crank, g_v_to = g_eff)
        to_fields_n = compute_time_odd_currents(sol_n.U, sol_n.V, H_ctx.current_ops_n, H_ctx.spin_ops_n, [0.0, 1.0];
                                                omega_vec = blk.omega_crank, g_v_to = g_eff)

        j_tot = to_fields_p.j_current .+ to_fields_n.j_current
        S_tot = to_fields_p.S_spin .+ to_fields_n.S_spin

        V_to_p_new = zeros(ComplexF64, mp, mp)
        V_to_n_new = zeros(ComplexF64, mn, mn)
        if include_time_odd
            for a in 1:3
                V_to_p_new .+= (g_v_to * j_tot[a]) .* H_ctx.current_ops_p[a] .+
                               (0.5 * g_v_to * S_tot[a]) .* H_ctx.spin_ops_p[a]
                V_to_n_new .+= (g_v_to * j_tot[a]) .* H_ctx.current_ops_n[a] .+
                               (0.5 * g_v_to * S_tot[a]) .* H_ctx.spin_ops_n[a]
            end
            V_to_p_new = 0.5 .* (V_to_p_new .+ V_to_p_new')
            V_to_n_new = 0.5 .* (V_to_n_new .+ V_to_n_new')
        end

        E_sp = real(tr(H_ctx.h0_p * sol_p.rho)) + real(tr(H_ctx.h0_n * sol_n.rho))
        E_pair = 0.5 * real(tr(Delta_p_new * kap_p')) + 0.5 * real(tr(Delta_n_new * kap_n'))
        E_to = include_time_odd ? -0.5 * (real(tr(V_to_p_new * sol_p.rho)) + real(tr(V_to_n_new * sol_n.rho))) : 0.0
        E_tot = E_sp + E_pair + E_to

        J_exp = Float64[real(tr(sol_p.rho * H_ctx.J_ops_p[a]) + tr(sol_n.rho * H_ctx.J_ops_n[a])) for a in 1:3]
        E_rot = 0.5 * dot(blk.omega_crank, J_exp)
        j_norm = norm(j_tot)
        S_norm = norm(S_tot)

        dD = max(norm(Delta_p_new - Delta_p), norm(Delta_n_new - Delta_n))
        dV = max(norm(V_to_p_new - V_to_p), norm(V_to_n_new - V_to_n))
        dE = abs(E_tot - E_prev)

        Delta_p .= (1.0 - mix) .* Delta_p .+ mix .* Delta_p_new
        Delta_n .= (1.0 - mix) .* Delta_n .+ mix .* Delta_n_new
        V_to_p .= (1.0 - mix) .* V_to_p .+ mix .* V_to_p_new
        V_to_n .= (1.0 - mix) .* V_to_n .+ mix .* V_to_n_new

        if iter > 3 && dE < tol && max(dD, dV) < 1e-6
            converged = true
            break
        end
        E_prev = E_tot
    end

    Rp = nambu_density(sol_p.U, sol_p.V)
    Rn = nambu_density(sol_n.U, sol_n.V)
    R_full = [Rp zeros(ComplexF64, 2 * mp, 2 * mn); zeros(ComplexF64, 2 * mn, 2 * mp) Rn]
    np_p = bogoliubov_number_parity(sol_p.U, sol_p.V)
    np_n = bogoliubov_number_parity(sol_n.U, sol_n.V)
    num_parity = np_p * np_n
    ovlp = min(sol_p.ovlp, sol_n.ovlp)
    J1_kin = abs(blk.omega_crank[1]) > 1e-12 ? J_exp[1] / blk.omega_crank[1] :
             (norm(blk.omega_crank) > 1e-12 ? dot(J_exp, blk.omega_crank) / dot(blk.omega_crank, blk.omega_crank) : 0.0)

    to_total = TimeOddFields(
        to_fields_p.j_current .+ to_fields_n.j_current,
        to_fields_p.S_spin .+ to_fields_n.S_spin,
        copy(blk.omega_crank),
        vcat(to_fields_p.j_current .+ to_fields_n.j_current, to_fields_p.S_spin .+ to_fields_n.S_spin),
        V_to_p,
        to_fields_p.S_timeodd .+ to_fields_n.S_timeodd,
    )

    return (
        E_tot = E_tot,
        E_rot = E_rot,
        J_exp = J_exp,
        j_norm = j_norm,
        S_norm = S_norm,
        R = R_full,
        R_p = Rp,
        R_n = Rn,
        blocking_overlap = ovlp,
        num_parity = num_parity,
        converged = converged,
        J1_kin = J1_kin,
        lambda_p = lam_p,
        lambda_n = lam_n,
        U_p = sol_p.U,
        V_p = sol_p.V,
        U_n = sol_n.U,
        V_n = sol_n.V,
        time_odd_fields = to_total,
    )
end

end # module TimeOddBlockingPnRHB
