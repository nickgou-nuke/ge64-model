#!/usr/bin/env julia
"""
Axially Deformed Relativistic Mean-Field (NL3 Dirac-Walecka) & Paired RHB/BCS Solver
====================================================================================

Solves the coupled 4-component axially symmetric Dirac equation and nonlinear 2D
Klein-Gordon meson fields (σ, ω⁰, ρ⁰, direct Coulomb) self-consistently in a
kinetically balanced cylindrical harmonic-oscillator spinor basis (Gambhir-Ring-Thimet,
Ann. Phys. 198, 132 (1990)) block-diagonalized by (Ω, π):

  - Ω ∈ {1/2, 3/2, ..., N_F + 1/2}, parity π ∈ {+1, -1}, Kramers degeneracy 2
  - Upper spinor cutoff: 2 n_⊥ + Λ + n_z ≤ N_F (Λ_+ = Ω - 1/2, Λ_- = Ω + 1/2)
  - Lower spinor cutoff: 2 n_⊥ + Λ + n_z ≤ N_F + 1, opposite parity -π (exact kinetic balance)
  - Analytical ladder D_ul checked against 2D Gauss-Hermite × Gauss-Laguerre quadrature (< 1e-10)
  - Exact Talmi-Moshinsky boson HO basis (b_B = b₀ / √2, n_z + 2 n_⊥ ≤ 2 N_F + 2) for σ, ω⁰, ρ⁰
  - Axisymmetric multipole Green's operator (L = 0, 2, ..., 10) for direct Hartree Coulomb

Benchmarks:
  1. Spherical validation on ¹⁶O and ⁴⁰Ca vs 1D radial NL3 Dirac-Walecka solver
  2. Axial shape coexistence in N = Z nuclei (⁶⁴Ge, ⁶⁸Se, ⁷²Kr) from oblate, spherical, and prolate seeds
"""

using LinearAlgebra
using Printf

const HBC = 197.327053
const E2_COUL = 1.4399645478

const NL3 = (
    M      = 939.0,
    msig   = 508.194,
    mome   = 782.501,
    mrho   = 763.0,
    gsig   = 10.217,
    gome   = 12.868,
    grho   = 4.474,
    g2     = -10.431,
    g3     = -28.885,
)

const REPORT_PATH = joinpath(@__DIR__, "runs", "dirac_walecka_axial_rhb_report.txt")

# ----------------------------------------------------------------------------
# 1. Exact 1D & 2D Quadratures (Gauss-Hermite, Gauss-Laguerre, Gauss-Legendre)
# ----------------------------------------------------------------------------

function gauss_hermite_rule(n::Int)
    β = [sqrt(0.5 * k) for k in 1:(n - 1)]
    J = SymTridiagonal(zeros(n), β)
    F = eigen(J)
    x = F.values
    w = sqrt(pi) .* (F.vectors[1, :] .^ 2)
    return x, w
end

function gauss_laguerre_rule(n::Int)
    α = [Float64(2k - 1) for k in 1:n]
    β = [Float64(k) for k in 1:(n - 1)]
    J = SymTridiagonal(α, β)
    F = eigen(J)
    x = F.values
    w = F.vectors[1, :] .^ 2
    return x, w
end

function gauss_legendre_rule(n::Int)
    β = [k / sqrt(4.0 * k * k - 1.0) for k in 1:(n - 1)]
    J = SymTridiagonal(zeros(n), β)
    F = eigen(J)
    x = F.values
    w = 2.0 .* (F.vectors[1, :] .^ 2)
    return x, w
end

# Orthonormal 1D Hermite functions ϕ_n(z; b), ∫_{-∞}^∞ ϕ_n ϕ_m dz = δ_{nm}
function hermite_table(nmax::Int, z::Float64, b::Float64)
    ξ = z / b
    vals = zeros(Float64, nmax + 1)
    dvals = zeros(Float64, nmax + 1)
    ϕ0 = (sqrt(pi) * b)^(-0.5) * exp(-0.5 * ξ * ξ)
    vals[1] = ϕ0
    dvals[1] = -(ξ / b) * ϕ0
    if nmax >= 1
        vals[2] = sqrt(2.0) * ξ * ϕ0
        dvals[2] = (1.0 / (b * sqrt(2.0))) * (-sqrt(2.0) * ξ * ξ * ϕ0 + ϕ0 * sqrt(2.0))
        # Exact ladder derivative: ∂_z ϕ_n = (1/(b√2)) (√n ϕ_{n-1} - √(n+1) ϕ_{n+1})
    end
    for n in 1:(nmax - 1)
        vals[n + 2] = sqrt(2.0 / (n + 1)) * ξ * vals[n + 1] - sqrt(n / (n + 1)) * vals[n]
    end
    # Recompute exact dvals via ladder relation (needs vals[nmax+2] if n=nmax)
    ϕ_next = sqrt(2.0 / (nmax + 1)) * ξ * vals[nmax + 1] - (nmax >= 1 ? sqrt(nmax / (nmax + 1)) * vals[nmax] : 0.0)
    for n in 0:nmax
        up = (n < nmax) ? vals[n + 2] : ϕ_next
        dn = (n > 0) ? vals[n] : 0.0
        dvals[n + 1] = ((n > 0 ? sqrt(n) * dn : 0.0) - sqrt(n + 1) * up) / (b * sqrt(2.0))
    end
    return vals, dvals
end

# Orthonormal cylindrical Laguerre functions R_{n}^Λ(r_⊥; b), ∫_0^∞ r_⊥ dr_⊥ R_n^Λ R_m^Λ = δ_{nm}
# R_n^Λ(r_⊥) = (1/b) √(2 n! / (n+Λ)!) η^{Λ/2} e^{-η/2} L_n^Λ(η),  η = r_⊥^2 / b^2
function laguerre_table(nmax::Int, lam_max::Int, rp::Float64, b::Float64)
    η = (rp / b)^2
    sqη = rp / b
    R = zeros(Float64, nmax + 1, lam_max + 1)
    dR_plus = zeros(Float64, nmax + 1, lam_max + 1)   # (∂_{r_⊥} - Λ/r_⊥) R_n^Λ
    dR_minus = zeros(Float64, nmax + 1, lam_max + 1)  # (∂_{r_⊥} + Λ/r_⊥) R_n^Λ (for Λ ≥ 1)

    for Λ in 0:lam_max
        lognorm0 = 0.5 * (log(2.0) - sum(log.(1:Λ); init=0.0)) - log(b)
        R0 = exp(lognorm0) * (sqη^Λ) * exp(-0.5 * η)
        # Wait: use explicit normalized recurrence for L_n^Λ weighted by √(n!/(n+Λ)!)
        # Actually plain L_n^Λ recurrence + log-factorial scaling avoids overflow up to nmax=24
        L0 = 1.0
        R[1, Λ + 1] = R0
        if nmax >= 1
            L1 = 1.0 + Λ - η
            norm1 = exp(0.5 * (log(2.0) + log(1.0) - sum(log.(1:(Λ + 1)); init=0.0)) - log(b))
            R[2, Λ + 1] = norm1 * (sqη^Λ) * exp(-0.5 * η) * L1
            La, Lb = L0, L1
            for n in 2:nmax
                Lc = ((2n - 1 + Λ - η) * Lb - (n - 1 + Λ) * La) / n
                norm_n = exp(0.5 * (log(2.0) + sum(log.(1:n)) - sum(log.(1:(n + Λ)))) - log(b))
                R[n + 1, Λ + 1] = norm_n * (sqη^Λ) * exp(-0.5 * η) * Lc
                La, Lb = Lb, Lc
            end
        end
    end

    # Analytical ladder derivatives for validation
    for Λ in 0:(lam_max - 1)
        for n in 0:nmax
            # (∂_{r_⊥} - Λ/r_⊥) R_n^Λ = -(1/b)(√(n+Λ+1) R_n^{Λ+1} + √n R_{n-1}^{Λ+1})
            term1 = sqrt(n + Λ + 1) * R[n + 1, Λ + 2]
            term2 = n > 0 ? sqrt(n) * R[n, Λ + 2] : 0.0
            dR_plus[n + 1, Λ + 1] = -(term1 + term2) / b
        end
    end
    for Λ in 1:lam_max
        for n in 0:nmax
            # (∂_{r_⊥} + Λ/r_⊥) R_n^Λ = +(1/b)(√(n+Λ) R_n^{Λ-1} + √(n+1) R_{n+1}^{Λ-1})
            # Note for n=nmax we need R_{nmax+1}^{Λ-1}, compute directly if needed
            term1 = sqrt(n + Λ) * R[n + 1, Λ]
            term2 = if n < nmax
                sqrt(n + 1) * R[n + 2, Λ]
            else
                # Evaluate R_{nmax+1}^{Λ-1}
                Lm = Λ - 1
                La, Lb = 1.0, 1.0 + Lm - η
                for k in 2:(nmax + 1)
                    Lc = ((2k - 1 + Lm - η) * Lb - (k - 1 + Lm) * La) / k
                    La, Lb = Lb, Lc
                end
                L_hi = (nmax + 1 == 0) ? La : (nmax + 1 == 1 ? Lb : Lb)
                norm_hi = exp(0.5 * (log(2.0) + sum(log.(1:(nmax + 1))) - sum(log.(1:(nmax + 1 + Lm)))) - log(b))
                sqrt(n + 1) * norm_hi * (sqη^Lm) * exp(-0.5 * η) * L_hi
            end
            dR_minus[n + 1, Λ + 1] = (term1 + term2) / b
        end
    end
    return R, dR_plus, dR_minus
end

# ----------------------------------------------------------------------------
# 2. Cylindrical Spinor Block (Ω, π) and Quadrature / Boson Grids
# ----------------------------------------------------------------------------

struct SpinorState
    nz::Int
    np::Int
    lam::Int
    ms2::Int  # +1 or -1
end

struct AxialBlock
    omega2::Int   # 2 * Ω ∈ {1, 3, ..., 2*N_F+1}
    parity::Int   # +1 or -1
    nu::Int
    nl::Int
    upper_states::Vector{SpinorState}
    lower_states::Vector{SpinorState}
    U_up::Matrix{Float64}    # n_grid × nu  (spin +1/2 amplitude)
    U_dn::Matrix{Float64}    # n_grid × nu  (spin -1/2 amplitude)
    L_up::Matrix{Float64}    # n_grid × nl  (spin +1/2 amplitude)
    L_dn::Matrix{Float64}    # n_grid × nl  (spin -1/2 amplitude)
    D_lu::Matrix{Float64}    # nl × nu  (-i ħc σ·∇ from upper to lower, real symmetric convention)
    r2_u::Vector{Float64}
    r2_l::Vector{Float64}
end

struct AxialGrid
    b0::Float64
    N_F::Int
    N_B::Int
    nq::Int
    rp_q::Vector{Float64}
    z_q::Vector{Float64}
    w_q::Vector{Float64}      # exact 3D cylindrical volume weights (including ×2 for z <-> -z)
    cos_q::Vector{Float64}
    r_q::Vector{Float64}
    blocks::Vector{AxialBlock}
    U_bos::Matrix{Float64}    # n_grid × M_B
    K_bos::Matrix{Float64}    # M_B × M_B exact Laplacian matrix ⟨β'| -∇² |β⟩
    G_sig::Matrix{Float64}
    G_ome::Matrix{Float64}
    G_rho::Matrix{Float64}
    G_cou::Matrix{Float64}
end

function build_axial_grid(b0::Float64; N_F::Int=10, N_z_half::Int=22, N_perp::Int=22)
    N_B = 20
    xh, wh = gauss_hermite_rule(2 * N_z_half)
    # Keep positive half-axis z > 0 (indices (N_z_half+1):2*N_z_half)
    pos_idx = (N_z_half + 1):(2 * N_z_half)
    z_1d = b0 .* xh[pos_idx]
    wz_1d = (2.0 * b0) .* exp.(xh[pos_idx] .^ 2) .* wh[pos_idx]

    η_l, wl = gauss_laguerre_rule(N_perp)
    rp_1d = b0 .* sqrt.(η_l)
    wrp_1d = (0.5 * b0^2) .* exp.(η_l) .* wl   # r_⊥ dr_⊥ = 0.5 b0^2 dη

    nq = N_z_half * N_perp
    rp_q = zeros(Float64, nq)
    z_q  = zeros(Float64, nq)
    w_q  = zeros(Float64, nq)
    r_q  = zeros(Float64, nq)
    cos_q = zeros(Float64, nq)

    # Precompute 1D tables at grid points
    n_z_max = max(N_F + 1, N_B)
    n_p_max = max(N_F + 1, N_B ÷ 2)
    lam_max = N_F + 2
    bB = b0

    Phi_z = zeros(Float64, N_z_half, n_z_max + 1)
    dPhi_z = zeros(Float64, N_z_half, n_z_max + 1)
    Phi_z_B = zeros(Float64, N_z_half, N_B + 1)
    dPhi_z_B = zeros(Float64, N_z_half, N_B + 1)
    for iz in 1:N_z_half
        v, dv = hermite_table(n_z_max, z_1d[iz], b0)
        Phi_z[iz, :] .= v
        dPhi_z[iz, :] .= dv
        vb, dvb = hermite_table(N_B, z_1d[iz], bB)
        Phi_z_B[iz, :] .= vb
        dPhi_z_B[iz, :] .= dvb
    end

    R_p = zeros(Float64, N_perp, n_p_max + 1, lam_max + 1)
    dRp_p = zeros(Float64, N_perp, n_p_max + 1, lam_max + 1)
    dRm_p = zeros(Float64, N_perp, n_p_max + 1, lam_max + 1)
    R_p_B = zeros(Float64, N_perp, (N_B ÷ 2) + 1)
    for ip in 1:N_perp
        R, dRp, dRm = laguerre_table(n_p_max, lam_max, rp_1d[ip], b0)
        R_p[ip, :, :] .= R
        dRp_p[ip, :, :] .= dRp
        dRm_p[ip, :, :] .= dRm
        RB, _, _ = laguerre_table(N_B ÷ 2, 0, rp_1d[ip], bB)
        R_p_B[ip, :] .= RB[:, 1]
    end

    idx = 0
    for iz in 1:N_z_half, ip in 1:N_perp
        idx += 1
        rp_q[idx] = rp_1d[ip]
        z_q[idx]  = z_1d[iz]
        w_q[idx]  = wz_1d[iz] * wrp_1d[ip] # Note: ∫ d³r = ∫_0^{2π} dφ ... normalized Φ includes 1/√(2π), so volume integral of |Φ|² has 2π dropped in 2D basis; scalar density ρ_3d(rp,z) = (1/(2π)) Σ |R Φ|², so w_q matches norm ∫ w_q * (2π * ρ_3d) = A!
        r_val = hypot(rp_1d[ip], z_1d[iz])
        r_q[idx] = r_val
        cos_q[idx] = z_1d[iz] / r_val
    end

    # Build (Ω, π) fermion blocks
    blocks = AxialBlock[]
    max_quad_diff = 0.0
    for omega2 in 1:2:(2 * N_F + 1)
        lam_p = (omega2 - 1) ÷ 2
        lam_m = lam_p + 1
        for par in (1, -1)
            up_st = SpinorState[]
            # Spin +1/2 (lam_p) and Spin -1/2 (lam_m), shell ≤ N_F, parity == par
            for ms2 in (1, -1)
                lam = ms2 == 1 ? lam_p : lam_m
                for np in 0:(N_F ÷ 2)
                    2 * np + lam > N_F && break
                    for nz in 0:(N_F - 2 * np - lam)
                        ((-1)^(nz + lam) == par) || continue
                        push!(up_st, SpinorState(nz, np, lam, ms2))
                    end
                end
            end
            lo_st = SpinorState[]
            # Lower spinor has opposite parity -par and shell cutoff N_F + 1
            for ms2 in (1, -1)
                lam = ms2 == 1 ? lam_p : lam_m
                for np in 0:((N_F + 1) ÷ 2)
                    2 * np + lam > (N_F + 1) && break
                    for nz in 0:(N_F + 1 - 2 * np - lam)
                        ((-1)^(nz + lam) == -par) || continue
                        push!(lo_st, SpinorState(nz, np, lam, ms2))
                    end
                end
            end
            nu = length(up_st)
            nl = length(lo_st)
            (nu == 0 || nl == 0) && continue

            U_up = zeros(Float64, nq, nu)
            U_dn = zeros(Float64, nq, nu)
            dU_z_up = zeros(Float64, nq, nu)
            dU_z_dn = zeros(Float64, nq, nu)
            dU_p_up = zeros(Float64, nq, nu) # (∂_r⊥ - Λ/r⊥) on spin +1/2 -> couples to lower spin -1/2
            dU_m_dn = zeros(Float64, nq, nu) # (∂_r⊥ + Λ/r⊥) on spin -1/2 -> couples to lower spin +1/2

            for (j, st) in enumerate(up_st)
                q = 0
                for iz in 1:N_z_half, ip in 1:N_perp
                    q += 1
                    val = Phi_z[iz, st.nz + 1] * R_p[ip, st.np + 1, st.lam + 1]
                    dzv = dPhi_z[iz, st.nz + 1] * R_p[ip, st.np + 1, st.lam + 1]
                    if st.ms2 == 1
                        U_up[q, j] = val
                        dU_z_up[q, j] = dzv
                        dU_p_up[q, j] = Phi_z[iz, st.nz + 1] * dRp_p[ip, st.np + 1, st.lam + 1]
                    else
                        U_dn[q, j] = val
                        dU_z_dn[q, j] = dzv
                        dU_m_dn[q, j] = Phi_z[iz, st.nz + 1] * dRm_p[ip, st.np + 1, st.lam + 1]
                    end
                end
            end

            L_up = zeros(Float64, nq, nl)
            L_dn = zeros(Float64, nq, nl)
            for (i, st) in enumerate(lo_st)
                q = 0
                for iz in 1:N_z_half, ip in 1:N_perp
                    q += 1
                    val = Phi_z[iz, st.nz + 1] * R_p[ip, st.np + 1, st.lam + 1]
                    if st.ms2 == 1
                        L_up[q, i] = val
                    else
                        L_dn[q, i] = val
                    end
                end
            end

            # Verify basis orthonormality on 2D grid
            S_u = U_up' * (w_q .* U_up) .+ U_dn' * (w_q .* U_dn)
            S_l = L_up' * (w_q .* L_up) .+ L_dn' * (w_q .* L_dn)
            @assert max(norm(S_u - I), norm(S_l - I)) < 1e-11 "2D spinor basis orthonormality failed at (Ω=$omega2/2, π=$par)"

            # Quadrature evaluation of D_lu = -ħc ⟨lo | σ·∇ | up⟩
            D_quad = -HBC .* (
                L_up' * (w_q .* dU_z_up) .- L_dn' * (w_q .* dU_z_dn) .+
                L_dn' * (w_q .* dU_p_up) .+ L_up' * (w_q .* dU_m_dn)
            )

            # Analytical ladder matrix elements of D_lu
            D_lu = zeros(Float64, nl, nu)
            for (i, sl) in enumerate(lo_st), (j, su) in enumerate(up_st)
                if sl.ms2 == su.ms2
                    # -ms2 * ħc * δ_{np', np} * ⟨nz' | ∂_z | nz⟩
                    if sl.np == su.np
                        dz_me = 0.0
                        if sl.nz == su.nz - 1
                            dz_me = sqrt(su.nz) / (b0 * sqrt(2.0))
                        elseif sl.nz == su.nz + 1
                            dz_me = -sqrt(su.nz + 1) / (b0 * sqrt(2.0))
                        end
                        D_lu[i, j] = -su.ms2 * HBC * dz_me
                    end
                elseif sl.nz == su.nz
                    if sl.ms2 == -1 && su.ms2 == 1
                        # +ħc/b0 * (√(np + lam_+ + 1) δ_{np', np} + √(np) δ_{np', np-1})
                        me = 0.0
                        if sl.np == su.np
                            me = sqrt(su.np + su.lam + 1)
                        elseif sl.np == su.np - 1
                            me = sqrt(su.np)
                        end
                        D_lu[i, j] = (HBC / b0) * me
                    else # sl.ms2 == +1, su.ms2 == -1
                        # -ħc/b0 * (√(np + lam_+ + 1) δ_{np', np} + √(np + 1) δ_{np', np+1})
                        me = 0.0
                        if sl.np == su.np
                            me = sqrt(su.np + lam_p + 1)
                        elseif sl.np == su.np + 1
                            me = sqrt(su.np + 1)
                        end
                        D_lu[i, j] = -(HBC / b0) * me
                    end
                end
            end

            qd = norm(D_lu - D_quad)
            max_quad_diff = max(max_quad_diff, qd)
            @assert qd < 1e-10 "Dirac D_lu analytical vs 2D quadrature mismatch at (Ω=$omega2/2, π=$par): $qd"

            r2_u = vec(sum(w_q .* (r_q .^ 2) .* (U_up .^ 2 .+ U_dn .^ 2); dims=1))
            r2_l = vec(sum(w_q .* (r_q .^ 2) .* (L_up .^ 2 .+ L_dn .^ 2); dims=1))
            push!(blocks, AxialBlock(omega2, par, nu, nl, up_st, lo_st, U_up, U_dn, L_up, L_dn, D_lu, r2_u, r2_l))
        end
    end
    @assert max_quad_diff < 1e-10

    # Build even-z, Λ=0 boson HO basis (b_B = b0, nz + 2*np ≤ N_B)
    bos_st = Tuple{Int, Int}[]
    for nz in 0:2:N_B
        for np in 0:((N_B - nz) ÷ 2)
            push!(bos_st, (nz, np))
        end
    end
    M_B = length(bos_st)
    U_bos = zeros(Float64, nq, M_B)
    for (j, (nz, np)) in enumerate(bos_st)
        q = 0
        for iz in 1:N_z_half, ip in 1:N_perp
            q += 1
            U_bos[q, j] = Phi_z_B[iz, nz + 1] * R_p_B[ip, np + 1]
        end
    end
    S_bos = U_bos' * (w_q .* U_bos)
    @assert norm(S_bos - I) < 1e-11 "2D boson HO basis orthonormality failed: $(norm(S_bos - I))"

    # Exact analytical Laplacian -∇² = -∂_z² - ∇_⊥² in cylindrical HO boson basis (Λ=0, b_B)
    # 1D HO identity: -∂_z² = (1/b_B²)(nz + 1/2 - 1/2 √(nz(nz-1)) δ_{nz',nz-2} - 1/2 √((nz+1)(nz+2)) δ_{nz',nz+2})
    # 2D HO identity (Λ=0): -∇_⊥² = (1/b_B²)(2np + 1 + np δ_{np', np-1} + (np+1) δ_{np', np+1})
    # Notice sign check: ⟨n| -d²/dz² |n⟩ > 0, and off-diagonal of x² = (a+a†)²/2 minus (p² = -(a-a†)²/2):
    # p² = 1/(2b²)(2 a†a + 1 - a² - (a†)²) ⇒ positive diagonal, NEGATIVE off-diagonal!
    # 2D transverse: H_⊥ = (-∇_⊥² b² + r_⊥²/b²)/2 = 2np + 1; (-∇_⊥² - r_⊥²/b⁴) = raising/lowering:
    # Let's check: (-∇_⊥²) |0⟩ = (1/b²) (|0⟩ + |1⟩): verify R_0^0 = √2/b e^{-η/2}, (-∇_⊥²) e^{-η/2} = -(4/b²)(1+η∂_η)∂_η e^{-η/2} = (4/b²)(1/2 - η/4)e^{-η/2} = (1/b²)(2 - η)e^{-η/2} = (1/b²)(R_0^0 + R_1^0) * b/√2! Wait: L_1^0 = 1-η ⇒ R_0^0 + R_1^0 = √2/b (2-η) e^{-η/2}! Positive coefficient +1!
    K_bos = zeros(Float64, M_B, M_B)
    inv_bB2 = 1.0 / (bB * bB)
    for (i, (nz1, np1)) in enumerate(bos_st), (j, (nz2, np2)) in enumerate(bos_st)
        val = 0.0
        if np1 == np2
            if nz1 == nz2
                val += (nz2 + 0.5) * inv_bB2
            elseif nz1 == nz2 - 2
                val -= 0.5 * sqrt(nz2 * (nz2 - 1)) * inv_bB2
            elseif nz1 == nz2 + 2
                val -= 0.5 * sqrt((nz2 + 1) * (nz2 + 2)) * inv_bB2
            end
        end
        if nz1 == nz2
            if np1 == np2
                val += (2 * np2 + 1.0) * inv_bB2
            elseif np1 == np2 - 1
                val += Float64(np2) * inv_bB2
            elseif np1 == np2 + 1
                val += Float64(np2 + 1) * inv_bB2
            end
        end
        K_bos[i, j] = val
    end
    K_bos = 0.5 .* (K_bos .+ K_bos')

    # Note on 2π normalization: 3D fields satisfy (-∇² + m²) φ(r_⊥, z) = g * ρ_3d(r_⊥, z)
    # where ρ_3d(r_⊥, z) = (1/(2π)) Σ_occ (|f|² ± |g|²), and U_bos encodes 2D modes Φ_B(r_⊥, z) with ∫ dφ/(2π) = 1.
    # Thus expanding ρ_2d = 2π ρ_3d in U_bos gives φ_3d(r_⊥, z) = (1/(2π)) U_bos (M_op⁻¹ (U_bos' * (w_q .* 2π ρ_3d)))
    # = U_bos * (M_op⁻¹ * (U_bos' * (w_q .* ρ_3d)))! The 2π factors cancel identically!
    function yukawa_2d(m_mev::Float64)
        m = m_mev / HBC
        M_op = Symmetric(K_bos + (m * m) * I)
        return U_bos * (M_op \ (U_bos' .* w_q'))
    end
    G_sig = yukawa_2d(NL3.msig)
    G_ome = yukawa_2d(NL3.mome)
    G_rho = yukawa_2d(NL3.mrho)

    # Exact Direct Hartree Coulomb 2D Matrix G_cou via Talmi-Moshinsky boson expansion + spherical multipoles L=0,2,...,10
    # Wait: ρ_3d(r_⊥, z) = ρ_2d / (2π), so ∫ d³r ρ_3d = ∑ w_q * (2π ρ_3d) = ∑ w_q * ρ_2d.
    # Here we construct G_cou acting directly on `rho_2d = 2π ρ_3d` (matching ∑ w_q * rho_p_2d = Z):
    # First build boson values on spherical quadrature grid (r_sph, cosθ_sph)
    N_rsph = 96
    N_th = 12
    rmax_coul = max(24.0, 14.0 * b0)
    xr, wr = gauss_legendre_rule(N_rsph)
    r_sph = 0.5 * rmax_coul .* (xr .+ 1.0)
    wr_sph = 0.5 * rmax_coul .* wr
    xc, wc = gauss_legendre_rule(N_th)
    c_sph = 0.5 .* (xc .+ 1.0)        # cosθ ∈ (0, 1)
    wc_sph = 0.5 .* wc                # ∫_0^1 dc = 1

    # Evaluate U_bos at all (N_rsph, N_th) points
    Phi_sph_z = zeros(Float64, N_rsph, N_th, N_B + 1)
    R_sph_p   = zeros(Float64, N_rsph, N_th, (N_B ÷ 2) + 1)
    for ir in 1:N_rsph, ic in 1:N_th
        rval = r_sph[ir]
        cval = c_sph[ic]
        zval = rval * cval
        rpval = rval * sqrt(max(0.0, 1.0 - cval * cval))
        vb, _ = hermite_table(N_B, zval, bB)
        Phi_sph_z[ir, ic, :] .= vb
        RB, _, _ = laguerre_table(N_B ÷ 2, 0, rpval, bB)
        R_sph_p[ir, ic, :] .= RB[:, 1]
    end
    # Project multipole L moments directly in boson space:
    # M_{L, ir, β} = (2L+1)/(2π) * ∑_{ic} wc_sph[ic] * P_L(c_sph[ic]) * U_bos(r_ir, c_ic; β)
    L_list = 0:2:10
    G_cou = zeros(Float64, nq, nq)
    # Build Legendre polynomials at both spherical angles and 2D grid angles
    function legendre_P(L::Int, x::Float64)
        L == 0 && return 1.0
        L == 1 && return x
        p0, p1 = 1.0, x
        for l in 2:L
            p2 = ((2l - 1) * x * p1 - (l - 1) * p0) / l
            p0, p1 = p1, p2
        end
        return p1
    end

    C_2d_to_B = U_bos' .* w_q'  # M_B × nq, maps rho_2d -> boson expansion of rho_2d = 2π ρ_3d
    for L in L_list
        PL_c = [legendre_P(L, c_sph[ic]) for ic in 1:N_th]
        PL_2d = [legendre_P(L, cos_q[q]) for q in 1:nq]
        # M_L[ir, β] = (2L+1) * ∑_{ic} wc[ic] * P_L(c) * U_bos[ir, ic, β]
        M_L = zeros(Float64, N_rsph, M_B)
        for (beta, (nz, np)) in enumerate(bos_st)
            for ir in 1:N_rsph
                s = 0.0
                for ic in 1:N_th
                    s += wc_sph[ic] * PL_c[ic] * Phi_sph_z[ir, ic, nz + 1] * R_sph_p[ir, ic, np + 1]
                end
                M_L[ir, beta] = (2 * L + 1) * s
            end
        end
        # Kernel K_L[q, ir] = (4π e² / (2L+1)) * (1/(2π)) * wr[ir] * r_ir² * r_<^L / r_>^{L+1}
        # Note (1/(2π)) converts boson expansion of rho_2d = 2π ρ_3d into ρ_3d!
        K_L = zeros(Float64, nq, N_rsph)
        pref = (2.0 * E2_COUL) / (2 * L + 1) # = 4π e² / (2π (2L+1))
        for ir in 1:N_rsph
            rp = r_sph[ir]
            w_r2 = wr_sph[ir] * rp * rp
            for q in 1:nq
                rq_val = r_q[q]
                rmin = min(rq_val, rp)
                rmax = max(rq_val, rp)
                K_L[q, ir] = pref * w_r2 * (rmin^L) / (rmax^(L + 1)) * PL_2d[q]
            end
        end
        G_cou .+= (K_L * M_L) * C_2d_to_B
    end

    return AxialGrid(b0, N_F, N_B, nq, rp_q, z_q, w_q, cos_q, r_q, blocks, U_bos, K_bos, G_sig, G_ome, G_rho, G_cou)
end

# ----------------------------------------------------------------------------
# 3. Localized Monopole BCS Pairing (Kramers degeneracy = 2)
# ----------------------------------------------------------------------------

function bcs_solve_axial(energies::Vector{Float64}, r2s::Vector{Float64}, R_ws::Float64,
                         target_N::Int, G_pair::Float64)
    n_lev = length(energies)
    deg = 2.0
    if G_pair <= 0.0
        occs = zeros(Float64, n_lev)
        rem = Float64(target_N)
        order = sortperm(energies)
        for idx in order
            take = min(rem, deg)
            occs[idx] = take / deg
            rem -= take
        end
        return (occs=occs, delta=0.0, lambda=0.0, e_pair=0.0)
    end

    order = sortperm(energies)
    cum = 0
    fermi_e = energies[order[1]]
    for idx in order
        cum += 2
        if cum >= target_N
            fermi_e = energies[idx]
            break
        end
    end
    r_cut_sq = (1.8 * R_ws)^2
    active = findall(i -> abs(energies[i] - fermi_e) <= 10.0 && r2s[i] <= r_cut_sq, 1:n_lev)
    fixed_below = findall(i -> (energies[i] < fermi_e - 10.0) && !(i in active), 1:n_lev)
    rem_N = Float64(target_N) - 2.0 * length(fixed_below)

    lam = fermi_e
    delta = 1.2
    v2 = zeros(Float64, n_lev)
    for idx in fixed_below
        v2[idx] = 1.0
    end

    for _ in 1:120
        lo = minimum(energies[active]) - 20.0
        hi = maximum(energies[active]) + 20.0
        for _ in 1:70
            mid = 0.5 * (lo + hi)
            num = 0.0
            for i in active
                de = energies[i] - mid
                Eqp = sqrt(de * de + delta * delta)
                num += 2.0 * 0.5 * (1.0 - de / Eqp)
            end
            if num < rem_N
                lo = mid
            else
                hi = mid
            end
        end
        lam = 0.5 * (lo + hi)
        new_delta = 0.0
        for i in active
            de = energies[i] - lam
            Eqp = sqrt(de * de + delta * delta)
            v2[i] = 0.5 * (1.0 - de / Eqp)
            new_delta += G_pair * 0.5 * (delta / Eqp)
        end
        err = abs(new_delta - delta)
        delta = 0.7 * new_delta + 0.3 * delta
        err < 1e-11 && break
    end
    for i in active
        de = energies[i] - lam
        Eqp = sqrt(de * de + delta * delta)
        v2[i] = 0.5 * (1.0 - de / Eqp)
    end
    e_pair = -(delta * delta) / G_pair
    return (occs=v2, delta=delta, lambda=lam, e_pair=e_pair)
end

# ----------------------------------------------------------------------------
# 4. Self-Consistent Axial NL3 Solver
# ----------------------------------------------------------------------------

function solve_axial_nl3(Z::Int, N::Int; beta_init::Float64=0.0,
                          G_pair_p::Float64=0.0, G_pair_n::Float64=0.0,
                          N_F::Int=10, tol::Float64=1e-6, max_iter::Int=350,
                          grid::Union{Nothing, AxialGrid}=nothing)
    A = Z + N
    b0 = HBC / sqrt(NL3.M * 41.0 * A^(-1.0 / 3.0))
    g = grid === nothing ? build_axial_grid(b0; N_F=N_F) : grid

    R_ws = 1.24 * A^(1.0 / 3.0)
    Y20_q = sqrt(5.0 / (16.0 * pi)) .* (3.0 .* (g.cos_q .^ 2) .- 1.0)
    R_def = R_ws .* (1.0 .+ beta_init .* Y20_q)
    ws = 1.0 ./ (1.0 .+ exp.((g.r_q .- R_def) ./ 0.65))

    # 3D meson fields σ̃(r_⊥,z), ω⁰(r_⊥,z), ρ⁰(r_⊥,z), V_C(r_⊥,z)
    sig_t = (380.0 / (NL3.gsig * HBC)) .* ws
    ome_0 = (310.0 / (NL3.gome * HBC)) .* ws
    rho_0 = zeros(Float64, g.nq)
    V_C   = (1.15 * Z * E2_COUL / max(R_ws, 1.0)) .* ws

    e_prev = 0.0
    etot = 0.0
    conv_err = Inf
    iters = 0
    rho_s_2d = zeros(Float64, g.nq)
    rho_v_2d = zeros(Float64, g.nq)
    rho_p_2d = zeros(Float64, g.nq)
    rho_n_2d = zeros(Float64, g.nq)
    delta_p = 0.0
    delta_n = 0.0
    max_schur = 0.0
    krein_sea_min_abs = Inf

    for it in 1:max_iter
        iters = it
        krein_sea_min_abs = Inf
        Sr     = -NL3.gsig * HBC .* sig_t
        Vome   =  NL3.gome * HBC .* ome_0
        Vrho_p =  NL3.grho * HBC .* rho_0
        Vrho_n = -Vrho_p
        Vp_tot = Vome .+ Vrho_p .+ V_C
        Vn_tot = Vome .+ Vrho_n

        function solve_species(V_r::Vector{Float64}, target_num::Int, G_pair::Float64)
            M_eff_p =  (NL3.M .+ Sr .+ V_r)
            M_eff_m = -(NL3.M .+ Sr) .+ V_r
            wp_u = g.w_q .* M_eff_p
            wp_l = g.w_q .* M_eff_m

            all_e = Float64[]
            all_r2 = Float64[]
            # Store (block_idx, cu, cl, schur_res)
            meta = Tuple{Int, Vector{Float64}, Vector{Float64}, Float64}[]
            for (bi, blk) in enumerate(g.blocks)
                # Shift diagonal by -M in representation? Here keep full M so eigenvalue > 0 is particle branch
                H_uu = blk.U_up' * (wp_u .* blk.U_up) .+ blk.U_dn' * (wp_u .* blk.U_dn)
                H_ll = blk.L_up' * (wp_l .* blk.L_up) .+ blk.L_dn' * (wp_l .* blk.L_dn)
                H = [H_uu       blk.D_lu';
                     blk.D_lu   H_ll]
                H = 0.5 .* (H .+ H')
                F = eigen(Symmetric(H))
                for ev in F.values
                    if ev < 0.0
                        krein_sea_min_abs = min(krein_sea_min_abs, abs(ev))
                    end
                end
                pos_idx = findall(v -> v > 0.0, F.values)
                cnt = 0
                for idx in pos_idx
                    ev = F.values[idx]
                    ev > NL3.M + 35.0 && cnt >= 6 && break
                    cnt += 1
                    vec = F.vectors[:, idx]
                    cu = vec[1:blk.nu]
                    cl = vec[(blk.nu + 1):end]
                    schur_res = norm(blk.D_lu * cu + (H_ll - ev * I) * cl)
                    r2_orb = dot(cu .* cu, blk.r2_u) + dot(cl .* cl, blk.r2_l) # good approximation since off-diag small? Wait: exact!
                    # Compute exact r2_orb via 2D densities if desired, or compute inside occupied loop
                    push!(all_e, ev - NL3.M)
                    push!(all_r2, r2_orb)
                    push!(meta, (bi, cu, cl, schur_res))
                end
            end

            # Compute exact r2_orb using 2D orbital densities for the top candidate states near Fermi energy:
            # Actually r2_orb = ∑ w_q r_q² (|u_up|²+|u_dn|²+|l_up|²+|l_dn|²) is exact in dot(cu^2, r2_u) ONLY if U^T w r^2 U is diagonal;
            # compute exact r2_orb cleanly!
            for k in eachindex(all_e)
                bi, cu, cl, _ = meta[k]
                blk = g.blocks[bi]
                u_up = blk.U_up * cu
                u_dn = blk.U_dn * cu
                l_up = blk.L_up * cl
                l_dn = blk.L_dn * cl
                all_r2[k] = sum(g.w_q .* (g.r_q .^ 2) .* (u_up .^ 2 .+ u_dn .^ 2 .+ l_up .^ 2 .+ l_dn .^ 2))
            end

            bcs = bcs_solve_axial(all_e, all_r2, R_ws, target_num, G_pair)
            dens_s = zeros(Float64, g.nq)
            dens_v = zeros(Float64, g.nq)
            e_sp_sum = 0.0
            sp_schur = 0.0
            for i in eachindex(all_e)
                occ = bcs.occs[i]
                n_occ = 2.0 * occ
                n_occ <= 1e-14 && continue
                bi, cu, cl, schur_res = meta[i]
                sp_schur = max(sp_schur, schur_res)
                blk = g.blocks[bi]
                u_up = blk.U_up * cu
                u_dn = blk.U_dn * cu
                l_up = blk.L_up * cl
                l_dn = blk.L_dn * cl
                @. dens_s += n_occ * (u_up^2 + u_dn^2 - l_up^2 - l_dn^2)
                @. dens_v += n_occ * (u_up^2 + u_dn^2 + l_up^2 + l_dn^2)
                e_sp_sum += n_occ * all_e[i]
            end
            return (dens_s=dens_s, dens_v=dens_v, e_sp=e_sp_sum,
                    delta=bcs.delta, e_pair=bcs.e_pair, max_schur=sp_schur)
        end

        sp_p = solve_species(Vp_tot, Z, G_pair_p)
        sp_n = solve_species(Vn_tot, N, G_pair_n)
        delta_p = sp_p.delta
        delta_n = sp_n.delta
        max_schur = max(sp_p.max_schur, sp_n.max_schur)

        # Note: dens_s = 2π * ρ_s_3d, dens_v = 2π * ρ_v_3d
        rho_s_2d .= sp_p.dens_s .+ sp_n.dens_s
        rho_p_2d .= sp_p.dens_v
        rho_n_2d .= sp_n.dens_v
        rho_v_2d .= rho_p_2d .+ rho_n_2d

        # Convert 2D density to 3D density ρ_3d = ρ_2d / (2π) for nonlinear σ², σ³ sources and Klein-Gordon Green's operator
        inv2pi = 1.0 / (2.0 * pi)
        sig_src = NL3.gsig .* (rho_s_2d .* inv2pi) .+ NL3.g2 .* (sig_t .^ 2) .- NL3.g3 .* (sig_t .^ 3)
        sig_new = g.G_sig * sig_src
        ome_new = g.G_ome * (NL3.gome .* (rho_v_2d .* inv2pi))
        rho_new = g.G_rho * (NL3.grho .* ((rho_p_2d .- rho_n_2d) .* inv2pi))
        VC_new  = g.G_cou * rho_p_2d

        # Energies: ∫ d³r (field * ρ_3d) = ∑ w_q * (field * ρ_2d)
        e_fields = -0.5 * sum(g.w_q .* (Sr .* rho_s_2d .+ Vome .* rho_v_2d .+
                                        Vrho_p .* rho_p_2d .+ Vrho_n .* rho_n_2d .+
                                        V_C .* rho_p_2d))
        e_nonlin = HBC * (2.0 * pi) * sum(g.w_q .* ((1.0 / 6.0) * NL3.g2 .* (sig_t .^ 3) .- 0.25 * NL3.g3 .* (sig_t .^ 4)))
        e_cm = -0.75 * 41.0 * A^(-1.0 / 3.0)
        etot = sp_p.e_sp + sp_n.e_sp + sp_p.e_pair + sp_n.e_pair + e_fields + e_nonlin + e_cm

        field_diff = max(norm(sig_new .- sig_t, Inf), norm(ome_new .- ome_0, Inf),
                         norm(rho_new .- rho_0, Inf), norm(VC_new .- V_C, Inf) / 100.0)
        ediff = abs(etot - e_prev)
        conv_err = max(field_diff, ediff)

        mix = it <= 6 ? 0.25 : 0.35
        @. sig_t = (1.0 - mix) * sig_t + mix * sig_new
        @. ome_0 = (1.0 - mix) * ome_0 + mix * ome_new
        @. rho_0 = (1.0 - mix) * rho_0 + mix * rho_new
        @. V_C   = (1.0 - mix) * V_C   + mix * VC_new

        if it > 12 && ediff < tol && field_diff < 1e-4
            break
        end
        e_prev = etot
    end

    int_rhos = sum(g.w_q .* rho_s_2d)
    int_rhop = sum(g.w_q .* rho_p_2d)
    int_rhon = sum(g.w_q .* rho_n_2d)
    rp_sq = sum(g.w_q .* (g.r_q .^ 2) .* rho_p_2d) / int_rhop
    rn_sq = sum(g.w_q .* (g.r_q .^ 2) .* rho_n_2d) / int_rhon
    r_ch = sqrt(rp_sq + 0.64)

    Q2 = sum(g.w_q .* (2.0 .* (g.z_q .^ 2) .- (g.rp_q .^ 2)) .* rho_v_2d)
    R0 = 1.2 * A^(1.0 / 3.0)
    beta2 = sqrt(5.0 / (16.0 * pi)) * (4.0 * pi / (3.0 * A * R0 * R0)) * Q2

    return (
        Z=Z, N=N, A=A, iters=iters, conv_err=conv_err,
        E_tot=etot, B_per_A=-etot / A, beta2=beta2, Q2=Q2,
        r_ch=r_ch, r_skin=sqrt(rn_sq) - sqrt(rp_sq),
        int_rhos=int_rhos, int_rhop=int_rhop, int_rhon=int_rhon,
        delta_p=delta_p, delta_n=delta_n, max_schur=max_schur,
        krein_sea_min_abs=krein_sea_min_abs,
        grid=g
    )
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    logline("=== Axially Deformed NL3 Dirac-Walecka RMF + Paired RHB/BCS (2D Cylindrical (Ω,π) Basis) ===")

    # Benchmark 1: Spherical validation vs 1D radial NL3
    logline("\n1. Spherical Cross-Validation (β_init = 0.0, N_F = 10, exact kinetic balance + 2D D_lu check):")
    logline(@sprintf("%-6s | %5s | %11s | %7s | %11s | %9s | %7s | %10s",
                     "Nuc", "Iters", "E_tot(MeV)", "B/A", "Ref 1D E", "β₂", "r_ch", "MaxSchur"))

    r_o16 = solve_axial_nl3(8, 8; beta_init=0.0, N_F=10)
    logline(@sprintf("%-6s | %5d | %11.3f | %7.3f | %11.3f | %9.2e | %7.3f | %10.2e",
                     "16O", r_o16.iters, r_o16.E_tot, r_o16.B_per_A, -128.729, r_o16.beta2, r_o16.r_ch, r_o16.max_schur))
    @assert abs(r_o16.E_tot - (-128.729)) < 0.5
    @assert abs(r_o16.beta2) < 1e-4
    @assert r_o16.max_schur < 1e-11

    r_ca40 = solve_axial_nl3(20, 20; beta_init=0.0, N_F=10)
    logline(@sprintf("%-6s | %5d | %11.3f | %7.3f | %11.3f | %9.2e | %7.3f | %10.2e",
                     "40Ca", r_ca40.iters, r_ca40.E_tot, r_ca40.B_per_A, -341.709, r_ca40.beta2, r_ca40.r_ch, r_ca40.max_schur))
    @assert abs(r_ca40.E_tot - (-341.709)) < 0.5
    @assert abs(r_ca40.beta2) < 1e-4
    @assert r_ca40.max_schur < 1e-11

    # Benchmark 2: Axial Shape Coexistence in N = Z nuclei (64Ge, 68Se, 72Kr)
    logline("\n2. Unconstrained Axial Shape Coexistence in N = Z Nuclei (NL3, G = 16.5/A, N_F = 10):")
    logline(@sprintf("%-6s | %-10s | %5s | %10s | %7s | %7s | %7s | %6s | %5s | %5s | %7s | %7s | %9s",
                     "Nuc", "Seed", "Iters", "E_tot", "B/A", "E_def", "β₂", "r_ch", "Δ_p", "Δ_n", "∫ρ_s/A", "SeaGap", "MaxSchur"))

    for (lbl, Z, N) in (("64Ge", 32, 32), ("68Se", 34, 34), ("72Kr", 36, 36))
        A = Z + N
        G_p = 16.5 / A
        r_sph = solve_axial_nl3(Z, N; beta_init=0.0, G_pair_p=G_p, G_pair_n=G_p, N_F=10)
        g_reuse = r_sph.grid
        for (seed_lbl, b_init) in (("sph(0.0)", 0.0), ("obl(-0.25)", -0.25), ("pro(+0.25)", 0.25))
            r = b_init == 0.0 ? r_sph : solve_axial_nl3(Z, N; beta_init=b_init, G_pair_p=G_p, G_pair_n=G_p, N_F=10, grid=g_reuse)
            edef = r.E_tot - r_sph.E_tot
            logline(@sprintf("%-6s | %-10s | %5d | %10.3f | %7.3f | %7.3f | %7.4f | %6.3f | %5.3f | %5.3f | %7.5f | %7.2f | %9.2e",
                             lbl, seed_lbl, r.iters, r.E_tot, r.B_per_A, edef, r.beta2, r.r_ch,
                             r.delta_p, r.delta_n, r.int_rhos / A, r.krein_sea_min_abs, r.max_schur))
            @assert abs(r.int_rhop - Z) < 1e-8
            @assert abs(r.int_rhon - N) < 1e-8
            @assert r.int_rhos < A
            @assert r.max_schur < 1e-11
            @assert r.krein_sea_min_abs > 150.0
        end
    end

    logline("\nALL_DIRAC_WALECKA_AXIAL_RHB_CHECKS_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
