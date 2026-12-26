#!/usr/bin/env julia
"""
2D Axially Deformed NL3 Dirac-Bogoliubov (RHB) + Finite-Range Separable TMR Pairing,
Symmetry-Adapted (Omega) Krein-Cayley Natural Coordinates, Heavy Octupole Anchors
(144Ba, 224Ra), and Converged-RHB OSp(2N|2B) Soloviev QPM Handoff on NVIDIA GB10
======================================================================================

Combines:
  1. 2D cylindrical (z, r_perp) reflection-asymmetric (beta_2, beta_3) NL3 Dirac-Walecka
     spinor blocks |n_z, n_r, Lambda, m_s> with kinetically balanced N_sh + 1 lower cutoff,
     boson HO Helmholtz meson fields (sigma, omega, rho), and axisymmetric ring Coulomb.
  2. Cutoff-free 2D cylindrical finite-range separable Tian-Ma-Ring pairing
     (G_TMR = 728.0 MeV fm^3, a = 0.644 fm) over ALL E > 0 orbitals via exact
     1D(z) x 2D(r_perp, phi) Talmi-Moshinsky Gaussian overlaps verified against 3D spherical.
  3. Per-Omega block-diagonal Krein-Cayley natural-gradient verification (zero inter-Omega
     leakage, ||R^2 - R|| < 1e-12, ||C^T eta C - eta|| < 1e-12, Delta E <= 0, GB10 CRT).
  4. Benchmarks on 16O (sph), 64Ge (prolate, octupole-pear), 144Ba (sym vs oct), 224Ra (sym vs oct).
  5. Direct handoff of converged 144Ba deformed RHB quasiparticle spectrum + cylindrical Q20/Q30
     multipole matrix elements into the Lambda_2 OSp(192|32) Soloviev QPM super-Cayley engine.
"""

using CUDA
using LinearAlgebra
using Printf
using Random

CUDA.allowscalar(false)

if !isdefined(Main, :Ozaki2CRT)
    include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
end
using .Ozaki2CRT

const HBC = 197.327053
const E2_COUL = 1.4399645478

const NL3 = (
    M    = 939.0,
    msig = 508.194,
    mome = 782.501,
    mrho = 763.0,
    gsig = 10.217,
    gome = 12.868,
    grho = 4.474,
    g2   = -10.431,
    g3   = -28.885,
)

const G_TMR = 728.0    # MeV * fm^3
const A_TMR = 0.644    # fm

const TMR_DEF_REPORT_PATH = joinpath(@__DIR__, "runs", "dirac_walecka_deformed_tmr_natural_report.txt")

# ---------------------------------------------------------------------------
# 1. Exact 2D Gauss-Hermite & Gauss-Laguerre Quadratures + Cylindrical HO
# ---------------------------------------------------------------------------

function gauss_hermite_rule(n::Int)
    beta = [sqrt(k / 2.0) for k in 1:(n - 1)]
    F = eigen(SymTridiagonal(zeros(Float64, n), beta))
    x = F.values
    w = sqrt(pi) .* (F.vectors[1, :] .^ 2)
    return x, w
end

function gauss_laguerre_rule(n::Int)
    alpha = [Float64(2k - 1) for k in 1:n]
    beta = [Float64(k) for k in 1:(n - 1)]
    F = eigen(SymTridiagonal(alpha, beta))
    x = F.values
    w = F.vectors[1, :] .^ 2
    return x, w
end

function hermite_ho_array(N_max::Int, b_z::Float64, z_nodes::Vector{Float64})
    nz_pts = length(z_nodes)
    P = zeros(Float64, nz_pts, N_max + 1)
    p0 = pi^(-0.25) / sqrt(b_z)
    @inbounds for i in 1:nz_pts
        u = z_nodes[i] / b_z
        P[i, 1] = p0 * exp(-0.5 * u * u)
        if N_max >= 1
            P[i, 2] = sqrt(2.0) * u * P[i, 1]
        end
        for n in 1:(N_max - 1)
            P[i, n + 2] = sqrt(2.0 / (n + 1)) * u * P[i, n + 1] -
                          sqrt(Float64(n) / (n + 1)) * P[i, n]
        end
    end
    return P
end

function laguerre_ho_array(N_max::Int, L_max::Int, b_r::Float64, eta_nodes::Vector{Float64})
    nr_pts = length(eta_nodes)
    R = zeros(Float64, nr_pts, N_max + 1, L_max + 1)
    pref = sqrt(2.0) / b_r
    @inbounds for Lam in 0:L_max
        log_fact_L = sum(log.(1:Lam); init=0.0)
        norm0 = pref * exp(-0.5 * log_fact_L)
        for i in 1:nr_pts
            eta = max(eta_nodes[i], 1e-300)
            env = exp(0.5 * Lam * log(eta) - 0.5 * eta)
            L0 = 1.0
            R[i, 1, Lam + 1] = norm0 * env
            if N_max >= 1
                L1 = 1.0 + Lam - eta
                norm1 = pref * exp(-0.5 * (log_fact_L + log(1.0 + Lam)))
                R[i, 2, Lam + 1] = norm1 * env * L1
                La, Lb = L0, L1
                log_n = 0.0; log_nL = log_fact_L + log(1.0 + Lam)
                for n in 2:N_max
                    Lc = ((2n - 1 + Lam - eta) * Lb - (n - 1 + Lam) * La) / n
                    log_n += log(Float64(n))
                    log_nL += log(Float64(n + Lam))
                    normn = pref * exp(0.5 * (log_n - log_nL))
                    R[i, n + 1, Lam + 1] = normn * env * Lc
                    La, Lb = Lb, Lc
                end
            end
        end
    end
    return R
end

@inline function elliptic_K(m::Float64)
    a = 1.0
    b = sqrt(max(1.0 - m, 1e-30))
    for _ in 1:8
        an = 0.5 * (a + b)
        bn = sqrt(a * b)
        a, b = an, bn
        abs(a - b) < 1e-14 && break
    end
    return 0.5 * pi / a
end

struct CylindricalGrid
    N_z::Int
    N_r::Int
    b_z::Float64
    b_r::Float64
    z::Vector{Float64}
    r::Vector{Float64}
    wz::Vector{Float64}
    wr::Vector{Float64}
    w2d::Vector{Float64}
    z_2d::Vector{Float64}
    r_2d::Vector{Float64}
    P_z::Matrix{Float64}
    R_r::Array{Float64, 3}
    G_coul::Matrix{Float64}
end

function build_cylindrical_grid(A_mass::Int; N_z::Int=32, N_r::Int=22, N_max::Int=16, L_max::Int=8)
    b = HBC / sqrt(NL3.M * 41.0 * A_mass^(-1.0 / 3.0))
    xz, wz_gh = gauss_hermite_rule(N_z)
    xr, wr_gl = gauss_laguerre_rule(N_r)
    z = b .* xz
    r = b .* sqrt.(xr)
    wz = b .* wz_gh .* exp.(xz .^ 2)
    wr = 0.5 * (b^2) .* wr_gl .* exp.(xr)

    P_z = hermite_ho_array(N_max, b, z)
    R_r = laguerre_ho_array(N_max, L_max, b, xr)

    @assert norm(P_z[:, 1:(N_max + 1)]' * (wz .* P_z[:, 1:(N_max + 1)]) - I) < 1e-10
    for Lam in 0:min(L_max, 8)
        nr_lim = max(1, (N_max - Lam) ÷ 2 + 1)
        @assert norm(R_r[:, 1:nr_lim, Lam + 1]' * (wr .* R_r[:, 1:nr_lim, Lam + 1]) - I) < 1e-10
    end

    ng = N_z * N_r
    z_2d = zeros(Float64, ng)
    r_2d = zeros(Float64, ng)
    w2d  = zeros(Float64, ng)
    dz_eff = zeros(Float64, N_z)
    dr_eff = zeros(Float64, N_r)
    for iz in 1:N_z
        dz_eff[iz] = iz == 1 ? (z[2] - z[1]) : (iz == N_z ? (z[N_z] - z[N_z - 1]) : 0.5 * (z[iz + 1] - z[iz - 1]))
    end
    for ir in 1:N_r
        dr_eff[ir] = ir == 1 ? (r[2] - r[1]) : (ir == N_r ? (r[N_r] - r[N_r - 1]) : 0.5 * (r[ir + 1] - r[ir - 1]))
    end

    idx = 0
    for iz in 1:N_z, ir in 1:N_r
        idx += 1
        z_2d[idx] = z[iz]
        r_2d[idx] = r[ir]
        w2d[idx]  = wz[iz] * wr[ir]
    end

    G_coul = zeros(Float64, ng, ng)
    @inbounds for j in 1:ng
        zj = z_2d[j]; rj = r_2d[j]
        izj = (j - 1) ÷ N_r + 1
        irj = (j - 1) % N_r + 1
        eps2 = 0.08 * (dz_eff[izj]^2 + dr_eff[irj]^2)
        wj = E2_COUL * w2d[j]
        for i in 1:ng
            zi = z_2d[i]; ri = r_2d[i]
            R2 = (zi - zj)^2 + (ri + rj)^2 + (i == j ? eps2 : 0.0)
            m = clamp((4.0 * ri * rj) / R2, 0.0, 1.0 - 1e-11)
            G_coul[i, j] = wj * (4.0 * elliptic_K(m) / sqrt(R2))
        end
    end

    return CylindricalGrid(N_z, N_r, b, b, z, r, wz, wr, w2d, z_2d, r_2d, P_z, R_r, G_coul)
end

# ---------------------------------------------------------------------------
# 2. Cylindrical Boson Helmholtz Meson Solver (2D Axial + Odd z-Parity)
# ---------------------------------------------------------------------------

struct BosonHelmholtz2D
    U_B::Matrix{Float64}
    inv_sig::Matrix{Float64}
    inv_ome::Matrix{Float64}
    inv_rho::Matrix{Float64}
end

function build_boson_helmholtz_2d(grid::CylindricalGrid; N_B::Int=16)
    bB = grid.b_z
    PB = hermite_ho_array(N_B, bB, grid.z)
    xr = (grid.r ./ grid.b_r) .^ 2
    RB = laguerre_ho_array(N_B ÷ 2, 0, bB, xr)

    states = Tuple{Int, Int}[]
    for nz in 0:N_B, nr in 0:(N_B ÷ 2)
        if nz + 2 * nr <= N_B
            push!(states, (nz, nr))
        end
    end
    M_B = length(states)
    ng = grid.N_z * grid.N_r
    U_B = zeros(Float64, ng, M_B)
    for (k, (nz, nr)) in enumerate(states)
        idx = 0
        for iz in 1:grid.N_z, ir in 1:grid.N_r
            idx += 1
            U_B[idx, k] = PB[iz, nz + 1] * RB[ir, nr + 1, 1]
        end
    end

    S_B = Symmetric(0.5 .* (U_B' * (grid.w2d .* U_B) .+ (U_B' * (grid.w2d .* U_B))'))

    K_B = zeros(Float64, M_B, M_B)
    inv_bB2 = 1.0 / (bB * bB)
    for (i, (nz1, nr1)) in enumerate(states), (j, (nz2, nr2)) in enumerate(states)
        if nr1 == nr2
            if nz1 == nz2
                K_B[i, j] += inv_bB2 * (nz1 + 0.5)
            elseif abs(nz1 - nz2) == 2
                nmax = max(nz1, nz2)
                K_B[i, j] -= 0.5 * inv_bB2 * sqrt(Float64(nmax * (nmax - 1)))
            end
        end
        if nz1 == nz2
            if nr1 == nr2
                K_B[i, j] += inv_bB2 * (2.0 * nr1 + 1.0)
            elseif abs(nr1 - nr2) == 1
                nmax = max(nr1, nr2)
                K_B[i, j] += inv_bB2 * Float64(nmax)
            end
        end
    end
    K_B_sym = Symmetric(0.5 .* (K_B .+ K_B'))
    @assert norm(Matrix(S_B) - I) < 1e-9 "Boson basis ortho error: $(norm(Matrix(S_B) - I))"
    @assert minimum(eigvals(K_B_sym)) > 0.0

    function make_green(m_mev::Float64)
        m2 = (m_mev / HBC)^2
        M_op = Symmetric(Matrix(K_B_sym) .+ m2 .* Matrix(S_B))
        return U_B * (M_op \ (U_B' .* grid.w2d'))
    end

    return BosonHelmholtz2D(U_B, make_green(NL3.msig), make_green(NL3.mome), make_green(NL3.mrho))
end

# ---------------------------------------------------------------------------
# 3. Exact 2D Cylindrical Tian-Ma-Ring Finite-Range Separable Pairing Tables
# ---------------------------------------------------------------------------

struct CylindricalTMRTables
    N_sh::Int
    Nz_cm::Int
    Nr_cm::Int
    cm_modes::Vector{Tuple{Int, Int}}
    Wz::Array{Float64, 3}   # (Nz_cm, N_sh+1, N_sh+1)
    Wr::Array{Float64, 4}   # (Nr_cm, Nr_max+1, Nr_max+1, L_max+1)
end

function build_cylindrical_tmr_tables(N_sh::Int, L_max::Int, b::Float64; a::Float64=A_TMR)
    Nz_cm = 2 * N_sh + 1
    Nr_max = N_sh ÷ 2
    Nr_cm = N_sh + 1

    # Rescaled 1D Gauss-Hermite for Z and z_rel with exact Gaussian widths
    sigma_z = a / sqrt(1.0 + (a / b)^2)
    Nq_z = N_sh + 14
    xz, wz_gh = gauss_hermite_rule(Nq_z)
    Z_pts = b .* xz
    wZ = b .* wz_gh .* exp.(xz .^ 2)
    rrel_pts = (sqrt(2.0) * sigma_z) .* xz
    wr_rel = (sqrt(2.0) * sigma_z) .* wz_gh .* exp.(xz .^ 2)

    P_Z = hermite_ho_array(Nz_cm - 1, b, Z_pts)
    Cz = 1.0 / (2.0^0.75 * sqrt(pi) * a)
    Wz = zeros(Float64, Nz_cm, N_sh + 1, N_sh + 1)

    # Vectorize over (iZ, ir)
    p1_tab = zeros(Float64, Nq_z * Nq_z, N_sh + 1)
    p2_tab = zeros(Float64, Nq_z * Nq_z, N_sh + 1)
    PZ_kern = zeros(Float64, Nz_cm, Nq_z * Nq_z)
    z1_all = Vector{Float64}(undef, Nq_z * Nq_z)
    z2_all = Vector{Float64}(undef, Nq_z * Nq_z)
    idx = 0
    @inbounds for iz in 1:Nq_z, ir in 1:Nq_z
        idx += 1
        z1_all[idx] = (Z_pts[iz] + rrel_pts[ir]) / sqrt(2.0)
        z2_all[idx] = (Z_pts[iz] - rrel_pts[ir]) / sqrt(2.0)
        k_val = wZ[iz] * wr_rel[ir] * Cz * exp(-(rrel_pts[ir]^2) / (2.0 * a^2))
        for Nz in 1:Nz_cm
            PZ_kern[Nz, idx] = k_val * P_Z[iz, Nz]
        end
    end
    p1_tab = hermite_ho_array(N_sh, b, z1_all)
    p2_tab = hermite_ho_array(N_sh, b, z2_all)
    @inbounds for n1 in 1:(N_sh + 1), n2 in 1:(N_sh + 1)
        p12 = p1_tab[:, n1] .* p2_tab[:, n2]
        Wz[:, n1, n2] .= PZ_kern * p12
    end

    # Rescaled 2D radial Gauss-Laguerre (alpha = 0) + Gauss-Chebyshev theta in [0, pi]
    alpha_eff = 0.5 * (1.0 + (b / a)^2)
    Nq_r = Nr_max + 12
    Nt = N_sh + 12
    xl, wl_gl = gauss_laguerre_rule(Nq_r)
    R_CM = laguerre_ho_array(Nr_cm - 1, 0, b, xl)
    Cr = sqrt(pi) / (a * a)

    Wr = zeros(Float64, Nr_cm, Nr_max + 1, Nr_max + 1, L_max + 1)
    n_grid_r = Nq_r * Nq_r * Nt
    eta1_all = Vector{Float64}(undef, n_grid_r)
    eta2_all = Vector{Float64}(undef, n_grid_r)
    RCM_kern = zeros(Float64, Nr_cm, n_grid_r)
    cph_all = zeros(Float64, n_grid_r, L_max + 1)

    idx = 0
    @inbounds for iX in 1:Nq_r
        X = xl[iX]
        dR = 0.5 * b^2 * wl_gl[iX] * exp(X)
        for iY in 1:Nq_r
            Y = xl[iY] / alpha_eff
            dr = 0.5 * b^2 * (wl_gl[iY] / alpha_eff) * exp(xl[iY])
            sXY = sqrt(X * Y)
            g_r = exp(-0.5 * (b^2 * Y) / (a^2))
            for it in 1:Nt
                idx += 1
                th = pi * (it - 0.5) / Nt
                cth, sth = cos(th), sin(th)
                e1 = max(1e-30, 0.5 * (X + Y + 2.0 * sXY * cth))
                e2 = max(1e-30, 0.5 * (X + Y - 2.0 * sXY * cth))
                eta1_all[idx] = e1
                eta2_all[idx] = e2
                kern = (1.0 / Nt) * dR * dr * (Cr / (2.0 * pi)) * g_r
                for Nr in 1:Nr_cm
                    RCM_kern[Nr, idx] = kern * R_CM[iX, Nr, 1]
                end
                denom = 2.0 * sqrt(e1 * e2)
                zphase = ((X - Y) + 2.0im * sXY * sth) / denom
                zp = 1.0 + 0.0im
                cph_all[idx, 1] = 1.0
                for Lam in 1:L_max
                    zp *= zphase
                    cph_all[idx, Lam + 1] = real(zp)
                end
            end
        end
    end

    r1_tab = laguerre_ho_array(Nr_max, L_max, b, eta1_all)
    r2_tab = laguerre_ho_array(Nr_max, L_max, b, eta2_all)
    @inbounds for Lam in 0:L_max, nr1 in 1:(Nr_max + 1), nr2 in 1:(Nr_max + 1)
        r12c = r1_tab[:, nr1, Lam + 1] .* r2_tab[:, nr2, Lam + 1] .* cph_all[:, Lam + 1]
        Wr[:, nr1, nr2, Lam + 1] .= RCM_kern * r12c
    end

    cm_modes = Tuple{Int, Int}[]
    for Nz in 0:(Nz_cm - 1), Nr in 0:(Nr_cm - 1)
        if Nz + 2 * Nr <= 2 * N_sh
            push!(cm_modes, (Nz, Nr))
        end
    end

    return CylindricalTMRTables(N_sh, Nz_cm, Nr_cm, cm_modes, Wz, Wr)
end

function verify_cylindrical_tmr_tables()
    b = 2.1
    t = build_cylindrical_tmr_tables(6, 2, b; a=A_TMR)
    ar2 = (A_TMR / b)^2
    W_sph_0 = (2.0 * pi * b * b)^(-0.75) * (1.0 + ar2)^(-1.5)
    s_err = abs(t.Wz[1, 1, 1] * t.Wr[1, 1, 1, 1] - W_sph_0)

    P0 = W_sph_0
    P1 = W_sph_0 * sqrt(1.5) * (1.0 - ar2) / (1.0 + ar2)
    V_sph_p_trace = (P0^2 / 2.0 + P1^2 / 2.0)

    nmodes = length(t.cm_modes)
    W3 = zeros(Float64, nmodes, 3)
    for (m, (Nz, Nr)) in enumerate(t.cm_modes)
        wz = t.Wz[Nz + 1, 2, 2] * t.Wr[Nr + 1, 1, 1, 1]
        wp = t.Wz[Nz + 1, 1, 1] * t.Wr[Nr + 1, 1, 1, 2]
        W3[m, 1] = wp
        W3[m, 2] = (2.0 / 3.0) * wz + (1.0 / 3.0) * wp
        W3[m, 3] = (1.0 / 3.0) * wz + (2.0 / 3.0) * wp
    end
    V_mat = transpose(W3) * W3
    p_err = norm(V_mat * ones(3) .- V_sph_p_trace)
    @assert s_err < 1e-12 "s-wave TMR overlap mismatch: $s_err"
    @assert p_err < 1e-11 "p-shell spherical TMR invariance mismatch: $p_err"
    return (s_err=s_err, p_err=p_err)
end

# ---------------------------------------------------------------------------
# 4. Axially Deformed Cylindrical Dirac Blocks + Precomputed Pairing Forms
# ---------------------------------------------------------------------------

struct AxialBasisState
    comp::Int
    nz::Int
    nr::Int
    lam::Int
end

struct AxialOmegaBlock
    omega2::Int
    lam_m::Int
    lam_p::Int
    nu::Int
    nu1::Int
    nl::Int
    nl1::Int
    U1_grid::Matrix{Float64}
    U2_grid::Matrix{Float64}
    L1_grid::Matrix{Float64}
    L2_grid::Matrix{Float64}
    H_kin::Matrix{Float64}
    T_lu::Matrix{Float64}
    # Precomputed flattened separable pair matrices P1_flat (n_cm x nu1^2), P2_flat (n_cm x nu2^2)
    P1_flat::Matrix{Float64}
    P2_flat::Matrix{Float64}
end

function eval_basis_column(grid::CylindricalGrid, st::AxialBasisState)
    ng = grid.N_z * grid.N_r
    col = zeros(Float64, ng)
    idx = 0
    @inbounds for iz in 1:grid.N_z, ir in 1:grid.N_r
        idx += 1
        col[idx] = grid.P_z[iz, st.nz + 1] * grid.R_r[ir, st.nr + 1, st.lam + 1]
    end
    return col
end

function build_pair_flat(states::Vector{AxialBasisState}, lam::Int, tmr::CylindricalTMRTables)
    n = length(states)
    nmodes = length(tmr.cm_modes)
    P = zeros(Float64, nmodes, n * n)
    n == 0 && return P
    Lidx = lam + 1
    @inbounds for j in 1:n
        sj = states[j]
        for i in 1:n
            si = states[i]
            col_idx = i + (j - 1) * n
            for (m, (Nz, Nr)) in enumerate(tmr.cm_modes)
                if Nz <= si.nz + sj.nz
                    P[m, col_idx] = tmr.Wz[Nz + 1, si.nz + 1, sj.nz + 1] *
                                    tmr.Wr[Nr + 1, si.nr + 1, sj.nr + 1, Lidx]
                end
            end
        end
    end
    return P
end

function build_omega_blocks(grid::CylindricalGrid, tmr::CylindricalTMRTables; N_sh::Int=8, max_omega2::Int=11)
    N_low = N_sh + 1
    blocks = AxialOmegaBlock[]
    inv_bz = 1.0 / grid.b_z
    inv_br = 1.0 / grid.b_r

    for om2 in 1:2:max_omega2
        lam_m = (om2 - 1) ÷ 2
        lam_p = lam_m + 1

        up1 = AxialBasisState[]; up2 = AxialBasisState[]
        lo1 = AxialBasisState[]; lo2 = AxialBasisState[]

        for nz in 0:N_sh, nr in 0:(N_sh ÷ 2)
            nz + 2 * nr + lam_m <= N_sh && push!(up1, AxialBasisState(1, nz, nr, lam_m))
            nz + 2 * nr + lam_p <= N_sh && push!(up2, AxialBasisState(2, nz, nr, lam_p))
        end
        for nz in 0:N_low, nr in 0:(N_low ÷ 2)
            nz + 2 * nr + lam_m <= N_low && push!(lo1, AxialBasisState(1, nz, nr, lam_m))
            nz + 2 * nr + lam_p <= N_low && push!(lo2, AxialBasisState(2, nz, nr, lam_p))
        end
        up_states = vcat(up1, up2)
        lo_states = vcat(lo1, lo2)
        isempty(up_states) && continue

        nu1 = length(up1); nu = length(up_states)
        nl1 = length(lo1); nl = length(lo_states)
        ng = grid.N_z * grid.N_r
        U1_grid = nu1 > 0 ? hcat([eval_basis_column(grid, s) for s in up1]...) : zeros(ng, 0)
        U2_grid = (nu - nu1) > 0 ? hcat([eval_basis_column(grid, s) for s in up2]...) : zeros(ng, 0)
        L1_grid = nl1 > 0 ? hcat([eval_basis_column(grid, s) for s in lo1]...) : zeros(ng, 0)
        L2_grid = (nl - nl1) > 0 ? hcat([eval_basis_column(grid, s) for s in lo2]...) : zeros(ng, 0)

        nu1 > 0 && @assert norm(U1_grid' * (grid.w2d .* U1_grid) - I) < 1e-10
        (nu - nu1) > 0 && @assert norm(U2_grid' * (grid.w2d .* U2_grid) - I) < 1e-10
        nl1 > 0 && @assert norm(L1_grid' * (grid.w2d .* L1_grid) - I) < 1e-10
        (nl - nl1) > 0 && @assert norm(L2_grid' * (grid.w2d .* L2_grid) - I) < 1e-10

        T_ul = zeros(Float64, nu, nl)
        @inbounds for (i, u) in enumerate(up_states), (j, l) in enumerate(lo_states)
            if u.comp == 1 && l.comp == 1 && u.nr == l.nr
                if u.nz == l.nz - 1
                    T_ul[i, j] += HBC * inv_bz * sqrt(l.nz / 2.0)
                elseif u.nz == l.nz + 1
                    T_ul[i, j] -= HBC * inv_bz * sqrt((l.nz + 1) / 2.0)
                end
            elseif u.comp == 2 && l.comp == 2 && u.nr == l.nr
                if u.nz == l.nz - 1
                    T_ul[i, j] -= HBC * inv_bz * sqrt(l.nz / 2.0)
                elseif u.nz == l.nz + 1
                    T_ul[i, j] += HBC * inv_bz * sqrt((l.nz + 1) / 2.0)
                end
            elseif u.comp == 1 && l.comp == 2 && u.nz == l.nz
                if u.nr == l.nr
                    T_ul[i, j] += HBC * inv_br * sqrt(Float64(l.nr + lam_p))
                elseif u.nr == l.nr + 1
                    T_ul[i, j] += HBC * inv_br * sqrt(Float64(l.nr + 1))
                end
            elseif u.comp == 2 && l.comp == 1 && u.nz == l.nz
                if u.nr == l.nr
                    T_ul[i, j] -= HBC * inv_br * sqrt(Float64(l.nr + lam_m + 1))
                elseif u.nr == l.nr - 1
                    T_ul[i, j] -= HBC * inv_br * sqrt(Float64(l.nr))
                end
            end
        end

        T_lu = Matrix(T_ul')
        H_kin = [zeros(nu, nu) T_ul; T_lu zeros(nl, nl)]
        P1_flat = build_pair_flat(up1, lam_m, tmr)
        P2_flat = build_pair_flat(up2, lam_p, tmr)

        push!(blocks, AxialOmegaBlock(om2, lam_m, lam_p, nu, nu1, nl, nl1,
                                      U1_grid, U2_grid, L1_grid, L2_grid,
                                      H_kin, T_lu, P1_flat, P2_flat))
    end
    return blocks
end

# ---------------------------------------------------------------------------
# 5. State-Dependent 2D TMR Gap Solver (Zero Energy Cutoff)
# ---------------------------------------------------------------------------

function solve_tmr_2d_bcs(energies::Vector{Float64}, W_mat::Matrix{Float64}, target_num::Int;
                            G_pair::Float64=G_TMR)
    n_lev = length(energies)
    order = sortperm(energies)
    cum = 0.0; fermi_e = energies[order[1]]
    for idx in order
        cum += 2.0
        if cum >= target_num
            fermi_e = energies[idx]
            break
        end
    end

    deltas = [abs(energies[i] - fermi_e) <= 10.0 ? 1.2 : 0.05 for i in 1:n_lev]
    v2 = zeros(Float64, n_lev)
    uv = zeros(Float64, n_lev)
    lam = fermi_e
    lo_b = minimum(energies) - 30.0
    hi_b = maximum(energies) + 30.0

    for it in 1:160
        lo, hi = lo_b, hi_b
        for _ in 1:70
            mid = 0.5 * (lo + hi)
            num = 0.0
            @inbounds for i in 1:n_lev
                de = energies[i] - mid
                di = deltas[i]
                Eqp = hypot(de, di)
                v2i = Eqp > 1e-14 ? 0.5 * (1.0 - de / Eqp) : (de < 0.0 ? 1.0 : 0.0)
                num += 2.0 * v2i
            end
            if num < target_num; lo = mid; else; hi = mid; end
        end
        lam = 0.5 * (lo + hi)

        @inbounds for i in 1:n_lev
            de = energies[i] - lam
            di = deltas[i]
            Eqp = hypot(de, di)
            if Eqp > 1e-14
                v2[i] = 0.5 * (1.0 - de / Eqp)
                uv[i] = 0.5 * (di / Eqp)
            else
                v2[i] = de < 0.0 ? 1.0 : 0.0
                uv[i] = 0.0
            end
        end

        Delta_N = G_pair .* (W_mat * uv)
        new_deltas = W_mat' * Delta_N
        err = maximum(abs, new_deltas .- deltas)
        @. deltas = 0.7 * new_deltas + 0.3 * deltas
        if maximum(abs, deltas) < 1e-7 && it > 25
            fill!(deltas, 0.0)
            fill!(uv, 0.0)
            fill!(v2, 0.0)
            rem = Float64(target_num)
            for idx in order
                take = min(rem, 2.0)
                v2[idx] = 0.5 * take
                rem -= take
                rem <= 0.0 && break
            end
            break
        end
        err < 1e-10 && break
    end

    uv_sum = 0.0; gap_num = 0.0; e_pair = 0.0
    if maximum(abs, deltas) > 0.0
        @inbounds for i in 1:n_lev
            de = energies[i] - lam
            di = deltas[i]
            Eqp = hypot(de, di)
            if Eqp > 1e-14
                v2[i] = 0.5 * (1.0 - de / Eqp)
                uv[i] = 0.5 * (di / Eqp)
            end
            uv_sum += uv[i]
            gap_num += uv[i] * deltas[i]
            e_pair -= uv[i] * deltas[i]
        end
    end
    avg_gap = uv_sum > 1e-8 ? (gap_num / uv_sum) : 0.0
    return (occs=v2, deltas=deltas, uv=uv, avg_gap=avg_gap, lambda=lam, e_pair=e_pair)
end

# ---------------------------------------------------------------------------
# 6. Full 2D Cylindrical NL3 + TMR RHB Solver (Returning Orbital Metadata)
# ---------------------------------------------------------------------------

function solve_deformed_tmr_nl3(name::String, Z::Int, N::Int;
                                N_sh::Int=8, max_omega2::Int=11, N_B::Int=16,
                                N_z::Int=30, N_r::Int=20,
                                G_pair::Float64=G_TMR,
                                q20_target::Union{Nothing, Float64}=nothing, C2::Float64=0.0,
                                q30_target::Union{Nothing, Float64}=nothing, C3::Float64=0.0,
                                beta2_seed::Float64=0.0, beta3_seed::Float64=0.0,
                                max_iter::Int=220, tol::Float64=1e-6)
    A = Z + N
    grid = build_cylindrical_grid(A; N_z=N_z, N_r=N_r, N_max=max(N_sh + 6, N_B), L_max=max_omega2 ÷ 2 + 4)
    tmr = build_cylindrical_tmr_tables(N_sh, max_omega2 ÷ 2 + 1, grid.b_z; a=A_TMR)
    bos = build_boson_helmholtz_2d(grid; N_B=N_B)
    blocks = build_omega_blocks(grid, tmr; N_sh=N_sh, max_omega2=max_omega2)
    nmodes = length(tmr.cm_modes)

    ng = grid.N_z * grid.N_r
    Q20_op = @. 2.0 * (grid.z_2d^2) - (grid.r_2d^2)
    Q30_op = @. 2.0 * (grid.z_2d^3) - 3.0 * grid.z_2d * (grid.r_2d^2)

    R0 = 1.24 * A^(1.0 / 3.0)
    r_sph = sqrt.(grid.z_2d .^ 2 .+ grid.r_2d .^ 2)
    cos_t = grid.z_2d ./ max.(r_sph, 1e-8)
    P2 = 0.5 .* (3.0 .* cos_t .^ 2 .- 1.0)
    P3 = 0.5 .* (5.0 .* cos_t .^ 3 .- 3.0 .* cos_t)
    R_def = @. R0 * (1.0 + beta2_seed * sqrt(5.0 / (4.0 * pi)) * P2 + beta3_seed * sqrt(7.0 / (4.0 * pi)) * P3)
    ws = 1.0 ./ (1.0 .+ exp.((r_sph .- R_def) ./ 0.65))

    sig_t = (380.0 / (NL3.gsig * HBC)) .* ws
    ome_0 = (310.0 / (NL3.gome * HBC)) .* ws
    rho_0 = (Z == N ? 0.0 : -0.05 * (N - Z) / A * (180.0 / (NL3.grho * HBC))) .* ws
    V_C   = (1.15 * Z * E2_COUL / max(R0, 1.0)) .* ws

    e_prev = 0.0; etot = 0.0; iters = 0
    lam2 = 0.0; lam3 = 0.0
    q20_cur = 0.0; q30_cur = 0.0
    rho_s_3d = zeros(Float64, ng); rho_p_3d = zeros(Float64, ng); rho_n_3d = zeros(Float64, ng)
    gap_p = 0.0; gap_n = 0.0
    sea_min = Inf; max_schur = 0.0
    last_sp_p = nothing; last_sp_n = nothing
    last_Hp_blks = Matrix{Float64}[]; last_Hn_blks = Matrix{Float64}[]
    last_Fp_blks = Eigen[]; last_Fn_blks = Eigen[]

    for it in 1:max_iter
        iters = it
        sea_min = Inf
        V_con = zeros(Float64, ng)
        q20_target !== nothing && (V_con .+= lam2 .* Q20_op)
        q30_target !== nothing && (V_con .+= lam3 .* Q30_op)

        Sr   = -NL3.gsig * HBC .* sig_t
        Vome =  NL3.gome * HBC .* ome_0
        Vrp  =  NL3.grho * HBC .* rho_0
        Vrn  = -Vrp
        Vp_tot = Vome .+ Vrp .+ V_C .+ V_con
        Vn_tot = Vome .+ Vrn .+ V_con

        function solve_sp(V_field::Vector{Float64}, target_num::Int, save_blks::Bool)
            all_e = Float64[]
            W_cols = Vector{Matrix{Float64}}()
            meta = Tuple{AxialOmegaBlock, Vector{Float64}, Vector{Float64}}[]
            H_list = Matrix{Float64}[]; F_list = Eigen[]

            Mp = NL3.M .+ Sr .+ V_field
            Mm = -(NL3.M .+ Sr) .+ V_field
            wMp = grid.w2d .* Mp
            wMm = grid.w2d .* Mm

            for blk in blocks
                H_uu = zeros(Float64, blk.nu, blk.nu)
                if blk.nu1 > 0
                    H_uu[1:blk.nu1, 1:blk.nu1] .= blk.U1_grid' * (wMp .* blk.U1_grid)
                end
                if blk.nu > blk.nu1
                    H_uu[(blk.nu1 + 1):blk.nu, (blk.nu1 + 1):blk.nu] .= blk.U2_grid' * (wMp .* blk.U2_grid)
                end
                H_ll = zeros(Float64, blk.nl, blk.nl)
                if blk.nl1 > 0
                    H_ll[1:blk.nl1, 1:blk.nl1] .= blk.L1_grid' * (wMm .* blk.L1_grid)
                end
                if blk.nl > blk.nl1
                    H_ll[(blk.nl1 + 1):blk.nl, (blk.nl1 + 1):blk.nl] .= blk.L2_grid' * (wMm .* blk.L2_grid)
                end
                H = copy(blk.H_kin)
                H[1:blk.nu, 1:blk.nu] .+= 0.5 .* (H_uu .+ H_uu')
                H[(blk.nu + 1):end, (blk.nu + 1):end] .+= 0.5 .* (H_ll .+ H_ll')
                H = 0.5 .* (H .+ H')
                F = eigen(Symmetric(H))
                if save_blks
                    push!(H_list, H); push!(F_list, F)
                end

                neg = findall(<(0.0), F.values)
                !isempty(neg) && (sea_min = min(sea_min, minimum(abs.(F.values[neg]))))
                pos = findall(>(0.0), F.values)
                n_pos = length(pos)
                cu_pos = zeros(Float64, blk.nu, n_pos)
                @inbounds for (k, idx) in enumerate(pos)
                    ev = F.values[idx]
                    cu = F.vectors[1:blk.nu, idx]
                    cl = F.vectors[(blk.nu + 1):end, idx]
                    sres = norm(blk.T_lu * cu + (H_ll - ev * I) * cl)
                    max_schur = max(max_schur, sres)
                    cu_pos[:, k] .= cu
                    push!(all_e, ev - NL3.M)
                    push!(meta, (blk, cu, cl))
                end

                # Separable 2D TMR form factors W_blk (nmodes x n_pos) via BLAS
                W_blk = zeros(Float64, nmodes, n_pos)
                if blk.nu1 > 0
                    K1 = zeros(Float64, blk.nu1 * blk.nu1, n_pos)
                    @inbounds for k in 1:n_pos, j in 1:blk.nu1, i in 1:blk.nu1
                        K1[i + (j - 1) * blk.nu1, k] = cu_pos[i, k] * cu_pos[j, k]
                    end
                    W_blk .+= blk.P1_flat * K1
                end
                nu2 = blk.nu - blk.nu1
                if nu2 > 0
                    K2 = zeros(Float64, nu2 * nu2, n_pos)
                    @inbounds for k in 1:n_pos, j in 1:nu2, i in 1:nu2
                        K2[i + (j - 1) * nu2, k] = cu_pos[blk.nu1 + i, k] * cu_pos[blk.nu1 + j, k]
                    end
                    W_blk .+= blk.P2_flat * K2
                end
                push!(W_cols, W_blk)
            end

            W_mat = reduce(hcat, W_cols)
            bcs = solve_tmr_2d_bcs(all_e, W_mat, target_num; G_pair=G_pair)

            rs = zeros(Float64, ng); rv = zeros(Float64, ng); e_sp = 0.0
            for i in eachindex(all_e)
                n_occ = 2.0 * bcs.occs[i]
                n_occ <= 1e-13 && continue
                blk, cu, cl = meta[i]
                u1 = blk.nu1 > 0 ? blk.U1_grid * cu[1:blk.nu1] : zeros(ng)
                u2 = blk.nu > blk.nu1 ? blk.U2_grid * cu[(blk.nu1 + 1):blk.nu] : zeros(ng)
                l1 = blk.nl1 > 0 ? blk.L1_grid * cl[1:blk.nl1] : zeros(ng)
                l2 = blk.nl > blk.nl1 ? blk.L2_grid * cl[(blk.nl1 + 1):blk.nl] : zeros(ng)
                fac = n_occ / (2.0 * pi)
                @. rs += fac * ((u1^2 + u2^2) - (l1^2 + l2^2))
                @. rv += fac * ((u1^2 + u2^2) + (l1^2 + l2^2))
                e_sp += n_occ * all_e[i]
            end
            return (rs=rs, rv=rv, e_sp=e_sp, bcs=bcs, all_e=all_e, meta=meta, H_list=H_list, F_list=F_list)
        end

        save_now = (it == max_iter)
        sp_p = solve_sp(Vp_tot, Z, true)
        sp_n = solve_sp(Vn_tot, N, true)
        gap_p = sp_p.bcs.avg_gap; gap_n = sp_n.bcs.avg_gap
        last_sp_p = sp_p; last_sp_n = sp_n
        last_Hp_blks = sp_p.H_list; last_Hn_blks = sp_n.H_list
        last_Fp_blks = sp_p.F_list; last_Fn_blks = sp_n.F_list

        rho_p_3d .= sp_p.rv; rho_n_3d .= sp_n.rv
        rho_s_3d .= sp_p.rs .+ sp_n.rs
        rho_v_3d = rho_p_3d .+ rho_n_3d

        q20_cur = 2.0 * pi * dot(grid.w2d, Q20_op .* rho_v_3d)
        q30_cur = 2.0 * pi * dot(grid.w2d, Q30_op .* rho_v_3d)
        q20_target !== nothing && (lam2 += C2 * (q20_cur - q20_target))
        q30_target !== nothing && (lam3 += C3 * (q30_cur - q30_target))

        src_sig = NL3.gsig .* rho_s_3d .+ NL3.g2 .* (sig_t .^ 2) .- NL3.g3 .* (sig_t .^ 3)
        sig_new = bos.inv_sig * src_sig
        ome_new = bos.inv_ome * (NL3.gome .* rho_v_3d)
        rho_new = bos.inv_rho * (NL3.grho .* (rho_p_3d .- rho_n_3d))
        VC_new  = grid.G_coul * rho_p_3d

        e_fields = -0.5 * 2.0 * pi * dot(grid.w2d, Sr .* rho_s_3d .+ Vome .* rho_v_3d .+
                                                   Vrp .* rho_p_3d .+ Vrn .* rho_n_3d .+
                                                   V_C .* rho_p_3d)
        e_nonlin = HBC * 2.0 * pi * dot(grid.w2d, (1.0 / 6.0) * NL3.g2 .* (sig_t .^ 3) .-
                                                  0.25 * NL3.g3 .* (sig_t .^ 4))
        e_cm = -0.75 * 41.0 * A^(-1.0 / 3.0)
        etot = sp_p.e_sp + sp_n.e_sp + sp_p.bcs.e_pair + sp_n.bcs.e_pair + e_fields + e_nonlin + e_cm -
               2.0 * pi * dot(grid.w2d, V_con .* rho_v_3d)

        fdiff = max(norm(sig_new .- sig_t, Inf), norm(ome_new .- ome_0, Inf), norm(rho_new .- rho_0, Inf))
        ediff = abs(etot - e_prev)
        mix = it <= 10 ? 0.25 : 0.35
        @. sig_t = (1.0 - mix) * sig_t + mix * sig_new
        @. ome_0 = (1.0 - mix) * ome_0 + mix * ome_new
        @. rho_0 = (1.0 - mix) * rho_0 + mix * rho_new
        @. V_C   = (1.0 - mix) * V_C   + mix * VC_new

        if it > 16 && ediff < tol && fdiff < 5e-5 &&
           (q20_target === nothing || abs(q20_cur - q20_target) < 0.8) &&
           (q30_target === nothing || abs(q30_cur - q30_target) < 0.8)
            break
        end
        e_prev = etot
    end

    rho_v_3d = rho_p_3d .+ rho_n_3d
    int_rs = 2.0 * pi * dot(grid.w2d, rho_s_3d)
    int_rp = 2.0 * pi * dot(grid.w2d, rho_p_3d)
    int_rn = 2.0 * pi * dot(grid.w2d, rho_n_3d)
    r2_m = 2.0 * pi * dot(grid.w2d, (grid.z_2d .^ 2 .+ grid.r_2d .^ 2) .* rho_v_3d) / (int_rp + int_rn)
    r2_p = 2.0 * pi * dot(grid.w2d, (grid.z_2d .^ 2 .+ grid.r_2d .^ 2) .* rho_p_3d) / int_rp
    r2_n = 2.0 * pi * dot(grid.w2d, (grid.z_2d .^ 2 .+ grid.r_2d .^ 2) .* rho_n_3d) / int_rn
    r_ch = sqrt(r2_p + 0.64)
    r_skin = sqrt(r2_n) - sqrt(r2_p)
    R0_A = 1.2 * A^(1.0 / 3.0)
    beta2 = sqrt(5.0 * pi) / (3.0 * A * R0_A^2) * q20_cur
    beta3 = sqrt(7.0 * pi) / (3.0 * A * R0_A^3) * q30_cur

    return (
        name=name, iters=iters, E_tot=etot, B_per_A=-etot / A,
        beta2=beta2, beta3=beta3, q20=q20_cur, q30=q30_cur, r_ch=r_ch, r_skin=r_skin,
        krein_ratio=int_rs / (int_rp + int_rn), int_rp=int_rp, int_rn=int_rn,
        delta_p=gap_p, delta_n=gap_n, max_schur=max_schur, sea_min=sea_min,
        grid=grid, blocks=blocks, Q20_op=Q20_op, Q30_op=Q30_op,
        sp_p=last_sp_p, sp_n=last_sp_n, Hp_blks=last_Hp_blks, Hn_blks=last_Hn_blks,
        Fp_blks=last_Fp_blks, Fn_blks=last_Fn_blks,
    )
end

# ---------------------------------------------------------------------------
# 7. Symmetry-Adapted (Omega) Block-Diagonal Krein-Cayley Natural Gradient Audit
# ---------------------------------------------------------------------------

to_doubled(Z::AbstractMatrix{Float64}) = [Z zeros(size(Z)); zeros(size(Z)) Z]

function audit_symmetry_adapted_krein_cayley(sol, logline)
    # Build direct-sum eta-self-adjoint Krein Grassmannian projectors R_Om (R^2=R, eta*R = R^T*eta)
    # and eta-self-adjoint Hamiltonian H_K = eta * H_Om across all Omega blocks of converged
    # 64Ge_oct_pear, apply Krein metriplectic generator Om_diss = +alpha * eta * [R, H_K] * eta
    # and Cayley retraction C = (I - 0.5*Om)^{-1}(I + 0.5*Om), verifying zero leakage + GB10 CRT.
    n_blk = length(sol.blocks)
    dims = [2 * (b.nu + b.nl) for b in sol.blocks]
    D_tot = sum(dims)

    H_full = zeros(Float64, D_tot, D_tot)
    R_full = zeros(Float64, D_tot, D_tot)
    eta_full = zeros(Float64, D_tot, D_tot)
    C_full = zeros(Float64, D_tot, D_tot)

    rng = MersenneTwister(20261218)
    max_idem = 0.0
    max_krein = 0.0
    max_rsa = 0.0
    max_dE = -Inf
    total_dE = 0.0

    off = 0
    alpha = 0.04
    for (ib, blk) in enumerate(sol.blocks)
        d_c = blk.nu + blk.nl
        d_dr = 2 * d_c
        H_Om = to_doubled(sol.Hn_blks[ib])
        eta_c = Diagonal(vcat(ones(blk.nu), -ones(blk.nl)))
        eta_Om = to_doubled(Matrix{Float64}(eta_c))
        # H_K = eta_Om * H_Om is strictly eta-self-adjoint: eta_Om * H_K = H_K^T * eta_Om
        H_K = eta_Om * H_Om
        @assert norm(eta_Om * H_K - H_K' * eta_Om) < 1e-12

        # Kick occupied positive-energy spinors slightly within positive-energy Dirac subspace
        F = sol.Fn_blks[ib]
        occ_idx = findall(v -> (v > 0.0) && (v - NL3.M < 0.0), F.values)
        if isempty(occ_idx)
            pos = findall(>(0.0), F.values)
            occ_idx = pos[1:min(2, length(pos))]
        end
        V0 = F.vectors[:, occ_idx]
        pos_all = findall(>(0.0), F.values)
        V_use = if length(pos_all) > length(occ_idx)
            VP = F.vectors[:, pos_all]
            X_loc = 0.12 .* randn(rng, length(pos_all), length(pos_all))
            X_loc = 0.5 .* (X_loc .- X_loc')
            U_kick = (I - 0.5 .* X_loc) \ (I + 0.5 .* X_loc)
            (VP * U_kick * VP') * V0
        else
            V0
        end
        # Form eta-orthonormal Krein projector R_kick = V_eta * V_eta^T * eta_Om (doubled-real)
        V_dr = [V_use zeros(d_c, size(V_use, 2)); zeros(d_c, size(V_use, 2)) V_use]
        G_eta = Symmetric(0.5 .* (V_dr' * eta_Om * V_dr .+ (V_dr' * eta_Om * V_dr)'))
        Fg = eigen(G_eta)
        @assert minimum(Fg.values) > 0.05 "Positive-energy spinors must stay strictly Krein-positive"
        G_inv_sqrt = Fg.vectors * Diagonal(1.0 ./ sqrt.(Fg.values)) * Fg.vectors'
        V_eta = V_dr * G_inv_sqrt
        R_kick = V_eta * V_eta' * eta_Om
        @assert norm(R_kick * R_kick - R_kick) < 1e-12
        @assert norm(eta_Om * R_kick - R_kick' * eta_Om) < 1e-12

        # Krein metriplectic generator: Om_diss = +alpha * eta_Om * [R, H_K] * eta_Om
        comm = R_kick * H_K - H_K * R_kick
        Om_diss = alpha .* (eta_Om * comm * eta_Om)
        @assert norm(Om_diss' * eta_Om + eta_Om * Om_diss) < 1e-12
        C_Om = (Matrix{Float64}(I, d_dr, d_dr) .- 0.5 .* Om_diss) \
               (Matrix{Float64}(I, d_dr, d_dr) .+ 0.5 .* Om_diss)
        R_next = C_Om * R_kick * inv(C_Om)

        E_before = tr(H_K * R_kick)
        E_after  = tr(H_K * R_next)
        dE = E_after - E_before
        total_dE += dE
        max_dE = max(max_dE, dE)
        max_idem = max(max_idem, norm(R_next * R_next - R_next))
        max_rsa  = max(max_rsa, norm(eta_Om * R_next - R_next' * eta_Om))
        max_krein = max(max_krein, norm(C_Om' * eta_Om * C_Om - eta_Om))

        r = (off + 1):(off + d_dr)
        H_full[r, r] .= H_K
        R_full[r, r] .= R_kick
        eta_full[r, r] .= eta_Om
        C_full[r, r] .= C_Om
        off += d_dr
    end

    # Verify zero inter-Omega symmetry leakage on full CRT contraction C_full * R_full * C_full^{-1}
    C_g = CuMatrix{Float64}(C_full)
    R_g = CuMatrix{Float64}(R_full)
    T1 = CUDA.zeros(Float64, D_tot, D_tot)
    R_next_g = CUDA.zeros(Float64, D_tot, D_tot)
    Ozaki2CRT.crt_dgemm_auto!(T1, C_g, R_g; num_moduli=16)
    Ozaki2CRT.crt_dgemm_auto!(R_next_g, T1, CuMatrix{Float64}(inv(C_full)); num_moduli=16)
    CUDA.synchronize()
    R_next_crt = Array(R_next_g)
    R_next_cpu = C_full * R_full * inv(C_full)
    crt_rel_diff = norm(R_next_crt .- R_next_cpu) / norm(R_next_cpu)

    # Compute exact off-block Frobenius norm (inter-Omega symmetry leakage)
    R_off = copy(R_next_crt)
    off = 0
    for d_dr in dims
        r = (off + 1):(off + d_dr)
        R_off[r, r] .= 0.0
        off += d_dr
    end
    sym_leak = norm(R_off)

    logline(@sprintf("\n3. Symmetry-Adapted (Omega) Krein-Cayley Natural-Gradient Audit on %s (D_tot=%d, %d blocks):",
                     sol.name, D_tot, n_blk))
    logline(@sprintf("   sym_leak=%.2e | ||R'^2-R'||=%.3e | ||ηR'-R'^Tη||=%.3e | ||C^T η C - η||=%.3e | ΔE=%.6f MeV | CRT rel_diff=%.3e",
                     sym_leak, max_idem, max_rsa, max_krein, total_dE, crt_rel_diff))

    @assert sym_leak == 0.0 "Inter-Omega leakage: $sym_leak"
    @assert max_idem < 1e-11
    @assert max_rsa < 1e-11
    @assert max_krein < 1e-11
    @assert total_dE <= 0.0 && max_dE <= 1e-11
    @assert crt_rel_diff < 1e-13
end

# ---------------------------------------------------------------------------
# 8. Converged Heavy-RHB (144Ba) -> Lambda_2 OSp(192|32) Soloviev QPM Handoff
# ---------------------------------------------------------------------------

struct EvenSuperMat
    A0::Matrix{Float64}; As::Matrix{Float64}
    D0::Matrix{Float64}; Ds::Matrix{Float64}
    B1::Matrix{Float64}; B2::Matrix{Float64}
    C1::Matrix{Float64}; C2::Matrix{Float64}
end

super_id(m::Int, n::Int) = EvenSuperMat(
    Matrix{Float64}(I, m, m), zeros(Float64, m, m),
    Matrix{Float64}(I, n, n), zeros(Float64, n, n),
    zeros(Float64, m, n), zeros(Float64, m, n),
    zeros(Float64, n, m), zeros(Float64, n, m),
)

super_add(X::EvenSuperMat, Y::EvenSuperMat, a::Float64=1.0, b::Float64=1.0) = EvenSuperMat(
    a .* X.A0 .+ b .* Y.A0, a .* X.As .+ b .* Y.As,
    a .* X.D0 .+ b .* Y.D0, a .* X.Ds .+ b .* Y.Ds,
    a .* X.B1 .+ b .* Y.B1, a .* X.B2 .+ b .* Y.B2,
    a .* X.C1 .+ b .* Y.C1, a .* X.C2 .+ b .* Y.C2,
)

super_norm(X::EvenSuperMat) = sqrt(
    norm(X.A0)^2 + norm(X.As)^2 + norm(X.D0)^2 + norm(X.Ds)^2 +
    norm(X.B1)^2 + norm(X.B2)^2 + norm(X.C1)^2 + norm(X.C2)^2
)

@inline function _crt_mm(A::Matrix{Float64}, B::Matrix{Float64}; use_crt::Bool=false, num_moduli::Int=16)
    M, K = size(A); _, N = size(B)
    if use_crt && CUDA.functional() && min(M, K, N) >= 128
        Ag = CuMatrix{Float64}(A); Bg = CuMatrix{Float64}(B); Cg = CUDA.zeros(Float64, M, N)
        Ozaki2CRT.crt_dgemm!(Cg, Ag, Bg; alpha=1.0, beta=0.0, num_moduli=num_moduli)
        CUDA.synchronize()
        return Array(Cg)
    else
        return A * B
    end
end

function super_mul(X::EvenSuperMat, Y::EvenSuperMat; use_crt::Bool=false, num_moduli::Int=16)
    mm(P, Q) = _crt_mm(P, Q; use_crt=use_crt, num_moduli=num_moduli)
    return EvenSuperMat(
        mm(X.A0, Y.A0),
        mm(X.A0, Y.As) .+ mm(X.As, Y.A0) .+ mm(X.B1, Y.C2) .- mm(X.B2, Y.C1),
        mm(X.D0, Y.D0),
        mm(X.D0, Y.Ds) .+ mm(X.Ds, Y.D0) .+ mm(X.C1, Y.B2) .- mm(X.C2, Y.B1),
        mm(X.A0, Y.B1) .+ mm(X.B1, Y.D0),
        mm(X.A0, Y.B2) .+ mm(X.B2, Y.D0),
        mm(X.C1, Y.A0) .+ mm(X.D0, Y.C1),
        mm(X.C2, Y.A0) .+ mm(X.D0, Y.C2),
    )
end

super_transpose(X::EvenSuperMat) = EvenSuperMat(
    Matrix(X.A0'), Matrix(X.As'), Matrix(X.D0'), Matrix(X.Ds'),
    Matrix(X.C1'), Matrix(X.C2'), -Matrix(X.B1'), -Matrix(X.B2'),
)

function super_inv(X::EvenSuperMat)
    IA = inv(X.A0); ID = inv(X.D0)
    B1 = -(IA * X.B1 * ID); B2 = -(IA * X.B2 * ID)
    C1 = -(ID * X.C1 * IA); C2 = -(ID * X.C2 * IA)
    As = -(IA * X.As * IA) .+ IA * (X.B1 * ID * X.C2 .- X.B2 * ID * X.C1) * IA
    Ds = -(ID * X.Ds * ID) .+ ID * (X.C1 * IA * X.B2 .- X.C2 * IA * X.B1) * ID
    return EvenSuperMat(IA, As, ID, Ds, B1, B2, C1, C2)
end

function super_berezinian(X::EvenSuperMat)
    luA = lu(X.A0); luD = lu(X.D0)
    lA, sA = logabsdet(luA); lD, sD = logabsdet(luD)
    c0 = (sA / sD) * exp(lA - lD)
    IA = inv(luA); ID = inv(luD)
    soul = tr(IA * X.As) - tr(ID * X.Ds) - tr(IA * (X.B1 * ID * X.C2 .- X.B2 * ID * X.C1))
    return (c0=c0, c12=c0 * soul)
end

function eval_multipole_vecs(grid, Q_op, sp, idx_list::Vector{Int})
    n = length(idx_list)
    M = zeros(Float64, n, n)
    cols = Vector{Vector{Float64}}(undef, n)
    Qcols = Vector{Vector{Float64}}(undef, n)
    ng = grid.N_z * grid.N_r
    for (a, idx) in enumerate(idx_list)
        blk, cu, cl = sp.meta[idx]
        u1 = blk.nu1 > 0 ? blk.U1_grid * cu[1:blk.nu1] : zeros(ng)
        u2 = blk.nu > blk.nu1 ? blk.U2_grid * cu[(blk.nu1 + 1):blk.nu] : zeros(ng)
        l1 = blk.nl1 > 0 ? blk.L1_grid * cl[1:blk.nl1] : zeros(ng)
        l2 = blk.nl > blk.nl1 ? blk.L2_grid * cl[(blk.nl1 + 1):blk.nl] : zeros(ng)
        # Store 4-component spinor amplitudes packed cleanly for <a | Q_op | b> inside same Omega
        cols[a] = vcat(u1, u2, l1, l2)
        Qcols[a] = vcat(Q_op .* u1, Q_op .* u2, Q_op .* l1, Q_op .* l2)
    end
    w4 = vcat(grid.w2d, grid.w2d, grid.w2d, grid.w2d)
    for a in 1:n, b in a:n
        blk_a = sp.meta[idx_list[a]][1]; blk_b = sp.meta[idx_list[b]][1]
        if blk_a.omega2 == blk_b.omega2
            val = dot(w4 .* cols[a], Qcols[b])
            M[a, b] = val; M[b, a] = val
        end
    end
    return M
end

function run_heavy_rhb_qpm_handoff(sol_ba, logline)
    # Extract lowest N_F = 48 active quasiparticles (24 protons + 24 neutrons closest to Fermi surfaces)
    # from converged 144Ba_oct RHB -> Nambu 96x96 -> doubled-real dim_F = 192
    sp_p = sol_ba.sp_p; sp_n = sol_ba.sp_n
    qp_p = [hypot(sp_p.all_e[i] - sp_p.bcs.lambda, sp_p.bcs.deltas[i]) for i in eachindex(sp_p.all_e)]
    qp_n = [hypot(sp_n.all_e[i] - sp_n.bcs.lambda, sp_n.bcs.deltas[i]) for i in eachindex(sp_n.all_e)]
    ip_act = sortperm(qp_p)[1:24]
    in_act = sortperm(qp_n)[1:24]
    N_F = 48 # 2N_F = 96, dim_F = 192

    # Construct 48x48 Nambu single-particle + pairing Hamiltonian directly from converged RHB
    e_vec = vcat(sp_p.all_e[ip_act] .- sp_p.bcs.lambda, sp_n.all_e[in_act] .- sp_n.bcs.lambda)
    d_vec = vcat(sp_p.bcs.deltas[ip_act], sp_n.bcs.deltas[in_act])
    H_nambu = [Diagonal(e_vec) Diagonal(d_vec); Diagonal(d_vec) -Diagonal(e_vec)]
    H_nambu = 0.5 .* (Matrix(H_nambu) .+ Matrix(H_nambu)')
    E_qp = eigen(Symmetric(H_nambu))
    V_occ = E_qp.vectors[:, 1:N_F]
    R_nambu = 0.5 .* (V_occ * V_occ' .+ (V_occ * V_occ')')
    qp_gap = E_qp.values[N_F + 1] - E_qp.values[N_F]

    # Actual deformed Q20 and Q30 transition matrices on active orbitals -> multipole QPM vertices B1, B2
    Q2_p = eval_multipole_vecs(sol_ba.grid, sol_ba.Q20_op, sp_p, ip_act)
    Q2_n = eval_multipole_vecs(sol_ba.grid, sol_ba.Q20_op, sp_n, in_act)
    Q3_p = eval_multipole_vecs(sol_ba.grid, sol_ba.Q30_op, sp_p, ip_act)
    Q3_n = eval_multipole_vecs(sol_ba.grid, sol_ba.Q30_op, sp_n, in_act)
    Q2_blk = [Q2_p zeros(24, 24); zeros(24, 24) Q2_n]
    Q3_blk = [Q3_p zeros(24, 24); zeros(24, 24) Q3_n]

    dim_F = 4 * N_F  # 192
    B_phon = 8       # 4 quadrupole + 4 octupole phonons -> 2B=16 -> dim_B = 32
    dim_B = 4 * B_phon
    half_B = dim_B ÷ 2

    Phi_R = to_doubled(R_nambu)
    Phi_R = 0.5 .* (Phi_R .+ Phi_R')
    eig_dr = to_doubled(E_qp.vectors)
    J_F = [zeros(2 * N_F, 2 * N_F) -Matrix{Float64}(I, 2 * N_F, 2 * N_F);
           Matrix{Float64}(I, 2 * N_F, 2 * N_F) zeros(2 * N_F, 2 * N_F)]
    I_F = Matrix{Float64}(I, dim_F, dim_F)
    J_B = [zeros(half_B, half_B) -Matrix{Float64}(I, half_B, half_B);
           Matrix{Float64}(I, half_B, half_B) zeros(half_B, half_B)]
    G_osp = EvenSuperMat(I_F, zeros(dim_F, dim_F), J_B, zeros(dim_B, dim_B),
                         zeros(dim_F, dim_B), zeros(dim_F, dim_B),
                         zeros(dim_B, dim_F), zeros(dim_B, dim_F))

    Q2_dr = to_doubled([Q2_blk zeros(N_F, N_F); zeros(N_F, N_F) -Q2_blk])
    Q3_dr = to_doubled([Q3_blk zeros(N_F, N_F); zeros(N_F, N_F) -Q3_blk])
    B1 = zeros(Float64, dim_F, dim_B); B2 = zeros(Float64, dim_F, dim_B)
    for b in 1:4
        col2 = Q2_dr * eig_dr[:, b]
        col2 ./= max(norm(col2), 1.0)
        B1[:, b] .= 0.14 .* col2
        B1[:, half_B + b] .= 0.14 .* (J_F * col2)
        col3 = Q3_dr * eig_dr[:, b]
        col3 ./= max(norm(col3), 1.0)
        B2[:, 4 + b] .= 0.16 .* col3
        B2[:, half_B + 4 + b] .= 0.16 .* (J_F * col3)
    end

    rng = MersenneTwister(20261219)
    A_loc = zeros(Float64, dim_F, dim_F)
    A_loc[N_F, N_F + 1] = 1.0
    A_loc[N_F + 1, N_F] = -1.0
    A_F0 = 0.5 .* (eig_dr * A_loc * eig_dr' .- (eig_dr * A_loc * eig_dr')')
    S_B = Matrix{Float64}(Diagonal(0.015 .* vcat(fill(1.25, 4), fill(1.95, 4),
                                                 fill(1.25, 4), fill(1.95, 4),
                                                 fill(1.25, 4), fill(1.95, 4),
                                                 fill(1.25, 4), fill(1.95, 4))))
    D_B0 = J_B * S_B
    C1 = -J_B * Matrix(B1'); C2 = -J_B * Matrix(B2')
    As = 0.015 .* randn(rng, dim_F, dim_F); As = 0.5 .* (As .- As')
    Ds_s = 0.015 .* randn(rng, dim_B, dim_B); Ds = J_B * (0.5 .* (Ds_s .+ Ds_s'))

    Omega_qpm = EvenSuperMat(A_F0, As, D_B0, Ds, B1, B2, C1, C2)
    alg_err = super_norm(super_add(super_mul(super_transpose(Omega_qpm), G_osp),
                                   super_mul(G_osp, Omega_qpm), 1.0, 1.0))
    @assert alg_err < 1e-12

    R_B0 = zeros(Float64, dim_B, dim_B); R_B0[1:half_B, 1:half_B] .= Matrix{Float64}(I, half_B, half_B)
    R0 = EvenSuperMat(Phi_R, zeros(dim_F, dim_F), R_B0, zeros(dim_B, dim_B),
                      zeros(dim_F, dim_B), zeros(dim_F, dim_B),
                      zeros(dim_B, dim_F), zeros(dim_B, dim_F))
    I_sup = super_id(dim_F, dim_B)

    logline(@sprintf("\n5. Converged 224Ra_oct RHB -> OSp(%d|%d) Soloviev QPM Handoff (N_F=%d, 2qp_min=%.4f MeV):",
                     dim_F, dim_B, N_F, qp_gap))
    logline(@sprintf("   ||Ω^st G + G Ω||=%.2e | ||B1(Q2)||=%.4f | ||B2(Q3)||=%.4f",
                     alg_err, norm(B1), norm(B2)))
    logline(@sprintf("   %-6s | %-9s | %-9s | %-11s | %-10s | %-12s | %-8s",
                     "t", "||U^stGU-G||", "||R^2-R||", "λ_min(Υ_FF)", "det(Υ_BB)", "Ber_proj_c0", "||R_FB||"))

    ber_before = 0.0; ber_after = 0.0; lam_h = Inf
    R_h = R0; U_h = I_sup
    for t in (0.0, 1.0, 1.9, 2.0, 2.1, 3.0)
        U = t == 0.0 ? I_sup : begin
            X = super_add(I_sup, Omega_qpm, 1.0, 0.5 * t)
            Y = super_add(I_sup, Omega_qpm, 1.0, -0.5 * t)
            super_mul(X, super_inv(Y))
        end
        R_t = super_mul(super_mul(U, R0), super_inv(U))
        u_err = super_norm(super_add(super_mul(super_mul(super_transpose(U), G_osp), U), G_osp, 1.0, -1.0))
        r_err = super_norm(super_add(super_mul(R_t, R_t), R_t, 1.0, -1.0))
        Ups = super_add(super_add(R0, R_t, 1.0, 1.0), I_sup, 1.0, -1.0)
        Ups_sq = super_mul(Ups, Ups)
        lam_F = minimum(eigvals(Symmetric(0.5 .* (Ups_sq.A0 .+ Ups_sq.A0'))))
        det_B = det(Ups_sq.D0)
        Overlap = super_add(I_sup, super_add(super_mul(R0, U), super_mul(R0, I_sup), 1.0, -1.0), 1.0, 1.0)
        ber = super_berezinian(Overlap).c0
        rfb = hypot(norm(R_t.B1), norm(R_t.B2))

        @assert u_err < 1e-13 && (r_err / max(1.0, super_norm(R_t))) < 1e-13 && r_err < 5e-13
        if t == 1.9; ber_before = ber; end
        if t == 2.0; lam_h = abs(lam_F); R_h = R_t; U_h = U; end
        if t == 2.1; ber_after = ber; end
        logline(@sprintf("   %-6.2f | %9.3e | %9.3e | %11.3e | %10.4f | %12.4e | %8.4f",
                         t, u_err, r_err, lam_F, det_B, ber, rfb))
    end
    @assert lam_h < 1e-12 && ber_before > 0.0 && ber_after < 0.0

    # GB10 CRT verification & timing on U_h * R_h
    R_crt = super_mul(R_h, R_h; use_crt=true, num_moduli=16)
    crt_r_err = super_norm(super_add(R_crt, R_h, 1.0, -1.0)) / super_norm(R_h)
    UR_cpu = super_mul(U_h, R_h; use_crt=false)
    UR_crt = super_mul(U_h, R_h; use_crt=true, num_moduli=16)
    crt_u_err = super_norm(super_add(UR_crt, UR_cpu, 1.0, -1.0)) / super_norm(UR_cpu)
    logline(@sprintf("   GB10 CRT at Horizon (t=2.0): ||R_crt^2-R||/||R||=%.3e | ||(UR)_crt-(UR)_cpu||/||UR||=%.3e",
                     crt_r_err, crt_u_err))
    @assert crt_r_err < 1e-13 && crt_u_err < 1e-13
end

# ---------------------------------------------------------------------------
# 9. Main Driver
# ---------------------------------------------------------------------------

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("==================================================================================")
    logline("2D Deformed NL3+TMR Separable RHB, Symmetry-Adapted Krein-Cayley & Heavy QPM Handoff")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    # Warmup GPU
    W = CUDA.randn(Float64, 512, 512); C = similar(W)
    Ozaki2CRT.crt_dgemm!(C, W, W; num_moduli=16); CUDA.synchronize()

    # Verify exact 1D x 2D cylindrical TMR overlap against 3D spherical
    tmr_chk = verify_cylindrical_tmr_tables()
    logline(@sprintf("\n1. Cylindrical 2D Tian-Ma-Ring Separable Kernel Check: s_err=%.2e | p_sph_inv_err=%.2e",
                     tmr_chk.s_err, tmr_chk.p_err))

    # Step 2 benchmarks: 16O + 64Ge (TMR pairing, non-vanishing Delta_p, Delta_n)
    logline("\n2. Step-2 Cylindrical NL3 + TMR Separable RHB Benchmarks (16O & 64Ge, zero E_cut):")
    logline(@sprintf("   %-14s | %5s | %10s | %6s | %7s | %7s | %6s | %11s | %7s | %8s",
                     "Config", "Iters", "E_tot(MeV)", "B/A", "beta2", "beta3", "r_ch", "Δp/Δn (MeV)", "∫ρ_s/A", "MaxSchur"))

    r_o16 = solve_deformed_tmr_nl3("16O_sph", 8, 8; N_sh=8, max_omega2=9, N_B=14, N_z=26, N_r=18)
    logline(@sprintf("   %-14s | %5d | %10.3f | %6.3f | %+7.4f | %+7.4f | %6.3f | %5.3f/%5.3f | %7.5f | %8.2e",
                     r_o16.name, r_o16.iters, r_o16.E_tot, r_o16.B_per_A, r_o16.beta2, r_o16.beta3,
                     r_o16.r_ch, r_o16.delta_p, r_o16.delta_n, r_o16.krein_ratio, r_o16.max_schur))
    @assert abs(r_o16.B_per_A - 8.046) < 0.35 && abs(r_o16.r_ch - 2.728) < 0.12 && r_o16.max_schur < 1e-10

    q2_ge(b2) = b2 * 3.0 * 64.0 * (1.2 * 64.0^(1.0/3.0))^2 / sqrt(5.0 * pi)
    q3_ge(b3) = b3 * 3.0 * 64.0 * (1.2 * 64.0^(1.0/3.0))^3 / sqrt(7.0 * pi)
    r_ge_pro = solve_deformed_tmr_nl3("64Ge_prolate", 32, 32; N_sh=8, max_omega2=11, N_B=16, N_z=28, N_r=20,
                                      q20_target=q2_ge(0.20), C2=0.0008, beta2_seed=0.20)
    r_ge_oct = solve_deformed_tmr_nl3("64Ge_oct_pear", 32, 32; N_sh=8, max_omega2=11, N_B=16, N_z=28, N_r=20,
                                      q20_target=q2_ge(0.20), C2=0.0008, q30_target=q3_ge(0.25), C3=1.5e-5,
                                      beta2_seed=0.20, beta3_seed=0.25)
    for r in (r_ge_pro, r_ge_oct)
        logline(@sprintf("   %-14s | %5d | %10.3f | %6.3f | %+7.4f | %+7.4f | %6.3f | %5.3f/%5.3f | %7.5f | %8.2e",
                         r.name, r.iters, r.E_tot, r.B_per_A, r.beta2, r.beta3, r.r_ch,
                         r.delta_p, r.delta_n, r.krein_ratio, r.max_schur))
        @assert r.delta_p > 0.1 && r.delta_n > 0.1
        @assert r.krein_ratio < 1.0 && r.sea_min > 150.0 && r.max_schur < 1e-10
    end

    # Step 2.3 symmetry-adapted Krein-Cayley audit on 64Ge_oct_pear
    audit_symmetry_adapted_krein_cayley(r_ge_oct, logline)

    # Step 3 heavy octupole anchors: 144Ba (Z=56, N=88) and 224Ra (Z=88, N=136)
    logline("\n4. Step-3 Heavy Deformed Octupole Anchor Sweep (144Ba & 224Ra, N_sh=10, NL3+TMR):")
    logline(@sprintf("   %-14s | %5s | %10s | %6s | %7s | %7s | %6s | %6s | %11s | %7s | %7s | %8s",
                     "Config", "Iters", "E_tot(MeV)", "B/A", "beta2", "beta3", "r_ch", "r_skin", "Δp/Δn (MeV)", "∫ρ_s/A", "SeaGap", "MaxSchur"))

    r_ba_sym = solve_deformed_tmr_nl3("144Ba_sym", 56, 88; N_sh=10, max_omega2=13, N_B=16, N_z=32, N_r=22,
                                      q30_target=0.0, C3=1.5e-6, beta2_seed=0.18, beta3_seed=0.0, max_iter=200)
    r_ba_oct = solve_deformed_tmr_nl3("144Ba_oct", 56, 88; N_sh=10, max_omega2=13, N_B=16, N_z=32, N_r=22,
                                      beta2_seed=0.18, beta3_seed=0.14, max_iter=200)
    r_ra_sym = solve_deformed_tmr_nl3("224Ra_sym", 88, 136; N_sh=10, max_omega2=13, N_B=16, N_z=32, N_r=22,
                                      q30_target=0.0, C3=8.0e-7, beta2_seed=0.18, beta3_seed=0.0, max_iter=200)
    r_ra_oct = solve_deformed_tmr_nl3("224Ra_oct", 88, 136; N_sh=10, max_omega2=13, N_B=16, N_z=32, N_r=22,
                                      beta2_seed=0.18, beta3_seed=0.15, max_iter=200)

    for r in (r_ba_sym, r_ba_oct, r_ra_sym, r_ra_oct)
        logline(@sprintf("   %-14s | %5d | %10.3f | %6.3f | %+7.4f | %+7.4f | %6.3f | %6.3f | %5.3f/%5.3f | %7.5f | %7.2f | %8.2e",
                         r.name, r.iters, r.E_tot, r.B_per_A, r.beta2, r.beta3, r.r_ch, r.r_skin,
                         r.delta_p, r.delta_n, r.krein_ratio, r.sea_min, r.max_schur))
        @assert r.krein_ratio < 1.0 && r.sea_min > 150.0 && r.max_schur < 1e-10
    end
    dE_ba = r_ba_oct.E_tot - r_ba_sym.E_tot
    dE_ra = r_ra_oct.E_tot - r_ra_sym.E_tot
    logline(@sprintf("   Octupole energy gains: ΔE_oct(144Ba) = %+.3f MeV (|β3|=%.4f) | ΔE_oct(224Ra) = %+.3f MeV (|β3|=%.4f)",
                     dE_ba, abs(r_ba_oct.beta3), dE_ra, abs(r_ra_oct.beta3)))
    @assert dE_ba < 0.0 && dE_ra < 0.0
    @assert abs(r_ba_oct.beta3) > 0.05 && abs(r_ra_oct.beta3) > 0.05
    @assert r_ba_sym.delta_p > 0.05 && r_ba_sym.delta_n > 0.05 && r_ba_oct.delta_p > 0.05
    @assert r_ra_oct.delta_p > 0.05 && r_ra_oct.delta_n > 0.05

    # Step 3.2 Converged Heavy-RHB (224Ra_oct with active p+n pairing) -> OSp(192|32) Soloviev QPM Handoff
    run_heavy_rhb_qpm_handoff(r_ra_oct, logline)

    logline("\nALL_DEFORMED_TMR_NATURAL_HEAVY_QPM_PASSED")
    mkpath(dirname(TMR_DEF_REPORT_PATH))
    write(TMR_DEF_REPORT_PATH, join(lines, "\n") * "\n")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
