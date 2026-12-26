# SPDX-License-Identifier: Apache-2.0
"""
    SphericalNL3RHB

Self-consistent spherical NL3 Dirac-Walecka Relativistic Mean-Field (RMF) and
cutoff-free finite-range separable Tian-Ma-Ring (TMR) Relativistic Hartree-Bogoliubov
(RHB) solver, with self-consistent 1-loop QED Uehling vacuum polarization.
"""
module SphericalNL3RHB

using LinearAlgebra
using Printf

function _find_module_up(sym::Symbol)
    cur = @__MODULE__
    while true
        pm = parentmodule(cur)
        if isdefined(pm, sym)
            return getfield(pm, sym)
        end
        pm === cur && return nothing
        cur = pm
    end
end

if _find_module_up(:CoreNumerics) === nothing
    include(joinpath(@__DIR__, "..", "Core", "CoreNumerics.jl"))
end
const _CORE_NUM = let m = _find_module_up(:CoreNumerics)
    m !== nothing ? m : getfield(@__MODULE__, :CoreNumerics)
end

export NL3_PARAMS, NL3, G_TMR, A_TMR, HBC, E2_COUL, ALPHA_0, M_E_MEV
export gauss_legendre_unit, ho_radial_u_and_du, nuclear_matter_nl3_check
export DiracChannelBasis, DiracLevel
export build_channel_bases, build_ho_meson_basis, build_yukawa_kernel, build_coulomb_kernel
export bcs_solve_occupations, solve_spherical_nl3, find_level
export laguerre_half_quad, ho_R_poly_vec, legendre_P, tmr_relative_overlaps
export build_tmr_moshinsky_tables, solve_tmr_gap_equations, solve_spherical_nl3_tmr
export uehling_K_point, uehling_point_kernel
export build_uehling_kernel_1d, build_uehling_kernel_2d, build_uehling_kernel_3d
export add_uehling_potential!

const HBC = 197.327053
const E2_COUL = 1.4399645478  # alpha_0 * hbar*c (MeV * fm)
const ALPHA_0 = 1.0 / 137.035999084
const M_E_MEV = 0.51099895
const M_E_INV_FM = M_E_MEV / HBC

# Standard NL3 parameter set (Lalazissis, Konig, Ring, PRC 55, 540 (1997))
const NL3_PARAMS = (
    M      = 939.0,
    msig   = 508.194,
    mome   = 782.501,
    mrho   = 763.0,
    gsig   = 10.217,
    gome   = 12.868,
    grho   = 4.474,
    g2     = -10.431,   # fm^-1
    g3     = -28.885,   # dimensionless
)
const NL3 = NL3_PARAMS

# Tian-Ma-Ring (PLB 676, 44 (2009)) D1S-matched finite-range separable pairing
const G_TMR = 728.0    # MeV * fm^3
const A_TMR = 0.644    # fm

gauss_legendre_unit(n::Int) = _CORE_NUM.gauss_legendre_unit(n)

# ---------------------------------------------------------------------------
# 1-Loop QED Uehling Vacuum Polarization Helpers
# ---------------------------------------------------------------------------

"""
    uehling_K_point(r_fm::Float64; n_quad::Int=96) -> Float64

Exact point-charge Uehling integral
`K_Ueh(r) = int_1^infty exp(-2 m_e r u) (1 + 1/(2u^2)) sqrt(u^2 - 1) / u^2 du`
via smooth substitution `t = 1/u = 1 - s^2`.
"""
function uehling_K_point(r_fm::Float64; n_quad::Int=96)::Float64
    r_use = max(r_fm, 1e-8)
    x, w = gauss_legendre_unit(n_quad)
    s_nodes = 0.5 .* (x .+ 1.0)
    w_scaled = 0.5 .* w
    acc = 0.0
    two_m_r = 2.0 * M_E_INV_FM * r_use
    @inbounds for i in eachindex(s_nodes)
        s = s_nodes[i]
        t = 1.0 - s^2
        if t > 1e-12
            integrand = exp(-two_m_r / t) * (1.0 + 0.5 * t^2) * (2.0 * s^2 * sqrt(2.0 - s^2) / t)
            acc += w_scaled[i] * integrand
        end
    end
    return acc
end

"""
    uehling_point_kernel(R_fm::Float64; n_quad::Int=48) -> Float64

Yukawa-integrated Uehling radial kernel
`J_Ueh(R) = int_1^infty w(u)/(2 m_e u) exp(-2 m_e u R) du`
entering spherical radial folding `int_{|r-r'|}^{r+r'} K_Ueh(R) dR = J_Ueh(|r-r'|) - J_Ueh(r+r')`.
"""
function uehling_point_kernel(R_fm::Float64; n_quad::Int=48)::Float64
    x, w = gauss_legendre_unit(n_quad)
    s_nodes = 0.5 .* (x .+ 1.0)
    w_scaled = 0.5 .* w
    acc = 0.0
    two_m = 2.0 * M_E_INV_FM
    @inbounds for i in eachindex(s_nodes)
        s = s_nodes[i]
        t = 1.0 - s^2
        if t > 1e-12
            integrand = exp(-two_m * R_fm / t) * (1.0 + 0.5 * t^2) * (s^2 * sqrt(2.0 - s^2)) / M_E_INV_FM
            acc += w_scaled[i] * integrand
        end
    end
    return acc
end

struct _UehlingLogTable
    u_min::Float64
    inv_du::Float64
    n::Int
    vals::Vector{Float64}
end

function _build_uehling_K_logtable(; r_min::Float64=1e-4, r_max::Float64=80.0, n::Int=2048)
    u_min = log(r_min)
    u_max = log(r_max)
    du = (u_max - u_min) / (n - 1)
    vals = Vector{Float64}(undef, n)
    @inbounds for k in 1:n
        r = exp(u_min + (k - 1) * du)
        vals[k] = uehling_K_point(r; n_quad=64)
    end
    return _UehlingLogTable(u_min, 1.0 / du, n, vals)
end

const _UEHLING_K_TAB = _build_uehling_K_logtable()

@inline function _eval_uehling_K(r_fm::Float64)::Float64
    tab = _UEHLING_K_TAB
    r_fm <= 0.0 && return tab.vals[1]
    u = log(r_fm)
    pos = (u - tab.u_min) * tab.inv_du + 1.0
    if pos <= 1.0
        return tab.vals[1] + (u - tab.u_min) * (tab.vals[2] - tab.vals[1]) * tab.inv_du
    elseif pos >= tab.n
        return uehling_K_point(r_fm; n_quad=48)
    end
    idx = unsafe_trunc(Int, floor(pos))
    idx = clamp(idx, 1, tab.n - 1)
    frac = pos - idx
    @inbounds return tab.vals[idx] * (1.0 - frac) + tab.vals[idx + 1] * frac
end

"""
    build_uehling_kernel_1d(rq, wq) -> Matrix{Float64}

1D spherical Uehling Green's matrix acting on the radial line proton density
`rho_p_line(r) = 4*pi*r^2 * rho_p(r)` (with `sum(wq .* rho_p_line) == Z`).
"""
function build_uehling_kernel_1d(rq::AbstractVector{Float64}, wq::AbstractVector{Float64})::Matrix{Float64}
    nq = length(rq)
    pref = (2.0 * ALPHA_0 / (3.0 * pi)) * E2_COUL * 0.5
    # Precompute J_Ueh at unique pairwise distances
    G = zeros(Float64, nq, nq)
    @inbounds for j in 1:nq
        rj = rq[j]
        wj = pref * wq[j] / rj
        for i in 1:nq
            ri = rq[i]
            J_diff = uehling_point_kernel(abs(ri - rj); n_quad=40)
            J_sum  = uehling_point_kernel(ri + rj; n_quad=40)
            G[i, j] = (wj / ri) * (J_diff - J_sum)
        end
    end
    return G
end

@inline function _elliptic_K_loc(m::Float64)::Float64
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

"""
    build_uehling_kernel_2d(z_2d, r_2d, w2d, N_z, N_r, z, r; n_phi=16) -> Matrix{Float64}

2D cylindrical Uehling Green's matrix acting on the 3D axial proton density `rho_p(z, r)`
(with `2*pi * dot(w2d, rho_p) == Z`), evaluated via singularity-subtracted azimuthal quadrature.
"""
function build_uehling_kernel_2d(z_2d::AbstractVector{Float64}, r_2d::AbstractVector{Float64},
                                 w2d::AbstractVector{Float64}, N_z::Int, N_r::Int,
                                 z::AbstractVector{Float64}, r::AbstractVector{Float64};
                                 n_phi::Int=16)::Matrix{Float64}
    ng = N_z * N_r
    dz_eff = [iz == 1 ? (z[2] - z[1]) : (iz == N_z ? (z[N_z] - z[N_z - 1]) : 0.5 * (z[iz + 1] - z[iz - 1])) for iz in 1:N_z]
    dr_eff = [ir == 1 ? (r[2] - r[1]) : (ir == N_r ? (r[N_r] - r[N_r - 1]) : 0.5 * (r[ir + 1] - r[ir - 1])) for ir in 1:N_r]

    x_phi, w_phi = gauss_legendre_unit(n_phi)
    phi_nodes = (0.5 * pi) .* (x_phi .+ 1.0)
    phi_weights = pi .* w_phi   # factor 2 for [0, pi] -> [0, 2pi]
    cos_phi = cos.(phi_nodes)

    pref = (2.0 * ALPHA_0 / (3.0 * pi)) * E2_COUL
    G_ueh = zeros(Float64, ng, ng)
    @inbounds for j in 1:ng
        zj = z_2d[j]
        rj = r_2d[j]
        izj = (j - 1) ÷ N_r + 1
        irj = (j - 1) % N_r + 1
        eps2 = 0.08 * (dz_eff[izj]^2 + dr_eff[irj]^2)
        wj = pref * w2d[j]
        for i in 1:ng
            zi = z_2d[i]
            ri = r_2d[i]
            dz2 = (zi - zj)^2
            R2_max = dz2 + (ri + rj)^2 + (i == j ? eps2 : 0.0)
            m = clamp((4.0 * ri * rj) / R2_max, 0.0, 1.0 - 1e-11)
            coul_phi = 4.0 * _elliptic_K_loc(m) / sqrt(R2_max)
            R_min = sqrt(dz2 + (ri - rj)^2 + (i == j ? eps2 : 0.0))
            K_min = _eval_uehling_K(R_min)
            # Smooth remainder int_0^{2pi} (K_Ueh(R(phi)) - K_Ueh(R_min)) / R(phi) dphi
            rem = 0.0
            r2_sum = dz2 + ri^2 + rj^2 + (i == j ? eps2 : 0.0)
            two_rr = 2.0 * ri * rj
            for ip in 1:n_phi
                R_p = sqrt(max(r2_sum - two_rr * cos_phi[ip], 1e-24))
                rem += phi_weights[ip] * (_eval_uehling_K(R_p) - K_min) / R_p
            end
            G_ueh[i, j] = wj * (K_min * coul_phi + rem)
        end
    end
    return G_ueh
end

"""
    build_uehling_kernel_3d(x_3d, y_3d, z_3d, w_3d, q_pos, N_pos) -> Matrix{Float64}

3D Cartesian positive-octant D_{2h} Uehling Green's matrix summing over all 8 octant
mirror images with spherical-cell self-term `(3 / R_eq^3) int_0^{R_eq} r K_Ueh(r) dr`.
"""
function build_uehling_kernel_3d(x_3d::AbstractVector{Float64}, y_3d::AbstractVector{Float64},
                                 z_3d::AbstractVector{Float64}, w_3d::AbstractVector{Float64},
                                 q_pos::AbstractVector{Float64}, N_pos::Int)::Matrix{Float64}
    ng = length(w_3d)
    dx = [i == 1 ? (q_pos[2] - q_pos[1]) : (i == N_pos ? (q_pos[N_pos] - q_pos[N_pos - 1]) : 0.5 * (q_pos[i + 1] - q_pos[i - 1])) for i in 1:N_pos]
    xr_s, wr_s = gauss_legendre_unit(8)
    s_u = 0.5 .* (xr_s .+ 1.0)
    w_u = 0.5 .* wr_s

    pref = (2.0 * ALPHA_0 / (3.0 * pi)) * E2_COUL
    G_ueh = zeros(Float64, ng, ng)
    @inbounds for j in 1:ng
        ixj = (j - 1) ÷ (N_pos * N_pos) + 1
        remj = (j - 1) % (N_pos * N_pos)
        iyj = remj ÷ N_pos + 1
        izj = remj % N_pos + 1
        dV = dx[ixj] * dx[iyj] * dx[izj]
        R_eq = cbrt(3.0 * dV / (4.0 * pi))
        # Exact spherical-cell average (3 / R_eq^3) int_0^{R_eq} r K_Ueh(r) dr
        self_acc = 0.0
        for iq in 1:8
            r_loc = R_eq * s_u[iq]
            self_acc += w_u[iq] * r_loc * _eval_uehling_K(r_loc)
        end
        self_term = (3.0 / (R_eq^2)) * self_acc

        xj = x_3d[j]; yj = y_3d[j]; zj = z_3d[j]
        wj = pref * (w_3d[j] / 8.0)
        for i in 1:ng
            xi = x_3d[i]; yi = y_3d[i]; zi = z_3d[i]
            acc = 0.0
            for sx in (-1.0, 1.0), sy in (-1.0, 1.0), sz in (-1.0, 1.0)
                if i == j && sx > 0.0 && sy > 0.0 && sz > 0.0
                    acc += self_term
                else
                    r = sqrt((xi - sx * xj)^2 + (yi - sy * yj)^2 + (zi - sz * zj)^2)
                    r_safe = max(r, 1e-12)
                    acc += _eval_uehling_K(r_safe) / r_safe
                end
            end
            G_ueh[i, j] = wj * acc
        end
    end
    return G_ueh
end

"""
    add_uehling_potential!(V_coul, rq, wq, rho_p_line)
    add_uehling_potential!(G_coul, rq, wq)

Add the 1-loop QED Uehling vacuum polarization correction to a spherical proton
Coulomb potential vector `V_coul` or Coulomb Green's matrix `G_coul`.
"""
function add_uehling_potential!(V_coul::AbstractVector{Float64},
                                rq::AbstractVector{Float64},
                                wq::AbstractVector{Float64},
                                rho_p_line::AbstractVector{Float64})
    G_ueh = build_uehling_kernel_1d(rq, wq)
    mul!(V_coul, G_ueh, rho_p_line, 1.0, 1.0)
    return V_coul
end

function add_uehling_potential!(G_coul::AbstractMatrix{Float64},
                                rq::AbstractVector{Float64},
                                wq::AbstractVector{Float64})
    G_coul .+= build_uehling_kernel_1d(rq, wq)
    return G_coul
end

# ---------------------------------------------------------------------------
# Spherical HO Spinor Basis & RMF Helpers
# ---------------------------------------------------------------------------

function ho_radial_u_and_du(n::Int, l::Int, b::Float64, r::Float64)
    y = r / b
    x = y * y
    alpha = l + 0.5
    lognorm = 0.5 * (
        log(2.0) + sum(log.(1:n); init=0.0) - log(b) -
        (0.5 * log(pi) + sum(log.(0.5 .+ (0:(n + l)))))
    )
    norm_fac = exp(lognorm)

    L0, L1 = 1.0, 1.0 + alpha - x
    dL0, dL1 = 0.0, -1.0
    Ln, dLn = if n == 0
        (L0, dL0)
    elseif n == 1
        (L1, dL1)
    else
        La, Lb = L0, L1
        dLa, dLb = dL0, dL1
        for k in 2:n
            Lc = ((2k - 1 + alpha - x) * Lb - (k - 1 + alpha) * La) / k
            dLc = ((2k - 1 + alpha - x) * dLb - Lb - (k - 1 + alpha) * dLa) / k
            La, Lb = Lb, Lc
            dLa, dLb = dLb, dLc
        end
        (Lb, dLb)
    end
    env = norm_fac * (y^(l + 1)) * exp(-0.5 * x)
    u = env * Ln
    du = (norm_fac / b) * (y^l) * exp(-0.5 * x) * (((l + 1.0) - x) * Ln + 2.0 * x * dLn)
    return u, du
end

function nuclear_matter_nl3_check()
    M = NL3_PARAMS.M
    cw2 = (NL3_PARAMS.gome * HBC / NL3_PARAMS.mome)^2
    msig_fm = NL3_PARAMS.msig / HBC

    rho_b = 0.148
    kf = (1.5 * pi^2 * rho_b)^(1.0 / 3.0)
    kf_mev = kf * HBC

    sig_t = 0.20
    rho_s = 0.0
    Mstar = M
    for _ in 1:100
        Mstar = M - NL3_PARAMS.gsig * HBC * sig_t
        Ef = sqrt(kf_mev^2 + Mstar^2)
        L = log((kf_mev + Ef) / Mstar)
        I_s = (Mstar / (pi^2 * HBC^3)) * (kf_mev * Ef - Mstar^2 * L)
        rho_s = I_s
        f = msig_fm^2 * sig_t - NL3_PARAMS.g2 * sig_t^2 + NL3_PARAMS.g3 * sig_t^3 - NL3_PARAMS.gsig * rho_s
        dMs_dsig = -NL3_PARAMS.gsig * HBC
        drhos_dMs = (1.0 / (pi^2 * HBC^3)) * (kf_mev * Ef - 3.0 * Mstar^2 * L + 2.0 * Mstar^2 * kf_mev / Ef)
        df = msig_fm^2 - 2.0 * NL3_PARAMS.g2 * sig_t + 3.0 * NL3_PARAMS.g3 * sig_t^2 - NL3_PARAMS.gsig * drhos_dMs * dMs_dsig
        step = f / df
        sig_t -= step
        abs(step) < 1e-13 && break
    end
    Mstar = M - NL3_PARAMS.gsig * HBC * sig_t
    Ef = sqrt(kf_mev^2 + Mstar^2)
    L = log((kf_mev + Ef) / Mstar)
    e_kin = (1.0 / (4.0 * pi^2 * HBC^3)) * (kf_mev * Ef * (2.0 * kf_mev^2 + Mstar^2) - Mstar^4 * L)
    e_sig = HBC * (0.5 * msig_fm^2 * sig_t^2 - (1.0 / 3.0) * NL3_PARAMS.g2 * sig_t^3 + 0.25 * NL3_PARAMS.g3 * sig_t^4)
    e_ome = 0.5 * cw2 * rho_b^2 * HBC
    e_tot = e_kin + e_sig + e_ome
    b_per_a = e_tot / rho_b - M
    a_sym = (kf_mev^2 / (6.0 * Ef)) + 0.5 * (NL3_PARAMS.grho^2 / (NL3_PARAMS.mrho / HBC)^2) * HBC * rho_b
    return (rho0=rho_b, EA=b_per_a, Mstar_ratio=Mstar / M, asym=a_sym)
end

struct DiracChannelBasis
    kappa::Int
    l::Int
    ltilde::Int
    j2::Int
    N_ho::Int
    UG::Matrix{Float64}
    UF::Matrix{Float64}
    T_ul::Matrix{Float64}
    K_u::Matrix{Float64}
    K_l::Matrix{Float64}
end

function build_channel_bases(rq::Vector{Float64}, wq::Vector{Float64}, b::Float64,
                             N_ho::Int, max_kappa::Int)
    N_quad = length(rq)
    kappas = Int[]
    for k in 1:max_kappa
        push!(kappas, -k)
        push!(kappas, k)
    end
    channels = DiracChannelBasis[]
    for kap in kappas
        l = kap > 0 ? kap : -kap - 1
        ltilde = kap > 0 ? l - 1 : l + 1
        j2 = 2 * abs(kap) - 1
        UG = zeros(Float64, N_quad, N_ho)
        dUG = zeros(Float64, N_quad, N_ho)
        UF = zeros(Float64, N_quad, N_ho)
        dUF = zeros(Float64, N_quad, N_ho)
        for iq in 1:N_quad
            r = rq[iq]
            for n in 0:(N_ho - 1)
                UG[iq, n + 1], dUG[iq, n + 1] = ho_radial_u_and_du(n, l, b, r)
                UF[iq, n + 1], dUF[iq, n + 1] = ho_radial_u_and_du(n, ltilde, b, r)
            end
        end
        ortho_err = max(norm(UG' * (wq .* UG) - I), norm(UF' * (wq .* UF) - I))
        @assert ortho_err < 1e-11 "HO radial orthogonality failed for kap=$kap: $ortho_err"

        D_u = dUG .+ (kap ./ rq) .* UG
        T_ul = HBC .* (UF' * (wq .* D_u))
        K_u = zeros(Float64, N_ho, N_ho)
        K_l = zeros(Float64, N_ho, N_ho)
        for n in 1:N_ho
            K_l[n, n] = -2.0 * NL3_PARAMS.M
        end
        push!(channels, DiracChannelBasis(kap, l, ltilde, j2, N_ho, UG, UF, T_ul, K_u, K_l))
    end
    return channels
end

function build_ho_meson_basis(rq::Vector{Float64}, wq::Vector{Float64}, b_bos::Float64, NB::Int)
    nq = length(rq)
    UB = zeros(Float64, nq, NB)
    dUB = zeros(Float64, nq, NB)
    @inbounds for iq in 1:nq
        r = rq[iq]
        for n in 0:(NB - 1)
            UB[iq, n + 1], dUB[iq, n + 1] = ho_radial_u_and_du(n, 0, b_bos, r)
        end
    end
    S_bos = UB' * (wq .* UB)
    @assert norm(S_bos - I) < 1e-11 "Boson HO basis orthogonality failed"
    K_bos = dUB' * (wq .* dUB)
    return (UB=UB, K_bos=K_bos, S_bos=S_bos)
end

function build_yukawa_kernel(m_mev::Float64, bos, rq::Vector{Float64}, wq::Vector{Float64})
    m = m_mev / HBC
    M_op = Symmetric(0.5 .* ((bos.K_bos .+ (m * m) .* bos.S_bos) .+ (bos.K_bos .+ (m * m) .* bos.S_bos)'))
    UR = bos.UB ./ rq
    return (UR * (M_op \ (UR' .* wq'))) ./ (4.0 * pi)
end

function build_coulomb_kernel(rq::Vector{Float64}, wq::Vector{Float64})
    nq = length(rq)
    G = zeros(Float64, nq, nq)
    @inbounds for j in 1:nq
        rp = rq[j]
        wj = wq[j] * E2_COUL
        for i in 1:nq
            G[i, j] = wj / max(rq[i], rp)
        end
    end
    return G
end

struct DiracLevel
    isospin::Symbol
    kappa::Int
    l::Int
    j2::Int
    n_rad::Int
    energy::Float64
    occ::Float64
    u_r::Vector{Float64}
    v_r::Vector{Float64}
    r2_exp::Float64
    schur_err::Float64
end

function bcs_solve_occupations(energies::Vector{Float64}, degs::Vector{Int},
                               r2s::Vector{Float64}, R_ws::Float64,
                               target_N::Int, G_pair::Float64)
    n_lev = length(energies)
    if G_pair <= 0.0
        occs = zeros(Float64, n_lev)
        rem = Float64(target_N)
        order = sortperm(energies)
        for idx in order
            take = min(rem, Float64(degs[idx]))
            occs[idx] = take / degs[idx]
            rem -= take
        end
        return (occs=occs, delta=0.0, lambda=0.0, e_pair=0.0)
    end

    order = sortperm(energies)
    cum = 0
    fermi_e = energies[order[1]]
    for idx in order
        cum += degs[idx]
        if cum >= target_N
            fermi_e = energies[idx]
            break
        end
    end
    r_cut_sq = (1.8 * R_ws)^2
    active = findall(i -> abs(energies[i] - fermi_e) <= 10.0 && r2s[i] <= r_cut_sq, 1:n_lev)
    fixed_below = findall(i -> (energies[i] < fermi_e - 10.0) && !(i in active), 1:n_lev)
    rem_N = Float64(target_N) - sum(degs[i] for i in fixed_below; init=0)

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
                num += degs[i] * 0.5 * (1.0 - de / Eqp)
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
            new_delta += G_pair * 0.25 * degs[i] * (delta / Eqp)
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

function solve_spherical_nl3(Z::Int, N::Int;
                             G_pair_p::Float64=0.0, G_pair_n::Float64=0.0,
                             N_ho::Int=16, N_quad::Int=0, R_max::Float64=0.0,
                             max_kap::Int=7, tol::Float64=1e-7, max_iter::Int=280,
                             include_uehling::Bool=false)
    A = Z + N
    b = HBC / sqrt(NL3_PARAMS.M * 41.0 * A^(-1.0 / 3.0))
    nq_use = N_quad > 0 ? N_quad : (A > 100 ? 180 : 140)
    rmax_use = R_max > 0.0 ? R_max : max(22.0, 13.0 * b)
    xg, wg = gauss_legendre_unit(nq_use)
    rq = 0.5 * rmax_use .* (xg .+ 1.0)
    wq = 0.5 * rmax_use .* wg

    channels = build_channel_bases(rq, wq, b, N_ho, max_kap)
    bos = build_ho_meson_basis(rq, wq, b / sqrt(2.0), 26)

    G_sig = build_yukawa_kernel(NL3_PARAMS.msig, bos, rq, wq)
    G_ome = build_yukawa_kernel(NL3_PARAMS.mome, bos, rq, wq)
    G_rho = build_yukawa_kernel(NL3_PARAMS.mrho, bos, rq, wq)
    G_cou = build_coulomb_kernel(rq, wq)
    if include_uehling
        add_uehling_potential!(G_cou, rq, wq)
    end

    R_ws = 1.24 * A^(1.0 / 3.0)
    ws = 1.0 ./ (1.0 .+ exp.((rq .- R_ws) ./ 0.65))
    sig_t = (380.0 / (NL3_PARAMS.gsig * HBC)) .* ws
    ome_0 = (310.0 / (NL3_PARAMS.gome * HBC)) .* ws
    rho_0 = zeros(Float64, nq_use)
    V_C   = (1.15 * Z * E2_COUL / max(R_ws, 1.0)) .* ws

    e_prev = 0.0
    etot = 0.0
    conv_err = Inf
    iters = 0
    converged = false
    levels_p = DiracLevel[]
    levels_n = DiracLevel[]
    rho_s_line = zeros(Float64, nq_use)
    rho_v_line = zeros(Float64, nq_use)
    rho_p_line = zeros(Float64, nq_use)
    rho_n_line = zeros(Float64, nq_use)
    delta_p = 0.0
    delta_n = 0.0
    krein_sea_min_abs = Inf

    for it in 1:max_iter
        iters = it
        Sr = -NL3_PARAMS.gsig * HBC .* sig_t
        Vome = NL3_PARAMS.gome * HBC .* ome_0
        Vrho_p = NL3_PARAMS.grho * HBC .* rho_0
        Vrho_n = -Vrho_p
        Vp_tot = Vome .+ Vrho_p .+ V_C
        Vn_tot = Vome .+ Vrho_n

        function solve_species(iso::Symbol, V_r::Vector{Float64}, target_num::Int, G_pair::Float64)
            all_e = Float64[]
            all_deg = Int[]
            all_r2 = Float64[]
            meta = Tuple{DiracChannelBasis, Int, Vector{Float64}, Vector{Float64}, Float64}[]
            for ch in channels
                M_eff_p = NL3_PARAMS.M .+ Sr .+ V_r
                M_eff_m = -(NL3_PARAMS.M .+ Sr) .+ V_r
                H_uu = ch.UG' * ((wq .* M_eff_p) .* ch.UG)
                H_ll = ch.UF' * ((wq .* M_eff_m) .* ch.UF)
                H = [H_uu  ch.T_ul';
                     ch.T_ul H_ll]
                H = 0.5 .* (H .+ H')
                F = eigen(Symmetric(H))
                neg_idx = findall(v -> v < 0.0, F.values)
                if !isempty(neg_idx)
                    krein_sea_min_abs = min(krein_sea_min_abs, minimum(abs.(F.values[neg_idx])))
                end
                pos_idx = findall(v -> v > 0.0, F.values)
                cnt = 0
                for idx in pos_idx
                    ev = F.values[idx]
                    ev > NL3_PARAMS.M + 35.0 && cnt >= 6 && break
                    cnt += 1
                    vec = F.vectors[:, idx]
                    cu = vec[1:ch.N_ho]
                    cl = vec[(ch.N_ho + 1):end]
                    schur_res = norm(ch.T_ul * cu + (H_ll - ev * I) * cl)
                    u_r = ch.UG * cu
                    v_r = ch.UF * cl
                    r2_orb = sum(wq .* (rq .^ 2) .* (u_r .^ 2 .+ v_r .^ 2))
                    push!(all_e, ev - NL3_PARAMS.M)
                    push!(all_deg, ch.j2 + 1)
                    push!(all_r2, r2_orb)
                    push!(meta, (ch, cnt, cu, cl, schur_res))
                end
            end
            bcs = bcs_solve_occupations(all_e, all_deg, all_r2, R_ws, target_num, G_pair)
            levs = DiracLevel[]
            line_s = zeros(Float64, nq_use)
            line_v = zeros(Float64, nq_use)
            e_sp_sum = 0.0
            for i in eachindex(all_e)
                occ = bcs.occs[i]
                deg = all_deg[i]
                n_occ = deg * occ
                ch, n_rad, cu, cl, schur_res = meta[i]
                u_r = ch.UG * cu
                v_r = ch.UF * cl
                r2_exp = sum(wq .* (rq .^ 2) .* (u_r .^ 2 .+ v_r .^ 2))
                if n_occ > 1e-14
                    @. line_s += n_occ * (u_r^2 - v_r^2)
                    @. line_v += n_occ * (u_r^2 + v_r^2)
                    e_sp_sum += n_occ * all_e[i]
                end
                push!(levs, DiracLevel(iso, ch.kappa, ch.l, ch.j2, n_rad, all_e[i], occ, u_r, v_r, r2_exp, schur_res))
            end
            return (levs=levs, line_s=line_s, line_v=line_v, e_sp=e_sp_sum,
                    delta=bcs.delta, e_pair=bcs.e_pair)
        end

        sp_p = solve_species(:p, Vp_tot, Z, G_pair_p)
        sp_n = solve_species(:n, Vn_tot, N, G_pair_n)
        levels_p = sp_p.levs
        levels_n = sp_n.levs
        delta_p = sp_p.delta
        delta_n = sp_n.delta

        rho_s_line .= sp_p.line_s .+ sp_n.line_s
        rho_p_line .= sp_p.line_v
        rho_n_line .= sp_n.line_v
        rho_v_line .= rho_p_line .+ rho_n_line

        src_sig = NL3_PARAMS.gsig .* rho_s_line .+ (4.0 * pi .* (rq .^ 2)) .* (NL3_PARAMS.g2 .* (sig_t .^ 2) .- NL3_PARAMS.g3 .* (sig_t .^ 3))
        sig_new = G_sig * src_sig
        ome_new = G_ome * (NL3_PARAMS.gome .* rho_v_line)
        rho_new = G_rho * (NL3_PARAMS.grho .* (rho_p_line .- rho_n_line))
        VC_new  = G_cou * rho_p_line

        e_fields = -0.5 * sum(wq .* (Sr .* rho_s_line .+ Vome .* rho_v_line .+
                                     Vrho_p .* rho_p_line .+ Vrho_n .* rho_n_line .+
                                     V_C .* rho_p_line))
        e_nonlin = HBC * sum(wq .* (4.0 * pi .* (rq .^ 2)) .*
                             ((1.0 / 6.0) * NL3_PARAMS.g2 .* (sig_t .^ 3) .- 0.25 * NL3_PARAMS.g3 .* (sig_t .^ 4)))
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

        if it > 10 && ediff < tol && field_diff < 1e-5
            converged = true
            break
        end
        e_prev = etot
    end

    int_rhos = sum(wq .* rho_s_line)
    int_rhop = sum(wq .* rho_p_line)
    int_rhon = sum(wq .* rho_n_line)
    rp_sq = sum(wq .* (rq .^ 2) .* rho_p_line) / int_rhop
    rn_sq = sum(wq .* (rq .^ 2) .* rho_n_line) / int_rhon
    r_ch = sqrt(rp_sq + 0.64)
    max_schur = max(maximum(l.schur_err for l in levels_p), maximum(l.schur_err for l in levels_n))

    return (
        Z=Z, N=N, A=A, iters=iters, converged=converged, conv_err=conv_err,
        E_tot=etot, B_per_A=-etot / A,
        r_p=sqrt(rp_sq), r_n=sqrt(rn_sq), r_skin=sqrt(rn_sq) - sqrt(rp_sq), r_ch=r_ch,
        int_rhos=int_rhos, int_rhop=int_rhop, int_rhon=int_rhon,
        S0=-NL3_PARAMS.gsig * HBC * sig_t[1], V0=NL3_PARAMS.gome * HBC * ome_0[1],
        delta_p=delta_p, delta_n=delta_n, max_schur=max_schur,
        krein_sea_min_abs=krein_sea_min_abs,
        levels_p=levels_p, levels_n=levels_n
    )
end

function find_level(levs::Vector{DiracLevel}, kappa::Int, n_rad::Int)
    idx = findfirst(l -> l.kappa == kappa && l.n_rad == n_rad, levs)
    idx === nothing && error("Level kappa=$kappa, n_rad=$n_rad not found")
    return levs[idx]
end

# ---------------------------------------------------------------------------
# Finite-Range Separable Tian-Ma-Ring NL3 RHB
# ---------------------------------------------------------------------------

function laguerre_half_quad(nq::Int)
    a = [2.0 * (k - 1) + 1.5 for k in 1:nq]
    b_off = [sqrt(k * (k + 0.5)) for k in 1:(nq - 1)]
    T = SymTridiagonal(a, b_off)
    F = eigen(T)
    x = F.values
    w = (0.5 * sqrt(pi)) .* (F.vectors[1, :] .^ 2)
    return x, w
end

function ho_R_poly_vec(Nmax::Int, l::Int, x::Float64)
    vals = zeros(Float64, Nmax + 1)
    alpha = l + 0.5
    r_pow = l == 0 ? 1.0 : x^(0.5 * l)
    L0 = 1.0
    lg0 = 0.5 * (log(2.0) - (0.5 * log(pi) + sum(log.(0.5 .+ (0:l)))))
    vals[1] = exp(lg0) * r_pow * L0
    if Nmax >= 1
        L1 = 1.0 + alpha - x
        lg1 = 0.5 * (log(2.0) - (0.5 * log(pi) + sum(log.(0.5 .+ (0:(1 + l))))))
        vals[2] = exp(lg1) * r_pow * L1
        La, Lb = L0, L1
        for k in 2:Nmax
            Lc = ((2k - 1 + alpha - x) * Lb - (k - 1 + alpha) * La) / k
            La, Lb = Lb, Lc
            lgk = 0.5 * (log(2.0) + sum(log.(1:k)) - (0.5 * log(pi) + sum(log.(0.5 .+ (0:(k + l))))))
            vals[k + 1] = exp(lgk) * r_pow * Lc
        end
    end
    return vals
end

function legendre_P(l::Int, c::Float64)
    l == 0 && return 1.0
    l == 1 && return c
    p0, p1 = 1.0, c
    for k in 2:l
        p2 = ((2k - 1) * c * p1 - (k - 1) * p0) / k
        p0, p1 = p1, p2
    end
    return p1
end

function tmr_relative_overlaps(Ncm::Int, b::Float64; a::Float64=A_TMR)
    ar2 = (a / b)^2
    ratio = (1.0 - ar2) / (1.0 + ar2)
    base_pref = (2.0 * pi * b * b)^(-0.75) * (1.0 + ar2)^(-1.5)
    P = zeros(Float64, Ncm)
    for n in 0:(Ncm - 1)
        log_fac = 0.5 * (
            sum(log.(1:(2n + 1)); init=0.0) -
            2.0 * n * log(2.0) -
            2.0 * sum(log.(1:n); init=0.0)
        )
        P[n + 1] = base_pref * exp(log_fac) * (ratio^n)
    end
    return P
end

"""
    build_tmr_moshinsky_tables(N_ho, max_l, b; a=A_TMR)

Exact Tian-Ma-Ring Talmi-Moshinsky separable pairing matrices `W_tables[l+1][N+1, n1+1, n2+1]`.
"""
function build_tmr_moshinsky_tables(N_ho::Int, max_l::Int, b::Float64; a::Float64=A_TMR)
    Ncm = 2 * (N_ho - 1) + max_l + 1
    nq = max(32, Ncm + 2)
    nu = max(18, (Ncm ÷ 2) + 6)
    x_q, w_q = laguerre_half_quad(nq)
    u_q, wu_q = gauss_legendre_unit(nu)

    R0_grid = zeros(Float64, Ncm, nq)
    for i in 1:nq
        R0_grid[:, i] .= ho_R_poly_vec(Ncm - 1, 0, x_q[i])
    end

    P_rel = tmr_relative_overlaps(Ncm, b; a=a)
    max_unitarity_err = 0.0
    W_tables = Vector{Array{Float64, 3}}(undef, max_l + 1)

    for l in 0:max_l
        K_mat = zeros(Float64, N_ho * N_ho, nq * nq)
        R1_buf = zeros(Float64, N_ho, nu)
        R2_buf = zeros(Float64, N_ho, nu)
        col = 0
        @inbounds for j in 1:nq
            yj = x_q[j]
            wj = w_q[j]
            for i in 1:nq
                col += 1
                xi = x_q[i]
                wij = w_q[i] * wj
                sxy = sqrt(xi * yj)
                for k in 1:nu
                    u = u_q[k]
                    x1 = max(0.0, 0.5 * (xi + yj + 2.0 * sxy * u))
                    x2 = max(0.0, 0.5 * (xi + yj - 2.0 * sxy * u))
                    den = sqrt(max(1e-30, (xi + yj)^2 - 4.0 * xi * yj * u^2))
                    cos12 = clamp((xi - yj) / den, -1.0, 1.0)
                    plw = wu_q[k] * wij * legendre_P(l, cos12)
                    R1_buf[:, k] .= ho_R_poly_vec(N_ho - 1, l, x1)
                    R2_buf[:, k] .= plw .* ho_R_poly_vec(N_ho - 1, l, x2)
                end
                K_mat[:, col] .= vec(R1_buf * transpose(R2_buf))
            end
        end

        K_3d = reshape(K_mat, N_ho * N_ho, nq, nq)
        C_l = zeros(Float64, N_ho * N_ho, Ncm, nq)
        Rt = transpose(R0_grid)
        @inbounds for j in 1:nq
            C_l[:, :, j] .= view(K_3d, :, :, j) * Rt
        end

        W_arr = zeros(Float64, Ncm, N_ho, N_ho)
        pref_M = 0.125 * sqrt(2.0 * l + 1.0)
        ls_fac = 1.0 / sqrt(2.0 * l + 1.0)
        @inbounds for n2 in 0:(N_ho - 1), n1 in 0:(N_ho - 1)
            row = n1 + 1 + n2 * N_ho
            E_pair = n1 + n2 + l
            sq_M = 0.0
            for N in 0:min(E_pair, Ncm - 1)
                n_rel = E_pair - N
                if 0 <= n_rel < Ncm
                    acc = 0.0
                    for j in 1:nq
                        acc += C_l[row, N + 1, j] * R0_grid[n_rel + 1, j]
                    end
                    M_val = pref_M * acc
                    if l <= 3 && n1 <= 2 && n2 <= 2
                        sq_M += M_val * M_val
                    end
                    W_arr[N + 1, n1 + 1, n2 + 1] = ls_fac * M_val * P_rel[n_rel + 1]
                end
            end
            if l == 0 && n1 == 0 && n2 == 0
                max_unitarity_err = max(max_unitarity_err, abs(sq_M - 1.0))
            elseif l == 1 && n1 == 0 && n2 == 0
                max_unitarity_err = max(max_unitarity_err, abs(sq_M - 1.0))
            end
        end
        W_tables[l + 1] = W_arr
    end
    @assert max_unitarity_err < 1e-11 "Talmi-Moshinsky unitarity failed: $max_unitarity_err"
    return W_tables
end

function solve_tmr_gap_equations(energies::Vector{Float64}, omegas::Vector{Float64},
                                 W_mat::Matrix{Float64}, target_num::Int;
                                 G_pair::Float64=G_TMR,
                                 init_deltas::Union{Nothing,Vector{Float64}}=nothing,
                                 max_inner::Int=180)
    n_lev = length(energies)
    order = sortperm(energies)

    cum = 0.0
    fermi_e = energies[order[1]]
    for idx in order
        cum += 2.0 * omegas[idx]
        if cum >= target_num
            fermi_e = energies[idx]
            break
        end
    end

    deltas = (init_deltas !== nothing && length(init_deltas) == n_lev && maximum(abs, init_deltas) > 1e-6) ?
             copy(init_deltas) :
             [abs(energies[i] - fermi_e) <= 12.0 ? 1.2 : 0.05 for i in 1:n_lev]
    v2 = zeros(Float64, n_lev)
    uv = zeros(Float64, n_lev)
    lam = fermi_e

    lo_bound = minimum(energies) - 30.0
    hi_bound = maximum(energies) + 30.0

    for it in 1:max_inner
        lo, hi = lo_bound, hi_bound
        for _ in 1:75
            mid = 0.5 * (lo + hi)
            num = 0.0
            @inbounds for i in 1:n_lev
                de = energies[i] - mid
                di = deltas[i]
                Eqp = sqrt(de * de + di * di)
                v2i = Eqp > 1e-14 ? 0.5 * (1.0 - de / Eqp) : (de < 0.0 ? 1.0 : 0.0)
                num += 2.0 * omegas[i] * v2i
            end
            if num < target_num
                lo = mid
            else
                hi = mid
            end
        end
        lam = 0.5 * (lo + hi)

        @inbounds for i in 1:n_lev
            de = energies[i] - lam
            di = deltas[i]
            Eqp = sqrt(de * de + di * di)
            if Eqp > 1e-14
                v2[i] = 0.5 * (1.0 - de / Eqp)
                uv[i] = 0.5 * (di / Eqp)
            else
                v2[i] = de < 0.0 ? 1.0 : 0.0
                uv[i] = 0.0
            end
        end

        Delta_N = G_pair .* (W_mat * (omegas .* uv))
        new_deltas = W_mat' * Delta_N

        err = maximum(abs, new_deltas .- deltas)
        @. deltas = 0.7 * new_deltas + 0.3 * deltas
        if maximum(abs, deltas) < 1e-7 && it > 25
            fill!(deltas, 0.0)
            fill!(uv, 0.0)
            rem = Float64(target_num)
            fill!(v2, 0.0)
            for idx in order
                cap = 2.0 * omegas[idx]
                take = min(rem, cap)
                v2[idx] = take / cap
                rem -= take
            end
            break
        end
        err < 1e-10 && break
    end

    uv_sum = 0.0
    gap_num = 0.0
    e_pair = 0.0
    if maximum(abs, deltas) > 0.0
        @inbounds for i in 1:n_lev
            de = energies[i] - lam
            di = deltas[i]
            Eqp = sqrt(de * de + di * di)
            if Eqp > 1e-14
                v2[i] = 0.5 * (1.0 - de / Eqp)
                uv[i] = 0.5 * (di / Eqp)
            end
            w_uv = omegas[i] * uv[i]
            uv_sum += w_uv
            gap_num += w_uv * deltas[i]
            e_pair -= w_uv * deltas[i]
        end
    end
    avg_gap = uv_sum > 1e-8 ? (gap_num / uv_sum) : 0.0
    return (occs=v2, deltas=deltas, avg_gap=avg_gap, lambda=lam, e_pair=e_pair)
end

"""
    solve_spherical_nl3_tmr(Z::Int, N::Int; N_ho=18, N_quad=180, NB=28, max_kap=8,
                            tol=1e-7, max_iter=280, include_uehling=true,
                            return_orbitals=false, debug_scf=false)

Self-consistent spherical NL3 Dirac-Walecka + cutoff-free finite-range separable
Tian-Ma-Ring RHB solver, with optional 1-loop QED Uehling vacuum polarization.
"""
function solve_spherical_nl3_tmr(Z::Int, N::Int;
                                 N_ho::Int=18, N_quad::Int=180, NB::Int=28,
                                 max_kap::Int=8, tol::Float64=1e-7, max_iter::Int=280,
                                 include_uehling::Bool=true,
                                 return_orbitals::Bool=false, debug_scf::Bool=false)
    A = Z + N
    b = HBC / sqrt(NL3_PARAMS.M * 41.0 * A^(-1.0 / 3.0))
    rmax_use = max(24.0, 13.5 * b)
    xg, wg = gauss_legendre_unit(N_quad)
    rq = 0.5 * rmax_use .* (xg .+ 1.0)
    wq = 0.5 * rmax_use .* wg

    channels = build_channel_bases(rq, wq, b, N_ho, max_kap)
    max_l = maximum(ch.l for ch in channels)
    W_tables = build_tmr_moshinsky_tables(N_ho, max_l, b; a=A_TMR)
    Ncm = size(W_tables[1], 1)
    bos = build_ho_meson_basis(rq, wq, b / sqrt(2.0), NB)
    G_sig = build_yukawa_kernel(NL3_PARAMS.msig, bos, rq, wq)
    G_ome = build_yukawa_kernel(NL3_PARAMS.mome, bos, rq, wq)
    G_rho = build_yukawa_kernel(NL3_PARAMS.mrho, bos, rq, wq)
    G_cou_dir = build_coulomb_kernel(rq, wq)
    G_ueh = include_uehling ? build_uehling_kernel_1d(rq, wq) : zeros(Float64, 0, 0)
    G_cou = include_uehling ? (G_cou_dir .+ G_ueh) : G_cou_dir

    R_ws = 1.24 * A^(1.0 / 3.0)
    ws = 1.0 ./ (1.0 .+ exp.((rq .- R_ws) ./ 0.65))
    sig_t = (380.0 / (NL3_PARAMS.gsig * HBC)) .* ws
    ome_0 = (310.0 / (NL3_PARAMS.gome * HBC)) .* ws
    rho_0 = zeros(Float64, N_quad)
    V_C   = (1.15 * Z * E2_COUL / max(R_ws, 1.0)) .* ws

    e_prev = 0.0
    etot = 0.0
    conv_err = Inf
    iters = 0
    scf_converged = false
    rho_s_line = zeros(Float64, N_quad)
    rho_v_line = zeros(Float64, N_quad)
    rho_p_line = zeros(Float64, N_quad)
    rho_n_line = zeros(Float64, N_quad)
    gap_p = 0.0
    gap_n = 0.0
    max_schur = 0.0
    krein_sea_min_abs = Inf
    last_sp_p = nothing
    last_sp_n = nothing
    diis_x = Vector{Vector{Float64}}()
    diis_r = Vector{Vector{Float64}}()
    m_diis = 10
    prev_deltas_p = Ref{Union{Nothing,Vector{Float64}}}(nothing)
    prev_deltas_n = Ref{Union{Nothing,Vector{Float64}}}(nothing)
    prev_occ_p = Ref(Float64[])
    prev_occ_n = Ref(Float64[])

    for it in 1:max_iter
        iters = it
        krein_sea_min_abs = Inf
        Sr     = -NL3_PARAMS.gsig * HBC .* sig_t
        Vome   =  NL3_PARAMS.gome * HBC .* ome_0
        Vrho_p =  NL3_PARAMS.grho * HBC .* rho_0
        Vrho_n = -Vrho_p
        Vp_tot = Vome .+ Vrho_p .+ V_C
        Vn_tot = Vome .+ Vrho_n

        function solve_species(V_r::Vector{Float64}, target_num::Int,
                               prev_d_ref::Base.RefValue{Union{Nothing,Vector{Float64}}},
                               prev_occ_ref::Base.RefValue{Vector{Float64}};
                               collect_orbitals::Bool=false)
            all_e = Float64[]
            all_om = Float64[]
            all_l = Int[]
            all_j2 = Int[]
            all_kap = Int[]
            cu_cols = Vector{Vector{Float64}}()
            u_cols = Vector{Vector{Float64}}()
            v_cols = Vector{Vector{Float64}}()
            sp_schur = 0.0

            for ch in channels
                M_eff_p =  (NL3_PARAMS.M .+ Sr .+ V_r)
                M_eff_m = -(NL3_PARAMS.M .+ Sr) .+ V_r
                H_uu = ch.UG' * ((wq .* M_eff_p) .* ch.UG)
                H_ll = ch.UF' * ((wq .* M_eff_m) .* ch.UF)
                H = [H_uu ch.T_ul'; ch.T_ul H_ll]
                H = 0.5 .* (H .+ H')
                F = eigen(Symmetric(H))

                for ev in F.values
                    if ev < 0.0
                        krein_sea_min_abs = min(krein_sea_min_abs, abs(ev))
                    end
                end

                om_ch = 0.5 * (ch.j2 + 1)
                pos_idx = findall(v -> v > 0.0, F.values)
                for idx in pos_idx
                    ev = F.values[idx]
                    vec = F.vectors[:, idx]
                    cu = vec[1:ch.N_ho]
                    cl = vec[(ch.N_ho + 1):end]
                    schur_res = norm(ch.T_ul * cu + (H_ll - ev * I) * cl)
                    sp_schur = max(sp_schur, schur_res)
                    u_r = ch.UG * cu
                    v_r = ch.UF * cl
                    push!(all_e, ev - NL3_PARAMS.M)
                    push!(all_om, om_ch)
                    push!(all_l, ch.l)
                    push!(all_j2, ch.j2)
                    push!(all_kap, ch.kappa)
                    push!(cu_cols, cu)
                    push!(u_cols, u_r)
                    push!(v_cols, v_r)
                end
            end

            n_orb = length(all_e)
            U_mat = reduce(hcat, u_cols)
            V_mat = reduce(hcat, v_cols)
            W_mat = zeros(Float64, Ncm, n_orb)
            @inbounds for i in 1:n_orb
                Wl = W_tables[all_l[i] + 1]
                cu = cu_cols[i]
                tmp = reshape(reshape(Wl, Ncm * N_ho, N_ho) * cu, Ncm, N_ho)
                W_mat[:, i] .= tmp * cu
            end

            d_seed = prev_d_ref[]
            bcs = solve_tmr_gap_equations(all_e, all_om, W_mat, target_num;
                                          init_deltas=(d_seed === nothing ? nothing : copy(d_seed)),
                                          max_inner=180)
            occs_use = bcs.occs

            occ_weights = (2.0 .* all_om) .* occs_use
            line_s = zeros(Float64, N_quad)
            line_v = zeros(Float64, N_quad)
            e_sp_sum = 0.0
            @inbounds for i in 1:n_orb
                nw = occ_weights[i]
                nw <= 1e-14 && continue
                e_sp_sum += nw * all_e[i]
                for q in 1:N_quad
                    u2 = U_mat[q, i]^2
                    v2 = V_mat[q, i]^2
                    line_s[q] += nw * (u2 - v2)
                    line_v[q] += nw * (u2 + v2)
                end
            end
            orb_pkg = nothing
            if collect_orbitals
                v_bcs = sqrt.(clamp.(bcs.occs, 0.0, 1.0))
                u_bcs = sqrt.(clamp.(1.0 .- bcs.occs, 0.0, 1.0))
                E_qp = [sqrt((all_e[i] - bcs.lambda)^2 + bcs.deltas[i]^2) for i in 1:n_orb]
                orb_pkg = (e_sp=all_e, E_qp=E_qp, u_bcs=u_bcs, v_bcs=v_bcs,
                           deltas=bcs.deltas, lambda=bcs.lambda,
                           omegas=all_om, W_mat=W_mat,
                           l=all_l, j2=all_j2, kappa=all_kap,
                           G_r=U_mat, F_r=V_mat)
            end
            return (line_s=line_s, line_v=line_v, e_sp=e_sp_sum, e_pair=bcs.e_pair,
                    avg_gap=bcs.avg_gap, deltas=bcs.deltas, max_schur=sp_schur, orbitals=orb_pkg)
        end

        sp_p = solve_species(Vp_tot, Z, prev_deltas_p, prev_occ_p; collect_orbitals=return_orbitals)
        sp_n = solve_species(Vn_tot, N, prev_deltas_n, prev_occ_n; collect_orbitals=return_orbitals)
        if prev_deltas_p[] === nothing || length(prev_deltas_p[]) != length(sp_p.deltas) ||
           prev_deltas_n[] === nothing || length(prev_deltas_n[]) != length(sp_n.deltas)
            prev_deltas_p[] = copy(sp_p.deltas)
            prev_deltas_n[] = copy(sp_n.deltas)
            empty!(diis_x)
            empty!(diis_r)
        end
        last_sp_p = sp_p.orbitals
        last_sp_n = sp_n.orbitals
        gap_p = sp_p.avg_gap
        gap_n = sp_n.avg_gap
        max_schur = max(sp_p.max_schur, sp_n.max_schur)

        rho_s_line .= sp_p.line_s .+ sp_n.line_s
        rho_p_line .= sp_p.line_v
        rho_n_line .= sp_n.line_v
        rho_v_line .= rho_p_line .+ rho_n_line

        src_sig = NL3_PARAMS.gsig .* rho_s_line .+ (4.0 * pi .* (rq .^ 2)) .* (NL3_PARAMS.g2 .* (sig_t .^ 2) .- NL3_PARAMS.g3 .* (sig_t .^ 3))
        sig_new = G_sig * src_sig
        ome_new = G_ome * (NL3_PARAMS.gome .* rho_v_line)
        rho_new = G_rho * (NL3_PARAMS.grho .* (rho_p_line .- rho_n_line))
        VC_new  = G_cou * rho_p_line

        e_fields = -0.5 * sum(wq .* (Sr .* rho_s_line .+ Vome .* rho_v_line .+
                                     Vrho_p .* rho_p_line .+ Vrho_n .* rho_n_line .+
                                     V_C .* rho_p_line))
        e_nonlin = HBC * sum(wq .* (4.0 * pi .* (rq .^ 2)) .*
                             ((1.0 / 6.0) * NL3_PARAMS.g2 .* (sig_t .^ 3) .- 0.25 * NL3_PARAMS.g3 .* (sig_t .^ 4)))
        e_cm = -0.75 * 41.0 * A^(-1.0 / 3.0)
        etot = sp_p.e_sp + sp_n.e_sp + sp_p.e_pair + sp_n.e_pair + e_fields + e_nonlin + e_cm

        field_diff = max(norm(sig_new .- sig_t, Inf), norm(ome_new .- ome_0, Inf),
                         norm(rho_new .- rho_0, Inf), norm(VC_new .- V_C, Inf) / 100.0)
        ediff = abs(etot - e_prev)
        conv_err = max(field_diff, ediff)

        if debug_scf && (it <= 10 || it % 5 == 0)
            @printf("  it=%3d E=%.6f ediff=%.2e field_diff=%.2e\n", it, etot, ediff, field_diff)
        end
        if it > 12 && ediff < tol && field_diff < 1e-5
            scf_converged = true
            break
        end

        x_cur = vcat(sig_t, ome_0, rho_0, V_C ./ 100.0, prev_deltas_p[] ./ 10.0, prev_deltas_n[] ./ 10.0)
        r_cur = vcat(sig_new .- sig_t, ome_new .- ome_0, rho_new .- rho_0, (VC_new .- V_C) ./ 100.0,
                     (sp_p.deltas .- prev_deltas_p[]) ./ 10.0, (sp_n.deltas .- prev_deltas_n[]) ./ 10.0)
        if !isempty(diis_r) && norm(r_cur) > 4.0 * norm(diis_r[end])
            empty!(diis_x)
            empty!(diis_r)
        end
        push!(diis_x, x_cur)
        push!(diis_r, r_cur)
        if length(diis_x) > m_diis
            popfirst!(diis_x)
            popfirst!(diis_r)
        end

        used_diis = false
        if it >= 6 && length(diis_r) >= 2
            while length(diis_r) >= 2
                k = length(diis_r)
                B = zeros(Float64, k + 1, k + 1)
                for i in 1:k, j in 1:k
                    B[i, j] = dot(diis_r[i], diis_r[j])
                end
                sc = max(maximum(abs, @view B[1:k, 1:k]), 1e-12)
                for i in 1:k
                    B[i, i] += 1e-7 * sc
                    B[i, k + 1] = -sc
                    B[k + 1, i] = -sc
                end
                rhs = zeros(Float64, k + 1)
                rhs[k + 1] = -sc
                sol_d = try
                    B \ rhs
                catch
                    Float64[]
                end
                if length(sol_d) == k + 1 && all(isfinite, sol_d) && sum(abs, @view sol_d[1:k]) < 25.0
                    x_next = zeros(Float64, length(x_cur))
                    beta = 0.40
                    for i in 1:k
                        @. x_next += sol_d[i] * (diis_x[i] + beta * diis_r[i])
                    end
                    nq = N_quad
                    npd = length(prev_deltas_p[])
                    nnd = length(prev_deltas_n[])
                    @. sig_t = x_next[1:nq]
                    @. ome_0 = x_next[(nq + 1):(2 * nq)]
                    @. rho_0 = x_next[(2 * nq + 1):(3 * nq)]
                    @. V_C   = 100.0 * x_next[(3 * nq + 1):(4 * nq)]
                    o_dp = 4 * nq
                    @. prev_deltas_p[] = max(0.0, 10.0 * x_next[(o_dp + 1):(o_dp + npd)])
                    @. prev_deltas_n[] = max(0.0, 10.0 * x_next[(o_dp + npd + 1):(o_dp + npd + nnd)])
                    used_diis = true
                    break
                else
                    popfirst!(diis_x)
                    popfirst!(diis_r)
                end
            end
        end
        if !used_diis
            mix = 0.25
            @. sig_t = (1.0 - mix) * sig_t + mix * sig_new
            @. ome_0 = (1.0 - mix) * ome_0 + mix * ome_new
            @. rho_0 = (1.0 - mix) * rho_0 + mix * rho_new
            @. V_C   = (1.0 - mix) * V_C   + mix * VC_new
            @. prev_deltas_p[] = (1.0 - mix) * prev_deltas_p[] + mix * sp_p.deltas
            @. prev_deltas_n[] = (1.0 - mix) * prev_deltas_n[] + mix * sp_n.deltas
        end
        e_prev = etot
    end

    int_rhos = sum(wq .* rho_s_line)
    int_rhop = sum(wq .* rho_p_line)
    int_rhon = sum(wq .* rho_n_line)
    rp_sq = sum(wq .* (rq .^ 2) .* rho_p_line) / int_rhop
    rn_sq = sum(wq .* (rq .^ 2) .* rho_n_line) / int_rhon
    r_ch = sqrt(rp_sq + 0.64)
    converged = scf_converged && abs(int_rhop - Z) < 1e-4 && abs(int_rhon - N) < 1e-4
    E_ueh = include_uehling ? 0.5 * sum(wq .* (G_ueh * rho_p_line) .* rho_p_line) : 0.0

    base_res = (
        Z=Z, N=N, A=A, N_ho=N_ho, iters=iters, converged=converged, conv_err=conv_err,
        E_tot=etot, B_per_A=-etot / A, r_ch=r_ch,
        r_skin=sqrt(rn_sq) - sqrt(rp_sq),
        gap_p=gap_p, gap_n=gap_n,
        int_rhos=int_rhos, int_rhop=int_rhop, int_rhon=int_rhon,
        krein_sea_min_abs=krein_sea_min_abs, max_schur=max_schur,
        include_uehling=include_uehling, E_ueh=E_ueh,
    )
    if return_orbitals
        return merge(base_res, (
            rq=rq, wq=wq, rp_sq=rp_sq, rn_sq=rn_sq,
            rho_p_line=rho_p_line, rho_n_line=rho_n_line,
            p_orbitals=last_sp_p, n_orbitals=last_sp_n
        ))
    end
    return base_res
end

end # module SphericalNL3RHB
