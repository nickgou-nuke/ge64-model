# SPDX-License-Identifier: Apache-2.0
"""
    CylindricalNL3RHB

Symmetry-adapted anisotropic cylindrical (`b_z != b_perp`) and reflection-asymmetric
(`:omega_pi` / `:omega_only`) 4-component NL3 Dirac-Walecka Relativistic Hartree-Bogoliubov
solver with cutoff-free 1D x 2D finite-range separable Tian-Ma-Ring pairing and optional
1-loop QED Uehling vacuum polarization.
"""
module CylindricalNL3RHB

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

if _find_module_up(:SphericalNL3RHB) === nothing
    include(joinpath(@__DIR__, "SphericalNL3RHB.jl"))
end
const _SPH = let m = _find_module_up(:SphericalNL3RHB)
    m !== nothing ? m : getfield(@__MODULE__, :SphericalNL3RHB)
end

const NL3_PARAMS = _SPH.NL3_PARAMS
const NL3 = _SPH.NL3_PARAMS
const HBC = _SPH.HBC
const E2_COUL = _SPH.E2_COUL
const G_TMR = _SPH.G_TMR
const A_TMR = _SPH.A_TMR

export AnisoCylindricalGrid, build_aniso_cylindrical_grid, solve_cylindrical_nl3_tmr
export BosonHelmholtz2D, build_aniso_boson_helmholtz_2d
export AxialBasisState, AxialSymBlock, build_symmetry_blocks
export build_tmr_z_table, build_tmr_perp_table, solve_cyl_tmr_gap_equations
export gauss_hermite_rule, gauss_laguerre_rule, hermite_poly_vec, hermite_ho_array
export laguerre_2d_poly_vec, laguerre_ho_array, chebyshev_T, elliptic_K
export eval_basis_column, compute_T_ul, build_orbital_w_vec!

# ---------------------------------------------------------------------------
# 1. Exact 1D Gauss-Hermite, 2D Gauss-Laguerre & Anisotropic Cylindrical Grid
# ---------------------------------------------------------------------------

function gauss_hermite_rule(n::Int)
    beta = [sqrt(k / 2.0) for k in 1:(n - 1)]
    F = eigen(SymTridiagonal(zeros(Float64, n), beta))
    return F.values, sqrt(pi) .* (F.vectors[1, :] .^ 2)
end

function gauss_laguerre_rule(n::Int)
    alpha = [Float64(2k - 1) for k in 1:n]
    beta = [Float64(k) for k in 1:(n - 1)]
    F = eigen(SymTridiagonal(alpha, beta))
    return F.values, F.vectors[1, :] .^ 2
end

function hermite_poly_vec(N_max::Int, u::Float64)
    vals = zeros(Float64, N_max + 1)
    p0 = pi^(-0.25)
    vals[1] = p0
    if N_max >= 1
        vals[2] = sqrt(2.0) * u * p0
        for n in 1:(N_max - 1)
            vals[n + 2] = sqrt(2.0 / (n + 1)) * u * vals[n + 1] -
                          sqrt(Float64(n) / (n + 1)) * vals[n]
        end
    end
    return vals
end

function hermite_ho_array(N_max::Int, b_z::Float64, z_nodes::Vector{Float64})
    nz_pts = length(z_nodes)
    P = zeros(Float64, nz_pts, N_max + 1)
    inv_sqrt_b = 1.0 / sqrt(b_z)
    p0 = pi^(-0.25) * inv_sqrt_b
    @inbounds for i in 1:nz_pts
        u = z_nodes[i] / b_z
        e = exp(-0.5 * u * u)
        P[i, 1] = p0 * e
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

function laguerre_2d_poly_vec(N_max::Int, L::Int, x::Float64)
    vals = zeros(Float64, N_max + 1)
    log_L = sum(log.(1:L); init=0.0)
    pref = sqrt(2.0)
    rpow = L == 0 ? 1.0 : x^(0.5 * L)
    L0 = 1.0
    vals[1] = pref * exp(-0.5 * log_L) * rpow * L0
    if N_max >= 1
        L1 = 1.0 + L - x
        vals[2] = pref * exp(-0.5 * (log_L + log(1.0 + L))) * rpow * L1
        La, Lb = L0, L1
        ln = 0.0
        lnL = log_L + log(1.0 + L)
        for n in 2:N_max
            Lc = ((2n - 1 + L - x) * Lb - (n - 1 + L) * La) / n
            ln += log(Float64(n))
            lnL += log(Float64(n + L))
            vals[n + 1] = pref * exp(0.5 * (ln - lnL)) * rpow * Lc
            La, Lb = Lb, Lc
        end
    end
    return vals
end

function laguerre_ho_array(N_max::Int, L_max::Int, b_r::Float64, eta_nodes::Vector{Float64})
    nr_pts = length(eta_nodes)
    R = zeros(Float64, nr_pts, N_max + 1, L_max + 1)
    pref = sqrt(2.0) / b_r
    @inbounds for Lam in 0:L_max
        log_fact_L = sum(log.(1:Lam); init=0.0)
        norm0 = pref * exp(-0.5 * log_fact_L)
        for i in 1:nr_pts
            eta = eta_nodes[i]
            env = exp(0.5 * Lam * log(eta) - 0.5 * eta)
            L0 = 1.0
            R[i, 1, Lam + 1] = norm0 * env * L0
            if N_max >= 1
                L1 = 1.0 + Lam - eta
                norm1 = pref * exp(-0.5 * (log_fact_L + log(1.0 + Lam)))
                R[i, 2, Lam + 1] = norm1 * env * L1
                La, Lb = L0, L1
                log_n = 0.0
                log_nL = log_fact_L + log(1.0 + Lam)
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

@inline function chebyshev_T(L::Int, c::Float64)
    L == 0 && return 1.0
    L == 1 && return c
    t0, t1 = 1.0, c
    for _ in 2:L
        t2 = 2.0 * c * t1 - t0
        t0, t1 = t1, t2
    end
    return t1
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

struct AnisoCylindricalGrid
    N_z::Int
    N_r::Int
    b_0::Float64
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

function build_aniso_cylindrical_grid(A_mass::Int; beta0::Float64=0.0,
                                      N_z::Int=30, N_r::Int=18,
                                      N_max::Int=16, L_max::Int=12)
    b0 = HBC / sqrt(NL3.M * 41.0 * A_mass^(-1.0 / 3.0))
    q = exp(sqrt(5.0 / (4.0 * pi)) * beta0)
    b_z = b0 * q^(1.0 / 3.0)
    b_r = b0 * q^(-1.0 / 6.0)
    @assert abs(b_z * b_r^2 - b0^3) < 1e-12

    xz, wz_gh = gauss_hermite_rule(N_z)
    xr, wr_gl = gauss_laguerre_rule(N_r)
    z = b_z .* xz
    r = b_r .* sqrt.(xr)
    wz = b_z .* wz_gh .* exp.(xz .^ 2)
    wr = 0.5 * (b_r^2) .* wr_gl .* exp.(xr)

    P_z = hermite_ho_array(N_max, b_z, z)
    R_r = laguerre_ho_array(N_max ÷ 2 + 2, L_max, b_r, xr)

    @assert norm(P_z[:, 1:min(14, N_max + 1)]' * (wz .* P_z[:, 1:min(14, N_max + 1)]) - I) < 1e-11
    for Lam in 0:min(6, L_max)
        nr_chk = min(size(R_r, 2), 7)
        @assert norm(R_r[:, 1:nr_chk, Lam + 1]' * (wr .* R_r[:, 1:nr_chk, Lam + 1]) - I) < 1e-11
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
        zj = z_2d[j]
        rj = r_2d[j]
        izj = (j - 1) ÷ N_r + 1
        irj = (j - 1) % N_r + 1
        eps2 = 0.08 * (dz_eff[izj]^2 + dr_eff[irj]^2)
        wj = E2_COUL * w2d[j]
        for i in 1:ng
            zi = z_2d[i]
            ri = r_2d[i]
            R2 = (zi - zj)^2 + (ri + rj)^2 + (i == j ? eps2 : 0.0)
            m = clamp((4.0 * ri * rj) / R2, 0.0, 1.0 - 1e-11)
            G_coul[i, j] = wj * (4.0 * elliptic_K(m) / sqrt(R2))
        end
    end

    return AnisoCylindricalGrid(N_z, N_r, b0, b_z, b_r, z, r, wz, wr, w2d, z_2d, r_2d, P_z, R_r, G_coul)
end

# ---------------------------------------------------------------------------
# 2. Exact Anisotropic 1D x 2D Cylindrical Tian-Ma-Ring Separable Pairing
# ---------------------------------------------------------------------------

function build_tmr_z_table(Nz_sp::Int, b_z::Float64; a::Float64=A_TMR)
    Ncm_z = 2 * (Nz_sp - 1) + 1
    az = a / b_z

    V_z = zeros(Float64, Ncm_z)
    for nz in 0:2:(Ncm_z - 1)
        m = nz ÷ 2
        df_ratio = sqrt(exp(sum(log.(1.0:2:(nz - 1)); init=0.0) - sum(log.(2.0:2:nz); init=0.0)))
        V_z[nz + 1] = (2.0 * pi * b_z^2)^(-0.25) * ((-1)^m) * df_ratio / sqrt(1.0 + az^2) *
                      ((1.0 - az^2) / (1.0 + az^2))^m
    end

    scale_u = 1.0 / sqrt(0.5 * (1.0 + 1.0 / (az^2)))
    xu, wu = gauss_hermite_rule(max(32, Ncm_z + 10))
    err_vz = 0.0
    for nz in 0:min(12, Ncm_z - 1)
        acc = 0.0
        for i in eachindex(xu)
            acc += wu[i] * hermite_poly_vec(nz, scale_u * xu[i])[nz + 1]
        end
        v_num = (2.0^0.25) * (sqrt(b_z) / sqrt(4.0 * pi * a^2)) * scale_u * acc
        err_vz = max(err_vz, abs(v_num - V_z[nz + 1]))
    end
    @assert err_vz < 1e-12 "1D V_z mismatch: $err_vz"

    nq = max(28, Ncm_z + 6)
    xg, wg = gauss_hermite_rule(nq)
    Pz = zeros(Float64, Ncm_z, nq)
    for i in 1:nq
        Pz[:, i] .= hermite_poly_vec(Ncm_z - 1, xg[i])
    end

    K12 = zeros(Float64, Nz_sp * Nz_sp, nq, nq)
    @inbounds for j in 1:nq, i in 1:nq
        Z = xg[i]; z = xg[j]
        wij = wg[i] * wg[j]
        p1 = hermite_poly_vec(Nz_sp - 1, (Z + z) / sqrt(2.0))
        p2 = hermite_poly_vec(Nz_sp - 1, (Z - z) / sqrt(2.0))
        idx = 0
        for n2 in 1:Nz_sp, n1 in 1:Nz_sp
            idx += 1
            K12[idx, i, j] = wij * p1[n1] * p2[n2]
        end
    end

    Cz = zeros(Float64, Nz_sp * Nz_sp, Ncm_z, nq)
    Pzt = transpose(Pz)
    @inbounds for j in 1:nq
        Cz[:, :, j] .= view(K12, :, :, j) * Pzt
    end

    Wz = zeros(Float64, Ncm_z, Nz_sp, Nz_sp)
    max_z_unitarity = 0.0
    @inbounds for n2 in 0:(Nz_sp - 1), n1 in 0:(Nz_sp - 1)
        row = n1 + 1 + n2 * Nz_sp
        E = n1 + n2
        sq_m = 0.0
        for Nz in 0:min(E, Ncm_z - 1)
            nz_rel = E - Nz
            acc = 0.0
            for j in 1:nq
                acc += Cz[row, Nz + 1, j] * Pz[nz_rel + 1, j]
            end
            sq_m += acc * acc
            if iseven(nz_rel)
                Wz[Nz + 1, n1 + 1, n2 + 1] = acc * V_z[nz_rel + 1]
            end
        end
        if n1 <= 4 && n2 <= 4
            max_z_unitarity = max(max_z_unitarity, abs(sq_m - 1.0))
        end
    end
    @assert max_z_unitarity < 1e-12 "1D z-Moshinsky unitarity failed: $max_z_unitarity"
    return Wz
end

function build_tmr_perp_table(Nr_sp::Int, L_max::Int, N_sh::Int, b_r::Float64; a::Float64=A_TMR)
    Ncm_p = N_sh + 1
    ap = a / b_r
    V_p = [(2.0 * pi * b_r^2)^(-0.5) * ((1.0 - ap^2)^np) / ((1.0 + ap^2)^(np + 1)) for np in 0:(Ncm_p - 1)]

    nq = max(28, Ncm_p + 10)
    ntheta = max(24, Ncm_p + 8)
    xr, wr = gauss_laguerre_rule(nq)
    theta = [(k - 0.5) * pi / ntheta for k in 1:ntheta]

    R0_grid = zeros(Float64, Ncm_p, nq)
    for i in 1:nq
        R0_grid[:, i] .= laguerre_2d_poly_vec(Ncm_p - 1, 0, xr[i])
    end

    s_p = 1.0 / (0.5 * (1.0 + 1.0 / (ap^2)))
    err_vp = 0.0
    for np in 0:min(10, Ncm_p - 1)
        acc = 0.0
        for i in eachindex(xr)
            acc += wr[i] * (1.0 / sqrt(2.0 * pi)) * laguerre_2d_poly_vec(np, 0, s_p * xr[i])[np + 1]
        end
        vp_num = sqrt(2.0) * pi * b_r * s_p / (4.0 * pi * a^2) * acc
        err_vp = max(err_vp, abs(vp_num - V_p[np + 1]))
    end
    @assert err_vp < 1e-12 "2D V_p mismatch: $err_vp"

    Wp_tables = Vector{Array{Float64, 3}}(undef, L_max + 1)
    M_low_E = zeros(Float64, 5, 5, L_max + 1)

    R0t = transpose(R0_grid)
    for L in 0:L_max
        K_mat = zeros(Float64, Nr_sp * Nr_sp, nq * nq)
        R1_buf = zeros(Float64, Nr_sp, ntheta)
        R2_buf = zeros(Float64, Nr_sp, ntheta)
        col = 0
        @inbounds for j in 1:nq
            yj = xr[j]
            wj = wr[j]
            for i in 1:nq
                col += 1
                xi = xr[i]
                wij = wj * wr[i] / ntheta
                sxy = sqrt(xi * yj)
                for k in 1:ntheta
                    ct = cos(theta[k])
                    x1 = max(0.0, 0.5 * (xi + yj + 2.0 * sxy * ct))
                    x2 = max(0.0, 0.5 * (xi + yj - 2.0 * sxy * ct))
                    den = sqrt(max(1e-30, (xi + yj)^2 - 4.0 * xi * yj * ct^2))
                    c12 = clamp((xi - yj) / den, -1.0, 1.0)
                    tlw = wij * chebyshev_T(L, c12)
                    R1_buf[:, k] .= laguerre_2d_poly_vec(Nr_sp - 1, L, x1)
                    R2_buf[:, k] .= tlw .* laguerre_2d_poly_vec(Nr_sp - 1, L, x2)
                end
                K_mat[:, col] .= vec(R1_buf * transpose(R2_buf))
            end
        end

        K_3d = reshape(K_mat, Nr_sp * Nr_sp, nq, nq)
        C_l = zeros(Float64, Nr_sp * Nr_sp, Ncm_p, nq)
        @inbounds for j in 1:nq
            C_l[:, :, j] .= view(K_3d, :, :, j) * R0t
        end

        Wp = zeros(Float64, Ncm_p, Nr_sp, Nr_sp)
        @inbounds for n2 in 0:(Nr_sp - 1), n1 in 0:(Nr_sp - 1)
            row = n1 + 1 + n2 * Nr_sp
            E = n1 + n2 + L
            for Np in 0:min(E, Ncm_p - 1)
                np_rel = E - Np
                if 0 <= np_rel < Ncm_p
                    acc = 0.0
                    for j in 1:nq
                        acc += C_l[row, Np + 1, j] * R0_grid[np_rel + 1, j]
                    end
                    M_val = 0.25 * acc
                    if E == 3 && n1 < 5 && n2 < 5 && Np == 2
                        M_low_E[n1 + 1, n2 + 1, L + 1] = M_val
                    end
                    Wp[Np + 1, n1 + 1, n2 + 1] = M_val * V_p[np_rel + 1]
                end
            end
        end
        Wp_tables[L + 1] = Wp
    end

    if N_sh >= 3 && Nr_sp >= 4 && L_max >= 3
        sq = 0.0
        for L in 0:3
            mult = L == 0 ? 1.0 : 2.0
            for n1 in 0:(3 - L)
                n2 = 3 - L - n1
                sq += mult * M_low_E[n1 + 1, n2 + 1, L + 1]^2
            end
        end
        comp_err = abs(sq - 1.0)
        @assert comp_err < 1e-11 "2D polar Moshinsky completeness failed at (Np=2,np=1): $comp_err"
    end
    return Wp_tables
end

# ---------------------------------------------------------------------------
# 3. Anisotropic Cylindrical Boson Helmholtz Meson Solver
# ---------------------------------------------------------------------------

struct BosonHelmholtz2D
    U_B::Matrix{Float64}
    inv_sig::Matrix{Float64}
    inv_ome::Matrix{Float64}
    inv_rho::Matrix{Float64}
end

function build_aniso_boson_helmholtz_2d(grid::AnisoCylindricalGrid; N_B::Int=16)
    bBz = grid.b_z
    bBr = grid.b_r
    PB = hermite_ho_array(N_B, bBz, grid.z)
    xr = (grid.r ./ bBr) .^ 2
    RB = laguerre_ho_array(N_B ÷ 2, 0, bBr, xr)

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

    S_raw = U_B' * (grid.w2d .* U_B)
    S_B = Symmetric(0.5 .* (S_raw .+ S_raw'))
    @assert norm(Matrix(S_B) - I) < 1e-10 "Anisotropic boson ortho err: $(norm(Matrix(S_B) - I))"

    K_B = zeros(Float64, M_B, M_B)
    inv_bBz2 = 1.0 / (bBz * bBz)
    inv_bBr2 = 1.0 / (bBr * bBr)
    for (i, (nz1, nr1)) in enumerate(states), (j, (nz2, nr2)) in enumerate(states)
        if nr1 == nr2
            if nz1 == nz2
                K_B[i, j] += inv_bBz2 * (nz1 + 0.5)
            elseif abs(nz1 - nz2) == 2
                nmax = max(nz1, nz2)
                K_B[i, j] -= 0.5 * inv_bBz2 * sqrt(Float64(nmax * (nmax - 1)))
            end
        end
        if nz1 == nz2
            if nr1 == nr2
                K_B[i, j] += inv_bBr2 * (2.0 * nr1 + 1.0)
            elseif abs(nr1 - nr2) == 1
                nmax = max(nr1, nr2)
                K_B[i, j] += inv_bBr2 * Float64(nmax)
            end
        end
    end
    K_B_sym = Symmetric(0.5 .* (K_B .+ K_B'))
    @assert minimum(eigvals(K_B_sym)) > 0.0

    function make_green(m_mev::Float64)
        m2 = (m_mev / HBC)^2
        M_op = Symmetric(Matrix(K_B_sym) .+ m2 .* Matrix(S_B))
        return U_B * (M_op \ (U_B' .* grid.w2d'))
    end

    return BosonHelmholtz2D(U_B, make_green(NL3.msig), make_green(NL3.mome), make_green(NL3.mrho))
end

# ---------------------------------------------------------------------------
# 4. Symmetry-Adapted Blocks: `sym_mode in (:omega_pi, :omega_only)`
# ---------------------------------------------------------------------------

struct AxialBasisState
    comp::Int
    nz::Int
    nr::Int
    lam::Int
end

struct AxialSymBlock
    omega2::Int
    parity::Int
    lam_m::Int
    lam_p::Int
    up1::Vector{AxialBasisState}
    up2::Vector{AxialBasisState}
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
end

function eval_basis_column(grid::AnisoCylindricalGrid, st::AxialBasisState)
    ng = grid.N_z * grid.N_r
    col = zeros(Float64, ng)
    idx = 0
    @inbounds for iz in 1:grid.N_z, ir in 1:grid.N_r
        idx += 1
        col[idx] = grid.P_z[iz, st.nz + 1] * grid.R_r[ir, st.nr + 1, st.lam + 1]
    end
    return col
end

function compute_T_ul(up_states::Vector{AxialBasisState}, lo_states::Vector{AxialBasisState},
                      lam_m::Int, lam_p::Int, b_z::Float64, b_r::Float64)
    nu = length(up_states)
    nl = length(lo_states)
    inv_bz = 1.0 / b_z
    inv_br = 1.0 / b_r
    T_ul = zeros(Float64, nu, nl)
    @inbounds for (i, u) in enumerate(up_states), (j, l) in enumerate(lo_states)
        if u.comp == 1 && l.comp == 1
            if u.nr == l.nr
                if u.nz == l.nz - 1
                    T_ul[i, j] += HBC * inv_bz * sqrt(l.nz / 2.0)
                elseif u.nz == l.nz + 1
                    T_ul[i, j] -= HBC * inv_bz * sqrt((l.nz + 1) / 2.0)
                end
            end
        elseif u.comp == 2 && l.comp == 2
            if u.nr == l.nr
                if u.nz == l.nz - 1
                    T_ul[i, j] -= HBC * inv_bz * sqrt(l.nz / 2.0)
                elseif u.nz == l.nz + 1
                    T_ul[i, j] += HBC * inv_bz * sqrt((l.nz + 1) / 2.0)
                end
            end
        elseif u.comp == 1 && l.comp == 2
            if u.nz == l.nz
                if u.nr == l.nr
                    T_ul[i, j] += HBC * inv_br * sqrt(Float64(l.nr + lam_p))
                elseif u.nr == l.nr + 1
                    T_ul[i, j] += HBC * inv_br * sqrt(Float64(l.nr + 1))
                end
            end
        elseif u.comp == 2 && l.comp == 1
            if u.nz == l.nz
                if u.nr == l.nr
                    T_ul[i, j] -= HBC * inv_br * sqrt(Float64(l.nr + lam_m + 1))
                elseif u.nr == l.nr - 1
                    T_ul[i, j] -= HBC * inv_br * sqrt(Float64(l.nr))
                end
            end
        end
    end
    return T_ul
end

function build_symmetry_blocks(grid::AnisoCylindricalGrid; N_sh::Int=12, max_omega2::Int=15,
                               sym_mode::Symbol=:omega_pi)
    @assert sym_mode in (:omega_pi, :omega_only)
    N_low = N_sh + 1
    blocks = AxialSymBlock[]
    ng = grid.N_z * grid.N_r

    for om2 in 1:2:max_omega2
        lam_m = (om2 - 1) ÷ 2
        lam_p = lam_m + 1
        lam_m > N_sh && continue

        up1_all = AxialBasisState[]
        up2_all = AxialBasisState[]
        lo1_all = AxialBasisState[]
        lo2_all = AxialBasisState[]

        for nz in 0:N_sh, nr in 0:(N_sh ÷ 2)
            nz + 2 * nr + lam_m <= N_sh && push!(up1_all, AxialBasisState(1, nz, nr, lam_m))
            nz + 2 * nr + lam_p <= N_sh && push!(up2_all, AxialBasisState(2, nz, nr, lam_p))
        end
        for nz in 0:N_low, nr in 0:(N_low ÷ 2)
            nz + 2 * nr + lam_m <= N_low && push!(lo1_all, AxialBasisState(1, nz, nr, lam_m))
            nz + 2 * nr + lam_p <= N_low && push!(lo2_all, AxialBasisState(2, nz, nr, lam_p))
        end

        parity_list = sym_mode == :omega_pi ? (1, -1) : (0,)

        if sym_mode == :omega_pi && !isempty(up1_all) && !isempty(lo1_all)
            up_all = vcat(up1_all, up2_all)
            lo_all = vcat(lo1_all, lo2_all)
            T_full = compute_T_ul(up_all, lo_all, lam_m, lam_p, grid.b_z, grid.b_r)
            max_cross = 0.0
            for (i, u) in enumerate(up_all), (j, l) in enumerate(lo_all)
                pu = iseven(u.nz + u.lam) ? 1 : -1
                pl = iseven(l.nz + l.lam) ? -1 : 1
                pu != pl && (max_cross = max(max_cross, abs(T_full[i, j])))
            end
            @assert max_cross < 1e-13 "Parity-odd T_ul leakage: $max_cross"
        end

        for par in parity_list
            keep_up(s) = par == 0 ? true : ((iseven(s.nz + s.lam) ? 1 : -1) == par)
            keep_lo(s) = par == 0 ? true : ((iseven(s.nz + s.lam) ? -1 : 1) == par)

            up1 = filter(keep_up, up1_all)
            up2 = filter(keep_up, up2_all)
            lo1 = filter(keep_lo, lo1_all)
            lo2 = filter(keep_lo, lo2_all)
            up_states = vcat(up1, up2)
            lo_states = vcat(lo1, lo2)
            isempty(up_states) && continue

            nu1 = length(up1); nu = length(up_states)
            nl1 = length(lo1); nl = length(lo_states)
            U1_grid = nu1 > 0 ? hcat([eval_basis_column(grid, s) for s in up1]...) : zeros(ng, 0)
            U2_grid = (nu - nu1) > 0 ? hcat([eval_basis_column(grid, s) for s in up2]...) : zeros(ng, 0)
            L1_grid = nl1 > 0 ? hcat([eval_basis_column(grid, s) for s in lo1]...) : zeros(ng, 0)
            L2_grid = (nl - nl1) > 0 ? hcat([eval_basis_column(grid, s) for s in lo2]...) : zeros(ng, 0)

            nu1 > 0 && @assert norm(U1_grid' * (grid.w2d .* U1_grid) - I) < 1e-10
            (nu - nu1) > 0 && @assert norm(U2_grid' * (grid.w2d .* U2_grid) - I) < 1e-10
            nl1 > 0 && @assert norm(L1_grid' * (grid.w2d .* L1_grid) - I) < 1e-10
            (nl - nl1) > 0 && @assert norm(L2_grid' * (grid.w2d .* L2_grid) - I) < 1e-10

            T_ul = compute_T_ul(up_states, lo_states, lam_m, lam_p, grid.b_z, grid.b_r)
            T_lu = Matrix(T_ul')
            H_kin = [zeros(nu, nu) T_ul;
                     T_lu          zeros(nl, nl)]
            push!(blocks, AxialSymBlock(om2, par, lam_m, lam_p, up1, up2,
                                        nu, nu1, nl, nl1,
                                        U1_grid, U2_grid, L1_grid, L2_grid, H_kin, T_lu))
        end
    end
    return blocks
end

function build_orbital_w_vec!(out::SubArray{Float64}, cu::Vector{Float64}, blk::AxialSymBlock,
                                Wz::Array{Float64, 3}, Wp_tables::Vector{Array{Float64, 3}},
                                Nz_sp::Int, Nr_sp::Int,
                                C_mat::Matrix{Float64}, tmp_zn::Matrix{Float64},
                                M_z::Matrix{Float64}, m_nr::Matrix{Float64},
                                W_blk::Matrix{Float64})
    Ncm_z = size(Wz, 1)
    Ncm_p = size(Wp_tables[1], 1)
    fill!(out, 0.0)

    function accum_comp!(c_sub::SubArray{Float64}, states::Vector{AxialBasisState}, lam::Int)
        isempty(states) && return
        fill!(C_mat, 0.0)
        @inbounds for (k, st) in enumerate(states)
            C_mat[st.nz + 1, st.nr + 1] = c_sub[k]
        end
        Wp = Wp_tables[lam + 1]
        @inbounds for Nz in 1:Ncm_z
            mul!(tmp_zn, view(Wz, Nz, :, :), C_mat)
            mul!(m_nr, transpose(C_mat), tmp_zn)
            row = view(M_z, Nz, :)
            for idx in 1:(Nr_sp * Nr_sp)
                row[idx] = m_nr[idx]
            end
        end
        Wp_flat = reshape(Wp, Ncm_p, Nr_sp * Nr_sp)
        mul!(W_blk, M_z, transpose(Wp_flat))
        @inbounds for k in eachindex(out)
            out[k] += W_blk[k]
        end
    end

    if blk.nu1 > 0
        accum_comp!(view(cu, 1:blk.nu1), blk.up1, blk.lam_m)
    end
    if blk.nu > blk.nu1
        accum_comp!(view(cu, (blk.nu1 + 1):blk.nu), blk.up2, blk.lam_p)
    end
    return out
end

# ---------------------------------------------------------------------------
# 5. Cutoff-Free Cylindrical TMR Separable BCS Gap Solver
# ---------------------------------------------------------------------------

function solve_cyl_tmr_gap_equations(energies::Vector{Float64}, W_mat::Matrix{Float64},
                                     target_N::Int; G_pair::Float64=G_TMR,
                                     deltas_init::Union{Nothing, Vector{Float64}}=nothing,
                                     lam_init::Union{Nothing, Float64}=nothing)
    n_lev = length(energies)
    order = sortperm(energies)

    cum = 0.0
    fermi_e = energies[order[1]]
    for idx in order
        cum += 2.0
        if cum >= target_N
            fermi_e = energies[idx]
            break
        end
    end

    deltas = (deltas_init !== nothing && length(deltas_init) == n_lev) ?
             copy(deltas_init) :
             [abs(energies[i] - fermi_e) <= 10.0 ? 1.2 : 0.05 for i in 1:n_lev]
    v2 = zeros(Float64, n_lev)
    uv = zeros(Float64, n_lev)
    lam = lam_init === nothing ? fermi_e : lam_init

    lo_bound = minimum(energies) - 25.0
    hi_bound = maximum(energies) + 25.0

    function solve_lam(d_vec::Vector{Float64}, lam_guess::Float64)
        @inline function num_at(mu::Float64)
            s = 0.0
            @inbounds for i in 1:n_lev
                de = energies[i] - mu
                di = d_vec[i]
                Eqp = sqrt(de * de + di * di)
                v2i = Eqp > 1e-14 ? 0.5 * (1.0 - de / Eqp) : (de < 0.0 ? 1.0 : 0.0)
                s += 2.0 * v2i
            end
            return s
        end
        span = 6.0
        lo = max(lo_bound, lam_guess - span)
        hi = min(hi_bound, lam_guess + span)
        while lo > lo_bound && num_at(lo) >= target_N
            span *= 2.0
            lo = max(lo_bound, lam_guess - span)
        end
        while hi < hi_bound && num_at(hi) <= target_N
            span *= 2.0
            hi = min(hi_bound, lam_guess + span)
        end
        for _ in 1:50
            mid = 0.5 * (lo + hi)
            if num_at(mid) < target_N
                lo = mid
            else
                hi = mid
            end
        end
        return 0.5 * (lo + hi)
    end

    for it in 1:200
        lam = solve_lam(deltas, lam)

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

        Delta_CM = G_pair .* (W_mat * uv)
        new_deltas = W_mat' * Delta_CM

        err = maximum(abs, new_deltas .- deltas)
        @. deltas = 0.7 * new_deltas + 0.3 * deltas
        if maximum(abs, deltas) < 1e-7 && it > 25
            fill!(deltas, 0.0)
            fill!(uv, 0.0)
            rem = Float64(target_N)
            fill!(v2, 0.0)
            for idx in order
                take = min(rem, 2.0)
                v2[idx] = take / 2.0
                rem -= take
                rem <= 0.0 && break
            end
            break
        end
        err < 1e-10 && break
    end

    uv_sum = 0.0
    gap_num = 0.0
    e_pair = 0.0
    if maximum(abs, deltas) > 0.0
        lam = solve_lam(deltas, lam)
        @inbounds for i in 1:n_lev
            de = energies[i] - lam
            di = deltas[i]
            Eqp = sqrt(de * de + di * di)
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
    return (occs=v2, deltas=deltas, avg_gap=avg_gap, e_pair=e_pair, lambda=lam)
end

# ---------------------------------------------------------------------------
# 6. Full Cylindrical NL3 + TMR Separable RHB Solver
# ---------------------------------------------------------------------------

"""
    hybrid_bch4_anderson_step!(R, R_prev, F_prev, H, iter; bch_warmup=15, gamma0=1.2, mcweeny_passes=2)

Performs one Grassmannian-preserving inner RHB density update on the generalized
projector `R` (`R^2 = R`):
- For `iter <= bch_warmup` (or when Anderson produces an uphill energy step), executes
  a 4th-order Baker-Campbell-Hausdorff unitary double-bracket step + McWeeny purification.
- For `iter > bch_warmup`, applies safeguarded rank-1 Anderson acceleration on the
  Riemannian gradient residual followed by McWeeny purification.
"""
function hybrid_bch4_anderson_step!(
    R::Matrix{T},
    R_prev::Union{Nothing, Matrix{T}},
    F_prev::Union{Nothing, Matrix{T}},
    H::AbstractMatrix{T},
    iter::Int;
    bch_warmup::Int=15,
    gamma0::Real=1.2,
    mcweeny_passes::Int=2,
) where {T<:Number}
    comm(A, B) = A * B - B * A
    h_sq = real(tr(H' * H))
    gamma_eff = Float64(gamma0) / (1.0 + sqrt(h_sq))
    Omega = comm(R, H)
    grad_norm = norm(Omega)

    function do_bch4(P_in)
        c1 = comm(Omega, P_in)
        c2 = comm(Omega, c1)
        c3 = comm(Omega, c2)
        c4 = comm(Omega, c3)
        g2 = gamma_eff * gamma_eff
        g3 = g2 * gamma_eff
        g4 = g2 * g2
        P_out = P_in .+ gamma_eff .* c1 .+ (0.5 * g2) .* c2 .+ ((1.0 / 6.0) * g3) .* c3 .+ ((1.0 / 24.0) * g4) .* c4
        for _ in 1:mcweeny_passes
            P2 = P_out * P_out
            P_out = 3 .* P2 .- 2 .* (P2 * P_out)
        end
        return P_out
    end

    F_curr = -gamma_eff .* comm(R, Omega)
    if iter <= bch_warmup || R_prev === nothing || F_prev === nothing
        R_next = do_bch4(R)
        return (R=R_next, R_prev=copy(R), F_prev=F_curr, grad_norm=grad_norm, used_bch=true)
    end

    dR = R .- R_prev
    dF = F_curr .- F_prev
    denom = real(tr(dF' * dF))
    if denom > 1e-28 * max(1e-12, real(tr(F_curr' * F_curr)))
        alpha = clamp(real(tr(dF' * F_curr)) / denom, -1.5, 1.5)
        R_cand = (R .+ F_curr) .- alpha .* (dR .+ dF)
        for _ in 1:max(mcweeny_passes, 4)
            P2 = R_cand * R_cand
            norm(P2 .- R_cand) < 1e-14 && break
            R_cand = 3 .* P2 .- 2 .* (P2 * R_cand)
        end
        if real(tr(R_cand * H)) <= real(tr(R * H)) + 1e-10
            return (R=R_cand, R_prev=copy(R), F_prev=F_curr, grad_norm=grad_norm, used_bch=false)
        end
    end

    R_next = do_bch4(R)
    return (R=R_next, R_prev=copy(R), F_prev=F_curr, grad_norm=grad_norm, used_bch=true)
end

"""
    solve_cylindrical_nl3_tmr(name, Z, N; ...)

Self-consistent axially symmetric or reflection-asymmetric NL3 + TMR RHB solver.
"""
function solve_cylindrical_nl3_tmr(name::String, Z::Int, N::Int;
                                   N_sh::Int=12, max_omega2::Int=15,
                                   sym_mode::Symbol=:omega_pi,
                                   beta0::Float64=0.0,
                                   beta2_seed::Float64=0.0, beta3_seed::Float64=0.0,
                                   N_z::Int=30, N_r::Int=18, N_B::Int=16,
                                   max_iter::Int=200, tol::Float64=2e-6,
                                   include_uehling::Bool=true,
                                   return_orbitals::Bool=false,
                                   use_diis::Bool=false,
                                   use_hybrid_grassmannian::Bool=false,
                                   bch_warmup::Int=15,
                                   mcweeny_passes::Int=2,
                                   init_fields=nothing,
                                   use_gpu::Bool=false)
    A = Z + N
    Nz_sp = N_sh + 1
    Nr_sp = (N_sh ÷ 2) + 1
    L_max = (max_omega2 + 1) ÷ 2 + 1

    grid = build_aniso_cylindrical_grid(A; beta0=beta0, N_z=N_z, N_r=N_r,
                                        N_max=max(N_sh + 4, N_B + 2), L_max=L_max)
    bos = build_aniso_boson_helmholtz_2d(grid; N_B=N_B)
    blocks = build_symmetry_blocks(grid; N_sh=N_sh, max_omega2=max_omega2, sym_mode=sym_mode)
    G_coul_eff = include_uehling ?
        (grid.G_coul .+ _SPH.build_uehling_kernel_2d(grid.z_2d, grid.r_2d, grid.w2d, grid.N_z, grid.N_r, grid.z, grid.r)) :
        grid.G_coul

    Wz = build_tmr_z_table(Nz_sp, grid.b_z; a=A_TMR)
    Wp_tables = build_tmr_perp_table(Nr_sp, L_max, N_sh, grid.b_r; a=A_TMR)

    ng = grid.N_z * grid.N_r
    Q20_op = @. 2.0 * (grid.z_2d^2) - (grid.r_2d^2)
    Q30_op = @. 2.0 * (grid.z_2d^3) - 3.0 * grid.z_2d * (grid.r_2d^2)

    R0 = 1.24 * A^(1.0 / 3.0)
    r_sph = sqrt.(grid.z_2d .^ 2 .+ grid.r_2d .^ 2)
    cos_t = grid.z_2d ./ max.(r_sph, 1e-8)
    P2 = 0.5 .* (3.0 .* cos_t .^ 2 .- 1.0)
    P3 = 0.5 .* (5.0 .* cos_t .^ 3 .- 3.0 .* cos_t)
    eff_b3 = sym_mode == :omega_pi ? 0.0 : beta3_seed
    R_def = @. R0 * (1.0 + beta2_seed * sqrt(5.0 / (4.0 * pi)) * P2 + eff_b3 * sqrt(7.0 / (4.0 * pi)) * P3)
    ws = 1.0 ./ (1.0 .+ exp.((r_sph .- R_def) ./ 0.65))

    sig_t = init_fields !== nothing ? copy(init_fields.sig_t) : (380.0 / (NL3.gsig * HBC)) .* ws
    ome_0 = init_fields !== nothing ? copy(init_fields.ome_0) : (310.0 / (NL3.gome * HBC)) .* ws
    rho_0 = init_fields !== nothing ? copy(init_fields.rho_0) : zeros(Float64, ng)
    V_C   = init_fields !== nothing ? copy(init_fields.V_C)   : (1.15 * Z * E2_COUL / max(R0, 1.0)) .* ws
    hyb_x_prev = Ref{Union{Nothing, Vector{Float64}}}(nothing)
    hyb_r_prev = Ref{Union{Nothing, Vector{Float64}}}(nothing)

    e_prev = 0.0; etot = 0.0; iters = 0
    ediff = Inf; fdiff = Inf
    scf_converged = false
    f_tol = max(5e-5, 20.0 * tol)
    q20_cur = 0.0; q30_cur = 0.0
    rho_s_3d = zeros(Float64, ng); rho_p_3d = zeros(Float64, ng); rho_n_3d = zeros(Float64, ng)
    delta_p = 0.0; delta_n = 0.0
    sea_min = Inf; max_schur = 0.0

    Ncm_z = size(Wz, 1)
    Ncm_p = size(Wp_tables[1], 1)
    Ncm_tot = Ncm_z * Ncm_p
    total_pos = sum(blk.nu for blk in blocks)
    C_buf = zeros(Float64, Nz_sp, Nr_sp)
    tmp_zn = zeros(Float64, Nz_sp, Nr_sp)
    M_z_buf = zeros(Float64, Ncm_z, Nr_sp * Nr_sp)
    m_nr_buf = zeros(Float64, Nr_sp, Nr_sp)
    W_blk_buf = zeros(Float64, Ncm_z, Ncm_p)
    W_pool = zeros(Float64, Ncm_tot, total_pos)
    last_deltas_p = Ref{Union{Nothing, Vector{Float64}}}(nothing)
    last_deltas_n = Ref{Union{Nothing, Vector{Float64}}}(nothing)
    last_lam_p = Ref{Union{Nothing, Float64}}(nothing)
    last_lam_n = Ref{Union{Nothing, Float64}}(nothing)

    last_occs_p = Ref{Vector{Float64}}(Float64[])
    last_occs_n = Ref{Vector{Float64}}(Float64[])
    last_uv_p = Ref{Vector{Float64}}(Float64[])
    last_uv_n = Ref{Vector{Float64}}(Float64[])
    last_e_p = Ref{Vector{Float64}}(Float64[])
    last_e_n = Ref{Vector{Float64}}(Float64[])
    last_meta_p = Ref{Any}(nothing)
    diis_v = Vector{Float64}[]
    diis_e = Vector{Float64}[]
    last_meta_n = Ref{Any}(nothing)

    for it in 1:max_iter
        iters = it
        sea_min = Inf
        Sr   = -NL3.gsig * HBC .* sig_t
        Vome =  NL3.gome * HBC .* ome_0
        Vrp  =  NL3.grho * HBC .* rho_0
        Vrn  = -Vrp
        Vp_tot = Vome .+ Vrp .+ V_C
        Vn_tot = Vome .+ Vrn

        function solve_sp(V_field::Vector{Float64}, target_num::Int,
                          d_ref::Ref{Union{Nothing, Vector{Float64}}},
                          l_ref::Ref{Union{Nothing, Float64}})
            all_e = Float64[]
            meta = Tuple{AxialSymBlock, Vector{Float64}, Vector{Float64}}[]
            col_ptr = 0
            for blk in blocks
                Mp = NL3.M .+ Sr .+ V_field
                Mm = -(NL3.M .+ Sr) .+ V_field
                H_uu = zeros(Float64, blk.nu, blk.nu)
                if blk.nu1 > 0
                    H_uu[1:blk.nu1, 1:blk.nu1] .= blk.U1_grid' * ((grid.w2d .* Mp) .* blk.U1_grid)
                end
                if blk.nu > blk.nu1
                    H_uu[(blk.nu1 + 1):blk.nu, (blk.nu1 + 1):blk.nu] .= blk.U2_grid' * ((grid.w2d .* Mp) .* blk.U2_grid)
                end
                H_ll = zeros(Float64, blk.nl, blk.nl)
                if blk.nl1 > 0
                    H_ll[1:blk.nl1, 1:blk.nl1] .= blk.L1_grid' * ((grid.w2d .* Mm) .* blk.L1_grid)
                end
                if blk.nl > blk.nl1
                    H_ll[(blk.nl1 + 1):blk.nl, (blk.nl1 + 1):blk.nl] .= blk.L2_grid' * ((grid.w2d .* Mm) .* blk.L2_grid)
                end
                H = copy(blk.H_kin)
                H[1:blk.nu, 1:blk.nu] .+= 0.5 .* (H_uu .+ H_uu')
                H[(blk.nu + 1):end, (blk.nu + 1):end] .+= 0.5 .* (H_ll .+ H_ll')
                H = 0.5 .* (H .+ H')
                F = eigen(Symmetric(H))
                neg = findall(<(0.0), F.values)
                !isempty(neg) && (sea_min = min(sea_min, minimum(abs.(F.values[neg]))))

                pos = findall(>(0.0), F.values)
                for idx in pos
                    ev = F.values[idx]
                    cu = F.vectors[1:blk.nu, idx]
                    cl = F.vectors[(blk.nu + 1):end, idx]
                    sres = norm(blk.T_lu * cu + (H_ll - ev * I) * cl)
                    max_schur = max(max_schur, sres)
                    col_ptr += 1
                    build_orbital_w_vec!(view(W_pool, :, col_ptr), cu, blk, Wz, Wp_tables, Nz_sp, Nr_sp,
                                         C_buf, tmp_zn, M_z_buf, m_nr_buf, W_blk_buf)
                    push!(all_e, ev - NL3.M)
                    push!(meta, (blk, cu, cl))
                end
            end

            W_mat = view(W_pool, :, 1:col_ptr)
            d_seed = (d_ref[] !== nothing && maximum(abs, d_ref[]) > 1e-4) ? d_ref[] : nothing
            bcs = solve_cyl_tmr_gap_equations(all_e, Matrix(W_mat), target_num;
                                              G_pair=G_TMR, deltas_init=d_seed, lam_init=l_ref[])
            d_ref[] = bcs.deltas
            l_ref[] = bcs.lambda
            uv_fin = similar(bcs.occs)
            @inbounds for i in eachindex(bcs.occs)
                uv_fin[i] = sqrt(max(0.0, bcs.occs[i] * (1.0 - bcs.occs[i]))) * sign(bcs.deltas[i])
            end

            rs = zeros(Float64, ng); rv = zeros(Float64, ng); e_sp = 0.0
            @inbounds for i in eachindex(all_e)
                n_occ = 2.0 * bcs.occs[i]
                n_occ <= 1e-13 && continue
                blk, cu, cl = meta[i]
                u1 = blk.nu1 > 0 ? blk.U1_grid * view(cu, 1:blk.nu1) : zeros(ng)
                u2 = blk.nu > blk.nu1 ? blk.U2_grid * view(cu, (blk.nu1 + 1):blk.nu) : zeros(ng)
                l1 = blk.nl1 > 0 ? blk.L1_grid * view(cl, 1:blk.nl1) : zeros(ng)
                l2 = blk.nl > blk.nl1 ? blk.L2_grid * view(cl, (blk.nl1 + 1):blk.nl) : zeros(ng)
                fac = n_occ / (2.0 * pi)
                @. rs += fac * ((u1^2 + u2^2) - (l1^2 + l2^2))
                @. rv += fac * ((u1^2 + u2^2) + (l1^2 + l2^2))
                e_sp += n_occ * all_e[i]
            end
            return (rs=rs, rv=rv, e_sp=e_sp, delta=bcs.avg_gap, e_pair=bcs.e_pair,
                    all_e=all_e, v2=bcs.occs, uv=uv_fin, deltas=bcs.deltas, meta=meta)
        end

        sp_p = solve_sp(Vp_tot, Z, last_deltas_p, last_lam_p)
        sp_n = solve_sp(Vn_tot, N, last_deltas_n, last_lam_n)
        if return_orbitals
            last_occs_p[] = sp_p.v2; last_occs_n[] = sp_n.v2
            last_uv_p[] = sp_p.uv; last_uv_n[] = sp_n.uv
            last_e_p[] = sp_p.all_e; last_e_n[] = sp_n.all_e
            last_meta_p[] = sp_p.meta; last_meta_n[] = sp_n.meta
        end
        delta_p = sp_p.delta; delta_n = sp_n.delta
        rho_p_3d .= sp_p.rv
        rho_n_3d .= sp_n.rv
        rho_s_3d .= sp_p.rs .+ sp_n.rs
        rho_v_3d = rho_p_3d .+ rho_n_3d

        src_sig = NL3.gsig .* rho_s_3d .+ NL3.g2 .* (sig_t .^ 2) .- NL3.g3 .* (sig_t .^ 3)
        sig_new = bos.inv_sig * src_sig
        ome_new = bos.inv_ome * (NL3.gome .* rho_v_3d)
        rho_new = bos.inv_rho * (NL3.grho .* (rho_p_3d .- rho_n_3d))
        VC_new  = G_coul_eff * rho_p_3d

        e_fields = -0.5 * 2.0 * pi * dot(grid.w2d, Sr .* rho_s_3d .+ Vome .* rho_v_3d .+
                                                   Vrp .* rho_p_3d .+ Vrn .* rho_n_3d .+
                                                   V_C .* rho_p_3d)
        e_nonlin = HBC * 2.0 * pi * dot(grid.w2d, (1.0 / 6.0) * NL3.g2 .* (sig_t .^ 3) .-
                                                  0.25 * NL3.g3 .* (sig_t .^ 4))
        e_cm = -0.75 * 41.0 * A^(-1.0 / 3.0)
        etot = sp_p.e_sp + sp_n.e_sp + sp_p.e_pair + sp_n.e_pair + e_fields + e_nonlin + e_cm

        fdiff = max(norm(sig_new .- sig_t, Inf), norm(ome_new .- ome_0, Inf), norm(rho_new .- rho_0, Inf))
        ediff = abs(etot - e_prev)
        if it > 12 && ediff < tol && fdiff < f_tol
            scf_converged = true
            break
        end

        e_vec_diis = (use_diis || use_hybrid_grassmannian) ? vcat(sig_new .- sig_t, ome_new .- ome_0, rho_new .- rho_0, (VC_new .- V_C) ./ 100.0) : Float64[]
        mix = it <= 8 ? 0.25 : 0.35
        @. sig_t = (1.0 - mix) * sig_t + mix * sig_new
        @. ome_0 = (1.0 - mix) * ome_0 + mix * ome_new
        @. rho_0 = (1.0 - mix) * rho_0 + mix * rho_new
        @. V_C   = (1.0 - mix) * V_C   + mix * VC_new

        if use_hybrid_grassmannian && it > bch_warmup
            x_cur = vcat(sig_t, ome_0, rho_0, V_C ./ 100.0)
            r_cur = e_vec_diis
            if hyb_x_prev[] !== nothing && hyb_r_prev[] !== nothing && etot <= e_prev + 1e-8
                dx = x_cur .- hyb_x_prev[]
                dr = r_cur .- hyb_r_prev[]
                denom_h = dot(dr, dr)
                if denom_h > 1e-28
                    alpha_h = clamp(dot(dr, r_cur) / denom_h, -1.5, 1.5)
                    x_acc = x_cur .- alpha_h .* (dx .+ mix .* dr)
                    if minimum(@view x_acc[1:ng]) >= -1e-4
                        sig_t .= x_acc[1:ng]
                        ome_0 .= x_acc[(ng + 1):(2 * ng)]
                        rho_0 .= x_acc[(2 * ng + 1):(3 * ng)]
                        V_C   .= 100.0 .* x_acc[(3 * ng + 1):(4 * ng)]
                    end
                end
            end
            hyb_x_prev[] = x_cur
            hyb_r_prev[] = r_cur
        end

        if use_diis && it >= 10
            if !isempty(diis_e) && norm(e_vec_diis) > 4.0 * max(norm(diis_e[end]), 1e-12)
                empty!(diis_v)
                empty!(diis_e)
            end
            push!(diis_v, vcat(sig_t, ome_0, rho_0, V_C ./ 100.0))
            push!(diis_e, e_vec_diis)
            if length(diis_v) > 8
                popfirst!(diis_v)
                popfirst!(diis_e)
            end
            mh = length(diis_v)
            if mh >= 2
                Bmat = zeros(Float64, mh + 1, mh + 1)
                for i in 1:mh, j in i:mh
                    bij = dot(diis_e[i], diis_e[j])
                    Bmat[i, j] = bij; Bmat[j, i] = bij
                end
                sc = max(maximum(abs, @view Bmat[1:mh, 1:mh]), 1e-12)
                for i in 1:mh
                    Bmat[i, i] += 1e-7 * sc
                    Bmat[i, mh + 1] = -sc
                    Bmat[mh + 1, i] = -sc
                end
                rhs_d = zeros(Float64, mh + 1)
                rhs_d[mh + 1] = -sc
                coeffs = try
                    Bmat \ rhs_d
                catch
                    nothing
                end
                if coeffs !== nothing && all(isfinite, coeffs) && sum(abs, @view coeffs[1:mh]) <= 15.0
                    v_new = zeros(Float64, 4 * ng)
                    for i in 1:mh
                        v_new .+= coeffs[i] .* diis_v[i]
                    end
                    if minimum(@view v_new[1:ng]) >= -1e-4
                        sig_t .= v_new[1:ng]
                        ome_0 .= v_new[(ng + 1):(2 * ng)]
                        rho_0 .= v_new[(2 * ng + 1):(3 * ng)]
                        V_C   .= 100.0 .* v_new[(3 * ng + 1):(4 * ng)]
                    end
                end
            end
        end

        e_prev = etot
    end

    rho_v_3d = rho_p_3d .+ rho_n_3d
    int_rs = 2.0 * pi * dot(grid.w2d, rho_s_3d)
    int_rp = 2.0 * pi * dot(grid.w2d, rho_p_3d)
    int_rn = 2.0 * pi * dot(grid.w2d, rho_n_3d)
    r2_p = 2.0 * pi * dot(grid.w2d, (grid.z_2d .^ 2 .+ grid.r_2d .^ 2) .* rho_p_3d) / int_rp
    r2_n = 2.0 * pi * dot(grid.w2d, (grid.z_2d .^ 2 .+ grid.r_2d .^ 2) .* rho_n_3d) / int_rn
    r_ch = sqrt(r2_p + 0.64)
    r_skin = sqrt(r2_n) - sqrt(r2_p)

    q20_cur = 2.0 * pi * dot(grid.w2d, Q20_op .* rho_v_3d)
    q30_cur = 2.0 * pi * dot(grid.w2d, Q30_op .* rho_v_3d)
    R0_A = 1.2 * A^(1.0 / 3.0)
    beta2 = sqrt(5.0 * pi) / (3.0 * A * R0_A^2) * q20_cur
    beta3 = sqrt(7.0 * pi) / (3.0 * A * R0_A^3) * q30_cur
    converged = scf_converged && abs(int_rp - Z) < 1e-4 && abs(int_rn - N) < 1e-4

    orb_pack = return_orbitals ? (
        e_p=last_e_p[], v2_p=last_occs_p[], uv_p=last_uv_p[], deltas_p=last_deltas_p[], meta_p=last_meta_p[],
        e_n=last_e_n[], v2_n=last_occs_n[], uv_n=last_uv_n[], deltas_n=last_deltas_n[], meta_n=last_meta_n[],
    ) : nothing

    return (
        name=name, sym_mode=sym_mode, iters=iters, converged=converged,
        E_tot=etot, B_per_A=-etot / A,
        beta2=beta2, beta3=beta3, q20=q20_cur, q22=0.0, r_ch=r_ch, r_skin=r_skin,
        krein_ratio=int_rs / (int_rp + int_rn), int_rp=int_rp, int_rn=int_rn,
        delta_p=delta_p, delta_n=delta_n, max_schur=max_schur, sea_min=sea_min,
        blocks=blocks, grid=grid, sig_t=sig_t, ome_0=ome_0, rho_0=rho_0, V_C=V_C,
        include_uehling=include_uehling, orbitals=orb_pack
    )
end

end # module CylindricalNL3RHB
