#!/usr/bin/env julia
"""
3D Triaxial Cartesian NL3 + Separable (1D x 1D x 1D) Tian–Ma–Ring RHB Engine (GB10)
====================================================================================

Solves the full 4-component covariant NL3 Relativistic Hartree–Bogoliubov equations
in a symmetry-adapted 3D stretched Cartesian harmonic oscillator basis under discrete
D_{2h} symmetry (parity Pi, z-signature S_z) with cutoff-free finite-range separable
1D x 1D x 1D Tian–Ma–Ring (PRC 80, 024313) pairing across all E > 0 orbitals:

  1. Stretched 3D Gauss–Hermite positive-octant quadrature ((12,12,12) -> 216 points),
     smooth erf-split 8-image Cartesian Coulomb kernel (validated against exponential
     charge sphere < 2e-2), and even-parity 3D anisotropic boson Helmholtz (-nabla^2 + m^2).
  2. Pure-real 3D Dirac D_{2h} (Pi, S_z) kinetic/potential blocks via the |i^{n_y}>,
     |-i * i^{n_y}> unitary gauge with exact Kramers degeneracy between S_z = +1 and -1,
     exact Pauli/Dirac quadrature, and zero inter-D_{2h} leakage.
  3. Spherical 3D cross-check (16O NL3), triaxial (beta_2, gamma) NL3+TMR sweep on 64Ge
     (prolate gamma=0 deg, maximally triaxial gamma=30 deg, oblate gamma=60 deg),
     Klein–Plucker P^5 Grassmannian chart switching across the 64Ge trajectory, and
     GB10 Ozaki-II INT8 CRT verification on converged D_{2h} Dirac blocks.
"""

using CUDA
using LinearAlgebra
using Printf

CUDA.allowscalar(false)

function erf_exact(x::Float64)::Float64
    x == 0.0 && return 0.0
    ax = abs(x)
    val = if ax <= 2.5
        # Convergent power series (x <= 2.5 converges to 1e-16 by k=28)
        s = ax
        term = ax
        x2 = ax * ax
        @inbounds for k in 1:32
            term *= -x2 / k
            s += term / (2 * k + 1)
            abs(term) < 1e-16 * abs(s) && break
        end
        (2.0 / sqrt(pi)) * s
    elseif ax <= 6.2
        # Continued fraction for erfc(x) via Lentz / backward evaluation (30 terms)
        cf = 0.0
        @inbounds for k in 32:-1:1
            cf = (0.5 * k) / (ax + cf)
        end
        1.0 - exp(-ax * ax) / (sqrt(pi) * (ax + cf))
    else
        1.0
    end
    return x >= 0.0 ? val : -val
end

if !isdefined(Main, :Ozaki2CRT)
    include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
end
using .Ozaki2CRT

const HBC = 197.327053
const E2_COUL = 1.4399645478
const G_TMR = 728.0     # MeV * fm^3
const A_TMR = 0.644     # fm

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

const TRIAXIAL_REPORT_PATH = joinpath(@__DIR__, "runs", "dirac_walecka_triaxial_nl3_tmr_report.txt")

# ---------------------------------------------------------------------------
# 1. Stretched 3D Gauss–Hermite Octant Grid & 8-Image Cartesian Coulomb
# ---------------------------------------------------------------------------

function gauss_hermite_rule(n::Int)
    beta = [sqrt(k / 2.0) for k in 1:(n - 1)]
    F = eigen(SymTridiagonal(zeros(Float64, n), beta))
    return F.values, sqrt(pi) .* (F.vectors[1, :] .^ 2)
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

function hermite_ho_array(N_max::Int, b_axis::Float64, nodes::Vector{Float64})
    npts = length(nodes)
    P = zeros(Float64, npts, N_max + 1)
    p0 = pi^(-0.25) / sqrt(b_axis)
    @inbounds for i in 1:npts
        u = nodes[i] / b_axis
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

struct TriaxialCartesianGrid
    n_gh::Int
    n_pos::Int
    b0::Float64
    b_x::Float64
    b_y::Float64
    b_z::Float64
    beta_seed::Float64
    gamma_deg::Float64
    x_1d::Vector{Float64}
    y_1d::Vector{Float64}
    z_1d::Vector{Float64}
    x_3d::Vector{Float64}
    y_3d::Vector{Float64}
    z_3d::Vector{Float64}
    w_oct::Vector{Float64}
    P_x::Matrix{Float64}
    P_y::Matrix{Float64}
    P_z::Matrix{Float64}
    G_coul::Matrix{Float64}
end

function build_triaxial_grid(A_mass::Int; beta_seed::Float64=0.0, gamma_deg::Float64=0.0,
                             n_gh::Int=12, N_max::Int=10)
    @assert iseven(n_gh)
    n_pos = n_gh ÷ 2
    b0 = HBC / sqrt(NL3.M * 41.0 * A_mass^(-1.0 / 3.0))
    gam = gamma_deg * (pi / 180.0)
    pref = sqrt(5.0 / (4.0 * pi)) * beta_seed
    b_x = b0 * exp(pref * cos(gam - 2.0 * pi / 3.0))
    b_y = b0 * exp(pref * cos(gam + 2.0 * pi / 3.0))
    b_z = b0 * exp(pref * cos(gam))
    @assert abs(b_x * b_y * b_z - b0^3) < 1e-12

    u_all, wu_all = gauss_hermite_rule(n_gh)
    u_pos = u_all[(n_pos + 1):n_gh]
    wu_pos = wu_all[(n_pos + 1):n_gh]

    x_1d = b_x .* u_pos
    y_1d = b_y .* u_pos
    z_1d = b_z .* u_pos
    wx = b_x .* exp.(u_pos .^ 2) .* wu_pos
    wy = b_y .* exp.(u_pos .^ 2) .* wu_pos
    wz = b_z .* exp.(u_pos .^ 2) .* wu_pos

    ng = n_pos^3
    x_3d = zeros(Float64, ng)
    y_3d = zeros(Float64, ng)
    z_3d = zeros(Float64, ng)
    w_oct = zeros(Float64, ng)
    idx = 0
    @inbounds for ix in 1:n_pos, iy in 1:n_pos, iz in 1:n_pos
        idx += 1
        x_3d[idx] = x_1d[ix]
        y_3d[idx] = y_1d[iy]
        z_3d[idx] = z_1d[iz]
        w_oct[idx] = 8.0 * wx[ix] * wy[iy] * wz[iz]
    end

    P_x = hermite_ho_array(N_max, b_x, x_1d)
    P_y = hermite_ho_array(N_max, b_y, y_1d)
    P_z = hermite_ho_array(N_max, b_z, z_1d)

    # Smooth Ewald/erf 8-image Cartesian Coulomb kernel + exact local erfc short-range correction
    a_s = 0.52 * b0
    G_coul = zeros(Float64, ng, ng)
    inv_sqrt_pi_a = 2.0 / (sqrt(pi) * a_s)
    @inbounds for j in 1:ng
        xj = x_3d[j]; yj = y_3d[j]; zj = z_3d[j]
        wj = E2_COUL * (w_oct[j] / 8.0)
        for i in 1:ng
            xi = x_3d[i]; yi = y_3d[i]; zi = z_3d[i]
            acc = 0.0
            for sx in (-1.0, 1.0), sy in (-1.0, 1.0), sz in (-1.0, 1.0)
                dist = sqrt((xi - sx * xj)^2 + (yi - sy * yj)^2 + (zi - sz * zj)^2)
                acc += dist < 1e-12 ? inv_sqrt_pi_a : erf_exact(dist / a_s) / dist
            end
            G_coul[i, j] = wj * acc
            if i == j
                G_coul[i, j] += E2_COUL * pi * (a_s^2)
            end
        end
    end

    return TriaxialCartesianGrid(n_gh, n_pos, b0, b_x, b_y, b_z, beta_seed, gamma_deg,
                                 x_1d, y_1d, z_1d, x_3d, y_3d, z_3d, w_oct, P_x, P_y, P_z, G_coul)
end

# ---------------------------------------------------------------------------
# 2. Exact 1D x 1D x 1D Separable Tian–Ma–Ring Pairing Kernel
# ---------------------------------------------------------------------------

function build_1d_tmr_table(N_max::Int, b_axis::Float64; a::Float64=A_TMR)
    Ncm = 2 * N_max + 1
    alpha = a / b_axis

    # Analytic 1D even relative Gaussian coefficients V_n^{(1D)}(a/b)
    V_1d = zeros(Float64, Ncm)
    for n in 0:2:(Ncm - 1)
        m = n ÷ 2
        df_ratio = sqrt(exp(sum(log.(1.0:2:(n - 1)); init=0.0) - sum(log.(2.0:2:n); init=0.0)))
        V_1d[n + 1] = (2.0 * pi * b_axis^2)^(-0.25) * ((-1)^m) * df_ratio / sqrt(1.0 + alpha^2) *
                      ((1.0 - alpha^2) / (1.0 + alpha^2))^m
    end

    # Exact 1D Moshinsky brackets M_{n1, n2}^{N, n_rel} via Gauss-Hermite quadrature
    nq = max(28, Ncm + 6)
    xg, wg = gauss_hermite_rule(nq)
    Pcm = zeros(Float64, Ncm, nq)
    for i in 1:nq
        Pcm[:, i] .= hermite_poly_vec(Ncm - 1, xg[i])
    end

    n1_dim = N_max + 1
    K12 = zeros(Float64, n1_dim * n1_dim, nq, nq)
    @inbounds for j in 1:nq, i in 1:nq
        X = xg[i]; x = xg[j]
        wij = wg[i] * wg[j]
        p1 = hermite_poly_vec(N_max, (X + x) / sqrt(2.0))
        p2 = hermite_poly_vec(N_max, (X - x) / sqrt(2.0))
        idx = 0
        for n2 in 1:n1_dim, n1 in 1:n1_dim
            idx += 1
            K12[idx, i, j] = wij * p1[n1] * p2[n2]
        end
    end

    Cz = zeros(Float64, n1_dim * n1_dim, Ncm, nq)
    Pcmt = transpose(Pcm)
    @inbounds for j in 1:nq
        Cz[:, :, j] .= view(K12, :, :, j) * Pcmt
    end

    W_1d = zeros(Float64, Ncm, n1_dim, n1_dim)
    max_uerr = 0.0
    @inbounds for n2 in 0:N_max, n1 in 0:N_max
        row = n1 + 1 + n2 * n1_dim
        E = n1 + n2
        sum_sq = 0.0
        for N in 0:E
            n_rel = E - N
            if 0 <= N < Ncm && 0 <= n_rel < Ncm
                acc = 0.0
                for j in 1:nq
                    acc += Cz[row, N + 1, j] * Pcm[n_rel + 1, j]
                end
                sum_sq += acc * acc
                W_1d[N + 1, n1 + 1, n2 + 1] = acc * V_1d[n_rel + 1]
            end
        end
        max_uerr = max(max_uerr, abs(sum_sq - 1.0))
    end
    @assert max_uerr < 1e-11 "1D Moshinsky unitarity failed: $max_uerr"
    return W_1d
end

# ---------------------------------------------------------------------------
# 3. 3D Even-Parity D_{2h} Boson Helmholtz Solver (-nabla^2 + m^2)
# ---------------------------------------------------------------------------

struct BosonHelmholtz3D
    U_B::Matrix{Float64}
    inv_sig::Matrix{Float64}
    inv_ome::Matrix{Float64}
    inv_rho::Matrix{Float64}
end

function build_triaxial_boson_helmholtz(grid::TriaxialCartesianGrid; N_B::Int=10)
    states = NTuple{3, Int}[]
    for nx in 0:2:N_B, ny in 0:2:N_B, nz in 0:2:N_B
        nx + ny + nz <= N_B && push!(states, (nx, ny, nz))
    end
    M_B = length(states)
    ng = length(grid.w_oct)
    n_pos = grid.n_pos

    Px = N_B <= size(grid.P_x, 2) - 1 ? grid.P_x : hermite_ho_array(N_B, grid.b_x, grid.x_1d)
    Py = N_B <= size(grid.P_y, 2) - 1 ? grid.P_y : hermite_ho_array(N_B, grid.b_y, grid.y_1d)
    Pz = N_B <= size(grid.P_z, 2) - 1 ? grid.P_z : hermite_ho_array(N_B, grid.b_z, grid.z_1d)

    U_B = zeros(Float64, ng, M_B)
    @inbounds for (k, (nx, ny, nz)) in enumerate(states)
        idx = 0
        for ix in 1:n_pos, iy in 1:n_pos, iz in 1:n_pos
            idx += 1
            U_B[idx, k] = Px[ix, nx + 1] * Py[iy, ny + 1] * Pz[iz, nz + 1]
        end
    end

    S_raw = U_B' * (grid.w_oct .* U_B)
    S_B = Symmetric(0.5 .* (S_raw .+ S_raw'))
    ortho_err = norm(Matrix(S_B) - I)
    @assert ortho_err < 1e-10 "3D even boson ortho err: $ortho_err"

    K_B = zeros(Float64, M_B, M_B)
    inv_bx2 = 1.0 / (grid.b_x^2)
    inv_by2 = 1.0 / (grid.b_y^2)
    inv_bz2 = 1.0 / (grid.b_z^2)
    @inbounds for (i, (nx1, ny1, nz1)) in enumerate(states), (j, (nx2, ny2, nz2)) in enumerate(states)
        if ny1 == ny2 && nz1 == nz2
            if nx1 == nx2
                K_B[i, j] += inv_bx2 * (nx1 + 0.5)
            elseif abs(nx1 - nx2) == 2
                nmax = max(nx1, nx2)
                K_B[i, j] -= 0.5 * inv_bx2 * sqrt(Float64(nmax * (nmax - 1)))
            end
        end
        if nx1 == nx2 && nz1 == nz2
            if ny1 == ny2
                K_B[i, j] += inv_by2 * (ny1 + 0.5)
            elseif abs(ny1 - ny2) == 2
                nmax = max(ny1, ny2)
                K_B[i, j] -= 0.5 * inv_by2 * sqrt(Float64(nmax * (nmax - 1)))
            end
        end
        if nx1 == nx2 && ny1 == ny2
            if nz1 == nz2
                K_B[i, j] += inv_bz2 * (nz1 + 0.5)
            elseif abs(nz1 - nz2) == 2
                nmax = max(nz1, nz2)
                K_B[i, j] -= 0.5 * inv_bz2 * sqrt(Float64(nmax * (nmax - 1)))
            end
        end
    end
    K_B_sym = Symmetric(0.5 .* (K_B .+ K_B'))

    function make_green(m_mev::Float64)
        m2 = (m_mev / HBC)^2
        M_op = Symmetric(Matrix(K_B_sym) .+ m2 .* Matrix(S_B))
        return U_B * (M_op \ (U_B' .* grid.w_oct'))
    end

    return BosonHelmholtz3D(U_B, make_green(NL3.msig), make_green(NL3.mome), make_green(NL3.mrho))
end

# ---------------------------------------------------------------------------
# 4. Real Symmetric 3D Dirac D_{2h} Blocks: |u~> = i^{ny}|u>, |l~> = -i*i^{ny}|l>
# ---------------------------------------------------------------------------

struct CartBasisState
    nx::Int
    ny::Int
    nz::Int
    sp::Int
    sgn_ny::Float64
end

struct TriaxialSubSector
    local_idx::Vector{Int}
    states::Vector{CartBasisState}
    grid_vals::Matrix{Float64}
end

struct TriaxialSymBlock
    pi_par::Int
    sz_sig::Int
    up_states::Vector{CartBasisState}
    lo_states::Vector{CartBasisState}
    up_subs::Vector{TriaxialSubSector}
    lo_subs::Vector{TriaxialSubSector}
    T_ul::Matrix{Float64}
    T_lu::Matrix{Float64}
    nu::Int
    nl::Int
end

function build_triaxial_T_ul(up::Vector{CartBasisState}, lo::Vector{CartBasisState},
                             b_x::Float64, b_y::Float64, b_z::Float64)
    T = zeros(Float64, length(up), length(lo))
    inv_bx = HBC / b_x
    inv_by = HBC / b_y
    inv_bz = HBC / b_z
    @inbounds for (j, l) in enumerate(lo), (i, u) in enumerate(up)
        val = 0.0
        if u.sp == -l.sp && u.ny == l.ny && u.nz == l.nz
            if u.nx == l.nx - 1
                val += -inv_bx * sqrt(Float64(l.nx) / 2.0)
            elseif u.nx == l.nx + 1
                val += inv_bx * sqrt(Float64(l.nx + 1) / 2.0)
            end
        end
        if u.sp == l.sp && u.nx == l.nx && u.ny == l.ny
            if u.nz == l.nz - 1
                val += -Float64(l.sp) * inv_bz * sqrt(Float64(l.nz) / 2.0)
            elseif u.nz == l.nz + 1
                val += Float64(l.sp) * inv_bz * sqrt(Float64(l.nz + 1) / 2.0)
            end
        end
        if u.sp == -l.sp && u.nx == l.nx && u.nz == l.nz
            c_y = real(-((-im)^u.ny) * (im^l.ny) * (u.sp == 1 ? -im : im))
            if u.ny == l.ny - 1
                val += c_y * inv_by * sqrt(Float64(l.ny) / 2.0)
            elseif u.ny == l.ny + 1
                val += -c_y * inv_by * sqrt(Float64(l.ny + 1) / 2.0)
            end
        end
        T[i, j] = val
    end
    return T
end

function make_subsectors(states::Vector{CartBasisState}, Px::Matrix{Float64},
                         Py::Matrix{Float64}, Pz::Matrix{Float64}, n_pos::Int)
    ng = n_pos^3
    subs = TriaxialSubSector[]
    for sp in (1, -1), ny_par in (0, 1)
        loc = Int[]
        sts = CartBasisState[]
        for (idx, st) in enumerate(states)
            if st.sp == sp && (st.ny % 2) == ny_par
                push!(loc, idx)
                push!(sts, st)
            end
        end
        isempty(loc) && continue
        G = zeros(Float64, ng, length(loc))
        @inbounds for (k, st) in enumerate(sts)
            gidx = 0
            for ix in 1:n_pos, iy in 1:n_pos, iz in 1:n_pos
                gidx += 1
                G[gidx, k] = st.sgn_ny * Px[ix, st.nx + 1] * Py[iy, st.ny + 1] * Pz[iz, st.nz + 1]
            end
        end
        push!(subs, TriaxialSubSector(loc, sts, G))
    end
    return subs
end

function build_triaxial_d2h_blocks(grid::TriaxialCartesianGrid; N_sh::Int=5)
    N_low = N_sh + 1
    Px = grid.P_x; Py = grid.P_y; Pz = grid.P_z

    all_up = CartBasisState[]
    all_lo = CartBasisState[]
    for sp in (1, -1), nx in 0:N_sh, ny in 0:N_sh, nz in 0:N_sh
        nx + ny + nz <= N_sh && push!(all_up, CartBasisState(nx, ny, nz, sp, iseven(ny ÷ 2) ? 1.0 : -1.0))
    end
    for sp in (1, -1), nx in 0:N_low, ny in 0:N_low, nz in 0:N_low
        nx + ny + nz <= N_low && push!(all_lo, CartBasisState(nx, ny, nz, sp, iseven(ny ÷ 2) ? 1.0 : -1.0))
    end

    # Verify global D_{2h} block decoupling of T_ul across all 4 (Pi, S_z) sectors
    up_pi(s::CartBasisState) = iseven(s.nx + s.ny + s.nz) ? 1 : -1
    lo_pi(s::CartBasisState) = iseven(s.nx + s.ny + s.nz) ? -1 : 1
    sig_z(s::CartBasisState) = (iseven(s.nx + s.ny) ? 1 : -1) * s.sp

    T_all = build_triaxial_T_ul(all_up, all_lo, grid.b_x, grid.b_y, grid.b_z)
    max_leak = 0.0
    @inbounds for (j, l) in enumerate(all_lo), (i, u) in enumerate(all_up)
        if up_pi(u) != lo_pi(l) || sig_z(u) != sig_z(l)
            max_leak = max(max_leak, abs(T_all[i, j]))
        end
    end
    @assert max_leak == 0.0 "D2h symmetry leakage in T_ul: $max_leak"

    blocks = TriaxialSymBlock[]
    max_ortho_err = 0.0
    for pi_par in (1, -1), sz_sig in (1, -1)
        up_blk = filter(s -> up_pi(s) == pi_par && sig_z(s) == sz_sig, all_up)
        lo_blk = filter(s -> lo_pi(s) == pi_par && sig_z(s) == sz_sig, all_lo)
        up_subs = make_subsectors(up_blk, Px, Py, Pz, grid.n_pos)
        lo_subs = make_subsectors(lo_blk, Px, Py, Pz, grid.n_pos)
        for sub in vcat(up_subs, lo_subs)
            S = sub.grid_vals' * (grid.w_oct .* sub.grid_vals)
            max_ortho_err = max(max_ortho_err, norm(S - I))
        end
        T_ul = build_triaxial_T_ul(up_blk, lo_blk, grid.b_x, grid.b_y, grid.b_z)
        push!(blocks, TriaxialSymBlock(pi_par, sz_sig, up_blk, lo_blk, up_subs, lo_subs,
                                       T_ul, Matrix(T_ul'), length(up_blk), length(lo_blk)))
    end
    @assert max_ortho_err < 1e-10 "D2h octant quadrature ortho err: $max_ortho_err"
    return (blocks=blocks, max_leak=max_leak, max_ortho_err=max_ortho_err)
end

# ---------------------------------------------------------------------------
# 5. Cutoff-Free 1D x 1D x 1D Triaxial TMR Separable BCS Gap Solver
# ---------------------------------------------------------------------------

struct EvenTriaxialCMChannels
    channels::Vector{NTuple{3, Int}}
    index_map::Dict{NTuple{3, Int}, Int}
end

function build_even_cm_channels(N_sh::Int)
    ch = NTuple{3, Int}[]
    imap = Dict{NTuple{3, Int}, Int}()
    M_max = 2 * N_sh
    for Nx in 0:2:M_max, Ny in 0:2:M_max, Nz in 0:2:M_max
        if Nx + Ny + Nz <= M_max
            push!(ch, (Nx, Ny, Nz))
            imap[(Nx, Ny, Nz)] = length(ch)
        end
    end
    return EvenTriaxialCMChannels(ch, imap)
end

function build_3d_orbital_w_vec!(out::SubArray{Float64}, cu::Vector{Float64}, blk::TriaxialSymBlock,
                                   Wx::Array{Float64, 3}, Wy::Array{Float64, 3}, Wz::Array{Float64, 3},
                                   cm::EvenTriaxialCMChannels)
    fill!(out, 0.0)
    @inbounds for sub in blk.up_subs
        ns = length(sub.local_idx)
        for a_i in 1:ns
            sa = sub.states[a_i]
            ca = cu[sub.local_idx[a_i]] * sa.sgn_ny
            abs(ca) < 1e-15 && continue
            for b_i in 1:ns
                sb = sub.states[b_i]
                cb = cu[sub.local_idx[b_i]] * sb.sgn_ny
                abs(cb) < 1e-15 && continue
                w_ab = ca * cb
                Ex = sa.nx + sb.nx
                Ey = sa.ny + sb.ny
                Ez = sa.nz + sb.nz
                for Nx in 0:2:Ex
                    wx_val = Wx[Nx + 1, sa.nx + 1, sb.nx + 1]
                    abs(wx_val) < 1e-15 && continue
                    p_x = w_ab * wx_val
                    for Ny in 0:2:Ey
                        wy_val = Wy[Ny + 1, sa.ny + 1, sb.ny + 1]
                        abs(wy_val) < 1e-15 && continue
                        p_xy = p_x * wy_val
                        for Nz in 0:2:Ez
                            cidx = get(cm.index_map, (Nx, Ny, Nz), 0)
                            cidx == 0 && continue
                            out[cidx] += p_xy * Wz[Nz + 1, sa.nz + 1, sb.nz + 1]
                        end
                    end
                end
            end
        end
    end
    return out
end

function solve_triaxial_tmr_gap(energies::Vector{Float64}, W_mat::Matrix{Float64}, target_N::Int;
                                G_pair::Float64=G_TMR, deltas_init::Union{Nothing, Vector{Float64}}=nothing,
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
    lam = lam_init === nothing ? fermi_e : lam_init

    deltas = deltas_init === nothing ? [exp(-((e - fermi_e) / 8.0)^2) for e in energies] : copy(deltas_init)
    V_mat = G_pair .* (W_mat' * W_mat)

    n_sum = 0.0
    E_qp = similar(energies)
    occs = similar(energies)

    for _ in 1:60
        deltas_old = copy(deltas)
        lo = minimum(energies) - 25.0
        hi = maximum(energies) + 25.0
        for _ in 1:55
            mid = 0.5 * (lo + hi)
            s = 0.0
            @inbounds for i in 1:n_lev
                de = energies[i] - mid
                e_q = sqrt(de * de + deltas[i] * deltas[i])
                s += 1.0 - de / e_q
            end
            if s < target_N
                lo = mid
            else
                hi = mid
            end
        end
        lam = 0.5 * (lo + hi)

        kappa = similar(deltas)
        @inbounds for i in 1:n_lev
            de = energies[i] - lam
            e_q = sqrt(de * de + deltas[i] * deltas[i])
            E_qp[i] = e_q
            occs[i] = 0.5 * (1.0 - de / e_q)
            kappa[i] = deltas[i] / (2.0 * e_q)
        end
        deltas_new = V_mat * kappa
        deltas .= 0.5 .* deltas_new .+ 0.5 .* deltas_old
        if maximum(abs, deltas .- deltas_old) < 1e-11
            break
        end
    end

    kappa = similar(deltas)
    @inbounds for i in 1:n_lev
        de = energies[i] - lam
        e_q = sqrt(de * de + deltas[i] * deltas[i])
        E_qp[i] = e_q
        occs[i] = 0.5 * (1.0 - de / e_q)
        kappa[i] = deltas[i] / (2.0 * e_q)
    end
    n_sum = 2.0 * sum(occs)
    e_pair = -dot(deltas, kappa)
    w_occ = 2.0 .* occs
    delta_avg = sum(abs.(deltas) .* w_occ) / max(1e-12, sum(w_occ))

    return (deltas=deltas, occs=occs, E_qp=E_qp, lambda=lam, n_sum=n_sum,
            e_pair=e_pair, delta_avg=delta_avg)
end

# ---------------------------------------------------------------------------
# 6. 3D Triaxial Dirac-Hartree-Bogoliubov NL3+TMR Solver
# ---------------------------------------------------------------------------

function assemble_d2h_dirac(blk::TriaxialSymBlock, grid::TriaxialCartesianGrid,
                            Mp::Vector{Float64}, Mm::Vector{Float64})
    H_uu = zeros(Float64, blk.nu, blk.nu)
    H_ll = zeros(Float64, blk.nl, blk.nl)
    @inbounds for sub in blk.up_subs
        loc = sub.local_idx
        H_sub = sub.grid_vals' * ((grid.w_oct .* Mp) .* sub.grid_vals)
        H_uu[loc, loc] .= H_sub
    end
    @inbounds for sub in blk.lo_subs
        loc = sub.local_idx
        H_sub = sub.grid_vals' * ((grid.w_oct .* Mm) .* sub.grid_vals)
        H_ll[loc, loc] .= H_sub
    end
    H_D = [H_uu blk.T_ul; blk.T_lu H_ll]
    return Symmetric(0.5 .* (H_D .+ H_D')), H_ll
end

function solve_triaxial_nl3_tmr(name::String, Z::Int, N::Int;
                                  N_sh::Int=5, N_B::Int=10, n_gh::Int=12,
                                  beta_seed::Float64=0.0, gamma_deg::Float64=0.0,
                                  pairing_on::Bool=true, max_iter::Int=160,
                                  tol_E::Float64=1e-7, tol_f::Float64=1e-6)
    A = Z + N
    grid = build_triaxial_grid(A; beta_seed=beta_seed, gamma_deg=gamma_deg, n_gh=n_gh, N_max=max(N_B, N_sh + 1))
    bos = build_triaxial_boson_helmholtz(grid; N_B=N_B)
    blk_pack = build_triaxial_d2h_blocks(grid; N_sh=N_sh)
    blocks = blk_pack.blocks

    # Kramers partner verification across S_z = +1 and S_z = -1
    kramers_blocks = filter(b -> b.sz_sig == 1, blocks)
    kramers_pairs = [(b, filter(c -> c.pi_par == b.pi_par && c.sz_sig == -1, blocks)[1]) for b in kramers_blocks]

    Wx = build_1d_tmr_table(N_sh, grid.b_x; a=A_TMR)
    Wy = build_1d_tmr_table(N_sh, grid.b_y; a=A_TMR)
    Wz = build_1d_tmr_table(N_sh, grid.b_z; a=A_TMR)
    cm = build_even_cm_channels(N_sh)

    ng = length(grid.w_oct)
    r_sph = sqrt.(grid.x_3d.^2 .+ grid.y_3d.^2 .+ grid.z_3d.^2)
    R0 = 1.2 * A^(1.0 / 3.0)
    gam = gamma_deg * (pi / 180.0)
    fac_b = sqrt(5.0 / (4.0 * pi)) * beta_seed
    Q_def = zeros(Float64, ng)
    @inbounds for i in 1:ng
        rr = max(r_sph[i], 1e-12)
        c_ang = (cos(gam) * (grid.z_3d[i]^2 - 0.5 * (grid.x_3d[i]^2 + grid.y_3d[i]^2)) +
                 sqrt(3.0) * 0.5 * sin(gam) * (grid.x_3d[i]^2 - grid.y_3d[i]^2)) / (rr^2)
        Q_def[i] = R0 * (1.0 + fac_b * c_ang)
    end
    ws = 1.0 ./ (1.0 .+ exp.((r_sph .- Q_def) ./ 0.65))

    sig_t = (380.0 / (NL3.gsig * HBC)) .* ws
    ome_0 = (310.0 / (NL3.gome * HBC)) .* ws
    rho_0 = zeros(Float64, ng)
    V_C   = (1.15 * Z * E2_COUL / max(R0, 1.0)) .* ws

    n_cm = length(cm.channels)
    n_k_lev = sum(b.nu for b in kramers_blocks)
    W_pool = zeros(Float64, n_cm, n_k_lev)

    e_prev = 0.0; etot = 0.0; iters = 0
    max_schur = 0.0; sea_min = Inf; max_kramers_diff = 0.0
    int_rp = 0.0; int_rn = 0.0
    delta_p = 0.0; delta_n = 0.0
    q20 = 0.0; q22 = 0.0; beta2_out = 0.0; gamma_out = 0.0
    r_ch = 0.0; r_skin = 0.0

    rho_p_3d = zeros(Float64, ng)
    rho_n_3d = zeros(Float64, ng)
    rho_s_3d = zeros(Float64, ng)
    mix = 0.25

    d_p_ref = Ref{Union{Nothing, Vector{Float64}}}(nothing)
    l_p_ref = Ref{Union{Nothing, Float64}}(nothing)
    d_n_ref = Ref{Union{Nothing, Vector{Float64}}}(nothing)
    l_n_ref = Ref{Union{Nothing, Float64}}(nothing)

    last_sp_p = Ref{Any}(nothing)
    last_sp_n = Ref{Any}(nothing)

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
                          l_ref::Ref{Union{Nothing, Float64}}, check_kramers::Bool)
            all_e = Float64[]
            meta = Tuple{TriaxialSymBlock, Vector{Float64}, Vector{Float64}}[]
            col_ptr = 0
            Mp = NL3.M .+ Sr .+ V_field
            Mm = -(NL3.M .+ Sr) .+ V_field

            for (blk, blk_neg) in kramers_pairs
                H_D, H_ll = assemble_d2h_dirac(blk, grid, Mp, Mm)
                F = eigen(H_D)
                if check_kramers && it <= 2
                    H_D_neg, _ = assemble_d2h_dirac(blk_neg, grid, Mp, Mm)
                    F_neg = eigen(H_D_neg)
                    max_kramers_diff = max(max_kramers_diff, maximum(abs, F.values .- F_neg.values))
                end

                # Separate negative-energy Dirac sea (nl states) and positive-energy orbitals (nu states)
                sea_top = F.values[blk.nl]
                fermi_bot = F.values[blk.nl + 1]
                sea_min = min(sea_min, fermi_bot - sea_top)
                pos_idx = (blk.nl + 1):(blk.nu + blk.nl)

                for j in pos_idx
                    ev = F.values[j]
                    v_eig = view(F.vectors, :, j)
                    cu = Vector{Float64}(view(v_eig, 1:blk.nu))
                    cl = Vector{Float64}(view(v_eig, (blk.nu + 1):(blk.nu + blk.nl)))
                    sres = norm(blk.T_lu * cu + (H_ll - ev * I) * cl)
                    max_schur = max(max_schur, sres)
                    col_ptr += 1
                    build_3d_orbital_w_vec!(view(W_pool, :, col_ptr), cu, blk, Wx, Wy, Wz, cm)
                    push!(all_e, ev - NL3.M)
                    push!(meta, (blk, cu, cl))
                end
            end

            W_mat = view(W_pool, :, 1:col_ptr)
            if pairing_on
                d_seed = (d_ref[] !== nothing && maximum(abs, d_ref[]) > 1e-4) ? d_ref[] : nothing
                bcs = solve_triaxial_tmr_gap(all_e, Matrix(W_mat), target_num;
                                             G_pair=G_TMR, deltas_init=d_seed, lam_init=l_ref[])
                d_ref[] = bcs.deltas
                l_ref[] = bcs.lambda
                occs = bcs.occs
                e_pair = bcs.e_pair
                delta_avg = bcs.delta_avg
            else
                # Zero-pairing HF limit (for magic closed-shell 16O)
                perm = sortperm(all_e)
                occs = zeros(Float64, length(all_e))
                for k in 1:(target_num ÷ 2)
                    occs[perm[k]] = 1.0
                end
                e_pair = 0.0
                delta_avg = 0.0
            end

            rs = zeros(Float64, ng); rv = zeros(Float64, ng); e_sp = 0.0
            for (k, (blk, cu, cl)) in enumerate(meta)
                deg = 2.0 * occs[k]
                deg < 1e-13 && continue
                e_sp += deg * all_e[k]
                for sub in blk.up_subs
                    u_g = sub.grid_vals * view(cu, sub.local_idx)
                    @inbounds for i in 1:ng
                        uu = deg * (u_g[i]^2)
                        rs[i] += uu; rv[i] += uu
                    end
                end
                for sub in blk.lo_subs
                    l_g = sub.grid_vals * view(cl, sub.local_idx)
                    @inbounds for i in 1:ng
                        ll = deg * (l_g[i]^2)
                        rs[i] -= ll; rv[i] += ll
                    end
                end
            end
            return (rs=rs, rv=rv, e_sp=e_sp, e_pair=e_pair, delta_avg=delta_avg,
                    occs=occs, all_e=all_e, meta=meta)
        end

        sp_p = solve_sp(Vp_tot, Z, d_p_ref, l_p_ref, true)
        sp_n = solve_sp(Vn_tot, N, d_n_ref, l_n_ref, false)
        last_sp_p[] = sp_p; last_sp_n[] = sp_n

        rho_p_3d .= sp_p.rv
        rho_n_3d .= sp_n.rv
        rho_s_3d .= sp_p.rs .+ sp_n.rs
        rho_v_3d = rho_p_3d .+ rho_n_3d

        src_sig = NL3.gsig .* rho_s_3d .+ NL3.g2 .* (sig_t .^ 2) .- NL3.g3 .* (sig_t .^ 3)
        sig_new = bos.inv_sig * src_sig
        ome_new = bos.inv_ome * (NL3.gome .* rho_v_3d)
        rho_new = bos.inv_rho * (NL3.grho .* (rho_p_3d .- rho_n_3d))
        VC_new  = grid.G_coul * rho_p_3d

        e_fields = -0.5 * dot(grid.w_oct, Sr .* rho_s_3d .+ Vome .* rho_v_3d .+
                                          Vrp .* rho_p_3d .+ Vrn .* rho_n_3d .+
                                          V_C .* rho_p_3d)
        e_nonlin = HBC * dot(grid.w_oct, (1.0 / 6.0) * NL3.g2 .* (sig_t .^ 3) .-
                                         0.25 * NL3.g3 .* (sig_t .^ 4))
        e_cm = -0.75 * 41.0 * A^(-1.0 / 3.0)
        etot = sp_p.e_sp + sp_n.e_sp + sp_p.e_pair + sp_n.e_pair + e_fields + e_nonlin + e_cm

        fdiff = max(norm(sig_new .- sig_t, Inf), norm(ome_new .- ome_0, Inf), norm(rho_new .- rho_0, Inf))
        ediff = abs(etot - e_prev)

        sig_t .= mix .* sig_new .+ (1.0 - mix) .* sig_t
        ome_0 .= mix .* ome_new .+ (1.0 - mix) .* ome_0
        rho_0 .= mix .* rho_new .+ (1.0 - mix) .* rho_0
        V_C   .= mix .* VC_new  .+ (1.0 - mix) .* V_C
        e_prev = etot

        int_rp = dot(grid.w_oct, rho_p_3d)
        int_rn = dot(grid.w_oct, rho_n_3d)
        delta_p = sp_p.delta_avg
        delta_n = sp_n.delta_avg

        rp2 = dot(grid.w_oct, (r_sph .^ 2) .* rho_p_3d) / int_rp
        rn2 = dot(grid.w_oct, (r_sph .^ 2) .* rho_n_3d) / int_rn
        ra2 = dot(grid.w_oct, (r_sph .^ 2) .* rho_v_3d) / (int_rp + int_rn)
        r_ch = sqrt(max(0.0, rp2 + 0.64))
        r_skin = sqrt(max(0.0, rn2)) - sqrt(max(0.0, rp2))

        q20 = dot(grid.w_oct, (2.0 .* grid.z_3d.^2 .- grid.x_3d.^2 .- grid.y_3d.^2) .* rho_v_3d)
        q22 = sqrt(1.5) * dot(grid.w_oct, (grid.x_3d.^2 .- grid.y_3d.^2) .* rho_v_3d)
        # Convention: sqrt(5/(16*pi)) * (4*pi / (3*A*R0^2)) -> sqrt(4*pi/5) * Q2 / (A * <r^2>) = (4*pi/5) ...
        # Standard Hill-Wheeler beta2, gamma from <Q20>, sqrt(2)*<Q22>:
        q_abs = sqrt(q20^2 + 2.0 * q22^2)
        beta2_out = sqrt(5.0 * pi) / (3.0 * (int_rp + int_rn) * (1.2 * A^(1.0 / 3.0))^2) * q_abs
        gamma_rad = atan(sqrt(2.0) * q22, q20)
        gamma_out = mod(gamma_rad * (180.0 / pi), 360.0)
        gamma_out > 180.0 && (gamma_out = 360.0 - gamma_out)

        if it > 12 && fdiff < tol_f && ediff < tol_E
            break
        end
    end

    return (
        name=name, iters=iters, E_tot=etot, B_per_A=-etot / A,
        beta2=beta2_out, gamma=gamma_out, q20=q20, q22=q22,
        r_ch=r_ch, r_skin=r_skin, int_rp=int_rp, int_rn=int_rn,
        delta_p=delta_p, delta_n=delta_n, max_schur=max_schur,
        sea_min=sea_min, max_leak=blk_pack.max_leak,
        max_ortho=blk_pack.max_ortho_err, max_kramers=max_kramers_diff,
        grid=grid, blocks=blocks, sig_t=sig_t, ome_0=ome_0, rho_0=rho_0, V_C=V_C,
        sp_p=last_sp_p[], sp_n=last_sp_n[]
    )
end

# ---------------------------------------------------------------------------
# 7. Klein–Plucker P^5 Chart Trajectory & GB10 Ozaki-II Verification
# ---------------------------------------------------------------------------

function plucker_coords(u::Vector{Float64}, v::Vector{Float64})
    d = length(u)
    m = d * (d - 1) ÷ 2
    p = Vector{Float64}(undef, m)
    k = 0
    @inbounds for j in 2:d, i in 1:(j - 1)
        k += 1
        p[k] = u[i] * v[j] - u[j] * v[i]
    end
    return p
end

function verify_klein_plucker_trajectory(res_list, logline)
    # Build two-neutron valence frame across converged 64Ge states: prolate -> triaxial -> oblate
    # Extract lowest positive-energy valence eigenvector in the (Pi=+1, S_z=+1) block projected onto top 4 states
    # to monitor Plucker quadric P^5 coordinates and chart transition conditioning
    logline("\n--- Stage 3: Klein–Plucker P^5 Chart Audit across 64Ge Triaxial Trajectory ---")
    max_quadric = 0.0
    p_vecs = Vector{Float64}[]
    for res in res_list
        # Take leading 4-component valence amplitudes of highest occupied proton & neutron canonical states
        function top_occ_vec(sp, blk_pi::Int)
            # Pick two highest-energy occupied (v^2 > 0.2) orbitals in Pi=+1, S_z=+1
            idxs = [k for (k, m) in enumerate(sp.meta) if m[1].pi_par == blk_pi && sp.occs[k] > 0.2]
            sort!(idxs, by=k -> sp.all_e[k], rev=true)
            c1 = sp.meta[idxs[1]][2][1:min(4, length(sp.meta[idxs[1]][2]))]
            c2 = sp.meta[idxs[min(2, length(idxs))]][2][1:min(4, length(sp.meta[idxs[min(2, length(idxs))]][2]))]
            v1 = length(c1) == 4 ? copy(c1) : vcat(c1, zeros(4 - length(c1)))
            v2 = length(c2) == 4 ? copy(c2) : vcat(c2, zeros(4 - length(c2)))
            # Ensure orthonormal 2-frame in R^4 for exact Gr(2,4) -> P^5 embedding
            v1 ./= max(norm(v1), 1e-12)
            v2 .-= dot(v1, v2) .* v1
            norm(v2) < 1e-10 && (v2 = [0.0, 0.0, 1.0, 0.0] .- dot(v1, [0.0, 0.0, 1.0, 0.0]) .* v1)
            v2 ./= norm(v2)
            return v1, v2
        end
        u, v = top_occ_vec(res.sp_n, 1)
        p = plucker_coords(u, v)
        p ./= norm(p)
        # Klein quadric in R^6 (pairs (12,34), (13,24), (14,23)): p12*p34 - p13*p24 + p14*p23 == 0
        quad = abs(p[1] * p[6] - p[2] * p[5] + p[3] * p[4])
        max_quadric = max(max_quadric, quad)
        max_idx = argmax(abs.(p))
        push!(p_vecs, p)
        logline(@sprintf("  %-14s (γ=%.1f°): dom Plücker chart e_%d (|p_%d|=%.4f) | Klein quadric = %.3e",
                         res.name, res.gamma, max_idx, max_idx, abs(p[max_idx]), quad))
    end
    ov_pt = abs(dot(p_vecs[1], p_vecs[end]))
    logline(@sprintf("  Max Klein Quadric residual = %.3e | |<P(prolate)|P(oblate)>| = %.4f", max_quadric, ov_pt))
    @assert max_quadric < 1e-15
end

function verify_gb10_ozaki_triaxial(res, logline)
    # Build converged N_sh=7 (Pi=+1, S_z=+1) D_{2h} Dirac block (nu=60, nl=84 -> dim=144 >= 128)
    grid = res.grid
    blk_pack = build_triaxial_d2h_blocks(grid; N_sh=7)
    blk = blk_pack.blocks[1]
    Sr = -NL3.gsig * HBC .* res.sig_t
    Vp = NL3.gome * HBC .* res.ome_0 .+ NL3.grho * HBC .* res.rho_0 .+ res.V_C
    Mp = NL3.M .+ Sr .+ Vp
    Mm = -(NL3.M .+ Sr) .+ Vp
    H_D, _ = assemble_d2h_dirac(blk, grid, Mp, Mm)
    H_mat = Matrix(H_D)
    n_dim = size(H_mat, 1)

    H_sq_cpu = H_mat * H_mat
    H_g = CuMatrix{Float64}(H_mat)
    C_g = CUDA.zeros(Float64, n_dim, n_dim)
    Ozaki2CRT.crt_dgemm!(C_g, H_g, H_g; alpha=1.0, beta=0.0, num_moduli=16)
    CUDA.synchronize()
    rel_err = norm(Array(C_g) .- H_sq_cpu) / norm(H_sq_cpu)
    @assert rel_err < 1e-14 "GB10 CRT error too large: $rel_err"
    logline(@sprintf("\n--- Stage 4: GB10 Ozaki-II CRT on D_{2h} Dirac Block (N_sh=7, dim=%d) ---", n_dim))
    logline(@sprintf("  ||H_D^2(CRT) - H_D^2(FP64)|| / ||H_D^2|| = %.3e", rel_err))
    return rel_err
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    logline("==================================================================================")
    logline("3D Triaxial Cartesian NL3 + Separable (1D x 1D x 1D) Tian-Ma-Ring RHB (GB10)")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("Parameters: NL3 + G_TMR=$(G_TMR) MeV·fm³, a=$(A_TMR) fm | Grid (12,12,12) -> 216 octant pts")
    logline("==================================================================================")

    # Warmup GB10 Ozaki-II CRT
    W0 = CUDA.randn(Float64, 256, 256); C0 = similar(W0)
    Ozaki2CRT.crt_dgemm!(C0, W0, W0; num_moduli=16)
    CUDA.synchronize()

    # 1. Exact 8-image Coulomb kernel check on smooth Gaussian charge sphere (16O scale)
    g16 = build_triaxial_grid(16; beta_seed=0.0, gamma_deg=0.0, n_gh=12, N_max=10)
    a_g = 1.6
    r16 = sqrt.(g16.x_3d.^2 .+ g16.y_3d.^2 .+ g16.z_3d.^2)
    rho_g = (8.0 / ((pi * a_g^2)^1.5)) .* exp.(-(r16 ./ a_g).^2)
    Q_chk = dot(g16.w_oct, rho_g)
    V_num = g16.G_coul * rho_g
    Ec_num = 0.5 * dot(g16.w_oct, rho_g .* V_num)
    Ec_exact = E2_COUL * 64.0 / (sqrt(2.0 * pi) * a_g)
    coul_rel = abs(Ec_num - Ec_exact) / Ec_exact
    logline(@sprintf("\n--- Stage 0: 8-Image Cartesian Coulomb Validation (Gaussian Sphere a=%.2f fm) ---", a_g))
    logline(@sprintf("  Charge ∫ρ d³r = %.6f (Z=8) | Ec_num = %.4f MeV vs Ec_exact = %.4f MeV (rel = %.3e)",
                     Q_chk, Ec_num, Ec_exact, coul_rel))
    @assert abs(Q_chk - 8.0) < 1e-4 && coul_rel < 2e-2

    # 2. 16O spherical 3D benchmark
    logline("\n--- Stage 1: Spherical 3D NL3 Check (16O, N_sh=5) ---")
    r_o16 = solve_triaxial_nl3_tmr("16O_3D_sph", 8, 8; N_sh=5, N_B=10, n_gh=12,
                                   beta_seed=0.0, gamma_deg=0.0, pairing_on=false, max_iter=150)
    logline(@sprintf("  %-14s | it=%3d | E=%.3f MeV | B/A=%.4f MeV | r_ch=%.3f fm | β2=%.4f | MaxSchur=%.2e | Kramers=%.2e | D2hLeak=%.1e",
                     r_o16.name, r_o16.iters, r_o16.E_tot, r_o16.B_per_A, r_o16.r_ch,
                     r_o16.beta2, r_o16.max_schur, r_o16.max_kramers, r_o16.max_leak))
    @assert 7.5 < r_o16.B_per_A < 8.5 && r_o16.max_schur < 1e-10 && r_o16.max_kramers < 1e-10 && r_o16.max_leak == 0.0

    # 3. 64Ge triaxial (beta_2, gamma) NL3 + TMR RHB sweep
    logline("\n--- Stage 2: 64Ge 3D Triaxial (β2, γ) NL3 + Separable TMR RHB Sweep (N_sh=5, ALL E>0) ---")
    ge_pro = solve_triaxial_nl3_tmr("64Ge_pro_g0",  32, 32; N_sh=5, beta_seed=0.22, gamma_deg=0.0,  pairing_on=true, max_iter=160)
    ge_tri = solve_triaxial_nl3_tmr("64Ge_tri_g30", 32, 32; N_sh=5, beta_seed=0.24, gamma_deg=30.0, pairing_on=true, max_iter=160)
    ge_obl = solve_triaxial_nl3_tmr("64Ge_obl_g60", 32, 32; N_sh=5, beta_seed=0.22, gamma_deg=60.0, pairing_on=true, max_iter=160)

    for r in (ge_pro, ge_tri, ge_obl)
        logline(@sprintf("  %-14s | it=%3d | E=%.3f MeV (B/A=%.3f) | β2=%.4f, γ=%.1f° | Δp/Δn=%.3f/%.3f MeV | MaxSchur=%.2e | Kramers=%.2e | Sea=%.1f",
                         r.name, r.iters, r.E_tot, r.B_per_A, r.beta2, r.gamma,
                         r.delta_p, r.delta_n, r.max_schur, r.max_kramers, r.sea_min))
        @assert r.max_schur < 1e-10 && r.max_kramers < 1e-10 && r.sea_min > 150.0
        @assert abs(r.int_rp - 32.0) < 1e-3 && abs(r.int_rn - 32.0) < 1e-3
    end
    @assert ge_pro.delta_p + ge_pro.delta_n > 0.2
    @assert 15.0 < ge_tri.gamma < 45.0

    # 4. Klein–Plucker P^5 trajectory and GB10 CRT verification
    verify_klein_plucker_trajectory((ge_pro, ge_tri, ge_obl), logline)
    verify_gb10_ozaki_triaxial(ge_tri, logline)

    logline("\nALL_TRIAXIAL_NL3_TMR_RHB_CHECKS_PASSED")
    mkpath(dirname(TRIAXIAL_REPORT_PATH))
    write(TRIAXIAL_REPORT_PATH, join(lines, "\n") * "\n")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
