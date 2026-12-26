#!/usr/bin/env julia
"""
Full 3D Self-Consistent Parity-Mixed Tetrahedral (T_d / beta_32, xyz)
NL3 Dirac-Bogoliubov (RHB) + 1D x 1D x 1D Cartesian Separable TMR Pairing
& Majorana Platonic Octahedron Order Parameter on NVIDIA GB10
=============================================================================

Implements and verifies:
  1. Positive-octant 3D Gauss-Hermite quadrature supporting BOTH even (e,e,e)
     and tetrahedral-odd (o,o,o) boson fields (sigma^+/-, omega^+/-, rho_3^+/-)
     and 8-octant Coulomb Green's operators G_coul_even (+1/r) and G_coul_odd
     (s_x s_y s_z / r), cross-checked against analytical Fourier-Parseval
     octupole self-energy for rho^- = x y z exp(-r^2/R^2).
  2. Parity-mixed r_z = +1 3D kinetically balanced Dirac spinor solver coupling
     (pi = +1, code c) <-> (pi = -1, partner(c)) with partner = (2, 1, 4, 3)
     via odd tetrahedral scalar/vector/Coulomb potentials and exact
     NL3 (sigma^+ + sigma^-)^2,3 parity projections, plus parity-mixed
     (e,e,e) + (o,o,o) 1D x 1D x 1D Cartesian TMR pairing (G_TMR = 728 MeV fm^3).
  3. Benchmarks:
     - Part A: 16O (N_sh = 4) at beta_32 in {0.0, 0.10, 0.20}: verifies exact
       Q_20 = Q_22 = 0 (without Q_2 constraint!) and exact T_d^D 4-fold G_{3/2}
       spinor degeneracy (0p_{3/2} unsplit < 1e-10 MeV; 0d_{5/2} -> E_{5/2} + G_{3/2}).
     - Part B: 64Ge (N = Z = 32) and 80Zr (N = Z = 40) at N_sh = 5 across
       beta_32 in {0.0, 0.08, 0.16, 0.24}: tracks E(beta_32), Q_20/Q_22 = 0,
       Delta_p/Delta_n TMR pairing, and Fermi-surface 4-fold G_{3/2} shell structure.
     - Part C: Majorana Platonic Octahedron continuous order parameter d_oct along
       the pear (Y_30) <-> tetrahedral (Y_32) shape-mixing path, plus GB10
       Ozaki-II CRT parity-mixed Krein-Cayley retraction fidelity check.
"""

using CUDA
using LinearAlgebra
using Printf

BLAS.set_num_threads(2)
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

const G_TMR = 728.0
const A_TMR = 0.644

const TD_REPORT_PATH = joinpath(@__DIR__, "runs", "dirac_walecka_tetrahedral_td_nl3_tmr_report.txt")

# ---------------------------------------------------------------------------
# 1. 1D Gauss-Hermite & Positive-Octant 3D Grid (Even & Tetrahedral-Odd)
# ---------------------------------------------------------------------------

function gauss_hermite_rule(n::Int)
    beta = [sqrt(k / 2.0) for k in 1:(n - 1)]
    F = eigen(SymTridiagonal(zeros(Float64, n), beta))
    return F.values, sqrt(pi) .* (F.vectors[1, :] .^ 2)
end

function hermite_ho_array(N_max::Int, b_axis::Float64, nodes::Vector{Float64})
    npts = length(nodes)
    P = zeros(Float64, npts, N_max + 1)
    p0 = pi^(-0.25) / sqrt(b_axis)
    @inbounds for i in 1:npts
        u = nodes[i] / b_axis
        P[i, 1] = p0 * exp(-0.5 * u * u)
        N_max >= 1 && (P[i, 2] = sqrt(2.0) * u * P[i, 1])
        for n in 1:(N_max - 1)
            P[i, n + 2] = sqrt(2.0 / (n + 1)) * u * P[i, n + 1] -
                          sqrt(Float64(n) / (n + 1)) * P[i, n]
        end
    end
    return P
end

struct CartesianOctantGrid
    N_pos::Int
    b::Float64
    q_pos::Vector{Float64}
    w_pos::Vector{Float64}
    P_1d::Matrix{Float64}
    x_3d::Vector{Float64}
    y_3d::Vector{Float64}
    z_3d::Vector{Float64}
    xyz_3d::Vector{Float64}
    w_3d::Vector{Float64}   # Factor 8 for octant reflection symmetry of (e,e,e) integrands
end

function build_cartesian_octant_grid(A_mass::Int; N_1d::Int=18, N_max::Int=16)
    @assert iseven(N_1d)
    b = HBC / sqrt(NL3.M * 41.0 * A_mass^(-1.0 / 3.0))
    xq, wq_gh = gauss_hermite_rule(N_1d)
    pos_idx = findall(>(0.0), xq)
    N_pos = length(pos_idx)
    q_pos = b .* xq[pos_idx]
    w_pos = b .* wq_gh[pos_idx] .* exp.(xq[pos_idx] .^ 2)
    P_1d = hermite_ho_array(N_max, b, q_pos)

    for n1 in 0:min(N_max, 8), n2 in 0:min(N_max, 8)
        iseven(n1 + n2) || continue
        ov = 2.0 * dot(w_pos, P_1d[:, n1 + 1] .* P_1d[:, n2 + 1])
        @assert abs(ov - (n1 == n2 ? 1.0 : 0.0)) < 1e-11
    end

    ng = N_pos^3
    x_3d = Vector{Float64}(undef, ng)
    y_3d = Vector{Float64}(undef, ng)
    z_3d = Vector{Float64}(undef, ng)
    xyz_3d = Vector{Float64}(undef, ng)
    w_3d = Vector{Float64}(undef, ng)
    idx = 0
    @inbounds for ix in 1:N_pos, iy in 1:N_pos, iz in 1:N_pos
        idx += 1
        xv = q_pos[ix]; yv = q_pos[iy]; zv = q_pos[iz]
        x_3d[idx] = xv
        y_3d[idx] = yv
        z_3d[idx] = zv
        xyz_3d[idx] = xv * yv * zv
        w_3d[idx] = 8.0 * w_pos[ix] * w_pos[iy] * w_pos[iz]
    end
    return CartesianOctantGrid(N_pos, b, q_pos, w_pos, P_1d, x_3d, y_3d, z_3d, xyz_3d, w_3d)
end

# ---------------------------------------------------------------------------
# 2. Even (e,e,e) & Tetrahedral-Odd (o,o,o) 3D Meson & Coulomb Green's Matrices
# ---------------------------------------------------------------------------

struct TetraBosonHelmholtz3D
    inv_sig_even::Matrix{Float64}
    inv_ome_even::Matrix{Float64}
    inv_rho_even::Matrix{Float64}
    G_coul_even::Matrix{Float64}
    inv_sig_odd::Matrix{Float64}
    inv_ome_odd::Matrix{Float64}
    inv_rho_odd::Matrix{Float64}
    G_coul_odd::Matrix{Float64}
end

function build_sector_greens(grid::CartesianOctantGrid, states::Vector{NTuple{3, Int}})
    M_B = length(states)
    ng = length(grid.w_3d)
    N_pos = grid.N_pos
    b_B = grid.b
    PB_1d = grid.P_1d

    U_B = Matrix{Float64}(undef, ng, M_B)
    @inbounds for (k, (nx, ny, nz)) in enumerate(states)
        idx = 0
        for ix in 1:N_pos, iy in 1:N_pos, iz in 1:N_pos
            idx += 1
            U_B[idx, k] = PB_1d[ix, nx + 1] * PB_1d[iy, ny + 1] * PB_1d[iz, nz + 1]
        end
    end

    S_B = Symmetric(0.5 .* (U_B' * (grid.w_3d .* U_B) .+ (U_B' * (grid.w_3d .* U_B))'))
    s_err = norm(Matrix(S_B) - I)
    @assert s_err < 1e-8 "3D Boson basis orthonormality error = $s_err"

    inv_b2 = 1.0 / (b_B * b_B)
    @inline function k1d(n1::Int, n2::Int)
        if n1 == n2
            return inv_b2 * (n1 + 0.5)
        elseif abs(n1 - n2) == 2
            nmax = max(n1, n2)
            return -0.5 * inv_b2 * sqrt(Float64(nmax * (nmax - 1)))
        else
            return 0.0
        end
    end

    K_B = zeros(Float64, M_B, M_B)
    @inbounds for i in 1:M_B, j in i:M_B
        nx1, ny1, nz1 = states[i]
        nx2, ny2, nz2 = states[j]
        val = 0.0
        (ny1 == ny2 && nz1 == nz2) && (val += k1d(nx1, nx2))
        (nx1 == nx2 && nz1 == nz2) && (val += k1d(ny1, ny2))
        (nx1 == nx2 && ny1 == ny2) && (val += k1d(nz1, nz2))
        K_B[i, j] = val
        K_B[j, i] = val
    end
    K_sym = Symmetric(K_B)
    @assert minimum(eigvals(K_sym)) > 0.0

    UW = U_B' .* grid.w_3d'
    function make_green(m_mev::Float64)
        m2 = (m_mev / HBC)^2
        M_op = Symmetric(Matrix(K_sym) .+ m2 .* Matrix(S_B))
        return U_B * (M_op \ UW)
    end
    return make_green(NL3.msig), make_green(NL3.mome), make_green(NL3.mrho)
end

function build_tetra_boson_helmholtz_3d(grid::CartesianOctantGrid; N_B::Int=14)
    @assert iseven(N_B)
    even_states = NTuple{3, Int}[]
    for nx in 0:2:N_B, ny in 0:2:(N_B - nx), nz in 0:2:(N_B - nx - ny)
        push!(even_states, (nx, ny, nz))
    end
    odd_states = NTuple{3, Int}[]
    N_B_odd = N_B + 1
    for nx in 1:2:N_B_odd, ny in 1:2:(N_B_odd - nx), nz in 1:2:(N_B_odd - nx - ny)
        push!(odd_states, (nx, ny, nz))
    end

    sig_e, ome_e, rho_e = build_sector_greens(grid, even_states)
    sig_o, ome_o, rho_o = build_sector_greens(grid, odd_states)

    ng = length(grid.w_3d)
    N_pos = grid.N_pos
    dx = [i == 1 ? (grid.q_pos[2] - grid.q_pos[1]) :
          (i == N_pos ? (grid.q_pos[N_pos] - grid.q_pos[N_pos - 1]) :
           0.5 * (grid.q_pos[i + 1] - grid.q_pos[i - 1])) for i in 1:N_pos]

    G_coul_even = zeros(Float64, ng, ng)
    G_coul_odd = zeros(Float64, ng, ng)
    @inbounds for j in 1:ng
        ixj = (j - 1) ÷ (N_pos * N_pos) + 1
        remj = (j - 1) % (N_pos * N_pos)
        iyj = remj ÷ N_pos + 1
        izj = remj % N_pos + 1
        dV = dx[ixj] * dx[iyj] * dx[izj]
        R_eq = cbrt(3.0 * dV / (4.0 * pi))
        inv_self = 1.5 / R_eq
        xj = grid.x_3d[j]; yj = grid.y_3d[j]; zj = grid.z_3d[j]
        wj = E2_COUL * (grid.w_3d[j] / 8.0)
        for i in 1:ng
            xi = grid.x_3d[i]; yi = grid.y_3d[i]; zi = grid.z_3d[i]
            acc_e = 0.0
            acc_o = 0.0
            for sx in (-1.0, 1.0), sy in (-1.0, 1.0), sz in (-1.0, 1.0)
                if i == j && sx > 0.0 && sy > 0.0 && sz > 0.0
                    acc_e += inv_self
                    acc_o += inv_self
                else
                    r = sqrt((xi - sx * xj)^2 + (yi - sy * yj)^2 + (zi - sz * zj)^2)
                    inv_r = 1.0 / max(r, 1e-12)
                    acc_e += inv_r
                    acc_o += (sx * sy * sz) * inv_r
                end
            end
            G_coul_even[i, j] = wj * acc_e
            G_coul_odd[i, j] = wj * acc_o
        end
    end
    return TetraBosonHelmholtz3D(sig_e, ome_e, rho_e, G_coul_even,
                                 sig_o, ome_o, rho_o, G_coul_odd)
end

function verify_odd_octupole_coulomb(logline)
    grid = build_cartesian_octant_grid(64; N_1d=18, N_max=16)
    bos = build_tetra_boson_helmholtz_3d(grid; N_B=14)
    R = 2.6
    r2 = @. grid.x_3d^2 + grid.y_3d^2 + grid.z_3d^2
    rho_m = @. grid.xyz_3d * exp(-r2 / (R^2))
    VC_m = bos.G_coul_odd * rho_m
    E_num = 0.5 * dot(grid.w_3d, VC_m .* rho_m)
    # Exact Fourier-Parseval integral for rho^-(r) = x y z exp(-r^2 / R^2):
    # rhohat(k) = pi^{3/2} R^9 (-i/2)^3 k_x k_y k_z exp(-k^2 R^2 / 4)
    # E_ana = (e^2 / (4 pi^2)) * (pi^3 R^{18} / 64) * (4 pi / 105) * int_0^infty k^6 exp(-k^2 R^2 / 2) dk
    # int_0^infty k^6 exp(-a k^2) dk = (15 / 16) * sqrt(pi / a^7) with a = R^2 / 2
    I_k = (15.0 / 16.0) * sqrt(pi / (0.5 * R^2)^7)
    E_ana = E2_COUL * (pi^2 * R^18 / (64.0 * 105.0)) * I_k
    rel = abs(E_num - E_ana) / E_ana
    logline(@sprintf("\n1. Tetrahedral-Odd Octupole Coulomb Check (rho^- = xyz e^{-r^2/R^2}): E_num=%.6f vs E_ana=%.6f MeV (rel=%.2e)",
                     E_num, E_ana, rel))
    @assert rel < 5e-2 "Odd octupole Coulomb relative error $rel too large"
end

# ---------------------------------------------------------------------------
# 3. 1D x 1D x 1D Cartesian TMR Kernel (Even + Tetrahedral-Odd Modes)
# ---------------------------------------------------------------------------

function build_1d_tmr_table(N_max::Int, b_axis::Float64; a::Float64=A_TMR)
    Ncm = 2 * N_max + 1
    sigma = a / sqrt(1.0 + (a / b_axis)^2)
    Nq = N_max + 14
    x, w_gh = gauss_hermite_rule(Nq)
    Z_pts = b_axis .* x
    wZ = b_axis .* w_gh .* exp.(x .^ 2)
    rrel_pts = (sqrt(2.0) * sigma) .* x
    wr_rel = (sqrt(2.0) * sigma) .* w_gh .* exp.(x .^ 2)

    P_Z = hermite_ho_array(Ncm - 1, b_axis, Z_pts)
    C1d = 1.0 / (2.0^0.75 * sqrt(pi) * a)

    z1_all = Vector{Float64}(undef, Nq * Nq)
    z2_all = Vector{Float64}(undef, Nq * Nq)
    PZ_kern = zeros(Float64, Ncm, Nq * Nq)
    idx = 0
    @inbounds for iz in 1:Nq, ir in 1:Nq
        idx += 1
        z1_all[idx] = (Z_pts[iz] + rrel_pts[ir]) / sqrt(2.0)
        z2_all[idx] = (Z_pts[iz] - rrel_pts[ir]) / sqrt(2.0)
        kv = wZ[iz] * wr_rel[ir] * C1d * exp(-(rrel_pts[ir]^2) / (2.0 * a^2))
        for Nz in 1:Ncm
            PZ_kern[Nz, idx] = kv * P_Z[iz, Nz]
        end
    end
    p1 = hermite_ho_array(N_max, b_axis, z1_all)
    p2 = hermite_ho_array(N_max, b_axis, z2_all)
    W1d = zeros(Float64, Ncm, N_max + 1, N_max + 1)
    @inbounds for n1 in 1:(N_max + 1), n2 in 1:(N_max + 1)
        W1d[:, n1, n2] .= PZ_kern * (p1[:, n1] .* p2[:, n2])
    end
    return W1d
end

# ---------------------------------------------------------------------------
# 4. Parity-Mixed r_z = +1 3D Dirac Spinor Basis (Exact D_2 Commutant)
# ---------------------------------------------------------------------------

struct DiracCartState
    nx::Int
    ny::Int
    nz::Int
    spin::Int
    pi_val::Int
    p_code::Int  # 1: ee(+1), 2: oo(+1), 3: eo(-1), 4: oe(-1)
end

@inline function parity_code(nx::Int, ny::Int, spin::Int)
    ex = iseven(nx); ey = iseven(ny)
    if spin == 1
        return (ex && ey) ? 1 : 2
    else
        return (ex && !ey) ? 3 : 4
    end
end

const PARTNER_CODE = (2, 1, 4, 3)

function build_3d_spatial_column(grid::CartesianOctantGrid, nx::Int, ny::Int, nz::Int)
    ng = length(grid.w_3d)
    N_pos = grid.N_pos
    col = Vector{Float64}(undef, ng)
    idx = 0
    @inbounds for ix in 1:N_pos, iy in 1:N_pos, iz in 1:N_pos
        idx += 1
        col[idx] = grid.P_1d[ix, nx + 1] * grid.P_1d[iy, ny + 1] * grid.P_1d[iz, nz + 1]
    end
    return col
end

struct TetraDiracBasis
    nu::Int
    nl::Int
    up_states::Vector{DiracCartState}
    lo_states::Vector{DiracCartState}
    # Indexed by (parity_idx in 1..2 [1:+, 2:-], code in 1..4)
    up_idx::Matrix{Vector{Int}}
    lo_idx::Matrix{Vector{Int}}
    U_grids::Matrix{Matrix{Float64}}
    L_grids::Matrix{Matrix{Float64}}
    H_kin::Matrix{ComplexF64}
    T_lu::Matrix{ComplexF64}
    up_s1::Vector{Int}
    up_sm1::Vector{Int}
    P_s1::Matrix{Float64}
    P_sm1::Matrix{Float64}
    nmodes::Int
    sym_leak::Float64
end

function build_tetra_dirac_basis(grid::CartesianOctantGrid, N_sh::Int)
    N_low = N_sh + 1
    W1 = build_1d_tmr_table(N_sh, grid.b; a=A_TMR)
    Ncm = 2 * N_sh + 1
    modes = NTuple{3, Int}[]
    # Allow both (even,even,even) and tetrahedral-odd (odd,odd,odd) CM pairing modes
    for Nx in 0:(Ncm - 1), Ny in 0:(Ncm - 1), Nz in 0:(Ncm - 1)
        if Nx + Ny + Nz <= 2 * N_sh
            all_e = iseven(Nx) && iseven(Ny) && iseven(Nz)
            all_o = isodd(Nx) && isodd(Ny) && isodd(Nz)
            (all_e || all_o) && push!(modes, (Nx, Ny, Nz))
        end
    end
    nmodes = length(modes)

    # Verify exact zero kinetic/quadrupole/xyz coupling between r_z = +1 and r_z = -1
    all_up = Tuple{Int, Int, Int, Int, Int}[]
    for N in 0:N_sh, nx in 0:N, ny in 0:(N - nx)
        nz = N - nx - ny
        for sp in (1, -1)
            rz = (iseven(nx + ny) ? 1 : -1) * sp
            push!(all_up, (nx, ny, nz, sp, rz))
        end
    end
    all_lo = Tuple{Int, Int, Int, Int, Int}[]
    for N in 0:N_low, nx in 0:N, ny in 0:(N - nx)
        nz = N - nx - ny
        for sp in (1, -1)
            rz = (iseven(nx + ny) ? 1 : -1) * sp
            push!(all_lo, (nx, ny, nz, sp, rz))
        end
    end
    sym_leak = 0.0
    for (nx1, ny1, nz1, sp1, rz1) in all_up, (nx2, ny2, nz2, sp2, rz2) in all_up
        if rz1 != rz2 && sp1 == sp2 && isodd(nx1 + nx2) && isodd(ny1 + ny2) && isodd(nz1 + nz2)
            sym_leak += 1.0  # xyz scalar/vector matrix element cannot flip r_z
        end
    end
    for (nxu, nyu, nzu, spu, rzu) in all_up, (nxl, nyl, nzl, spl, rzl) in all_lo
        if rzu != rzl
            dx = (nxl == nxu + 1 || nxl == nxu - 1) && nyu == nyl && nzu == nzl
            dy = (nyl == nyu + 1 || nyl == nyu - 1) && nxu == nxl && nzu == nzl
            dz = (nzl == nzu + 1 || nzl == nzu - 1) && nxu == nxl && nyu == nyl
            ((dx && spu != spl) || (dy && spu != spl) || (dz && spu == spl)) && (sym_leak += 1.0)
        end
    end
    @assert sym_leak == 0.0 "r_z symmetry leak detected under T_d (xyz) coupling!"

    up_states = DiracCartState[]
    for N in 0:N_sh, nx in 0:N, ny in 0:(N - nx)
        nz = N - nx - ny
        pi_v = iseven(N) ? 1 : -1
        for sp in (1, -1)
            (iseven(nx + ny) ? 1 : -1) * sp == 1 || continue
            push!(up_states, DiracCartState(nx, ny, nz, sp, pi_v, parity_code(nx, ny, sp)))
        end
    end
    lo_states = DiracCartState[]
    for N in 0:N_low, nx in 0:N, ny in 0:(N - nx)
        nz = N - nx - ny
        pi_v = iseven(N) ? -1 : 1
        for sp in (1, -1)
            (iseven(nx + ny) ? 1 : -1) * sp == 1 || continue
            push!(lo_states, DiracCartState(nx, ny, nz, sp, pi_v, parity_code(nx, ny, sp)))
        end
    end

    nu = length(up_states); nl = length(lo_states)
    ng = length(grid.w_3d)
    up_idx = Matrix{Vector{Int}}(undef, 2, 4)
    lo_idx = Matrix{Vector{Int}}(undef, 2, 4)
    U_grids = Matrix{Matrix{Float64}}(undef, 2, 4)
    L_grids = Matrix{Matrix{Float64}}(undef, 2, 4)
    for (ip, piv) in enumerate((1, -1)), c in 1:4
        ui = findall(s -> s.pi_val == piv && s.p_code == c, up_states)
        li = findall(s -> s.pi_val == piv && s.p_code == c, lo_states)
        up_idx[ip, c] = ui
        lo_idx[ip, c] = li
        U_grids[ip, c] = isempty(ui) ? zeros(ng, 0) :
            hcat([build_3d_spatial_column(grid, up_states[k].nx, up_states[k].ny, up_states[k].nz) for k in ui]...)
        L_grids[ip, c] = isempty(li) ? zeros(ng, 0) :
            hcat([build_3d_spatial_column(grid, lo_states[k].nx, lo_states[k].ny, lo_states[k].nz) for k in li]...)
    end

    sig_factor = (HBC / grid.b) / sqrt(2.0)
    T_ul = zeros(ComplexF64, nu, nl)
    @inbounds for (i, u) in enumerate(up_states), (j, l) in enumerate(lo_states)
        u.pi_val == l.pi_val || continue
        if u.ny == l.ny && u.nz == l.nz && u.spin != l.spin
            if u.nx == l.nx - 1
                T_ul[i, j] += -im * sig_factor * sqrt(Float64(l.nx))
            elseif u.nx == l.nx + 1
                T_ul[i, j] += im * sig_factor * sqrt(Float64(l.nx + 1))
            end
        end
        if u.nx == l.nx && u.nz == l.nz && u.spin != l.spin
            sigy_p = u.spin == 1 ? -1.0 : 1.0
            if u.ny == l.ny - 1
                T_ul[i, j] += sigy_p * sig_factor * sqrt(Float64(l.ny))
            elseif u.ny == l.ny + 1
                T_ul[i, j] -= sigy_p * sig_factor * sqrt(Float64(l.ny + 1))
            end
        end
        if u.nx == l.nx && u.ny == l.ny && u.spin == l.spin
            sz_f = Float64(u.spin)
            if u.nz == l.nz - 1
                T_ul[i, j] += -im * sz_f * sig_factor * sqrt(Float64(l.nz))
            elseif u.nz == l.nz + 1
                T_ul[i, j] += im * sz_f * sig_factor * sqrt(Float64(l.nz + 1))
            end
        end
    end
    T_lu = Matrix(T_ul')
    H_kin = [zeros(ComplexF64, nu, nu) T_ul; T_lu zeros(ComplexF64, nl, nl)]
    H_kin = 0.5 .* (H_kin .+ H_kin')

    up_s1 = findall(s -> s.spin == 1, up_states)
    up_sm1 = findall(s -> s.spin == -1, up_states)

    function make_pflat(idx_list::Vector{Int})
        ns = length(idx_list)
        P = zeros(Float64, nmodes, ns * ns)
        @inbounds for b in 1:ns
            sb = up_states[idx_list[b]]
            for a in 1:ns
                sa = up_states[idx_list[a]]
                ex = iseven(sa.nx + sb.nx); ey = iseven(sa.ny + sb.ny); ez = iseven(sa.nz + sb.nz)
                ox = isodd(sa.nx + sb.nx);  oy = isodd(sa.ny + sb.ny);  oz = isodd(sa.nz + sb.nz)
                (ex && ey && ez) || (ox && oy && oz) || continue
                col = a + (b - 1) * ns
                mx = sa.nx + sb.nx; my = sa.ny + sb.ny; mz = sa.nz + sb.nz
                for (m, (Nx, Ny, Nz)) in enumerate(modes)
                    if Nx <= mx && Ny <= my && Nz <= mz &&
                       iseven(Nx + mx) && iseven(Ny + my) && iseven(Nz + mz)
                        P[m, col] = W1[Nx + 1, sa.nx + 1, sb.nx + 1] *
                                    W1[Ny + 1, sa.ny + 1, sb.ny + 1] *
                                    W1[Nz + 1, sa.nz + 1, sb.nz + 1]
                    end
                end
            end
        end
        return P
    end

    return TetraDiracBasis(nu, nl, up_states, lo_states, up_idx, lo_idx, U_grids, L_grids,
                           H_kin, T_lu, up_s1, up_sm1, make_pflat(up_s1), make_pflat(up_sm1),
                           nmodes, sym_leak)
end

# ---------------------------------------------------------------------------
# 5. State-Dependent 3D TMR Gap Solver
# ---------------------------------------------------------------------------

function solve_tmr_3d_bcs(energies::Vector{Float64}, W_mat::Matrix{Float64}, target_num::Int;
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
                Eqp = hypot(de, deltas[i])
                num += 2.0 * (Eqp > 1e-14 ? 0.5 * (1.0 - de / Eqp) : (de < 0.0 ? 1.0 : 0.0))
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
            fill!(deltas, 0.0); fill!(uv, 0.0); fill!(v2, 0.0)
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
        lo, hi = lo_b, hi_b
        for _ in 1:80
            mid = 0.5 * (lo + hi)
            num = 0.0
            @inbounds for i in 1:n_lev
                de = energies[i] - mid
                Eqp = hypot(de, deltas[i])
                num += 2.0 * (Eqp > 1e-14 ? 0.5 * (1.0 - de / Eqp) : (de < 0.0 ? 1.0 : 0.0))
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
            uv_sum += uv[i]
            gap_num += uv[i] * deltas[i]
            e_pair -= uv[i] * deltas[i]
        end
    end
    avg_gap = uv_sum > 1e-8 ? (gap_num / uv_sum) : 0.0
    return (occs=v2, deltas=deltas, uv=uv, avg_gap=avg_gap, lambda=lam, e_pair=e_pair)
end

# ---------------------------------------------------------------------------
# 6. Full 3D Parity-Mixed Tetrahedral (beta_32, xyz) NL3 + TMR RHB Solver
# ---------------------------------------------------------------------------

function quartet_pair_stats(e_list::Vector{Float64}; pair_tol::Float64=1e-3)
    # In r_z = +1, G_{3/2} quartets appear as degenerate pairs (2 in r_z=+1 => 4 in full space),
    # while E_{1/2} and E_{5/2} appear as singlets (1 in r_z=+1 => 2 in full space).
    n = length(e_list)
    pair_splits = Float64[]
    n_quartets = 0
    n_doublets = 0
    i = 1
    while i <= n
        if i < n && abs(e_list[i + 1] - e_list[i]) < pair_tol
            push!(pair_splits, abs(e_list[i + 1] - e_list[i]))
            n_quartets += 1
            i += 2
        else
            n_doublets += 1
            i += 1
        end
    end
    max_split = isempty(pair_splits) ? 0.0 : maximum(pair_splits)
    return (max_split=max_split, n_quartets=n_quartets, n_doublets=n_doublets)
end

function solve_tetrahedral_3d_nl3_tmr(name::String, Z::Int, N::Int;
                                      N_sh::Int=4, N_B::Int=14, N_1d::Int=18,
                                      beta32_target::Float64=0.0,
                                      constrain_q2::Bool=false,
                                      C_beta2::Float64=60.0,
                                      C_beta32::Float64=60.0,
                                      max_iter::Int=180, tol::Float64=1e-6)
    A = Z + N
    grid = build_cartesian_octant_grid(A; N_1d=N_1d, N_max=max(N_sh + 4, N_B + 1))
    bos = build_tetra_boson_helmholtz_3d(grid; N_B=N_B)
    bas = build_tetra_dirac_basis(grid, N_sh)

    ng = length(grid.w_3d)
    Q20_op = @. 2.0 * (grid.z_3d^2) - (grid.x_3d^2) - (grid.y_3d^2)
    Q22_op = @. (grid.x_3d^2) - (grid.y_3d^2)
    Q32_op = grid.xyz_3d

    R0 = 1.24 * A^(1.0 / 3.0)
    R0_A = 1.2 * A^(1.0 / 3.0)
    q20_scale = 3.0 * A * R0_A^2 / sqrt(5.0 * pi)
    q22_scale = sqrt(3.0) * A * R0_A^2 / sqrt(5.0 * pi)
    # Q_{32}^{xyz} = int xyz rho_v d^3r = (3 A R0_A^3 / sqrt(420*pi)) * beta_{32}
    q32_scale = 3.0 * A * R0_A^3 / sqrt(420.0 * pi)
    q32_target = beta32_target * q32_scale

    # Tetrahedral Woods-Saxon initial seed: R(rhat) = R0 * (1 + beta_32 sqrt(105/(4pi)) xyz/r^3)
    y32_pref = sqrt(105.0 / (4.0 * pi))
    r_3d = @. sqrt(grid.x_3d^2 + grid.y_3d^2 + grid.z_3d^2)
    # Surface-damped T_d-invariant constraint operator prevents unbounded O(r^3) tail intrusion into Dirac sea
    Q32_con = @. grid.xyz_3d * exp(-(r_3d / (1.8 * R0))^2)
    y32_ang = @. y32_pref * grid.xyz_3d / max(r_3d^3, 1e-12)
    r_eff = @. r_3d / max(1.0 + beta32_target * y32_ang, 0.4)
    ws_full = @. 1.0 / (1.0 + exp((r_eff - R0) / 0.65))
    r_eff_opp = @. r_3d / max(1.0 - beta32_target * y32_ang, 0.4)
    ws_opp = @. 1.0 / (1.0 + exp((r_eff_opp - R0) / 0.65))
    ws_p = 0.5 .* (ws_full .+ ws_opp)
    ws_m = 0.5 .* (ws_full .- ws_opp)

    sig_p = (380.0 / (NL3.gsig * HBC)) .* ws_p
    sig_m = (380.0 / (NL3.gsig * HBC)) .* ws_m
    ome_p = (310.0 / (NL3.gome * HBC)) .* ws_p
    ome_m = (310.0 / (NL3.gome * HBC)) .* ws_m
    rho_fac = Z == N ? 0.0 : -0.05 * (N - Z) / A * (180.0 / (NL3.grho * HBC))
    rho_p = rho_fac .* ws_p
    rho_m = rho_fac .* ws_m
    VC_p = (1.15 * Z * E2_COUL / max(R0, 1.0)) .* ws_p
    VC_m = (1.15 * Z * E2_COUL / max(R0, 1.0)) .* ws_m

    lam20 = 0.0; lam22 = 0.0; lam32 = 0.0
    q32_cur = 0.0; q20_cur = 0.0; q22_cur = 0.0
    e_prev = 0.0; etot = 0.0; iters = 0
    rho_s_p = zeros(ng); rho_s_m = zeros(ng)
    rho_p_p = zeros(ng); rho_p_m = zeros(ng)
    rho_n_p = zeros(ng); rho_n_m = zeros(ng)
    gap_p = 0.0; gap_n = 0.0; sea_min = Inf; max_schur = 0.0
    e_sp_p = Float64[]; e_sp_n = Float64[]
    last_Hp = zeros(ComplexF64, bas.nu + bas.nl, bas.nu + bas.nl)
    last_Hn = zeros(ComplexF64, bas.nu + bas.nl, bas.nu + bas.nl)

    for it in 1:max_iter
        iters = it
        sea_min = Inf

        # Constrain Q_{32} via augmented-Lagrangian Q32_con, and Q_{20}=Q_{22}=0 when constrain_q2 is enabled
        V_con_p = constrain_q2 ? (lam20 .* Q20_op .+ lam22 .* Q22_op) : zeros(ng)
        eff_lam32 = beta32_target == 0.0 ? 0.0 : (lam32 + 180.0 * (q32_cur - q32_target) / (q32_scale^2))
        V_con_m = eff_lam32 .* Q32_con

        Sr_p   = -NL3.gsig * HBC .* sig_p
        Sr_m   = -NL3.gsig * HBC .* sig_m
        Vome_p =  NL3.gome * HBC .* ome_p
        Vome_m =  NL3.gome * HBC .* ome_m
        Vrp_p  =  NL3.grho * HBC .* rho_p
        Vrp_m  =  NL3.grho * HBC .* rho_m

        Vp_p = Vome_p .+ Vrp_p .+ VC_p .+ V_con_p
        Vp_m = Vome_m .+ Vrp_m .+ VC_m .+ V_con_m
        Vn_p = Vome_p .- Vrp_p .+ V_con_p
        Vn_m = Vome_m .- Vrp_m .+ V_con_m

        function solve_sp(Vp_field::Vector{Float64}, Vm_field::Vector{Float64}, target_num::Int)
            Mp_p = NL3.M .+ Sr_p .+ Vp_field
            Mm_p = -(NL3.M .+ Sr_p) .+ Vp_field
            Mp_m = Sr_m .+ Vm_field
            Mm_m = -Sr_m .+ Vm_field

            wMp_p = grid.w_3d .* Mp_p; wMm_p = grid.w_3d .* Mm_p
            wMp_m = grid.w_3d .* Mp_m; wMm_m = grid.w_3d .* Mm_m

            H_uu = zeros(Float64, bas.nu, bas.nu)
            H_ll = zeros(Float64, bas.nl, bas.nl)
            for ip in 1:2, c in 1:4
                ui = bas.up_idx[ip, c]
                if !isempty(ui)
                    Ug = bas.U_grids[ip, c]
                    H_uu[ui, ui] .= Ug' * (wMp_p .* Ug)
                end
                li = bas.lo_idx[ip, c]
                if !isempty(li)
                    Lg = bas.L_grids[ip, c]
                    H_ll[li, li] .= Lg' * (wMm_p .* Lg)
                end
            end
            # Parity-mixing (pi=+1, c) <-> (pi=-1, partner(c)) via odd tetrahedral V^-
            for c in 1:4
                cp = PARTNER_CODE[c]
                u1 = bas.up_idx[1, c]; u2 = bas.up_idx[2, cp]
                if !isempty(u1) && !isempty(u2)
                    M_mix = bas.U_grids[1, c]' * (wMp_m .* bas.U_grids[2, cp])
                    H_uu[u1, u2] .= M_mix
                    H_uu[u2, u1] .= M_mix'
                end
                l1 = bas.lo_idx[1, c]; l2 = bas.lo_idx[2, cp]
                if !isempty(l1) && !isempty(l2)
                    M_mix = bas.L_grids[1, c]' * (wMm_m .* bas.L_grids[2, cp])
                    H_ll[l1, l2] .= M_mix
                    H_ll[l2, l1] .= M_mix'
                end
            end
            H_uu = 0.5 .* (H_uu .+ H_uu')
            H_ll = 0.5 .* (H_ll .+ H_ll')

            H = copy(bas.H_kin)
            H[1:bas.nu, 1:bas.nu] .+= ComplexF64.(H_uu)
            H[(bas.nu + 1):end, (bas.nu + 1):end] .+= ComplexF64.(H_ll)
            H = 0.5 .* (H .+ H')

            F = eigen(Hermitian(H))
            neg = findall(<(0.0), F.values)
            !isempty(neg) && (sea_min = min(sea_min, minimum(abs.(F.values[neg]))))
            pos = findall(>(0.0), F.values)
            n_pos = length(pos)
            cu_pos = zeros(ComplexF64, bas.nu, n_pos)
            cl_pos = zeros(ComplexF64, bas.nl, n_pos)
            all_e = Vector{Float64}(undef, n_pos)
            @inbounds for (k, idx) in enumerate(pos)
                ev = F.values[idx]
                cu = F.vectors[1:bas.nu, idx]
                cl = F.vectors[(bas.nu + 1):end, idx]
                sres = norm(bas.T_lu * cu + (H_ll - ev * I) * cl)
                max_schur = max(max_schur, sres)
                cu_pos[:, k] .= cu
                cl_pos[:, k] .= cl
                all_e[k] = ev - NL3.M
            end

            W_mat = zeros(Float64, bas.nmodes, n_pos)
            ns1 = length(bas.up_s1)
            if ns1 > 0
                K1 = zeros(Float64, ns1 * ns1, n_pos)
                @inbounds for k in 1:n_pos, b in 1:ns1
                    cb = cu_pos[bas.up_s1[b], k]
                    for a in 1:ns1
                        K1[a + (b - 1) * ns1, k] = real(conj(cu_pos[bas.up_s1[a], k]) * cb)
                    end
                end
                W_mat .+= bas.P_s1 * K1
            end
            nsm1 = length(bas.up_sm1)
            if nsm1 > 0
                K2 = zeros(Float64, nsm1 * nsm1, n_pos)
                @inbounds for k in 1:n_pos, b in 1:nsm1
                    cb = cu_pos[bas.up_sm1[b], k]
                    for a in 1:nsm1
                        K2[a + (b - 1) * nsm1, k] = real(conj(cu_pos[bas.up_sm1[a], k]) * cb)
                    end
                end
                W_mat .+= bas.P_sm1 * K2
            end

            bcs = solve_tmr_3d_bcs(all_e, W_mat, target_num)

            rs_p = zeros(ng); rs_m = zeros(ng)
            rv_p = zeros(ng); rv_m = zeros(ng)
            e_sp = 0.0
            u_buf = [zeros(ComplexF64, ng) for _ in 1:2, _ in 1:4]
            l_buf = [zeros(ComplexF64, ng) for _ in 1:2, _ in 1:4]
            for i in 1:n_pos
                n_occ = 2.0 * bcs.occs[i]
                n_occ <= 1e-13 && continue
                e_sp += n_occ * all_e[i]
                cu = @view cu_pos[:, i]
                cl = @view cl_pos[:, i]
                u2p = zeros(ng); l2p = zeros(ng)
                u2m = zeros(ng); l2m = zeros(ng)
                for ip in 1:2, c in 1:4
                    ui = bas.up_idx[ip, c]
                    if !isempty(ui)
                        mul!(u_buf[ip, c], bas.U_grids[ip, c], view(cu, ui))
                        @. u2p += abs2(u_buf[ip, c])
                    else
                        fill!(u_buf[ip, c], 0.0)
                    end
                    li = bas.lo_idx[ip, c]
                    if !isempty(li)
                        mul!(l_buf[ip, c], bas.L_grids[ip, c], view(cl, li))
                        @. l2p += abs2(l_buf[ip, c])
                    else
                        fill!(l_buf[ip, c], 0.0)
                    end
                end
                for c in 1:4
                    cp = PARTNER_CODE[c]
                    ub1 = u_buf[1, c]; ub2 = u_buf[2, cp]
                    lb1 = l_buf[1, c]; lb2 = l_buf[2, cp]
                    @inbounds for g in 1:ng
                        u2m[g] += 2.0 * real(conj(ub1[g]) * ub2[g])
                        l2m[g] += 2.0 * real(conj(lb1[g]) * lb2[g])
                    end
                end
                @. rs_p += n_occ * (u2p - l2p)
                @. rv_p += n_occ * (u2p + l2p)
                @. rs_m += n_occ * (u2m - l2m)
                @. rv_m += n_occ * (u2m + l2m)
            end
            return (rs_p=rs_p, rs_m=rs_m, rv_p=rv_p, rv_m=rv_m, e_sp=e_sp,
                    bcs=bcs, all_e=all_e, H=H)
        end

        sp_p = solve_sp(Vp_p, Vp_m, Z)
        sp_n = solve_sp(Vn_p, Vn_m, N)
        gap_p = sp_p.bcs.avg_gap; gap_n = sp_n.bcs.avg_gap
        e_sp_p = sp_p.all_e; e_sp_n = sp_n.all_e
        last_Hp = sp_p.H; last_Hn = sp_n.H

        rho_p_p .= sp_p.rv_p; rho_p_m .= sp_p.rv_m
        rho_n_p .= sp_n.rv_p; rho_n_m .= sp_n.rv_m
        rho_s_p .= sp_p.rs_p .+ sp_n.rs_p
        rho_s_m .= sp_p.rs_m .+ sp_n.rs_m
        rho_v_p = rho_p_p .+ rho_n_p
        rho_v_m = rho_p_m .+ rho_n_m

        q20_cur = dot(grid.w_3d, Q20_op .* rho_v_p)
        q22_cur = dot(grid.w_3d, Q22_op .* rho_v_p)
        q32_cur = dot(grid.w_3d, Q32_op .* rho_v_m)
        if constrain_q2
            lim20 = 100.0 / q20_scale
            lim22 = 100.0 / q22_scale
            lam20 = clamp(lam20 + C_beta2 * (q20_cur / q20_scale) / q20_scale, -lim20, lim20)
            lam22 = clamp(lam22 + C_beta2 * (q22_cur / q22_scale) / q22_scale, -lim22, lim22)
        end
        if beta32_target != 0.0
            delta_b = (q32_cur - q32_target) / q32_scale
            lam_lim = 150.0 / q32_scale
            lam32 = clamp(lam32 + C_beta32 * delta_b / q32_scale, -lam_lim, lam_lim)
        end

        # Exact parity-split NL3 nonlinear sources for sigma = sigma^+ + sigma^-
        sig2_p = @. sig_p^2 + sig_m^2
        sig2_m = @. 2.0 * sig_p * sig_m
        sig3_p = @. sig_p^3 + 3.0 * sig_p * (sig_m^2)
        sig3_m = @. 3.0 * (sig_p^2) * sig_m + sig_m^3
        sig4_p = @. sig_p^4 + 6.0 * (sig_p^2) * (sig_m^2) + sig_m^4

        sig_p_new = bos.inv_sig_even * (NL3.gsig .* rho_s_p .+ NL3.g2 .* sig2_p .- NL3.g3 .* sig3_p)
        sig_m_new = bos.inv_sig_odd  * (NL3.gsig .* rho_s_m .+ NL3.g2 .* sig2_m .- NL3.g3 .* sig3_m)
        ome_p_new = bos.inv_ome_even * (NL3.gome .* rho_v_p)
        ome_m_new = bos.inv_ome_odd  * (NL3.gome .* rho_v_m)
        rho_p_new = bos.inv_rho_even * (NL3.grho .* (rho_p_p .- rho_n_p))
        rho_m_new = bos.inv_rho_odd  * (NL3.grho .* (rho_p_m .- rho_n_m))
        VC_p_new  = bos.G_coul_even * rho_p_p
        VC_m_new  = bos.G_coul_odd  * rho_p_m

        e_fields = -0.5 * dot(grid.w_3d,
                              Sr_p .* rho_s_p .+ Sr_m .* rho_s_m .+
                              Vome_p .* rho_v_p .+ Vome_m .* rho_v_m .+
                              Vrp_p .* (rho_p_p .- rho_n_p) .+ Vrp_m .* (rho_p_m .- rho_n_m) .+
                              VC_p .* rho_p_p .+ VC_m .* rho_p_m)
        e_nonlin = HBC * dot(grid.w_3d, (1.0 / 6.0) * NL3.g2 .* sig3_p .-
                                        0.25 * NL3.g3 .* sig4_p)
        e_cm = -0.75 * 41.0 * A^(-1.0 / 3.0)
        etot = sp_p.e_sp + sp_n.e_sp + sp_p.bcs.e_pair + sp_n.bcs.e_pair + e_fields + e_nonlin +
               e_cm - dot(grid.w_3d, V_con_p .* rho_v_p .+ V_con_m .* rho_v_m)

        fdiff = max(norm(sig_p_new .- sig_p, Inf), norm(sig_m_new .- sig_m, Inf),
                    norm(ome_p_new .- ome_p, Inf), norm(ome_m_new .- ome_m, Inf),
                    norm(rho_p_new .- rho_p, Inf), norm(rho_m_new .- rho_m, Inf))
        ediff = abs(etot - e_prev)
        mix = it <= 8 ? 0.25 : 0.35
        @. sig_p = (1.0 - mix) * sig_p + mix * sig_p_new
        @. sig_m = (1.0 - mix) * sig_m + mix * sig_m_new
        @. ome_p = (1.0 - mix) * ome_p + mix * ome_p_new
        @. ome_m = (1.0 - mix) * ome_m + mix * ome_m_new
        @. rho_p = (1.0 - mix) * rho_p + mix * rho_p_new
        @. rho_m = (1.0 - mix) * rho_m + mix * rho_m_new
        @. VC_p  = (1.0 - mix) * VC_p  + mix * VC_p_new
        @. VC_m  = (1.0 - mix) * VC_m  + mix * VC_m_new

        if it > 16 && ediff < tol && fdiff < 5e-5 &&
           (!constrain_q2 || (abs(q20_cur) < 0.05 && abs(q22_cur) < 0.05)) &&
           (beta32_target == 0.0 || abs(q32_cur - q32_target) / max(abs(q32_target), 1.0) < 1e-2)
            break
        end
        e_prev = etot
    end

    int_rs = dot(grid.w_3d, rho_s_p)
    int_rp = dot(grid.w_3d, rho_p_p)
    int_rn = dot(grid.w_3d, rho_n_p)
    beta32_out = q32_cur / q32_scale
    return (; name, iters, E_tot=etot, B_per_A=-etot / A, beta32=beta32_out,
            q32=q32_cur, q20=q20_cur, q22=q22_cur, krein_ratio=int_rs / (int_rp + int_rn),
            int_rp, int_rn, delta_p=gap_p, delta_n=gap_n, sea_min, max_schur,
            sym_leak=bas.sym_leak, e_sp_p, e_sp_n, bas, Hn=last_Hn, Hp=last_Hp)
end

# ---------------------------------------------------------------------------
# 7. Majorana Platonic Octahedron Continuous Order Parameter & GB10 CRT Check
# ---------------------------------------------------------------------------

function majorana_stars_3d(J::Real, fK::AbstractVector{<:Number}; tol::Float64=1e-12)
    twoJ = Int(round(2 * J))
    c = ComplexF64.(fK) ./ norm(fK)
    a = [ (isodd(twoJ - k) ? -1.0 : 1.0) * sqrt(Float64(binomial(BigInt(twoJ), BigInt(k)))) * c[k + 1]
          for k in 0:twoJ ]
    cutoff = tol * max(maximum(abs, a), eps(Float64))
    nz = findall(x -> abs(x) > cutoff, a)
    m_north = nz[1] - 1
    d_deg = nz[end] - 1
    m_south = twoJ - d_deg
    deg_rem = d_deg - m_north
    stars = NTuple{3, Float64}[]
    for _ in 1:m_north; push!(stars, (0.0, 0.0, 1.0)); end
    if deg_rem > 0
        sub_a = a[(m_north + 1):(d_deg + 1)]
        C = zeros(ComplexF64, deg_rem, deg_rem)
        for i in 1:(deg_rem - 1); C[i + 1, i] = 1.0 + 0.0im; end
        C[:, end] .= .-(sub_a[1:deg_rem] ./ sub_a[end])
        for z in eigvals(C)
            r2 = abs2(z); inv_d = 1.0 / (1.0 + r2)
            push!(stars, (2.0 * real(z) * inv_d, 2.0 * imag(z) * inv_d, (1.0 - r2) * inv_d))
        end
    end
    for _ in 1:m_south; push!(stars, (0.0, 0.0, -1.0)); end
    return stars
end

function legendre_T1_T4(stars::AbstractVector{NTuple{3, Float64}})
    M = length(stars)
    s1 = s2 = s3 = s4 = 0.0
    @inbounds for a in 1:M, b in 1:M
        na, nb = stars[a], stars[b]
        x = clamp(na[1] * nb[1] + na[2] * nb[2] + na[3] * nb[3], -1.0, 1.0)
        x2 = x * x
        s1 += x
        s2 += 0.5 * (3.0 * x2 - 1.0)
        s3 += 0.5 * (5.0 * x2 * x - 3.0 * x)
        s4 += 0.125 * (35.0 * x2 * x2 - 30.0 * x2 + 3.0)
    end
    invM2 = 1.0 / (M * M)
    T1 = max(0.0, s1 * invM2); T2 = max(0.0, s2 * invM2)
    T3 = max(0.0, s3 * invM2); T4 = max(0.0, s4 * invM2)
    d_oct = sqrt(T1^2 + T2^2 + T3^2 + (T4 - 7.0 / 12.0)^2)
    return (T1=T1, T2=T2, T3=T3, T4=T4, d_oct=d_oct)
end

function run_gb10_tetra_crt_check(sol, logline)
    bas = sol.bas
    d_c = bas.nu + bas.nl
    H_c = sol.Hn
    H_r = [real.(H_c) -imag.(H_c); imag.(H_c) real.(H_c)]
    H_r = 0.5 .* (H_r .+ H_r')
    d_r = 2 * d_c
    H_dr = [H_r zeros(d_r, d_r); zeros(d_r, d_r) H_r]
    F = eigen(Hermitian(0.5 .* (H_c .+ H_c')))
    pos = findall(>(0.0), F.values)
    n_occ = min(16, length(pos))
    Vp_c = F.vectors[:, pos[1:n_occ]]
    Vp_r = [real.(Vp_c) -imag.(Vp_c); imag.(Vp_c) real.(Vp_c)]
    eta_single = vcat(ones(bas.nu), -ones(bas.nl))
    eta_r = Diagonal(vcat(eta_single, eta_single))
    G_eta = Symmetric(0.5 .* (Vp_r' * eta_r * Vp_r .+ (Vp_r' * eta_r * Vp_r)'))
    Fg = eigen(G_eta)
    @assert minimum(Fg.values) > 0.05
    V_eta = Vp_r * (Fg.vectors * Diagonal(1.0 ./ sqrt.(Fg.values)) * Fg.vectors')
    Rp = V_eta * V_eta' * eta_r
    R_dr = [Rp zeros(d_r, d_r); zeros(d_r, d_r) Rp]
    eta_dr = Diagonal(vcat(eta_single, eta_single, eta_single, eta_single))
    D_tot = 2 * d_r
    H_K = Matrix{Float64}(eta_dr) * H_dr
    Om = 0.02 .* (R_dr * H_K - H_K * R_dr)
    I_d = Matrix{Float64}(I, D_tot, D_tot)
    C_cpu = (I_d .- 0.5 .* Om) \ (I_d .+ 0.5 .* Om)
    C_inv = inv(C_cpu)

    dC = CuMatrix{Float64}(C_cpu); dCinv = CuMatrix{Float64}(C_inv); dR = CuMatrix{Float64}(R_dr)
    dT = CUDA.zeros(Float64, D_tot, D_tot); dR1 = CUDA.zeros(Float64, D_tot, D_tot)
    Ozaki2CRT.crt_dgemm!(dT, dR, dCinv; num_moduli=15)
    Ozaki2CRT.crt_dgemm!(dR1, dC, dT; num_moduli=15)
    R1_crt = Array(dR1); R1_cpu = C_cpu * R_dr * C_inv
    idem_crt = norm(R1_crt * R1_crt - R1_crt) / norm(R1_crt)
    rel_crt = norm(R1_crt - R1_cpu) / norm(R1_cpu)
    krein_sym = norm(Matrix{Float64}(eta_dr) * C_cpu' * Matrix{Float64}(eta_dr) - C_inv)
    logline(@sprintf("\n5. GB10 Parity-Mixed T_d Krein-Cayley CRT Audit (D_tot=%d): ||R'^2-R'||/||R'||=%.3e | rel_diff=%.3e | Krein_orth=%.3e",
                     D_tot, idem_crt, rel_crt, krein_sym))
    @assert idem_crt < 1e-12 && rel_crt < 1e-13 && krein_sym < 1e-12
end

function main()
    t0 = time()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("==================================================================================")
    logline("3D Parity-Mixed Tetrahedral (T_d / beta_32, xyz) NL3 + TMR RHB & Majorana Diagnostic")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    W = CUDA.randn(Float64, 512, 512); C = similar(W)
    Ozaki2CRT.crt_dgemm!(C, W, W; num_moduli=15); CUDA.synchronize()

    verify_odd_octupole_coulomb(logline)

    # Part A: 16O (Z=8, N=8, N_sh=4)
    logline("\n2. Part A — 16O (N_sh=4, T_d^D): Exact Q_2 = 0 & 4-Fold G_{3/2} Spinor Degeneracy:")
    logline(@sprintf("   %-16s | %5s | %10s | %6s | %9s | %9s | %11s | %11s | %8s",
                     "Config", "Iters", "E_tot(MeV)", "b32", "Q20(fm2)", "Q22(fm2)", "p3/2 split", "d5/2 split", "MaxSchur"))
    o16_sols = Any[]
    for (nm, b32) in [("16O_td_00", 0.0), ("16O_td_10", 0.10), ("16O_td_20", 0.20)]
        sol = solve_tetrahedral_3d_nl3_tmr(nm, 8, 8; N_sh=4, N_B=12, N_1d=18,
                                            beta32_target=b32, C_beta32=45.0, max_iter=180)
        push!(o16_sols, sol)
        # In r_z=+1: level 1 = 0s1/2 (2-fold), levels 2..3 = 0p3/2 (G_{3/2} 4-fold), level 4 = 0p1/2 (2-fold)
        # levels 5..7 = 0d5/2 -> splits into E_{5/2} (2-fold) + G_{3/2} (4-fold)
        p32_split = abs(sol.e_sp_n[3] - sol.e_sp_n[2])
        d52_e = sort(sol.e_sp_n[5:7])
        # G_{3/2} pair inside 0d_{5/2}: minimum of (e2-e1, e3-e2), E_{5/2} gap = maximum
        d52_pair = min(d52_e[2] - d52_e[1], d52_e[3] - d52_e[2])
        d52_gap  = max(d52_e[2] - d52_e[1], d52_e[3] - d52_e[2])
        logline(@sprintf("   %-16s | %5d | %10.3f | %6.3f | %9.2e | %9.2e | %11.2e | %5.2f/%5.1e | %8.2e",
                         sol.name, sol.iters, sol.E_tot, sol.beta32, sol.q20, sol.q22,
                         p32_split, d52_gap, d52_pair, sol.max_schur))
        @assert abs(sol.int_rp - 8.0) < 1e-8 && abs(sol.int_rn - 8.0) < 1e-8
        @assert abs(sol.q20) < 1e-9 && abs(sol.q22) < 1e-9
        @assert abs(sol.beta32 - b32) < 0.015
        @assert p32_split < 1e-9 && d52_pair < 1e-9
        @assert sol.sym_leak == 0.0 && sol.max_schur < 1e-10
    end
    @assert abs(o16_sols[3].e_sp_n[5] - o16_sols[3].e_sp_n[7]) > 0.05

    # Part B: 64Ge (Z=N=32) & 80Zr (Z=N=40) at N_sh=5 along pure Q2=0 T_d trajectory
    logline("\n3. Part B — 64Ge (N=Z=32) & 80Zr (N=Z=40) T_d Surface (N_sh=5, constrained Q20=Q22=0):")
    logline(@sprintf("   %-16s | %5s | %10s | %6s | %9s | %9s | %11s | %10s | %8s",
                     "Config", "Iters", "E_tot(MeV)", "b32", "Q20(fm2)", "Q22(fm2)", "Δp/Δn (MeV)", "G32(nQ:Δ)", "SeaGap"))
    ge64_td = Any[]; zr80_td = Any[]
    for (nuc_name, Z, N, store) in [("64Ge", 32, 32, ge64_td), ("80Zr", 40, 40, zr80_td)]
        for b32 in (0.0, 0.08, 0.16, 0.24)
            nm = @sprintf("%s_td_%02d", nuc_name, Int(round(100 * b32)))
            sol = solve_tetrahedral_3d_nl3_tmr(nm, Z, N; N_sh=5, N_B=14, N_1d=18,
                                                beta32_target=b32, constrain_q2=true,
                                                C_beta2=60.0, C_beta32=90.0, max_iter=240)
            push!(store, sol)
            occ_n = Z ÷ 2
            qs = quartet_pair_stats(sol.e_sp_n[1:min(occ_n + 6, length(sol.e_sp_n))])
            logline(@sprintf("   %-16s | %5d | %10.3f | %6.3f | %9.2e | %9.2e | %5.3f/%5.3f | %2d:%6.1e | %8.2f",
                             sol.name, sol.iters, sol.E_tot, sol.beta32, sol.q20, sol.q22,
                             sol.delta_p, sol.delta_n, qs.n_quartets, qs.max_split, sol.sea_min))
            @assert abs(sol.int_rp - Z) < 1e-8 && abs(sol.int_rn - N) < 1e-8
            @assert abs(sol.q20) < 0.1 && abs(sol.q22) < 0.1
            @assert abs(sol.beta32 - b32) < 0.015
            @assert sol.sym_leak == 0.0 && sol.max_schur < 1e-10 && sol.sea_min > 40.0
            @assert sol.krein_ratio < 1.0 && qs.max_split < 5e-3 && qs.n_quartets >= 3
        end
    end

    # Part C: Majorana Platonic Octahedron continuous order parameter (J=3^- pear <-> T_d path)
    logline("\n4. Part C — Majorana Platonic Octahedron Continuous Order Parameter (Y30 -> Y32):")
    logline(@sprintf("   %-12s | %7s | %7s | %7s | %7s | %10s",
                     "theta/pi", "T1", "T2", "T3", "T4", "d_oct"))
    # Basis ordering K = -3, -2, -1, 0, +1, +2, +3
    k_y30 = ComplexF64[0, 0, 0, 1, 0, 0, 0]
    k_y32 = ComplexF64[0, -1/sqrt(2), 0, 0, 0, 1/sqrt(2), 0]
    prev_T2 = Inf
    last_doct = Inf
    for frac in (0.0, 0.125, 0.25, 0.375, 0.5)
        th = frac * pi
        fK = cos(th) .* k_y30 .+ sin(th) .* k_y32
        stars = majorana_stars_3d(3, fK)
        mp = legendre_T1_T4(stars)
        logline(@sprintf("   %-12.3f | %7.4f | %7.4f | %7.4f | %7.4f | %10.3e",
                         frac, mp.T1, mp.T2, mp.T3, mp.T4, mp.d_oct))
        @assert mp.T2 <= prev_T2 + 1e-12
        prev_T2 = mp.T2
        last_doct = mp.d_oct
    end
    @assert last_doct < 1e-13

    run_gb10_tetra_crt_check(ge64_td[3], logline)

    dt = time() - t0
    logline(@sprintf("\nRuntime: %.2f s", dt))
    logline("ALL_TETRAHEDRAL_TD_NL3_TMR_CHECKS_PASSED")
    mkpath(dirname(TD_REPORT_PATH))
    write(TD_REPORT_PATH, join(lines, "\n") * "\n")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
