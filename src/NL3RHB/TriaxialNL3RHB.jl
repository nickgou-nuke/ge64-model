# SPDX-License-Identifier: Apache-2.0
"""
    TriaxialNL3RHB

Full 3D self-consistent triaxial NL3 Dirac-Walecka Relativistic Hartree-Bogoliubov
solver in exact D_{2h} symmetry blocks with 1D x 1D x 1D Cartesian Talmi-Moshinsky
separable Tian-Ma-Ring pairing, general odd-A quasiparticle blocking, optional 1-loop
QED Uehling vacuum polarization, Krein-Majorana Cayley cooling, and Inglis-Belyaev /
cranked Thouless-Valatin moments of inertia.
"""
module TriaxialNL3RHB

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

if _find_module_up(:DensityDependentRMF) === nothing
    include(joinpath(@__DIR__, "..", "v2", "DensityDependentRMF.jl"))
end
const _DDRMF = let m = _find_module_up(:DensityDependentRMF)
    m !== nothing ? m : getfield(@__MODULE__, :DensityDependentRMF)
end

const _OZAKI2_MOD = _find_module_up(:Ozaki2)

const NL3_PARAMS = _SPH.NL3_PARAMS
const NL3 = _SPH.NL3_PARAMS
const HBC = _SPH.HBC
const E2_COUL = _SPH.E2_COUL
const G_TMR = _SPH.G_TMR
const A_TMR = _SPH.A_TMR

const _CUDA_PKGID = Base.PkgId(Base.UUID("052768ef-5323-5732-b1bb-66c8b64840ba"), "CUDA")

@inline function _resolve_cuda(cuda_mod=nothing)
    get(ENV, "JULIA_SMOKE_CPU_ONLY", "0") == "1" && return nothing
    cmod = cuda_mod !== nothing ? cuda_mod : get(Base.loaded_modules, _CUDA_PKGID, nothing)
    if cmod === nothing && isdefined(Main, :CUDA)
        cmod = getfield(Main, :CUDA)
    end
    cmod === nothing && return nothing
    try
        return cmod.functional() ? cmod : nothing
    catch
        return nothing
    end
end

@inline function _resolve_crt_gemm(crt_gemm_fn=nothing)
    crt_gemm_fn !== nothing && return crt_gemm_fn
    if isdefined(Main, :Ozaki2CRT)
        m = getfield(Main, :Ozaki2CRT)
        try
            if m.has_gb10_ozaki2()
                return (C, A, B; num_moduli=16) -> m.crt_dgemm!(C, A, B; num_moduli=num_moduli)
            end
        catch
        end
    end
    if _OZAKI2_MOD !== nothing
        try
            if _OZAKI2_MOD.gpu_available()
                m = _OZAKI2_MOD.Ozaki2CRT
                return (C, A, B; num_moduli=16) -> m.crt_dgemm!(C, A, B; num_moduli=num_moduli)
            end
        catch
        end
    end
    return nothing
end

export CartesianOctantGrid, build_cartesian_octant_grid
export BosonHelmholtz3D, build_boson_helmholtz_3d, build_point_coupling_laplacian_3d
export DiracCartState, DiracD2hBlock, build_dirac_d2h_blocks
export Triaxial3DWorkspace, build_triaxial_3d_workspace
export build_1d_tmr_table, solve_tmr_3d_bcs, solve_tmr_3d_ln_bcs
export solve_triaxial_3d_nl3_tmr, solve_triaxial_3d_ddpc1_tmr, run_krein_majorana_cayley_cooling
export compute_triaxial_ib_and_tv_moi, solve_cranked_triaxial_3d_nl3_tmr
export gauss_hermite_rule, hermite_ho_array

# ---------------------------------------------------------------------------
# 1. 1D Gauss-Hermite & Positive-Octant D_{2h} 3D Cartesian Quadrature Grid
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
    w_3d::Vector{Float64}
end

function build_cartesian_octant_grid(A_mass::Int; N_1d::Int=20, N_max::Int=16, M_nuc::Float64=NL3.M)
    @assert iseven(N_1d) "N_1d must be even so positive octant has exact mirror symmetry"
    b = HBC / sqrt(M_nuc * 41.0 * A_mass^(-1.0 / 3.0))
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
    w_3d = Vector{Float64}(undef, ng)
    idx = 0
    @inbounds for ix in 1:N_pos, iy in 1:N_pos, iz in 1:N_pos
        idx += 1
        x_3d[idx] = q_pos[ix]
        y_3d[idx] = q_pos[iy]
        z_3d[idx] = q_pos[iz]
        w_3d[idx] = 8.0 * w_pos[ix] * w_pos[iy] * w_pos[iz]
    end

    return CartesianOctantGrid(N_pos, b, q_pos, w_pos, P_1d, x_3d, y_3d, z_3d, w_3d)
end

# ---------------------------------------------------------------------------
# 2. 3D Even-Parity Boson Helmholtz Meson & Coulomb Green's Operators
# ---------------------------------------------------------------------------

struct BosonHelmholtz3D
    U_B::Matrix{Float64}
    K_B::Matrix{Float64}
    inv_sig::Matrix{Float64}
    inv_ome::Matrix{Float64}
    inv_rho::Matrix{Float64}
    G_coul::Matrix{Float64}
end
BosonHelmholtz3D(U_B::Matrix{Float64}, inv_sig::Matrix{Float64}, inv_ome::Matrix{Float64},
                 inv_rho::Matrix{Float64}, G_coul::Matrix{Float64}) =
    BosonHelmholtz3D(U_B, zeros(Float64, 0, 0), inv_sig, inv_ome, inv_rho, G_coul)

function build_boson_helmholtz_3d(grid::CartesianOctantGrid; N_B::Int=14, b_B::Float64=grid.b,
                                  include_mesons::Bool=true)
    @assert iseven(N_B)
    PB_1d = b_B == grid.b ? grid.P_1d : hermite_ho_array(N_B, b_B, grid.q_pos)
    states = Tuple{Int, Int, Int}[]
    for nx in 0:2:N_B, ny in 0:2:(N_B - nx), nz in 0:2:(N_B - nx - ny)
        push!(states, (nx, ny, nz))
    end
    M_B = length(states)
    ng = length(grid.w_3d)
    N_pos = grid.N_pos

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
    @assert s_err < 1e-9 "3D Boson basis orthonormality error = $s_err"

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

    inv_sig, inv_ome, inv_rho = if include_mesons
        UW = U_B' .* grid.w_3d'
        function make_green(m_mev::Float64)
            m2 = (m_mev / HBC)^2
            M_op = Symmetric(Matrix(K_sym) .+ m2 .* Matrix(S_B))
            return U_B * (M_op \ UW)
        end
        (make_green(NL3.msig), make_green(NL3.mome), make_green(NL3.mrho))
    else
        (zeros(Float64, 0, 0), zeros(Float64, 0, 0), zeros(Float64, 0, 0))
    end

    dx = [i == 1 ? (grid.q_pos[2] - grid.q_pos[1]) : (i == N_pos ? (grid.q_pos[N_pos] - grid.q_pos[N_pos - 1]) : 0.5 * (grid.q_pos[i + 1] - grid.q_pos[i - 1])) for i in 1:N_pos]
    G_coul = zeros(Float64, ng, ng)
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
            acc = 0.0
            for sx in (-1.0, 1.0), sy in (-1.0, 1.0), sz in (-1.0, 1.0)
                if i == j && sx > 0.0 && sy > 0.0 && sz > 0.0
                    acc += inv_self
                else
                    r = sqrt((xi - sx * xj)^2 + (yi - sy * yj)^2 + (zi - sz * zj)^2)
                    acc += 1.0 / max(r, 1e-12)
                end
            end
            G_coul[i, j] = wj * acc
        end
    end

    return BosonHelmholtz3D(
        U_B,
        K_B,
        inv_sig,
        inv_ome,
        inv_rho,
        G_coul,
    )
end

build_point_coupling_laplacian_3d(grid::CartesianOctantGrid; N_B::Int=14, b_B::Float64=grid.b) =
    build_boson_helmholtz_3d(grid; N_B=N_B, b_B=b_B, include_mesons=false)

# ---------------------------------------------------------------------------
# 3. 1D x 1D x 1D Cartesian TMR Table (Zero Energy Cutoff)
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
# 4. 3D D_{2h} Kinetically Balanced Dirac Spinor Blocks + TMR Form Matrices
# ---------------------------------------------------------------------------

struct DiracCartState
    nx::Int
    ny::Int
    nz::Int
    spin::Int
    p_code::Int
end

struct DiracD2hBlock
    pi_val::Int
    nu::Int
    nl::Int
    up_states::Vector{DiracCartState}
    lo_states::Vector{DiracCartState}
    up_idx_by_code::NTuple{4, Vector{Int}}
    lo_idx_by_code::NTuple{4, Vector{Int}}
    U_grids::NTuple{4, Matrix{Float64}}
    L_grids::NTuple{4, Matrix{Float64}}
    T_ul::Matrix{ComplexF64}
    T_lu::Matrix{ComplexF64}
    H_kin::Matrix{ComplexF64}
    up_s1::Vector{Int}
    up_sm1::Vector{Int}
    P_s1::Matrix{Float64}
    P_sm1::Matrix{Float64}
end

@inline function parity_code(nx::Int, ny::Int, spin::Int)
    ex = iseven(nx); ey = iseven(ny)
    if spin == 1
        return (ex && ey) ? 1 : 2
    else
        return (ex && !ey) ? 3 : 4
    end
end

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

function build_dirac_d2h_blocks(grid::CartesianOctantGrid, N_sh::Int)
    N_low = N_sh + 1
    W1 = build_1d_tmr_table(N_sh, grid.b; a=A_TMR)
    Ncm = 2 * N_sh + 1
    modes = Tuple{Int, Int, Int}[]
    for Nx in 0:2:(Ncm - 1), Ny in 0:2:(Ncm - 1), Nz in 0:2:(Ncm - 1)
        if Nx + Ny + Nz <= 2 * N_sh
            push!(modes, (Nx, Ny, Nz))
        end
    end
    nmodes = length(modes)

    all_up = Tuple{Int, Int, Int, Int, Int, Int}[]
    for N in 0:N_sh, nx in 0:N, ny in 0:(N - nx)
        nz = N - nx - ny
        pt = iseven(N) ? 1 : -1
        for sp in (1, -1)
            rz = (iseven(nx + ny) ? 1 : -1) * sp
            push!(all_up, (nx, ny, nz, sp, pt, rz))
        end
    end

    blocks = DiracD2hBlock[]
    inv_b = 1.0 / grid.b
    sig_factor = HBC * inv_b / sqrt(2.0)

    sym_leak = 0.0
    all_lo = Tuple{Int, Int, Int, Int, Int, Int}[]
    for N in 0:N_low, nx in 0:N, ny in 0:(N - nx)
        nz = N - nx - ny
        pt = iseven(N) ? -1 : 1
        for sp in (1, -1)
            rz = (iseven(nx + ny) ? 1 : -1) * sp
            push!(all_lo, (nx, ny, nz, sp, pt, rz))
        end
    end
    for (nxu, nyu, nzu, spu, ptu, rzu) in all_up, (nxl, nyl, nzl, spl, ptl, rzl) in all_lo
        if ptu != ptl || rzu != rzl
            dx = (nxl == nxu + 1 || nxl == nxu - 1) && nyu == nyl && nzu == nzl
            dy = (nyl == nyu + 1 || nyl == nyu - 1) && nxu == nxl && nzu == nzl
            dz = (nzl == nzu + 1 || nzl == nzu - 1) && nxu == nxl && nyu == nyl
            if dx && spu != spl
                sym_leak += 1.0
            elseif dy && spu != spl
                sym_leak += 1.0
            elseif dz && spu == spl
                sym_leak += 1.0
            end
        end
    end
    @assert sym_leak == 0.0 "D_{2h} symmetry leak detected: $sym_leak"

    ng = length(grid.w_3d)
    for pi_val in (1, -1)
        up_states = DiracCartState[]
        for N in 0:N_sh, nx in 0:N, ny in 0:(N - nx)
            nz = N - nx - ny
            pt = iseven(N) ? 1 : -1
            pt == pi_val || continue
            for sp in (1, -1)
                (iseven(nx + ny) ? 1 : -1) * sp == 1 || continue
                push!(up_states, DiracCartState(nx, ny, nz, sp, parity_code(nx, ny, sp)))
            end
        end

        lo_states = DiracCartState[]
        for N in 0:N_low, nx in 0:N, ny in 0:(N - nx)
            nz = N - nx - ny
            pt = iseven(N) ? -1 : 1
            pt == pi_val || continue
            for sp in (1, -1)
                (iseven(nx + ny) ? 1 : -1) * sp == 1 || continue
                push!(lo_states, DiracCartState(nx, ny, nz, sp, parity_code(nx, ny, sp)))
            end
        end

        nu = length(up_states)
        nl = length(lo_states)
        up_idx_by_code = ntuple(c -> findall(s -> s.p_code == c, up_states), 4)
        lo_idx_by_code = ntuple(c -> findall(s -> s.p_code == c, lo_states), 4)

        U_grids = ntuple(c -> isempty(up_idx_by_code[c]) ? zeros(ng, 0) :
                              hcat([build_3d_spatial_column(grid, up_states[k].nx, up_states[k].ny, up_states[k].nz)
                                    for k in up_idx_by_code[c]]...), 4)
        L_grids = ntuple(c -> isempty(lo_idx_by_code[c]) ? zeros(ng, 0) :
                              hcat([build_3d_spatial_column(grid, lo_states[k].nx, lo_states[k].ny, lo_states[k].nz)
                                    for k in lo_idx_by_code[c]]...), 4)

        for c in 1:4
            if size(U_grids[c], 2) > 0
                @assert norm(U_grids[c]' * (grid.w_3d .* U_grids[c]) - I) < 1e-10
            end
            if size(L_grids[c], 2) > 0
                @assert norm(L_grids[c]' * (grid.w_3d .* L_grids[c]) - I) < 1e-10
            end
        end

        T_ul = zeros(ComplexF64, nu, nl)
        @inbounds for (i, u) in enumerate(up_states), (j, l) in enumerate(lo_states)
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
                    iseven(sa.nx + sb.nx) && iseven(sa.ny + sb.ny) && iseven(sa.nz + sb.nz) || continue
                    col = a + (b - 1) * ns
                    mx = sa.nx + sb.nx; my = sa.ny + sb.ny; mz = sa.nz + sb.nz
                    for (m, (Nx, Ny, Nz)) in enumerate(modes)
                        if Nx <= mx && Ny <= my && Nz <= mz
                            P[m, col] = W1[Nx + 1, sa.nx + 1, sb.nx + 1] *
                                        W1[Ny + 1, sa.ny + 1, sb.ny + 1] *
                                        W1[Nz + 1, sa.nz + 1, sb.nz + 1]
                        end
                    end
                end
            end
            return P
        end

        push!(blocks, DiracD2hBlock(
            pi_val, nu, nl, up_states, lo_states,
            up_idx_by_code, lo_idx_by_code,
            U_grids, L_grids, T_ul, T_lu, H_kin,
            up_s1, up_sm1, make_pflat(up_s1), make_pflat(up_sm1),
        ))
    end

    return blocks, nmodes, sym_leak
end

# ---------------------------------------------------------------------------
# 5. State-Dependent 3D TMR Gap Solver (Zero Energy Cutoff + Odd-A Blocking)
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

function solve_tmr_3d_ln_bcs(energies::Vector{Float64}, W_mat::Matrix{Float64}, target_num::Int;
                             G_pair::Float64=G_TMR, block_idx::Union{Nothing, Int}=nothing,
                             use_ln::Bool=false)
    if block_idx === nothing && !use_ln
        b = solve_tmr_3d_bcs(energies, W_mat, target_num; G_pair=G_pair)
        return (occs=b.occs, deltas=b.deltas, uv=b.uv, avg_gap=b.avg_gap,
                delta_ln=b.avg_gap, lambda=b.lambda, lam2=0.0, e_pair=b.e_pair,
                e_eff=copy(energies), block_idx=nothing)
    end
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
    lam2 = 0.0
    lo_b = minimum(energies) - 30.0
    hi_b = maximum(energies) + 30.0
    e_eff = copy(energies)

    @inline function pair_occ(i::Int, mid::Float64)
        if block_idx !== nothing && i == block_idx
            return 0.5, 0.0
        end
        de = e_eff[i] - mid
        Eqp = hypot(de, deltas[i])
        if Eqp > 1e-14
            return 0.5 * (1.0 - de / Eqp), 0.5 * (deltas[i] / Eqp)
        else
            return (de < 0.0 ? 1.0 : 0.0), 0.0
        end
    end

    collapsed_zero_pair = false
    for it in 1:160
        lo, hi = lo_b, hi_b
        for _ in 1:70
            mid = 0.5 * (lo + hi)
            num = 0.0
            @inbounds for i in 1:n_lev
                occ_i, _ = pair_occ(i, mid)
                num += 2.0 * occ_i
            end
            if num < target_num; lo = mid; else; hi = mid; end
        end
        lam = 0.5 * (lo + hi)

        @inbounds for i in 1:n_lev
            v2[i], uv[i] = pair_occ(i, lam)
        end

        Delta_N = G_pair .* (W_mat * uv)
        new_deltas = W_mat' * Delta_N

        if use_ln
            uv_sum = sum(uv)
            gap_num = dot(uv, new_deltas)
            G_eff = uv_sum > 1e-8 ? gap_num / (uv_sum^2) : 0.0
            s1 = 0.0; s2 = 0.0; s3 = 0.0; s4 = 0.0
            @inbounds for i in 1:n_lev
                block_idx !== nothing && i == block_idx && continue
                u_i = sqrt(max(0.0, 1.0 - v2[i]))
                v_i = sqrt(max(0.0, v2[i]))
                s1 += (u_i^3) * v_i
                s2 += u_i * (v_i^3)
                u2v2 = v2[i] * (1.0 - v2[i])
                s3 += u2v2
                s4 += u2v2^2
            end
            denom_ln = s3^2 - s4
            lam2_new = denom_ln > 1e-8 ? 0.25 * G_eff * max(0.0, s1 * s2 - s4) / denom_ln : 0.0
            lam2 = 0.5 * lam2 + 0.5 * clamp(lam2_new, 0.0, 0.5)
            @. e_eff = energies + 4.0 * lam2 * v2
        end

        err = maximum(abs, new_deltas .- deltas)
        @. deltas = 0.7 * new_deltas + 0.3 * deltas
        if !use_ln && maximum(abs, deltas) < 1e-7 && it > 25
            fill!(deltas, 0.0); fill!(uv, 0.0); fill!(v2, 0.0)
            rem = Float64(target_num)
            if block_idx !== nothing
                v2[block_idx] = 0.5
                rem -= 1.0
            end
            for idx in order
                idx == block_idx && continue
                take = min(rem, 2.0)
                v2[idx] = 0.5 * take
                rem -= take
                rem <= 0.0 && break
            end
            collapsed_zero_pair = true
            break
        end
        err < 1e-10 && break
    end

    uv_sum = 0.0; gap_num = 0.0; e_pair = 0.0; ln_fluc = 0.0
    if !collapsed_zero_pair && (use_ln || maximum(abs, deltas) > 0.0)
        lo, hi = lo_b, hi_b
        for _ in 1:80
            mid = 0.5 * (lo + hi)
            num = 0.0
            @inbounds for i in 1:n_lev
                occ_i, _ = pair_occ(i, mid)
                num += 2.0 * occ_i
            end
            if num < target_num; lo = mid; else; hi = mid; end
        end
        lam = 0.5 * (lo + hi)
        @inbounds for i in 1:n_lev
            v2[i], uv[i] = pair_occ(i, lam)
            uv_sum += uv[i]
            gap_num += uv[i] * deltas[i]
            e_pair -= uv[i] * deltas[i]
            if use_ln && !(block_idx !== nothing && i == block_idx)
                ln_fluc += 4.0 * uv[i]^2
            end
        end
        use_ln && (e_pair -= lam2 * ln_fluc)
    end
    avg_gap = uv_sum > 1e-8 ? (gap_num / uv_sum) : 0.0
    delta_ln = use_ln ? (avg_gap + lam2) : avg_gap
    return (occs=v2, deltas=deltas, uv=uv, avg_gap=avg_gap, delta_ln=delta_ln,
            lambda=lam, lam2=lam2, e_pair=e_pair, e_eff=e_eff, block_idx=block_idx)
end

# ---------------------------------------------------------------------------
# 6. Workspace, Anderson Accelerator & Krein-Majorana M_{4N}(R) Cooling
# ---------------------------------------------------------------------------

mutable struct _AndersonMixer
    m::Int
    damping::Float64
    xs::Vector{Vector{Float64}}
    fs::Vector{Vector{Float64}}
end
_AndersonMixer(; m::Int=5, damping::Float64=0.25) = _AndersonMixer(m, damping, Vector{Float64}[], Vector{Float64}[])
_reset!(am::_AndersonMixer) = (empty!(am.xs); empty!(am.fs))
function _mix!(am::_AndersonMixer, x::Vector{Float64}, gx::Vector{Float64})
    f = gx .- x
    if !isempty(am.fs) && norm(f) > 1.5 * max(norm(am.fs[end]), 1e-12)
        _reset!(am)
    end
    push!(am.xs, copy(x)); push!(am.fs, f)
    if length(am.xs) > am.m
        popfirst!(am.xs); popfirst!(am.fs)
    end
    k = length(am.xs)
    k <= 1 && return x .+ am.damping .* f
    B = zeros(Float64, k + 1, k + 1)
    for i in 1:k, j in i:k
        bij = dot(am.fs[i], am.fs[j])
        B[i, j] = bij; B[j, i] = bij
    end
    sc = max(maximum(abs, @view B[1:k, 1:k]), 1e-12)
    for i in 1:k
        B[i, i] += 1e-7 * sc
        B[i, k + 1] = -sc
        B[k + 1, i] = -sc
    end
    rhs = zeros(Float64, k + 1)
    rhs[k + 1] = -sc
    coeffs = try
        B \ rhs
    catch
        Float64[]
    end
    if length(coeffs) != k + 1 || !all(isfinite, coeffs) || sum(abs, @view coeffs[1:k]) > 4.0
        _reset!(am)
        push!(am.xs, copy(x)); push!(am.fs, f)
        return x .+ am.damping .* f
    end
    x_cand = zeros(Float64, length(x))
    for i in 1:k
        @. x_cand += coeffs[i] * (am.xs[i] + am.damping * am.fs[i])
    end
    if norm(x_cand .- x) > 2.0 * max(norm(f), 1e-12)
        _reset!(am)
        push!(am.xs, copy(x)); push!(am.fs, f)
        return x .+ am.damping .* f
    end
    return x_cand
end

struct Triaxial3DWorkspace
    A::Int
    N_sh::Int
    N_B::Int
    N_1d::Int
    grid::CartesianOctantGrid
    bos::BosonHelmholtz3D
    G_ueh::Matrix{Float64}
    blocks::Vector{DiracD2hBlock}
    nmodes::Int
    sym_leak::Float64
    use_gpu::Bool
    gpu_assets::Any
    functional::Symbol
    params::Any
end
Triaxial3DWorkspace(A::Int, N_sh::Int, N_B::Int, N_1d::Int, grid::CartesianOctantGrid,
                    bos::BosonHelmholtz3D, G_ueh::Matrix{Float64}, blocks::Vector{DiracD2hBlock},
                    nmodes::Int, sym_leak::Float64, use_gpu::Bool, gpu_assets) =
    Triaxial3DWorkspace(A, N_sh, N_B, N_1d, grid, bos, G_ueh, blocks, nmodes, sym_leak,
                        use_gpu, gpu_assets, :NL3, nothing)

function build_triaxial_3d_workspace(A_mass::Int; N_sh::Int=12, N_B::Int=16, N_1d::Int=26,
                                     include_uehling::Bool=true,
                                     use_gpu::Bool=false,
                                     cuda_mod=nothing,
                                     functional::Symbol=:NL3,
                                     params=nothing)
    func_sym = (params !== nothing && params isa _DDRMF.DDPC1Params) ? :DDPC1 : functional
    params_eff = (func_sym == :DDPC1 && params === nothing) ? _DDRMF.ddpc1_default() : params
    M_nuc = (params_eff !== nothing && hasproperty(params_eff, :M)) ? Float64(params_eff.M) : NL3.M
    include_mesons = (func_sym != :DDPC1)

    grid = build_cartesian_octant_grid(A_mass; N_1d=N_1d, N_max=max(N_sh + 4, N_B), M_nuc=M_nuc)
    bos = build_boson_helmholtz_3d(grid; N_B=N_B, b_B=grid.b, include_mesons=include_mesons)
    G_ueh = include_uehling ? _SPH.build_uehling_kernel_3d(grid.x_3d, grid.y_3d, grid.z_3d, grid.w_3d, grid.q_pos, grid.N_pos) : zeros(Float64, 0, 0)
    blocks, nmodes, sym_leak = build_dirac_d2h_blocks(grid, N_sh)
    ng = length(grid.w_3d)
    cmod = use_gpu ? _resolve_cuda(cuda_mod) : nothing
    gpu_assets = if cmod !== nothing
        blk_gpu = map(blocks) do blk
            (
                H_kin_d = cmod.CuMatrix{ComplexF64}(blk.H_kin),
                U_grids_d = ntuple(c -> isempty(blk.up_idx_by_code[c]) ? cmod.zeros(Float64, ng, 0) : cmod.CuMatrix{Float64}(blk.U_grids[c]), 4),
                L_grids_d = ntuple(c -> isempty(blk.lo_idx_by_code[c]) ? cmod.zeros(Float64, ng, 0) : cmod.CuMatrix{Float64}(blk.L_grids[c]), 4),
                U_grids_dc = ntuple(c -> isempty(blk.up_idx_by_code[c]) ? cmod.zeros(ComplexF64, ng, 0) : cmod.CuMatrix{ComplexF64}(blk.U_grids[c]), 4),
                L_grids_dc = ntuple(c -> isempty(blk.lo_idx_by_code[c]) ? cmod.zeros(ComplexF64, ng, 0) : cmod.CuMatrix{ComplexF64}(blk.L_grids[c]), 4),
                P_s1_d = cmod.CuMatrix{Float64}(blk.P_s1),
                P_sm1_d = cmod.CuMatrix{Float64}(blk.P_sm1),
            )
        end
        G_coul_eff = include_uehling ? (bos.G_coul .+ G_ueh) : bos.G_coul
        (
            cuda_mod  = cmod,
            inv_sig_d = include_mesons ? cmod.CuMatrix{Float64}(bos.inv_sig) : cmod.zeros(Float64, 0, 0),
            inv_ome_d = include_mesons ? cmod.CuMatrix{Float64}(bos.inv_ome) : cmod.zeros(Float64, 0, 0),
            inv_rho_d = include_mesons ? cmod.CuMatrix{Float64}(bos.inv_rho) : cmod.zeros(Float64, 0, 0),
            U_B_d     = cmod.CuMatrix{Float64}(bos.U_B),
            K_B_d     = cmod.CuMatrix{Float64}(bos.K_B),
            G_coul_d  = cmod.CuMatrix{Float64}(bos.G_coul),
            G_coul_ueh_d = cmod.CuMatrix{Float64}(G_coul_eff),
            blk_gpu   = blk_gpu,
        )
    else
        nothing
    end
    return Triaxial3DWorkspace(A_mass, N_sh, N_B, N_1d, grid, bos, G_ueh, blocks, nmodes, sym_leak,
                               gpu_assets !== nothing, gpu_assets, func_sym, params_eff)
end

function run_krein_majorana_cayley_cooling(all_e::Vector{Float64}, deltas::Vector{Float64},
                                           lam::Float64, pi_vals::Vector{Int},
                                           block_idx::Union{Nothing, Int}=nothing;
                                           n_steps::Int=10, tau::Float64=0.08,
                                           perturb_scale::Float64=0.02,
                                           use_gpu::Bool=false,
                                           cuda_mod=nothing,
                                           crt_gemm_fn=nothing)
    N = length(all_e)
    N2 = 2 * N
    N4 = 4 * N
    pack4N(Z) = [real.(Z) -imag.(Z); imag.(Z) real.(Z)]

    H_2N = zeros(ComplexF64, N2, N2)
    R_2N = zeros(ComplexF64, N2, N2)
    for pv in (1, -1)
        idx_pv = findall(==(pv), pi_vals)
        npv = length(idx_pv)
        for p in 1:2:(npv - 1)
            a, b = idx_pv[p], idx_pv[p + 1]
            ea = all_e[a] - lam; eb = all_e[b] - lam
            da = (block_idx !== nothing && (a == block_idx || b == block_idx)) ? 0.0 : 0.5 * (deltas[a] + deltas[b])
            H_2N[a, a] = ea; H_2N[b, b] = eb
            H_2N[N + a, N + a] = -ea; H_2N[N + b, N + b] = -eb
            H_2N[a, N + b] = -da; H_2N[b, N + a] = da
            H_2N[N + b, a] = -da; H_2N[N + a, b] = da

            e_avg = 0.5 * (ea + eb)
            Ek = hypot(e_avg, da)
            v2 = Ek > 1e-14 ? 0.5 * (1.0 - e_avg / Ek) : (e_avg < 0.0 ? 1.0 : 0.0)
            uv = Ek > 1e-14 ? 0.5 * (da / Ek) : 0.0
            R_2N[a, a] = v2; R_2N[b, b] = v2
            R_2N[N + a, N + a] = 1.0 - v2; R_2N[N + b, N + b] = 1.0 - v2
            R_2N[a, N + b] = uv; R_2N[b, N + a] = -uv
            R_2N[N + b, a] = uv; R_2N[N + a, b] = -uv
        end
        if isodd(npv)
            a = idx_pv[end]
            ea = all_e[a] - lam
            H_2N[a, a] = ea; H_2N[N + a, N + a] = -ea
            v2 = ea < 0.0 ? 1.0 : 0.0
            R_2N[a, a] = v2; R_2N[N + a, N + a] = 1.0 - v2
        end
        for p in 1:min(12, npv - 1)
            a, b = idx_pv[p], idx_pv[p + 1]
            z = ComplexF64(perturb_scale * cos(0.3 * p), perturb_scale * sin(0.7 * p))
            H_2N[a, b] += z; H_2N[b, a] += conj(z)
            H_2N[N + a, N + b] -= conj(z); H_2N[N + b, N + a] -= z
        end
    end
    H_2N = 0.5 .* (H_2N .+ H_2N')
    G_init = zeros(ComplexF64, N2, N2)
    for pv in (1, -1)
        idx_pv = findall(==(pv), pi_vals)
        for p in 1:2:(length(idx_pv) - 1)
            a, b = idx_pv[p], idx_pv[p + 1]
            g = ComplexF64(0.08 * sin(0.4 * p), 0.05 * cos(0.3 * p))
            G_init[a, b] = g; G_init[b, a] = -conj(g)
            G_init[N + a, N + b] = conj(g); G_init[N + b, N + a] = -g
        end
    end
    I_2N = Matrix{ComplexF64}(I, N2, N2)
    U_init = (I_2N .- 0.5 .* G_init) / (I_2N .+ 0.5 .* G_init)
    R_2N = U_init * R_2N * U_init'
    R_2N = 0.5 .* (R_2N .+ R_2N')

    H4 = pack4N(H_2N)
    R4 = pack4N(R_2N)
    I2N_r = Matrix{Float64}(I, N2, N2)
    Z2N_r = zeros(Float64, N2, N2)
    J4 = [Z2N_r -I2N_r; I2N_r Z2N_r]
    SigX = [zeros(N, N) Matrix{Float64}(I, N, N); Matrix{Float64}(I, N, N) zeros(N, N)]
    S_PH = [SigX Z2N_r; Z2N_r -SigX]
    Pi_2N = Diagonal(vcat(Float64.(pi_vals), Float64.(pi_vals)))
    Pi4 = [Pi_2N Z2N_r; Z2N_r Pi_2N]
    Rz_2N = Diagonal(ones(Float64, N2))
    Rz4 = [Rz_2N Z2N_r; Z2N_r Rz_2N]

    E0 = 0.5 * tr(H4 * R4)
    h_bound = max(1.0, maximum(abs.(all_e .- lam)) + maximum(abs.(deltas)) + 1.0)
    tau_eff = min(tau, 0.8 / h_bound)

    cmod = use_gpu ? _resolve_cuda(cuda_mod) : nothing
    crt_fn = cmod !== nothing ? _resolve_crt_gemm(crt_gemm_fn) : nothing

    if cmod !== nothing
        dH = cmod.CuMatrix{Float64}(H4)
        dJ = cmod.CuMatrix{Float64}(J4)
        dT1 = cmod.zeros(Float64, N4, N4)
        dHe = cmod.zeros(Float64, N4, N4)
        gemm! = crt_fn !== nothing ? crt_fn : ((C, A, B; num_moduli=16) -> mul!(C, A, B))
        gemm!(dT1, dH, dJ; num_moduli=16)
        gemm!(dHe, dJ, dT1; num_moduli=16)
        dHe .= 0.5 .* (dH .- dHe)

        dR = cmod.CuMatrix{Float64}(R4)
        dHR = cmod.zeros(Float64, N4, N4)
        dRH = cmod.zeros(Float64, N4, N4)
        dI4 = cmod.CuMatrix{Float64}(Matrix{Float64}(I, N4, N4))

        for _ in 1:n_steps
            gemm!(dHR, dHe, dR; num_moduli=16)
            gemm!(dRH, dR, dHe; num_moduli=16)
            dOm = dHR .- dRH
            A_p = dI4 .+ (0.5 * tau_eff) .* dOm
            A_m = dI4 .- (0.5 * tau_eff) .* dOm
            dC = A_p \ A_m
            dCt = cmod.CuMatrix{Float64}(transpose(dC))
            gemm!(dT1, dR, dCt; num_moduli=16)
            gemm!(dR, dC, dT1; num_moduli=16)
        end
        cmod.synchronize()
        R4 = Array(dR)
    else
        H_even = 0.5 .* (H4 .- J4 * H4 * J4)
        I4 = Matrix{Float64}(I, N4, N4)
        for _ in 1:n_steps
            Om = H_even * R4 .- R4 * H_even
            C = (I4 .+ (0.5 * tau_eff) .* Om) \ (I4 .- (0.5 * tau_eff) .* Om)
            R4 = C * R4 * transpose(C)
        end
    end

    E_fin = 0.5 * tr(H4 * R4)
    nR = max(1.0, norm(R4))
    idem_err = norm(R4 * R4 .- R4) / nR
    j_err = norm(J4 * R4 .- R4 * J4) / nR
    ph_err = norm(S_PH * R4 * S_PH .- (Matrix{Float64}(I, N4, N4) .- R4)) / nR
    pi_err = norm(Pi4 * R4 .- R4 * Pi4) / nR
    d2_err = norm(Rz4 * R4 .- R4 * Rz4) / nR
    sym_err = norm(R4 .- transpose(R4)) / nR

    return (dim_4N=N4, n_steps=n_steps, E0=E0, E_fin=E_fin, dE=E_fin - E0,
            idem_err=idem_err, j_err=j_err, ph_err=ph_err, pi_err=pi_err,
            d2_err=d2_err, sym_err=sym_err)
end

# ---------------------------------------------------------------------------
# 7. Full 3D Self-Consistent Triaxial NL3 + TMR RHB Solver (CPU + Optional GPU)
# ---------------------------------------------------------------------------

function solve_triaxial_3d_nl3_tmr(name::String, Z::Int, N::Int;
                                   N_sh::Int=5, N_B::Int=16, N_1d::Int=20,
                                   beta_target::Union{Nothing, Float64}=nothing,
                                   gamma_deg_target::Float64=0.0,
                                   beta_seed::Float64=0.0,
                                   gamma_seed::Float64=0.0,
                                   C2::Float64=0.0,
                                   c_aug::Float64=0.0,
                                   max_iter::Int=180, tol::Float64=1e-6,
                                   include_uehling::Bool=true,
                                   use_gpu::Bool=false,
                                   block_h11::Bool=false,
                                   block_odd_proton::Bool=isodd(Z),
                                   block_odd_neutron::Bool=isodd(N),
                                   use_ln::Bool=false,
                                   use_anderson::Bool=false,
                                   run_krein_cooling::Bool=false,
                                   ws_ctx::Union{Nothing, Triaxial3DWorkspace}=nothing,
                                   init_fields=nothing,
                                   cuda_mod=nothing,
                                   crt_gemm_fn=nothing,
                                   functional::Symbol=:NL3,
                                   params=nothing)
    func_sym = (params !== nothing && params isa _DDRMF.DDPC1Params) ? :DDPC1 : functional
    func_sym in (:NL3, :DDPC1) || throw(ArgumentError("Unsupported functional $func_sym (expected :NL3 or :DDPC1)"))
    params_eff = (func_sym == :DDPC1 && params === nothing) ? _DDRMF.ddpc1_default() : params
    M_nuc = (params_eff !== nothing && hasproperty(params_eff, :M)) ? Float64(params_eff.M) : NL3.M

    A = Z + N
    ctx = (ws_ctx !== nothing && ws_ctx.A == A && ws_ctx.N_sh == N_sh &&
           ws_ctx.N_B == N_B && ws_ctx.N_1d == N_1d && ws_ctx.use_gpu == use_gpu &&
           ws_ctx.functional == func_sym) ? ws_ctx :
          build_triaxial_3d_workspace(A; N_sh=N_sh, N_B=N_B, N_1d=N_1d,
                                      include_uehling=include_uehling, use_gpu=use_gpu,
                                      cuda_mod=cuda_mod, functional=func_sym, params=params_eff)
    grid, bos, blocks, nmodes, sym_leak = ctx.grid, ctx.bos, ctx.blocks, ctx.nmodes, ctx.sym_leak

    G_ueh_cpu = if include_uehling
        isempty(ctx.G_ueh) ? _SPH.build_uehling_kernel_3d(grid.x_3d, grid.y_3d, grid.z_3d, grid.w_3d, grid.q_pos, grid.N_pos) : ctx.G_ueh
    else
        zeros(Float64, 0, 0)
    end
    G_coul_eff_cpu = include_uehling ? (bos.G_coul .+ G_ueh_cpu) : bos.G_coul
    G_coul_eff_d = if ctx.use_gpu
        cmod = ctx.gpu_assets.cuda_mod
        include_uehling ? (!isempty(ctx.G_ueh) ? ctx.gpu_assets.G_coul_ueh_d : cmod.CuMatrix{Float64}(G_coul_eff_cpu)) : ctx.gpu_assets.G_coul_d
    else
        nothing
    end

    ng = length(grid.w_3d)
    Q20_op = @. 2.0 * (grid.z_3d^2) - (grid.x_3d^2) - (grid.y_3d^2)
    Q22_op = @. (grid.x_3d^2) - (grid.y_3d^2)

    R0 = 1.24 * A^(1.0 / 3.0)
    R0_A = 1.2 * A^(1.0 / 3.0)
    b2_seed = beta_target === nothing ? beta_seed : beta_target
    gam_rad_seed = deg2rad(beta_target === nothing ? gamma_seed : gamma_deg_target)
    gam_rad = deg2rad(gamma_deg_target)
    q20_target = beta_target === nothing ? nothing :
        (beta_target * 3.0 * A * R0_A^2 / sqrt(5.0 * pi)) * cos(gam_rad)
    q22_target = beta_target === nothing ? nothing :
        (beta_target * sqrt(3.0) * A * R0_A^2 / sqrt(5.0 * pi)) * sin(gam_rad)

    sig_t = zeros(Float64, ng)
    ome_0 = zeros(Float64, ng)
    rho_0 = zeros(Float64, ng)
    Sr_pc = zeros(Float64, ng)
    Vp_pc = zeros(Float64, ng)
    Vn_pc = zeros(Float64, ng)
    V_C   = zeros(Float64, ng)
    rho_s_3d = zeros(Float64, ng)
    rho_p_3d = zeros(Float64, ng)
    rho_n_3d = zeros(Float64, ng)

    if init_fields === nothing
        fac_b = sqrt(5.0 / (4.0 * pi)) * b2_seed
        rx_s = exp(fac_b * cos(gam_rad_seed - 2.0 * pi / 3.0))
        ry_s = exp(fac_b * cos(gam_rad_seed - 4.0 * pi / 3.0))
        rz_s = exp(fac_b * cos(gam_rad_seed))
        r_ell = @. sqrt((grid.x_3d / rx_s)^2 + (grid.y_3d / ry_s)^2 + (grid.z_3d / rz_s)^2)
        ws = 1.0 ./ (1.0 .+ exp.((r_ell .- R0) ./ 0.65))

        V_C .= (1.15 * Z * E2_COUL / max(R0, 1.0)) .* ws
        if func_sym == :DDPC1
            Sr_pc .= -380.0 .* ws
            Vp_pc .= (310.0 - 0.05 * (N - Z) / A * 180.0) .* ws .+ V_C
            Vn_pc .= (310.0 + 0.05 * (N - Z) / A * 180.0) .* ws
            rho_s_3d .= 0.14 .* ws
            rho_p_3d .= (Z / A) * 0.15 .* ws
            rho_n_3d .= (N / A) * 0.15 .* ws
            int_p0 = dot(grid.w_3d, rho_p_3d)
            int_n0 = dot(grid.w_3d, rho_n_3d)
            int_p0 > 1e-12 && (rho_p_3d .*= Z / int_p0)
            int_n0 > 1e-12 && (rho_n_3d .*= N / int_n0)
        else
            sig_t .= (380.0 / (NL3.gsig * HBC)) .* ws
            ome_0 .= (310.0 / (NL3.gome * HBC)) .* ws
            rho_0 .= (Z == N ? 0.0 : -0.05 * (N - Z) / A * (180.0 / (NL3.grho * HBC))) .* ws
        end
    else
        if func_sym == :DDPC1
            V_C .= hasproperty(init_fields, :V_C) ? copy(init_fields.V_C) : zeros(Float64, ng)
            if hasproperty(init_fields, :Sr) && hasproperty(init_fields, :Vp) && hasproperty(init_fields, :Vn)
                Sr_pc .= copy(init_fields.Sr)
                Vp_pc .= copy(init_fields.Vp)
                Vn_pc .= copy(init_fields.Vn)
                if hasproperty(init_fields, :rho_s) && hasproperty(init_fields, :rho_p) && hasproperty(init_fields, :rho_n)
                    rho_s_3d .= copy(init_fields.rho_s)
                    rho_p_3d .= copy(init_fields.rho_p)
                    rho_n_3d .= copy(init_fields.rho_n)
                else
                    rho_s_3d .= max.(0.0, (-0.14 / 380.0) .* Sr_pc)
                    rho_p_3d .= max.(0.0, (Z / max(A, 1) * 0.15 / 310.0) .* Vn_pc)
                    rho_n_3d .= max.(0.0, (N / max(A, 1) * 0.15 / 310.0) .* Vn_pc)
                end
            elseif hasproperty(init_fields, :sig_t) && hasproperty(init_fields, :ome_0) && hasproperty(init_fields, :rho_0)
                Sr_pc .= -NL3.gsig * HBC .* init_fields.sig_t
                Vome_i = NL3.gome * HBC .* init_fields.ome_0
                Vrp_i  = NL3.grho * HBC .* init_fields.rho_0
                Vp_pc .= Vome_i .+ Vrp_i .+ V_C
                Vn_pc .= Vome_i .- Vrp_i
                rho_s_3d .= max.(0.0, (-0.14 / 380.0) .* Sr_pc)
                rho_p_3d .= max.(0.0, (Z / max(A, 1) * 0.15 / 310.0) .* Vn_pc)
                rho_n_3d .= max.(0.0, (N / max(A, 1) * 0.15 / 310.0) .* Vn_pc)
            elseif hasproperty(init_fields, :rho_s) && hasproperty(init_fields, :rho_p) && hasproperty(init_fields, :rho_n)
                rho_s_3d .= copy(init_fields.rho_s)
                rho_p_3d .= copy(init_fields.rho_p)
                rho_n_3d .= copy(init_fields.rho_n)
                p_dd = params_eff::_DDRMF.DDPC1Params
                c_s = bos.U_B' * (grid.w_3d .* rho_s_3d)
                lap_rhos = -(bos.U_B * (bos.K_B * c_s))
                for iq in 1:ng
                    rv_q = rho_p_3d[iq] + rho_n_3d[iq]
                    rtv_q = rho_n_3d[iq] - rho_p_3d[iq]
                    c = _DDRMF.dd_couplings_and_derivs(p_dd, rv_q)
                    Sr_pc[iq] = (c.alpha_S * rho_s_3d[iq] + p_dd.delta_S * lap_rhos[iq]) * HBC
                    sigR_q = _DDRMF.rearrangement_sigma_r(p_dd, rv_q, rho_s_3d[iq], rtv_q)
                    VV = c.alpha_V * rv_q * HBC
                    VTV = c.alpha_TV * rtv_q * HBC
                    Vp_pc[iq] = VV - VTV + sigR_q + V_C[iq]
                    Vn_pc[iq] = VV + VTV + sigR_q
                end
            else
                throw(ArgumentError("init_fields for DDPC1 must provide (Sr, Vp, Vn, V_C), (rho_s, rho_p, rho_n, V_C), or (sig_t, ome_0, rho_0, V_C)"))
            end
        else
            sig_t .= copy(init_fields.sig_t)
            ome_0 .= copy(init_fields.ome_0)
            rho_0 .= copy(init_fields.rho_0)
            V_C   .= copy(init_fields.V_C)
        end
    end

    am = use_anderson ? _AndersonMixer(; m=5, damping=0.25) : nothing
    e_prev = 0.0; etot = 0.0; iters = 0
    ediff = Inf; fdiff = Inf
    scf_converged = false
    lam20 = 0.0; lam22 = 0.0
    q20_cur = 0.0; q22_cur = 0.0
    gap_p = 0.0; gap_n = 0.0
    gap_p_ln = 0.0; gap_n_ln = 0.0
    lam2_p = 0.0; lam2_n = 0.0
    sea_min = Inf; max_schur = 0.0
    last_Hp = Matrix{ComplexF64}[]
    last_Hn = Matrix{ComplexF64}[]
    last_sp_p = nothing
    last_sp_n = nothing
    prev_bp_ref = Ref{Union{Nothing, Int}}(nothing)
    prev_bn_ref = Ref{Union{Nothing, Int}}(nothing)
    Sr_new = func_sym == :DDPC1 ? zeros(Float64, ng) : Float64[]
    Vp_new = func_sym == :DDPC1 ? zeros(Float64, ng) : Float64[]
    Vn_new = func_sym == :DDPC1 ? zeros(Float64, ng) : Float64[]

    for it in 1:max_iter
        iters = it
        sea_min = Inf

        V_con = zeros(Float64, ng)
        if q20_target !== nothing && q22_target !== nothing
            k20 = clamp(lam20 + c_aug * (q20_cur - q20_target), -0.08, 0.08)
            k22 = clamp(lam22 + 3.0 * c_aug * (q22_cur - q22_target), -0.08, 0.08)
            V_con .+= k20 .* Q20_op .+ k22 .* Q22_op
        end

        if func_sym == :DDPC1
            Sr = Sr_pc
            Vome = zeros(Float64, 0)
            Vrp = zeros(Float64, 0)
            Vrn = zeros(Float64, 0)
            Vp_tot = Vp_pc .+ V_con
            Vn_tot = Vn_pc .+ V_con
        else
            Sr   = -NL3.gsig * HBC .* sig_t
            Vome =  NL3.gome * HBC .* ome_0
            Vrp  =  NL3.grho * HBC .* rho_0
            Vrn  = -Vrp
            Vp_tot = Vome .+ Vrp .+ V_C .+ V_con
            Vn_tot = Vome .+ Vrn .+ V_con
        end

        function pick_block_idx(all_e::Vector{Float64}, all_pi::Vector{Int}, W_mat::Matrix{Float64},
                                target_num::Int, should_block_odd::Bool, prev_b_ref::Ref{Union{Nothing, Int}})
            if block_h11
                b0 = solve_tmr_3d_ln_bcs(all_e, W_mat, target_num; use_ln=use_ln)
                neg_idx = findall(==(-1), all_pi)
                return neg_idx[argmin([abs(all_e[i] - b0.lambda) for i in neg_idx])]
            elseif should_block_odd && isodd(target_num)
                b0 = solve_tmr_3d_ln_bcs(all_e, W_mat, target_num; use_ln=use_ln)
                cand = argmin([abs(all_e[i] - b0.lambda) for i in eachindex(all_e)])
                pb = prev_b_ref[]
                if pb !== nothing && 1 <= pb <= length(all_e) && it > 15
                    if it > 50 || abs(all_e[cand] - b0.lambda) + 0.02 >= abs(all_e[pb] - b0.lambda)
                        return pb
                    end
                end
                prev_b_ref[] = cand
                return cand
            end
            return nothing
        end

        function solve_sp(V_field::Vector{Float64}, target_num::Int,
                          should_block_odd::Bool, prev_b_ref::Ref{Union{Nothing, Int}})
            all_e = Float64[]
            all_pi = Int[]
            W_cols = Vector{Matrix{Float64}}()
            H_list = Matrix{ComplexF64}[]
            V_pos_list = Matrix{ComplexF64}[]
            blk_ranges = UnitRange{Int}[]

            if ctx.use_gpu
                cmod = ctx.gpu_assets.cuda_mod
                blk_pos = Vector{Tuple{Any, Any, UnitRange{Int}}}()
                wMp_d = cmod.CuVector{Float64}(grid.w_3d .* (M_nuc .+ Sr .+ V_field))
                wMm_d = cmod.CuVector{Float64}(grid.w_3d .* (-(M_nuc .+ Sr) .+ V_field))

                for (ib, blk) in enumerate(blocks)
                    bg = ctx.gpu_assets.blk_gpu[ib]
                    H_d = copy(bg.H_kin_d)
                    H_ll_cpu = zeros(Float64, blk.nl, blk.nl)
                    for c in 1:4
                        ui = blk.up_idx_by_code[c]
                        if !isempty(ui)
                            Ug = bg.U_grids_d[c]
                            B_u = Array(Ug' * (wMp_d .* Ug))
                            H_d[ui, ui] .+= cmod.CuMatrix{ComplexF64}(0.5 .* (B_u .+ B_u'))
                        end
                        li = blk.lo_idx_by_code[c]
                        if !isempty(li)
                            Lg = bg.L_grids_d[c]
                            B_l = Array(Lg' * (wMm_d .* Lg))
                            B_ls = 0.5 .* (B_l .+ B_l')
                            H_ll_cpu[li, li] .= B_ls
                            H_d[blk.nu .+ li, blk.nu .+ li] .+= cmod.CuMatrix{ComplexF64}(B_ls)
                        end
                    end
                    H_d .= 0.5 .* (H_d .+ H_d')
                    need_diag = (it <= 2 || it == max_iter || it % 20 == 0)
                    need_diag && push!(H_list, Array(H_d))
                    vals_d, vecs_d = cmod.CUSOLVER.heevd!('V', 'U', H_d)
                    vals = Array(vals_d)
                    neg = findall(<(0.0), vals)
                    !isempty(neg) && (sea_min = min(sea_min, minimum(abs.(vals[neg]))))
                    pos = findall(>(0.0), vals)
                    i0, i1 = first(pos), last(pos)
                    n_pos = length(pos)
                    cu_d = vecs_d[1:blk.nu, i0:i1]
                    cl_d = vecs_d[(blk.nu + 1):end, i0:i1]

                    if need_diag
                        cu_cpu = Array(cu_d); cl_cpu = Array(cl_d)
                        sres = norm(blk.T_lu * cu_cpu .+ H_ll_cpu * cl_cpu .- cl_cpu .* vals[pos]')
                        max_schur = max(max_schur, sres)
                        push!(V_pos_list, Array(vecs_d[:, i0:i1]))
                    end

                    W_d = cmod.zeros(Float64, nmodes, n_pos)
                    ns1 = length(blk.up_s1)
                    if ns1 > 0
                        cs1 = cu_d[blk.up_s1, :]
                        K1_d = reshape(real.(reshape(conj.(cs1), ns1, 1, n_pos) .* reshape(cs1, 1, ns1, n_pos)), ns1 * ns1, n_pos)
                        mul!(W_d, bg.P_s1_d, K1_d, 1.0, 1.0)
                    end
                    nsm1 = length(blk.up_sm1)
                    if nsm1 > 0
                        csm1 = cu_d[blk.up_sm1, :]
                        K2_d = reshape(real.(reshape(conj.(csm1), nsm1, 1, n_pos) .* reshape(csm1, 1, nsm1, n_pos)), nsm1 * nsm1, n_pos)
                        mul!(W_d, bg.P_sm1_d, K2_d, 1.0, 1.0)
                    end
                    push!(W_cols, Array(W_d))
                    old_len = length(all_e)
                    append!(all_e, vals[pos] .- M_nuc)
                    append!(all_pi, fill(blk.pi_val, n_pos))
                    er = (old_len + 1):length(all_e)
                    push!(blk_ranges, er)
                    push!(blk_pos, (cu_d, cl_d, er))
                end

                W_mat = reduce(hcat, W_cols)
                b_idx = pick_block_idx(all_e, all_pi, W_mat, target_num, should_block_odd, prev_b_ref)
                bcs = solve_tmr_3d_ln_bcs(all_e, W_mat, target_num; block_idx=b_idx, use_ln=use_ln)

                rs_d = cmod.zeros(Float64, ng); rv_d = cmod.zeros(Float64, ng); e_sp = 0.0
                for (ib, blk) in enumerate(blocks)
                    bg = ctx.gpu_assets.blk_gpu[ib]
                    cu_d, cl_d, erange = blk_pos[ib]
                    occs_b = bcs.occs[erange]
                    act = findall(>(1e-13), occs_b)
                    isempty(act) && continue
                    n_occ = 2.0 .* occs_b[act]
                    sqrt_n = cmod.CuVector{Float64}(sqrt.(n_occ))
                    e_sp += dot(n_occ, all_e[erange[act]])
                    cu_act = cu_d[:, act] .* sqrt_n'
                    cl_act = cl_d[:, act] .* sqrt_n'
                    for c in 1:4
                        ui = blk.up_idx_by_code[c]
                        if !isempty(ui)
                            u2 = vec(sum(abs2, bg.U_grids_dc[c] * cu_act[ui, :]; dims=2))
                            rs_d .+= u2; rv_d .+= u2
                        end
                        li = blk.lo_idx_by_code[c]
                        if !isempty(li)
                            l2 = vec(sum(abs2, bg.L_grids_dc[c] * cl_act[li, :]; dims=2))
                            rs_d .-= l2; rv_d .+= l2
                        end
                    end
                end
                return (rs=Array(rs_d), rv=Array(rv_d), e_sp=e_sp, bcs=bcs, H_list=H_list,
                        all_e=all_e, all_pi=all_pi, W_mat=W_mat, blk_ranges=blk_ranges,
                        V_pos_list=V_pos_list)
            else
                meta = Tuple{DiracD2hBlock, Vector{ComplexF64}, Vector{ComplexF64}}[]
                Mp = M_nuc .+ Sr .+ V_field
                Mm = -(M_nuc .+ Sr) .+ V_field
                wMp = grid.w_3d .* Mp
                wMm = grid.w_3d .* Mm

                for blk in blocks
                    H_uu = zeros(Float64, blk.nu, blk.nu)
                    H_ll = zeros(Float64, blk.nl, blk.nl)
                    for c in 1:4
                        ui = blk.up_idx_by_code[c]
                        !isempty(ui) && (H_uu[ui, ui] .= blk.U_grids[c]' * (wMp .* blk.U_grids[c]))
                        li = blk.lo_idx_by_code[c]
                        !isempty(li) && (H_ll[li, li] .= blk.L_grids[c]' * (wMm .* blk.L_grids[c]))
                    end
                    H_uu = 0.5 .* (H_uu .+ H_uu'); H_ll = 0.5 .* (H_ll .+ H_ll')
                    H = copy(blk.H_kin)
                    H[1:blk.nu, 1:blk.nu] .+= ComplexF64.(H_uu)
                    H[(blk.nu + 1):end, (blk.nu + 1):end] .+= ComplexF64.(H_ll)
                    H = 0.5 .* (H .+ H')
                    push!(H_list, H)

                    F = eigen(Hermitian(H))
                    neg = findall(<(0.0), F.values)
                    !isempty(neg) && (sea_min = min(sea_min, minimum(abs.(F.values[neg]))))
                    pos = findall(>(0.0), F.values)
                    n_pos = length(pos)
                    cu_pos = zeros(ComplexF64, blk.nu, n_pos)
                    old_len = length(all_e)
                    @inbounds for (k, idx) in enumerate(pos)
                        ev = F.values[idx]
                        cu = F.vectors[1:blk.nu, idx]; cl = F.vectors[(blk.nu + 1):end, idx]
                        sres = norm(blk.T_lu * cu + (H_ll - ev * I) * cl)
                        max_schur = max(max_schur, sres)
                        cu_pos[:, k] .= cu
                        push!(all_e, ev - M_nuc); push!(all_pi, blk.pi_val); push!(meta, (blk, cu, cl))
                    end
                    push!(blk_ranges, (old_len + 1):length(all_e))
                    push!(V_pos_list, F.vectors[:, pos])

                    W_blk = zeros(Float64, nmodes, n_pos)
                    ns1 = length(blk.up_s1)
                    if ns1 > 0
                        K1 = zeros(Float64, ns1 * ns1, n_pos)
                        @inbounds for k in 1:n_pos, b in 1:ns1
                            cb = cu_pos[blk.up_s1[b], k]
                            for a in 1:ns1
                                K1[a + (b - 1) * ns1, k] = real(conj(cu_pos[blk.up_s1[a], k]) * cb)
                            end
                        end
                        W_blk .+= blk.P_s1 * K1
                    end
                    nsm1 = length(blk.up_sm1)
                    if nsm1 > 0
                        K2 = zeros(Float64, nsm1 * nsm1, n_pos)
                        @inbounds for k in 1:n_pos, b in 1:nsm1
                            cb = cu_pos[blk.up_sm1[b], k]
                            for a in 1:nsm1
                                K2[a + (b - 1) * nsm1, k] = real(conj(cu_pos[blk.up_sm1[a], k]) * cb)
                            end
                        end
                        W_blk .+= blk.P_sm1 * K2
                    end
                    push!(W_cols, W_blk)
                end

                W_mat = reduce(hcat, W_cols)
                b_idx = pick_block_idx(all_e, all_pi, W_mat, target_num, should_block_odd, prev_b_ref)
                bcs = solve_tmr_3d_ln_bcs(all_e, W_mat, target_num; block_idx=b_idx, use_ln=use_ln)

                rs = zeros(Float64, ng); rv = zeros(Float64, ng); e_sp = 0.0
                for i in eachindex(all_e)
                    n_occ = 2.0 * bcs.occs[i]
                    n_occ <= 1e-13 && continue
                    blk, cu, cl = meta[i]
                    u2_sum = zeros(Float64, ng); l2_sum = zeros(Float64, ng)
                    for c in 1:4
                        ui = blk.up_idx_by_code[c]
                        !isempty(ui) && (u2_sum .+= abs2.(blk.U_grids[c] * cu[ui]))
                        li = blk.lo_idx_by_code[c]
                        !isempty(li) && (l2_sum .+= abs2.(blk.L_grids[c] * cl[li]))
                    end
                    @. rs += n_occ * (u2_sum - l2_sum)
                    @. rv += n_occ * (u2_sum + l2_sum)
                    e_sp += n_occ * all_e[i]
                end
                return (rs=rs, rv=rv, e_sp=e_sp, bcs=bcs, H_list=H_list,
                        all_e=all_e, all_pi=all_pi, W_mat=W_mat, blk_ranges=blk_ranges,
                        V_pos_list=V_pos_list)
            end
        end

        sp_p = solve_sp(Vp_tot, Z, block_odd_proton, prev_bp_ref)
        sp_n = solve_sp(Vn_tot, N, block_odd_neutron, prev_bn_ref)
        last_sp_p = sp_p; last_sp_n = sp_n
        gap_p = sp_p.bcs.avg_gap; gap_n = sp_n.bcs.avg_gap
        gap_p_ln = sp_p.bcs.delta_ln; gap_n_ln = sp_n.bcs.delta_ln
        lam2_p = sp_p.bcs.lam2; lam2_n = sp_n.bcs.lam2
        if !isempty(sp_p.H_list)
            last_Hp = sp_p.H_list; last_Hn = sp_n.H_list
        end

        if func_sym == :DDPC1
            rho_p_sp = sp_p.rv
            rho_n_sp = sp_n.rv
            rho_s_sp = sp_p.rs .+ sp_n.rs
            rho_s_prev = copy(rho_s_3d)
            rho_p_prev = copy(rho_p_3d)
            rho_n_prev = copy(rho_n_3d)
            mix_rho = it <= 6 ? 0.35 : 0.60
            @. rho_s_3d = (1.0 - mix_rho) * rho_s_3d + mix_rho * rho_s_sp
            @. rho_p_3d = (1.0 - mix_rho) * rho_p_3d + mix_rho * rho_p_sp
            @. rho_n_3d = (1.0 - mix_rho) * rho_n_3d + mix_rho * rho_n_sp
            rho_v_3d = rho_p_3d .+ rho_n_3d
            rho_tv_3d = rho_n_3d .- rho_p_3d

            q20_cur = dot(grid.w_3d, Q20_op .* (rho_p_sp .+ rho_n_sp))
            q22_cur = dot(grid.w_3d, Q22_op .* (rho_p_sp .+ rho_n_sp))
            if q20_target !== nothing && q22_target !== nothing && (C2 > 0.0)
                if !use_anderson || it % 12 == 0
                    lam20 = clamp(lam20 + C2 * (q20_cur - q20_target), -0.08, 0.08)
                    lam22 = clamp(lam22 + (3.0 * C2) * (q22_cur - q22_target), -0.08, 0.08)
                    am !== nothing && _reset!(am)
                end
            end

            if ctx.use_gpu
                cmod = ctx.gpu_assets.cuda_mod
                VC_new = Array(G_coul_eff_d * cmod.CuVector{Float64}(rho_p_3d))
                c_s_d = ctx.gpu_assets.U_B_d' * cmod.CuVector{Float64}(grid.w_3d .* rho_s_3d)
                lap_rhos = -Array(ctx.gpu_assets.U_B_d * (ctx.gpu_assets.K_B_d * c_s_d))
            else
                VC_new = G_coul_eff_cpu * rho_p_3d
                c_s = bos.U_B' * (grid.w_3d .* rho_s_3d)
                lap_rhos = -(bos.U_B * (bos.K_B * c_s))
            end

            p_dd = params_eff::_DDRMF.DDPC1Params
            E_meson = 0.0
            @inbounds for iq in 1:ng
                rv_q = rho_v_3d[iq]
                rs_q = rho_s_3d[iq]
                rtv_q = rho_tv_3d[iq]
                c = _DDRMF.dd_couplings_and_derivs(p_dd, rv_q)
                Sr_new[iq] = (c.alpha_S * rs_q + p_dd.delta_S * lap_rhos[iq]) * HBC
                sigR_q = _DDRMF.rearrangement_sigma_r(p_dd, rv_q, rs_q, rtv_q)
                VV = c.alpha_V * rv_q * HBC
                VTV = c.alpha_TV * rtv_q * HBC
                Vp_new[iq] = VV - VTV + sigR_q + VC_new[iq]
                Vn_new[iq] = VV + VTV + sigR_q
                E_meson += grid.w_3d[iq] * 0.5 * (Sr_new[iq] * rs_q + VV * rv_q + VTV * rtv_q)
            end
            E_coul = 0.5 * dot(grid.w_3d, VC_new .* rho_p_3d)
            E_kin = sp_p.e_sp + sp_n.e_sp - dot(grid.w_3d, Sr .* rho_s_sp .+ Vp_tot .* rho_p_sp .+ Vn_tot .* rho_n_sp)
            e_cm = -0.75 * 41.0 * A^(-1.0 / 3.0)
            etot = E_kin + E_meson + E_coul + sp_p.bcs.e_pair + sp_n.bcs.e_pair + e_cm

            fdiff = max(norm(Sr_new .- Sr_pc, Inf), norm(Vp_new .- Vp_pc, Inf), norm(Vn_new .- Vn_pc, Inf))
            ediff = abs(etot - e_prev)

            if am !== nothing && it >= 20 && fdiff < 10.0
                x_cur = vcat(Sr_pc, Vp_pc, Vn_pc, V_C, 100.0 .* rho_s_prev, 100.0 .* rho_p_prev, 100.0 .* rho_n_prev)
                x_new = vcat(Sr_new, Vp_new, Vn_new, VC_new, 100.0 .* rho_s_sp, 100.0 .* rho_p_sp, 100.0 .* rho_n_sp)
                x_next = _mix!(am, x_cur, x_new)
                rs_next = @view x_next[(4 * ng + 1):(5 * ng)]
                rp_next = @view x_next[(5 * ng + 1):(6 * ng)]
                rn_next = @view x_next[(6 * ng + 1):(7 * ng)]
                if minimum(rs_next) < -1e-3 || minimum(rp_next) < -1e-3 || minimum(rn_next) < -1e-3 ||
                   norm(x_next .- x_cur) > 2.0 * max(norm(x_new .- x_cur), 1e-8)
                    _reset!(am)
                    mix_pot = 0.65
                    @. Sr_pc = (1.0 - mix_pot) * Sr_pc + mix_pot * Sr_new
                    @. Vp_pc = (1.0 - mix_pot) * Vp_pc + mix_pot * Vp_new
                    @. Vn_pc = (1.0 - mix_pot) * Vn_pc + mix_pot * Vn_new
                    @. V_C   = (1.0 - mix_pot) * V_C   + mix_pot * VC_new
                else
                    Sr_pc .= x_next[1:ng]
                    Vp_pc .= x_next[(ng + 1):(2 * ng)]
                    Vn_pc .= x_next[(2 * ng + 1):(3 * ng)]
                    V_C   .= x_next[(3 * ng + 1):(4 * ng)]
                    rho_s_3d .= 0.01 .* rs_next
                    rho_p_3d .= 0.01 .* rp_next
                    rho_n_3d .= 0.01 .* rn_next
                end
            else
                am !== nothing && _reset!(am)
                mix_pot = it <= 6 ? 0.40 : 0.65
                @. Sr_pc = (1.0 - mix_pot) * Sr_pc + mix_pot * Sr_new
                @. Vp_pc = (1.0 - mix_pot) * Vp_pc + mix_pot * Vp_new
                @. Vn_pc = (1.0 - mix_pot) * Vn_pc + mix_pot * Vn_new
                @. V_C   = (1.0 - mix_pot) * V_C   + mix_pot * VC_new
            end

            f_tol = max(1e-4, 100.0 * tol)
            step_conv = it > 16 && ediff < tol && fdiff < f_tol &&
                        (q20_target === nothing || abs(q20_cur - q20_target) < 0.8) &&
                        (q22_target === nothing || abs(q22_cur - q22_target) < 0.8)
            if step_conv
                scf_converged = true
                break
            end
            e_prev = etot
        else
            rho_p_3d .= sp_p.rv; rho_n_3d .= sp_n.rv
            rho_s_3d .= sp_p.rs .+ sp_n.rs
            rho_v_3d = rho_p_3d .+ rho_n_3d

            q20_cur = dot(grid.w_3d, Q20_op .* rho_v_3d)
            q22_cur = dot(grid.w_3d, Q22_op .* rho_v_3d)
            if q20_target !== nothing && q22_target !== nothing && (C2 > 0.0)
                if !use_anderson || it % 12 == 0
                    lam20 = clamp(lam20 + C2 * (q20_cur - q20_target), -0.08, 0.08)
                    lam22 = clamp(lam22 + (3.0 * C2) * (q22_cur - q22_target), -0.08, 0.08)
                    am !== nothing && _reset!(am)
                end
            end

            src_sig = NL3.gsig .* rho_s_3d .+ NL3.g2 .* (sig_t .^ 2) .- NL3.g3 .* (sig_t .^ 3)
            if ctx.use_gpu
                cmod = ctx.gpu_assets.cuda_mod
                sig_new = Array(ctx.gpu_assets.inv_sig_d * cmod.CuVector{Float64}(src_sig))
                ome_new = Array(ctx.gpu_assets.inv_ome_d * cmod.CuVector{Float64}(NL3.gome .* rho_v_3d))
                rho_new = Array(ctx.gpu_assets.inv_rho_d * cmod.CuVector{Float64}(NL3.grho .* (rho_p_3d .- rho_n_3d)))
                VC_new  = Array(G_coul_eff_d * cmod.CuVector{Float64}(rho_p_3d))
            else
                sig_new = bos.inv_sig * src_sig
                ome_new = bos.inv_ome * (NL3.gome .* rho_v_3d)
                rho_new = bos.inv_rho * (NL3.grho .* (rho_p_3d .- rho_n_3d))
                VC_new  = G_coul_eff_cpu * rho_p_3d
            end

            e_fields = -0.5 * dot(grid.w_3d, Sr .* rho_s_3d .+ Vome .* rho_v_3d .+
                                              Vrp .* rho_p_3d .+ Vrn .* rho_n_3d .+
                                              V_C .* rho_p_3d)
            e_nonlin = HBC * dot(grid.w_3d, (1.0 / 6.0) * NL3.g2 .* (sig_t .^ 3) .-
                                            0.25 * NL3.g3 .* (sig_t .^ 4))
            e_cm = -0.75 * 41.0 * A^(-1.0 / 3.0)
            etot = sp_p.e_sp + sp_n.e_sp + sp_p.bcs.e_pair + sp_n.bcs.e_pair + e_fields + e_nonlin + e_cm -
                   dot(grid.w_3d, V_con .* rho_v_3d)

            fdiff = max(norm(sig_new .- sig_t, Inf), norm(ome_new .- ome_0, Inf), norm(rho_new .- rho_0, Inf))
            ediff = abs(etot - e_prev)

            if am !== nothing && it >= 25 && fdiff < 0.015
                x_cur = vcat(sig_t, ome_0, rho_0, V_C ./ 100.0)
                x_new = vcat(sig_new, ome_new, rho_new, VC_new ./ 100.0)
                x_next = _mix!(am, x_cur, x_new)
                if minimum(@view x_next[1:ng]) < -1e-4 || minimum(@view x_next[(ng + 1):(2 * ng)]) < -1e-4
                    _reset!(am)
                    mix = 0.35
                    @. sig_t = (1.0 - mix) * sig_t + mix * sig_new
                    @. ome_0 = (1.0 - mix) * ome_0 + mix * ome_new
                    @. rho_0 = (1.0 - mix) * rho_0 + mix * rho_new
                    @. V_C   = (1.0 - mix) * V_C   + mix * VC_new
                else
                    sig_t .= x_next[1:ng]
                    ome_0 .= x_next[(ng + 1):(2 * ng)]
                    rho_0 .= x_next[(2 * ng + 1):(3 * ng)]
                    V_C   .= 100.0 .* x_next[(3 * ng + 1):(4 * ng)]
                end
            else
                am !== nothing && _reset!(am)
                mix = it <= 8 ? 0.25 : 0.35
                @. sig_t = (1.0 - mix) * sig_t + mix * sig_new
                @. ome_0 = (1.0 - mix) * ome_0 + mix * ome_new
                @. rho_0 = (1.0 - mix) * rho_0 + mix * rho_new
                @. V_C   = (1.0 - mix) * V_C   + mix * VC_new
            end

            f_tol = max(5e-5, 20.0 * tol)
            step_conv = it > 16 && ediff < tol && fdiff < f_tol &&
                        (q20_target === nothing || abs(q20_cur - q20_target) < 0.8) &&
                        (q22_target === nothing || abs(q22_cur - q22_target) < 0.8)
            if step_conv
                scf_converged = true
                break
            end
            e_prev = etot
        end
    end

    if isempty(last_sp_p.V_pos_list) || isempty(last_Hp)
        if func_sym == :DDPC1
            Sr = Sr_pc
            Vp_f0 = Vp_pc
            Vn_f0 = Vn_pc
        else
            Sr = -NL3.gsig * HBC .* sig_t; Vome = NL3.gome * HBC .* ome_0
            Vrp = NL3.grho * HBC .* rho_0; Vrn = -Vrp
            Vp_f0 = Vome .+ Vrp .+ V_C
            Vn_f0 = Vome .+ Vrn
        end
        V_con = zeros(Float64, ng)
        if q20_target !== nothing && q22_target !== nothing
            k20 = clamp(lam20 + c_aug * (q20_cur - q20_target), -0.08, 0.08)
            k22 = clamp(lam22 + 3.0 * c_aug * (q22_cur - q22_target), -0.08, 0.08)
            V_con .+= k20 .* Q20_op .+ k22 .* Q22_op
        end
        function capture_final(V_field)
            H_list = Matrix{ComplexF64}[]; V_pos_list = Matrix{ComplexF64}[]
            Mp = M_nuc .+ Sr .+ V_field; Mm = -(M_nuc .+ Sr) .+ V_field
            wMp = grid.w_3d .* Mp; wMm = grid.w_3d .* Mm
            for blk in blocks
                H_uu = zeros(Float64, blk.nu, blk.nu); H_ll = zeros(Float64, blk.nl, blk.nl)
                for c in 1:4
                    ui = blk.up_idx_by_code[c]; !isempty(ui) && (H_uu[ui, ui] .= blk.U_grids[c]' * (wMp .* blk.U_grids[c]))
                    li = blk.lo_idx_by_code[c]; !isempty(li) && (H_ll[li, li] .= blk.L_grids[c]' * (wMm .* blk.L_grids[c]))
                end
                H = copy(blk.H_kin)
                H[1:blk.nu, 1:blk.nu] .+= ComplexF64.(0.5 .* (H_uu .+ H_uu'))
                H[(blk.nu + 1):end, (blk.nu + 1):end] .+= ComplexF64.(0.5 .* (H_ll .+ H_ll'))
                H = 0.5 .* (H .+ H')
                push!(H_list, H)
                if ctx.use_gpu
                    cmod = ctx.gpu_assets.cuda_mod
                    vals_d, vecs_d = cmod.CUSOLVER.heevd!('V', 'U', cmod.CuMatrix{ComplexF64}(H))
                    vals = Array(vals_d); pos = findall(>(0.0), vals)
                    Vpos = Array(vecs_d[:, pos])
                else
                    F = eigen(Hermitian(H))
                    vals = F.values; pos = findall(>(0.0), vals)
                    Vpos = F.vectors[:, pos]
                end
                sres = norm(blk.T_lu * Vpos[1:blk.nu, :] .+ (0.5 .* (H_ll .+ H_ll')) * Vpos[(blk.nu+1):end, :] .-
                            Vpos[(blk.nu+1):end, :] .* vals[pos]')
                max_schur = max(max_schur, sres)
                push!(V_pos_list, Vpos)
            end
            return H_list, V_pos_list
        end
        last_Hp, vp_p = capture_final(Vp_f0 .+ V_con)
        last_Hn, vp_n = capture_final(Vn_f0 .+ V_con)
        last_sp_p = merge(last_sp_p, (H_list=last_Hp, V_pos_list=vp_p))
        last_sp_n = merge(last_sp_n, (H_list=last_Hn, V_pos_list=vp_n))
    end

    krein_audit = if run_krein_cooling
        run_krein_majorana_cayley_cooling(
            last_sp_n.all_e, last_sp_n.bcs.deltas, last_sp_n.bcs.lambda,
            last_sp_n.all_pi, last_sp_n.bcs.block_idx;
            n_steps=10, tau=0.08, use_gpu=ctx.use_gpu,
            cuda_mod=cuda_mod, crt_gemm_fn=crt_gemm_fn,
        )
    else
        nothing
    end

    rho_p_out = last_sp_p.rv
    rho_n_out = last_sp_n.rv
    rho_s_out = last_sp_p.rs .+ last_sp_n.rs
    int_rs = dot(grid.w_3d, rho_s_out)
    int_rp = dot(grid.w_3d, rho_p_out)
    int_rn = dot(grid.w_3d, rho_n_out)
    r2_op = @. grid.x_3d^2 + grid.y_3d^2 + grid.z_3d^2
    r2_p = dot(grid.w_3d, r2_op .* rho_p_out) / int_rp
    r2_n = dot(grid.w_3d, r2_op .* rho_n_out) / int_rn
    r_ch = sqrt(r2_p + 0.64)
    r_skin = sqrt(r2_n) - sqrt(r2_p)
    qmag = sqrt(q20_cur^2 + 3.0 * q22_cur^2)
    beta_out = sqrt(5.0 * pi) / (3.0 * A * R0_A^2) * qmag
    gam_out = qmag > 1e-6 ? rad2deg(atan(sqrt(3.0) * q22_cur, q20_cur)) : 0.0
    converged = scf_converged && abs(int_rp - Z) < 1e-4 && abs(int_rn - N) < 1e-4

    fields_out = func_sym == :DDPC1 ?
        (Sr=Sr_pc, Vp=Vp_pc, Vn=Vn_pc, V_C=V_C, rho_s=rho_s_3d, rho_p=rho_p_3d, rho_n=rho_n_3d) :
        (sig_t=sig_t, ome_0=ome_0, rho_0=rho_0, V_C=V_C)

    return (
        name=name, functional=func_sym,
        helmholtz_meson_solves=(func_sym == :DDPC1 ? 0 : 3 * iters),
        iters=iters, converged=converged,
        E_tot=etot, B_per_A=-etot / A,
        beta=beta_out, gamma_deg=gam_out, q20=q20_cur, q22=q22_cur, r_ch=r_ch, r_skin=r_skin,
        krein_ratio=int_rs / (int_rp + int_rn), int_rp=int_rp, int_rn=int_rn,
        delta_p=gap_p, delta_n=gap_n, sea_min=sea_min, max_schur=max_schur,
        sym_leak=sym_leak, include_uehling=include_uehling,
        blocks=blocks, Hp_blks=last_Hp, Hn_blks=last_Hn,
        delta_p_ln=gap_p_ln, delta_n_ln=gap_n_ln, lam2_p=lam2_p, lam2_n=lam2_n,
        fields=fields_out,
        grid=grid, bos=bos, sp_p=last_sp_p, sp_n=last_sp_n,
        krein_audit=krein_audit, ctx=ctx,
    )
end

function solve_triaxial_3d_ddpc1_tmr(name::String, Z::Int, N::Int;
                                     params=nothing,
                                     kwargs...)
    p = params === nothing ? _DDRMF.ddpc1_default() : params
    return solve_triaxial_3d_nl3_tmr(name, Z, N; functional=:DDPC1, params=p, kwargs...)
end

# ---------------------------------------------------------------------------
# 8. Microscopic Inglis-Belyaev & Cranked Thouless-Valatin Moments of Inertia
# ---------------------------------------------------------------------------

function _build_block_j_ops(blk::DiracD2hBlock)
    nu, nl = blk.nu, blk.nl
    d = nu + nl
    J_x = zeros(ComplexF64, 2d, 2d)
    J_y = zeros(ComplexF64, 2d, 2d)
    J_z = zeros(ComplexF64, 2d, 2d)
    all_states = Vector{NamedTuple{(:nx,:ny,:nz,:spin,:ph,:is_up), Tuple{Int,Int,Int,Int,Float64,Bool}}}(undef, 2d)
    for (i, s) in enumerate(blk.up_states)
        all_states[i] = (nx=s.nx, ny=s.ny, nz=s.nz, spin=s.spin, ph=1.0, is_up=true)
        all_states[d + i] = (nx=s.nx, ny=s.ny, nz=s.nz, spin=-s.spin, ph=-Float64(s.spin), is_up=true)
    end
    for (i, s) in enumerate(blk.lo_states)
        all_states[nu + i] = (nx=s.nx, ny=s.ny, nz=s.nz, spin=s.spin, ph=1.0, is_up=false)
        all_states[d + nu + i] = (nx=s.nx, ny=s.ny, nz=s.nz, spin=-s.spin, ph=-Float64(s.spin), is_up=false)
    end
    @inbounds for j in 1:2d
        b = all_states[j]
        for i in 1:2d
            a = all_states[i]
            a.is_up == b.is_up || continue
            p = a.ph * b.ph
            if a.nx == b.nx && a.ny == b.ny && a.nz == b.nz
                if a.spin != b.spin
                    J_x[i, j] += p * 0.5
                    J_y[i, j] += p * 0.5 * (a.spin == 1 ? -1.0im : 1.0im)
                else
                    J_z[i, j] += p * 0.5 * Float64(a.spin)
                end
            end
            if a.spin == b.spin
                if a.nx == b.nx
                    if a.ny == b.ny + 1 && a.nz == b.nz - 1
                        J_x[i, j] += p * (-1.0im * sqrt(Float64((b.ny + 1) * b.nz)))
                    elseif a.ny == b.ny - 1 && a.nz == b.nz + 1
                        J_x[i, j] += p * (1.0im * sqrt(Float64(b.ny * (b.nz + 1))))
                    end
                end
                if a.ny == b.ny
                    if a.nz == b.nz + 1 && a.nx == b.nx - 1
                        J_y[i, j] += p * (-1.0im * sqrt(Float64((b.nz + 1) * b.nx)))
                    elseif a.nz == b.nz - 1 && a.nx == b.nx + 1
                        J_y[i, j] += p * (1.0im * sqrt(Float64(b.nz * (b.nx + 1))))
                    end
                end
                if a.nz == b.nz
                    if a.nx == b.nx + 1 && a.ny == b.ny - 1
                        J_z[i, j] += p * (-1.0im * sqrt(Float64((b.nx + 1) * b.ny)))
                    elseif a.nx == b.nx - 1 && a.ny == b.ny + 1
                        J_z[i, j] += p * (1.0im * sqrt(Float64(b.nx * (b.ny + 1))))
                    end
                end
            end
        end
    end
    return J_x, J_y, J_z
end

function _build_boson_helmholtz_parity(grid::CartesianOctantGrid, m_mev::Float64,
                                       px::Bool, py::Bool, pz::Bool; N_B::Int=14)
    sx = px ? (0:2:N_B) : (1:2:N_B)
    sy = py ? (0:2:N_B) : (1:2:N_B)
    sz = pz ? (0:2:N_B) : (1:2:N_B)
    states = Tuple{Int, Int, Int}[]
    for nx in sx, ny in sy, nz in sz
        nx + ny + nz <= N_B + 2 && push!(states, (nx, ny, nz))
    end
    M_B = length(states); ng = length(grid.w_3d); N_pos = grid.N_pos
    U_B = Matrix{Float64}(undef, ng, M_B)
    @inbounds for (k, (nx, ny, nz)) in enumerate(states)
        idx = 0
        for ix in 1:N_pos, iy in 1:N_pos, iz in 1:N_pos
            idx += 1
            U_B[idx, k] = grid.P_1d[ix, nx + 1] * grid.P_1d[iy, ny + 1] * grid.P_1d[iz, nz + 1]
        end
    end
    S_B = Symmetric(0.5 .* (U_B' * (grid.w_3d .* U_B) .+ (U_B' * (grid.w_3d .* U_B))'))
    inv_b2 = 1.0 / (grid.b * grid.b)
    @inline function k1d(n1::Int, n2::Int)
        n1 == n2 && return inv_b2 * (n1 + 0.5)
        abs(n1 - n2) == 2 && return -0.5 * inv_b2 * sqrt(Float64(max(n1, n2) * (max(n1, n2) - 1)))
        return 0.0
    end
    K_B = zeros(Float64, M_B, M_B)
    @inbounds for i in 1:M_B, j in i:M_B
        nx1, ny1, nz1 = states[i]; nx2, ny2, nz2 = states[j]
        val = 0.0
        (ny1 == ny2 && nz1 == nz2) && (val += k1d(nx1, nx2))
        (nx1 == nx2 && nz1 == nz2) && (val += k1d(ny1, ny2))
        (nx1 == nx2 && ny1 == ny2) && (val += k1d(nz1, nz2))
        K_B[i, j] = val; K_B[j, i] = val
    end
    m2 = (m_mev / HBC)^2
    return U_B * (Symmetric(K_B .+ m2 .* Matrix(S_B)) \ (U_B' .* grid.w_3d'))
end

@inline function _code_spatial_parity(c::Int, pi_val::Int, is_upper::Bool)
    pz_base = is_upper ? pi_val : -pi_val
    if c == 1;     return (1,  1,  pz_base)
    elseif c == 2; return (-1, -1,  pz_base)
    elseif c == 3; return (1, -1, -pz_base)
    else;          return (-1, 1, -pz_base)
    end
end

function _prepare_current_ops(blk::DiracD2hBlock, Vpos::Matrix{ComplexF64}, ng::Int)
    nu, nl = blk.nu, blk.nl
    n_pos = size(Vpos, 2)
    cu = Vpos[1:nu, :]; cl = Vpos[(nu + 1):(nu + nl), :]
    Uc = ntuple(c -> isempty(blk.up_idx_by_code[c]) ? zeros(ComplexF64, ng, n_pos) : blk.U_grids[c] * cu[blk.up_idx_by_code[c], :], 4)
    Lc = ntuple(c -> isempty(blk.lo_idx_by_code[c]) ? zeros(ComplexF64, ng, n_pos) : blk.L_grids[c] * cl[blk.lo_idx_by_code[c], :], 4)
    U_by_sp = ntuple(4) do c
        if c <= 2
            up = hcat(Uc[c], zeros(ComplexF64, ng, n_pos))
            dn = hcat(zeros(ComplexF64, ng, n_pos), -conj.(Uc[c]))
        else
            up = hcat(zeros(ComplexF64, ng, n_pos), conj.(Uc[c]))
            dn = hcat(Uc[c], zeros(ComplexF64, ng, n_pos))
        end
        (up, dn, _code_spatial_parity(c, blk.pi_val, true))
    end
    L_by_sp = ntuple(4) do c
        if c <= 2
            up = hcat(Lc[c], zeros(ComplexF64, ng, n_pos))
            dn = hcat(zeros(ComplexF64, ng, n_pos), -conj.(Lc[c]))
        else
            up = hcat(zeros(ComplexF64, ng, n_pos), conj.(Lc[c]))
            dn = hcat(Lc[c], zeros(ComplexF64, ng, n_pos))
        end
        (up, dn, _code_spatial_parity(c, blk.pi_val, false))
    end
    return U_by_sp, L_by_sp
end

function _eval_current_3d(U_by_sp, L_by_sp, dRho::Matrix{ComplexF64}, target_P::NTuple{3, NTuple{3, Int}})
    ng, n2 = size(U_by_sp[1][1])
    jx = zeros(Float64, ng); jy = zeros(Float64, ng); jz = zeros(Float64, ng)
    for (u_up, u_dn, pu) in U_by_sp
        ud_up = u_up * dRho; ud_dn = u_dn * dRho
        for (l_up, l_dn, pl) in L_by_sp
            p_prod = (pu[1] * pl[1], pu[2] * pl[2], pu[3] * pl[3])
            ld_up = l_up * dRho; ld_dn = l_dn * dRho
            if p_prod == target_P[1]
                @inbounds for col in 1:n2, r in 1:ng
                    jx[r] += real(conj(u_up[r, col]) * ld_dn[r, col] + conj(u_dn[r, col]) * ld_up[r, col] +
                                  conj(l_up[r, col]) * ud_dn[r, col] + conj(l_dn[r, col]) * ud_up[r, col])
                end
            end
            if p_prod == target_P[2]
                @inbounds for col in 1:n2, r in 1:ng
                    jy[r] += real(-1.0im * conj(u_up[r, col]) * ld_dn[r, col] + 1.0im * conj(u_dn[r, col]) * ld_up[r, col] -
                                   1.0im * conj(l_up[r, col]) * ud_dn[r, col] + 1.0im * conj(l_dn[r, col]) * ud_up[r, col])
                end
            end
            if p_prod == target_P[3]
                @inbounds for col in 1:n2, r in 1:ng
                    jz[r] += real(conj(u_up[r, col]) * ld_up[r, col] - conj(u_dn[r, col]) * ld_dn[r, col] +
                                  conj(l_up[r, col]) * ud_up[r, col] - conj(l_dn[r, col]) * ud_dn[r, col])
                end
            end
        end
    end
    return jx, jy, jz
end

function _build_alpha_V_mat(U_by_sp, L_by_sp, Vx::Vector{Float64}, Vy::Vector{Float64}, Vz::Vector{Float64},
                            w_3d::Vector{Float64}, target_P::NTuple{3, NTuple{3, Int}})
    n2 = size(U_by_sp[1][1], 2)
    M = zeros(ComplexF64, n2, n2)
    wVx = w_3d .* Vx; wVy = w_3d .* Vy; wVz = w_3d .* Vz
    has_x = norm(wVx) > 0; has_y = norm(wVy) > 0; has_z = norm(wVz) > 0
    for (u_up, u_dn, pu) in U_by_sp, (l_up, l_dn, pl) in L_by_sp
        p_prod = (pu[1] * pl[1], pu[2] * pl[2], pu[3] * pl[3])
        if has_x && p_prod == target_P[1]
            M .+= u_up' * (wVx .* l_dn) .+ u_dn' * (wVx .* l_up) .+ l_up' * (wVx .* u_dn) .+ l_dn' * (wVx .* u_up)
        end
        if has_y && p_prod == target_P[2]
            M .+= u_up' * ((-1.0im .* wVy) .* l_dn) .+ u_dn' * ((1.0im .* wVy) .* l_up) .+
                  l_up' * ((-1.0im .* wVy) .* u_dn) .+ l_dn' * ((1.0im .* wVy) .* u_up)
        end
        if has_z && p_prod == target_P[3]
            M .+= u_up' * (wVz .* l_up) .- u_dn' * (wVz .* l_dn) .+ l_up' * (wVz .* u_up) .- l_dn' * (wVz .* u_dn)
        end
    end
    return 0.5 .* (M .+ M')
end

function compute_triaxial_ib_and_tv_moi(sol; omega::Float64=0.002,
                                        use_time_odd_omega::Bool=true,
                                        use_gpu::Bool=false,
                                        cuda_mod=nothing)
    is_ddpc1 = hasproperty(sol, :functional) && sol.functional == :DDPC1
    use_time_odd_omega_eff = is_ddpc1 ? false : use_time_odd_omega
    blocks = sol.blocks
    grid = sol.grid
    ng = length(grid.w_3d)
    j_ops = [_build_block_j_ops(blk) for blk in blocks]
    cmod = use_gpu ? _resolve_cuda(cuda_mod) : nothing

    alg_err = 0.0
    for (Jx, Jy, Jz) in j_ops
        alg_err = max(alg_err,
                      norm((Jx * Jy - Jy * Jx) - 1.0im * Jz) / max(1.0, norm(Jz)),
                      norm((Jy * Jz - Jz * Jy) - 1.0im * Jx) / max(1.0, norm(Jx)),
                      norm((Jz * Jx - Jx * Jz) - 1.0im * Jy) / max(1.0, norm(Jy)))
    end
    @assert alg_err < 1e-11 "Dirac J algebra mismatch: $alg_err"

    G_odd = if use_time_odd_omega_eff
        (
            _build_boson_helmholtz_parity(grid, NL3.mome, false, true, true; N_B=14),
            _build_boson_helmholtz_parity(grid, NL3.mome, true, false, true; N_B=14),
            _build_boson_helmholtz_parity(grid, NL3.mome, true, true, false; N_B=14),
        )
    else
        nothing
    end

    target_parities = (
        ((-1, -1, -1), (1, 1, -1), (1, -1, 1)),
        ((1, 1, -1), (-1, -1, -1), (-1, 1, 1)),
        ((1, -1, 1), (-1, 1, 1), (-1, -1, -1)),
    )

    function prep_species(sp)
        n_blk = length(blocks)
        Js_blk = Vector{NTuple{3, Matrix{ComplexF64}}}(undef, n_blk)
        cur_blk = Vector{Any}(undef, n_blk)
        ib_vec = [0.0, 0.0, 0.0]
        bcs = sp.bcs
        h0_blk = Vector{Matrix{ComplexF64}}(undef, n_blk)
        D0_blk = Vector{Matrix{ComplexF64}}(undef, n_blk)
        rho0_blk = Vector{Matrix{ComplexF64}}(undef, n_blk)
        u_blk_v = Vector{Vector{Float64}}(undef, n_blk)
        v_blk_v = Vector{Vector{Float64}}(undef, n_blk)
        W_blk_v = Vector{Matrix{Float64}}(undef, n_blk)

        for (ib, blk) in enumerate(blocks)
            d = blk.nu + blk.nl
            Vpos = sp.V_pos_list[ib]
            er = sp.blk_ranges[ib]
            n_pos = length(er)
            U2 = zeros(ComplexF64, 2d, 2n_pos)
            U2[1:d, 1:n_pos] .= Vpos
            U2[(d + 1):(2d), (n_pos + 1):(2n_pos)] .= conj.(Vpos)
            Jx_b, Jy_b, Jz_b = j_ops[ib]
            Js = (U2' * Jx_b * U2, U2' * Jy_b * U2, U2' * Jz_b * U2)
            Js_blk[ib] = Js
            cur_blk[ib] = use_time_odd_omega_eff ? _prepare_current_ops(blk, Vpos, ng) : nothing

            e_b = bcs.e_eff[er] .- bcs.lambda
            d_b = bcs.deltas[er]
            u_b = sqrt.(max.(0.0, 1.0 .- bcs.occs[er]))
            v_b = sqrt.(max.(0.0, bcs.occs[er]))
            u_blk_v[ib] = u_b; v_blk_v[ib] = v_b
            W_blk_v[ib] = sp.W_mat[:, er]

            Eqp = hypot.(e_b, d_b)
            E2 = vcat(Eqp, Eqp)
            U_bog = zeros(ComplexF64, 2n_pos, 2n_pos)
            V_bog = zeros(ComplexF64, 2n_pos, 2n_pos)
            D0 = zeros(ComplexF64, 2n_pos, 2n_pos)
            rho0 = zeros(ComplexF64, 2n_pos, 2n_pos)
            for k in 1:n_pos
                is_blk_k = (bcs.block_idx !== nothing && er[k] == bcs.block_idx)
                dk = is_blk_k ? 0.0 : d_b[k]
                U_bog[k, k] = u_b[k]; U_bog[n_pos + k, n_pos + k] = u_b[k]
                V_bog[k, n_pos + k] = v_b[k]; V_bog[n_pos + k, k] = -v_b[k]
                D0[k, n_pos + k] = -dk; D0[n_pos + k, k] = dk
                rho0[k, k] = bcs.occs[er[k]]; rho0[n_pos + k, n_pos + k] = bcs.occs[er[k]]
            end
            h0_blk[ib] = Matrix{ComplexF64}(Diagonal(vcat(e_b, e_b)))
            D0_blk[ib] = D0
            rho0_blk[ib] = rho0

            for ax in 1:3
                J20 = U_bog' * Js[ax] * conj.(V_bog) .- transpose(V_bog) * transpose(Js[ax]) * conj.(U_bog)
                s = 0.0
                @inbounds for j in 2:(2n_pos), i in 1:(j - 1)
                    if bcs.block_idx !== nothing
                        i_loc = i > n_pos ? i - n_pos : i
                        j_loc = j > n_pos ? j - n_pos : j
                        (er[i_loc] == bcs.block_idx && er[j_loc] == bcs.block_idx) && continue
                    end
                    s += 2.0 * abs2(J20[i, j]) / (E2[i] + E2[j])
                end
                ib_vec[ax] += s
            end
        end
        return (Js=Js_blk, cur=cur_blk, ib=ib_vec, h0=h0_blk, D0=D0_blk, rho0=rho0_blk,
                u=u_blk_v, v=v_blk_v, W=W_blk_v, bcs=bcs)
    end

    ps = prep_species(sol.sp_p)
    ns = prep_species(sol.sp_n)

    tv_p = [0.0, 0.0, 0.0]
    tv_n = [0.0, 0.0, 0.0]
    gome2_hbc = (NL3.gome^2) * HBC

    for ax in 1:3
        tpar = target_parities[ax]
        Vx = zeros(Float64, ng); Vy = zeros(Float64, ng); Vz = zeros(Float64, ng)
        n_sc = use_time_odd_omega_eff ? 6 : 2

        rho_p_w = [copy(ps.rho0[ib]) for ib in 1:length(blocks)]
        rho_n_w = [copy(ns.rho0[ib]) for ib in 1:length(blocks)]
        Dp_cur = [copy(ps.D0[ib]) for ib in 1:length(blocks)]
        Dn_cur = [copy(ns.D0[ib]) for ib in 1:length(blocks)]

        for sc_it in 1:n_sc
            jx_tot = zeros(Float64, ng); jy_tot = zeros(Float64, ng); jz_tot = zeros(Float64, ng)

            function step_species!(sp_dat, rho_w_list, D_cur_list, V_x, V_y, V_z)
                er_list = sp_dat === ps ? sol.sp_p.blk_ranges : sol.sp_n.blk_ranges
                for (ib, blk) in enumerate(blocks)
                    n_pos = length(er_list[ib])
                    hc = sp_dat.h0[ib] .- omega .* sp_dat.Js[ib][ax]
                    if use_time_odd_omega_eff && sc_it > 1
                        U_sp, L_sp = sp_dat.cur[ib]
                        hc .-= _build_alpha_V_mat(U_sp, L_sp, V_x, V_y, V_z, grid.w_3d, tpar)
                    end
                    D_c = D_cur_list[ib]
                    H_n = [hc D_c; D_c' -conj.(hc)]
                    H_n = 0.5 .* (H_n .+ H_n')
                    if cmod !== nothing
                        _, vecs_d = cmod.CUSOLVER.heevd!('V', 'U', cmod.CuMatrix{ComplexF64}(H_n))
                        W_occ_d = vecs_d[:, 1:(2n_pos)]
                        R_d = W_occ_d * W_occ_d'
                        rho_w = Array(R_d[1:(2n_pos), 1:(2n_pos)])
                        kap_w = Array(R_d[1:(2n_pos), (2n_pos + 1):(4n_pos)])
                    else
                        F = eigen(Hermitian(H_n))
                        W_occ = F.vectors[:, 1:(2n_pos)]
                        R_n = W_occ * W_occ'
                        rho_w = R_n[1:(2n_pos), 1:(2n_pos)]
                        kap_w = R_n[1:(2n_pos), (2n_pos + 1):(4n_pos)]
                    end
                    rho_w_list[ib] = rho_w
                    kap_diag = [real(0.5 * (kap_w[k, n_pos + k] - kap_w[n_pos + k, k])) for k in 1:n_pos]
                    if sp_dat.bcs.block_idx !== nothing
                        for k in 1:n_pos
                            er_list[ib][k] == sp_dat.bcs.block_idx && (kap_diag[k] = 0.0)
                        end
                    end
                    dk_self = sp_dat.W[ib]' * (G_TMR .* (sp_dat.W[ib] * (kap_diag .- sp_dat.u[ib] .* sp_dat.v[ib])))
                    D_new = copy(sp_dat.D0[ib])
                    for k in 1:n_pos
                        if sp_dat.bcs.block_idx === nothing || er_list[ib][k] != sp_dat.bcs.block_idx
                            D_new[k, n_pos + k] -= dk_self[k]
                            D_new[n_pos + k, k] += dk_self[k]
                        end
                    end
                    D_cur_list[ib] = 0.7 .* D_new .+ 0.3 .* D_c
                    if use_time_odd_omega_eff
                        U_sp, L_sp = sp_dat.cur[ib]
                        dRho = rho_w .- sp_dat.rho0[ib]
                        jx_b, jy_b, jz_b = _eval_current_3d(U_sp, L_sp, dRho, tpar)
                        @. jx_tot += jx_b; @. jy_tot += jy_b; @. jz_tot += jz_b
                    end
                end
            end

            step_species!(ps, rho_p_w, Dp_cur, Vx, Vy, Vz)
            step_species!(ns, rho_n_w, Dn_cur, Vx, Vy, Vz)

            if use_time_odd_omega_eff
                Vx_new = ax == 1 ? zeros(Float64, ng) : gome2_hbc .* ((ax == 2 ? G_odd[3] : G_odd[2]) * jx_tot)
                Vy_new = ax == 2 ? zeros(Float64, ng) : gome2_hbc .* ((ax == 1 ? G_odd[3] : G_odd[1]) * jy_tot)
                Vz_new = ax == 3 ? zeros(Float64, ng) : gome2_hbc .* ((ax == 1 ? G_odd[2] : G_odd[1]) * jz_tot)
                vdiff = max(norm(Vx_new .- Vx, Inf), norm(Vy_new .- Vy, Inf), norm(Vz_new .- Vz, Inf))
                @. Vx = 0.65 * Vx_new + 0.35 * Vx
                @. Vy = 0.65 * Vy_new + 0.35 * Vy
                @. Vz = 0.65 * Vz_new + 0.35 * Vz
                sc_it >= 2 && vdiff < 1e-6 && break
            end
        end

        for ib in 1:length(blocks)
            tv_p[ax] += real(tr(ps.Js[ib][ax] * rho_p_w[ib])) / omega
            tv_n[ax] += real(tr(ns.Js[ib][ax] * rho_n_w[ib])) / omega
        end
    end

    J_ib = (Jx=ps.ib[1] + ns.ib[1], Jy=ps.ib[2] + ns.ib[2], Jz=ps.ib[3] + ns.ib[3])
    J_tv = (Jx=tv_p[1] + tv_n[1], Jy=tv_p[2] + tv_n[2], Jz=tv_p[3] + tv_n[3])
    return (J_ib=J_ib, J_tv=J_tv,
            J_ib_p=(Jx=ps.ib[1], Jy=ps.ib[2], Jz=ps.ib[3]),
            J_ib_n=(Jx=ns.ib[1], Jy=ns.ib[2], Jz=ns.ib[3]),
            J_tv_p=(Jx=tv_p[1], Jy=tv_p[2], Jz=tv_p[3]),
            J_tv_n=(Jx=tv_n[1], Jy=tv_n[2], Jz=tv_n[3]),
            alg_err=alg_err, omega=omega)
end

"""
    solve_cranked_triaxial_3d_nl3_tmr(sol; omega_vec=(0.0, 0.0, 0.05),
                                      use_time_odd_omega=true, max_iter=15, tol=1e-6)

Full 3D Cartesian Time-Odd Cranked RHB SCF loop around a converged 3D triaxial
NL3+TMR solution `sol`. Supports arbitrary 3D cranking vectors `omega_vec = (ω_x, ω_y, ω_z)`,
evaluates self-consistent 3D spatial vector currents `j(r)` and spin densities `S(r)`,
solves the parity-adapted 3D Helmholtz equations for the spatial vector ω-meson field
`V_odd(r)`, and iterates the coupled 3D Dirac-HFB + pairing equations to convergence.
"""
function solve_cranked_triaxial_3d_nl3_tmr(
    sol;
    omega_vec::NTuple{3,Float64}=(0.0, 0.0, 0.05),
    use_time_odd_omega::Bool=true,
    max_iter::Int=15,
    tol::Float64=1e-6,
)
    is_ddpc1 = hasproperty(sol, :functional) && sol.functional == :DDPC1
    use_time_odd_omega_eff = is_ddpc1 ? false : use_time_odd_omega
    blocks = sol.blocks
    grid = sol.grid
    ng = length(grid.w_3d)
    j_ops = [_build_block_j_ops(blk) for blk in blocks]

    nb_odd = min(14, max(4, grid.N_pos - 2))
    G_odd = if use_time_odd_omega_eff
        (
            _build_boson_helmholtz_parity(grid, NL3.mome, false, true, true; N_B=nb_odd),
            _build_boson_helmholtz_parity(grid, NL3.mome, true, false, true; N_B=nb_odd),
            _build_boson_helmholtz_parity(grid, NL3.mome, true, true, false; N_B=nb_odd),
        )
    else
        nothing
    end

    tpar = ((-1, -1, -1), (1, 1, -1), (1, -1, 1))

    function prep_species(sp)
        n_blk = length(blocks)
        Js_blk = Vector{NTuple{3, Matrix{ComplexF64}}}(undef, n_blk)
        cur_blk = Vector{Any}(undef, n_blk)
        bcs = sp.bcs
        h0_blk = Vector{Matrix{ComplexF64}}(undef, n_blk)
        D0_blk = Vector{Matrix{ComplexF64}}(undef, n_blk)
        rho0_blk = Vector{Matrix{ComplexF64}}(undef, n_blk)
        u_blk_v = Vector{Vector{Float64}}(undef, n_blk)
        v_blk_v = Vector{Vector{Float64}}(undef, n_blk)
        W_blk_v = Vector{Matrix{Float64}}(undef, n_blk)

        for (ib, blk) in enumerate(blocks)
            d = blk.nu + blk.nl
            Vpos = sp.V_pos_list[ib]
            er = sp.blk_ranges[ib]
            n_pos = length(er)
            U2 = zeros(ComplexF64, 2d, 2n_pos)
            U2[1:d, 1:n_pos] .= Vpos
            U2[(d + 1):(2d), (n_pos + 1):(2n_pos)] .= conj.(Vpos)
            Jx_b, Jy_b, Jz_b = j_ops[ib]
            Js_blk[ib] = (U2' * Jx_b * U2, U2' * Jy_b * U2, U2' * Jz_b * U2)
            cur_blk[ib] = _prepare_current_ops(blk, Vpos, ng)

            e_b = bcs.e_eff[er] .- bcs.lambda
            d_b = bcs.deltas[er]
            u_b = sqrt.(max.(0.0, 1.0 .- bcs.occs[er]))
            v_b = sqrt.(max.(0.0, bcs.occs[er]))
            u_blk_v[ib] = u_b; v_blk_v[ib] = v_b
            W_blk_v[ib] = sp.W_mat[:, er]

            D0 = zeros(ComplexF64, 2n_pos, 2n_pos)
            rho0 = zeros(ComplexF64, 2n_pos, 2n_pos)
            for k in 1:n_pos
                is_blk_k = (bcs.block_idx !== nothing && er[k] == bcs.block_idx)
                dk = is_blk_k ? 0.0 : d_b[k]
                D0[k, n_pos + k] = -dk; D0[n_pos + k, k] = dk
                rho0[k, k] = bcs.occs[er[k]]; rho0[n_pos + k, n_pos + k] = bcs.occs[er[k]]
            end
            h0_blk[ib] = Matrix{ComplexF64}(Diagonal(vcat(e_b, e_b)))
            D0_blk[ib] = D0
            rho0_blk[ib] = rho0
        end
        return (Js=Js_blk, cur=cur_blk, h0=h0_blk, D0=D0_blk, rho0=rho0_blk,
                u=u_blk_v, v=v_blk_v, W=W_blk_v, bcs=bcs, er=sp.blk_ranges)
    end

    ps = prep_species(sol.sp_p)
    ns = prep_species(sol.sp_n)

    n_blk = length(blocks)
    Dp_cur = [copy(ps.D0[ib]) for ib in 1:n_blk]
    Dn_cur = [copy(ns.D0[ib]) for ib in 1:n_blk]
    rho_p_w = [copy(ps.rho0[ib]) for ib in 1:n_blk]
    rho_n_w = [copy(ns.rho0[ib]) for ib in 1:n_blk]

    Vx = zeros(Float64, ng); Vy = zeros(Float64, ng); Vz = zeros(Float64, ng)
    jx_tot = zeros(Float64, ng); jy_tot = zeros(Float64, ng); jz_tot = zeros(Float64, ng)
    sx_tot = zeros(Float64, ng); sy_tot = zeros(Float64, ng); sz_tot = zeros(Float64, ng)
    gome2_hbc = (NL3.gome^2) * HBC
    ox, oy, oz = omega_vec

    converged = false
    iters = 0
    vdiff = 0.0

    for sc_it in 1:max_iter
        iters = sc_it
        fill!(jx_tot, 0.0); fill!(jy_tot, 0.0); fill!(jz_tot, 0.0)
        fill!(sx_tot, 0.0); fill!(sy_tot, 0.0); fill!(sz_tot, 0.0)

        for (sp_dat, rho_w_list, D_cur_list) in ((ps, rho_p_w, Dp_cur), (ns, rho_n_w, Dn_cur))
            er_list = sp_dat.er
            for ib in 1:n_blk
                n_pos = length(er_list[ib])
                Jx_b, Jy_b, Jz_b = sp_dat.Js[ib]
                J_comb = ox .* Jx_b .+ oy .* Jy_b .+ oz .* Jz_b
                D_c = D_cur_list[ib]
                h0_c = copy(sp_dat.h0[ib])
                if use_time_odd_omega_eff && (norm(Vx) + norm(Vy) + norm(Vz) > 0.0)
                    U_sp, L_sp = sp_dat.cur[ib]
                    AV = _build_alpha_V_mat(U_sp, L_sp, Vx, Vy, Vz, grid.w_3d, tpar)
                    h_eff = h0_c .- J_comb .- AV
                else
                    h_eff = h0_c .- J_comb
                end
                H_n = zeros(ComplexF64, 4n_pos, 4n_pos)
                H_n[1:(2n_pos), 1:(2n_pos)] .= h_eff
                H_n[(2n_pos + 1):(4n_pos), (2n_pos + 1):(4n_pos)] .= -transpose(h_eff)
                H_n[1:(2n_pos), (2n_pos + 1):(4n_pos)] .= D_c
                H_n[(2n_pos + 1):(4n_pos), 1:(2n_pos)] .= D_c'
                H_n = 0.5 .* (H_n .+ H_n')

                F = eigen(Hermitian(H_n))
                W_occ = F.vectors[:, 1:(2n_pos)]
                R_n = W_occ * W_occ'
                rho_w = R_n[1:(2n_pos), 1:(2n_pos)]
                kap_w = R_n[1:(2n_pos), (2n_pos + 1):(4n_pos)]
                rho_w_list[ib] = rho_w

                kap_diag = [real(0.5 * (kap_w[k, n_pos + k] - kap_w[n_pos + k, k])) for k in 1:n_pos]
                if sp_dat.bcs.block_idx !== nothing
                    for k in 1:n_pos
                        er_list[ib][k] == sp_dat.bcs.block_idx && (kap_diag[k] = 0.0)
                    end
                end
                dk_self = sp_dat.W[ib]' * (G_TMR .* (sp_dat.W[ib] * (kap_diag .- sp_dat.u[ib] .* sp_dat.v[ib])))
                D_new = copy(sp_dat.D0[ib])
                for k in 1:n_pos
                    if sp_dat.bcs.block_idx === nothing || er_list[ib][k] != sp_dat.bcs.block_idx
                        D_new[k, n_pos + k] -= dk_self[k]
                        D_new[n_pos + k, k] += dk_self[k]
                    end
                end
                D_cur_list[ib] = 0.7 .* D_new .+ 0.3 .* D_c

                U_sp, L_sp = sp_dat.cur[ib]
                dRho = rho_w .- sp_dat.rho0[ib]
                jx_b, jy_b, jz_b = _eval_current_3d(U_sp, L_sp, dRho, tpar)
                @. jx_tot += jx_b; @. jy_tot += jy_b; @. jz_tot += jz_b

                # Upper-component spin density S(r) = Σ <ψ| Σ |ψ>
                for (u_up, u_dn, _) in U_sp
                    s_x = 2.0 .* real.(sum(conj.(u_up) .* (u_dn * dRho); dims=2))
                    s_y = 2.0 .* imag.(sum(conj.(u_up) .* (u_dn * dRho); dims=2))
                    s_z = real.(sum(conj.(u_up) .* (u_up * dRho) .- conj.(u_dn) .* (u_dn * dRho); dims=2))
                    sx_tot .+= vec(s_x); sy_tot .+= vec(s_y); sz_tot .+= vec(s_z)
                end
            end
        end

        if use_time_odd_omega_eff
            Vx_new = gome2_hbc .* (G_odd[2] * jx_tot)
            Vy_new = gome2_hbc .* (G_odd[1] * jy_tot)
            Vz_new = gome2_hbc .* (G_odd[1] * jz_tot)
            vdiff = max(norm(Vx_new .- Vx, Inf), norm(Vy_new .- Vy, Inf), norm(Vz_new .- Vz, Inf))
            @. Vx = 0.65 * Vx_new + 0.35 * Vx
            @. Vy = 0.65 * Vy_new + 0.35 * Vy
            @. Vz = 0.65 * Vz_new + 0.35 * Vz
            if sc_it >= 2 && vdiff < tol
                converged = true
                break
            end
        else
            converged = true
            break
        end
    end

    Jx_exp = 0.0; Jy_exp = 0.0; Jz_exp = 0.0
    for ib in 1:n_blk
        Jx_exp += real(tr(ps.Js[ib][1] * rho_p_w[ib]) + tr(ns.Js[ib][1] * rho_n_w[ib]))
        Jy_exp += real(tr(ps.Js[ib][2] * rho_p_w[ib]) + tr(ns.Js[ib][2] * rho_n_w[ib]))
        Jz_exp += real(tr(ps.Js[ib][3] * rho_p_w[ib]) + tr(ns.Js[ib][3] * rho_n_w[ib]))
    end
    E_odd = 0.5 * sum(grid.w_3d .* (Vx .* jx_tot .+ Vy .* jy_tot .+ Vz .* jz_tot))
    E_rot = 0.5 * (ox * Jx_exp + oy * Jy_exp + oz * Jz_exp)
    E_crank = sol.E_tot + E_rot + E_odd
    E_routhian = E_crank - (ox * Jx_exp + oy * Jy_exp + oz * Jz_exp)

    return (
        converged = converged,
        iters = iters,
        residual = vdiff,
        omega_vec = omega_vec,
        J_exp = (Jx = Jx_exp, Jy = Jy_exp, Jz = Jz_exp),
        j_current = (jx = jx_tot, jy = jy_tot, jz = jz_tot),
        spin_density = (sx = sx_tot, sy = sy_tot, sz = sz_tot),
        V_odd = (Vx = Vx, Vy = Vy, Vz = Vz),
        E_crank = E_crank,
        E_routhian = E_routhian,
    )
end

end # module TriaxialNL3RHB
