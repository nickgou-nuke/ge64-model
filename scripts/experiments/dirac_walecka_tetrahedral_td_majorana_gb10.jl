#!/usr/bin/env julia
#=
3D Self-Consistent Relativistic Dirac-Walecka NL3+TMR Tetrahedral (T_d, beta_32 ~ x y z)
Solver & Live 64Ge 3D AMP Majorana Stellar Constellation Classifier on NVIDIA GB10.

Part 1 — Real-Space 3D Dirac-NL3 Tetrahedral T_d Solver:
  - Extends D_{2h} octant blocks (dirac_walecka_triaxial_3d_nl3_tmr_gb10.jl) to couple
    opposite-parity r_z = +1 Kramers blocks (Pi = +1 <-> Pi = -1) via the exact
    (-1,-1,-1) tetrahedral scalar, vector, Coulomb, and constrained Q_32 = sqrt(105/(4pi)) x y z
    fields (preserving D_2 = {Rx, Ry, Rz} and r_z = +1 strictly).
  - Constructs the exact odd-parity (-1,-1,-1) 3D Cartesian Boson Helmholtz meson/Coulomb
    Green's operators (U_B_odd, sigma/omega/rho/Coulomb) and expands nonlinear sigma^3, sigma^4
    exactly into octant-even and (xyz)-odd channels.
  - Verifies exact T_d^D 4-fold spinor degeneracies (2-fold within r_z = +1 x 2 Kramers) and
    vanishing quadrupole moments (<Q_20>, <Q_22> ~ 0) across Dudek's tetrahedral magic numbers:
      16O (Z=N=8), 64Ge (Z=N=32), and 80Zr (Z=N=40) for beta_32 in {0.00, 0.08, 0.14, 0.20}.

Part 2 — Spin-Space Majorana Stellar Classifier on Live Projected 64Ge 3D AMP Eigenstates:
  - Builds the converged triaxial 64Ge Slater vacuum in Ge64_Ca40core_chiEFT_2n3n.snt,
    projects onto J^pi = 0^+, 2^+, 4^+, whitens g_K -> f_K = N_J^(1/2) g_K, and runs
    MajoranaQGTDiagnostics (majorana_stars + constellation_multipoles) + T_d 3^- octahedron check.
=#

using CUDA
using LinearAlgebra
using Printf
using Serialization

CUDA.allowscalar(false)

module Tri3DEngine
    include(joinpath(@__DIR__, "dirac_walecka_triaxial_3d_nl3_tmr_gb10.jl"))
end

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))
include(joinpath(@__DIR__, "MajoranaQGTDiagnostics.jl"))
using .MajoranaQGTDiagnostics

const REPORT_PATH = joinpath(@__DIR__, "runs", "dirac_walecka_tetrahedral_td_majorana_report.txt")

# ---------------------------------------------------------------------------
# Part 1: Odd-Parity (-1, -1, -1) 3D Boson Helmholtz + T_d Dirac Solver
# ---------------------------------------------------------------------------

struct OddBosonHelmholtz3D
    U_B_odd::Matrix{Float64}
    inv_sig::Matrix{Float64}
    inv_ome::Matrix{Float64}
    inv_rho::Matrix{Float64}
    G_coul::Matrix{Float64}
end

function build_odd_boson_helmholtz_3d(grid::Tri3DEngine.CartesianOctantGrid; N_B_odd::Int=13)
    @assert isodd(N_B_odd)
    PB_1d = grid.P_1d
    states = Tuple{Int,Int,Int}[]
    for nx in 1:2:N_B_odd, ny in 1:2:(N_B_odd - nx), nz in 1:2:(N_B_odd - nx - ny)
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

    # Verify exact orthonormality on positive octant with 8 * w_x w_y w_z
    S_B = Symmetric(0.5 .* (U_B' * (grid.w_3d .* U_B) .+ (U_B' * (grid.w_3d .* U_B))'))
    s_err = norm(Matrix(S_B) - I)
    @assert s_err < 1e-8 "3D odd-parity Boson basis orthonormality error = $s_err"

    inv_b2 = 1.0 / (grid.b * grid.b)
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

    HBC = Tri3DEngine.HBC
    NL3 = Tri3DEngine.NL3
    UW = U_B' .* grid.w_3d'
    function make_green(m_mev::Float64)
        m2 = (m_mev / HBC)^2
        M_op = Symmetric(Matrix(K_sym) .+ m2 .* Matrix(S_B))
        return U_B * (M_op \ UW)
    end

    # Direct 8-octant-image odd-parity Coulomb Green's matrix: sign(sx*sy*sz) / |r - (sx*x', sy*y', sz*z')|
    dx = [i == 1 ? (grid.q_pos[2] - grid.q_pos[1]) :
          (i == N_pos ? (grid.q_pos[N_pos] - grid.q_pos[N_pos - 1]) :
           0.5 * (grid.q_pos[i + 1] - grid.q_pos[i - 1])) for i in 1:N_pos]
    G_coul = zeros(Float64, ng, ng)
    E2_COUL = Tri3DEngine.E2_COUL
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
                    acc += (sx * sy * sz) / max(r, 1e-12)
                end
            end
            G_coul[i, j] = wj * acc
        end
    end

    return OddBosonHelmholtz3D(
        U_B,
        make_green(NL3.msig),
        make_green(NL3.mome),
        make_green(NL3.mrho),
        G_coul,
    )
end

function count_td_fourfold_doublets(energies::Vector{Float64}; deg_tol::Float64=1e-7)
    s = sort(energies)
    doublets = 0
    i = 1
    while i < length(s)
        if abs(s[i + 1] - s[i]) < deg_tol
            doublets += 1
            i += 2
        else
            i += 1
        end
    end
    return doublets
end

function solve_tetrahedral_td_3d_nl3_tmr(
    name::String,
    Z::Int,
    N::Int;
    N_sh::Int=5,
    N_B::Int=14,
    N_B_odd::Int=13,
    N_1d::Int=16,
    beta32_target::Float64=0.0,
    C3::Float64=0.002,
    max_iter::Int=120,
    tol::Float64=1e-5,
)
    A = Z + N
    HBC = Tri3DEngine.HBC
    NL3 = Tri3DEngine.NL3

    grid = Tri3DEngine.build_cartesian_octant_grid(A; N_1d=N_1d, N_max=max(N_sh + 4, N_B, N_B_odd))
    bos_e = Tri3DEngine.build_boson_helmholtz_3d(grid; N_B=N_B, b_B=grid.b)
    bos_o = build_odd_boson_helmholtz_3d(grid; N_B_odd=N_B_odd)
    blocks, nmodes, _ = Tri3DEngine.build_dirac_d2h_blocks(grid, N_sh)
    blk1, blk2 = blocks[1], blocks[2]

    ng = length(grid.w_3d)
    Q20_op = @. 2.0 * (grid.z_3d^2) - (grid.x_3d^2) - (grid.y_3d^2)
    Q22_op = @. (grid.x_3d^2) - (grid.y_3d^2)
    Q32_op = @. sqrt(105.0 / (4.0 * pi)) * grid.x_3d * grid.y_3d * grid.z_3d
    xyz_hat = @. (grid.x_3d * grid.y_3d * grid.z_3d) / ((grid.x_3d^2 + grid.y_3d^2 + grid.z_3d^2 + 1.0)^1.5)

    R0 = 1.24 * A^(1.0 / 3.0)
    R0_A = 1.2 * A^(1.0 / 3.0)
    q32_target = beta32_target * 3.0 * A * (R0_A^3) / sqrt(4.0 * pi)

    r_sph = @. sqrt(grid.x_3d^2 + grid.y_3d^2 + grid.z_3d^2)
    ws_e = 1.0 ./ (1.0 .+ exp.((r_sph .- R0) ./ 0.65))
    sig_e = (380.0 / (NL3.gsig * HBC)) .* ws_e
    ome_e = (310.0 / (NL3.gome * HBC)) .* ws_e
    rho_e = zeros(Float64, ng)
    VC_e  = (1.15 * Z * Tri3DEngine.E2_COUL / max(R0, 1.0)) .* ws_e

    # Seed odd tetrahedral (-1,-1,-1) symmetry breaking proportionally to beta32_target
    sig_o = (beta32_target == 0.0 ? 0.0 : sign(beta32_target) * 0.25 * (380.0 / (NL3.gsig * HBC))) .* (ws_e .* xyz_hat)
    ome_o = (beta32_target == 0.0 ? 0.0 : sign(beta32_target) * 0.20 * (310.0 / (NL3.gome * HBC))) .* (ws_e .* xyz_hat)
    rho_o = zeros(Float64, ng)
    VC_o  = zeros(Float64, ng)

    nu1, nl1 = blk1.nu, blk1.nl
    nu2, nl2 = blk2.nu, blk2.nl
    tot1 = nu1 + nl1
    tot2 = nu2 + nl2
    tot  = tot1 + tot2

    # Map odd-parity cross blocks inside combined H (blk1 = 1..tot1, blk2 = tot1+1..tot):
    # (Code 1 <-> Code 2) and (Code 3 <-> Code 4) are strictly (-1,-1,-1) x*y*z odd.
    code_pairs = ((1, 2), (2, 1), (3, 4), (4, 3))

    lam32 = 0.0
    e_prev = 0.0; etot = 0.0; iters = 0
    q32_cur = 0.0; q20_cur = 0.0; q22_cur = 0.0
    gap_sp_p = 0.0; doublets_p = 0; doublets_n = 0
    gap_p = 0.0; gap_n = 0.0
    rho_p_e = zeros(Float64, ng); rho_n_e = zeros(Float64, ng)
    rho_s_e = zeros(Float64, ng); rho_s_o = zeros(Float64, ng)
    rho_p_o = zeros(Float64, ng); rho_n_o = zeros(Float64, ng)

    for it in 1:max_iter
        iters = it
        Sr_e = -NL3.gsig * HBC .* sig_e
        Sr_o = -NL3.gsig * HBC .* sig_o
        Ve_ome = NL3.gome * HBC .* ome_e
        Vo_ome = NL3.gome * HBC .* ome_o
        Ve_rho = NL3.grho * HBC .* rho_e
        Vo_rho = NL3.grho * HBC .* rho_o

        Vp_e = Ve_ome .+ Ve_rho .+ VC_e
        Vn_e = Ve_ome .- Ve_rho .+ VC_e .* 0.0
        Vp_o = Vo_ome .+ Vo_rho .+ VC_o .+ (beta32_target == 0.0 ? 0.0 : lam32) .* Q32_op
        Vn_o = Vo_ome .- Vo_rho .+ (beta32_target == 0.0 ? 0.0 : lam32) .* Q32_op

        function solve_td_sp(Ve::Vector{Float64}, Vo::Vector{Float64}, target_num::Int)
            Mp_e = NL3.M .+ Sr_e .+ Ve
            Mm_e = -(NL3.M .+ Sr_e) .+ Ve
            Mp_o = Sr_o .+ Vo
            Mm_o = -Sr_o .+ Vo

            wMpe = grid.w_3d .* Mp_e
            wMme = grid.w_3d .* Mm_e
            wMpo = grid.w_3d .* Mp_o
            wMmo = grid.w_3d .* Mm_o

            H = zeros(ComplexF64, tot, tot)
            # Diagonal parity blocks (+ and -)
            for (blk, off) in ((blk1, 0), (blk2, tot1))
                H_blk = copy(blk.H_kin)
                H_uu = zeros(Float64, blk.nu, blk.nu)
                H_ll = zeros(Float64, blk.nl, blk.nl)
                for c in 1:4
                    ui = blk.up_idx_by_code[c]
                    if !isempty(ui)
                        Ug = blk.U_grids[c]
                        H_uu[ui, ui] .= Ug' * (wMpe .* Ug)
                    end
                    li = blk.lo_idx_by_code[c]
                    if !isempty(li)
                        Lg = blk.L_grids[c]
                        H_ll[li, li] .= Lg' * (wMme .* Lg)
                    end
                end
                H_blk[1:blk.nu, 1:blk.nu] .+= ComplexF64.(0.5 .* (H_uu .+ H_uu'))
                H_blk[(blk.nu + 1):end, (blk.nu + 1):end] .+= ComplexF64.(0.5 .* (H_ll .+ H_ll'))
                H[(off + 1):(off + blk.nu + blk.nl), (off + 1):(off + blk.nu + blk.nl)] .= H_blk
            end

            # Off-diagonal (-1,-1,-1) tetrahedral coupling (blk1 <-> blk2)
            if maximum(abs, Mp_o) > 0.0 || maximum(abs, Mm_o) > 0.0
                H12_uu = zeros(Float64, nu1, nu2)
                H12_ll = zeros(Float64, nl1, nl2)
                for (c1, c2) in code_pairs
                    u1 = blk1.up_idx_by_code[c1]
                    u2 = blk2.up_idx_by_code[c2]
                    if !isempty(u1) && !isempty(u2)
                        H12_uu[u1, u2] .= blk1.U_grids[c1]' * (wMpo .* blk2.U_grids[c2])
                    end
                    l1 = blk1.lo_idx_by_code[c1]
                    l2 = blk2.lo_idx_by_code[c2]
                    if !isempty(l1) && !isempty(l2)
                        H12_ll[l1, l2] .= blk1.L_grids[c1]' * (wMmo .* blk2.L_grids[c2])
                    end
                end
                H[1:nu1, (tot1 + 1):(tot1 + nu2)] .= ComplexF64.(H12_uu)
                H[(tot1 + 1):(tot1 + nu2), 1:nu1] .= ComplexF64.(H12_uu')
                H[(nu1 + 1):tot1, (tot1 + nu2 + 1):tot] .= ComplexF64.(H12_ll)
                H[(tot1 + nu2 + 1):tot, (nu1 + 1):tot1] .= ComplexF64.(H12_ll')
            end

            H = 0.5 .* (H .+ H')
            F = eigen(Hermitian(H))
            pos = findall(>(0.0), F.values)
            n_pos = length(pos)
            all_e = Vector{Float64}(undef, n_pos)
            cu1_mat = zeros(ComplexF64, nu1, n_pos)
            cu2_mat = zeros(ComplexF64, nu2, n_pos)
            cl1_mat = zeros(ComplexF64, nl1, n_pos)
            cl2_mat = zeros(ComplexF64, nl2, n_pos)

            @inbounds for (k, idx) in enumerate(pos)
                all_e[k] = F.values[idx] - NL3.M
                cu1_mat[:, k] .= F.vectors[1:nu1, idx]
                cl1_mat[:, k] .= F.vectors[(nu1 + 1):tot1, idx]
                cu2_mat[:, k] .= F.vectors[(tot1 + 1):(tot1 + nu2), idx]
                cl2_mat[:, k] .= F.vectors[(tot1 + nu2 + 1):tot, idx]
            end

            # Even TMR form factor W_mat across blk1 + blk2
            W_mat = zeros(Float64, nmodes, n_pos)
            for (blk, cu_mat) in ((blk1, cu1_mat), (blk2, cu2_mat))
                ns1 = length(blk.up_s1)
                if ns1 > 0
                    K1 = zeros(Float64, ns1 * ns1, n_pos)
                    @inbounds for k in 1:n_pos, b in 1:ns1
                        cb = cu_mat[blk.up_s1[b], k]
                        for a in 1:ns1
                            K1[a + (b - 1) * ns1, k] = real(conj(cu_mat[blk.up_s1[a], k]) * cb)
                        end
                    end
                    W_mat .+= blk.P_s1 * K1
                end
                nsm1 = length(blk.up_sm1)
                if nsm1 > 0
                    K2 = zeros(Float64, nsm1 * nsm1, n_pos)
                    @inbounds for k in 1:n_pos, b in 1:nsm1
                        cb = cu_mat[blk.up_sm1[b], k]
                        for a in 1:nsm1
                            K2[a + (b - 1) * nsm1, k] = real(conj(cu_mat[blk.up_sm1[a], k]) * cb)
                        end
                    end
                    W_mat .+= blk.P_sm1 * K2
                end
            end

            bcs = Tri3DEngine.solve_tmr_3d_bcs(all_e, W_mat, target_num)

            rs_e = zeros(Float64, ng); rv_e = zeros(Float64, ng)
            rs_o = zeros(Float64, ng); rv_o = zeros(Float64, ng)
            e_sp = 0.0
            for k in 1:n_pos
                n_occ = 2.0 * bcs.occs[k]
                n_occ <= 1e-13 && continue
                e_sp += n_occ * all_e[k]

                u2_sum = zeros(Float64, ng); l2_sum = zeros(Float64, ng)
                for (blk, cu, cl) in ((blk1, cu1_mat[:, k], cl1_mat[:, k]), (blk2, cu2_mat[:, k], cl2_mat[:, k]))
                    for c in 1:4
                        ui = blk.up_idx_by_code[c]
                        if !isempty(ui)
                            psi = blk.U_grids[c] * cu[ui]
                            @. u2_sum += abs2(psi)
                        end
                        li = blk.lo_idx_by_code[c]
                        if !isempty(li)
                            psi = blk.L_grids[c] * cl[li]
                            @. l2_sum += abs2(psi)
                        end
                    end
                end
                @. rs_e += n_occ * (u2_sum - l2_sum)
                @. rv_e += n_occ * (u2_sum + l2_sum)

                # Cross-parity (-1,-1,-1) density between blk1 and blk2
                u_cross = zeros(Float64, ng); l_cross = zeros(Float64, ng)
                cu1 = cu1_mat[:, k]; cu2 = cu2_mat[:, k]
                cl1 = cl1_mat[:, k]; cl2 = cl2_mat[:, k]
                for (c1, c2) in code_pairs
                    u1 = blk1.up_idx_by_code[c1]; u2 = blk2.up_idx_by_code[c2]
                    if !isempty(u1) && !isempty(u2)
                        p1 = blk1.U_grids[c1] * cu1[u1]
                        p2 = blk2.U_grids[c2] * cu2[u2]
                        @. u_cross += 2.0 * real(conj(p1) * p2)
                    end
                    l1 = blk1.lo_idx_by_code[c1]; l2 = blk2.lo_idx_by_code[c2]
                    if !isempty(l1) && !isempty(l2)
                        q1 = blk1.L_grids[c1] * cl1[l1]
                        q2 = blk2.L_grids[c2] * cl2[l2]
                        @. l_cross += 2.0 * real(conj(q1) * q2)
                    end
                end
                @. rs_o += n_occ * (u_cross - l_cross)
                @. rv_o += n_occ * (u_cross + l_cross)
            end

            n_half = target_num ÷ 2
            sp_gap = length(all_e) > n_half ? (all_e[n_half + 1] - all_e[n_half]) : 0.0
            n_dbl = count_td_fourfold_doublets(all_e[1:min(length(all_e), n_half + 8)])
            return (rs_e=rs_e, rv_e=rv_e, rs_o=rs_o, rv_o=rv_o, e_sp=e_sp,
                    bcs=bcs, sp_gap=sp_gap, n_dbl=n_dbl)
        end

        sp_p = solve_td_sp(Vp_e, Vp_o, Z)
        sp_n = solve_td_sp(Vn_e, Vn_o, N)
        gap_p = sp_p.bcs.avg_gap; gap_n = sp_n.bcs.avg_gap
        gap_sp_p = sp_p.sp_gap
        doublets_p = sp_p.n_dbl; doublets_n = sp_n.n_dbl

        rho_p_e .= sp_p.rv_e; rho_n_e .= sp_n.rv_e
        rho_s_e .= sp_p.rs_e .+ sp_n.rs_e
        rho_p_o .= sp_p.rv_o; rho_n_o .= sp_n.rv_o
        rho_s_o .= sp_p.rs_o .+ sp_n.rs_o

        rho_v_e = rho_p_e .+ rho_n_e
        rho_v_o = rho_p_o .+ rho_n_o

        q20_cur = dot(grid.w_3d, Q20_op .* rho_v_e)
        q22_cur = dot(grid.w_3d, Q22_op .* rho_v_e)
        q32_cur = dot(grid.w_3d, Q32_op .* rho_v_o)

        if beta32_target != 0.0
            lam32 = clamp(lam32 + C3 * (q32_cur - q32_target), -0.05, 0.05)
        end

        # Exact octant-even and (xyz)-odd projections of nonlinear sigma^2, sigma^3
        src_sig_e = NL3.gsig .* rho_s_e .+ NL3.g2 .* (sig_e .^ 2 .+ sig_o .^ 2) .-
                    NL3.g3 .* (sig_e .^ 3 .+ 3.0 .* sig_e .* (sig_o .^ 2))
        src_sig_o = NL3.gsig .* rho_s_o .+ 2.0 * NL3.g2 .* (sig_e .* sig_o) .-
                    NL3.g3 .* (3.0 .* (sig_e .^ 2) .* sig_o .+ sig_o .^ 3)

        sig_e_new = bos_e.inv_sig * src_sig_e
        ome_e_new = bos_e.inv_ome * (NL3.gome .* rho_v_e)
        rho_e_new = bos_e.inv_rho * (NL3.grho .* (rho_p_e .- rho_n_e))
        VC_e_new  = bos_e.G_coul * rho_p_e

        sig_o_new = bos_o.inv_sig * src_sig_o
        ome_o_new = bos_o.inv_ome * (NL3.gome .* rho_v_o)
        rho_o_new = bos_o.inv_rho * (NL3.grho .* (rho_p_o .- rho_n_o))
        VC_o_new  = bos_o.G_coul * rho_p_o

        e_fields = -0.5 * dot(grid.w_3d,
            Sr_e .* rho_s_e .+ Sr_o .* rho_s_o .+
            Ve_ome .* rho_v_e .+ Vo_ome .* rho_v_o .+
            Ve_rho .* (rho_p_e .- rho_n_e) .+ Vo_rho .* (rho_p_o .- rho_n_o) .+
            VC_e .* rho_p_e .+ VC_o .* rho_p_o)
        e_nonlin = HBC * dot(grid.w_3d,
            (1.0 / 6.0) * NL3.g2 .* (sig_e .^ 3 .+ 3.0 .* sig_e .* (sig_o .^ 2)) .-
            0.25 * NL3.g3 .* (sig_e .^ 4 .+ 6.0 .* (sig_e .^ 2) .* (sig_o .^ 2) .+ sig_o .^ 4))
        e_cm = -0.75 * 41.0 * A^(-1.0 / 3.0)
        e_con = (beta32_target == 0.0 ? 0.0 : lam32 * q32_cur)
        etot = sp_p.e_sp + sp_n.e_sp + sp_p.bcs.e_pair + sp_n.bcs.e_pair + e_fields + e_nonlin + e_cm - e_con

        fdiff = max(
            norm(sig_e_new .- sig_e, Inf), norm(ome_e_new .- ome_e, Inf),
            norm(sig_o_new .- sig_o, Inf), norm(ome_o_new .- ome_o, Inf),
        )
        ediff = abs(etot - e_prev)
        mix = it <= 8 ? 0.25 : 0.35
        @. sig_e = (1.0 - mix) * sig_e + mix * sig_e_new
        @. ome_e = (1.0 - mix) * ome_e + mix * ome_e_new
        @. rho_e = (1.0 - mix) * rho_e + mix * rho_e_new
        @. VC_e  = (1.0 - mix) * VC_e  + mix * VC_e_new
        @. sig_o = (1.0 - mix) * sig_o + mix * sig_o_new
        @. ome_o = (1.0 - mix) * ome_o + mix * ome_o_new
        @. rho_o = (1.0 - mix) * rho_o + mix * rho_o_new
        @. VC_o  = (1.0 - mix) * VC_o  + mix * VC_o_new

        if it > 16 && ediff < tol && fdiff < 5e-4 &&
           (beta32_target == 0.0 || abs(q32_cur - q32_target) < 5.0)
            break
        end
        e_prev = etot
    end

    beta32_out = sqrt(4.0 * pi) / (3.0 * A * R0_A^3) * q32_cur
    return (
        name=name, Z=Z, N=N, iters=iters, E_tot=etot,
        beta32=beta32_out, q32=q32_cur, q20=q20_cur, q22=q22_cur,
        sp_gap=gap_sp_p, delta_p=gap_p, delta_n=gap_n,
        doublets_p=doublets_p, doublets_n=doublets_n,
    )
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    t0 = time()
    logline("==================================================================================")
    logline("3D Tetrahedral T_d Dirac-NL3 (beta_32 ~ xyz) & Live 64Ge Majorana Stellar Classifier")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    # Verify odd-parity basis preserves T_d symmetries and Q_20/Q_22 vanish identically
    logline("\n--- PART 1: 3D Relativistic NL3+TMR Tetrahedral (beta_32 ~ xyz) PES ---")
    logline("  Nucleus   b32_tgt  b32_out     E_tot(MeV)    <Q32>(fm^3)   |Q20|     |Q22|    sp_gap   4fold_p/n")

    max_q2_leak = 0.0
    max_q2_td_leak = 0.0
    min_4fold_ge64 = 999
    min_4fold_zr80 = 999
    for (nuc, Z, N, nsh) in [("16O", 8, 8, 4), ("64Ge", 32, 32, 5), ("80Zr", 40, 40, 5)]
        for b32 in (0.00, 0.08, 0.14, 0.20)
            c3_step = nuc == "16O" ? 0.015 : (nuc == "64Ge" ? 0.0015 : 0.001)
            res = solve_tetrahedral_td_3d_nl3_tmr(nuc, Z, N; N_sh=nsh, beta32_target=b32, C3=c3_step, max_iter=120)
            max_q2_leak = max(max_q2_leak, abs(res.q20), abs(res.q22))
            if b32 > 0.0
                max_q2_td_leak = max(max_q2_td_leak, abs(res.q20), abs(res.q22))
                if nuc == "64Ge"
                    min_4fold_ge64 = min(min_4fold_ge64, res.doublets_p)
                elseif nuc == "80Zr"
                    min_4fold_zr80 = min(min_4fold_zr80, res.doublets_p)
                end
            end
            logline(@sprintf("  %-6s    %5.2f    %+6.3f   %11.3f    %+10.2f   %.1e   %.1e   %6.2f     %2d/%2d",
                             nuc, b32, res.beta32, res.E_tot, res.q32,
                             abs(res.q20), abs(res.q22), res.sp_gap, res.doublets_p, res.doublets_n))
        end
    end
    logline(@sprintf("  Max quadrupole leak under pure T_d (b32>0): %.2e fm^2 (overall: %.2e fm^2)", max_q2_td_leak, max_q2_leak))
    @assert max_q2_td_leak < 1e-6 "Broken T_d symmetry: non-zero quadrupole leak $max_q2_td_leak"
    @assert max_q2_leak < 1e-2 "Excessive quadrupole leak at b32=0: $max_q2_leak"
    @assert min_4fold_ge64 >= 6 "Expected T_d^D 4-fold degeneracies in 64Ge, got $min_4fold_ge64"
    @assert min_4fold_zr80 >= 6 "Expected T_d^D 4-fold degeneracies in 80Zr, got $min_4fold_zr80"

    # -----------------------------------------------------------------------
    # Part 2: Spin-Space Majorana Stellar Classifier on Live 64Ge 3D AMP States
    # -----------------------------------------------------------------------
    logline("\n--- PART 2: Majorana Stellar Classifier on Live Projected 64Ge (40Ca core) AMP ---")
    snt_2n3n = "/home/goutev/ge64-model/Ge64_Ca40core_chiEFT_2n3n.snt"
    rho_3n = real.(deserialize("/home/goutev/ge64-model/runs/64Ge/hfb_ca40_3n_rho.jls"))
    data = load_snt_mscheme(snt_2n3n; A_target=64)
    H = build_sparse_H(data)
    Jops = build_J_operators(data)
    Pi_op = build_parity_operator(data)
    Q2_p = build_multipole_operators(data, 2, 64; e_p=1.0, e_n=0.0)
    grid = build_euler_grid(data, Jops; n_alpha=10, n_beta=12, n_gamma=10)

    C_seed = solve_constrained_octupole_slater(H, zeros(60, 60), extract_slater_orbitals(rho_3n, 24), 0.0; n_iter=150)
    C0 = copy(C_seed)
    for _ in 1:240
        rho = C0 * C0'
        F = ComplexF64.(slater_fock_matrix(H, real.(rho)))
        G = (I - rho) * (F * C0)
        C0 = Matrix(qr(C0 .- 0.02 .* G).Q)
        norm(G) < 1e-7 && break
    end

    ker_amp = compute_amp_gcm_kernels([C0], H, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_p)
    s0 = solve_hill_wheeler(ker_amp.Nmat[0], ker_amp.Hmat[0]; norm_cut=1e-5)
    s2 = solve_hill_wheeler(ker_amp.Nmat[2], ker_amp.Hmat[2]; norm_cut=1e-5)
    s4 = solve_hill_wheeler(ker_amp.Nmat[4], ker_amp.Hmat[4]; norm_cut=1e-5)

    logline("  State      J^pi    E_AMP(MeV)    eq_frac    min_sep    (T1, T2, T3, T4)                  k_anti   Shape")
    for (lbl, Jval, sol, st_idx) in [
        ("64Ge_0+_1", 0, s0, 1),
        ("64Ge_2+_1", 2, s2, 1),
        ("64Ge_2+_2", 2, s2, 2),
        ("64Ge_4+_1", 4, s4, 1),
    ]
        st_idx <= length(sol.evals) || continue
        f_K = whiten_hill_wheeler_K(ker_amp.Nmat[Jval], sol.vecs[:, st_idx])
        ms = majorana_stars(Jval, f_K)
        cl = constellation_multipoles(ms.stars_S2)
        logline(@sprintf("  %-9s  %d+    %10.4f    %6.3f     %6.3f    (%5.3f, %5.3f, %5.3f, %6.4f)   %2d      %s",
                         lbl, Jval, sol.evals[st_idx], ms.equatorial_fraction, ms.min_star_separation,
                         cl.T1, cl.T2, cl.T3, cl.T4, cl.k_anticoherent, string(cl.shape)))
        @assert !isnan(ms.dipole_norm)
    end

    # Cross-check canonical T_d 3^- octahedral multipole benchmark alongside live 64Ge states
    m3_td = majorana_stars(3, [0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0] ./ sqrt(2.0))
    cl3_td = constellation_multipoles(m3_td.stars_S2)
    @assert cl3_td.shape == :platonic_octahedron && abs(cl3_td.T4 - 7.0 / 12.0) < 1e-13
    logline(@sprintf("  Td_3-_ref  3-    [octahedron]  %6.3f     %6.3f    (%5.3f, %5.3f, %5.3f, %6.4f)   %2d      %s",
                     m3_td.equatorial_fraction, m3_td.min_star_separation,
                     cl3_td.T1, cl3_td.T2, cl3_td.T3, cl3_td.T4, cl3_td.k_anticoherent, string(cl3_td.shape)))

    logline(@sprintf("\nElapsed = %.1fs", time() - t0))
    logline("ALL_TETRAHEDRAL_TD_MAJORANA_CHECKS_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
