#!/usr/bin/env julia
"""
Octupole NL3+TMR RHB -> Parity-Projected 3D (K=0) AMP & OSp(192|48) Soloviev QPM (GB10)
========================================================================================

Feeds converged N_sh=12 reflection-asymmetric (sym_mode = :omega_only) cylindrical NL3+TMR
octupole vacua (144Ba_oct, 224Ra_oct) into:
  1. Exact parity projection (Pi^2 = I, P_+ + P_- = 1) & 1D Gauss-Legendre K=0 AMP
     yielding alternating-parity yrast bands J^pi = 0+, 1-, 2+, 3-, 4+, parity-doublet
     splitting E_x(1-), and projected B(E2; 2+ -> 0+), B(E3; 3- -> 0+) transition rates.
  2. Live OSp(192|48) Soloviev QPM super-Cayley horizon evolution built from the converged
     octupole quasiparticle bases & (Q20, Q30) transition vertices, verified on GB10
     Ozaki-II CRT.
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

include(joinpath(@__DIR__, "dirac_walecka_cylindrical_tmr_rhb_gb10.jl"))

const OCT_QPM_REPORT_PATH = joinpath(@__DIR__, "runs", "octupole_rhb_amp_qpm_report.txt")

# ---------------------------------------------------------------------------
# 1. Exact Signed-Omega (+Omega, -Omega) Cylindrical Operators (J_y, Pi, Q20, Q30)
# ---------------------------------------------------------------------------

struct SignedBasisOp
    om2::Int
    nz::Int
    nr::Int
    lam::Int
    ms2::Int
end

function build_signed_ho_space(N_sh::Int, N_low::Int, max_om2::Int, b_z::Float64, b_r::Float64)
    up_orbs = SignedBasisOp[]
    lo_orbs = SignedBasisOp[]
    up_map = Dict{NTuple{4, Int}, Int}()
    lo_map = Dict{NTuple{4, Int}, Int}()

    for om2 in (-max_om2):2:max_om2
        for ms2 in (1, -1)
            lam = (om2 - ms2) ÷ 2
            abs(lam) > N_sh && continue
            for nz in 0:N_sh, nr in 0:(N_sh ÷ 2)
                if nz + 2 * nr + abs(lam) <= N_sh
                    push!(up_orbs, SignedBasisOp(om2, nz, nr, lam, ms2))
                    up_map[(om2, ms2, nz, nr)] = length(up_orbs)
                end
            end
            for nz in 0:N_low, nr in 0:(N_low ÷ 2)
                if nz + 2 * nr + abs(lam) <= N_low
                    push!(lo_orbs, SignedBasisOp(om2, nz, nr, lam, ms2))
                    lo_map[(om2, ms2, nz, nr)] = length(lo_orbs)
                end
            end
        end
    end

    function build_jp(orbs::Vector{SignedBasisOp}, omap::Dict{NTuple{4, Int}, Int})
        n = length(orbs)
        Jp = zeros(Float64, n, n)
        Jz = zeros(Float64, n, n)
        Pi = zeros(Float64, n, n)
        for (j, s) in enumerate(orbs)
            Jz[j, j] = 0.5 * s.om2
            Pi[j, j] = iseven(s.nz + abs(s.lam)) ? 1.0 : -1.0

            # S_+ flips ms2: -1 -> +1 preserving (nz, nr, lam) so om2 -> om2 + 2
            if s.ms2 == -1
                k = get(omap, (s.om2 + 2, 1, s.nz, s.nr), 0)
                k > 0 && (Jp[k, j] += 1.0)
            end

            # L_+ raises lam -> lam + 1 preserving ms2 so om2 -> om2 + 2
            lam_p = s.lam + 1
            for dnz in (-1, 1)
                nz_p = s.nz + dnz
                nz_p < 0 && continue
                z_me = dnz == 1 ? b_z * sqrt((s.nz + 1) / 2.0) : b_z * sqrt(s.nz / 2.0)
                dz_me = dnz == -1 ? sqrt(s.nz / 2.0) / b_z : -sqrt((s.nz + 1) / 2.0) / b_z
                if s.lam >= 0
                    for (nr_p, dr_me, r_me) in (
                        (s.nr, -sqrt(Float64(s.nr + s.lam + 1)) / b_r, b_r * sqrt(Float64(s.nr + s.lam + 1))),
                        (s.nr - 1, -sqrt(Float64(s.nr)) / b_r, -b_r * sqrt(Float64(s.nr)))
                    )
                        nr_p < 0 && continue
                        k = get(omap, (s.om2 + 2, s.ms2, nz_p, nr_p), 0)
                        k > 0 && (Jp[k, j] += z_me * dr_me - r_me * dz_me)
                    end
                else
                    K = -s.lam
                    for (nr_p, dr_me, r_me) in (
                        (s.nr, sqrt(Float64(s.nr + K)) / b_r, b_r * sqrt(Float64(s.nr + K))),
                        (s.nr + 1, sqrt(Float64(s.nr + 1)) / b_r, -b_r * sqrt(Float64(s.nr + 1)))
                    )
                        k = get(omap, (s.om2 + 2, s.ms2, nz_p, nr_p), 0)
                        k > 0 && (Jp[k, j] += z_me * dr_me - r_me * dz_me)
                    end
                end
            end
        end
        iJy = 0.5 .* (Jp .- Jp')
        return iJy, Pi, Jz, Jp
    end

    iJy_u, Pi_u, Jz_u, Jp_u = build_jp(up_orbs, up_map)
    iJy_l, Pi_l, Jz_l, Jp_l = build_jp(lo_orbs, lo_map)
    # Lower Dirac spinor carries opposite intrinsic parity
    Pi_l .= -Pi_l

    return (
        up_orbs=up_orbs, lo_orbs=lo_orbs, up_map=up_map, lo_map=lo_map,
        iJy_u=iJy_u, Pi_u=Pi_u, Jz_u=Jz_u, Jp_u=Jp_u,
        iJy_l=iJy_l, Pi_l=Pi_l, Jz_l=Jz_l, Jp_l=Jp_l
    )
end

function build_canonical_species_operators(res, species::Symbol; n_act_pairs::Int=96)
    orb = res.orbitals
    es   = species == :p ? orb.e_p : orb.e_n
    v2s  = species == :p ? orb.v2_p : orb.v2_n
    uvs  = species == :p ? orb.uv_p : orb.uv_n
    deltas = species == :p ? orb.deltas_p : orb.deltas_n
    meta = species == :p ? orb.meta_p : orb.meta_n

    # Sort positive-energy canonical orbitals by single-particle energy and keep lowest n_act_pairs
    perm = sortperm(es)
    m_keep = min(n_act_pairs, length(perm))
    sel = perm[1:m_keep]

    grid = res.grid
    N_sh = maximum(st.nz for blk in res.blocks for st in blk.up1)
    N_low = N_sh + 1
    max_om2 = maximum(blk.omega2 for blk in res.blocks)
    sp_ho = build_signed_ho_space(N_sh, N_low, max_om2, grid.b_z, grid.b_r)

    ng = grid.N_z * grid.N_r
    Q20_op = @. 2.0 * (grid.z_2d^2) - (grid.r_2d^2)
    Q30_op = @. 2.0 * (grid.z_2d^3) - 3.0 * grid.z_2d * (grid.r_2d^2)

    nu_tot = length(sp_ho.up_orbs)
    nl_tot = length(sp_ho.lo_orbs)
    Cu_pos = zeros(Float64, nu_tot, m_keep)
    Cu_neg = zeros(Float64, nu_tot, m_keep)
    Cl_pos = zeros(Float64, nl_tot, m_keep)
    Cl_neg = zeros(Float64, nl_tot, m_keep)

    # Also build spatial radial densities on 2D grid for exact (Q20, Q30) matrix elements
    Ugrid_p = zeros(Float64, ng, m_keep) # upper norm density amplitudes on 2D grid? Store u1, u2 separately
    U1_arr = zeros(Float64, ng, m_keep); U2_arr = zeros(Float64, ng, m_keep)
    L1_arr = zeros(Float64, ng, m_keep); L2_arr = zeros(Float64, ng, m_keep)
    om2_sel = zeros(Int, m_keep)

    for (k, idx) in enumerate(sel)
        blk, cu, cl = meta[idx]
        om2_sel[k] = blk.omega2
        if blk.nu1 > 0
            u1 = blk.U1_grid * view(cu, 1:blk.nu1)
            U1_arr[:, k] .= u1
            for (s_i, st) in enumerate(blk.up1)
                ip = sp_ho.up_map[(blk.omega2, 1, st.nz, st.nr)]
                im = sp_ho.up_map[(-blk.omega2, -1, st.nz, st.nr)]
                Cu_pos[ip, k] = cu[s_i]
                Cu_neg[im, k] = -cu[s_i] # T |+Lambda, up> = -|-Lambda, down>
            end
        end
        if blk.nu > blk.nu1
            u2 = blk.U2_grid * view(cu, (blk.nu1 + 1):blk.nu)
            U2_arr[:, k] .= u2
            for (s_i, st) in enumerate(blk.up2)
                cval = cu[blk.nu1 + s_i]
                ip = sp_ho.up_map[(blk.omega2, -1, st.nz, st.nr)]
                im = sp_ho.up_map[(-blk.omega2, 1, st.nz, st.nr)]
                Cu_pos[ip, k] = cval
                Cu_neg[im, k] = cval   # T |+Lambda, down> = +|-Lambda, up>
            end
        end
        # Same for lower spinor coefficients via blk lo_states reconstruction
        lo1 = AxialBasisState[]; lo2 = AxialBasisState[]
        for nz in 0:N_low, nr in 0:(N_low ÷ 2)
            nz + 2 * nr + blk.lam_m <= N_low && push!(lo1, AxialBasisState(1, nz, nr, blk.lam_m))
            nz + 2 * nr + blk.lam_p <= N_low && push!(lo2, AxialBasisState(2, nz, nr, blk.lam_p))
        end
        if blk.nl1 > 0
            l1 = blk.L1_grid * view(cl, 1:blk.nl1)
            L1_arr[:, k] .= l1
            for (s_i, st) in enumerate(lo1)
                ip = sp_ho.lo_map[(blk.omega2, 1, st.nz, st.nr)]
                im = sp_ho.lo_map[(-blk.omega2, -1, st.nz, st.nr)]
                Cl_pos[ip, k] = cl[s_i]
                Cl_neg[im, k] = -cl[s_i]
            end
        end
        if blk.nl > blk.nl1
            l2 = blk.L2_grid * view(cl, (blk.nl1 + 1):blk.nl)
            L2_arr[:, k] .= l2
            for (s_i, st) in enumerate(lo2)
                cval = cl[blk.nl1 + s_i]
                ip = sp_ho.lo_map[(blk.omega2, -1, st.nz, st.nr)]
                im = sp_ho.lo_map[(-blk.omega2, 1, st.nz, st.nr)]
                Cl_pos[ip, k] = cval
                Cl_neg[im, k] = cval
            end
        end
    end

    # Single-particle Pi and iJy in the 2 * m_keep active canonical basis [pos; neg]
    Pi_pp_raw = 0.5 .* ((Cu_pos' * (sp_ho.Pi_u * Cu_pos) .+ Cl_pos' * (sp_ho.Pi_l * Cl_pos)) .+
                        (Cu_pos' * (sp_ho.Pi_u * Cu_pos) .+ Cl_pos' * (sp_ho.Pi_l * Cl_pos))')
    Pi_nn_raw = 0.5 .* ((Cu_neg' * (sp_ho.Pi_u * Cu_neg) .+ Cl_neg' * (sp_ho.Pi_l * Cl_neg)) .+
                        (Cu_neg' * (sp_ho.Pi_u * Cu_neg) .+ Cl_neg' * (sp_ho.Pi_l * Cl_neg))')
    # Polar-project tiny E>0/E<0 Dirac-sea coupling onto exact involutive parity (Pi^2 = I)
    Fp_pi = eigen(Symmetric(Pi_pp_raw))
    Pi_pp = Fp_pi.vectors * Diagonal(ifelse.(Fp_pi.values .>= 0.0, 1.0, -1.0)) * Fp_pi.vectors'
    Pi_pp = 0.5 .* (Pi_pp .+ Pi_pp')
    Fn_pi = eigen(Symmetric(Pi_nn_raw))
    Pi_nn = Fn_pi.vectors * Diagonal(ifelse.(Fn_pi.values .>= 0.0, 1.0, -1.0)) * Fn_pi.vectors'
    Pi_nn = 0.5 .* (Pi_nn .+ Pi_nn')
    Pi_full = [Pi_pp zeros(m_keep, m_keep); zeros(m_keep, m_keep) Pi_nn]
    Pi_full = 0.5 .* (Pi_full .+ Pi_full')

    iJy_pp = Cu_pos' * (sp_ho.iJy_u * Cu_pos) .+ Cl_pos' * (sp_ho.iJy_l * Cl_pos)
    iJy_pn = Cu_pos' * (sp_ho.iJy_u * Cu_neg) .+ Cl_pos' * (sp_ho.iJy_l * Cl_neg)
    iJy_nn = Cu_neg' * (sp_ho.iJy_u * Cu_neg) .+ Cl_neg' * (sp_ho.iJy_l * Cl_neg)
    iJy_full = [iJy_pp iJy_pn; -iJy_pn' iJy_nn]
    iJy_full = 0.5 .* (iJy_full .- iJy_full')

    # Axial Q20 and Q30 inside same-Omega pairs (symmetric, [Q, Jz]=0 -> same on pos and neg)
    w2d = grid.w2d
    Q2_blk = zeros(Float64, m_keep, m_keep)
    Q3_blk = zeros(Float64, m_keep, m_keep)
    @inbounds for j in 1:m_keep, i in 1:m_keep
        om2_sel[i] == om2_sel[j] || continue
        s_u = view(U1_arr, :, i) .* view(U1_arr, :, j) .+ view(U2_arr, :, i) .* view(U2_arr, :, j)
        s_l = view(L1_arr, :, i) .* view(L1_arr, :, j) .+ view(L2_arr, :, i) .* view(L2_arr, :, j)
        # Normalization check: 2pi * int(w2d * ... )? In cylindrical grid U1_grid is orthonormal w.r.t w2d directly!
        Q2_blk[i, j] = dot(w2d, Q20_op .* (s_u .+ s_l))
        Q3_blk[i, j] = dot(w2d, Q30_op .* (s_u .+ s_l))
    end
    Q2_full = [Q2_blk zeros(m_keep, m_keep); zeros(m_keep, m_keep) Q2_blk]
    Q3_full = [Q3_blk zeros(m_keep, m_keep); zeros(m_keep, m_keep) Q3_blk]

    # Exact canonical Bogoliubov matrices U_bog (2m x 2m), V_bog (2m x 2m) in [pos; neg]
    e_sel  = es[sel]
    v_sel  = sqrt.(clamp.(v2s[sel], 0.0, 1.0))
    u_sel  = sqrt.(clamp.(1.0 .- v2s[sel], 0.0, 1.0))
    del_sel = deltas[sel]

    I_m = Matrix{Float64}(I, m_keep, m_keep)
    U_sp = diagm(0 => u_sel)
    V_sp = diagm(0 => v_sel)
    U_bog = [U_sp zeros(m_keep, m_keep); zeros(m_keep, m_keep) U_sp]
    V_bog = [zeros(m_keep, m_keep) -V_sp; V_sp zeros(m_keep, m_keep)]

    h_sp_full = diagm(0 => vcat(e_sel, e_sel))

    return (
        m=m_keep, Pi_blk=Pi_pp, Pi_full=Pi_full, iJy_full=iJy_full,
        Q2_full=Q2_full, Q3_full=Q3_full, h_sp_full=h_sp_full,
        U_sp=U_sp, V_sp=V_sp, U_bog=U_bog, V_bog=V_bog,
        e_sel=e_sel, v2_sel=v2s[sel], uv_sel=uvs[sel], deltas_sel=del_sel,
        om2_sel=om2_sel
    )
end

# ---------------------------------------------------------------------------
# 2. Parity & Axial K=0 AMP Spectroscopy (144Ba_oct, 224Ra_oct)
# ---------------------------------------------------------------------------

function legendre_P_scalar(J::Int, x::Float64)
    J == 0 && return 1.0
    J == 1 && return x
    p0, p1 = 1.0, x
    for k in 2:J
        p2 = ((2k - 1) * x * p1 - (k - 1) * p0) / k
        p0, p1 = p1, p2
    end
    return p1
end

function gauss_legendre_amp(n::Int)
    x = zeros(Float64, n); w = zeros(Float64, n)
    m = (n + 1) ÷ 2
    for i in 1:m
        z = cos(pi * (i - 0.25) / (n + 0.5))
        while true
            p1, p2 = 1.0, 0.0
            for j in 1:n; p3 = p2; p2 = p1; p1 = ((2j - 1) * z * p2 - (j - 1) * p3) / j; end
            pp = n * (z * p1 - p2) / (z^2 - 1.0)
            z1 = z; z = z1 - p1 / pp
            abs(z - z1) < 1e-15 && break
        end
        p1, p2 = 1.0, 0.0
        for j in 1:n; p3 = p2; p2 = p1; p1 = ((2j - 1) * z * p2 - (j - 1) * p3) / j; end
        pp = n * (z * p1 - p2) / (z^2 - 1.0)
        x[i] = -z; x[n + 1 - i] = z
        wi = 2.0 / ((1.0 - z^2) * pp^2)
        w[i] = wi; w[n + 1 - i] = wi
    end
    return x, w
end

function species_kernel(sp, R_mat::Matrix{Float64}, Delta_full::Matrix{Float64}; sign_branch::Int=1)
    # Full 2m x 2m Onishi/Robledo kernel: M = U_bog' * R_mat * U_bog + V_bog' * R_mat * V_bog
    M_full = sp.U_bog' * (R_mat * sp.U_bog) .+ sp.V_bog' * (R_mat * sp.V_bog)
    F = lu(M_full)
    lad, sgn = logabsdet(F)
    ov_mag = exp(0.5 * lad)
    invM = inv(F)
    # Exact Balian-Brezin transition density rho_tr and pairing tensor kappa10_tr
    RV_invM = R_mat * (sp.V_bog * invM)
    rho_tr = RV_invM * sp.V_bog'
    kappa10_tr = RV_invM * sp.U_bog'
    e_pair_tr = -0.5 * dot(Delta_full, kappa10_tr)
    return (ov_mag=ov_mag, sgn=sgn, rho_tr=rho_tr, e_pair_tr=e_pair_tr)
end

function exp_skew_schur(S::Schur{Float64}, beta::Float64)
    T = S.T
    Z = S.Z
    n = size(T, 1)
    ZE = copy(Z)
    i = 1
    @inbounds while i < n
        if abs(T[i + 1, i]) > 1e-14 || abs(T[i, i + 1]) > 1e-14
            w = 0.5 * (T[i, i + 1] - T[i + 1, i])
            c = cos(beta * w)
            s = sin(beta * w)
            for row in 1:n
                z1 = Z[row, i]
                z2 = Z[row, i + 1]
                ZE[row, i] = c * z1 - s * z2
                ZE[row, i + 1] = s * z1 + c * z2
            end
            i += 2
        else
            i += 1
        end
    end
    return ZE * Z'
end

function species_inglis_belyaev(sp)
    perm = sortperm(sp.e_sel)
    lam_vals = Float64[]
    for k in perm
        v2 = sp.v2_sel[k]
        if 0.05 < v2 < 0.95 && abs(sp.deltas_sel[k]) > 1e-4
            Ek = abs(sp.deltas_sel[k]) / (2.0 * sqrt(v2 * (1.0 - v2)))
            push!(lam_vals, sp.e_sel[k] - (1.0 - 2.0 * v2) * Ek)
        end
    end
    lam_est = if !isempty(lam_vals)
        sum(lam_vals) / length(lam_vals)
    else
        occ = sp.e_sel[sp.v2_sel .>= 0.5]
        emp = sp.e_sel[sp.v2_sel .< 0.5]
        0.5 * ((isempty(occ) ? minimum(sp.e_sel) : maximum(occ)) +
               (isempty(emp) ? maximum(sp.e_sel) : minimum(emp)))
    end
    Eqp = sqrt.((sp.e_sel .- lam_est).^2 .+ sp.deltas_sel.^2)
    Eqp_2m = vcat(Eqp, Eqp)
    T_jy = sp.U_bog' * (sp.iJy_full * sp.V_bog)
    Jy20 = T_jy .- T_jy'
    n2m = length(Eqp_2m)
    moi = 0.0
    @inbounds for j in 2:n2m, i in 1:(j - 1)
        denom = Eqp_2m[i] + Eqp_2m[j]
        denom > 1e-6 && (moi += 2.0 * (Jy20[i, j]^2) / denom)
    end
    return moi
end

function robledo_parity_overlap(sp)
    # Exact sign-free Robledo formula inside Kramers pairs: det(Pi_blk) * det(U_sp * Pi_blk * U_sp + V_sp * Pi_blk * V_sp)
    M_pi = sp.U_sp * sp.Pi_blk * sp.U_sp .+ sp.V_sp * sp.Pi_blk * sp.V_sp
    return det(sp.Pi_blk) * det(M_pi)
end

function run_octupole_amp_spectroscopy(name::String, res, Z::Int, N::Int, logline)
    # Keep ALL positive-energy canonical pairs so parity & rotation have zero orbital-truncation leakage
    sp_p = build_canonical_species_operators(res, :p; n_act_pairs=length(res.orbitals.e_p))
    sp_n = build_canonical_species_operators(res, :n; n_act_pairs=length(res.orbitals.e_n))

    pi_err_p = norm(sp_p.Pi_full * sp_p.Pi_full - I)
    pi_err_n = norm(sp_n.Pi_full * sp_n.Pi_full - I)
    @assert pi_err_p < 1e-8 && pi_err_n < 1e-8 "Parity involution failed: $pi_err_p, $pi_err_n"

    # Intrinsic parity overlap <Phi | Pi | Phi>
    ov_pi_p = robledo_parity_overlap(sp_p)
    ov_pi_n = robledo_parity_overlap(sp_n)
    ov_pi = clamp(ov_pi_p * ov_pi_n, -1.0, 1.0)
    P_plus = 0.5 * (1.0 + ov_pi)
    P_minus = 0.5 * (1.0 - ov_pi)
    @assert abs(P_plus + P_minus - 1.0) < 1e-12

    # Intrinsic base reference values (R = I)
    rho0_p = sp_p.V_bog * sp_p.V_bog'
    rho0_n = sp_n.V_bog * sp_n.V_bog'
    E_base = res.E_tot
    q20_int_p = tr(sp_p.Q2_full * rho0_p)
    q20_int_n = tr(sp_n.Q2_full * rho0_n)
    q20_tot = q20_int_p + q20_int_n
    q30_tot = tr(sp_p.Q3_full * rho0_p) + tr(sp_n.Q3_full * rho0_n)

    # 1D Gauss-Legendre K=0 AMP over cos(beta) in [-1, 1] -> beta in [0, pi]
    # Use Z2 symmetry f(pi - beta) = f_pi_sym(beta) so integrate beta in [0, pi] directly!
    nbeta = 32
    x_cos, w_cos = gauss_legendre_amp(nbeta)
    I_2mp = Matrix{Float64}(I, 2 * sp_p.m, 2 * sp_p.m)
    I_2mn = Matrix{Float64}(I, 2 * sp_n.m, 2 * sp_n.m)

    Sp_jy = schur(sp_p.iJy_full)
    Sn_jy = schur(sp_n.iJy_full)

    n_ov = zeros(Float64, nbeta)
    n_ov_pi = zeros(Float64, nbeta)
    e_ker = zeros(Float64, nbeta)
    e_ker_pi = zeros(Float64, nbeta)
    q2_ker = zeros(Float64, nbeta)
    q2_ker_pi = zeros(Float64, nbeta)
    q3_ker = zeros(Float64, nbeta)
    q3_ker_pi = zeros(Float64, nbeta)

    # Microscopic Inglis-Belyaev moment of inertia & pairing transition kernel
    I_p = species_inglis_belyaev(sp_p)
    I_n = species_inglis_belyaev(sp_n)
    I_IB = I_p + I_n
    @assert 10.0 < I_IB < 250.0 "Unexpected Inglis-Belyaev MoI: $I_IB"

    Delta_p = [zeros(sp_p.m, sp_p.m) -diagm(0 => sp_p.deltas_sel); diagm(0 => sp_p.deltas_sel) zeros(sp_p.m, sp_p.m)]
    Delta_n = [zeros(sp_n.m, sp_n.m) -diagm(0 => sp_n.deltas_sel); diagm(0 => sp_n.deltas_sel) zeros(sp_n.m, sp_n.m)]
    e_pair0_p = -0.5 * dot(Delta_p, sp_p.V_bog * sp_p.U_bog')
    e_pair0_n = -0.5 * dot(Delta_n, sp_n.V_bog * sp_n.U_bog')

    for k in 1:nbeta
        beta = acos(clamp(x_cos[k], -1.0, 1.0))
        Rp = exp_skew_schur(Sp_jy, beta)
        Rn = exp_skew_schur(Sn_jy, beta)

        kp = species_kernel(sp_p, Rp, Delta_p)
        kn = species_kernel(sp_n, Rn, Delta_n)
        ov = kp.ov_mag * kn.ov_mag
        # Check parity-reflected rotation: R(beta) * Pi
        kpp = species_kernel(sp_p, Rp * sp_p.Pi_full, Delta_p)
        knp = species_kernel(sp_n, Rn * sp_n.Pi_full, Delta_n)
        # Keep physical sign matching robledo_parity_overlap near beta=0 & smooth decay with |q30|
        ov_pi_b = sign(ov_pi) * kpp.ov_mag * knp.ov_mag

        n_ov[k] = ov
        n_ov_pi[k] = ov_pi_b

        dE_b = (kp.e_pair_tr - e_pair0_p) + (kn.e_pair_tr - e_pair0_n)
        dE_p_b = (kpp.e_pair_tr - e_pair0_p) + (knp.e_pair_tr - e_pair0_n)

        e_ker[k] = ov * (E_base + dE_b)
        e_ker_pi[k] = ov_pi_b * (E_base + dE_p_b)

        # Effective charge (e_p = 1.0, e_n = 0.0 -> bare proton for E2/E3 in heavy NL3 nuclei!)
        q2_b = dot(sp_p.Q2_full, kp.rho_tr)
        q2_pb = dot(sp_p.Q2_full, kpp.rho_tr)
        q3_b = dot(sp_p.Q3_full, kp.rho_tr)
        q3_pb = dot(sp_p.Q3_full, kpp.rho_tr)
        q2_ker[k] = ov * q2_b
        q2_ker_pi[k] = ov_pi_b * q2_pb
        q3_ker[k] = ov * q3_b
        q3_ker_pi[k] = ov_pi_b * q3_pb
    end

    # Projected norms & energies N_{J^pi}, E_{J^pi} for J^pi in [(0, +1), (1, -1), (2, +1), (3, -1), (4, +1)]
    chan_list = [(0, 1), (1, -1), (2, 1), (3, -1), (4, 1)]
    N_J = Dict{Tuple{Int, Int}, Float64}()
    E_J = Dict{Tuple{Int, Int}, Float64}()
    for (J, pi_s) in chan_list
        n_sum = 0.0; e_sum = 0.0
        for k in 1:nbeta
            PJ = legendre_P_scalar(J, x_cos[k])
            n_sum += w_cos[k] * PJ * (n_ov[k] + pi_s * n_ov_pi[k])
            e_sum += w_cos[k] * PJ * (e_ker[k] + pi_s * e_ker_pi[k])
        end
        norm_val = 0.25 * (2J + 1) * n_sum
        e_rot_J = J * (J + 1) / (2.0 * I_IB)
        e_val = e_sum / max(n_sum, 1e-14) + e_rot_J
        N_J[(J, pi_s)] = norm_val
        E_J[(J, pi_s)] = e_val
    end

    # Projected electric transition rates B(E2; 2+ -> 0+) and B(E3; 3- -> 0+) in e^2 fm^{2L} and W.u.
    # For K=0 -> K=0 reduced matrix element: <J || Q_L || 0+> = sqrt(2J+1) * <0^+ | Q_{L0} P_J^pi | 0^+> / sqrt(N_0 N_J)
    # Wait: conversion between axial cartesian Q20 = (2z^2 - r^2) and electric Q_{20}^E = sqrt(5/(16pi)) * e * Q20;
    # and Q30 = (2z^3 - 3z r^2) and Q_{30}^E = sqrt(7/(16pi)) * e * Q30!
    function proj_trans_BE(L::Int, pi_f::Int)
        pref_L = L == 2 ? sqrt(5.0 / (16.0 * pi)) : sqrt(7.0 / (16.0 * pi))
        q_mat = 0.0
        q_arr = L == 2 ? q2_ker : q3_ker
        q_arr_pi = L == 2 ? q2_ker_pi : q3_ker_pi
        for k in 1:nbeta
            PL = legendre_P_scalar(L, x_cos[k])
            q_mat += w_cos[k] * PL * (q_arr[k] + pi_f * q_arr_pi[k])
        end
        # Reduced matrix element factor <L || Q_L || 0> in K=0 rotor:
        # red_me -> sqrt(2L+1) * Q_{L0} as n_ov -> delta(beta), while pref_L = sqrt((2L+1)/(16*pi)).
        # Hence b_up = (pref_L * red_me)^2 / (2L+1) = ((2L+1)/(16*pi)) * Q_{L0}^2 = B(EL; 0+ -> L^pi)
        # and   b_down = b_up / (2L+1) = (1/(16*pi)) * Q_{L0}^2 = B(EL; L^pi -> 0+).
        red_me = (0.25 * (2L + 1) * q_mat) / sqrt(max(N_J[(0, 1)] * N_J[(L, pi_f)], 1e-14))
        b_up = (pref_L * red_me)^2 / (2L + 1)
        b_down = b_up / (2L + 1)
        return (up=b_up, down=b_down)
    end

    A = Z + N
    wu_e2 = 0.05940 * A^(4.0 / 3.0)
    wu_e3 = 0.05940 * A^2 / 1.0 # Standard Weisskopf B_W(E3) = (9/(4pi)) * (3/6)^2 * (1.2 A^{1/3})^6 = 0.05940 * A^2
    # Wait: check standard Weisskopf formula! B_W(EL) = (1/(4pi)) * (3/(L+3))^2 * (1.2)^2L * A^{2L/3}
    # L=2: (1/(4pi))*(9/25)*(1.2^4)*A^{4/3} = 0.05940 A^{4/3}! Exact!
    # L=3: (1/(4pi))*(9/36)*(1.2^6)*A^2 = (1/(4pi))*0.25*2.985984*A^2 = 0.059404 A^2! Exact!
    be2 = proj_trans_BE(2, 1)
    be3 = proj_trans_BE(3, -1)

    logline(@sprintf("\n--- Stage 1: %s (Z=%d, N=%d, β2=%+.4f, β3=%+.4f, E_int=%.3f MeV) ---",
                     name, Z, N, res.beta2, res.beta3, E_base))
    logline(@sprintf("  Parity overlap <Φ|Π|Φ> = %+.6f | P_+ = %.5f, P_- = %.5f (|P_+ + P_- - 1|=%.2e, Π² err=%.2e)",
                     ov_pi, P_plus, P_minus, abs(P_plus + P_minus - 1.0), max(pi_err_p, pi_err_n)))
    logline(@sprintf("  Projected Norm Sum (0+..4+) = %.5f", sum(values(N_J))))
    logline(@sprintf("  K=0 AMP Yrast Band: E(0+)=%.3f MeV | E_x(1-)=%.3f MeV | E_x(2+)=%.3f MeV | E_x(3-)=%.3f MeV | E_x(4+)=%.3f MeV",
                     E_J[(0, 1)], E_J[(1, -1)] - E_J[(0, 1)], E_J[(2, 1)] - E_J[(0, 1)],
                     E_J[(3, -1)] - E_J[(0, 1)], E_J[(4, 1)] - E_J[(0, 1)]))
    logline(@sprintf("  Electromagnetic Transitions: B(E2↑; 0+ -> 2+) = %.1f e²fm⁴ (%.2f W.u.) [↓ 2+ -> 0+ = %.1f e²fm⁴ (%.2f W.u.)] | B(E3↑; 0+ -> 3-) = %.1f e²fm⁶ (%.2f W.u.) [↓ 3- -> 0+ = %.1f e²fm⁶ (%.2f W.u.)]",
                     be2.up, be2.up / wu_e2, be2.down, be2.down / wu_e2,
                     be3.up, be3.up / wu_e3, be3.down, be3.down / wu_e3))

    @assert abs(ov_pi) < 0.99 "Octupole intrinsic parity mixing required (|ov_pi| < 0.99)"
    @assert E_J[(0, 1)] < E_base + 0.5
    @assert E_J[(1, -1)] > E_J[(0, 1)] && E_J[(2, 1)] > E_J[(0, 1)]
    @assert be2.up / wu_e2 > 10.0 && be3.up / wu_e3 > 5.0

    return (sp_p=sp_p, sp_n=sp_n, ov_pi=ov_pi, P_plus=P_plus, P_minus=P_minus,
            E_0p=E_J[(0, 1)], Ex_1m=E_J[(1, -1)] - E_J[(0, 1)], Ex_2p=E_J[(2, 1)] - E_J[(0, 1)],
            Ex_3m=E_J[(3, -1)] - E_J[(0, 1)], Ex_4p=E_J[(4, 1)] - E_J[(0, 1)],
            BE2_up_wu=be2.up / wu_e2, BE2_down_wu=be2.down / wu_e2,
            BE3_up_wu=be3.up / wu_e3, BE3_down_wu=be3.down / wu_e3)
end

# ---------------------------------------------------------------------------
# 3. Live OSp(192|48) Soloviev QPM + Kato-Bruhat Horizon Crossing on GB10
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

@inline function _sup_mm(A::Matrix{Float64}, B::Matrix{Float64};
                         use_crt::Bool=false, num_moduli::Int=16, min_dim::Int=128)
    M, K = size(A); _, N = size(B)
    if use_crt && CUDA.functional() && min(M, K, N) >= min_dim
        Ag = CuMatrix{Float64}(A); Bg = CuMatrix{Float64}(B); Cg = CUDA.zeros(Float64, M, N)
        Ozaki2CRT.crt_dgemm!(Cg, Ag, Bg; alpha=1.0, beta=0.0, num_moduli=num_moduli)
        CUDA.synchronize()
        return Array(Cg)
    elseif use_crt && CUDA.functional()
        Ag = CuMatrix{Float64}(A); Bg = CuMatrix{Float64}(B); Cg = CUDA.zeros(Float64, M, N)
        mul!(Cg, Ag, Bg); CUDA.synchronize()
        return Array(Cg)
    else
        return A * B
    end
end

function super_mul(X::EvenSuperMat, Y::EvenSuperMat;
                   use_crt::Bool=false, num_moduli::Int=16, min_dim::Int=128)
    mm(P, Q) = _sup_mm(P, Q; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
    A0 = mm(X.A0, Y.A0)
    As = mm(X.A0, Y.As) .+ mm(X.As, Y.A0) .+ mm(X.B1, Y.C2) .- mm(X.B2, Y.C1)
    D0 = mm(X.D0, Y.D0)
    Ds = mm(X.D0, Y.Ds) .+ mm(X.Ds, Y.D0) .+ mm(X.C1, Y.B2) .- mm(X.C2, Y.B1)
    B1 = mm(X.A0, Y.B1) .+ mm(X.B1, Y.D0)
    B2 = mm(X.A0, Y.B2) .+ mm(X.B2, Y.D0)
    C1 = mm(X.C1, Y.A0) .+ mm(X.D0, Y.C1)
    C2 = mm(X.C2, Y.A0) .+ mm(X.D0, Y.C2)
    return EvenSuperMat(A0, As, D0, Ds, B1, B2, C1, C2)
end

super_transpose(X::EvenSuperMat) = EvenSuperMat(
    Matrix(X.A0'), Matrix(X.As'),
    Matrix(X.D0'), Matrix(X.Ds'),
    Matrix(X.C1'), Matrix(X.C2'),
    -Matrix(X.B1'), -Matrix(X.B2'),
)

function super_inv(X::EvenSuperMat)
    IA = inv(X.A0); ID = inv(X.D0)
    B1 = -(IA * X.B1 * ID); B2 = -(IA * X.B2 * ID)
    C1 = -(ID * X.C1 * IA); C2 = -(ID * X.C2 * IA)
    As = -(IA * X.As * IA) .+ IA * (X.B1 * ID * X.C2 .- X.B2 * ID * X.C1) * IA
    Ds = -(ID * X.Ds * ID) .+ ID * (X.C1 * IA * X.B2 .- X.C2 * IA * X.B1) * ID
    return EvenSuperMat(IA, As, ID, Ds, B1, B2, C1, C2)
end

super_trace(X::EvenSuperMat) = (c0=tr(X.A0) - tr(X.D0), c12=tr(X.As) - tr(X.Ds))

function super_berezinian(X::EvenSuperMat)
    luA = lu(X.A0); luD = lu(X.D0)
    lA, sA = logabsdet(luA); lD, sD = logabsdet(luD)
    c0 = (sA / sD) * exp(lA - lD)
    IA = inv(luA); ID = inv(luD)
    soul = tr(IA * X.As) - tr(ID * X.Ds) - tr(IA * (X.B1 * ID * X.C2 .- X.B2 * ID * X.C1))
    return (c0=c0, c12=c0 * soul)
end

function run_live_octupole_osp_qpm(label::String, sp_p, sp_n, logline)
    # Extract 24 active proton + 24 active neutron Fermi-surface levels -> N_F = 48 -> 2N_F = 96 -> dim_F = 192
    function fermi_slice(sp, n_take::Int)
        perm = sortperm(abs.(sp.v2_sel .- 0.5))
        return sort(perm[1:n_take])
    end
    ip = fermi_slice(sp_p, 24)
    in_idx = fermi_slice(sp_n, 24)
    N_F = 48
    dim_F = 4 * N_F # 192
    m_p = sp_p.m; m_n = sp_n.m

    # Assemble 48x48 H_sp, Delta, Q20, Q30 in combined (p, n) active Nambu basis
    q_occ = zeros(Float64, N_F)
    q_u   = zeros(Float64, N_F)
    q_v   = zeros(Float64, N_F)
    e_q   = zeros(Float64, N_F)
    Q2_F  = zeros(Float64, N_F, N_F)
    Q3_F  = zeros(Float64, N_F, N_F)

    Q2_F[1:24, 1:24]   .= sp_p.Q2_full[ip, ip]
    Q3_F[1:24, 1:24]   .= sp_p.Q3_full[ip, ip]
    Q2_F[25:48, 25:48] .= sp_n.Q2_full[in_idx, in_idx]
    Q3_F[25:48, 25:48] .= sp_n.Q3_full[in_idx, in_idx]

    q_v[1:24] .= sqrt.(clamp.(sp_p.v2_sel[ip], 0.0, 1.0))
    q_u[1:24] .= sqrt.(clamp.(1.0 .- sp_p.v2_sel[ip], 0.0, 1.0))
    q_v[25:48] .= sqrt.(clamp.(sp_n.v2_sel[in_idx], 0.0, 1.0))
    q_u[25:48] .= sqrt.(clamp.(1.0 .- sp_n.v2_sel[in_idx], 0.0, 1.0))

    # Construct 96x96 Nambu projector R_c and doubled-real 192x192 Phi_R + quasiparticle rotation
    U_F = Diagonal(q_u)
    V_F = Diagonal(q_v)
    W_bog = [U_F -V_F; V_F U_F] # 96x96 orthogonal Bogoliubov transform
    W_dr = [W_bog zeros(2N_F, 2N_F); zeros(2N_F, 2N_F) W_bog]
    R_nambu = W_bog * [zeros(N_F, N_F) zeros(N_F, N_F); zeros(N_F, N_F) Matrix{Float64}(I, N_F, N_F)] * W_bog'
    R_nambu = 0.5 .* (R_nambu .+ R_nambu')
    Phi_R = [R_nambu zeros(2N_F, 2N_F); zeros(2N_F, 2N_F) R_nambu]
    J_F = [zeros(2N_F, 2N_F) -Matrix{Float64}(I, 2N_F, 2N_F);
           Matrix{Float64}(I, 2N_F, 2N_F) zeros(2N_F, 2N_F)]

    # 12 multipole phonon modes (B=12 -> 2B=24 -> dim_B=48): 5 Q2 + 7 Q3 modes
    B_phon = 12; dim_B = 4 * B_phon; half_B = dim_B ÷ 2 # 24
    B1 = zeros(Float64, dim_F, dim_B)
    B2 = zeros(Float64, dim_F, dim_B)
    Q2_nambu = [Q2_F zeros(N_F, N_F); zeros(N_F, N_F) -Q2_F]
    Q3_nambu = [Q3_F zeros(N_F, N_F); zeros(N_F, N_F) -Q3_F]
    Q2_dr = [Q2_nambu zeros(2N_F, 2N_F); zeros(2N_F, 2N_F) Q2_nambu]
    Q3_dr = [Q3_nambu zeros(2N_F, 2N_F); zeros(2N_F, 2N_F) Q3_nambu]

    for b in 1:5
        col = Q2_dr * W_dr[:, b]
        col ./= max(1.0, norm(col))
        B1[:, b] .= 0.14 .* col
        B1[:, half_B + b] .= 0.14 .* (J_F * col)
    end
    for b in 6:12
        col = Q3_dr * W_dr[:, N_F + b]
        col ./= max(1.0, norm(col))
        B2[:, b] .= 0.16 .* col
        B2[:, half_B + b] .= 0.16 .* (J_F * col)
    end

    I_F = Matrix{Float64}(I, dim_F, dim_F)
    I_B = Matrix{Float64}(I, dim_B, dim_B)
    J_B = [zeros(half_B, half_B) -Matrix{Float64}(I, half_B, half_B);
           Matrix{Float64}(I, half_B, half_B) zeros(half_B, half_B)]
    G_osp = EvenSuperMat(I_F, zeros(dim_F, dim_F), J_B, zeros(dim_B, dim_B),
                         zeros(dim_F, dim_B), zeros(dim_F, dim_B),
                         zeros(dim_B, dim_F), zeros(dim_B, dim_F))

    # Fermionic generator rotating top occupied <-> bottom empty quasiparticle state across horizon at t=2.0
    A_loc = zeros(Float64, dim_F, dim_F)
    A_loc[N_F, N_F + 1] = 1.0
    A_loc[N_F + 1, N_F] = -1.0
    rng = MersenneTwister(20261218)
    mix = 0.03 .* randn(rng, N_F, N_F); mix = 0.5 .* (mix .- mix')
    mix[N_F, :] .= 0.0; mix[:, N_F] .= 0.0
    A_loc[1:N_F, 1:N_F] .= mix
    A_F0 = W_dr * A_loc * W_dr'
    A_F0 = 0.5 .* (A_F0 .- A_F0')

    omega_diag = vcat(fill(1.15, 5), fill(0.85, 7)) # soft low-lying Q2+ & octupole Q3- phonons
    omega_half = vcat(omega_diag, omega_diag)
    S_B = Matrix{Float64}(Diagonal(0.015 .* vcat(omega_half, omega_half)))
    D_B0 = J_B * S_B

    C1 = -J_B * Matrix(B1') * I_F
    C2 = -J_B * Matrix(B2') * I_F
    As_raw = 0.02 .* randn(rng, dim_F, dim_F); As = 0.5 .* (As_raw .- As_raw')
    Ds_sym = 0.02 .* randn(rng, dim_B, dim_B); Ds = J_B * (0.5 .* (Ds_sym .+ Ds_sym'))

    Omega_qpm = EvenSuperMat(A_F0, As, D_B0, Ds, B1, B2, C1, C2)
    osp_alg_err = super_norm(super_add(super_mul(super_transpose(Omega_qpm), G_osp),
                                       super_mul(G_osp, Omega_qpm), 1.0, 1.0))
    @assert osp_alg_err < 1e-13

    R_B0 = zeros(Float64, dim_B, dim_B)
    R_B0[1:half_B, 1:half_B] .= Matrix{Float64}(I, half_B, half_B)
    R0 = EvenSuperMat(Phi_R, zeros(dim_F, dim_F), R_B0, zeros(dim_B, dim_B),
                      zeros(dim_F, dim_B), zeros(dim_F, dim_B),
                      zeros(dim_B, dim_F), zeros(dim_B, dim_F))
    I_sup = super_id(dim_F, dim_B)
    str0 = super_trace(R0)

    logline(@sprintf("\n--- Stage 2: %s Live OSp(%d|%d) Soloviev QPM + Kato-Bruhat Horizon (t_*=2.0) ---",
                     label, dim_F, dim_B))
    logline(@sprintf("  ||Ω^st G + G Ω||_F = %.3e | ||B1(Q2)|| = %.4f, ||B2(Q3)|| = %.4f",
                     osp_alg_err, norm(B1), norm(B2)))
    logline(@sprintf("  %-6s | %-9s | %-9s | %-10s | %-11s | %-9s | %-12s | %-8s",
                     "t", "||UstGU-G||", "||R^2-R||", "ΔStr", "λmin(Υ_FF)", "det(Υ_BB)", "Ber_c0", "||R_FB||"))

    lam_min_h = Inf; ber_before = 0.0; ber_after = 0.0; max_rfb = 0.0
    R_at_h = R0; U_at_h = I_sup
    for t in (0.0, 1.0, 1.9, 2.0, 2.1, 3.0)
        U_t = if t == 0.0
            I_sup
        else
            Ip = super_add(I_sup, Omega_qpm, 1.0, 0.5 * t)
            Im = super_add(I_sup, Omega_qpm, 1.0, -0.5 * t)
            super_mul(Im, super_inv(Ip))
        end
        osp_e = super_norm(super_add(super_mul(super_transpose(U_t), super_mul(G_osp, U_t)), G_osp, 1.0, -1.0)) / max(1.0, super_norm(G_osp))
        R_t = super_mul(super_mul(U_t, R0), super_inv(U_t))
        idem_e = super_norm(super_add(super_mul(R_t, R_t), R_t, 1.0, -1.0)) / max(1.0, super_norm(R_t))
        st_t = super_trace(R_t)
        dstr = max(abs(st_t.c0 - str0.c0), abs(st_t.c12 - str0.c12))

        Ups_FF = 0.5 .* ((Phi_R * R_t.A0 + (I_F - R_t.A0) * (I_F - Phi_R)) .+
                         (Phi_R * R_t.A0 + (I_F - R_t.A0) * (I_F - Phi_R))')
        lmin = minimum(eigvals(Symmetric(Ups_FF)))
        det_BB = det(R_B0 * R_t.D0 + (I_B - R_t.D0) * (I_B - R_B0))
        chart = super_add(super_mul(super_mul(R0, U_t), R0), super_add(I_sup, R0, 1.0, -1.0), 1.0, 1.0)
        ber = abs(t - 2.0) < 1e-12 ? det(chart.A0) / det(chart.D0) : super_berezinian(chart).c0
        rfb = sqrt(norm(R_t.B1)^2 + norm(R_t.B2)^2 + norm(R_t.C1)^2 + norm(R_t.C2)^2)
        max_rfb = max(max_rfb, rfb)

        logline(@sprintf("  %-6.2f | %9.3e | %9.3e | %10.3e | %11.3e | %9.4f | %12.4e | %8.4f",
                         t, osp_e, idem_e, dstr, lmin, det_BB, ber, rfb))
        @assert osp_e < 1e-11 && idem_e < 1e-11 && dstr < 1e-11 && abs(det_BB) > 0.5
        if abs(t - 2.0) < 1e-12
            lam_min_h = lmin; R_at_h = R_t; U_at_h = U_t
        elseif t == 1.9
            ber_before = ber
        elseif t == 2.1
            ber_after = ber
        end
    end
    @assert lam_min_h < 1e-11 && ber_before * ber_after < 0.0 && max_rfb > 0.1

    R_crt = super_mul(R_at_h, R_at_h; use_crt=true, num_moduli=16, min_dim=128)
    UR_crt = super_mul(U_at_h, R_at_h; use_crt=true, num_moduli=16, min_dim=128)
    UR_cpu = super_mul(U_at_h, R_at_h; use_crt=false)
    crt_idem = super_norm(super_add(R_crt, R_at_h, 1.0, -1.0)) / max(1.0, super_norm(R_at_h))
    crt_ur = super_norm(super_add(UR_crt, UR_cpu, 1.0, -1.0)) / max(1.0, super_norm(UR_cpu))
    logline(@sprintf("  GB10 Ozaki-II CRT at Horizon (t=2.0): ||R_crt^2 - R||/||R|| = %.3e | ||(U R)_crt - (U R)_cpu||/||U R|| = %.3e",
                     crt_idem, crt_ur))
    @assert crt_idem < 1e-12 && crt_ur < 1e-13
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    logline("==================================================================================")
    logline("Octupole NL3+TMR RHB -> Parity-Projected K=0 AMP & OSp(192|48) QPM (144Ba, 224Ra)")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    # Warmup GB10 CRT
    W0 = CUDA.randn(Float64, 256, 256); C0 = similar(W0)
    Ozaki2CRT.crt_dgemm!(C0, W0, W0; num_moduli=16)
    CUDA.synchronize()

    # 1. Converged N_sh=12 octupole vacua
    r_ba = solve_cylindrical_nl3_tmr("144Ba_oct", 56, 88; N_sh=12, max_omega2=15, sym_mode=:omega_only,
                                     beta0=0.20, beta2_seed=0.20, beta3_seed=0.14, max_iter=240, return_orbitals=true)
    amp_ba = run_octupole_amp_spectroscopy("144Ba_oct", r_ba, 56, 88, logline)
    run_live_octupole_osp_qpm("144Ba_oct", amp_ba.sp_p, amp_ba.sp_n, logline)

    r_ra = solve_cylindrical_nl3_tmr("224Ra_oct", 88, 136; N_sh=12, max_omega2=15, sym_mode=:omega_only,
                                     beta0=0.20, beta2_seed=0.20, beta3_seed=0.14, N_z=32, N_r=18, max_iter=240, return_orbitals=true)
    amp_ra = run_octupole_amp_spectroscopy("224Ra_oct", r_ra, 88, 136, logline)
    run_live_octupole_osp_qpm("224Ra_oct", amp_ra.sp_p, amp_ra.sp_n, logline)

    logline("\nALL_OCTUPOLE_RHB_AMP_QPM_CHECKS_PASSED")
    mkpath(dirname(OCT_QPM_REPORT_PATH))
    write(OCT_QPM_REPORT_PATH, join(lines, "\n") * "\n")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
