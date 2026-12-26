#!/usr/bin/env julia
"""
Klein-Plucker P^5 Chart-Switching, Smooth Volume-Preserving Triaxial Coordinates,
3D Cartesian HO D_{2h} Nilsson + 1D x 1D x 1D Separable TMR RHB on NVIDIA GB10
=================================================================================

Implements and verifies:
  1. Klein-Plucker quadric P^5 chart-switching across a Bruhat horizon det A(t_*) = 0
     without affine Z = B A^{-1} singularity, SO(3,3) split bilinear form preservation,
     and isotropic alpha-plane nullity.
  2. Exact 1D x 1D x 1D Cartesian Talmi-Moshinsky Tian-Ma-Ring separable pairing
     (G_TMR = 728.0 MeV fm^3, a = 0.644 fm, zero cutoff), verified against 3D spherical
     0s overlap and 0p rotational-invariant trace to < 1e-13.
  3. 3D triaxial Cartesian HO |n_x, n_y, n_z> Nilsson + D_{2h} (Pi, S_z) block-diagonal
     1D x 1D x 1D TMR RHB sweep on 64Ge (Z=32, N=32) at beta=0 (spherical pole test) and
     beta=0.22, gamma in {0, 15, 30, 45, 60} deg, plus D_{2h} Krein-Cayley & GB10 CRT bench.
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
const M_NUC = 939.0
const G_TMR = 728.0
const A_TMR = 0.644
const TRI_REPORT_PATH = joinpath(@__DIR__, "runs", "triaxial_klein_plucker_tmr_report.txt")

# ---------------------------------------------------------------------------
# 1. Klein-Plucker P^5 Quadric & Bruhat Chart-Switching Suite
# ---------------------------------------------------------------------------

function plucker_coords(u::Vector{Float64}, v::Vector{Float64})
    return [
        u[1] * v[2] - u[2] * v[1], # p12 = det(A)
        u[1] * v[3] - u[3] * v[1], # p13
        u[1] * v[4] - u[4] * v[1], # p14
        u[2] * v[3] - u[3] * v[2], # p23
        u[2] * v[4] - u[4] * v[2], # p24
        u[3] * v[4] - u[4] * v[3], # p34 = det(B)
    ]
end

plucker_bilin(x::Vector{Float64}, y::Vector{Float64}) =
    x[1] * y[6] - x[2] * y[5] + x[3] * y[4] + x[4] * y[3] - x[5] * y[2] + x[6] * y[1]

function run_klein_plucker_suite(logline)
    logline("\n1. Klein-Plucker P^5 Chart-Switching Across Bruhat Horizon (t_* = pi/2):")
    logline(@sprintf("   %-7s | %-10s | %-10s | %-10s | %-10s | %-10s",
                     "t/pi", "p12=detA", "p34=detB", "||B*A⁻¹||₂", "||A*B⁻¹||₂", "|Quadric|"))

    max_q_err = 0.0
    max_norm_err = 0.0
    min_abs_p12 = Inf
    max_aff_inv = 0.0
    max_sw_inv = 0.0

    for f in (0.0, 0.25, 0.45, 0.499, 0.5, 0.501, 0.75, 1.0)
        t = f * pi
        A = [cos(t)  0.25 * sin(t);
             0.0     1.0]
        B = [sin(t)  0.35 * cos(t);
             -0.25 * sin(t)  0.65]
        U = vcat(A, B)
        p = plucker_coords(U[:, 1], U[:, 2])
        pn = p ./ norm(p)
        q_err = abs(pn[1] * pn[6] - pn[2] * pn[5] + pn[3] * pn[4])
        max_q_err = max(max_q_err, q_err)
        max_norm_err = max(max_norm_err, abs(norm(pn) - 1.0))

        aff_norm = abs(det(A)) < 1e-14 ? Inf : opnorm(B / A, 2)
        sw_norm  = abs(det(B)) < 1e-14 ? Inf : opnorm(A / B, 2)
        if 0.2 <= f <= 0.8
            max_sw_inv = max(max_sw_inv, sw_norm)
        end
        if f == 0.5
            min_abs_p12 = abs(p[1])
            max_aff_inv = aff_norm
        end
        logline(@sprintf("   %-7.3f | %+10.3e | %+10.3e | %10.3e | %10.3e | %10.3e",
                         f, p[1], p[6], aff_norm, sw_norm, q_err))
    end

    # Test SL(4, R) -> SO(3, 3) split bilinear invariance & alpha-plane isotropic sheet
    rng = MersenneTwister(20261218)
    X_sl = randn(rng, 4, 4); X_sl = X_sl - (tr(X_sl) / 4.0) * I
    M_sl = exp(0.35 .* X_sl)
    @assert abs(det(M_sl) - 1.0) < 1e-13
    u = randn(rng, 4); v = randn(rng, 4); w = randn(rng, 4)
    p1 = plucker_coords(u, v); p2 = plucker_coords(u, w)
    Mp1 = plucker_coords(M_sl * u, M_sl * v); Mp2 = plucker_coords(M_sl * u, M_sl * w)
    alpha_null = abs(plucker_bilin(p1, p2))
    so33_err = abs(plucker_bilin(Mp1, Mp2) - plucker_bilin(p1, p2))
    z = randn(rng, 4)
    py2 = plucker_coords(w, z); Mpy2 = plucker_coords(M_sl * w, M_sl * z)
    so33_gen_err = abs(plucker_bilin(Mp1, Mpy2) - plucker_bilin(p1, py2))

    logline(@sprintf("   SO(3,3) split-form err=%.2e | alpha-sheet isotropic=%.2e | max chart-switch ||AB⁻¹||₂=%.4f",
                     so33_gen_err, alpha_null, max_sw_inv))
    @assert max_q_err < 1e-15 && max_norm_err < 1e-15
    @assert min_abs_p12 < 1e-15 && isinf(max_aff_inv) && max_sw_inv < 10.0
    @assert alpha_null < 1e-14 && so33_gen_err < 1e-14 && so33_err < 1e-14
end

# ---------------------------------------------------------------------------
# 2. Exact 1D Gauss-Hermite TMR Pairing Tables Along Principal Axes (x, y, z)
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

function verify_cartesian_1d1d1d_tmr(logline)
    b = 2.1
    W1 = build_1d_tmr_table(4, b; a=A_TMR)
    ar2 = (A_TMR / b)^2
    W_sph_0 = (2.0 * pi * b * b)^(-0.75) * (1.0 + ar2)^(-1.5)
    s_err = abs(W1[1, 1, 1]^3 - W_sph_0)

    # Exact 3D Cartesian 0p trace check on {px=(1,0,0), py=(0,1,0), pz=(0,0,1)}
    P0 = W_sph_0
    P1 = W_sph_0 * sqrt(1.5) * (1.0 - ar2) / (1.0 + ar2)
    V_sph_p = (P0^2 / 2.0 + P1^2 / 2.0)

    # Sum over CM quanta (Nx, Ny, Nz)
    Ncm = size(W1, 1)
    V_cart = zeros(Float64, 3, 3)
    dirs = ((2, 1, 1), (1, 2, 1), (1, 1, 2))
    for Nx in 1:Ncm, Ny in 1:Ncm, Nz in 1:Ncm
        v = [W1[Nx, d[1], d[1]] * W1[Ny, d[2], d[2]] * W1[Nz, d[3], d[3]] for d in dirs]
        V_cart .+= v * v'
    end
    p_err = norm(V_cart * ones(3) .- V_sph_p)
    logline(@sprintf("\n2. 1D x 1D x 1D Cartesian TMR Check: s_err=%.2e | p_trace_err=%.2e", s_err, p_err))
    @assert s_err < 1e-13 && p_err < 1e-13
end

# ---------------------------------------------------------------------------
# 3. 3D Triaxial Cartesian HO Nilsson + D_{2h} Blocks + 1D x 1D x 1D TMR RHB
# ---------------------------------------------------------------------------

struct CartOrbital
    nx::Int
    ny::Int
    nz::Int
    spin::Int  # +1 (up) or -1 (dn)
    pi_tot::Int # (-1)^(nx+ny+nz) in {+1, -1}
    sz_sig::Int # (-1)^(nx+ny) * spin in {+1, -1}  (exact D_{2h} simplex!)
end

function build_triaxial_nilsson_hamiltonian(N_sh::Int, A_mass::Int, beta::Float64, gamma_deg::Float64)
    hw0 = 41.0 * A_mass^(-1.0 / 3.0)
    gam = deg2rad(gamma_deg)
    fac = sqrt(5.0 / (4.0 * pi)) * beta
    hwx = hw0 * exp(-fac * cos(gam - 2.0 * pi / 3.0))
    hwy = hw0 * exp(-fac * cos(gam - 4.0 * pi / 3.0))
    hwz = hw0 * exp(-fac * cos(gam))
    vol_err = abs((hwx * hwy * hwz) - hw0^3) / (hw0^3)
    @assert vol_err < 1e-14 "Volume preservation err=$vol_err"

    bx = HBC / sqrt(M_NUC * hwx)
    by = HBC / sqrt(M_NUC * hwy)
    bz = HBC / sqrt(M_NUC * hwz)

    # Enumerate 3D stretched Cartesian HO spin-orbitals |nx, ny, nz, spin> for N <= N_sh
    orbs = CartOrbital[]
    spatial = Tuple{Int, Int, Int}[]
    for N in 0:N_sh
        for nx in 0:N, ny in 0:(N - nx)
            nz = N - nx - ny
            push!(spatial, (nx, ny, nz))
            pt = iseven(N) ? 1 : -1
            for sp in (1, -1)
                sz = (iseven(nx + ny) ? 1 : -1) * sp
                push!(orbs, CartOrbital(nx, ny, nz, sp, pt, sz))
            end
        end
    end
    n_sp = length(spatial)
    n_tot = length(orbs)
    sp_idx = Dict(s => i for (i, s) in enumerate(spatial))

    # Build stretched real-skew operators Lx_til = i L_x, Ly_til = i L_y, Lz_til = i L_z on spatial space
    # where (a_2^\dagger a_3 - a_3^\dagger a_2) |n> flips signs cleanly -> L_k = -i L_k_til
    Lx = zeros(ComplexF64, n_sp, n_sp)
    Ly = zeros(ComplexF64, n_sp, n_sp)
    Lz = zeros(ComplexF64, n_sp, n_sp)
    for (i, (nx, ny, nz)) in enumerate(spatial)
        # a_y^\dagger a_z - a_z^\dagger a_y
        if nz > 0
            j = sp_idx[(nx, ny + 1, nz - 1)]
            Lx[j, i] += -im * sqrt(Float64((ny + 1) * nz))
        end
        if ny > 0
            j = sp_idx[(nx, ny - 1, nz + 1)]
            Lx[j, i] -= -im * sqrt(Float64(ny * (nz + 1)))
        end
        # a_z^\dagger a_x - a_x^\dagger a_z
        if nx > 0
            j = sp_idx[(nx - 1, ny, nz + 1)]
            Ly[j, i] += -im * sqrt(Float64((nz + 1) * nx))
        end
        if nz > 0
            j = sp_idx[(nx + 1, ny, nz - 1)]
            Ly[j, i] -= -im * sqrt(Float64(nz * (nx + 1)))
        end
        # a_x^\dagger a_y - a_y^\dagger a_x
        if ny > 0
            j = sp_idx[(nx + 1, ny - 1, nz)]
            Lz[j, i] += -im * sqrt(Float64((nx + 1) * ny))
        end
        if nx > 0
            j = sp_idx[(nx - 1, ny + 1, nz)]
            Lz[j, i] -= -im * sqrt(Float64(nx * (ny + 1)))
        end
    end
    @assert norm(Lx - Lx') < 1e-13 && norm(Ly - Ly') < 1e-13 && norm(Lz - Lz') < 1e-13
    @assert norm((Lx * Ly - Ly * Lx) - im .* Lz) < 1e-12
    L2 = real.(Lx * Lx .+ Ly * Ly .+ Lz * Lz)
    @assert norm(L2 - L2') < 1e-12

    # Build spin-orbitals H_full = sum_k hwk (nk + 1/2) - 2 kappa hw0 (l . s) - mu kappa hw0 (l^2 - N(N+3)/2)
    # Standard pf/sdg Nilsson parameters: kappa = 0.065, mu = 0.35
    kap = 0.065; mu_n = 0.35
    sig_x = [0.0 + 0im 1.0 + 0im; 1.0 + 0im 0.0 + 0im]
    sig_y = [0.0 + 0im -im; im 0.0 + 0im]
    sig_z = [1.0 + 0im 0.0 + 0im; 0.0 + 0im -1.0 + 0im]

    H_full = zeros(ComplexF64, n_tot, n_tot)
    for a in 1:n_tot, b in 1:n_tot
        oa = orbs[a]; ob = orbs[b]
        ia = (a - 1) ÷ 2 + 1; ib = (b - 1) ÷ 2 + 1
        sa = oa.spin == 1 ? 1 : 2; sb = ob.spin == 1 ? 1 : 2
        val = 0.0 + 0.0im
        if a == b
            N = oa.nx + oa.ny + oa.nz
            val += hwx * (oa.nx + 0.5) + hwy * (oa.ny + 0.5) + hwz * (oa.nz + 0.5)
            val += kap * hw0 * mu_n * (0.5 * N * (N + 3))
        end
        # - 2 * kap * hw0 * (0.5 * l . sigma) = - kap * hw0 * (l . sigma)
        val -= kap * hw0 * (Lx[ia, ib] * sig_x[sa, sb] + Ly[ia, ib] * sig_y[sa, sb] + Lz[ia, ib] * sig_z[sa, sb])
        if sa == sb
            val -= kap * hw0 * mu_n * L2[ia, ib]
        end
        H_full[a, b] = val
    end
    H_full = 0.5 .* (H_full .+ H_full')

    # Verify EXACT 4-sector D_{2h} (pi_tot, sz_sig) block-diagonal separation
    sym_leak = 0.0
    for a in 1:n_tot, b in 1:n_tot
        if orbs[a].pi_tot != orbs[b].pi_tot || orbs[a].sz_sig != orbs[b].sz_sig
            sym_leak = max(sym_leak, abs(H_full[a, b]))
        end
    end
    @assert sym_leak == 0.0 "D_{2h} block leakage=$sym_leak"

    # Extract two independent Kramers sectors (sz_sig = +1 with pi_tot = +1, -1)
    idx_p = findall(o -> o.sz_sig == 1 && o.pi_tot == 1, orbs)
    idx_m = findall(o -> o.sz_sig == 1 && o.pi_tot == -1, orbs)
    eigs = Float64[]
    vecs = Vector{Vector{ComplexF64}}()
    orb_lists = Vector{Vector{CartOrbital}}()

    for idx_blk in (idx_p, idx_m)
        H_b = H_full[idx_blk, idx_blk]
        F = eigen(Hermitian(H_b))
        blk_orbs = orbs[idx_blk]
        for k in eachindex(F.values)
            push!(eigs, F.values[k])
            push!(vecs, F.vectors[:, k])
            push!(orb_lists, blk_orbs)
        end
    end

    # Hill-Wheeler smooth polynomial quadrupole invariant on (hwx, hwy, hwz)
    Q0 = 2.0 * hwz - hwx - hwy
    Q2 = hwx - hwy
    poly_inv = Q0^2 + 3.0 * Q2^2

    return (
        hw0=hw0, hwx=hwx, hwy=hwy, hwz=hwz, vol_err=vol_err,
        bx=bx, by=by, bz=bz,
        H_full=H_full, orbs=orbs, n_tot=n_tot, sym_leak=sym_leak,
        eigs=eigs, vecs=vecs, orb_lists=orb_lists, poly_inv=poly_inv,
    )
end

function build_3d_cartesian_tmr_wmat(N_sh::Int, bx::Float64, by::Float64, bz::Float64,
                                     vecs::Vector{Vector{ComplexF64}},
                                     orb_lists::Vector{Vector{CartOrbital}})
    Wx = build_1d_tmr_table(N_sh, bx; a=A_TMR)
    Wy = build_1d_tmr_table(N_sh, by; a=A_TMR)
    Wz = build_1d_tmr_table(N_sh, bz; a=A_TMR)
    Ncm = 2 * N_sh + 1
    modes = Tuple{Int, Int, Int}[]
    for Nx in 0:(Ncm - 1), Ny in 0:(Ncm - 1), Nz in 0:(Ncm - 1)
        if Nx + Ny + Nz <= 2 * N_sh
            push!(modes, (Nx, Ny, Nz))
        end
    end
    nmodes = length(modes)
    n_orb = length(vecs)
    W_mat = zeros(Float64, nmodes, n_orb)

    @inbounds for alpha in 1:n_orb
        c = vecs[alpha]
        blko = orb_lists[alpha]
        nb = length(c)
        # Contract Re(conj(c_i) * c_j) for matching spins s_i == s_j
        for j in 1:nb
            oj = blko[j]; cj = c[j]
            for i in 1:nb
                oi = blko[i]
                oi.spin == oj.spin || continue
                w_ij = real(conj(c[i]) * cj)
                abs(w_ij) < 1e-15 && continue
                max_nx = oi.nx + oj.nx; max_ny = oi.ny + oj.ny; max_nz = oi.nz + oj.nz
                for (m, (Nx, Ny, Nz)) in enumerate(modes)
                    if Nx <= max_nx && Ny <= max_ny && Nz <= max_nz
                        W_mat[m, alpha] += w_ij * Wx[Nx + 1, oi.nx + 1, oj.nx + 1] *
                                                  Wy[Ny + 1, oi.ny + 1, oj.ny + 1] *
                                                  Wz[Nz + 1, oi.nz + 1, oj.nz + 1]
                    end
                end
            end
        end
    end
    return W_mat
end

function solve_tmr_bcs(energies::Vector{Float64}, W_mat::Matrix{Float64}, target_num::Int)
    n_lev = length(energies)
    order = sortperm(energies)
    cum = 0.0; fermi_e = energies[order[1]]
    for idx in order
        cum += 2.0
        if cum >= target_num; fermi_e = energies[idx]; break; end
    end
    deltas = [abs(energies[i] - fermi_e) <= 10.0 ? 1.2 : 0.05 for i in 1:n_lev]
    v2 = zeros(Float64, n_lev); uv = zeros(Float64, n_lev)
    lam = fermi_e
    lo_b = minimum(energies) - 25.0; hi_b = maximum(energies) + 25.0

    for it in 1:160
        lo, hi = lo_b, hi_b
        for _ in 1:65
            mid = 0.5 * (lo + hi)
            num = 0.0
            @inbounds for i in 1:n_lev
                de = energies[i] - mid; Eqp = hypot(de, deltas[i])
                num += 2.0 * (Eqp > 1e-14 ? 0.5 * (1.0 - de / Eqp) : (de < 0.0 ? 1.0 : 0.0))
            end
            if num < target_num; lo = mid; else; hi = mid; end
        end
        lam = 0.5 * (lo + hi)
        @inbounds for i in 1:n_lev
            de = energies[i] - lam; di = deltas[i]; Eqp = hypot(de, di)
            v2[i] = Eqp > 1e-14 ? 0.5 * (1.0 - de / Eqp) : (de < 0.0 ? 1.0 : 0.0)
            uv[i] = Eqp > 1e-14 ? 0.5 * (di / Eqp) : 0.0
        end
        new_d = W_mat' * (G_TMR .* (W_mat * uv))
        err = maximum(abs, new_d .- deltas)
        @. deltas = 0.7 * new_d + 0.3 * deltas
        if maximum(abs, deltas) < 1e-7 && it > 25
            fill!(deltas, 0.0); fill!(uv, 0.0); fill!(v2, 0.0)
            rem = Float64(target_num)
            for idx in order
                tk = min(rem, 2.0); v2[idx] = 0.5 * tk; rem -= tk; rem <= 0.0 && break
            end
            break
        end
        err < 1e-10 && break
    end

    uv_sum = 0.0; gap_num = 0.0; e_pair = 0.0; e_sp = 0.0
    @inbounds for i in 1:n_lev
        e_sp += 2.0 * v2[i] * energies[i]
        uv_sum += uv[i]
        gap_num += uv[i] * deltas[i]
        e_pair -= uv[i] * deltas[i]
    end
    avg_gap = uv_sum > 1e-8 ? (gap_num / uv_sum) : 0.0
    return (e_tot=e_sp + e_pair, avg_gap=avg_gap, e_pair=e_pair, occs=v2)
end

function run_d2h_gb10_crt_bench(H_full::Matrix{ComplexF64}, logline)
    # Convert full D_{2h} Nilsson Hamiltonian to doubled-real matrix, run unitary Cayley
    # natural-gradient check + GB10 Ozaki-II CRT vs cuBLAS FP64 throughput at dim = 512, 1024
    H_dr = [real.(H_full) -imag.(H_full); imag.(H_full) real.(H_full)]
    H_dr = 0.5 .* (H_dr .+ H_dr')
    D = size(H_dr, 1)
    F = eigen(Symmetric(H_dr))
    V0 = F.vectors[:, 1:64] # Z+N=64
    R0 = 0.5 .* (V0 * V0' .+ (V0 * V0')')
    Om = 0.02 .* (R0 * H_dr - H_dr * R0)
    C = (Matrix{Float64}(I, D, D) .- 0.5 .* Om) \ (Matrix{Float64}(I, D, D) .+ 0.5 .* Om)
    R1_cpu = C * R0 * C'
    cay_err = norm(C' * C - I)
    idem_err = norm(R1_cpu * R1_cpu - R1_cpu)

    logline(@sprintf("\n4. D_{2h} Block Contraction GB10 Ozaki-II CRT Benchmark (full D=%d -> Cayley orth=%.2e, idem=%.2e):",
                     D, cay_err, idem_err))
    logline(@sprintf("   %-8s | %8s | %8s | %7s | %10s | %12s",
                     "Dim", "CRT (ms)", "FP64(ms)", "Speedup", "CRT TFLOPS", "Rel Diff"))
    @assert cay_err < 1e-13 && idem_err < 1e-13

    for d in (512, 1024)
        Ag = CUDA.randn(Float64, d, d) ./ sqrt(Float64(d))
        Hg = 0.5 .* (Ag .+ Ag')
        Rg = CUDA.randn(Float64, d, d) ./ sqrt(Float64(d))
        Rg = 0.5 .* (Rg .+ Rg')
        C1 = CUDA.zeros(Float64, d, d); C2 = CUDA.zeros(Float64, d, d)
        O_crt = CUDA.zeros(Float64, d, d); O_fp = CUDA.zeros(Float64, d, d)

        function step!(Out, fn!)
            fn!(C1, Hg, Rg); fn!(C2, Rg, Hg)
            @. Out = C1 - C2
        end
        crt_f = (Out, A, B) -> Ozaki2CRT.crt_dgemm!(Out, A, B; num_moduli=15)
        fp_f  = (Out, A, B) -> mul!(Out, A, B)
        step!(O_crt, crt_f); step!(O_fp, fp_f); CUDA.synchronize()
        rel = norm(O_crt .- O_fp) / max(norm(O_fp), 1e-30)
        @assert rel < 1e-13

        nrep = d == 512 ? 25 : 12
        t0 = time_ns(); for _ in 1:nrep; step!(O_crt, crt_f); end; CUDA.synchronize(); dt_c = (time_ns() - t0) * 1e-9 / nrep
        t1 = time_ns(); for _ in 1:nrep; step!(O_fp, fp_f); end; CUDA.synchronize(); dt_f = (time_ns() - t1) * 1e-9 / nrep
        tflops = (2.0 * 2.0 * Float64(d)^3 / dt_c) * 1e-12
        logline(@sprintf("   %-8d | %8.3f | %8.3f | %6.2fx | %10.2f | %12.2e",
                         d, dt_c * 1e3, dt_f * 1e3, dt_f / dt_c, tflops, rel))
    end
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("==================================================================================")
    logline("Klein-Plucker P^5 Chart-Switching & 3D Triaxial Cartesian 1Dx1Dx1D TMR on GB10")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    W = CUDA.randn(Float64, 512, 512); C = similar(W)
    Ozaki2CRT.crt_dgemm!(C, W, W; num_moduli=15); CUDA.synchronize()

    run_klein_plucker_suite(logline)
    verify_cartesian_1d1d1d_tmr(logline)

    logline("\n3. 3D Triaxial Cartesian HO (N_sh=5, 4 D_{2h} blocks) + 1Dx1Dx1D TMR Sweep on 64Ge (Z=32, N=32):")
    logline(@sprintf("   %-8s | %-7s | %-9s | %-9s | %-9s | %-11s | %-11s | %-11s | %-8s",
                     "beta", "gam(deg)", "ωx/ωy/ωz", "E_p+n(MeV)", "Δp/Δn(MeV)", "PolyInv", "VolErr", "SymLeak", "N_orb"))

    sweep = [(0.00, 0.0), (0.22, 0.0), (0.22, 15.0), (0.22, 30.0), (0.22, 45.0), (0.22, 60.0)]
    last_H = zeros(ComplexF64, 1, 1)
    for (bet, gam) in sweep
        nil = build_triaxial_nilsson_hamiltonian(5, 64, bet, gam)
        W_mat = build_3d_cartesian_tmr_wmat(5, nil.bx, nil.by, nil.bz, nil.vecs, nil.orb_lists)
        bcs_p = solve_tmr_bcs(nil.eigs, W_mat, 32)
        bcs_n = solve_tmr_bcs(nil.eigs, W_mat, 32)
        e_tot = bcs_p.e_tot + bcs_n.e_tot
        logline(@sprintf("   %-8.2f | %-7.1f | %4.2f/%4.2f/%4.2f | %9.3f | %4.3f/%4.3f | %11.3e | %11.3e | %11.2e | %-8d",
                         bet, gam, nil.hwx, nil.hwy, nil.hwz, e_tot,
                         bcs_p.avg_gap, bcs_n.avg_gap, nil.poly_inv, nil.vol_err, nil.sym_leak, length(nil.eigs)))
        @assert nil.sym_leak == 0.0 && nil.vol_err < 1e-14
        @assert bcs_p.avg_gap > 0.2 && bcs_n.avg_gap > 0.2
        if bet == 0.0
            @assert nil.poly_inv < 1e-24
        else
            @assert nil.poly_inv > 0.1
        end
        last_H = nil.H_full
    end

    run_d2h_gb10_crt_bench(last_H, logline)

    logline("\nALL_TRIAXIAL_KLEIN_PLUCKER_TMR_GB10_PASSED")
    mkpath(dirname(TRI_REPORT_PATH))
    write(TRI_REPORT_PATH, join(lines, "\n") * "\n")
end

main()
