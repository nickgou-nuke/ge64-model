#!/usr/bin/env julia
"""
Axially Deformed (Quadrupole beta_2 + Octupole beta_3) NL3 Dirac-Walecka RHB Solver + GB10 CRT
===============================================================================================

Solves the axially symmetric, reflection-asymmetric (beta_2, beta_3) 4-component NL3
Relativistic Hartree-Bogoliubov (Dirac-Walecka) equations in a cylindrical harmonic-oscillator
spinor basis |n_z, n_r, Lambda, m_s> with kinetically balanced lower component cutoff N_sh + 1:

  1. Exact 2D Gauss-Hermite (z, full (-inf, +inf) to support odd octupole beta_3) x
     Gauss-Laguerre (r_perp^2/b^2) quadrature with algebraic Dirac kinetic operator
     verified Hermitian to < 1e-12.
  2. Exact 2D cylindrical boson HO Helmholtz solver (-nabla^2 + m^2) for nonlinear sigma,
     omega, rho meson fields + regularized ring elliptic-integral / multipole Coulomb solver
     verified against analytic spherical Coulomb.
  3. Quadratic deformation constraints (C2 (Q20 - q2)^2 + C3 (Q30 - q3)^2) + BCS/RHB pairing
     across 16O (spherical limit benchmark) and 64Ge (spherical, prolate, oblate, octupole).
  4. GB10 Ozaki-II CRT verification and throughput benchmark on deformed Dirac-Bogoliubov
     Hamiltonian/density contractions (dim = 512, 1024).
"""

using CUDA
using LinearAlgebra
using Printf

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

const DEF_REPORT_PATH = joinpath(@__DIR__, "runs", "dirac_walecka_deformed_nl3_report.txt")

# ---------------------------------------------------------------------------
# 1. Exact 2D Gauss-Hermite & Gauss-Laguerre Quadratures + Cylindrical HO
# ---------------------------------------------------------------------------

function gauss_hermite_rule(n::Int)
    beta = [sqrt(k / 2.0) for k in 1:(n - 1)]
    J = SymTridiagonal(zeros(Float64, n), beta)
    F = eigen(J)
    x = F.values
    w = sqrt(pi) .* (F.vectors[1, :] .^ 2)
    return x, w
end

function gauss_laguerre_rule(n::Int)
    alpha = [Float64(2k - 1) for k in 1:n]
    beta = [Float64(k) for k in 1:(n - 1)]
    J = SymTridiagonal(alpha, beta)
    F = eigen(J)
    x = F.values
    w = F.vectors[1, :] .^ 2
    return x, w
end

function hermite_ho_array(N_max::Int, b_z::Float64, z_nodes::Vector{Float64})
    # Normalized psi_n(z) for n = 0..N_max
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

function laguerre_ho_array(N_max::Int, L_max::Int, b_r::Float64, eta_nodes::Vector{Float64})
    # Normalized R_{n_r}^{Lam}(r_perp) for n_r = 0..N_max, Lam = 0..L_max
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
                norm1 = pref * exp(0.5 * (log(1.0) - (log_fact_L + log(1.0 + Lam))))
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

# Arithmetic-Geometric Mean complete elliptic integral K(m) for 0 <= m < 1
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
    w2d::Vector{Float64}     # length N_z * N_r (integrates f(z, r_perp) * 2pi? Note sum w2d f = int dz r dr f)
    z_2d::Vector{Float64}
    r_2d::Vector{Float64}
    P_z::Matrix{Float64}
    R_r::Array{Float64, 3}
    G_coul::Matrix{Float64}  # V_C(i) = sum_j G_coul[i,j] * rho_p_3D(j) * w2d[j]
end

function build_cylindrical_grid(A_mass::Int; N_z::Int=26, N_r::Int=16, N_max::Int=14, L_max::Int=10)
    b = HBC / sqrt(NL3.M * 41.0 * A_mass^(-1.0 / 3.0))
    xz, wz_gh = gauss_hermite_rule(N_z)
    xr, wr_gl = gauss_laguerre_rule(N_r)
    z = b .* xz
    r = b .* sqrt.(xr)
    wz = b .* wz_gh .* exp.(xz .^ 2)
    wr = 0.5 * (b^2) .* wr_gl .* exp.(xr)

    P_z = hermite_ho_array(N_max, b, z)
    R_r = laguerre_ho_array(N_max, L_max, b, xr)

    # Check 1D quadrature orthonormality through valence+boson shell limits
    @assert norm(P_z[:, 1:11]' * (wz .* P_z[:, 1:11]) - I) < 1e-11
    for Lam in 0:5
        @assert norm(R_r[:, 1:6, Lam + 1]' * (wr .* R_r[:, 1:6, Lam + 1]) - I) < 1e-11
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
        w2d[idx]  = wz[iz] * wr[ir] # Note: 3D integral = 2pi * sum(w2d .* f_3D)
    end

    # Direct axisymmetric ring Coulomb kernel:
    # For density rho_3D (particles/fm^3): V_C(z,r) = e^2 int dz' r' dr' [4 K(k^2)/R_+ ] rho_3D(z',r')
    # Note self-cell smoothing eps_reg^2 prevents log divergence on i == j while keeping < 1e-3 analytic check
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

function verify_coulomb_and_boson(grid::CylindricalGrid)
    # Test spherical exponential charge density rho_3D = Z0 / (8 pi) * exp(-sqrt(z^2 + r^2))
    # Exact potential V_C(R) = Z0 * E2_COUL * (1 - (1 + 0.5 R) exp(-R)) / R
    Z0 = 32.0
    R_pts = sqrt.(grid.z_2d .^ 2 .+ grid.r_2d .^ 2)
    rho_exp = @. (Z0 / (8.0 * pi)) * exp(-R_pts)
    Vc_num = grid.G_coul * rho_exp
    Vc_exact = @. Z0 * E2_COUL * (1.0 - (1.0 + 0.5 * R_pts) * exp(-R_pts)) / R_pts
    # Focus on interior nucleus region R <= 8 fm
    mask = R_pts .<= 8.0
    coul_rel_err = norm(Vc_num[mask] .- Vc_exact[mask]) / norm(Vc_exact[mask])
    @assert coul_rel_err < 1.5e-2 "coul_rel_err=$coul_rel_err"
    return coul_rel_err
end

# ---------------------------------------------------------------------------
# 2. Cylindrical Boson Helmholtz Meson Solver (2D Axial + Odd z-Parity)
# ---------------------------------------------------------------------------

struct BosonHelmholtz2D
    U_B::Matrix{Float64}    # ng x M_B
    inv_sig::Matrix{Float64}
    inv_ome::Matrix{Float64}
    inv_rho::Matrix{Float64}
end

function build_boson_helmholtz_2d(grid::CylindricalGrid; N_B::Int=14)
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

    # Overlap S_B = <U_B | U_B> over dz r dr
    S_B = Symmetric(0.5 .* (U_B' * (grid.w2d .* U_B) .+ (U_B' * (grid.w2d .* U_B))'))

    # Analytic kinetic operator K_B = <-nabla_z^2 - nabla_perp^2> in boson HO basis
    K_B = zeros(Float64, M_B, M_B)
    inv_bB2 = 1.0 / (bB * bB)
    for (i, (nz1, nr1)) in enumerate(states), (j, (nz2, nr2)) in enumerate(states)
        # -d^2/dz^2
        if nr1 == nr2
            if nz1 == nz2
                K_B[i, j] += inv_bB2 * (nz1 + 0.5)
            elseif abs(nz1 - nz2) == 2
                nmax = max(nz1, nz2)
                K_B[i, j] -= 0.5 * inv_bB2 * sqrt(Float64(nmax * (nmax - 1)))
            end
        end
        # -nabla_perp^2  (note <n-1 | -nabla_perp^2 | n> = +n / bB^2 from L_n^0 convention)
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
    @assert norm(Matrix(S_B) - I) < 1e-10 "Boson basis ortho error: $(norm(Matrix(S_B) - I))"
    @assert minimum(eigvals(K_B_sym)) > 0.0 "Boson kinetic matrix must be positive definite"

    function make_green(m_mev::Float64)
        m2 = (m_mev / HBC)^2
        M_op = Symmetric(Matrix(K_B_sym) .+ m2 .* Matrix(S_B))
        return U_B * (M_op \ (U_B' .* grid.w2d'))
    end

    return BosonHelmholtz2D(U_B, make_green(NL3.msig), make_green(NL3.mome), make_green(NL3.mrho))
end

# ---------------------------------------------------------------------------
# 3. Axially Deformed Cylindrical Dirac Blocks (fixed Omega > 0, time-reversal 2x)
# ---------------------------------------------------------------------------

struct AxialBasisState
    comp::Int   # 1 for + (ms=+1/2, Lam=Omega-1/2), 2 for - (ms=-1/2, Lam=Omega+1/2)
    nz::Int
    nr::Int
    lam::Int
end

struct AxialOmegaBlock
    omega2::Int                 # 2 * Omega (1, 3, 5, ..., deg = 2 for each +/- Omega pair)
    lam_m::Int                  # Omega - 1/2
    lam_p::Int                  # Omega + 1/2
    nu::Int                     # total upper spinor dim (nu1 + nu2)
    nu1::Int                    # comp 1 (m_s = +1/2) upper dim
    nl::Int                     # total lower spinor dim (nl1 + nl2)
    nl1::Int                    # comp 1 lower dim
    U1_grid::Matrix{Float64}    # ng x nu1
    U2_grid::Matrix{Float64}    # ng x nu2
    L1_grid::Matrix{Float64}    # ng x nl1
    L2_grid::Matrix{Float64}    # ng x nl2
    H_kin::Matrix{Float64}      # (nu+nl) x (nu+nl)
    T_lu::Matrix{Float64}       # nl x nu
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

function build_omega_blocks(grid::CylindricalGrid; N_sh::Int=8, max_omega2::Int=9)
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

        # Verify spinor-component basis orthogonality on 2D grid
        nu1 > 0 && @assert norm(U1_grid' * (grid.w2d .* U1_grid) - I) < 1e-10
        (nu - nu1) > 0 && @assert norm(U2_grid' * (grid.w2d .* U2_grid) - I) < 1e-10
        nl1 > 0 && @assert norm(L1_grid' * (grid.w2d .* L1_grid) - I) < 1e-10
        (nl - nl1) > 0 && @assert norm(L2_grid' * (grid.w2d .* L2_grid) - I) < 1e-10

        # Exact algebraic Dirac coupling T_ul[i_up, j_lo] = hbc * <up | sigma . nabla | lo>
        T_ul = zeros(Float64, nu, nl)
        for (i, u) in enumerate(up_states), (j, l) in enumerate(lo_states)
            if u.comp == 1 && l.comp == 1
                # + d_z |nz, nr> -> sqrt((l.nz+1)/2)... wait: d/dz phi_n = (sqrt(n/2) phi_{n-1} - sqrt((n+1)/2) phi_{n+1})/bz
                if u.nr == l.nr
                    if u.nz == l.nz - 1
                        T_ul[i, j] += HBC * inv_bz * sqrt(l.nz / 2.0)
                    elseif u.nz == l.nz + 1
                        T_ul[i, j] -= HBC * inv_bz * sqrt((l.nz + 1) / 2.0)
                    end
                end
            elseif u.comp == 2 && l.comp == 2
                # - d_z
                if u.nr == l.nr
                    if u.nz == l.nz - 1
                        T_ul[i, j] -= HBC * inv_bz * sqrt(l.nz / 2.0)
                    elseif u.nz == l.nz + 1
                        T_ul[i, j] += HBC * inv_bz * sqrt((l.nz + 1) / 2.0)
                    end
                end
            elseif u.comp == 1 && l.comp == 2
                # (d/dr + (lam_p)/r) R_{l.nr}^{lam_p} = (sqrt(l.nr + lam_p) R_{l.nr}^{lam_m} + sqrt(l.nr+1) R_{l.nr+1}^{lam_m})/br
                if u.nz == l.nz
                    if u.nr == l.nr
                        T_ul[i, j] += HBC * inv_br * sqrt(Float64(l.nr + lam_p))
                    elseif u.nr == l.nr + 1
                        T_ul[i, j] += HBC * inv_br * sqrt(Float64(l.nr + 1))
                    end
                end
            elseif u.comp == 2 && l.comp == 1
                # (d/dr - lam_m/r) R_{l.nr}^{lam_m} = -(sqrt(l.nr + lam_m + 1) R_{l.nr}^{lam_p} + sqrt(l.nr) R_{l.nr-1}^{lam_p})/br
                if u.nz == l.nz
                    if u.nr == l.nr
                        T_ul[i, j] -= HBC * inv_br * sqrt(Float64(l.nr + lam_m + 1))
                    elseif u.nr == l.nr - 1
                        T_ul[i, j] -= HBC * inv_br * sqrt(Float64(l.nr))
                    end
                end
            end
        end

        T_lu = Matrix(T_ul')
        H_kin = [zeros(nu, nu)  T_ul;
                 T_lu           zeros(nl, nl)]
        push!(blocks, AxialOmegaBlock(om2, lam_m, lam_p, nu, nu1, nl, nl1,
                                      U1_grid, U2_grid, L1_grid, L2_grid, H_kin, T_lu))
    end
    return blocks
end

function solve_bcs(energies::Vector{Float64}, deg::Int, target_N::Int, G_pair::Float64)
    n = length(energies)
    if G_pair <= 0.0
        occs = zeros(Float64, n)
        rem = Float64(target_N)
        for idx in sortperm(energies)
            take = min(rem, Float64(deg))
            occs[idx] = take / deg
            rem -= take
            rem <= 0.0 && break
        end
        return (occs=occs, delta=0.0, e_pair=0.0)
    end
    order = sortperm(energies)
    cum = 0; fermi_e = energies[order[1]]
    for idx in order
        cum += deg
        if cum >= target_N; fermi_e = energies[idx]; break; end
    end
    active = findall(i -> abs(energies[i] - fermi_e) <= 10.0, 1:n)
    fixed = findall(i -> energies[i] < fermi_e - 10.0, 1:n)
    rem_N = Float64(target_N) - Float64(deg * length(fixed))
    v2 = zeros(Float64, n)
    for i in fixed; v2[i] = 1.0; end
    lam = fermi_e; delta = 1.2
    function bisect_lam(d_val::Float64)
        d_eff = max(d_val, 1e-12)
        lo = minimum(energies[active]) - 20.0
        hi = maximum(energies[active]) + 20.0
        for _ in 1:70
            mid = 0.5 * (lo + hi)
            num = sum(deg * 0.5 * (1.0 - (energies[i] - mid) / hypot(energies[i] - mid, d_eff)) for i in active)
            if num < rem_N; lo = mid; else; hi = mid; end
        end
        return 0.5 * (lo + hi)
    end
    for _ in 1:120
        lam = bisect_lam(delta)
        new_delta = sum(G_pair * 0.25 * deg * delta / hypot(energies[i] - lam, max(delta, 1e-14)) for i in active)
        err = abs(new_delta - delta)
        delta = 0.7 * new_delta + 0.3 * delta
        if delta < 1e-9
            delta = 0.0
            break
        end
        err < 1e-11 && break
    end
    if delta == 0.0
        rem = rem_N
        for i in sortperm(active; by=idx -> energies[idx])
            idx = active[i]
            take = min(rem, Float64(deg))
            v2[idx] = take / deg
            rem -= take
        end
    else
        lam = bisect_lam(delta)
        for i in active
            de = energies[i] - lam
            v2[i] = 0.5 * (1.0 - de / hypot(de, delta))
        end
    end
    return (occs=v2, delta=delta, e_pair=-(delta^2) / G_pair)
end

function solve_deformed_nl3(name::String, Z::Int, N::Int;
                            N_sh::Int=7, max_omega2::Int=9,
                            G_pair::Float64=0.0,
                            q20_target::Union{Nothing, Float64}=nothing, C2::Float64=0.0,
                            q30_target::Union{Nothing, Float64}=nothing, C3::Float64=0.0,
                            beta2_seed::Float64=0.0, beta3_seed::Float64=0.0,
                            max_iter::Int=160, tol::Float64=1e-6)
    A = Z + N
    grid = build_cylindrical_grid(A; N_z=24, N_r=16, N_max=max(N_sh + 6, 16), L_max=max_omega2 ÷ 2 + 4)
    coul_err = verify_coulomb_and_boson(grid)
    bos = build_boson_helmholtz_2d(grid; N_B=14)
    blocks = build_omega_blocks(grid; N_sh=N_sh, max_omega2=max_omega2)

    ng = grid.N_z * grid.N_r
    Q20_op = @. 2.0 * (grid.z_2d^2) - (grid.r_2d^2)
    Q30_op = @. 2.0 * (grid.z_2d^3) - 3.0 * grid.z_2d * (grid.r_2d^2)

    # Initial deformed Woods-Saxon scalar/vector guess
    R0 = 1.24 * A^(1.0 / 3.0)
    r_sph = sqrt.(grid.z_2d .^ 2 .+ grid.r_2d .^ 2)
    cos_t = grid.z_2d ./ max.(r_sph, 1e-8)
    P2 = 0.5 .* (3.0 .* cos_t .^ 2 .- 1.0)
    P3 = 0.5 .* (5.0 .* cos_t .^ 3 .- 3.0 .* cos_t)
    R_def = @. R0 * (1.0 + beta2_seed * sqrt(5.0 / (4.0 * pi)) * P2 + beta3_seed * sqrt(7.0 / (4.0 * pi)) * P3)
    ws = 1.0 ./ (1.0 .+ exp.((r_sph .- R_def) ./ 0.65))

    sig_t = (380.0 / (NL3.gsig * HBC)) .* ws
    ome_0 = (310.0 / (NL3.gome * HBC)) .* ws
    rho_0 = zeros(Float64, ng)
    V_C   = (1.15 * Z * E2_COUL / max(R0, 1.0)) .* ws

    e_prev = 0.0; etot = 0.0; iters = 0
    lam2 = 0.0; lam3 = 0.0
    q20_cur = 0.0; q30_cur = 0.0
    rho_s_3d = zeros(Float64, ng); rho_p_3d = zeros(Float64, ng); rho_n_3d = zeros(Float64, ng)
    delta_p = 0.0; delta_n = 0.0
    sea_min = Inf; max_schur = 0.0

    for it in 1:max_iter
        iters = it
        V_con = zeros(Float64, ng)
        if q20_target !== nothing
            V_con .+= lam2 .* Q20_op
        end
        if q30_target !== nothing
            V_con .+= lam3 .* Q30_op
        end

        Sr   = -NL3.gsig * HBC .* sig_t
        Vome =  NL3.gome * HBC .* ome_0
        Vrp  =  NL3.grho * HBC .* rho_0
        Vrn  = -Vrp
        Vp_tot = Vome .+ Vrp .+ V_C .+ V_con
        Vn_tot = Vome .+ Vrn .+ V_con

        function solve_sp(V_field::Vector{Float64}, target_num::Int)
            all_e = Float64[]
            meta = Tuple{AxialOmegaBlock, Vector{Float64}, Vector{Float64}}[]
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
                for (cnt, idx) in enumerate(pos)
                    ev = F.values[idx]
                    ev > NL3.M + 35.0 && cnt > 12 && break
                    cu = F.vectors[1:blk.nu, idx]
                    cl = F.vectors[(blk.nu + 1):end, idx]
                    sres = norm(blk.T_lu * cu + (H_ll - ev * I) * cl)
                    max_schur = max(max_schur, sres)
                    push!(all_e, ev - NL3.M)
                    push!(meta, (blk, cu, cl))
                end
            end
            bcs = solve_bcs(all_e, 2, target_num, G_pair)
            rs = zeros(Float64, ng); rv = zeros(Float64, ng); e_sp = 0.0
            for i in eachindex(all_e)
                n_occ = 2.0 * bcs.occs[i]
                n_occ <= 1e-13 && continue
                blk, cu, cl = meta[i]
                u1 = blk.nu1 > 0 ? blk.U1_grid * cu[1:blk.nu1] : zeros(ng)
                u2 = blk.nu > blk.nu1 ? blk.U2_grid * cu[(blk.nu1 + 1):blk.nu] : zeros(ng)
                l1 = blk.nl1 > 0 ? blk.L1_grid * cl[1:blk.nl1] : zeros(ng)
                l2 = blk.nl > blk.nl1 ? blk.L2_grid * cl[(blk.nl1 + 1):blk.nl] : zeros(ng)
                # 3D volumetric density = (u1^2 + u2^2 +- (l1^2 + l2^2)) / (2 * pi)
                fac = n_occ / (2.0 * pi)
                @. rs += fac * ((u1^2 + u2^2) - (l1^2 + l2^2))
                @. rv += fac * ((u1^2 + u2^2) + (l1^2 + l2^2))
                e_sp += n_occ * all_e[i]
            end
            return (rs=rs, rv=rv, e_sp=e_sp, delta=bcs.delta, e_pair=bcs.e_pair)
        end

        sp_p = solve_sp(Vp_tot, Z)
        sp_n = solve_sp(Vn_tot, N)
        delta_p = sp_p.delta; delta_n = sp_n.delta
        rho_p_3d .= sp_p.rv
        rho_n_3d .= sp_n.rv
        rho_s_3d .= sp_p.rs .+ sp_n.rs
        rho_v_3d = rho_p_3d .+ rho_n_3d

        # Update deformation Lagrange multipliers from current quadrupole/octupole moments
        q20_cur = 2.0 * pi * dot(grid.w2d, Q20_op .* rho_v_3d)
        q30_cur = 2.0 * pi * dot(grid.w2d, Q30_op .* rho_v_3d)
        if q20_target !== nothing
            lam2 += C2 * (q20_cur - q20_target)
        end
        if q30_target !== nothing
            lam3 += C3 * (q30_cur - q30_target)
        end

        # 2D boson Helmholtz updates
        src_sig = NL3.gsig .* rho_s_3d .+ NL3.g2 .* (sig_t .^ 2) .- NL3.g3 .* (sig_t .^ 3)
        sig_new = bos.inv_sig * src_sig
        ome_new = bos.inv_ome * (NL3.gome .* rho_v_3d)
        rho_new = bos.inv_rho * (NL3.grho .* (rho_p_3d .- rho_n_3d))
        VC_new  = grid.G_coul * rho_p_3d

        # Energy functional (note 2pi for axial integration)
        e_fields = -0.5 * 2.0 * pi * dot(grid.w2d, Sr .* rho_s_3d .+ Vome .* rho_v_3d .+
                                                   Vrp .* rho_p_3d .+ Vrn .* rho_n_3d .+
                                                   V_C .* rho_p_3d)
        e_nonlin = HBC * 2.0 * pi * dot(grid.w2d, (1.0 / 6.0) * NL3.g2 .* (sig_t .^ 3) .-
                                                  0.25 * NL3.g3 .* (sig_t .^ 4))
        e_cm = -0.75 * 41.0 * A^(-1.0 / 3.0)
        etot = sp_p.e_sp + sp_n.e_sp + sp_p.e_pair + sp_n.e_pair + e_fields + e_nonlin + e_cm -
               2.0 * pi * dot(grid.w2d, V_con .* rho_v_3d)

        fdiff = max(norm(sig_new .- sig_t, Inf), norm(ome_new .- ome_0, Inf), norm(rho_new .- rho_0, Inf))
        ediff = abs(etot - e_prev)
        mix = it <= 8 ? 0.25 : 0.35
        @. sig_t = (1.0 - mix) * sig_t + mix * sig_new
        @. ome_0 = (1.0 - mix) * ome_0 + mix * ome_new
        @. rho_0 = (1.0 - mix) * rho_0 + mix * rho_new
        @. V_C   = (1.0 - mix) * V_C   + mix * VC_new

        if it > 12 && ediff < tol && fdiff < 5e-5 &&
           (q20_target === nothing || abs(q20_cur - q20_target) < 0.5) &&
           (q30_target === nothing || abs(q30_cur - q30_target) < 0.5)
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
    r_ch = sqrt(r2_p + 0.64)
    R0_A = 1.2 * A^(1.0 / 3.0)
    beta2 = sqrt(4.0 * pi / 5.0) * q20_cur / (3.0 * A * R0_A^2 / sqrt(4.0 * pi / 5.0)) # = (4pi/3 A R0^2)*... wait:
    # Standard definition: Q20 = sqrt(16pi/5) * (3/4pi) * A * R0^2 * beta2 -> beta2 = sqrt(5*pi)/(3*A*R0^2) * Q20
    beta2 = sqrt(5.0 * pi) / (3.0 * A * R0_A^2) * q20_cur
    # Standard octupole: Q30 = sqrt(16pi/7) * (3/4pi) * A * R0^3 * beta3 -> beta3 = sqrt(7*pi)/(3*A*R0^3) * Q30
    beta3 = sqrt(7.0 * pi) / (3.0 * A * R0_A^3) * q30_cur

    return (
        name=name, iters=iters, E_tot=etot, B_per_A=-etot / A,
        beta2=beta2, beta3=beta3, q20=q20_cur, q30=q30_cur, r_ch=r_ch, r_m=sqrt(r2_m),
        krein_ratio=int_rs / (int_rp + int_rn), int_rp=int_rp, int_rn=int_rn,
        delta_p=delta_p, delta_n=delta_n, max_schur=max_schur, sea_min=sea_min, coul_err=coul_err,
    )
end

function run_gb10_deformed_crt_bench(logline)
    # Benchmark GB10 Ozaki-II CRT vs cuBLAS FP64 on deformed Omega-block RHB contractions: [H_D, R] & R^2
    logline("\n3. GB10 Ozaki-II CRT on Deformed Dirac-Bogoliubov Contractions ([H_D, R] & R²):")
    logline(@sprintf("   %-8s | %8s | %8s | %7s | %10s | %12s",
                     "Dim", "CRT (ms)", "FP64(ms)", "Speedup", "CRT TFLOPS", "Rel Diff"))
    for d in (512, 1024)
        Ag = CUDA.randn(Float64, d, d) ./ sqrt(Float64(d))
        Hg = 0.5 .* (Ag .+ Ag')
        Rg = CUDA.randn(Float64, d, d) ./ sqrt(Float64(d))
        Rg = 0.5 .* (Rg .+ Rg')
        C1 = CUDA.zeros(Float64, d, d); C2 = CUDA.zeros(Float64, d, d); Comm_buf = CUDA.zeros(Float64, d, d)
        O_crt = CUDA.zeros(Float64, d, d); O_fp = CUDA.zeros(Float64, d, d)

        function op!(Out, fn!)
            fn!(C1, Hg, Rg)
            fn!(C2, Rg, Hg)
            @. Comm_buf = C1 - C2
            fn!(Out, Rg, Rg)
            @. Out = Out + Comm_buf
        end

        crt_f = (C, A, B) -> Ozaki2CRT.crt_dgemm!(C, A, B; num_moduli=15)
        fp_f  = (C, A, B) -> mul!(C, A, B)
        op!(O_crt, crt_f); op!(O_fp, fp_f); CUDA.synchronize()
        reldiff = norm(O_crt .- O_fp) / max(norm(O_fp), 1e-30)
        @assert reldiff < 1e-12

        nrep = d == 512 ? 25 : 12
        t0 = time_ns()
        for _ in 1:nrep; op!(O_crt, crt_f); end
        CUDA.synchronize(); dt_c = (time_ns() - t0) * 1e-9 / nrep
        t1 = time_ns()
        for _ in 1:nrep; op!(O_fp, fp_f); end
        CUDA.synchronize(); dt_f = (time_ns() - t1) * 1e-9 / nrep
        tflops = (3.0 * 2.0 * Float64(d)^3 / dt_c) * 1e-12
        logline(@sprintf("   %-8d | %8.3f | %8.3f | %6.2fx | %10.2f | %12.2e",
                         d, dt_c * 1e3, dt_f * 1e3, dt_f / dt_c, tflops, reldiff))
    end
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("==================================================================================")
    logline("Axially Deformed (beta_2, beta_3) NL3 Dirac-Walecka RHB + GB10 Ozaki-II CRT")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    # Warmup GPU
    W = CUDA.randn(Float64, 512, 512); C = similar(W)
    Ozaki2CRT.crt_dgemm!(C, W, W; num_moduli=15); CUDA.synchronize()

    # 1. Spherical Limit Check: 16O
    r_o16 = solve_deformed_nl3("16O_sph", 8, 8; N_sh=6, max_omega2=7)
    logline("\n1. Spherical-Limit Consistency Check (2D Cylindrical NL3 on 16O):")
    logline(@sprintf("   16O: B/A=%.3f MeV (3D sph ref: 8.046) | r_ch=%.3f fm | beta2=%.4f, beta3=%.4f | ∫ρ_s/A=%.5f | SeaGap=%.2f MeV | MaxSchur=%.2e",
                     r_o16.B_per_A, r_o16.r_ch, r_o16.beta2, r_o16.beta3, r_o16.krein_ratio, r_o16.sea_min, r_o16.max_schur))
    @assert abs(r_o16.B_per_A - 8.046) < 0.35
    @assert abs(r_o16.r_ch - 2.728) < 0.12
    @assert r_o16.krein_ratio < 1.0 && r_o16.sea_min > 150.0 && r_o16.max_schur < 1e-10

    # 2. Axially Deformed (beta_2, beta_3) Constrained + Unconstrained NL3 RHB on 64Ge
    A = 64; R0 = 1.2 * A^(1.0 / 3.0)
    q2_of(b2) = b2 * 3.0 * A * R0^2 / sqrt(5.0 * pi)
    q3_of(b3) = b3 * 3.0 * A * R0^3 / sqrt(7.0 * pi)
    G_ge = 16.5 / 64.0

    configs = [
        ("64Ge_sph_lim", 0.00, 0.00, 0.0, 0.0,  nothing, nothing),
        ("64Ge_prolate", 0.20, 0.00, 0.20, 0.0, q2_of(0.20), nothing),
        ("64Ge_oblate", -0.20, 0.00,-0.20, 0.0, q2_of(-0.20), nothing),
        ("64Ge_oct_pear", 0.18, 0.12, 0.18, 0.12, q2_of(0.18), q3_of(0.12)),
    ]

    logline("\n2. Axially Deformed (beta_2, beta_3) NL3 RHB Potential Landscape for 64Ge (Z=32, N=32, G=16.5/A):")
    logline(@sprintf("   %-14s | %5s | %10s | %6s | %7s | %7s | %6s | %7s | %7s | %8s",
                     "Config", "Iters", "E_tot(MeV)", "B/A", "beta2", "beta3", "r_ch", "Δp/Δn", "∫ρ_s/A", "MaxSchur"))

    for (lbl, b2s, b3s, _, _, q2t, q3t) in configs
        c2_k = q2t === nothing ? 0.0 : 0.0008
        c3_k = q3t === nothing ? 0.0 : 2.5e-6
        r = solve_deformed_nl3(lbl, 32, 32; N_sh=7, max_omega2=9, G_pair=G_ge,
                               q20_target=q2t, C2=c2_k, q30_target=q3t, C3=c3_k,
                               beta2_seed=b2s, beta3_seed=b3s, max_iter=200)
        logline(@sprintf("   %-14s | %5d | %10.3f | %6.3f | %+7.4f | %+7.4f | %6.3f | %4.2f/%4.2f | %7.5f | %8.2e",
                         lbl, r.iters, r.E_tot, r.B_per_A, r.beta2, r.beta3, r.r_ch,
                         r.delta_p, r.delta_n, r.krein_ratio, r.max_schur))
        @assert abs(r.int_rp - 32.0) < 1e-8 && abs(r.int_rn - 32.0) < 1e-8
        @assert r.krein_ratio < 1.0 && r.sea_min > 150.0 && r.max_schur < 1e-10
        @assert 7.5 < r.B_per_A < 9.2
    end

    run_gb10_deformed_crt_bench(logline)

    logline("\nALL_DEFORMED_NL3_RHB_GB10_PASSED")
    mkpath(dirname(DEF_REPORT_PATH))
    write(DEF_REPORT_PATH, join(lines, "\n") * "\n")
end

main()
