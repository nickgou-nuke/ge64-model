#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
mermin_ho_spinor_fluid_supergrassmannian_gb10.jl

Epistemic Julia + NVIDIA GB10 verification suite paired with
InfoGeometry.Synthesis.MerminHoSpinorFluidSuperGrassmannianBridge:

  Part 1: 2x2 Complex Bloch Spinor-Bilinear Projector P = (I + s . sigma)/2,
          Cartan horizontal tangents P dP + dP P = dP, Mermin-Ho Berry trace
          Tr(P [d_i P, d_j P]) = i * (1/2) s . (d_i s x d_j s) = -i * Omega_ij,
          Robertson-Schrodinger QGT saturation, and Belavin-Polyakov skyrmion Q = 1.
  Part 2: 4D Dirac-Fierz Bilinear Projector R = psi * psibar / (psibar * psi),
          Krein self-adjointness J R' J = R, U(1) invariance across all 16 Dirac
          Clifford channels, Fierz horizon nilpotency (psi * psibar)^2 = 0, and
          Quillen-Berry curvature gauge covariance F_12(g R g^-1) = g F_12(R) g^-1.
  Part 3: OSp(2n|2b) Super-Grassmannian Graded Berry Curvature str(P [d_1 P, d_2 P])
          splitting into Fermionic minus Bosonic traces, supersymmetric balanced
          cancellation, fermionic Nambu lift, and 2n=2b=256 Grassmannian benchmark.
  Part 4: Arnold SDiff + Quantum Navier-Stokes Metriplectic Dynamics:
          Euler-Arnold energy conservation, double-bracket positive entropy
          production, dissipationless odd/Hall viscosity, ABC Beltrami Lamb
          annihilation, SO(3) coadjoint helicity Casimir, and metriplectic flow.
=#

using LinearAlgebra
BLAS.set_num_threads(2)

using CUDA
CUDA.allowscalar(false)

using Printf
using Random

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

const USE_OZAKI2_GPU = CUDA.functional() && isfile(Ozaki2CRT.LIB_OZAKI2)
const REPORT_PATH = joinpath(@__DIR__, "runs", "mermin_ho_spinor_fluid_supergrassmannian_report.txt")

function ozaki_gemm_real(A::Matrix{Float64}, B::Matrix{Float64}; num_moduli::Int=16)
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2
    if USE_OZAKI2_GPU && min(M, N, K) >= 256
        dA = CuMatrix{Float64}(A)
        dB = CuMatrix{Float64}(B)
        dC = CUDA.zeros(Float64, M, N)
        Ozaki2CRT.crt_dgemm!(dC, dA, dB; num_moduli=num_moduli)
        return Array(dC)
    else
        return A * B
    end
end

# ----------------------------------------------------------------------------
# Part 1: Bloch Spinor-Bilinear Projector, Mermin-Ho Vorticity & Skyrmion
# ----------------------------------------------------------------------------

@inline function unit_spin(theta::Float64, phi::Float64)
    return (sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta))
end

@inline function d_unit_spin(theta::Float64, phi::Float64, dtheta::Float64, dphi::Float64)
    return (
        dtheta * cos(theta) * cos(phi) - dphi * sin(theta) * sin(phi),
        dtheta * cos(theta) * sin(phi) + dphi * sin(theta) * cos(phi),
        -dtheta * sin(theta)
    )
end

@inline function dot3(a::NTuple{3,Float64}, b::NTuple{3,Float64})
    return a[1]*b[1] + a[2]*b[2] + a[3]*b[3]
end

@inline function cross3(a::NTuple{3,Float64}, b::NTuple{3,Float64})
    return (
        a[2]*b[3] - a[3]*b[2],
        a[3]*b[1] - a[1]*b[3],
        a[1]*b[2] - a[2]*b[1]
    )
end

function bloch_spinor(theta::Float64, phi::Float64)
    return ComplexF64[cos(theta / 2), sin(theta / 2) * cis(phi)]
end

function bloch_projector(theta::Float64, phi::Float64)
    s1, s2, s3 = unit_spin(theta, phi)
    return ComplexF64[
        (1.0 + s3) / 2.0      (s1 - im * s2) / 2.0;
        (s1 + im * s2) / 2.0  (1.0 - s3) / 2.0
    ]
end

function d_bloch_projector(theta::Float64, phi::Float64, dtheta::Float64, dphi::Float64)
    ds1, ds2, ds3 = d_unit_spin(theta, phi, dtheta, dphi)
    return ComplexF64[
        ds3 / 2.0             (ds1 - im * ds2) / 2.0;
        (ds1 + im * ds2) / 2.0  -ds3 / 2.0
    ]
end

function run_part1_bloch_mermin_ho(lines::Vector{String})
    push!(lines, "=== Part 1: Bloch Spinor-Bilinear Projector & Mermin-Ho Skyrmion ===")
    rng = MersenneTwister(20261218)

    max_idem_err = 0.0
    max_dyad_err = 0.0
    max_horiz_err = 0.0
    max_vert_comm_err = 0.0
    max_berry_sky_err = 0.0
    max_vort_err = 0.0
    max_rs_sat_err = 0.0

    hbar_over_m = 1.75

    for _ in 1:40
        theta = 0.2 + 2.7 * rand(rng)
        phi = 2π * rand(rng)
        theta_i = randn(rng); phi_i = randn(rng)
        theta_j = randn(rng); phi_j = randn(rng)
        chi_ij = randn(rng); phi_ij = randn(rng)

        psi = bloch_spinor(theta, phi)
        P_dyad = psi * psi'
        P = bloch_projector(theta, phi)
        dPi = d_bloch_projector(theta, phi, theta_i, phi_i)
        dPj = d_bloch_projector(theta, phi, theta_j, phi_j)

        max_dyad_err = max(max_dyad_err, opnorm(P - P_dyad))
        max_idem_err = max(max_idem_err, opnorm(P * P - P), abs(tr(P) - 1.0))
        max_horiz_err = max(max_horiz_err, opnorm(P * dPi + dPi * P - dPi), opnorm(P * dPj + dPj * P - dPj))

        comm_d = dPi * dPj - dPj * dPi
        max_vert_comm_err = max(max_vert_comm_err, opnorm(P * comm_d - comm_d * P))

        s = unit_spin(theta, phi)
        dsi = d_unit_spin(theta, phi, theta_i, phi_i)
        dsj = d_unit_spin(theta, phi, theta_j, phi_j)
        sky_half = 0.5 * dot3(s, cross3(dsi, dsj))
        omega_bloch = -0.5 * sin(theta) * (theta_i * phi_j - theta_j * phi_i)

        tr_berry = tr(P * comm_d)
        max_berry_sky_err = max(max_berry_sky_err,
            abs(tr_berry - im * sky_half),
            abs(tr_berry - (-im * omega_bloch)))

        dv_ij = 0.5 * hbar_over_m * (chi_ij - sin(theta) * theta_i * phi_j + cos(theta) * phi_ij)
        dv_ji = 0.5 * hbar_over_m * (chi_ij - sin(theta) * theta_j * phi_i + cos(theta) * phi_ij)
        max_vort_err = max(max_vort_err, abs((dv_ij - dv_ji) - hbar_over_m * omega_bloch))

        g_ii = (theta_i * theta_i + sin(theta)^2 * phi_i * phi_i) / 4.0
        g_jj = (theta_j * theta_j + sin(theta)^2 * phi_j * phi_j) / 4.0
        g_ij = (theta_i * theta_j + sin(theta)^2 * phi_i * phi_j) / 4.0
        max_rs_sat_err = max(max_rs_sat_err, abs((g_ii * g_jj - g_ij^2) - 0.25 * omega_bloch^2))
    end

    # Stereographic Belavin-Polyakov skyrmion on R^2 via x = tan(u), y = tan(v)
    Ngrid = 180
    du = π / Ngrid
    q_sky = 0.0
    for ix in 1:Ngrid, iy in 1:Ngrid
        u = -π/2 + (ix - 0.5) * du
        v = -π/2 + (iy - 0.5) * du
        x = tan(u); y = tan(v)
        r2 = x^2 + y^2
        denom = 1.0 + r2
        s = (2.0 * x / denom, 2.0 * y / denom, (1.0 - r2) / denom)
        ds_dx = (
            2.0 * (1.0 + y^2 - x^2) / denom^2,
            -4.0 * x * y / denom^2,
            -4.0 * x / denom^2
        )
        ds_dy = (
            -4.0 * x * y / denom^2,
            2.0 * (1.0 + x^2 - y^2) / denom^2,
            -4.0 * y / denom^2
        )
        jac = (1.0 / cos(u)^2) * (1.0 / cos(v)^2)
        q_sky += dot3(s, cross3(ds_dx, ds_dy)) * jac * du * du
    end
    q_sky /= (4.0 * π)
    skyrmion_err = abs(q_sky - 1.0)

    @assert max_dyad_err < 1e-14
    @assert max_idem_err < 1e-14
    @assert max_horiz_err < 1e-14
    @assert max_vert_comm_err < 1e-14
    @assert max_berry_sky_err < 1e-14
    @assert max_vort_err < 1e-14
    @assert max_rs_sat_err < 1e-14
    @assert skyrmion_err < 1e-4

    push!(lines, @sprintf("  max||P - psi*psi'||    = %.3e  max||P^2 - P||       = %.3e", max_dyad_err, max_idem_err))
    push!(lines, @sprintf("  max||P dP + dP P - dP||= %.3e  max||[P,[dPi,dPj]]|| = %.3e", max_horiz_err, max_vert_comm_err))
    push!(lines, @sprintf("  max|Tr(P[dP])-i*s(ds)| = %.3e  max|vort - (h/m)Om|  = %.3e", max_berry_sky_err, max_vort_err))
    push!(lines, @sprintf("  max|det g - Om^2/4|    = %.3e  Skyrmion Q = %.8f (err=%.3e)", max_rs_sat_err, q_sky, skyrmion_err))
end

# ----------------------------------------------------------------------------
# Part 2: 4D Dirac-Fierz Bilinear Projector & Krein Self-Adjointness
# ----------------------------------------------------------------------------

function dirac_gamma_matrices()
    I2 = ComplexF64[1 0; 0 1]
    Z2 = ComplexF64[0 0; 0 0]
    s1 = ComplexF64[0 1; 1 0]
    s2 = ComplexF64[0 -im; im 0]
    s3 = ComplexF64[1 0; 0 -1]

    g0 = [I2 Z2; Z2 -I2]
    g1 = [Z2 s1; -s1 Z2]
    g2 = [Z2 s2; -s2 Z2]
    g3 = [Z2 s3; -s3 Z2]
    g5 = im * g0 * g1 * g2 * g3
    return g0, g1, g2, g3, g5
end

function build_fierz_16_basis()
    g0, g1, g2, g3, g5 = dirac_gamma_matrices()
    g = (g0, g1, g2, g3)
    I4 = Matrix{ComplexF64}(I, 4, 4)
    basis = Matrix{ComplexF64}[]
    push!(basis, I4)                                # 1 S
    for mu in 1:4; push!(basis, g[mu]); end         # 4 V
    for mu in 1:4, nu in (mu+1):4                   # 6 T
        push!(basis, (im / 2.0) * (g[mu] * g[nu] - g[nu] * g[mu]))
    end
    for mu in 1:4; push!(basis, g[mu] * g5); end    # 4 A
    push!(basis, g5)                                # 1 P
    @assert length(basis) == 16
    return basis, g0
end

function run_part2_dirac_fierz(lines::Vector{String})
    push!(lines, "=== Part 2: 4D Dirac-Fierz Bilinear Projector & Quillen-Berry Gauge ===")
    rng = MersenneTwister(20261219)
    basis, J = build_fierz_16_basis()

    psi = ComplexF64[1.2 + 0.3im, -0.4 + 0.7im, 0.3 - 0.2im, 0.1 + 0.25im]
    psibar = psi' * J
    gram = (psibar * psi)[1]
    @assert abs(imag(gram)) < 1e-15 && abs(real(gram)) > 0.5

    R = (psi * psibar) / gram
    idem_err = opnorm(R * R - R)
    krein_err = opnorm(J * R' * J - R)

    # Fierz 16-channel decomposition R = (1/4) sum_A Tr(Gamma_A^-1 R) Gamma_A
    # using exact dual basis under Tr(A B)
    M_dual = [tr(basis[a] * basis[b]) for a in 1:16, b in 1:16]
    coeffs(M) = M_dual \ [tr(basis[a] * M) for a in 1:16]
    c_psi = coeffs(psi * psibar)
    R_rec = sum(c_psi[a] * basis[a] for a in 1:16) / gram
    fierz_recon_err = opnorm(R - R_rec)

    # U(1) invariance of all 16 Dirac-Fierz channels
    alpha = 1.3729
    psi_u1 = cis(alpha) * psi
    c_psi_u1 = coeffs((psi_u1) * (psi_u1' * J))
    u1_channel_err = maximum(abs.(c_psi - c_psi_u1))

    # Fierz horizon nilpotency when upper norm == lower norm (scalar density == 0)
    psi_null = ComplexF64[1.0 + 0.2im, -0.3 + 0.6im, 1.0 + 0.2im, -0.3 + 0.6im]
    dyad_null = psi_null * (psi_null' * J)
    null_gram = abs((psi_null' * J * psi_null)[1])
    nilp_err = opnorm(dyad_null * dyad_null)

    # Gauge covariance of Quillen-Berry curvature F_12 = R [d1R, d2R] R under g in GL(4,C)
    X1 = randn(rng, ComplexF64, 4, 4)
    X2 = randn(rng, ComplexF64, 4, 4)
    d1R = R * X1 * (I - R) + (I - R) * X1 * R
    d2R = R * X2 * (I - R) + (I - R) * X2 * R
    F12 = R * (d1R * d2R - d2R * d1R) * R
    support_err = max(opnorm(R * F12 - F12), opnorm(F12 * R - F12))

    g = Matrix{ComplexF64}(I, 4, 4) + 0.25 * randn(rng, ComplexF64, 4, 4)
    ginv = inv(g)
    Rp = g * R * ginv
    d1Rp = g * d1R * ginv
    d2Rp = g * d2R * ginv
    F12p = Rp * (d1Rp * d2Rp - d2Rp * d1Rp) * Rp
    gauge_cov_err = opnorm(F12p - g * F12 * ginv)

    @assert idem_err < 1e-14
    @assert krein_err < 1e-14
    @assert fierz_recon_err < 1e-14
    @assert u1_channel_err < 1e-14
    @assert null_gram < 1e-14
    @assert nilp_err < 1e-14
    @assert support_err < 1e-14
    @assert gauge_cov_err < 1e-14

    push!(lines, @sprintf("  ||R^2 - R||            = %.3e  ||J R' J - R||       = %.3e", idem_err, krein_err))
    push!(lines, @sprintf("  Fierz 16ch recon err   = %.3e  U(1) 16ch max diff   = %.3e", fierz_recon_err, u1_channel_err))
    push!(lines, @sprintf("  Horizon ||M^2|| (null) = %.3e  Quillen support err  = %.3e", nilp_err, support_err))
    push!(lines, @sprintf("  F_12 gauge cov err     = %.3e", gauge_cov_err))
end

# ----------------------------------------------------------------------------
# Part 3: OSp(2n|2b) Super-Grassmannian Graded Berry Curvature & GB10 512x512
# ----------------------------------------------------------------------------

function projector_family(n::Int, k::Int, seed::Int)
    rng = MersenneTwister(seed)
    A0 = qr(randn(rng, ComplexF64, n, n)).Q |> Matrix
    G1 = randn(rng, ComplexF64, n, n); G1 = (G1 - G1') / 2
    G2 = randn(rng, ComplexF64, n, n); G2 = (G2 - G2') / 2
    D = zeros(ComplexF64, n, n)
    for i in 1:k; D[i, i] = 1.0; end
    P = A0 * D * A0'
    d1P = A0 * (G1 * D - D * G1) * A0'
    d2P = A0 * (G2 * D - D * G2) * A0'
    return P, d1P, d2P
end

@inline function supertrace_block(M::AbstractMatrix, nf::Int)
    return tr(view(M, 1:nf, 1:nf)) - tr(view(M, (nf+1):size(M,1), (nf+1):size(M,2)))
end

function run_part3_supergrassmannian(lines::Vector{String})
    push!(lines, "=== Part 3: OSp(2n|2b) Super-Grassmannian Graded Berry Curvature ===")
    nf, nb = 8, 6
    PF, d1PF, d2PF = projector_family(nf, 4, 101)
    PB, d1PB, d2PB = projector_family(nb, 2, 202)

    Zf = zeros(ComplexF64, nf, nb)
    Zb = zeros(ComplexF64, nb, nf)
    P_super   = [PF Zf; Zb PB]
    d1P_super = [d1PF Zf; Zb d1PB]
    d2P_super = [d2PF Zf; Zb d2PB]

    str_full = supertrace_block(P_super * (d1P_super * d2P_super - d2P_super * d1P_super), nf)
    tr_ferm  = tr(PF * (d1PF * d2PF - d2PF * d1PF))
    tr_bos   = tr(PB * (d1PB * d2PB - d2PB * d1PB))
    split_err = abs(str_full - (tr_ferm - tr_bos))

    # Supersymmetric balanced cancellation (PF = PB)
    Zf_bal = zeros(ComplexF64, nf, nf)
    P_bal   = [PF Zf_bal; Zf_bal PF]
    d1P_bal = [d1PF Zf_bal; Zf_bal d1PF]
    d2P_bal = [d2PF Zf_bal; Zf_bal d2PF]
    susy_cancel_err = abs(supertrace_block(P_bal * (d1P_bal * d2P_bal - d2P_bal * d1P_bal), nf))

    # Fermionic Nambu embedding lift
    Z_zero_b = zeros(ComplexF64, nb, nb)
    P_emb   = [PF Zf; Zb Z_zero_b]
    d1P_emb = [d1PF Zf; Zb Z_zero_b]
    d2P_emb = [d2PF Zf; Zb Z_zero_b]
    nambu_lift_err = abs(supertrace_block(P_emb * (d1P_emb * d2P_emb - d2P_emb * d1P_emb), nf) - tr_ferm)

    # Large dim=256 real Grassmannian projector & Cartan curvature benchmark via Ozaki2CRT
    rng = MersenneTwister(303)
    Ndim = 256
    Q = qr(randn(rng, Float64, Ndim, 128)).Q |> Matrix
    P256 = ozaki_gemm_real(Q, Matrix(Q'))
    P256_sq = ozaki_gemm_real(P256, P256)
    idem_256_err = maximum(abs.(P256_sq - P256))

    X1 = randn(rng, Float64, Ndim, Ndim); X1 = (X1 + X1') / (2 * Ndim)
    X2 = randn(rng, Float64, Ndim, Ndim); X2 = (X2 + X2') / (2 * Ndim)
    d1P256 = ozaki_gemm_real(P256, X1) + ozaki_gemm_real(X1, P256) - 2.0 * ozaki_gemm_real(P256, ozaki_gemm_real(X1, P256))
    d2P256 = ozaki_gemm_real(P256, X2) + ozaki_gemm_real(X2, P256) - 2.0 * ozaki_gemm_real(P256, ozaki_gemm_real(X2, P256))
    horiz_256_err = maximum(abs.(ozaki_gemm_real(P256, d1P256) + ozaki_gemm_real(d1P256, P256) - d1P256))
    comm256 = ozaki_gemm_real(d1P256, d2P256) - ozaki_gemm_real(d2P256, d1P256)
    vert_256_err = maximum(abs.(ozaki_gemm_real(P256, comm256) - ozaki_gemm_real(comm256, P256)))

    @assert split_err < 1e-14
    @assert susy_cancel_err < 1e-14
    @assert nambu_lift_err < 1e-14
    @assert idem_256_err < 1e-12
    @assert horiz_256_err < 1e-12
    @assert vert_256_err < 1e-12

    push!(lines, @sprintf("  str(P[dP]) split err   = %.3e  SUSY cancel err      = %.3e", split_err, susy_cancel_err))
    push!(lines, @sprintf("  Nambu lift err         = %.3e  GPU=%s dim=256 idem   = %.3e", nambu_lift_err, string(USE_OZAKI2_GPU), idem_256_err))
    push!(lines, @sprintf("  dim=256 horiz err      = %.3e  dim=256 [m,m] in k   = %.3e", horiz_256_err, vert_256_err))
end

# ----------------------------------------------------------------------------
# Part 4: Arnold SDiff + Quantum Navier-Stokes Metriplectic Dynamics
# ----------------------------------------------------------------------------

function run_part4_arnold_metriplectic(lines::Vector{String})
    push!(lines, "=== Part 4: Arnold SDiff + Quantum Navier-Stokes Metriplectic Dynamics ===")
    rng = MersenneTwister(404)
    n = 32

    Q = qr(randn(rng, ComplexF64, n, n ÷ 2)).Q |> Matrix
    R = Q * Q'
    H = randn(rng, ComplexF64, n, n); H = (H + H') / 2
    S = randn(rng, ComplexF64, n, n); S = (S + S') / 2
    B = randn(rng, ComplexF64, n, n); B = (B - B') / 2   # skew-adjoint odd viscosity
    E = randn(rng, ComplexF64, n, n); E = (E + E') / 2

    ea_energy_drift = abs(real(tr(H * (R * H - H * R))))
    db = R * (R * S - S * R) - (R * S - S * R) * R
    comm_RS = R * S - S * R
    db_entropy = real(tr(S * db))
    db_norm_err = abs(db_entropy - real(tr(comm_RS' * comm_RS)))
    odd_visc_diss = abs(real(tr(E * (B * E + E * B))))

    # SO(3) SDiff coadjoint helicity Casimir & ABC Beltrami Lamb annihilation
    u = Float64[1.1, -0.7, 2.3]
    omega = Float64[0.4, 1.9, -0.8]
    Q3 = qr(randn(rng, Float64, 3, 3)).Q |> Matrix
    hel_err = abs(dot(u, omega) - dot(Q3 * u, Q3 * omega))

    # ABC flow: u(x) = (A sin z + C cos y, B sin x + A cos z, C sin y + B cos x), curl(u) = +u
    A_abc, B_abc, C_abc = 1.2, -0.85, 0.65
    max_beltrami_lamb = 0.0
    for _ in 1:25
        x, y, z = 2π * rand(rng, 3)
        u_abc = (
            A_abc * sin(z) + C_abc * cos(y),
            B_abc * sin(x) + A_abc * cos(z),
            C_abc * sin(y) + B_abc * cos(x)
        )
        # curl(u_abc) = (du3/dy - du2/dz, du1/dz - du3/dx, du2/dx - du1/dy) = u_abc
        w_abc = (
            C_abc * cos(y) - (-A_abc * sin(z)),
            A_abc * cos(z) - (-B_abc * sin(x)),
            B_abc * cos(x) - (-C_abc * sin(y))
        )
        lamb = cross3(w_abc, u_abc)
        max_beltrami_lamb = max(max_beltrami_lamb, sqrt(dot3(lamb, lamb)))
    end

    # Coupled Euler-Arnold + Metriplectic Cayley trajectory: Rdot = [K, R], K = -i H - eta [R, H]
    R_t = copy(R)
    eta = 0.05
    dt = 0.02
    E0 = real(tr(R_t * H))
    E_prev = E0
    max_dE = -Inf
    max_idem_traj = 0.0
    for _ in 1:30
        K = -im * H + eta * (R_t * H - H * R_t)
        C = (I + 0.5 * dt * K) * inv(I - 0.5 * dt * K)
        R_t = C * R_t * C'
        E_cur = real(tr(R_t * H))
        max_dE = max(max_dE, E_cur - E_prev)
        E_prev = E_cur
        max_idem_traj = max(max_idem_traj, opnorm(R_t * R_t - R_t))
    end
    E_final = real(tr(R_t * H))

    @assert ea_energy_drift < 1e-13
    @assert db_entropy >= 0.0
    @assert db_norm_err < 1e-13
    @assert odd_visc_diss < 1e-13
    @assert hel_err < 1e-14
    @assert max_beltrami_lamb < 1e-14
    @assert max_dE <= 1e-14
    @assert E_final < E0
    @assert max_idem_traj < 1e-13

    push!(lines, @sprintf("  |Tr(H[R,H])|           = %.3e  |Tr(E(BE+EB))|       = %.3e", ea_energy_drift, odd_visc_diss))
    push!(lines, @sprintf("  DoubleBracket S rate   = %.6f  ||[R,S]||^2 err     = %.3e", db_entropy, db_norm_err))
    push!(lines, @sprintf("  SO(3) Helicity err     = %.3e  ABC Beltrami Lamb    = %.3e", hel_err, max_beltrami_lamb))
    push!(lines, @sprintf("  Metriplectic E: %.4f -> %.4f  max_dE=%.3e  max||R^2-R||=%.3e", E0, E_final, max_dE, max_idem_traj))
end

function main()
    t0 = time()
    mkpath(dirname(REPORT_PATH))
    lines = String[]
    push!(lines, "MERMIN-HO SPINOR-BILINEAR FLUID, ARNOLD SDIFF, MADELUNG & SUPER-GRASSMANNIAN SUITE")
    push!(lines, @sprintf("Ozaki2CRT GPU active = %s", string(USE_OZAKI2_GPU)))

    run_part1_bloch_mermin_ho(lines)
    run_part2_dirac_fierz(lines)
    run_part3_supergrassmannian(lines)
    run_part4_arnold_metriplectic(lines)

    dt = time() - t0
    push!(lines, @sprintf("Runtime: %.3f s", dt))
    push!(lines, "ALL_MERMIN_HO_SPINOR_FLUID_SUPERGRASSMANNIAN_PASSED")

    report = join(lines, "\n") * "\n"
    write(REPORT_PATH, report)
    print(report)
end

main()
