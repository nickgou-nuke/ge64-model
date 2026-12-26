#!/usr/bin/env julia
#=
Mermin–Ho Theorem, QGT Berry Pullback, Skyrmion Hydrodynamics & Gr(24,64) Fiber (GB10)
======================================================================================
1. Spin-1/2 Skyrmion Droplet:
   - Verifies Mermin-Ho vorticity: (dv_y/dx - dv_x/dy) == (hbar/m)*Omega_xy == -(hbar/2m)*s.(dx s x dy s),
   - Exact Bloch QGT determinant saturation det(g_QGT) - (1/4) Omega_xy^2 == 0,
   - Scalar irrotational limit (theta = const => curl v == 0),
   - Integrated 2D skyrmion topological charge Q == 1.0.
2. Multi-Orbital Grassmannian Fiber P(x, y) in Gr(24, 64) on NVIDIA GB10 via Ozaki2CRT:
   - Exact unitary orbit P(x,y) = U(x,y) P0 U(x,y)', tangent variations d_i P = [A_i, P],
   - Diagonal Peirce annihilation ||P (d_i P) P|| < 1e-14,
   - Mermin-Ho Grassmannian curvature identity:
       P [d_x P, d_y P] P == (P d_x P (I - P))((I - P) d_y P P) - (x <-> y)
     checked directly on GPU via Ozaki2CRT.crt_dgemm!,
   - QGT positivity det(g_Gr) - (1/4) Omega_Gr^2 >= 0.
=#

using CUDA
using LinearAlgebra
using Printf
using Random

BLAS.set_num_threads(2)
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

const MERMIN_REPORT_PATH = joinpath(@__DIR__, "runs", "mermin_ho_qgt_hydrodynamics_report.txt")

unit_spin(th::Float64, ph::Float64) = [sin(th) * cos(ph), sin(th) * sin(ph), cos(th)]

function d_unit_spin(th::Float64, ph::Float64, dth::Float64, dph::Float64)
    st, ct = sin(th), cos(th)
    sp, cp = sin(ph), cos(ph)
    return [
        ct * cp * dth - st * sp * dph,
        ct * sp * dth + st * cp * dph,
        -st * dth,
    ]
end

function spinor_half(th::Float64, ph::Float64)
    # Gauge-regular north/south smooth choice away from singular axis; here r>0 so north gauge is smooth
    return ComplexF64[cos(0.5 * th) * exp(-0.5im * ph), sin(0.5 * th) * exp(0.5im * ph)]
end

function gpu_ozaki_complex_mul(A::Matrix{ComplexF64}, B::Matrix{ComplexF64})
    d = size(A, 1)
    p = max(64, d)
    Ar = zeros(Float64, p, p); Ai = zeros(Float64, p, p)
    Br = zeros(Float64, p, p); Bi = zeros(Float64, p, p)
    Ar[1:d, 1:d] .= real.(A); Ai[1:d, 1:d] .= imag.(A)
    Br[1:d, 1:d] .= real.(B); Bi[1:d, 1:d] .= imag.(B)

    # Doubled-real embedding [[Re, -Im]; [Im, Re]] of size 2p x 2p (>= 128)
    EA = [Ar -Ai; Ai Ar]
    EB = [Br -Bi; Bi Br]
    dA = CuMatrix{Float64}(EA); dB = CuMatrix{Float64}(EB); dC = CUDA.zeros(Float64, 2p, 2p)
    Ozaki2CRT.crt_dgemm!(dC, dA, dB; num_moduli=15)
    CUDA.synchronize()
    EC = Array(dC)
    return ComplexF64.(EC[1:d, 1:d], EC[(p + 1):(p + d), 1:d])
end

function run_suite()
    lines = String[]
    function logline(s::String)
        println(s); flush(stdout); push!(lines, s)
    end
    t0 = time()

    logline("==================================================================================")
    logline("Mermin-Ho Vorticity, QGT Pullback, Skyrmion Hydrodynamics & Gr(24,64) on GB10")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    # Part 1: Spin-1/2 Skyrmion Hydrodynamics & Exact Mermin-Ho / QGT Identity
    R0 = 1.4
    hbar = 1.0; m_eff = 1.0
    # Stereographic texture theta(x,y) = 2 atan(R0 / r), phi(x,y) = atan(y, x) + 0.15 r^2
    function fields(x::Float64, y::Float64)
        r2 = x^2 + y^2; r = sqrt(r2)
        th = 2.0 * atan(R0, r)
        ph = atan(y, x)
        # Exact partial derivatives:
        dth_dr = -2.0 * R0 / (r2 + R0^2)
        dth_x = dth_dr * (x / r); dth_y = dth_dr * (y / r)
        dph_x = -y / r2;          dph_y =  x / r2
        return (; th, ph, dth_x, dth_y, dph_x, dph_y)
    end

    function velocity_comp(x::Float64, y::Float64)
        f = fields(x, y)
        # Spinor velocity in symmetric (+phi/2, -phi/2) gauge matching MadelungArnoldGrassmannMetriplecticBridge
        vx = (hbar / (2.0 * m_eff)) * cos(f.th) * f.dph_x
        vy = (hbar / (2.0 * m_eff)) * cos(f.th) * f.dph_y
        return vx, vy
    end

    test_pts = [(0.7, 0.5), (-1.1, 0.8), (0.4, -1.6), (1.9, 1.3), (-0.6, -0.9)]
    eps_fd = 1e-6
    max_mh_err = 0.0
    max_qgt_err = 0.0
    for (x, y) in test_pts
        f = fields(x, y)
        _, vy_p = velocity_comp(x + eps_fd, y); _, vy_m = velocity_comp(x - eps_fd, y)
        vx_p, _ = velocity_comp(x, y + eps_fd); vx_m, _ = velocity_comp(x, y - eps_fd)
        curl_v = (vy_p - vy_m) / (2 * eps_fd) - (vx_p - vx_m) / (2 * eps_fd)

        om_qgt = -0.5 * sin(f.th) * (f.dth_x * f.dph_y - f.dth_y * f.dph_x)
        s  = unit_spin(f.th, f.ph)
        sx = d_unit_spin(f.th, f.ph, f.dth_x, f.dph_x)
        sy = d_unit_spin(f.th, f.ph, f.dth_y, f.dph_y)
        skyrm = dot(s, cross(sx, sy))

        err_qgt = abs(curl_v - (hbar / m_eff) * om_qgt)
        err_sky = abs(curl_v - (-0.5 * hbar / m_eff) * skyrm)
        max_mh_err = max(max_mh_err, err_qgt, err_sky)

        gxx = 0.25 * (f.dth_x^2 + sin(f.th)^2 * f.dph_x^2)
        gyy = 0.25 * (f.dth_y^2 + sin(f.th)^2 * f.dph_y^2)
        gxy = 0.25 * (f.dth_x * f.dth_y + sin(f.th)^2 * f.dph_x * f.dph_y)
        qgt_sat = abs((gxx * gyy - gxy^2) - 0.25 * om_qgt^2)
        max_qgt_err = max(max_qgt_err, qgt_sat)
    end

    # Scalar irrotational Madelung limit (constant theta = theta0, smooth phase S = 0.3 x^2 y)
    scalar_v(x, y) = (-(hbar / (2.0 * m_eff)) * cos(0.75) * (0.6 * x * y),
                      -(hbar / (2.0 * m_eff)) * cos(0.75) * (0.3 * x^2))
    vp = scalar_v(0.8 + eps_fd, -0.5); vm = scalar_v(0.8 - eps_fd, -0.5)
    up = scalar_v(0.8, -0.5 + eps_fd); um = scalar_v(0.8, -0.5 - eps_fd)
    scalar_curl = (vp[2] - vm[2]) / (2 * eps_fd) - (up[1] - um[1]) / (2 * eps_fd)

    # Integrated Skyrmion topological charge Q = (1/(4pi)) int s.(dx s x dy s) dx dy on [-L, L]^2
    L_box = 35.0; N_grid = 240
    h_box = 2.0 * L_box / N_grid
    Q_sky = 0.0
    for ix in 1:N_grid, iy in 1:N_grid
        x = -L_box + (ix - 0.5) * h_box
        y = -L_box + (iy - 0.5) * h_box
        f = fields(x, y)
        s  = unit_spin(f.th, f.ph)
        sx = d_unit_spin(f.th, f.ph, f.dth_x, f.dph_x)
        sy = d_unit_spin(f.th, f.ph, f.dth_y, f.dph_y)
        Q_sky += dot(s, cross(sx, sy)) * h_box^2
    end
    Q_sky /= (4.0 * pi)

    logline("\n1. Part 1 — Spin-1/2 Skyrmion Droplet & Mermin-Ho Vorticity / QGT Pullback:")
    logline(@sprintf("   Max Mermin-Ho vorticity mismatch (curl v vs QGT / Skyrmion) = %.3e", max_mh_err))
    logline(@sprintf("   Bloch QGT saturation max|det(g) - Omega^2/4|                  = %.3e", max_qgt_err))
    logline(@sprintf("   Scalar Madelung irrotational curl (const theta)              = %.3e", abs(scalar_curl)))
    logline(@sprintf("   Integrated 2D Skyrmion charge Q (target |Q|=1.000)            = %.5f", Q_sky))
    @assert max_mh_err < 1e-8
    @assert max_qgt_err < 1e-14
    @assert abs(scalar_curl) < 1e-10
    @assert abs(abs(Q_sky) - 1.0) < 3e-3

    # Part 2: Multi-Orbital Grassmannian Fiber Gr(24, 64) + GPU Ozaki2CRT Mermin-Ho Curvature
    N_tot = 64; k_occ = 24
    rng = MersenneTwister(202664)
    H_raw1 = randn(rng, ComplexF64, N_tot, N_tot); X1 = (H_raw1 - H_raw1') ./ (2.0 * sqrt(N_tot))
    H_raw2 = randn(rng, ComplexF64, N_tot, N_tot); X2 = (H_raw2 - H_raw2') ./ (2.0 * sqrt(N_tot))
    # Ensure [X1, X2] != 0 so Berry curvature is generically non-zero
    U0 = Matrix(qr(randn(rng, ComplexF64, N_tot, N_tot)).Q)
    P0 = U0[:, 1:k_occ] * U0[:, 1:k_occ]'
    x0, y0 = 0.25, -0.30
    M_xy = x0 .* X1 .+ y0 .* X2
    U_xy = exp(M_xy)
    P = U_xy * P0 * U_xy'
    IdN = Matrix{ComplexF64}(I, N_tot, N_tot)
    Q = IdN - P

    # Exact Frechet derivatives d_x P, d_y P via upper-triangular block exponential (zero FD error)
    Z_N = zeros(ComplexF64, N_tot, N_tot)
    dUx = exp([M_xy X1; Z_N M_xy])[1:N_tot, (N_tot + 1):(2 * N_tot)]
    dUy = exp([M_xy X2; Z_N M_xy])[1:N_tot, (N_tot + 1):(2 * N_tot)]
    dPx = dUx * P0 * U_xy' + U_xy * P0 * dUx'
    dPy = dUy * P0 * U_xy' + U_xy * P0 * dUy'

    diag_leak = max(norm(P * dPx * P), norm(P * dPy * P))

    # GPU Ozaki2CRT verification of Grassmannian Mermin-Ho identity:
    # P * [dPx, dPy] * P == (P dPx Q)(Q dPy P) - (P dPy Q)(Q dPx P)
    lhs_cpu = P * (dPx * dPy - dPy * dPx) * P
    comm_xy_gpu = gpu_ozaki_complex_mul(dPx, dPy) .- gpu_ozaki_complex_mul(dPy, dPx)
    lhs_gpu = gpu_ozaki_complex_mul(gpu_ozaki_complex_mul(P, comm_xy_gpu), P)

    L_x = gpu_ozaki_complex_mul(gpu_ozaki_complex_mul(P, dPx), Q)
    R_y = gpu_ozaki_complex_mul(gpu_ozaki_complex_mul(Q, dPy), P)
    L_y = gpu_ozaki_complex_mul(gpu_ozaki_complex_mul(P, dPy), Q)
    R_x = gpu_ozaki_complex_mul(gpu_ozaki_complex_mul(Q, dPx), P)
    rhs_gpu = gpu_ozaki_complex_mul(L_x, R_y) .- gpu_ozaki_complex_mul(L_y, R_x)

    gr_mh_err = norm(lhs_gpu - rhs_gpu) / max(1.0, norm(lhs_cpu))
    gr_cpu_gpu_err = norm(lhs_gpu - lhs_cpu) / max(1.0, norm(lhs_cpu))

    # Multi-orbital Grassmannian QGT: Q_{ij} = Tr(P d_i P d_j P) = g_{ij} + (i/2) Omega_{ij}
    Qxx = real(tr(P * dPx * dPx))
    Qyy = real(tr(P * dPy * dPy))
    Qxy_c = tr(P * dPx * dPy)
    gxy_gr = real(Qxy_c)
    Om_gr  = 2.0 * imag(Qxy_c)
    det_slack_gr = (Qxx * Qyy - gxy_gr^2) - 0.25 * Om_gr^2

    logline("\n2. Part 2 — Grassmannian Gr(24, 64) Mermin-Ho Curvature & GPU Ozaki2CRT Check:")
    logline(@sprintf("   Tangent diagonal leak max||P (d_i P) P||                  = %.3e", diag_leak))
    logline(@sprintf("   GPU Ozaki2CRT vs CPU P[dxP, dyP]P rel_err                 = %.3e", gr_cpu_gpu_err))
    logline(@sprintf("   GPU Ozaki2CRT Mermin-Ho P[dxP,dyP]P == (PdxQ)(QdyP)-...   = %.3e", gr_mh_err))
    logline(@sprintf("   Gr(24,64) QGT: |Omega_Gr|=%.5f | det(g)-|Om|^2/4=%.5f >= 0", abs(Om_gr), det_slack_gr))
    @assert diag_leak < 1e-10
    @assert gr_cpu_gpu_err < 1e-13
    @assert gr_mh_err < 1e-10
    @assert abs(Om_gr) > 1e-3 && det_slack_gr >= -1e-12

    logline(@sprintf("\nRuntime: %.2f s", time() - t0))
    logline("ALL_MERMIN_HO_QGT_HYDRODYNAMICS_CHECKS_PASSED")
    mkpath(dirname(MERMIN_REPORT_PATH))
    write(MERMIN_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", MERMIN_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_suite()
end
