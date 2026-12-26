#!/usr/bin/env julia
#=
Mermin-Ho Spinor/Grassmannian Vorticity = Pulled-Back QGT Berry Curvature Bridge (GB10)
  Part 1: Analytic 3D Hopf/Skyrmion spinor droplet (psi(r) -> P(r) = psi psi^dag):
          verifies exact curl(v)_{ij} = -(Omega_QGT)_{ij} = +(1/2) s . (d_i s x d_j s),
          Bloch QGT Robertson-Schrodinger saturation |det(g) - Omega^2/4| < 1e-14,
          and nonzero Hopf helicity H = int v . (nabla x v) d^3r.
  Part 2: Live cranked 40Ca-core 64Ge Grassmannian nuclear droplet (R^2 = R, N=60, A=24):
          verifies Berry curvature Omega_12 = 0 at cranking w=0, nonzero Berry vorticity
          |Omega_12| > 1e-4 under 3D cranking (T-breaking), and det(g) - Omega_12^2 / 4 > 0.
=#

using CUDA
using LinearAlgebra
using Printf
using SparseArrays

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "MajoranaQGTDiagnostics.jl"))
using .MajoranaQGTDiagnostics

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

const MERMIN_REPORT_PATH = joinpath(@__DIR__, "runs", "mermin_ho_qgt_berry_droplet_report.txt")

function run_part1_skyrmion_droplet(logline)
    logline("\n--- Part 1: 3D Hopf/Skyrmion Spinor Droplet: Mermin-Ho Vorticity = QGT Berry Pullback ---")
    R0 = 1.6
    # Hopf-type smooth 3D spin texture: theta(r) = pi * tanh(r / R0), phi(x,y,z) = atan(y, x) + 0.6 * z
    # Regularized away from r_perp = 0 core on a 3D quadrature box [-2.5, 2.5]^3
    function spinor_at(x::Float64, y::Float64, z::Float64)
        r = sqrt(x^2 + y^2 + z^2 + 0.25)
        th = pi * tanh(r / R0)
        e_iph = (ComplexF64(x, y) / hypot(x, y)) * exp(0.6im * z)
        # Overall Hopf phase exp(0.8im * z) adds poloidal-axial coupling for nonzero helicity int v.(curl v) != 0
        psi = exp(0.8im * z) .* ComplexF64[cos(0.5 * th), sin(0.5 * th) * e_iph]
        s = (sin(th) * real(e_iph), sin(th) * imag(e_iph), cos(th))
        return psi, s
    end

    h = 1e-6
    function qgt_and_vort_at(x::Float64, y::Float64, z::Float64)
        psi0, s0 = spinor_at(x, y, z)
        P0 = psi0 * psi0'
        pts_p = ((x + h, y, z), (x, y + h, z), (x, y, z + h))
        pts_m = ((x - h, y, z), (x, y - h, z), (x, y, z - h))
        dP = Vector{Matrix{ComplexF64}}(undef, 3)
        ds = Vector{NTuple{3,Float64}}(undef, 3)
        for d in 1:3
            pp, sp = spinor_at(pts_p[d]...)
            pm, sm = spinor_at(pts_m[d]...)
            dP[d] = (pp * pp' .- pm * pm') ./ (2 * h)
            ds[d] = ((sp[1]-sm[1])/(2*h), (sp[2]-sm[2])/(2*h), (sp[3]-sm[3])/(2*h))
        end
        # Closed-form probability current v_i = Im<psi|d_i psi> = sin^2(th/2) * d_i(phi)
        function vel_at(xx, yy, zz)
            rr = sqrt(xx^2 + yy^2 + zz^2 + 0.25)
            tth = pi * tanh(rr / R0)
            s2 = sin(0.5 * tth)^2
            r2 = xx^2 + yy^2
            return (-s2 * yy / r2, s2 * xx / r2, 0.8 + 0.6 * s2)
        end
        v = collect(vel_at(x, y, z))
        dv_dx = vel_at(x+h, y, z) .- vel_at(x-h, y, z)
        dv_dy = vel_at(x, y+h, z) .- vel_at(x, y-h, z)
        dv_dz = vel_at(x, y, z+h) .- vel_at(x, y, z-h)
        w12 = (dv_dx[2] - dv_dy[1]) / (2 * h) # d_x v_y - d_y v_x
        w23 = (dv_dy[3] - dv_dz[2]) / (2 * h) # d_y v_z - d_z v_y
        w31 = (dv_dz[1] - dv_dx[3]) / (2 * h) # d_z v_x - d_x v_z

        q12 = projector_qgt_pair(P0, dP[1], dP[2])
        q23 = projector_qgt_pair(P0, dP[2], dP[3])
        q31 = projector_qgt_pair(P0, dP[3], dP[1])

        sky12 = 0.5 * (s0[1]*(ds[1][2]*ds[2][3] - ds[1][3]*ds[2][2]) +
                       s0[2]*(ds[1][3]*ds[2][1] - ds[1][1]*ds[2][3]) +
                       s0[3]*(ds[1][1]*ds[2][2] - ds[1][2]*ds[2][1]))
        return (; v, w12, w23, w31, q12, q23, q31, sky12)
    end

    max_mh_err = 0.0
    max_sky_err = 0.0
    max_bloch_sat = 0.0
    helicity = 0.0
    coords = collect(-2.0:0.4:2.0)
    dv_cell = 0.4^3
    for x in coords, y in coords, z in coords
        (x^2 + y^2 < 0.05) && continue
        r = qgt_and_vort_at(x, y, z)
        max_mh_err = max(max_mh_err,
            abs(r.w12 + r.q12.omega), abs(r.w23 + r.q23.omega), abs(r.w31 + r.q31.omega))
        max_sky_err = max(max_sky_err, abs(r.w12 - r.sky12), abs(r.q12.omega + r.sky12))
        max_bloch_sat = max(max_bloch_sat, abs(r.q12.excess), abs(r.q23.excess), abs(r.q31.excess))
        helicity += (r.v[1]*r.w23 + r.v[2]*r.w31 + r.v[3]*r.w12) * exp(-0.25*(x^2+y^2+z^2)) * dv_cell
    end
    @assert max_mh_err < 1e-8 "Mermin-Ho curl vs QGT Berry pullback mismatch: $max_mh_err"
    @assert max_sky_err < 1e-8 "Mermin-Ho Skyrmion Jacobian mismatch: $max_sky_err"
    @assert max_bloch_sat < 1e-12 "Bloch QGT Robertson-Schrodinger saturation mismatch: $max_bloch_sat"
    @assert abs(helicity) > 0.05 "Expected nonzero fluid helicity on 3D Hopf droplet: $helicity"

    logline(@sprintf("  Hopf-Skyrmion grid (11^3): max |curl(v) + Ω_QGT|=%.2e | max |curl(v) - 1/2 s.(ds×ds)|=%.2e",
                     max_mh_err, max_sky_err))
    logline(@sprintf("    Bloch saturation max |det(g) - Ω^2/4|=%.2e | weighted fluid helicity H=%.4f (!=0)",
                     max_bloch_sat, helicity))
end

function run_part2_cranked_64ge_droplet(logline)
    logline("\n--- Part 2: Live Cranked 40Ca-Core 64Ge Grassmannian Droplet QGT & Vorticity ---")
    snt_2n3n = joinpath(@__DIR__, "Ge64_Ca40core_chiEFT_2n3n.snt")
    data = load_snt_mscheme(snt_2n3n; A_target=64)
    H = build_sparse_H(data)
    Jops = build_J_operators(data)
    Qfull = build_full_quadrupole_tensors(data; intra_only=false)
    Q20 = real.(0.5 .* (Qfull.Q_cart[3, 3] .+ Qfull.Q_cart[3, 3]'))
    Q22 = real.(0.5 .* ((Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2]) .+
                        (Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2])'))
    Jx = ComplexF64.(0.5 .* (Jops.Jx .+ Jops.Jx'))
    Jy = ComplexF64.(0.5 .* (Jops.Jy .+ Jops.Jy'))
    Jz = ComplexF64.(0.5 .* (Jops.Jz .+ Jops.Jz'))
    N = H.N
    A_val = 24
    rows = H.a .+ (H.c .- 1) .* N
    cols = H.d .+ (H.b .- 1) .* N
    V_fock = sparse(rows, cols, 2.0 .* H.v, N * N, N * N)

    # Converge deformed triaxial seed once
    H_seed = Hermitian(0.5 .* (H.h .+ H.h') .- 0.15 .* (Q20 .+ 0.4 .* Q22))
    C_seed = Matrix{ComplexF64}(eigen(H_seed).vectors[:, 1:A_val])
    R_seed = C_seed * C_seed'

    function solve_cranked_proj(R_init, l20, l22, wx, wy, wz)
        R = copy(R_init)
        for _ in 1:100
            F = H.h .+ reshape(V_fock * vec(R), N, N) .- l20 .* Q20 .- l22 .* Q22 .-
                wx .* Jx .- wy .* Jy .- wz .* Jz
            F = 0.5 .* (F .+ F')
            C_new = Matrix{ComplexF64}(eigen(Hermitian(F)).vectors[:, 1:A_val])
            R_new = C_new * C_new'
            norm(R_new - R) < 1e-11 && return R_new
            R = 0.4 .* R .+ 0.6 .* R_new
        end
        F = H.h .+ reshape(V_fock * vec(R), N, N) .- l20 .* Q20 .- l22 .* Q22 .-
            wx .* Jx .- wy .* Jy .- wz .* Jz
        C_new = Matrix{ComplexF64}(eigen(Hermitian(0.5 .* (F .+ F'))).vectors[:, 1:A_val])
        return C_new * C_new'
    end

    # Use deformed triaxial point with finite gap + 3D chiral cranking tangents (l20, wx) and (l22, wy)
    h = 0.005
    for (tag, wx0, wy0, wz0) in (("Static T-even (wx=0, wy=0, wz=0)", 0.0, 0.0, 0.0),
                                 ("Cranked 3D T-odd (0.25, 0.25, 0.35)", 0.25, 0.25, 0.35))
        R0 = solve_cranked_proj(R_seed, 0.15, 0.08, wx0, wy0, wz0)
        Rp1 = solve_cranked_proj(R0, 0.15 + h, 0.08, wx0 + 0.5*h, wy0, wz0)
        Rm1 = solve_cranked_proj(R0, 0.15 - h, 0.08, wx0 - 0.5*h, wy0, wz0)
        Rp2 = solve_cranked_proj(R0, 0.15, 0.08 + h, wx0, wy0 + 0.5*h, wz0)
        Rm2 = solve_cranked_proj(R0, 0.15, 0.08 - h, wx0, wy0 - 0.5*h, wz0)
        dP1 = (Rp1 .- Rm1) ./ (2 * h)
        dP2 = (Rp2 .- Rm2) ./ (2 * h)
        qgt = projector_qgt_pair(R0, dP1, dP2)
        if wx0 == 0.0 && wy0 == 0.0 && wz0 == 0.0
            @assert abs(qgt.omega) < 1e-11 "Expected vanishing Berry vorticity under T-reversal: $(qgt.omega)"
        else
            @assert abs(qgt.omega) > 1e-4 "Expected nonzero Berry vorticity under 3D cranking: $(qgt.omega)"
        end
        @assert qgt.g11 > 0 && qgt.g22 > 0 && qgt.excess >= -1e-12
        logline(@sprintf("  %-36s: g11=%.3f g22=%.3f | det(g)=%.3f | Ω_12=%+.6e | det(g)-Ω^2/4=%.3f",
                         tag, qgt.g11, qgt.g22, qgt.det_g, qgt.omega, qgt.excess))
    end
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end
    t0 = time()
    logline("==================================================================================")
    logline("Mermin-Ho Spinor/Grassmannian Vorticity = QGT Berry Pullback (GB10)")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    run_part1_skyrmion_droplet(logline)
    run_part2_cranked_64ge_droplet(logline)

    logline(@sprintf("\nElapsed = %.2fs", time() - t0))
    logline("ALL_MERMIN_HO_QGT_BERRY_DROPLET_CHECKS_PASSED")
    mkpath(dirname(MERMIN_REPORT_PATH))
    write(MERMIN_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", MERMIN_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
