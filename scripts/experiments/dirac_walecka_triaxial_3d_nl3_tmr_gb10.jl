#!/usr/bin/env julia
"""
Full 3D Self-Consistent Triaxial NL3 Dirac-Bogoliubov (RHB) + 1D x 1D x 1D
Cartesian Separable TMR Pairing in D_{2h} Symmetry Blocks CLI Driver
=============================================================================
Thin wrapper delegating core physics to `NuclearV2.TriaxialNL3RHB`, with optional
CUDA / Ozaki-II CRT acceleration when CUDA is loaded and not in CPU-only mode.
"""

using LinearAlgebra
using Printf
using Random

const _TRI_CPU_ONLY = get(ENV, "JULIA_SMOKE_CPU_ONLY", "0") == "1"
const _TRI_HAS_CUDA = !_TRI_CPU_ONLY && try
    @eval using CUDA
    if abspath(PROGRAM_FILE) == @__FILE__
        CUDA.allowscalar(false)
    end
    CUDA.functional()
catch
    false
end

if _TRI_HAS_CUDA && !isdefined(Main, :Ozaki2CRT)
    include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
end

if isdefined(Main, :NuclearV2) && isdefined(Main.NuclearV2, :TriaxialNL3RHB)
    using Main.NuclearV2.TriaxialNL3RHB
else
    if !isdefined(@__MODULE__, :TriaxialNL3RHB)
        include(joinpath(@__DIR__, "src", "NL3RHB", "TriaxialNL3RHB.jl"))
    end
    using .TriaxialNL3RHB
end

const NL3 = TriaxialNL3RHB.NL3
const HBC = TriaxialNL3RHB.HBC
const E2_COUL = TriaxialNL3RHB.E2_COUL
const G_TMR = TriaxialNL3RHB.G_TMR
const A_TMR = TriaxialNL3RHB.A_TMR

const TRI3D_REPORT_PATH = joinpath(@__DIR__, "runs", "dirac_walecka_triaxial_3d_nl3_tmr_report.txt")

function verify_3d_coulomb_and_tmr(logline)
    grid = build_cartesian_octant_grid(64; N_1d=20, N_max=16)
    bos = build_boson_helmholtz_3d(grid; N_B=14, b_B=grid.b)
    Z_test = 32.0
    R_test = 2.6
    r2 = @. grid.x_3d^2 + grid.y_3d^2 + grid.z_3d^2
    rho_g = @. Z_test * (pi * R_test^2)^(-1.5) * exp(-r2 / (R_test^2))
    q_chk = dot(grid.w_3d, rho_g)
    VC = bos.G_coul * rho_g
    E_c_num = 0.5 * dot(grid.w_3d, VC .* rho_g)
    E_c_ana = E2_COUL * Z_test^2 / (sqrt(2.0 * pi) * R_test)
    c_rel = abs(E_c_num - E_c_ana) / E_c_ana

    W1 = build_1d_tmr_table(4, 2.1; a=A_TMR)
    ar2 = (A_TMR / 2.1)^2
    W_sph_0 = (2.0 * pi * 2.1^2)^(-0.75) * (1.0 + ar2)^(-1.5)
    s_err = abs(W1[1, 1, 1]^3 - W_sph_0)

    logline(@sprintf("\n1. 3D Coulomb & 1Dx1Dx1D TMR Kernel Check: Coulomb_rel=%.2e (E=%.4f vs %.4f MeV) | Q=%.6f | TMR_s=%.2e",
                     c_rel, E_c_num, E_c_ana, q_chk, s_err))
    @assert abs(q_chk - Z_test) < 1e-10
    @assert c_rel < 5e-3 "3D Coulomb relative error $c_rel too large"
    @assert s_err < 1e-13
end

function run_gb10_d2h_crt_check(sol, logline)
    dims = [4 * (b.nu + b.nl) for b in sol.blocks]
    D_tot = sum(dims)
    H_full = zeros(Float64, D_tot, D_tot)
    R_full = zeros(Float64, D_tot, D_tot)
    eta_full = zeros(Float64, D_tot, D_tot)

    off = 0
    for (ib, blk) in enumerate(sol.blocks)
        d_c = blk.nu + blk.nl
        H_c = sol.Hn_blks[ib]
        H_r = [real.(H_c) -imag.(H_c); imag.(H_c) real.(H_c)]
        H_r = 0.5 .* (H_r .+ H_r')
        d_r = 2 * d_c
        H_dr = [H_r zeros(d_r, d_r); zeros(d_r, d_r) H_r]
        F = eigen(Hermitian(0.5 .* (H_c .+ H_c')))
        pos = findall(>(0.0), F.values)
        n_occ = min(16, length(pos))
        Vp_c = F.vectors[:, pos[1:n_occ]]
        Vp_r = [real.(Vp_c) -imag.(Vp_c); imag.(Vp_c) real.(Vp_c)]
        eta_single = vcat(ones(blk.nu), -ones(blk.nl))
        eta_r = Diagonal(vcat(eta_single, eta_single))
        G_eta = Symmetric(0.5 .* (Vp_r' * eta_r * Vp_r .+ (Vp_r' * eta_r * Vp_r)'))
        Fg = eigen(G_eta)
        @assert minimum(Fg.values) > 0.05
        V_eta = Vp_r * (Fg.vectors * Diagonal(1.0 ./ sqrt.(Fg.values)) * Fg.vectors')
        Rp = V_eta * V_eta' * eta_r
        @assert norm(Rp * Rp - Rp) < 1e-12
        @assert norm(eta_r * Rp - Rp' * eta_r) < 1e-12

        R_dr = [Rp zeros(d_r, d_r); zeros(d_r, d_r) Rp]
        eta_dr = Diagonal(vcat(eta_single, eta_single, eta_single, eta_single))

        idx = (off + 1):(off + 2 * d_r)
        H_full[idx, idx] .= H_dr
        R_full[idx, idx] .= R_dr
        eta_full[idx, idx] .= Matrix{Float64}(eta_dr)
        off += 2 * d_r
    end

    H_K = eta_full * H_full
    Om = 0.02 .* (R_full * H_K - H_K * R_full)
    I_d = Matrix{Float64}(I, D_tot, D_tot)
    C_cpu = (I_d .- 0.5 .* Om) \ (I_d .+ 0.5 .* Om)
    C_inv = inv(C_cpu)
    R1_cpu = C_cpu * R_full * C_inv
    krein_sym = norm(eta_full * C_cpu' * eta_full - C_inv)

    if _TRI_HAS_CUDA && isdefined(Main, :Ozaki2CRT) && Main.Ozaki2CRT.has_gb10_ozaki2()
        dC = CUDA.CuMatrix{Float64}(C_cpu)
        dCinv = CUDA.CuMatrix{Float64}(C_inv)
        dR = CUDA.CuMatrix{Float64}(R_full)
        dT = CUDA.zeros(Float64, D_tot, D_tot)
        dR1 = CUDA.zeros(Float64, D_tot, D_tot)
        Main.Ozaki2CRT.crt_dgemm!(dT, dR, dCinv; num_moduli=15)
        Main.Ozaki2CRT.crt_dgemm!(dR1, dC, dT; num_moduli=15)
        R1_crt = Array(dR1)
        idem_crt = norm(R1_crt * R1_crt - R1_crt) / norm(R1_crt)
        rel_crt = norm(R1_crt - R1_cpu) / norm(R1_cpu)
        logline(@sprintf("\n4. 3D D_{2h} Krein-Cayley GB10 CRT Audit (D_tot=%d, 2 blocks): ||R'^2-R'||/||R'||=%.3e | rel_diff=%.3e | Krein_orth=%.3e",
                         D_tot, idem_crt, rel_crt, krein_sym))
        @assert idem_crt < 1e-12 && rel_crt < 1e-13 && krein_sym < 1e-12
    else
        idem_cpu = norm(R1_cpu * R1_cpu - R1_cpu) / norm(R1_cpu)
        logline(@sprintf("\n4. 3D D_{2h} Krein-Cayley CPU Audit (D_tot=%d, 2 blocks): ||R'^2-R'||/||R'||=%.3e | Krein_orth=%.3e",
                         D_tot, idem_cpu, krein_sym))
        @assert idem_cpu < 1e-12 && krein_sym < 1e-12
    end
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("==================================================================================")
    logline("Full 3D Self-Consistent Triaxial NL3 + 1Dx1Dx1D Cartesian TMR RHB")
    logline("Backend: $(_TRI_HAS_CUDA ? CUDA.name(CUDA.device()) : "CPU")")
    logline("==================================================================================")

    if _TRI_HAS_CUDA && isdefined(Main, :Ozaki2CRT) && Main.Ozaki2CRT.has_gb10_ozaki2()
        W = CUDA.randn(Float64, 512, 512); C = similar(W)
        Main.Ozaki2CRT.crt_dgemm!(C, W, W; num_moduli=15); CUDA.synchronize()
    end

    verify_3d_coulomb_and_tmr(logline)

    logline("\n2. 16O Spherical Validation (3D Cartesian NL3+TMR, N_sh=4 & N_sh=5 vs 2D Cylindrical -128.763 MeV):")
    logline(@sprintf("   %-16s | %5s | %10s | %6s | %6s | %6s | %7s | %8s | %8s | %8s",
                     "Config", "Iters", "E_tot(MeV)", "B/A", "beta", "r_ch", "∫ρ_s/A", "SeaGap", "MaxSchur", "SymLeak"))
    o16_4 = solve_triaxial_3d_nl3_tmr("16O_3D_Nsh4", 8, 8; N_sh=4, N_B=14, N_1d=18, include_uehling=true, use_gpu=_TRI_HAS_CUDA)
    o16_5 = solve_triaxial_3d_nl3_tmr("16O_3D_Nsh5", 8, 8; N_sh=5, N_B=16, N_1d=20, include_uehling=true, use_gpu=_TRI_HAS_CUDA)
    for r in (o16_4, o16_5)
        logline(@sprintf("   %-16s | %5d | %10.3f | %6.3f | %6.4f | %6.3f | %7.5f | %8.2f | %8.2e | %8.2e",
                         r.name, r.iters, r.E_tot, r.B_per_A, r.beta, r.r_ch,
                         r.krein_ratio, r.sea_min, r.max_schur, r.sym_leak))
        @assert r.converged
        @assert abs(r.int_rp - 8.0) < 1e-8 && abs(r.int_rn - 8.0) < 1e-8
        @assert r.sym_leak == 0.0 && r.max_schur < 1e-10 && r.sea_min > 150.0
    end
    @assert abs(o16_5.E_tot - (-128.763)) < 3.0 "16O 3D vs 2D mismatch: $(o16_5.E_tot)"

    logline("\n3. 64Ge Self-Consistent 3D Triaxial (beta, gamma) NL3 + 1Dx1Dx1D TMR Surface (N_sh=5, Z=32, N=32):")
    logline(@sprintf("   %-16s | %5s | %10s | %6s | %6s | %6s | %11s | %7s | %7s | %8s | %8s",
                     "Config", "Iters", "E_tot(MeV)", "B/A", "beta", "gam", "Δp/Δn (MeV)", "∫ρ_s/A", "SeaGap", "MaxSchur", "SymLeak"))

    pts = [
        ("64Ge_sph_00",    0.00,  0.0),
        ("64Ge_tri_g00",   0.22,  0.0),
        ("64Ge_tri_g15",   0.22, 15.0),
        ("64Ge_tri_g30",   0.22, 30.0),
        ("64Ge_tri_g45",   0.22, 45.0),
        ("64Ge_tri_g60",   0.22, 60.0),
    ]
    ge_sols = Any[]
    for (nm, bet, gam) in pts
        sol = solve_triaxial_3d_nl3_tmr(nm, 32, 32; N_sh=5, N_B=16, N_1d=20,
                                        beta_target=bet, gamma_deg_target=gam, C2=0.001, max_iter=220,
                                        include_uehling=true, use_gpu=_TRI_HAS_CUDA)
        push!(ge_sols, sol)
        logline(@sprintf("   %-16s | %5d | %10.3f | %6.3f | %6.4f | %5.1f° | %5.3f/%5.3f | %7.5f | %7.2f | %8.2e | %8.2e",
                         sol.name, sol.iters, sol.E_tot, sol.B_per_A, sol.beta, sol.gamma_deg,
                         sol.delta_p, sol.delta_n, sol.krein_ratio, sol.sea_min, sol.max_schur, sol.sym_leak))
        @assert sol.converged
        @assert abs(sol.int_rp - 32.0) < 1e-8 && abs(sol.int_rn - 32.0) < 1e-8
        @assert sol.sym_leak == 0.0 && sol.max_schur < 1e-10 && sol.sea_min > 120.0 && sol.krein_ratio < 1.0
        @assert sol.delta_p >= 0.0 && sol.delta_n >= 0.0
        if bet > 0.0
            @assert abs(sol.beta - bet) < 0.02
            @assert abs(sol.gamma_deg - gam) < 1.5
        else
            @assert sol.beta < 1e-3
        end
    end
    @assert sum(s.delta_p + s.delta_n for s in ge_sols) > 1.0

    e_g0 = ge_sols[2].E_tot; e_g30 = ge_sols[4].E_tot; e_g60 = ge_sols[6].E_tot
    logline(@sprintf("   Triaxial PES differences at beta=0.22: E(30°)-E(0°)=%+.3f MeV | E(60°)-E(0°)=%+.3f MeV",
                     e_g30 - e_g0, e_g60 - e_g0))

    run_gb10_d2h_crt_check(ge_sols[4], logline)

    logline("\nALL_TRIAXIAL_3D_NL3_TMR_RHB_GB10_PASSED")
    mkpath(dirname(TRI3D_REPORT_PATH))
    write(TRI3D_REPORT_PATH, join(lines, "\n") * "\n")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
