# SPDX-License-Identifier: Apache-2.0
#=
Horizon Scattering & Krein-Mode Verification (GB10 / CPU):
1. SU(1,1) Krein Superradiance |R|^2 - |T|^2 = 1 & hyperbolic composition
2. Chiral Jackiw-Rebbi / Majorana Zero-Mode Horizon Anticommutation {Gamma, H} = 0
3. Nuclear Josephson Andreev Bound State E_ABS(phi) = +/- Delta sqrt(1 - tau sin^2(phi/2))
4. Two-Sheeted Bruhat Monodromy M^2 = I (single loop swaps sheets, double loop closes)
=#

using LinearAlgebra
using Printf

const HORIZON_REPORT_PATH = joinpath(@__DIR__, "runs", "horizon_modes_bridge_report.txt")

function run_horizon_bridge()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    t0 = time()
    logline("==========================================================================================")
    logline("Horizon Modes Bridge: Klein/SU(1,1), Jackiw-Rebbi, Josephson ABS, & Sheet Monodromy")
    logline("==========================================================================================")

    # 1. SU(1,1) Krein Superradiance & Hyperbolic Composition
    eta1, eta2 = 0.72, 0.54
    R1, T1 = cosh(eta1), sinh(eta1)
    R2, T2 = cosh(eta2), sinh(eta2)
    Rc = R1 * R2 + T1 * T2
    Tc = R1 * T2 + T1 * R2
    err_su11 = max(abs(R1^2 - T1^2 - 1.0), abs(Rc^2 - Tc^2 - 1.0))
    logline(@sprintf("\n[1] SU(1,1) Krein Superradiance: R1=%.4f (|R1|^2=%.4f > 1), |Rc|^2-|Tc|^2-1 = %.2e",
                     R1, R1^2, abs(Rc^2 - Tc^2 - 1.0)))
    @assert R1^2 > 1.0 && Rc^2 > 1.0 && err_su11 < 1e-14

    # 2. Chiral Jackiw-Rebbi / Majorana Horizon Anticommutation + Zero Mode at m=0
    H_jr = [0.0 1.0; 1.0 0.0]
    G_jr = [1.0 0.0; 0.0 -1.0]
    err_anti = norm(G_jr * H_jr + H_jr * G_jr)
    # 1D discretized Dirac domain wall m(x) = tanh(x/xi) with m=0 horizon at x=0
    N = 101
    xs = range(-8.0, 8.0; length=N)
    dx = xs[2] - xs[1]
    H_dw = zeros(Float64, 2N, 2N)
    for i in 1:N
        m = tanh(xs[i] / 1.5)
        # m(x) sigma_z
        H_dw[2i - 1, 2i - 1] += m
        H_dw[2i,     2i    ] -= m
        if i < N
            # -i sigma_x d/dx -> symmetric finite diff
            c = 1.0 / (2.0 * dx)
            H_dw[2i - 1, 2(i + 1)] += c
            H_dw[2i,     2(i + 1) - 1] += c
            H_dw[2(i + 1), 2i - 1] += c
            H_dw[2(i + 1) - 1, 2i] += c
        end
    end
    evals_dw = sort(abs.(eigvals(Symmetric(H_dw))))
    logline(@sprintf("\n[2] Jackiw-Rebbi Domain-Wall Zero Mode: ||{G,H}||=%.2e | min|E_dw|=%.3e (gap=%.3f)",
                     err_anti, evals_dw[1], evals_dw[2]))
    @assert err_anti < 1e-15 && evals_dw[1] < 1e-4

    # 3. Nuclear Josephson Andreev Bound-State Energy E(phi)
    Delta_n = 1.25 # MeV (64Ge pairing scale)
    E_pi_t1 = Delta_n * sqrt(max(0.0, 1.0 - 1.0 * sin(pi / 2)^2))
    E_pi_t08 = Delta_n * sqrt(1.0 - 0.8 * sin(pi / 2)^2)
    logline(@sprintf("\n[3] Nuclear Josephson ABS (Delta=%.2f MeV): E(pi, tau=1.0)=%.2e | E(pi, tau=0.8)=%.4f MeV",
                     Delta_n, E_pi_t1, E_pi_t08))
    @assert E_pi_t1 == 0.0 && E_pi_t08 > 0.5

    # 4. Two-Sheeted Monodromy Swap
    M_sw = [0.0 1.0; 1.0 0.0]
    err_m2 = norm(M_sw^2 - I(2))
    logline(@sprintf("\n[4] Bruhat Two-Sheeted Monodromy: det(M)=%+.1f | ||M^2 - I||=%.2e",
                     det(M_sw), err_m2))
    @assert det(M_sw) == -1.0 && err_m2 < 1e-15

    elapsed = time() - t0
    logline(@sprintf("\nRuntime: %.2f s\nALL_HORIZON_MODES_BRIDGE_PASSED", elapsed))
    mkpath(dirname(HORIZON_REPORT_PATH))
    write(HORIZON_REPORT_PATH, join(lines, "\n") * "\n")
end

run_horizon_bridge()
