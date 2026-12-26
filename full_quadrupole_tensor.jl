#!/usr/bin/env julia
"""
Exact Full Harmonic-Oscillator Inter- and Intra-Subshell 3x3 Quadrupole Tensor (Q_tot, gamma)
and Self-Test Suite for 56Ni-core (N=44) and 40Ca-core (N=60) .snt spaces.

Thin wrapper delegating core tensor algebra to `NuclearV2.AMPGCM3D`.
"""

using LinearAlgebra
using Printf
using Serialization

if !isdefined(Main, :solve_hfb_grassmann)
    include(joinpath(@__DIR__, "ge64_hfb_grassmann.jl"))
end

if isdefined(Main, :NuclearV2) && isdefined(Main.NuclearV2, :AMPGCM3D)
    using Main.NuclearV2.AMPGCM3D: half_int_gamma, laguerre_coeffs_halfint, ho_r2_radial,
        build_J_operators, build_full_quadrupole_tensors, quadrupole_tensor_invariants
else
    if !isdefined(@__MODULE__, :AMPGCM3D)
        include(joinpath(@__DIR__, "src", "AMPGCM", "AMPGCM3D.jl"))
    end
    using .AMPGCM3D: half_int_gamma, laguerre_coeffs_halfint, ho_r2_radial,
        build_J_operators, build_full_quadrupole_tensors, quadrupole_tensor_invariants
end

function run_self_tests()
    println("========================================================================================================")
    println("  SELF-TESTS: Exact HO Radial, SU(2) Rank-2 Tensor Commutators, Hermiticity, & SO(3) Invariance")
    println("========================================================================================================")
    @assert abs(ho_r2_radial(1, 1, 1, 1) - 4.5) < 1e-13
    @assert abs(ho_r2_radial(0, 3, 0, 3) - 4.5) < 1e-13
    @assert abs(ho_r2_radial(0, 4, 0, 4) - 5.5) < 1e-13
    @assert abs(ho_r2_radial(0, 3, 1, 1) + sqrt(14.0)) < 1e-13
    println("  [PASS] HO radial <nl|r^2/b^2|n'l'> exact checks (< 1e-13), including <0f|r^2|1p> = -sqrt(14)")

    for (label, snt, A_t) in [
        ("56Ni-core (N=44)", joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt"), 64),
        ("40Ca-core (N=60)", joinpath(@__DIR__, "Ge64_Ca40core_chiEFT.snt"), 64),
    ]
        data = load_snt_mscheme(snt; A_target=A_t)
        J = build_J_operators(data)
        Jp = J.Jx + 1im * J.Jy
        Jm = J.Jx - 1im * J.Jy
        Qfull = build_full_quadrupole_tensors(data; intra_only=false)
        N = length(data.morbs)

        max_herm = maximum(norm(Qfull.Q_cart[a, b]' - Qfull.Q_cart[a, b]) for a in 1:3, b in 1:3)
        max_sym  = maximum(norm(Qfull.Q_cart[a, b] - Qfull.Q_cart[b, a]) for a in 1:3, b in 1:3)
        tr_sum   = norm(Qfull.Q_cart[1, 1] + Qfull.Q_cart[2, 2] + Qfull.Q_cart[3, 3])
        @assert max_herm < 1e-13 && max_sym < 1e-13 && tr_sum < 1e-13

        max_diag = 0.0
        for i in 1:N
            m = data.morbs[i]; orb = data.orbits[m.orbit]
            j = 0.5 * m.j2; mz = 0.5 * m.m2; r2 = 2.0 * orb.n + orb.l + 1.5
            q_exp = -r2 * (3.0 * mz^2 - j * (j + 1.0)) / (2.0 * j * (j + 1.0))
            max_diag = max(max_diag, abs(real(Qfull.Q_cart[3, 3][i, i]) - q_exp))
        end
        @assert max_diag < 1e-13

        max_comm = 0.0
        for mu in -2:2
            k = mu + 3
            max_comm = max(max_comm, norm((J.Jz * Qfull.Q2[k] - Qfull.Q2[k] * J.Jz) - mu * Qfull.Q2[k]))
            rhs_p = mu < 2 ? sqrt(Float64((2 - mu) * (3 + mu))) * Qfull.Q2[k + 1] : zeros(ComplexF64, N, N)
            max_comm = max(max_comm, norm((Jp * Qfull.Q2[k] - Qfull.Q2[k] * Jp) - rhs_p))
            rhs_m = mu > -2 ? sqrt(Float64((2 + mu) * (3 - mu))) * Qfull.Q2[k - 1] : zeros(ComplexF64, N, N)
            max_comm = max(max_comm, norm((Jm * Qfull.Q2[k] - Qfull.Q2[k] * Jm) - rhs_m))
        end
        @assert max_comm < 1e-12

        rng_m = reshape(ComplexF64.(sin.(collect(1:(N * N))) .+ 0.3 .* cos.(collect(1:(N * N)))), N, N)
        rho_rand = 0.5 .* (rng_m .+ rng_m')
        U = exp(-1im * (0.73 * J.Jx - 0.41 * J.Jy + 1.19 * J.Jz))
        rho_rot = U * rho_rand * U'
        inv1 = quadrupole_tensor_invariants(rho_rand, Qfull)
        inv2 = quadrupole_tensor_invariants(rho_rot, Qfull)
        dQtot = abs(inv1.Qtot - inv2.Qtot)
        dGam  = abs(inv1.gamma_deg - inv2.gamma_deg)
        dNorm = abs(inv1.Qtot - inv1.sph_norm)
        @assert dQtot < 1e-11 && dGam < 1e-10 && dNorm < 1e-12
        @printf("  [PASS] %-18s: herm=%.1e traceless=%.1e diag=%.1e SU2=%.1e ΔQtot(rot)=%.1e Δγ(rot)=%.1e |Q-Qsph|=%.1e\n",
                label, max_herm, tr_sum, max_diag, max_comm, dQtot, dGam, dNorm)
    end
end

function compare_intra_vs_full()
    println("\n========================================================================================================")
    println("  CONVERGED HFB STATES: Intra-Subshell Only vs. Full-HO (Intra + Inter-Subshell) Quadrupole Tensor")
    println("========================================================================================================")
    snt56 = joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt")
    snt40 = joinpath(@__DIR__, "Ge64_Ca40core_chiEFT.snt")
    d56 = load_snt_mscheme(snt56; A_target=64)
    d40 = load_snt_mscheme(snt40; A_target=64)
    Q56_intra = build_full_quadrupole_tensors(d56; intra_only=true)
    Q56_full  = build_full_quadrupole_tensors(d56; intra_only=false)
    Q40_intra = build_full_quadrupole_tensors(d40; intra_only=true)
    Q40_full  = build_full_quadrupole_tensors(d40; intra_only=false)

    cases = [
        ("64Ge / 40Ca", joinpath(@__DIR__, "runs", "64Ge", "hfb_ca40_rho.jls"),                    Q40_intra, Q40_full, true),
        ("64Ge / 40Ca", joinpath(@__DIR__, "runs", "64Ge", "hfb_ca40_rho_pbreak.jls"),             Q40_intra, Q40_full, true),
        ("68Se / 56Ni", joinpath(@__DIR__, "runs", "68Se", "68Se_56Ni_oblate_pcons_w0.00.jls"),    Q56_intra, Q56_full, false),
        ("68Se / 56Ni", joinpath(@__DIR__, "runs", "68Se", "68Se_56Ni_prolate_pcons_w0.00.jls"),   Q56_intra, Q56_full, false),
        ("68Se / 40Ca", joinpath(@__DIR__, "runs", "68Se", "68Se_40Ca_oblate_pcons_w0.00.jls"),    Q40_intra, Q40_full, false),
        ("68Se / 40Ca", joinpath(@__DIR__, "runs", "68Se", "68Se_40Ca_prolate_pcons_w0.00.jls"),   Q40_intra, Q40_full, false),
        ("72Kr / 56Ni", joinpath(@__DIR__, "runs", "72Kr", "72Kr_56Ni_oblate_pcons_w0.00.jls"),    Q56_intra, Q56_full, false),
        ("72Kr / 56Ni", joinpath(@__DIR__, "runs", "72Kr", "72Kr_56Ni_default_pbreak_w0.00.jls"),  Q56_intra, Q56_full, false),
        ("72Kr / 56Ni", joinpath(@__DIR__, "runs", "72Kr", "72Kr_56Ni_prolate_pcons_w0.00.jls"),   Q56_intra, Q56_full, false),
        ("72Kr / 40Ca", joinpath(@__DIR__, "runs", "72Kr", "72Kr_40Ca_default_pbreak_w0.00.jls"),  Q40_intra, Q40_full, false),
    ]
    @printf("%-11s | %-34s | %8s %6s | %8s %6s | %s\n",
            "Target", "File", "Q_intra", "γ_int", "Q_full", "γ_full", "Full Eigenvalues (λ1, λ2, λ3)")
    println("-"^118)

    res64 = solve_hfb_grassmann(; max_iter=1500, tol=1e-7, break_parity=false, omega=0.0, verbose=false)
    rho64 = res64.R[1:44, 1:44]
    ii64 = quadrupole_tensor_invariants(rho64, Q56_intra)
    ff64 = quadrupole_tensor_invariants(rho64, Q56_full)
    @printf("%-11s | %-34s | %8.4f %6.2f | %8.4f %6.2f | (%.3f, %.3f, %.3f)\n",
            "64Ge / 56Ni", "solve_hfb_grassmann(w=0.00)", ii64.Qtot, ii64.gamma_deg, ff64.Qtot, ff64.gamma_deg,
            ff64.evals[1], ff64.evals[2], ff64.evals[3])

    for (lbl, path, Qi, Qf, is_raw_rho) in cases
        isfile(path) || continue
        obj = deserialize(path)
        rho = is_raw_rho ? obj : obj[:rho]
        ii = quadrupole_tensor_invariants(rho, Qi)
        ff = quadrupole_tensor_invariants(rho, Qf)
        @printf("%-11s | %-34s | %8.4f %6.2f | %8.4f %6.2f | (%.3f, %.3f, %.3f)\n",
                lbl, basename(path), ii.Qtot, ii.gamma_deg, ff.Qtot, ff.gamma_deg,
                ff.evals[1], ff.evals[2], ff.evals[3])
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_self_tests()
    compare_intra_vs_full()
end
