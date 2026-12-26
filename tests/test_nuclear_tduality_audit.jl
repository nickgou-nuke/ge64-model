#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
tests/test_nuclear_tduality_audit.jl
====================================
Black-box acceptance and regression test suite for `NuclearTDualityAudit.jl`,
covering all four Nuclear T-Duality manifestations, the six named mathematical
audit items, and the Follow-up Modular Timescale T-Duality / Rational Cayley /
Drazin Horizon Benchmark (CPU + GB10 GPU when `CUDA.functional()`).

Generates deterministic audit & benchmark report at:
  runs/nuclear_tduality_audit_report.txt

Run from `/home/goutev/ge64-model`:
  julia tests/test_nuclear_tduality_audit.jl
=#

using Test
using LinearAlgebra
using Printf
using Random

const ROOT_DIR = dirname(@__DIR__)

include(joinpath(ROOT_DIR, "NuclearTDualityAudit.jl"))
using .NuclearTDualityAudit

const _CUDA_MOD_LOADED = get(ENV, "JULIA_SMOKE_CPU_ONLY", "0") != "1" && try
    @eval using CUDA
    CUDA.functional()
catch
    false
end

const _CUDA_AVAILABLE = _CUDA_MOD_LOADED && NuclearTDualityAudit.has_cuda()

function write_audit_report(report_path::String, data::NamedTuple)
    mkpath(dirname(report_path))
    open(report_path, "w") do io
        println(io, "================================================================================")
        println(io, "NUCLEAR T-DUALITY MATHEMATICAL AUDIT & NUMERICAL VERIFICATION REPORT")
        println(io, "================================================================================")
        println(io, "Module: NuclearTDualityAudit.jl")
        @printf(io, "CUDA GB10 Available: %s\n", string(data.cuda_available))
        println(io, "")

        println(io, "[Manifestation 1 & Audit Items 3-4: Narain, Bogoliubov, HFB Grassmannian & Krein Z_P]")
        b = data.bogo
        h = data.hfb
        @printf(io, "  Hadamard H^T H = I err              : %.3e\n", b.hadamard_orth_err)
        @printf(io, "  H Z_P H^T = eta_Narain err          : %.3e\n", b.hadamard_zp_to_eta_err)
        @printf(io, "  Fermionic W^T eta W = eta err       : %.3e  (unitary err: %.3e)\n",
                b.fermionic_eta_transpose_err, b.fermionic_unitary_err)
        @printf(io, "  Fermionic W^dag eta W != eta gap    : %.3e  (n=2 CE gap: %.3e)\n",
                b.fermionic_eta_hermitian_err, b.n2_counterexample_eta_hermitian_err)
        @printf(io, "  Fermionic W^dag Z_P W != Z_P gap    : %.3e  (||V||_F: %.3e; V=0 err: %.3e)\n",
                b.fermionic_krein_zp_err, b.fermionic_v_norm, b.fermionic_v_zero_krein_zp_err)
        @printf(io, "  Bosonic CCR W_B^dag Z_P W_B = Z_P   : %.3e  (non-unitary gap: %.3e)\n",
                b.bosonic_krein_zp_err, b.bosonic_non_unitary_err)
        @printf(io, "  HFB projector R^2=R err / det(R)    : %.3e / %.3e (rank=%d/%d)\n",
                h.R_idempotent_err, h.R_det, h.R_rank, 2 * h.n)
        @printf(io, "  S_R^T eta S_R = -eta err / +eta gap : %.3e / %.3e\n",
                h.S_transpose_reverses_eta_err, h.S_eta_diff)
        @printf(io, "  N=1 SO(2)\\O(1,1) gap                : %.3e  (N=2 SO(4)\\O(2,2) gap: %.3e)\n",
                h.n1_so2_not_onn_gap, h.n2_mc_not_o22_gap)
        @printf(io, "  O(2N) cap O(N,N) ~= O(N)xO(N) err   : %.3e  (comm eta err: %.3e)\n",
                h.inter_onn_err, h.inter_comm_eta_err)
        println(io, "")

        println(io, "[Manifestation 2 & Audit Item 2: Rotor-Vibrator Beta-Scaling]")
        rv = data.rv
        @printf(io, "  I1=%d beta_min=%.6f E_min=%.6f | I2=%d beta_min=%.6f E_min=%.6f\n",
                rv.I1, rv.eq1.beta_min, rv.eq1.E_min, rv.I2, rv.eq2.beta_min, rv.eq2.E_min)
        @printf(io, "  Levelwise inversion max err (I1/I2) : %.3e / %.3e\n",
                rv.levelwise_err_I1, rv.levelwise_err_I2)
        @printf(io, "  Beta_min scaling ratio err          : %.3e\n", rv.scaling_ratio_err)
        @printf(io, "  Min simultaneous universal-b0 gap   : %.3e\n", rv.min_simultaneous_violation)
        @printf(io, "  Centrifugal blowup E(I1, 1e-3)      : %.3e\n", rv.blowup_energies[end])
        println(io, "")

        println(io, "[Manifestation 3 & Audit Item 1: Pairing Gauge Circle & Weyl Shift]")
        pg = data.pg
        @printf(io, "  Finite-dim Tr([N, Phi])             : %.3e + %.3ei (naive -i*d = %.1fi)\n",
                real(pg.trace_comm), imag(pg.trace_comm), imag(pg.trace_expected_naive))
        @printf(io, "  Eigenstate <n|[N, Phi]|n>           : %.3e + %.3ei\n",
                real(pg.eigenstate_comm), imag(pg.eigenstate_comm))
        @printf(io, "  Sawtooth naive CCR err vs boundary  : %.3e vs %.3e\n",
                pg.sawtooth_naive_ccr_err, pg.sawtooth_with_boundary_defect_err)
        @printf(io, "  Interior Weyl [N, U_1] = U_1 err    : %.3e\n", pg.weyl_interior_err)
        @printf(io, "  Holevo/Robertson margin (coherent)  : %.6e >= 0 (LHS=%.6e, RHS=%.6e)\n",
                pg.coherent_margin, pg.coherent_lhs, pg.coherent_rhs)
        println(io, "")

        println(io, "[Manifestation 4 & Audit Items 5-6: Meyer-ter-Vehn, Elliott SU(3), Modular Z, Skyrmion, TMR]")
        mv = data.mv
        @printf(io, "  1p-PRM Hodge isospectrality max err : %.3e\n", data.prm_hodge_err)
        @printf(io, "  Single-j BCS (-kappa, +lambda) err  : %.3e\n", mv.bcs_negk_same_lam_err)
        @printf(io, "  Single-j BCS (-kappa, -lambda) break: %.3e  (wrong sign counterexample)\n",
                mv.bcs_negk_flip_lam_break)
        @printf(io, "  Single-j BCS (+kappa, -lambda) err  : %.3e\n", mv.bcs_posk_flip_lam_err)
        @printf(io, "  Multi-j (-kappa, +lambda) err       : %.3e  (same-sign lambda preserves shifted shells)\n",
                mv.multi_j_negk_same_lam_err)
        @printf(io, "  Multi-j (-kappa, -lambda) break     : %.3e  (spin-orbit + flipped lambda obstruction)\n",
                mv.multi_j_negk_flip_lam_break)
        @printf(io, "  Multi-j (+kappa, -lambda) break     : %.3e  (fixed-kappa spin-orbit obstruction)\n",
                mv.multi_j_posk_flip_lam_break)
        @printf(io, "  Bayman-Bohr SU(3) (8Be,12C,16O,20Ne): %s\n", data.su3_summary)
        @printf(io, "  Finite-dim modular |Z(iy)-Z(i/y)|   : %.6e (y=%.1f)\n",
                data.z_noninv_gap, data.z_probe_y)
        @printf(io, "  Skyrmion hedgehog baryon number B   : %.10f\n", data.skyrmion_B)
        @printf(io, "  Contact UV slope ratio / TMR conv   : %.6f (exact=%.6f) / %.3e\n",
                data.contact_slope_est, data.contact_slope_exact, data.tmr_tail_diff)
        println(io, "")

        println(io, "[Follow-up: Modular Timescale T-Duality, Rational Cayley & Drazin Horizon]")
        @printf(io, "  Drazin scalar Omega=2: C(2e6)=%.6f vs Omega^D=%.6f\n",
                data.scalar_large_tau, 0.5)
        @printf(io, "  Drazin nilp index-2 ||C(1e3*N)||_F  : %.3e (linear O(tau) divergence)\n",
                data.nilp_large_tau_norm)
        @printf(io, "  Drazin core reflection ||C(tau*X)P+P|| (tau=1e5): %.3e\n",
                data.core_reflection_err)
        @printf(io, "  Bruhat-pole guard fallback mode     : %s (sigma_min=%.3e)\n",
                string(data.bruhat_mode), data.bruhat_sigma_min)
        println(io, "")

        for (label, bmark) in data.benchmarks
            println(io, "=== Modular Timescale Round-Trip Benchmark ($label, dim=$(bmark.n), GPU=$(bmark.used_gpu)) ===")
            @printf(io, "  Skew-sym ||Omega^T+Omega||=%.2e | Krein-skew ||Omega^T J+J Omega||=%.2e (max|Re lam|=%.4f)\n",
                    bmark.skew_err, bmark.krein_skew_err, bmark.krein_max_real_eig)
            @printf(io, "  Min Bruhat pole dist (skew / krein): %.3e / %.3e\n",
                    bmark.min_bruhat_dist_skew, bmark.min_bruhat_dist_krein)
            println(io, "  -------------------------------------------------------------------------------------------")
            println(io, "  tau         | Skew Cayley err | Skew Exp err   | Krein Cayley err | Krein Exp err  | ||exp(t*K)||")
            println(io, "  -------------------------------------------------------------------------------------------")
            for (rs, rk) in zip(bmark.skew_results, bmark.krein_results)
                @printf(io, "  %-11.3e | %-15.3e | %-14.3e | %-16.3e | %-14.3e | %.3e\n",
                        rs.tau, rs.cayley_err, rs.exp_err, rk.cayley_err, rk.exp_err, rk.exp_norm)
            end
        println(io, "  -------------------------------------------------------------------------------------------")
        println(io, "")
        end
        if data.all_passed
            println(io, "ALL_NUCLEAR_TDUALITY_AUDIT_TESTS_PASSED")
        else
            println(io, "NUCLEAR_TDUALITY_AUDIT_TESTS_FAILED")
        end
    end
end

@testset "Nuclear T-Duality Audit & Verification Suite" begin

    report_acc = Dict{Symbol,Any}()
    report_acc[:cuda_available] = _CUDA_AVAILABLE

    # ==========================================================================
    # 1. Manifestation 1 & Audit Items 3–4: Narain, Bogoliubov, HFB & Krein Z_P
    # ==========================================================================
    @testset "1. Manifestation 1 & Audit Items 3-4: Bogoliubov, HFB & Krein Z_P" begin
        for n in (2, 4, 6)
            eta_r = nambu_eta(n; T=Float64)
            zp_r = krein_zp(n; T=Float64)
            H = hadamard_nambu(n; T=Float64)
            Cmaj = majorana_transform(n)
            Id_2n = Matrix{Float64}(I, 2n, 2n)

            @test size(eta_r) == (2n, 2n)
            @test norm(eta_r * eta_r - Id_2n) < 1e-14
            @test norm(transpose(eta_r) - eta_r) < 1e-14
            @test norm(transpose(H) * H - Id_2n) < 1e-14
            @test norm(H * zp_r * transpose(H) - eta_r) < 1e-14
            @test norm(Cmaj * ComplexF64.(eta_r) * transpose(Cmaj) - Matrix{ComplexF64}(I, 2n, 2n)) < 1e-14
            @test norm(Cmaj' * Cmaj - Matrix{ComplexF64}(I, 2n, 2n)) < 1e-14

            res_b = audit_bogoliubov_and_krein(; n=n, seed=20261219 + n)
            @test res_b.hadamard_orth_err < 1e-13
            @test res_b.hadamard_zp_to_eta_err < 1e-13
            @test res_b.fermionic_is_valid
            @test res_b.fermionic_unitary_err < 1e-12
            @test res_b.fermionic_eta_transpose_err < 1e-12
            @test res_b.fermionic_eta_hermitian_err > 1e-2
            @test res_b.fermionic_v_norm > 1e-2
            @test res_b.fermionic_krein_zp_err > 1e-2
            @test res_b.fermionic_v_zero_krein_zp_err < 1e-12

            @test res_b.n2_counterexample_is_fermionic
            @test res_b.n2_counterexample_eta_transpose_err < 1e-13
            @test res_b.n2_counterexample_eta_hermitian_err > 1.0
            @test res_b.n2_counterexample_krein_zp_err > 1.0

            @test res_b.bosonic_is_valid
            @test res_b.bosonic_krein_zp_err < 1e-12
            @test res_b.bosonic_non_unitary_err > 1e-2

            res_h = audit_hfb_projector_vs_onn(; n=n, seed=20261219 + n)
            @test res_h.R_idempotent_err < 1e-12
            @test res_h.R_det < 1e-12
            @test res_h.R_rank == n
            @test res_h.S_transpose_reverses_eta_err < 1e-12
            @test res_h.S_eta_diff > 1.0
            @test res_h.real_S_anticomm_eta_err < 1e-12
            @test abs(res_h.n1_so2_det - 1.0) < 1e-14
            @test res_h.n1_so2_reverses_eta_err < 1e-14
            @test res_h.n1_so2_not_onn_gap > 1.0
            @test res_h.n2_majorana_imag_err < 1e-13
            @test res_h.n2_mc_orth_err < 1e-13
            @test abs(res_h.n2_mc_det - 1.0) < 1e-13
            @test res_h.n2_mc_not_o22_gap > 1.0
            @test res_h.inter_orth_err < 1e-13
            @test res_h.inter_onn_err < 1e-13
            @test res_h.inter_comm_eta_err < 1e-13
            @test res_h.inter_offdiag_err < 1e-13

            if n == 4
                report_acc[:bogo] = res_b
                report_acc[:hfb] = res_h
            end
        end

        # Independent black-box checks:
        # 1) Fermionic CAR Bogoliubov with V=0 preserves Z_P while nonzero V violates it
        rng = MersenneTwister(4242)
        U_unpaired = Matrix(qr(randn(rng, ComplexF64, 3, 3)).Q)
        V_zero = zeros(ComplexF64, 3, 3)
        @test is_fermionic_bogoliubov(U_unpaired, V_zero)
        @test is_bosonic_bogoliubov(U_unpaired, V_zero)

        # Invalid matrix rejection
        @test !is_fermionic_bogoliubov(2.0 .* U_unpaired, V_zero)
        @test !is_bosonic_bogoliubov(2.0 .* U_unpaired, V_zero)

        # Explicit fermionic vs bosonic Krein Z_P check on n=2
        th = 0.45
        U_f = ComplexF64[cos(th) 0; 0 cos(th)]
        V_f = ComplexF64[0 sin(th)*im; -sin(th)*im 0]
        W_f = bogoliubov_matrix(U_f, V_f)
        zp2 = krein_zp(2)
        eta2 = nambu_eta(2)
        @test is_fermionic_bogoliubov(U_f, V_f)
        @test !is_bosonic_bogoliubov(U_f, V_f)
        @test norm(transpose(W_f) * eta2 * W_f - eta2) < 1e-13
        @test norm(W_f' * eta2 * W_f - eta2) > 0.5
        @test norm(W_f' * zp2 * W_f - zp2) > 0.5

        U_b = ComplexF64[cosh(th) 0; 0 cosh(th)]
        V_b = ComplexF64[0 sinh(th); sinh(th) 0]
        W_b = bogoliubov_matrix(U_b, V_b)
        @test is_bosonic_bogoliubov(U_b, V_b)
        @test !is_fermionic_bogoliubov(U_b, V_b)
        @test norm(W_b' * zp2 * W_b - zp2) < 1e-13
    end

    # ==========================================================================
    # 2. Manifestation 2 & Audit Item 2: Rotor–Vibrator β-Scaling
    # ==========================================================================
    @testset "2. Manifestation 2 & Audit Item 2: Rotor-Vibrator Beta-Scaling" begin
        param_sets = [
            (hbar=1.0, kappa_J=1.0, C=1.0),
            (hbar=197.327, kappa_J=35.0, C=42.0),
            (hbar=1.0, kappa_J=12.5, C=8.3),
        ]

        for p in param_sets
            eq0 = rotor_vibrator_equilibrium(0; hbar=p.hbar, kappa_J=p.kappa_J, C=p.C)
            @test eq0.beta_min == 0.0 && eq0.E_min == 0.0
            @test rotor_vibrator_energy(0, 0.0; hbar=p.hbar, kappa_J=p.kappa_J, C=p.C) == 0.0

            for I_spin in (1, 2, 4, 6, 10)
                eq = rotor_vibrator_equilibrium(I_spin; hbar=p.hbar, kappa_J=p.kappa_J, C=p.C)
                expected_bmin = ((p.hbar^2 * I_spin * (I_spin + 1.0)) / (p.kappa_J * p.C))^0.25
                @test abs(eq.beta_min - expected_bmin) / expected_bmin < 1e-13
                # AM-GM equipartition
                @test abs(eq.E_rot - eq.E_pot) / eq.E_min < 1e-13
                @test abs(eq.E_rot + eq.E_pot - eq.E_min) / eq.E_min < 1e-13
                @test abs(rotor_vibrator_energy(I_spin, eq.beta_min; hbar=p.hbar, kappa_J=p.kappa_J, C=p.C) - eq.E_min) / eq.E_min < 1e-13

                # Strict minimum and levelwise inversion symmetry E(I, beta_min^2 / beta) == E(I, beta)
                for factor in (0.25, 0.6, 1.5, 3.2)
                    b = factor * eq.beta_min
                    E_b = rotor_vibrator_energy(I_spin, b; hbar=p.hbar, kappa_J=p.kappa_J, C=p.C)
                    E_inv = rotor_vibrator_energy(I_spin, eq.beta_min^2 / b; hbar=p.hbar, kappa_J=p.kappa_J, C=p.C)
                    @test E_b > eq.E_min
                    @test abs(E_b - E_inv) / E_b < 1e-13
                end

                # Centrifugal blowup as beta -> 0+
                @test isinf(rotor_vibrator_energy(I_spin, 0.0; hbar=p.hbar, kappa_J=p.kappa_J, C=p.C))
                e_1e1 = rotor_vibrator_energy(I_spin, 1e-1; hbar=p.hbar, kappa_J=p.kappa_J, C=p.C)
                e_1e3 = rotor_vibrator_energy(I_spin, 1e-3; hbar=p.hbar, kappa_J=p.kappa_J, C=p.C)
                @test e_1e3 > 1e3 * e_1e1
            end

            # Simultaneous violation across distinct I1 != I2
            rv = audit_no_universal_tduality(; I1=2, I2=6, hbar=p.hbar, kappa_J=p.kappa_J, C=p.C)
            @test rv.levelwise_err_I1 / rv.eq1.E_min < 1e-12
            @test rv.levelwise_err_I2 / rv.eq2.E_min < 1e-12
            @test rv.scaling_ratio_err < 1e-13
            @test rv.min_simultaneous_violation > 1e-2
            @test issorted(rv.blowup_energies)
        end

        # Independent sweep across arbitrary universal beta_0 candidates
        for (I1, I2) in ((2, 4), (2, 8), (4, 10))
            for b0 in (0.15, 0.5, 1.0, 1.75, 4.0)
                b_probe = abs(b0 - 0.8) > 0.1 ? 0.8 : 1.9
                d1 = abs(rotor_vibrator_energy(I1, b0^2 / b_probe) - rotor_vibrator_energy(I1, b_probe))
                d2 = abs(rotor_vibrator_energy(I2, b0^2 / b_probe) - rotor_vibrator_energy(I2, b_probe))
                @test max(d1, d2) > 1e-2
            end
        end

        report_acc[:rv] = audit_no_universal_tduality(; I1=2, I2=4, hbar=1.0, kappa_J=1.0, C=1.0)
    end

    # ==========================================================================
    # 3. Manifestation 3 & Audit Item 1: Pairing Gauge Circle & Weyl Shift
    # ==========================================================================
    @testset "3. Manifestation 3 & Audit Item 1: Pairing Gauge Circle & Weyl Shift" begin
        Nmax = 12
        ops = build_pairing_circle_operators(Nmax)
        dim = ops.dim
        Id = Matrix{ComplexF64}(I, dim, dim)

        # Unitarity of cyclic Weyl shift U1 and Hermiticity of C, S, N, Phi_saw
        @test norm(ops.U1' * ops.U1 - Id) < 1e-14
        @test norm(ops.C_op - ops.C_op') < 1e-14
        @test norm(ops.S_op - ops.S_op') < 1e-14
        @test norm(ops.N_op - ops.N_op') < 1e-14
        @test norm(ops.Phi_saw - ops.Phi_saw') < 1e-14

        # Interior Weyl relations [N, U_k] = k U_k for k = 1, 2, 3 and [N, C] = i S, [N, S] = -i C
        @test ops.weyl_interior_err < 1e-13
        @test ops.cos_interior_err < 1e-13
        @test ops.sin_interior_err < 1e-13
        for k in (1, 2, 3)
            Uk = ops.U1^k
            interior_k = (k + 1):(dim - k)
            @test norm((ops.N_op * Uk - Uk * ops.N_op - k .* Uk)[:, interior_k]) < 1e-13
            @test norm((Uk' * ops.N_op * Uk - ops.N_op - k .* Id)[:, interior_k]) < 1e-13
        end

        # Sawtooth boundary defect vs naive CCR
        @test ops.sawtooth_naive_ccr_err > 1.0
        @test ops.sawtooth_with_boundary_defect_err < 1e-12

        # Finite-dimensional trace obstruction Tr([N, Phi]) = 0 != -i d for arbitrary Phi
        rng = MersenneTwister(3333)
        Phi_rand = randn(rng, ComplexF64, dim, dim)
        @test abs(tr(ops.N_op * Phi_rand - Phi_rand * ops.N_op)) < 1e-12
        @test abs(tr(ops.N_op * ops.Phi_saw - ops.Phi_saw * ops.N_op) - (-im * dim)) > dim - 1e-10

        # Eigenstate commutator vanishing <n | [N, Phi] | n> = 0 != -i
        eig_idx = Nmax + 1  # |n=0>
        psi_eig = zeros(ComplexF64, dim)
        psi_eig[eig_idx] = 1.0
        u_eig = pairing_circle_uncertainty(ops, psi_eig)
        @test abs(u_eig.trace_comm) < 1e-12
        @test abs(u_eig.state_comm_saw_expect) < 1e-13
        @test abs(dot(psi_eig, (ops.N_op * Phi_rand - Phi_rand * ops.N_op) * psi_eig)) < 1e-13
        @test u_eig.varN < 1e-14
        @test u_eig.robertson_satisfied

        # Coherent-like phase-localized Gaussian state and 3-mode state Robertson uncertainty
        psi_coh = ComplexF64[exp(-0.25 * (n^2)) * exp(0.2im * n) for n in ops.ns]
        u_coh = pairing_circle_uncertainty(ops, psi_coh)
        @test u_coh.robertson_satisfied
        @test u_coh.margin >= -1e-13
        @test u_coh.rhs > 0.1

        psi_3 = zeros(ComplexF64, dim)
        psi_3[Nmax] = 0.5
        psi_3[Nmax + 1] = 1.0 / sqrt(2.0)
        psi_3[Nmax + 2] = 0.5
        u_3 = pairing_circle_uncertainty(ops, psi_3)
        @test u_3.robertson_satisfied
        @test u_3.rhs > 0.1

        # Pairing rotation (quadratic in N - N0) vs pairing vibration (linear harmonic in phonons)
        N0 = 32
        J_pair = 4.0
        er_m2 = pairing_rotor_energy(N0 - 2; N0=N0, E0=1.0, lambda=0.5, J_pair=J_pair)
        er_0  = pairing_rotor_energy(N0;     N0=N0, E0=1.0, lambda=0.5, J_pair=J_pair)
        er_p2 = pairing_rotor_energy(N0 + 2; N0=N0, E0=1.0, lambda=0.5, J_pair=J_pair)
        @test abs((er_p2 - 2 * er_0 + er_m2) - (4.0 / J_pair)) < 1e-13

        ev_00 = pairing_vibrator_energy(0, 0, 1.4, 2.1; E0=0.0)
        ev_10 = pairing_vibrator_energy(1, 0, 1.4, 2.1; E0=0.0)
        ev_01 = pairing_vibrator_energy(0, 1, 1.4, 2.1; E0=0.0)
        @test abs(ev_00 - 0.5 * (1.4 + 2.1)) < 1e-14
        @test abs((ev_10 - ev_00) - 1.4) < 1e-14
        @test abs((ev_01 - ev_00) - 2.1) < 1e-14

        report_acc[:pg] = (
            trace_comm=u_eig.trace_comm,
            trace_expected_naive=u_eig.trace_expected_naive,
            eigenstate_comm=u_eig.state_comm_saw_expect,
            sawtooth_naive_ccr_err=ops.sawtooth_naive_ccr_err,
            sawtooth_with_boundary_defect_err=ops.sawtooth_with_boundary_defect_err,
            weyl_interior_err=ops.weyl_interior_err,
            coherent_margin=u_coh.margin,
            coherent_lhs=u_coh.lhs,
            coherent_rhs=u_coh.rhs,
        )
    end

    # ==========================================================================
    # 4. Manifestation 4 & Audit Items 5–6: Meyer-ter-Vehn, SU(3), Modular Z, Skyrmion, TMR
    # ==========================================================================
    @testset "4. Manifestation 4 & Audit Items 5-6: Meyer-ter-Vehn, SU(3), Modular Z & TMR" begin
        # 4a. Single-j Meyer-ter-Vehn 1p-PRM Hodge isospectrality (gamma, +kappa) <-> (60-gamma, -kappa)
        A_vec = (0.045, 0.018, 0.072)
        A_swap = (A_vec[1], A_vec[3], A_vec[2])
        max_prm_err = 0.0
        for (I_tot, j, gam, kap) in ((5.5, 5.5, 18.0, 0.32), (7.5, 3.5, 27.0, 0.41), (9.0, 4.0, 12.5, 0.25))
            p_orig = build_1p_prm_audit(I_tot, j, A_vec, gam, kap)
            p_dual = build_1p_prm_audit(I_tot, j, A_swap, 60.0 - gam, -kap)
            err = maximum(abs.(p_orig.evals .- p_dual.evals))
            max_prm_err = max(max_prm_err, err)
            @test err < 1e-12
            # Fixed-+kappa single-j Nilsson negates spectrum
            p_fixedk = build_1p_prm_audit(I_tot, j, A_swap, 60.0 - gam, kap)
            e_n_orig = sort(eigvals(Symmetric(p_orig.h_def)))
            e_n_dual_negk = sort(eigvals(Symmetric(p_dual.h_def)))
            e_n_dual_posk = sort(eigvals(Symmetric(p_fixedk.h_def)))
            @test norm(e_n_orig - e_n_dual_negk) < 1e-12
            @test norm(e_n_orig + reverse(e_n_dual_posk)) < 1e-12
        end
        report_acc[:prm_hodge_err] = max_prm_err

        # 4b. BCS sign-convention audit & multi-j spin-orbit splitting counterexample
        mv = audit_meyer_ter_vehn_multi_j(; j_a=3.5, j_b=5.5, gamma_deg=22.0,
                                          kappa=0.35, eps_split=2.5, lambda=0.8, delta=1.1)
        @test mv.single_j_hodge_spec_err < 1e-12
        @test mv.single_j_fixed_kappa_neg_err < 1e-12
        @test mv.bcs_negk_same_lam_err < 1e-12
        @test mv.bcs_negk_flip_lam_break > 0.5   # wrongly negating lambda under -kappa breaks BCS!
        @test mv.bcs_posk_flip_lam_err < 1e-12
        @test mv.multi_j_negk_same_lam_err < 1e-12
        @test mv.multi_j_negk_flip_lam_break > 0.5
        @test mv.multi_j_posk_flip_lam_break > 0.5
        # Verify eps_split != 0 breaks fixed-kappa (gamma, +kappa, +lambda) <-> (60-gamma, +kappa, -lambda)
        # AND breaks (gamma, +kappa, +lambda) <-> (60-gamma, -kappa, -lambda)
        report_acc[:mv] = mv

        # Explicit independent BCS counterexample check
        Ja = spin_ops_audit(4.5; valence_anom=true)
        ea = sort(eigvals(Symmetric(nilsson_single_j(Ja, 20.0, 0.4))))
        ea_nk = sort(eigvals(Symmetric(nilsson_single_j(Ja, 40.0, -0.4))))
        @test norm(sort(bcs_quasiparticle_energies(ea, 0.7, 1.0)) -
                   sort(bcs_quasiparticle_energies(ea_nk, 0.7, 1.0))) < 1e-12
        @test norm(sort(bcs_quasiparticle_energies(ea, 0.7, 1.0)) -
                   sort(bcs_quasiparticle_energies(ea_nk, -0.7, 1.0))) > 0.5

        # 4c. Bayman-Bohr / Elliott SU(3) Casimir & leading irreps
        expected_irreps = [
            (4,  (0, 0), 0),
            (8,  (4, 0), 28),
            (12, (0, 4), 28),
            (16, (0, 0), 0),
            (20, (8, 0), 88),
            (24, (8, 4), 148),
            (40, (0, 0), 0),
        ]
        for (A, irrep, c2) in expected_irreps
            @test bayman_bohr_leading_irrep(A) == irrep
            @test elliott_su3_casimir(irrep[1], irrep[2]) == c2
            @test elliott_qq(irrep[1], irrep[2], 0) == 4 * c2
            @test elliott_qq(irrep[1], irrep[2], 2) == 4 * c2 - 18
        end
        report_acc[:su3_summary] = "8Be=(4,0)[C2=28], 12C=(0,4)[C2=28], 16O=(0,0)[C2=0], 20Ne=(8,0)[C2=88]"

        # 4d. Finite-dim modular non-invariance Z(iy) != Z(i/y)
        energies = [0.0, 0.5, 1.2, 2.4, 3.8]
        D_dim = length(energies)
        for y in (2.0, 5.0, 20.0)
            z_iy = real(finite_partition_Z(energies, im * y))
            z_inv = real(finite_partition_Z(energies, im / y))
            @test abs(imag(finite_partition_Z(energies, im * y))) < 1e-15
            @test z_iy < z_inv
            @test abs(z_iy - z_inv) > 0.2
        end
        # No modular weight w in R can make y^w Z(i/y) == Z(iy) across y in {2, 5, 20}
        for w in (-2.0, -1.0, 0.0, 1.0, 2.0)
            max_w_gap = maximum(
                abs(real(finite_partition_Z(energies, im * y)) -
                    (y^w) * real(finite_partition_Z(energies, im / y)))
                for y in (2.0, 5.0, 20.0)
            )
            @test max_w_gap > 0.5
        end
        # Asymptotics as y -> infinity: Z(iy) -> d0 = 1, Z(i/y) -> D = 5
        @test abs(real(finite_partition_Z(energies, 50.0im)) - 1.0) < 1e-12
        @test abs(real(finite_partition_Z(energies, (1.0 / 5000.0) * im)) - D_dim) < 1e-2
        report_acc[:z_probe_y] = 5.0
        report_acc[:z_noninv_gap] = abs(real(finite_partition_Z(energies, 5.0im)) -
                                        real(finite_partition_Z(energies, 0.2im)))

        # 4e. Skyrmion B ≈ 1 hedgehog winding
        r_vals = collect(range(0.0, 25.0; length=4001))
        f_rat = [2.0 * atan(1.0, r^2) for r in r_vals]  # f(0)=pi, f(inf)->0
        B_rat = skyrmion_baryon_number_hedgehog(f_rat, r_vals)
        f_exp = [pi * exp(-r) for r in r_vals]
        B_exp = skyrmion_baryon_number_hedgehog(f_exp, r_vals)
        @test abs(B_rat - 1.0) < 1e-4
        @test abs(B_exp - 1.0) < 1e-7
        report_acc[:skyrmion_B] = B_exp

        # 4f. Contact linear UV divergence vs Gaussian TMR (a = 0.644 fm) exponential convergence
        Lam_vals = [10.0, 20.0, 50.0, 100.0, 200.0]
        gap = pairing_gap_integrals(Lam_vals; delta=1.2, mu=30.0, a_tmr=0.644)
        # Linear UV divergence: contact grows monotonically and contact(Lambda)/Lambda -> m*/hbar^2
        @test issorted(gap.contact)
        slope_200 = (gap.contact[end] - gap.contact[end - 1]) / (Lam_vals[end] - Lam_vals[end - 1])
        @test abs(slope_200 - gap.asymptotic_slope) / gap.asymptotic_slope < 5e-3
        # Gaussian TMR converges exponentially fast: difference between Lambda=50 and 200 is machine zero
        @test abs(gap.tmr[end] - gap.tmr[3]) < 1e-12
        @test gap.contact[end] > 10.0 * gap.tmr[end]
        report_acc[:contact_slope_est] = slope_200
        report_acc[:contact_slope_exact] = gap.asymptotic_slope
        report_acc[:tmr_tail_diff] = abs(gap.tmr[end] - gap.tmr[3])
    end

    # ==========================================================================
    # 5. Follow-up: Modular Timescale T-Duality, Rational Cayley & Drazin Horizon
    # ==========================================================================
    @testset "5. Follow-up: Rational Cayley, Drazin Horizon & Modular Timescale Benchmark" begin
        # 5a. Drazin inverse axioms across index 0, 1, 2, and pure nilpotent matrices
        S = [1.0 0.3 -0.2 0.1; 0.0 1.2 0.4 -0.3; 0.1 -0.2 0.9 0.2; -0.1 0.1 0.0 1.1]
        X_idx0 = S * Diagonal([2.0, -3.0, 0.5, 1.5]) / S
        X_idx1 = S * [2.0 0.5 0.0 0.0; 0.0 -1.5 0.0 0.0; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0] / S
        X_idx2 = S * [2.5 0.4 0.0 0.0; 0.0 -1.2 0.0 0.0; 0.0 0.0 0.0 1.0; 0.0 0.0 0.0 0.0] / S
        X_nilp3 = [0.0 1.0 0.0; 0.0 0.0 1.0; 0.0 0.0 0.0]

        for (X, expected_idx) in ((X_idx0, 0), (X_idx1, 1), (X_idx2, 2), (X_nilp3, 3))
            dr = drazin_inverse_core_nilp(X)
            @test dr.index == expected_idx
            @test norm(X * dr.X_D - dr.X_D * X) < 1e-12
            @test norm(dr.X_D * X * dr.X_D - dr.X_D) < 1e-12
            kpow = max(1, expected_idx)
            @test norm((X - (X * X) * dr.X_D)^kpow) < 1e-12
            @test norm(dr.P - X * dr.X_D) < 1e-12
            @test norm(dr.P * dr.P - dr.P) < 1e-12
            @test norm(dr.P * dr.Q) < 1e-12
            @test norm(dr.P + dr.Q - I) < 1e-12
        end

        # 5b. cayley_drazin_horizon annihilates horizon kernel I - X X_D and matches cayley_rational when invertible
        G_inv = [0.2 -0.7 0.1; 0.4 0.3 -0.2; -0.1 0.5 0.6]
        cr_inv = cayley_rational(G_inv)
        cd_inv = cayley_drazin_horizon(G_inv)
        @test cr_inv.mode == :exact_cayley
        @test cd_inv.index == 0
        @test norm(cr_inv.C - cd_inv.C) < 1e-12
        @test norm(cr_inv.C * cayley_rational(-G_inv).C - I) < 1e-12

        # Singular G where X = I + G has Drazin index 2
        X_sing = S * [1.5 0.2 0.0 0.0; 0.0 -0.8 0.0 0.0; 0.0 0.0 0.0 1.0; 0.0 0.0 0.0 0.0] / S
        G_sing = X_sing - I
        dh_sing = cayley_drazin_horizon(G_sing)
        @test dh_sing.index == 2
        @test norm(dh_sing.C * (I - X_sing * dh_sing.X_D)) < 1e-12
        @test norm(dh_sing.C - (2.0 .* dh_sing.X_D .- X_sing * dh_sing.X_D)) < 1e-12

        # 5c. Bruhat-pole guard in cayley_rational
        cr_sing = cayley_rational(G_sing; pole_tol=1e-10)
        @test cr_sing.mode == :drazin_fallback
        @test cr_sing.sigma_min < 1e-10
        @test norm(cr_sing.C - dh_sing.C) < 1e-12

        # Near-pole trigger within pole_tol
        G_nearpole = Diagonal([-1.0 + 1e-12, 0.3, -0.4])
        cr_near = cayley_rational(G_nearpole; pole_tol=1e-10)
        @test cr_near.mode == :drazin_fallback
        report_acc[:bruhat_mode] = cr_sing.mode
        report_acc[:bruhat_sigma_min] = cr_sing.sigma_min

        # 5d. Scalar Omega = 2, index-2 nilpotent O(tau) divergence, and Drazin core reflection C(tau*Omega)*P -> -P
        Omega_scalar = fill(2.0, 1, 1)
        tau_big = 1.0e6
        c_scalar = cayley_rational(tau_big .* Omega_scalar).C[1, 1]
        @test abs(c_scalar - (-1.0)) < 1e-5
        @test abs(c_scalar - 0.5) > 1.4

        Omega_nilp2 = [0.0 1.0; 0.0 0.0]
        norms_nilp = Float64[]
        for tau_n in (10.0, 100.0, 1000.0)
            Cn = cayley_rational(tau_n .* Omega_nilp2).C
            @test norm(Cn - (I - 2.0 * tau_n .* Omega_nilp2)) < 1e-12
            push!(norms_nilp, norm(Cn))
        end
        @test norms_nilp[2] / norms_nilp[1] > 9.5
        @test norms_nilp[3] / norms_nilp[2] > 9.5

        dr_core = drazin_inverse_core_nilp(X_idx2)
        C_large = cayley_rational(1.0e5 .* X_idx2).C
        core_refl_err = norm(C_large * dr_core.P + dr_core.P)
        @test core_refl_err < 1e-4

        report_acc[:scalar_large_tau] = c_scalar
        report_acc[:nilp_large_tau_norm] = norms_nilp[end]
        report_acc[:core_reflection_err] = core_refl_err

        # 5e. Modular Timescale Cayley vs. exp benchmark across tau in [1e-3, 1e3] (CPU & GPU)
        taus = 10.0 .^ range(-3, 3; length=13)
        b_cpu = benchmark_modular_timescale_cayley_vs_exp(; n=16, taus=taus, use_gpu=false)
        @test !b_cpu.used_gpu
        @test b_cpu.skew_err < 1e-13
        @test b_cpu.krein_skew_err < 1e-13
        @test b_cpu.min_bruhat_dist_skew > 1e-3
        @test b_cpu.min_bruhat_dist_krein > 1e-3
        @test all(r.cayley_err < 1e-10 for r in b_cpu.skew_results)
        @test all(r.exp_err < 1e-10 for r in b_cpu.skew_results)
        @test all(r.cayley_err < 1e-10 for r in b_cpu.krein_results)
        @test all(r.mode == :exact_cayley for r in b_cpu.krein_results)
        # Indefinite Krein-skew exp blows up for large tau while Cayley stays bounded
        @test b_cpu.krein_results[end].exp_norm > 1e10
        @test b_cpu.krein_results[end].exp_err > 1e10

        benchmarks = Tuple{String,Any}[("CPU", b_cpu)]
        if _CUDA_MOD_LOADED
            @test _CUDA_AVAILABLE
            b_gpu = benchmark_modular_timescale_cayley_vs_exp(; n=16, taus=taus, use_gpu=true)
            @test b_gpu.used_gpu
            @test all(r.cayley_err < 1e-10 for r in b_gpu.skew_results)
            @test all(r.exp_err < 1e-10 for r in b_gpu.skew_results)
            @test all(r.cayley_err < 1e-10 for r in b_gpu.krein_results)
            @test b_gpu.krein_results[end].exp_norm > 1e10
            @test b_gpu.krein_results[end].exp_err > 1e10
            push!(benchmarks, ("GB10 GPU", b_gpu))
        end
        report_acc[:benchmarks] = benchmarks
    end

    # Write deterministic audit & benchmark report (gate PASS token on testset results)
    ts_cur = Test.get_testset()
    n_nonpass = count(r -> !(r isa Test.Pass), ts_cur.results)
    report_path = joinpath(ROOT_DIR, "runs", "nuclear_tduality_audit_report.txt")
    write_audit_report(report_path, (;
        all_passed = (n_nonpass == 0),
        cuda_available = report_acc[:cuda_available],
        bogo = report_acc[:bogo],
        hfb = report_acc[:hfb],
        rv = report_acc[:rv],
        pg = report_acc[:pg],
        prm_hodge_err = report_acc[:prm_hodge_err],
        mv = report_acc[:mv],
        su3_summary = report_acc[:su3_summary],
        z_probe_y = report_acc[:z_probe_y],
        z_noninv_gap = report_acc[:z_noninv_gap],
        skyrmion_B = report_acc[:skyrmion_B],
        contact_slope_est = report_acc[:contact_slope_est],
        contact_slope_exact = report_acc[:contact_slope_exact],
        tmr_tail_diff = report_acc[:tmr_tail_diff],
        scalar_large_tau = report_acc[:scalar_large_tau],
        nilp_large_tau_norm = report_acc[:nilp_large_tau_norm],
        core_reflection_err = report_acc[:core_reflection_err],
        bruhat_mode = report_acc[:bruhat_mode],
        bruhat_sigma_min = report_acc[:bruhat_sigma_min],
        benchmarks = report_acc[:benchmarks],
    ))
    @test isfile(report_path)
    @test filesize(report_path) > 500
end
