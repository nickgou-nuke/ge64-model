#!/usr/bin/env julia
using Test
using LinearAlgebra

if !isdefined(Main, :TimeOddBlocking)
    include(joinpath(@__DIR__, "..", "src", "Cranking", "TimeOddBlocking.jl"))
end
using .TimeOddBlocking

@testset "R2: Time-Odd Vector Fields & Self-Consistent Quasiparticle Blocking" begin
    ctx = default_cranked_hfb_context()
    mp = size(ctx.h0_p, 1)
    mn = size(ctx.h0_n, 1)

    @testset "1. Hermiticity & Kramers Time-Reversal Vanishing at omega = 0" begin
        V_to0 = zeros(ComplexF64, mp, mp)
        h_cr0 = build_cranked_dirac_hamiltonian(ctx.h0_p, ctx.J_ops_p, [0.0, 0.0, 0.0], V_to0)
        @test norm(h_cr0 - h_cr0') < 1e-14

        h_cr1 = build_cranked_dirac_hamiltonian(ctx.h0_p, ctx.J_ops_p, [0.25, 0.0, 0.0], V_to0)
        @test norm(h_cr1 - h_cr1') < 1e-14
        @test norm(ctx.T_p * conj.(h_cr1) * ctx.T_p' - h_cr1) > 0.5  # Breaks time-reversal

        blk_ee = BlockingConfig(:none, 1, 1, 1.0 + 0.0im, [0.0, 0.0, 0.0])
        res_ee = solve_self_consistent_cranked_blocked_hfb(ctx, 8, 8, blk_ee)
        @test res_ee.converged
        @test res_ee.j_norm < 1e-13
        @test res_ee.S_norm < 1e-13
        @test norm(res_ee.time_odd_fields.j_current) < 1e-13
        @test norm(res_ee.time_odd_fields.S_spin) < 1e-13
        @test res_ee.num_parity == 1
        @test norm(res_ee.R^2 - res_ee.R) < 1e-12
        @test norm(res_ee.R - res_ee.R') < 1e-12
    end

    @testset "2. Bogoliubov Unitarity, Nambu Idempotency & Number Parity Flip" begin
        blk_ee = BlockingConfig(:none, 1, 1, 1.0 + 0.0im, [0.0, 0.0, 0.0])
        res_ee = solve_self_consistent_cranked_blocked_hfb(ctx, 8, 8, blk_ee)
        U = copy(res_ee.U_p)
        V = copy(res_ee.V_p)
        Id = Matrix{ComplexF64}(I, mp, mp)

        @test bogoliubov_number_parity(U, V) == 1
        @test norm(U' * U + V' * V - Id) < 1e-12
        @test norm(transpose(U) * V + transpose(V) * U) < 1e-12

        # Block 1 quasiparticle -> flips number parity to -1, preserves unitarity & idempotency
        block_quasiparticle_nambu!(U, V, [1])
        @test bogoliubov_number_parity(U, V) == -1
        @test norm(U' * U + V' * V - Id) < 1e-12
        @test norm(transpose(U) * V + transpose(V) * U) < 1e-12
        R1 = nambu_density(U, V)
        @test norm(R1^2 - R1) < 1e-12
        @test norm(R1 - R1') < 1e-12

        # Block a second quasiparticle -> flips number parity back to +1
        block_quasiparticle_nambu!(U, V, [2])
        @test bogoliubov_number_parity(U, V) == 1
        @test norm(U' * U + V' * V - Id) < 1e-12
        @test norm(transpose(U) * V + transpose(V) * U) < 1e-12
        R2 = nambu_density(U, V)
        @test norm(R2^2 - R2) < 1e-12
    end

    @testset "3. Self-Consistent Odd-A & Odd-Odd Blocking + Particle Number" begin
        # Odd-A proton (Z=9, N=8)
        blk_p = BlockingConfig(:proton, 1, -1, 1.0im, [0.0, 0.0, 0.0])
        res_p = solve_self_consistent_cranked_blocked_hfb(ctx, 9, 8, blk_p)
        @test res_p.converged
        @test res_p.num_parity == -1
        @test res_p.j_norm > 1e-3
        @test res_p.S_norm > 1e-3
        @test abs(real(tr(res_p.R_p[1:mp, 1:mp])) - 9.0) < 1e-6
        @test abs(real(tr(res_p.R_n[1:mn, 1:mn])) - 8.0) < 1e-6
        @test norm(res_p.R^2 - res_p.R) < 1e-12
        @test norm(res_p.U_p' * res_p.U_p + res_p.V_p' * res_p.V_p - I) < 1e-12
        @test norm(transpose(res_p.U_p) * res_p.V_p + transpose(res_p.V_p) * res_p.U_p) < 1e-12

        # Odd-A neutron (Z=8, N=9)
        blk_n = BlockingConfig(:neutron, 1, -1, -1.0im, [0.0, 0.0, 0.0])
        res_n = solve_self_consistent_cranked_blocked_hfb(ctx, 8, 9, blk_n)
        @test res_n.converged
        @test res_n.num_parity == -1
        @test abs(real(tr(res_n.R_p[1:mp, 1:mp])) - 8.0) < 1e-6
        @test abs(real(tr(res_n.R_n[1:mn, 1:mn])) - 9.0) < 1e-6

        # Odd-odd (Z=9, N=9) -> number parity (-1)*(-1) = +1
        blk_oo = BlockingConfig(:odd_odd, 1, -1, 1.0im, [0.0, 0.0, 0.0]; target_idx_n = 1)
        res_oo = solve_self_consistent_cranked_blocked_hfb(ctx, 9, 9, blk_oo)
        @test res_oo.converged
        @test res_oo.num_parity == 1
        @test abs(real(tr(res_oo.R_p[1:mp, 1:mp])) - 9.0) < 1e-6
        @test abs(real(tr(res_oo.R_n[1:mn, 1:mn])) - 9.0) < 1e-6
        @test norm(res_oo.R^2 - res_oo.R) < 1e-12
    end

    @testset "4. Odd-Even Mass Staggering Delta^(3) > 0 & Thouless-Valatin Renormalization" begin
        blk_ee = BlockingConfig(:none, 1, 1, 1.0 + 0.0im, [0.0, 0.0, 0.0])
        blk_p = BlockingConfig(:proton, 1, -1, 1.0im, [0.0, 0.0, 0.0])

        res_8 = solve_self_consistent_cranked_blocked_hfb(ctx, 8, 8, blk_ee)
        res_9 = solve_self_consistent_cranked_blocked_hfb(ctx, 9, 8, blk_p)
        res_10 = solve_self_consistent_cranked_blocked_hfb(ctx, 10, 8, blk_ee)
        delta_3 = res_9.E_tot - 0.5 * (res_8.E_tot + res_10.E_tot)
        @test delta_3 > 0.2

        # Cranking omega_x = 0.20 MeV/hbar: compare time-odd on vs off
        blk_cr = BlockingConfig(:none, 1, 1, 1.0 + 0.0im, [0.20, 0.0, 0.0])
        res_to = solve_self_consistent_cranked_blocked_hfb(ctx, 8, 8, blk_cr; include_time_odd = true)
        res_no = solve_self_consistent_cranked_blocked_hfb(ctx, 8, 8, blk_cr; include_time_odd = false)
        @test res_to.converged && res_no.converged
        @test res_to.j_norm > 1e-2
        @test res_to.S_norm > 1e-2
        @test res_to.J1_kin > 0.0 && res_no.J1_kin > 0.0
        @test abs(res_to.J1_kin - res_no.J1_kin) > 0.05  # Nonzero Thouless-Valatin time-odd renormalization
    end
end
