#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
tests/test_r6_pn_rhb_0nubb.jl
===============================
Acceptance & physics verification suite for R6: ProtonNeutronRHB0NuBB.jl.
=#

using Test
using LinearAlgebra
using Random

if !isdefined(@__MODULE__, :ProtonNeutronRHB0NuBB)
    include(joinpath(@__DIR__, "..", "src", "NambuPN", "ProtonNeutronRHB0NuBB.jl"))
end
using .ProtonNeutronRHB0NuBB

@testset "R6: Proton-Neutron Nambu-Gorkov RHB & 0nu2beta Currents" begin

    @testset "1. 4N x 4N Nambu Invariants & T=0/T=1 Block Separation" begin
        N = 4
        n2 = 2 * N
        rng = MersenneTwister(42)
        # Random unitary 4N x 4N Bogoliubov transform preserving PH structure
        A_asym = randn(rng, ComplexF64, n2, n2)
        A_asym = 0.5 .* (A_asym .- transpose(A_asym))
        H_rand = randn(rng, ComplexF64, n2, n2)
        H_rand = 0.5 .* (H_rand .+ H_rand')
        K4 = [H_rand A_asym; -conj.(A_asym) -conj.(H_rand)]
        F = eigen(Hermitian(K4))
        W_pos = F.vectors[:, (n2 + 1):(2 * n2)]
        U = W_pos[1:n2, :]
        V = W_pos[(n2 + 1):(2 * n2), :]

        R_4N = pack_4N_nambu_density(U, V)
        inv_err = verify_nambu_4N_invariants(R_4N)
        @test inv_err.idempotency_err < 1e-12
        @test inv_err.hermiticity_err < 1e-12
        @test inv_err.ph_err < 1e-12

        blk = extract_4N_blocks(R_4N)
        @test blk isa PNNambuState
        @test norm(blk.kappa_pn_T1 + transpose(blk.kappa_pn_T1)) < 1e-12 # T=1 antisymmetric
        @test norm(blk.kappa_pn_T0 - transpose(blk.kappa_pn_T0)) < 1e-12 # T=0 symmetric
        @test norm(blk.kappa_pn_T1 + blk.kappa_pn_T0 - R_4N[1:N, (n2 + N + 1):end]) < 1e-12
    end

    @testset "2. Self-Consistent 4N pn-RHB & T=0 Condensate Onset in N=Z (64Ge Model)" begin
        # 8 single-particle orbitals (4 Kramers pairs: p3/2, f5/2, p1/2, g9/2 subshell model)
        N_orb = 8
        spe = [-3.0, -3.0, -1.5, -1.5, 0.5, 0.5, 2.2, 2.2]
        H_p = diagm(0 => spe)
        H_n = diagm(0 => spe)
        V_pn = zeros(Float64, N_orb, N_orb)

        # Subcritical G_T0 / G_T1 = 0.5 => pure T=1 pairing, T=0 vanishes
        G_T1 = 1.4
        st_sub = solve_pn_rhb_4N(H_p, H_n, V_pn, G_T1, 0.5 * G_T1, 4, 4; max_iter=300, tol=1e-9)
        inv_sub = verify_nambu_4N_invariants(st_sub.R_4N)
        @test inv_sub.idempotency_err < 1e-12
        @test inv_sub.hermiticity_err < 1e-12
        @test inv_sub.ph_err < 1e-12
        @test abs(real(tr(st_sub.rho_pp)) - 4.0) < 1e-6
        @test abs(real(tr(st_sub.rho_nn)) - 4.0) < 1e-6
        @test norm(st_sub.kappa_pp) > 0.1
        @test norm(st_sub.kappa_pn_T0) < 1e-6

        # Supercritical G_T0 / G_T1 = 1.6 => spontaneous T=0 pn condensate onset
        st_sup = solve_pn_rhb_4N(H_p, H_n, V_pn, G_T1, 1.6 * G_T1, 4, 4; max_iter=300, tol=1e-9)
        inv_sup = verify_nambu_4N_invariants(st_sup.R_4N)
        @test inv_sup.idempotency_err < 1e-12
        @test inv_sup.hermiticity_err < 1e-12
        @test inv_sup.ph_err < 1e-12
        @test abs(real(tr(st_sup.rho_pp)) - 4.0) < 1e-6
        @test abs(real(tr(st_sup.rho_nn)) - 4.0) < 1e-6
        @test norm(st_sup.kappa_pn_T0) > 0.2
        @test st_sup.E_tot < st_sub.E_tot

        # Asymmetric Z != N case (e.g. Z=2, N=6) preserves exact particle numbers
        st_asym = solve_pn_rhb_4N(H_p, H_n, V_pn, G_T1, 0.8 * G_T1, 2, 6; max_iter=300, tol=1e-9)
        @test abs(real(tr(st_asym.rho_pp)) - 2.0) < 1e-6
        @test abs(real(tr(st_asym.rho_nn)) - 6.0) < 1e-6
    end

    @testset "3. Chiral 2BC GT Quenching & Cutoff Sensitivity Reduction via g_nu^{NN}(Lambda)" begin
        p_def = chiral_2bc_params()
        q0 = chiral_2bc_gt_quenching(0.0, 0.16, p_def)
        @test q0.delta_gA / p_def.g_A < 0.0
        @test -0.5 < q0.delta_gA / p_def.g_A < -0.05
        @test q0.gA_eff < p_def.g_A

        q_vac = chiral_2bc_gt_quenching(0.0, 0.0, p_def)
        @test q_vac.delta_gA == 0.0 && q_vac.gA_eff == p_def.g_A

        q_mom = chiral_2bc_gt_quenching(200.0^2, 0.16, p_def)
        @test abs(q_mom.delta_gA) < abs(q0.delta_gA)

        # Build initial (76Ge-like: Z=2, N=6) and final (76Se-like: Z=4, N=4) 4N states
        N_orb = 8
        spe = [-3.0, -3.0, -1.5, -1.5, 0.5, 0.5, 2.2, 2.2]
        H_p = diagm(0 => spe)
        H_n = diagm(0 => spe)
        V_pn = zeros(Float64, N_orb, N_orb)

        state_i = solve_pn_rhb_4N(H_p, H_n, V_pn, 1.4, 0.6, 2, 6; max_iter=300, tol=1e-9)
        state_f = solve_pn_rhb_4N(H_p, H_n, V_pn, 1.4, 0.6, 4, 4; max_iter=300, tol=1e-9)

        # Pair-basis two-body 0nu2beta transition operators
        T_asym = zeros(Float64, N_orb, N_orb)
        for k in 1:4
            T_asym[2*k-1, 2*k] =  1.0
            T_asym[2*k, 2*k-1] = -1.0
        end
        # Rank-1 / multi-shell pairing transition operators
        O_GT   = 1.8 .* Matrix{Float64}(I, N_orb, N_orb)
        O_F    = -0.65 .* Matrix{Float64}(I, N_orb, N_orb)
        O_T    = -0.15 .* Matrix{Float64}(I, N_orb, N_orb)
        O_cont = -0.45 .* Matrix{Float64}(I, N_orb, N_orb)
        ops = (; O_GT, O_F, O_T, O_contact=O_cont, c_UV=0.45,
               O_F_of_Lambda = Lam -> O_F .+ 0.45 .* log(Lam / 500.0) .* O_cont)

        lambdas = [450.0, 550.0, 700.0, 850.0]
        vals_no_contact = Float64[]
        vals_with_contact = Float64[]

        for Lam in lambdas
            p_noc = chiral_2bc_params(Lambda_chi=Lam, g_nu_NN=0.0, mu_RG=500.0)
            r_noc = compute_0nubb_nme_with_2bc_and_contact(state_i, state_f, ops, p_noc)
            @test r_noc.M_contact == 0.0
            @test sign(r_noc.M_2BC) == -sign(r_noc.M_GT)
            push!(vals_no_contact, r_noc.M_F_plus_contact)

            p_ct = chiral_2bc_params(Lambda_chi=Lam, g_nu_NN=-0.85, mu_RG=500.0)
            r_ct = compute_0nubb_nme_with_2bc_and_contact(state_i, state_f, ops, p_ct)
            @test abs(r_ct.M_contact) > 0.0
            push!(vals_with_contact, r_ct.M_F_plus_contact)
        end

        spread_no_contact = maximum(vals_no_contact) - minimum(vals_no_contact)
        spread_with_contact = maximum(vals_with_contact) - minimum(vals_with_contact)
        @test spread_no_contact > 0.05
        @test spread_with_contact < 0.15 * spread_no_contact
    end
end
