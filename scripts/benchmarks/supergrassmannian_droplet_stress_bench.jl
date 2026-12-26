#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
using LinearAlgebra
using Printf
using Random
using NuclearV2
using NuclearV2.TriaxialNL3RHB
using NuclearV2.TwistedOrbitsFiveGradedConnection
using NuclearV2.ChiralBirefringentLaxBridge

function _run_double_bracket_vs_broyden(; n::Int=128, k::Int=40, nsteps::Int=80, dt::Float64=0.08, gamma::Float64=1.0)
    rng = MersenneTwister(20261226)
    # Stiff Hamiltonian with near-degenerate avoided level crossings around Fermi level k
    d = vcat(range(-35.0, -2.0; length=k - 2), [-0.05, -0.01, 0.01, 0.05], range(2.0, 35.0; length=n - k - 2))
    Q0, _ = qr(randn(rng, n, n)) # Note: benchmark test harness only, not src/
    Qmat = Matrix{Float64}(Q0)
    H = Symmetric(Qmat * Diagonal(d) * Qmat') |> Matrix{Float64}

    # Initial perturbed projector P0 = U0 * diag(I_k, 0) * U0'
    A_pert = 0.25 .* randn(rng, n, n)
    A_pert = 0.5 .* (A_pert .- transpose(A_pert))
    U0 = cayley_unitary(ComplexF64.(A_pert))
    P_diag = Diagonal(vcat(ones(Float64, k), zeros(Float64, n - k))) |> Matrix{Float64}
    P_db = real.(U0 * ComplexF64.(P_diag) * U0')
    P_db = 0.5 .* (P_db .+ transpose(P_db))

    # 1. Metriplectic double-bracket Cayley flow (exact Grassmannian manifold preservation)
    t_db = @elapsed begin
        for _ in 1:nsteps
            W = gamma .* (P_db * H .- H * P_db)
            U = cayley_unitary(ComplexF64.(dt .* W))
            P_db = real.(U * ComplexF64.(P_db) * U')
            P_db = 0.5 .* (P_db .+ transpose(P_db))
        end
    end
    E_db = tr(P_db * H)
    idem_db = norm(P_db * P_db .- P_db)
    tr_db = abs(tr(P_db) - k)
    comm_db = norm(P_db * H .- H * P_db)

    # 2. Naive linear-step Euler double-bracket (for comparison of manifold drift without Cayley)
    P_lin = real.(U0 * ComplexF64.(P_diag) * U0')
    dt_lin = 0.002
    t_lin = @elapsed begin
        for _ in 1:nsteps
            diss = metriplectic_double_bracket_step(P_lin, H, gamma)
            P_lin = 0.5 .* ((P_lin .+ dt_lin .* diss.P_diss) .+ transpose(P_lin .+ dt_lin .* diss.P_diss))
        end
    end
    idem_lin = norm(P_lin * P_lin .- P_lin)
    tr_lin = abs(tr(P_lin) - k)

    @printf("Benchmark n=%d (k=%d, %d steps): Cayley-DB time=%.4fs | E=%.4f | idem=%.2e | tr_err=%.2e | [P,H]=%.2e || Linear-Euler idem=%.2e | tr_err=%.2e\n",
            n, k, nsteps, t_db, E_db, idem_db, tr_db, comm_db, idem_lin, tr_lin)
    return (; t_db, idem_db, tr_db, comm_db, idem_lin, tr_lin)
end

function _run_dripline_and_fission_trajectory()
    println("\n=== Drip-Line (24O) & Quadrupole-Constrained Trajectory Across Avoided Crossings ===")
    # 1. Drip-line 24O (Z=8, N=16)
    t_o24 = @elapsed sol_o24 = solve_triaxial_3d_nl3_tmr(
        "24O_dripline", 8, 16;
        beta_target=0.0, gamma_deg_target=0.0, C2=0.001,
        N_sh=5, N_B=16, N_1d=20, include_uehling=true,
        use_gpu=false, max_iter=350,
    )
    res_o24 = build_nucleus_supergrassmannian_from_rhb(sol_o24; max_modes_per_block=2, dim_B=4)
    ev_o24 = evolve_nucleus_supergrassmannian_model(res_o24.model, 0.04; nsteps=4)
    @printf("24O (Z=8,N=16)   | conv=%s | t=%.2fs | E_tot=%9.3f | osp_idem=%.2e | dStr=%.2e | slope=%.4f\n",
            string(sol_o24.converged), t_o24, sol_o24.E_tot, ev_o24.osp_idem_err, ev_o24.supertrace_drift, res_o24.derived_slope_scale)

    # 2. Quadrupole-constrained trajectory on 152Sm (Z=62, N=90) across beta2 = 0.0, 0.2, 0.4, 0.6
    for beta2 in (0.0, 0.2, 0.4, 0.6)
        t_sm = @elapsed sol_sm = solve_triaxial_3d_nl3_tmr(
            "152Sm_b$(beta2)", 62, 90;
            beta_target=beta2, gamma_deg_target=0.0, C2=0.001,
            N_sh=5, N_B=16, N_1d=20, include_uehling=true,
            use_gpu=false, max_iter=350,
        )
        res_sm = build_nucleus_supergrassmannian_from_rhb(sol_sm; max_modes_per_block=2, dim_B=4)
        ev_sm = evolve_nucleus_supergrassmannian_model(res_sm.model, 0.04; nsteps=3)
        biref_sm = birefringent_chiral_lax_madelung_bridge(res_sm.model; dt=0.04, nsteps=4, gamma=0.25)
        @printf("152Sm (beta2=%.1f) | conv=%s | t=%.2fs | E_tot=%9.3f | osp_idem=%.2e | biref_idem=%.2e | m_biref=%.4f\n",
                beta2, string(sol_sm.converged), t_sm, sol_sm.E_tot, ev_sm.osp_idem_err, biref_sm.idem_err_max, biref_sm.m_biref)
    end
end

println("=== 1. Large-Basis Metriplectic Double-Bracket Flow Benchmark ===")
_run_double_bracket_vs_broyden(n=64, k=20, nsteps=60)
_run_double_bracket_vs_broyden(n=128, k=40, nsteps=80)
_run_dripline_and_fission_trajectory()
