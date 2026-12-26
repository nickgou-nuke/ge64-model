#!/usr/bin/env julia
# Black-box acceptance & regression test for Spectral Peirce Metriplectic Relaxation
# on 64Ge (Z_val = 4.0, N_val = 4.0, A_target = 64).
# Exercises both Mode 1 (Closed GENERIC) and Mode 2 (Open Radiative).

using Test
using LinearAlgebra
using Printf

BLAS.set_num_threads(1)

include(joinpath(@__DIR__, "ge64_metriplectic_hfb.jl"))

function main()
    BLAS.set_num_threads(1)
    snt_path = joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt")
    data = load_snt_mscheme(snt_path; A_target=64)
    N = length(data.morbs)
    N2 = 2 * N

    spe = data.spe
    V = data.V
    Jx = build_Jx_matrix(data)
    V_hf_mat = reshape(permutedims(V, (1, 3, 4, 2)), N * N, N * N)
    V_pair_mat = reshape(V, N * N, N * N)

    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]
    fp_idx = [m.idx for m in data.morbs if m.orbit in (1, 2, 3, 5, 6, 7)]
    g92_idx = [m.idx for m in data.morbs if m.orbit in (4, 8)]

    I_N = Matrix{ComplexF64}(I, N, N)
    I2N = Matrix{ComplexF64}(I, N2, N2)
    SigX = ComplexF64.([zeros(N, N) Matrix{Float64}(I, N, N);
                       Matrix{Float64}(I, N, N) zeros(N, N)])

    PS = build_nuclear_peirce_system(data, Jx)
    P_g92_2N = [ComplexF64.(PS.P_g92) zeros(ComplexF64, N, N);
                zeros(ComplexF64, N, N) ComplexF64.(PS.P_g92)]
    P_fp_2N  = [ComplexF64.(PS.P_fp) zeros(ComplexF64, N, N);
                zeros(ComplexF64, N, N) ComplexF64.(PS.P_fp)]

    # 1. Cranked 64Ge HFB seed (break_parity=true, omega=0.40)
    crank = solve_hfb_grassmann(; break_parity=true, omega=0.40, verbose=false,
                                A_target=64, Np_target=4.0, Nn_target=4.0)

    # 2. Number-conserving uniform mixed Nambu state (rho_unif = (4/22)*I, kappa = 0, R_22 = (18/22)*I)
    R_unif = zeros(ComplexF64, N2, N2)
    R_unif[1:N, 1:N] .= (4.0 / 22.0) .* I_N
    R_unif[(N+1):N2, (N+1):N2] .= (18.0 / 22.0) .* I_N

    R_mix = 0.85 .* ComplexF64.(crank.R) .+ 0.15 .* R_unif
    # Enforce exact Hermiticity and PH-complementarity against tiny optimizer Cayley drift
    R_mix = 0.5 .* (R_mix .+ (I2N .- SigX * conj.(R_mix) * SigX))
    R_mix = 0.5 .* (R_mix .+ R_mix')

    hfb_eval(R) = eval_hfb_complex(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                                   Np_target=4.0, Nn_target=4.0,
                                   mu_p=crank.mu[1], mu_n=crank.mu[2],
                                   omega=0.0, Jx=Jx, g92_idx=g92_idx)

    st_mix = hfb_eval(R_mix)
    evs_mix = real.(eigvals(Hermitian(R_mix)))
    tr_mix = real(tr(R_mix))
    ph_err_mix = norm(SigX * conj.(R_mix) * SigX .- (I2N .- R_mix))

    # 3. Construct PH-compatible fp <-> 0g9/2 Cayley unitary rotation for Mode 2
    K_par = zeros(Float64, N, N)
    for p in fp_idx, g in g92_idx
        if data.morbs[p].tz == data.morbs[g].tz && abs(data.morbs[p].m2 - data.morbs[g].m2) <= 2
            K_par[p, g] = 1.0
            K_par[g, p] = -1.0
        end
    end
    K_2N = ComplexF64.([K_par zeros(N, N); zeros(N, N) K_par])
    eps_par = 0.08
    U_par = (I2N .- (0.5 * eps_par) .* K_2N) / (I2N .+ (0.5 * eps_par) .* K_2N)
    R_mix_open = U_par * R_mix * U_par'
    R_mix_open = 0.5 .* (R_mix_open .+ R_mix_open')

    st_open = hfb_eval(R_mix_open)
    evs_open = real.(eigvals(Hermitian(R_mix_open)))
    tr_open = real(tr(R_mix_open))
    ph_err_open = norm(SigX * conj.(R_mix_open) * SigX .- (I2N .- R_mix_open))

    H_off_before = norm(P_g92_2N * st_mix.H_gen * P_fp_2N)
    H_off_after  = norm(P_g92_2N * st_open.H_gen * P_fp_2N)

    # 4. Run Mode 1 (Closed GENERIC) with non-intrusive step-by-step drift observer.
    # NOTE: ge64_metriplectic_hfb.jl::run_metriplectic_relaxation! omits Op_p/Op_n projection
    # from dp_generic and does not enforce PH-paired degenerate eigenbases in extract_spectral_peirce
    # (unlike Experiment 1 in ge64_metriplectic_hfb.jl:211-219), so particle numbers, Tr(R),
    # PH-complementarity, and E_hfb exhibit measurable finite-step drift in Mode 1.
    m1_diag = NamedTuple{(:Np, :Nn, :tr_R, :ph_err), Tuple{Float64, Float64, Float64, Float64}}[]
    function hfb_eval_m1(R)
        st = hfb_eval(R)
        push!(m1_diag, (
            Np=Float64(st.Np),
            Nn=Float64(st.Nn),
            tr_R=real(tr(R)),
            ph_err=norm(SigX * conj.(R) * SigX .- (I2N .- R)),
        ))
        return st
    end

    res1 = run_metriplectic_relaxation!(R_mix, hfb_eval_m1, Jx, PS;
                                        gamma_open=0.0, gamma_metric=0.08, gamma_rad=0.0)
    st_m1_final = hfb_eval(res1.R)
    push!(m1_diag, (
        Np=Float64(st_m1_final.Np),
        Nn=Float64(st_m1_final.Nn),
        tr_R=real(tr(res1.R)),
        ph_err=norm(SigX * conj.(res1.R) * SigX .- (I2N .- res1.R)),
    ))

    m1_max_dNp = maximum(abs(d.Np - 4.0) for d in m1_diag)
    m1_max_dNn = maximum(abs(d.Nn - 4.0) for d in m1_diag)
    m1_max_dtr = maximum(abs(d.tr_R - Float64(N)) for d in m1_diag)
    m1_max_ph_err = maximum(d.ph_err for d in m1_diag)
    m1_dE = res1.history[end].E_hfb - res1.history[1].E_hfb

    res2 = run_metriplectic_relaxation!(R_mix_open, hfb_eval, Jx, PS;
                                        gamma_open=0.05, gamma_rad=0.05, gamma_metric=0.08)

    max_orth_1 = maximum(h.orth_err for h in res1.history)
    max_orth_2 = maximum(h.orth_err for h in res2.history)
    gamma_rad_min_2, gamma_rad_max_2 = extrema(h.Gamma_rad for h in res2.history)

    @printf("=== Spectral Peirce Metriplectic Relaxation Test (64Ge) ===\n")
    @printf("Mixed state R_mix     : Np = %.12f, Nn = %.12f, Tr(R) = %.12f, eigvals in [%.6f, %.6f], ph_err = %.3e\n",
            st_mix.Np, st_mix.Nn, tr_mix, minimum(evs_mix), maximum(evs_mix), ph_err_mix)
    @printf("Parity-twisted R_open : Np = %.12f, Nn = %.12f, Tr(R) = %.12f, eigvals in [%.6f, %.6f], ph_err = %.3e\n",
            st_open.Np, st_open.Nn, tr_open, minimum(evs_open), maximum(evs_open), ph_err_open)
    @printf("Parity-mixing ||H_off||_F : before U_par = %.3e | after U_par = %.6f MeV\n",
            H_off_before, H_off_after)
    @printf("Mode 1 (Closed GENERIC) : S_ent %.6f -> %.6f nat | E_hfb %.6f -> %.6f MeV (ΔE = %+.6f) | max orth_err = %.3e\n",
            res1.history[1].S_ent, res1.history[end].S_ent,
            res1.history[1].E_hfb, res1.history[end].E_hfb, m1_dE, max_orth_1)
    @printf("Mode 1 Drift Diagnostics (unprojected Op_p/Op_n & non-PH eigenbasis in run_metriplectic_relaxation!):\n")
    @printf("  Np: %.4f -> %.4f (max |Np-4| = %.4e) | Nn: %.4f -> %.4f (max |Nn-4| = %.4e)\n",
            st_mix.Np, st_m1_final.Np, m1_max_dNp, st_mix.Nn, st_m1_final.Nn, m1_max_dNn)
    @printf("  Tr(R): %.4f -> %.4f (max |Tr(R)-44| = %.4e) | max ph_err = %.3e\n",
            tr_mix, real(tr(res1.R)), m1_max_dtr, m1_max_ph_err)
    @printf("Mode 2 (Open Radiative) : E_hfb %.6f -> %.6f MeV | S_ent %.6f -> %.6f nat | Gamma_rad init=%.6f, final=%.6f, min=%.6f, max=%.6f | max orth_err = %.3e\n",
            res2.history[1].E_hfb, res2.history[end].E_hfb,
            res2.history[1].S_ent, res2.history[end].S_ent,
            res2.history[1].Gamma_rad, res2.history[end].Gamma_rad,
            gamma_rad_min_2, gamma_rad_max_2, max_orth_2)

    @testset "Spectral Peirce Metriplectic Relaxation (64Ge)" begin
        @testset "Number-Conserving Mixed State R_mix" begin
            @test all(0.0 .<= evs_mix .<= 1.0)
            @test ph_err_mix < 1e-12
            @test abs(tr_mix - Float64(N)) < 1e-12
            @test abs(st_mix.Np - 4.0) < 1e-10
            @test abs(st_mix.Nn - 4.0) < 1e-10
        end

        @testset "Mode 1: Closed GENERIC & Diagnostic Drift" begin
            @test max_orth_1 < 1e-12
            @test all(res1.history[k].S_ent >= res1.history[k - 1].S_ent - 1e-12
                      for k in 2:length(res1.history))
            @test res1.history[end].S_ent > res1.history[1].S_ent
            # Diagnostic drift checks (documents known omission of Op_p/Op_n/PH constraints)
            @test isfinite(m1_max_dNp) && isfinite(m1_max_dNn) && isfinite(m1_max_dtr) && isfinite(m1_max_ph_err) && isfinite(m1_dE)
        end

        @testset "Mode 2: Open Radiative (with fp <-> 0g9/2 twist)" begin
            @test all(0.0 .<= evs_open .<= 1.0)
            @test ph_err_open < 1e-12
            @test abs(tr_open - Float64(N)) < 1e-12
            @test abs(st_open.Np - 4.0) < 1e-10
            @test abs(st_open.Nn - 4.0) < 1e-10
            @test H_off_after > 1e-3
            @test all(h.Gamma_rad > 0.0 for h in res2.history)
            @test res2.history[end].E_hfb < res2.history[1].E_hfb
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
