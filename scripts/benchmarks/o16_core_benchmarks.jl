#!/usr/bin/env julia
"""
16O-Core Mirror & Cranked Benchmarks (20Ne static axial prolate control & 24Mg cranked sweep)
on the Orthogonal Grassmannian SO(48)/U(24) with Z_16 x Z_16 continuous-phase Onishi PNP,
Full-HO (r^2 Y_{2mu}) quadrupole invariants, doubled-real Krein M_96(R) + Gr(2,4) Plucker-Klein
checks, and Hermitian Kato Bruhat-horizon diagnostics.

Inputs (read-only):
  - /home/goutev/ge64-model/Mg24_O16core_chiEFT.snt
  - /home/goutev/ge64-model/unified_nuclear_framework.jl

Output:
  - /home/goutev/ge64-model/runs/o16_benchmarks.jls
"""

using Dates
using LinearAlgebra
using Printf
using Serialization

const _REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
include(joinpath(_REPO_ROOT, "unified_nuclear_framework.jl"))

const SNT_O16_PATH = joinpath(_REPO_ROOT, "Mg24_O16core_chiEFT.snt")
const OUT_JLS_PATH = joinpath(_REPO_ROOT, "runs", "o16_benchmarks.jls")

function verify_o16_quadrupole(ctx::SpaceContext)
    N = ctx.N
    @assert N == 24 "Expected N=24 m-scheme orbitals for 16O sd-shell, got $N"
    r0d1s = ho_r2_radial(0, 2, 1, 0)
    @assert abs(r0d1s + sqrt(10.0)) < 1e-13 "Expected <0d|r^2/b^2|1s> = -sqrt(10), got $r0d1s"

    J = build_J_operators(ctx.data)
    Jp = J.Jx + 1im * J.Jy
    Jm = J.Jx - 1im * J.Jy
    Qf = ctx.Q_full

    max_herm = maximum(norm(Qf.Q_cart[a, b]' - Qf.Q_cart[a, b]) for a in 1:3, b in 1:3)
    max_sym  = maximum(norm(Qf.Q_cart[a, b] - Qf.Q_cart[b, a]) for a in 1:3, b in 1:3)
    tr_sum   = norm(Qf.Q_cart[1, 1] + Qf.Q_cart[2, 2] + Qf.Q_cart[3, 3])
    max_comm = 0.0
    for mu in -2:2
        k = mu + 3
        max_comm = max(max_comm, norm((J.Jz * Qf.Q2[k] - Qf.Q2[k] * J.Jz) - mu * Qf.Q2[k]))
        rhs_p = mu < 2 ? sqrt(Float64((2 - mu) * (3 + mu))) * Qf.Q2[k + 1] : zeros(ComplexF64, N, N)
        max_comm = max(max_comm, norm((Jp * Qf.Q2[k] - Qf.Q2[k] * Jp) - rhs_p))
        rhs_m = mu > -2 ? sqrt(Float64((2 + mu) * (3 - mu))) * Qf.Q2[k - 1] : zeros(ComplexF64, N, N)
        max_comm = max(max_comm, norm((Jm * Qf.Q2[k] - Qf.Q2[k] * Jm) - rhs_m))
    end

    rng_m = reshape(ComplexF64.(sin.(collect(1:(N * N))) .+ 0.3 .* cos.(collect(1:(N * N)))), N, N)
    rho_rand = 0.5 .* (rng_m .+ rng_m')
    U = exp(-1im * (0.73 * J.Jx - 0.41 * J.Jy + 1.19 * J.Jz))
    inv1 = quadrupole_tensor_invariants(rho_rand, Qf)
    inv2 = quadrupole_tensor_invariants(U * rho_rand * U', Qf)
    dQ = abs(inv1.Qtot - inv2.Qtot)
    dg = abs(inv1.gamma_deg - inv2.gamma_deg)

    @assert max_herm < 1e-13 && max_sym < 1e-13 && tr_sum < 1e-13
    @assert max_comm < 1e-12 && dQ < 1e-11 && dg < 1e-10
    @printf("  [PASS] 16O-core (N=24 sd, A=%d): <0d|r^2/b^2|1s>=%.15f | herm=%.1e tr=%.1e SU2=%.1e dQ(rot)=%.1e dg(rot)=%.1e\n",
            ctx.A_target, r0d1s, max_herm, tr_sum, max_comm, dQ, dg)
    return r0d1s
end

function build_ne20_axial_prolate_seed(ctx::SpaceContext, Z_val::Int, N_val::Int)
    N = ctx.N
    idx_p = ctx.idx_p
    idx_n = ctx.idx_n
    I2N = Matrix{Float64}(I, 2N, 2N)

    rho0 = zeros(Float64, N, N)
    kappa0 = zeros(Float64, N, N)
    v2 = zeros(Float64, N ÷ 2)
    for k in 1:(N ÷ 2)
        m_rep = ctx.data.morbs[2k - 1]
        orb = ctx.data.orbits[m_rep.orbit]
        abs_m2 = abs(m_rep.m2)
        # Prolate bias: emphasize |m|=1/2 and |m|=3/2 in 0d5/2 and 1s1/2 (positive Q_zz)
        if orb.j2 == 5
            v2[k] = abs_m2 == 1 ? 0.55 : (abs_m2 == 3 ? 0.25 : 0.05)
        elseif orb.j2 == 1
            v2[k] = 0.35
        else
            v2[k] = abs_m2 == 1 ? 0.10 : 0.04
        end
    end
    p_pairs = [k for k in 1:(N ÷ 2) if ctx.data.morbs[2k - 1].tz < 0]
    n_pairs = [k for k in 1:(N ÷ 2) if ctx.data.morbs[2k - 1].tz > 0]
    v2[p_pairs] .= clamp.(v2[p_pairs] .* ((Z_val / 2.0) / sum(v2[p_pairs])), 0.01, 0.99)
    v2[n_pairs] .= clamp.(v2[n_pairs] .* ((N_val / 2.0) / sum(v2[n_pairs])), 0.01, 0.99)

    for k in 1:(N ÷ 2)
        i, j = 2k - 1, 2k
        vk = sqrt(v2[k]); uk = sqrt(1.0 - v2[k])
        rho0[i, i] = v2[k]; rho0[j, j] = v2[k]
        kappa0[i, j] = uk * vk; kappa0[j, i] = -uk * vk
    end

    # Purely axial (Delta m = 0) orbital mixing & pn pairing; NO Delta m = +-2 triaxial perturbation
    A_seed = zeros(Float64, N, N)
    for p in 1:N, q in (p + 1):N
        mp = ctx.data.morbs[p]; mq = ctx.data.morbs[q]
        if mp.tz == mq.tz && mp.m2 == mq.m2
            A_seed[p, q] += 0.08
            A_seed[q, p] -= 0.08
        end
    end
    K_seed = zeros(Float64, N, N)
    for p in idx_p, n_i in idx_n
        if ctx.data.morbs[p].m2 == -ctx.data.morbs[n_i].m2
            K_seed[p, n_i] += 0.03 * sign(ctx.data.morbs[p].m2)
            K_seed[n_i, p] = -K_seed[p, n_i]
        end
    end
    G0 = [A_seed K_seed; K_seed A_seed]
    U0 = (I2N .+ 0.5 .* G0) \ (I2N .- 0.5 .* G0)
    R0 = U0 * pack_R(rho0, kappa0) * U0'
    return 0.5 .* (R0 .+ R0')
end

function build_mg24_seed(ctx::SpaceContext, Z_val::Int, N_val::Int)
    N = ctx.N
    idx_p = ctx.idx_p
    idx_n = ctx.idx_n
    I2N = Matrix{Float64}(I, 2N, 2N)

    rho0 = zeros(Float64, N, N)
    kappa0 = zeros(Float64, N, N)
    v2 = zeros(Float64, N ÷ 2)
    for k in 1:(N ÷ 2)
        orb = ctx.data.orbits[ctx.data.morbs[2k - 1].orbit]
        v2[k] = orb.j2 == 5 ? 0.55 : orb.j2 == 1 ? 0.25 : 0.12
    end
    p_pairs = [k for k in 1:(N ÷ 2) if ctx.data.morbs[2k - 1].tz < 0]
    n_pairs = [k for k in 1:(N ÷ 2) if ctx.data.morbs[2k - 1].tz > 0]
    v2[p_pairs] .= clamp.(v2[p_pairs] .* ((Z_val / 2.0) / sum(v2[p_pairs])), 0.01, 0.99)
    v2[n_pairs] .= clamp.(v2[n_pairs] .* ((N_val / 2.0) / sum(v2[n_pairs])), 0.01, 0.99)

    for k in 1:(N ÷ 2)
        i, j = 2k - 1, 2k
        vk = sqrt(v2[k]); uk = sqrt(1.0 - v2[k])
        rho0[i, i] = v2[k]; rho0[j, j] = v2[k]
        kappa0[i, j] = uk * vk; kappa0[j, i] = -uk * vk
    end

    A_seed = zeros(Float64, N, N)
    for p in 1:N, q in (p + 1):N
        if ctx.data.morbs[p].tz == ctx.data.morbs[q].tz && abs(ctx.data.morbs[p].m2 - ctx.data.morbs[q].m2) == 4
            A_seed[p, q] += 0.08; A_seed[q, p] -= 0.08
        end
    end
    K_seed = zeros(Float64, N, N)
    for p in idx_p, n_i in idx_n
        if ctx.data.morbs[p].m2 == -ctx.data.morbs[n_i].m2
            A_seed[p, n_i] += 0.04; A_seed[n_i, p] -= 0.04
            K_seed[p, n_i] += 0.03 * sign(ctx.data.morbs[p].m2)
            K_seed[n_i, p] = -K_seed[p, n_i]
        end
    end
    G0 = [A_seed K_seed; K_seed A_seed]
    U0 = (I2N .+ 0.5 .* G0) \ (I2N .- 0.5 .* G0)
    R0 = U0 * pack_R(rho0, kappa0) * U0'
    return 0.5 .* (R0 .+ R0')
end

function solve_o16_hfb(ctx::SpaceContext, R_init::Matrix{Float64};
                       Z_val::Int, N_val::Int, omega::Float64=0.0,
                       mu_init::Tuple{Float64, Float64}=(-3.0, -3.0),
                       max_iter::Int=8000, tol::Float64=1e-7)
    N = ctx.N
    spe = ctx.data.spe
    idx_p = ctx.idx_p
    idx_n = ctx.idx_n
    I2N = Matrix{Float64}(I, 2N, 2N)

    R = copy(R_init)
    pen = 20.0
    mu_p, mu_n = mu_init
    eta = 0.08
    st = eval_hfb(R, spe, ctx.V_hf_mat, ctx.V_pair_mat, idx_p, idx_n;
                  Np_target=Float64(Z_val), Nn_target=Float64(N_val),
                  pen=pen, mu_p=mu_p, mu_n=mu_n, omega=omega, Jx=ctx.Jx_real)

    G = zeros(Float64, 2N, 2N)
    gnorm = Inf
    iters_used = 0
    for it in 1:max_iter
        iters_used = it
        G = st.H_gen * R .- R * st.H_gen
        G = 0.5 .* (G .- G')
        gnorm = norm(G)
        if gnorm < tol && abs(st.Np - Z_val) < 1e-5 && abs(st.Nn - N_val) < 1e-5
            break
        end
        accepted = false
        step = eta
        for _ in 1:25
            A = (0.5 * step) .* G
            U = (I2N .+ A) \ (I2N .- A)
            R_try = 0.5 .* (U * R * U' .+ (U * R * U')')
            st_try = eval_hfb(R_try, spe, ctx.V_hf_mat, ctx.V_pair_mat, idx_p, idx_n;
                              Np_target=Float64(Z_val), Nn_target=Float64(N_val),
                              pen=pen, mu_p=mu_p, mu_n=mu_n, omega=omega, Jx=ctx.Jx_real)
            cond = if gnorm > 1e-4
                st_try.K_tot <= st.K_tot + 1e-13
            else
                G_try = 0.5 .* ((st_try.H_gen * R_try .- R_try * st_try.H_gen) .- (st_try.H_gen * R_try .- R_try * st_try.H_gen)')
                norm(G_try) < gnorm && st_try.K_tot <= st.K_tot + 1e-12
            end
            if cond
                R = R_try
                st = st_try
                eta = min(0.25, step * 1.15)
                accepted = true
                break
            end
            step *= 0.5
        end
        if !accepted
            eta = eta < 1e-7 ? 0.02 : eta * 0.25
        end

        if it % 15 == 0 && (abs(st.Np - Z_val) > 1e-8 || abs(st.Nn - N_val) > 1e-8)
            mu_p -= pen * (st.Np - Z_val)
            mu_n -= pen * (st.Nn - N_val)
            st = eval_hfb(R, spe, ctx.V_hf_mat, ctx.V_pair_mat, idx_p, idx_n;
                          Np_target=Float64(Z_val), Nn_target=Float64(N_val),
                          pen=pen, mu_p=mu_p, mu_n=mu_n, omega=omega, Jx=ctx.Jx_real)
        end
    end

    # Recompute gradient on final R
    G = 0.5 .* ((st.H_gen * R .- R * st.H_gen) .- (st.H_gen * R .- R * st.H_gen)')
    gnorm = norm(G)
    return (R=R, st=st, G=G, gnorm=gnorm, mu=(mu_p, mu_n), iters=iters_used)
end

function analyze_and_assert_state(nucleus::String, Z_val::Int, N_val::Int,
                                  omega::Float64, ctx::SpaceContext,
                                  sol, R_ref::Union{Nothing, Matrix{Float64}}=nothing)
    R = sol.R
    st = sol.st
    gnorm = sol.gnorm
    idx_p = ctx.idx_p
    idx_n = ctx.idx_n

    idem_err = norm(R * R .- R)
    @assert gnorm < 1e-6 "HFB gradient not converged for $nucleus (w=$omega): norm(G)=$gnorm"
    @assert idem_err < 1e-11 "Idempotency violated for $nucleus (w=$omega): idem_err=$idem_err"
    @assert abs(st.Np - Z_val) < 1e-4 && abs(st.Nn - N_val) < 1e-4 "Particle number mismatch for $nucleus (w=$omega): Np=$(st.Np), Nn=$(st.Nn)"

    qi = quadrupole_tensor_invariants(st.rho, ctx.Q_intra)
    qf = quadrupole_tensor_invariants(st.rho, ctx.Q_full)

    sr = fast_pnp_sum_rules(R, ctx; Z_val=Z_val, N_val=N_val, M_p=16, M_n=16)
    @assert abs(sr.sum_P - 1.0) < 1e-6 "PNP sum_P != 1 for $nucleus (w=$omega): $(sr.sum_P)"
    @assert abs(sr.sum_PE - st.E_hfb) < 1e-8 "PNP sum_PE != E_hfb for $nucleus (w=$omega): |$(sr.sum_PE) - $(st.E_hfb)| = $(abs(sr.sum_PE - st.E_hfb))"

    kr = verify_krein_and_plucker(R, ctx)
    @assert kr.dim_real == 96 "Expected dim_real == 96, got $(kr.dim_real)"
    @assert kr.idem_err < 1e-11 "Krein idem_err too large: $(kr.idem_err)"
    @assert kr.comm_JC_err < 1e-12 "Krein comm_JC_err too large: $(kr.comm_JC_err)"
    @assert kr.quadric_err < 1e-13 "Plucker quadric_err too large: $(kr.quadric_err)"
    @assert kr.incidence_err < 1e-13 "Plucker incidence_err too large: $(kr.incidence_err)"

    kato_ref = R_ref === nothing ? R : R_ref
    kato = kato_projection_pair(kato_ref, R)
    @assert kato.kato_identity_error < 1e-11 "Kato identity error too large: $(kato.kato_identity_error)"

    jx_exp = dot(ctx.Jx_real, st.rho)
    E_routh = st.E_hfb - omega * jx_exp
    dpp = norm(st.Delta[idx_p, idx_p])
    dnn = norm(st.Delta[idx_n, idx_n])
    dpn = norm(st.Delta[idx_p, idx_n])

    return Dict{Symbol, Any}(
        :nucleus => nucleus,
        :Z_val => Z_val,
        :N_val => N_val,
        :A_target => ctx.A_target,
        :omega => omega,
        :iters => sol.iters,
        :gnorm => gnorm,
        :Np => st.Np,
        :Nn => st.Nn,
        :E_hfb => st.E_hfb,
        :E_routh => E_routh,
        :E_pnp => sr.E_pnp,
        :jx_exp => jx_exp,
        :Q_intra => qi.Qtot,
        :gamma_intra => qi.gamma_deg,
        :evals_intra => qi.evals,
        :Q_full => qf.Qtot,
        :gamma_full => qf.gamma_deg,
        :evals_full => qf.evals,
        :dpp => dpp,
        :dnn => dnn,
        :dpn => dpn,
        :sum_P => sr.sum_P,
        :sum_PE => sr.sum_PE,
        :sum_diff => sr.sum_diff,
        :diag_weight => sr.diag_weight,
        :P_target => sr.P_target,
        :idem_err => idem_err,
        :dim_real => kr.dim_real,
        :krein_idem_err => kr.idem_err,
        :comm_JC_err => kr.comm_JC_err,
        :quadric_err => kr.quadric_err,
        :incidence_err => kr.incidence_err,
        :kato_lambda_min => kato.lambda_min,
        :kato_sigma_min => kato.sigma_min,
        :kato_identity_error => kato.kato_identity_error,
        :R => R,
        :rho => st.rho,
        :kappa => st.kappa,
    )
end

function print_state_summary(d::Dict{Symbol, Any})
    @printf("%-6s ħω=%.2f | it=%4d ||G||=%.2e | E_HFB=%10.5f E_Routh=%10.5f E_PNP=%10.5f | <Jx>=%7.4f | Q_int=%7.4f (%.2f°) -> Q_full=%7.4f (%.2f°, boost=%.2fx) | evals=(%.3f, %.3f, %.3f)\n",
            d[:nucleus], d[:omega], d[:iters], d[:gnorm], d[:E_hfb], d[:E_routh], d[:E_pnp],
            d[:jx_exp], d[:Q_intra], d[:gamma_intra], d[:Q_full], d[:gamma_full],
            d[:Q_full] / max(d[:Q_intra], 1e-12),
            d[:evals_full][1], d[:evals_full][2], d[:evals_full][3])
    @printf("       Δ=(pp=%.4f, nn=%.4f, pn=%.4f) | PNP: sumP=%.10f |ΣPE-E|=%.2e diag_w=%.4f P_tgt=%.4f\n",
            d[:dpp], d[:dnn], d[:dpn], d[:sum_P], d[:sum_diff], d[:diag_weight], d[:P_target])
    @printf("       SO(48) idem=%.2e | M_%d(R): idem=%.2e comm_JC=%.2e Q_K=%.2e B_K=%.2e | Kato: λ_min=%.8f σ_min=%.8f |λ-σ²|=%.2e\n",
            d[:idem_err], d[:dim_real], d[:krein_idem_err], d[:comm_JC_err], d[:quadric_err], d[:incidence_err],
            d[:kato_lambda_min], d[:kato_sigma_min], d[:kato_identity_error])
end

function run_o16_benchmarks()
    t0 = time()
    println("================================================================================================================")
    println("  16O-CORE (sd-shell, N=24, SO(48)/U(24)) MIRROR & CRANKED BENCHMARKS: 20Ne & 24Mg")
    println("================================================================================================================")

    ctx_ne20 = build_space_context(SNT_O16_PATH, 20, "16O")
    ctx_mg24 = build_space_context(SNT_O16_PATH, 24, "16O")

    r0d1s = verify_o16_quadrupole(ctx_ne20)
    verify_o16_quadrupole(ctx_mg24)

    # 1. 20Ne (Z_val=2, N_val=2, omega=0.00 MeV) - axial prolate control
    println("\n--- Solving 20Ne (2p+2n above 16O, ħω=0.00 MeV, axial prolate seed) ---")
    R0_ne20 = build_ne20_axial_prolate_seed(ctx_ne20, 2, 2)
    sol_ne20 = solve_o16_hfb(ctx_ne20, R0_ne20; Z_val=2, N_val=2, omega=0.00,
                             mu_init=(-3.0, -3.0), max_iter=8000, tol=1e-7)
    d_ne20 = analyze_and_assert_state("20Ne", 2, 2, 0.00, ctx_ne20, sol_ne20, nothing)
    @assert d_ne20[:gamma_full] < 1.0 "Expected 20Ne axial prolate (gamma_full < 1.0), got $(d_ne20[:gamma_full])"
    @assert d_ne20[:evals_full][1] > 0.0 && d_ne20[:Q_full] > 0.0 "Expected 20Ne prolate evals_full[1] > 0, got $(d_ne20[:evals_full])"
    print_state_summary(d_ne20)

    # 2. 24Mg (Z_val=4, N_val=4, omega = 0.00, 0.25, 0.50 MeV)
    println("\n--- Solving 24Mg (4p+4n above 16O, ħω=0.00, 0.25, 0.50 MeV) ---")
    mg24_dict = Dict{Float64, Dict{Symbol, Any}}()
    R0_mg24_seed = build_mg24_seed(ctx_mg24, 4, 4)

    prev_R = R0_mg24_seed
    prev_mu = (-3.0, -3.0)
    R_ref_mg24 = nothing
    for w in [0.00, 0.25, 0.50]
        sol = solve_o16_hfb(ctx_mg24, prev_R; Z_val=4, N_val=4, omega=w,
                            mu_init=prev_mu, max_iter=8000, tol=1e-7)
        if w == 0.00
            R_ref_mg24 = sol.R
        end
        d = analyze_and_assert_state("24Mg", 4, 4, w, ctx_mg24, sol, R_ref_mg24)
        mg24_dict[w] = d
        print_state_summary(d)
        prev_R = sol.R
        prev_mu = sol.mu
    end

    payload = Dict{Symbol, Any}(
        :timestamp => string(Dates.now()),
        :snt_path => SNT_O16_PATH,
        :r0d1s => r0d1s,
        :ne20 => d_ne20,
        :mg24 => mg24_dict,
    )

    mkpath(dirname(OUT_JLS_PATH))
    serialize(OUT_JLS_PATH, payload)
    println("\nSerialized payload to $OUT_JLS_PATH (elapsed $(round(time() - t0; digits=2)) s).")
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_o16_benchmarks()
end
