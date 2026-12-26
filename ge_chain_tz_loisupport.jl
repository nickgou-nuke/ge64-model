#!/usr/bin/env julia
"""
Supporting T_z = 0 -> +1 -> +2 Calculation Across 72Kr* Evaporation Channels
for the AGATA@LNL 64Ge RDDS LOI (F.F. Zeng, G. de Angelis, T.R. Rodriguez, D. Tonev et al.).

Computes coupled SO(88)/U(44) Grassmannian HFB + Z_16 x Z_16 continuous-phase Onishi PNP +
Full-HO (r^2 Y_{2mu}) quadrupole invariants + (pp / nn / pn) pairing decomposition across:
  - 64Ge (4p + 4n, T_z =  0, 2alpha channel) at hbar*omega = 0.00, 0.20 MeV
  - 66Ge (4p + 6n, T_z = +1, 1alpha 2p channel) at hbar*omega = 0.00, 0.20 MeV
  - 68Ge (4p + 8n, T_z = +2, 4p channel) at hbar*omega = 0.00, 0.20 MeV
  - 64Zn (2p + 6n, T_z = +2, 1alpha 4p channel) at hbar*omega = 0.00, 0.20 MeV
using the shared 56Ni-core fp+0g9/2 interaction (Ge64_Ni56core_fpg92.snt, JUN45 with
standard (A/58)^(-0.3) mass scaling via `build_space_context`).
"""

using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "unified_nuclear_framework.jl"))

function make_even_seed(data, Z_val::Int, N_val::Int; g92_weight::Float64=0.08, break_pn::Bool=true)
    N = length(data.morbs)
    rho0 = zeros(Float64, N, N)
    kappa0 = zeros(Float64, N, N)
    v2 = zeros(Float64, N ÷ 2)
    for k in 1:(N ÷ 2)
        m_rep = data.morbs[2k - 1]
        if m_rep.orbit in (1, 5)
            v2[k] = 0.65
        elseif m_rep.orbit in (2, 6)
            v2[k] = 0.35
        elseif m_rep.orbit in (3, 7)
            v2[k] = 0.25
        else
            v2[k] = g92_weight
        end
    end
    p_pairs = [k for k in 1:(N ÷ 2) if data.morbs[2k - 1].tz < 0]
    n_pairs = [k for k in 1:(N ÷ 2) if data.morbs[2k - 1].tz > 0]
    v2[p_pairs] .= clamp.(v2[p_pairs] .* ((Z_val / 2.0) / sum(v2[p_pairs])), 0.01, 0.99)
    v2[n_pairs] .= clamp.(v2[n_pairs] .* ((N_val / 2.0) / sum(v2[n_pairs])), 0.01, 0.99)

    for k in 1:(N ÷ 2)
        i, j = 2k - 1, 2k
        vk = sqrt(v2[k]); uk = sqrt(1.0 - v2[k])
        rho0[i, i] = v2[k]; rho0[j, j] = v2[k]
        kappa0[i, j] = uk * vk; kappa0[j, i] = -uk * vk
    end

    A_seed = zeros(Float64, N, N)
    K_seed = zeros(Float64, N, N)
    for p in 1:N, q in (p + 1):N
        if data.morbs[p].tz == data.morbs[q].tz && abs(data.morbs[p].m2 - data.morbs[q].m2) == 4
            A_seed[p, q] += 0.05; A_seed[q, p] -= 0.05
        end
    end
    if break_pn
        idx_p = [m.idx for m in data.morbs if m.tz < 0]
        idx_n = [m.idx for m in data.morbs if m.tz > 0]
        for p in idx_p, n_i in idx_n
            if data.morbs[p].m2 == -data.morbs[n_i].m2
                A_seed[p, n_i] += 0.04; A_seed[n_i, p] -= 0.04
            end
        end
        for orb_p in 1:4
            for p in data.orb_to_morbs[orb_p], n_i in data.orb_to_morbs[orb_p + 4]
                if data.morbs[p].m2 == -data.morbs[n_i].m2
                    K_seed[p, n_i] = 0.03 * sign(data.morbs[p].m2)
                    K_seed[n_i, p] = -K_seed[p, n_i]
                end
            end
        end
    end
    G0 = [A_seed K_seed; K_seed A_seed]
    I2N = Matrix{Float64}(I, 2N, 2N)
    U0 = (I2N .+ 0.5 .* G0) \ (I2N .- 0.5 .* G0)
    R0 = U0 * pack_R(rho0, kappa0) * U0'
    return 0.5 .* (R0 .+ R0')
end

function run_even_case(ctx::SpaceContext, Jops, nuc::String, Z_val::Int, N_val::Int;
                       omega::Float64=0.0, g92_weight::Float64=0.08, seed_tag::String="fp_seed")
    N = ctx.N
    spe = ctx.data.spe
    idx_p = ctx.idx_p
    idx_n = ctx.idx_n
    I2N = Matrix{Float64}(I, 2N, 2N)

    R = make_even_seed(ctx.data, Z_val, N_val; g92_weight=g92_weight, break_pn=true)
    pen = 20.0
    mu_p, mu_n = -3.0, -3.0
    eta = 0.08
    st = eval_hfb(R, spe, ctx.V_hf_mat, ctx.V_pair_mat, idx_p, idx_n;
                  Np_target=Float64(Z_val), Nn_target=Float64(N_val),
                  pen=pen, mu_p=mu_p, mu_n=mu_n, omega=omega, Jx=ctx.Jx_real)

    for it in 1:1200
        G = st.H_gen * R .- R * st.H_gen
        G = 0.5 .* (G .- G')
        gnorm = norm(G)
        if gnorm < 1e-6 && abs(st.Np - Z_val) < 1e-5 && abs(st.Nn - N_val) < 1e-5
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
            if st_try.K_tot <= st.K_tot + 1e-13
                R = R_try; st = st_try; eta = min(0.25, step * 1.15); accepted = true; break
            end
            step *= 0.5
        end
        !accepted && (eta *= 0.25)
        if it % 15 == 0
            mu_p -= pen * (st.Np - Z_val)
            mu_n -= pen * (st.Nn - N_val)
            st = eval_hfb(R, spe, ctx.V_hf_mat, ctx.V_pair_mat, idx_p, idx_n;
                          Np_target=Float64(Z_val), Nn_target=Float64(N_val),
                          pen=pen, mu_p=mu_p, mu_n=mu_n, omega=omega, Jx=ctx.Jx_real)
        end
    end

    # Extra chemical potential polish if needed
    for _ in 1:6
        if abs(st.Np - Z_val) < 1e-5 && abs(st.Nn - N_val) < 1e-5
            break
        end
        mu_p -= pen * (st.Np - Z_val)
        mu_n -= pen * (st.Nn - N_val)
        st = eval_hfb(R, spe, ctx.V_hf_mat, ctx.V_pair_mat, idx_p, idx_n;
                      Np_target=Float64(Z_val), Nn_target=Float64(N_val),
                      pen=pen, mu_p=mu_p, mu_n=mu_n, omega=omega, Jx=ctx.Jx_real)
        for _ in 1:200
            G = 0.5 .* ((st.H_gen * R .- R * st.H_gen) .- (st.H_gen * R .- R * st.H_gen)')
            norm(G) < 1e-6 && break
            step = 0.08
            for _ in 1:20
                A = (0.5 * step) .* G
                U = (I2N .+ A) \ (I2N .- A)
                R_try = 0.5 .* (U * R * U' .+ (U * R * U')')
                st_try = eval_hfb(R_try, spe, ctx.V_hf_mat, ctx.V_pair_mat, idx_p, idx_n;
                                  Np_target=Float64(Z_val), Nn_target=Float64(N_val),
                                  pen=pen, mu_p=mu_p, mu_n=mu_n, omega=omega, Jx=ctx.Jx_real)
                if st_try.K_tot <= st.K_tot + 1e-13
                    R = R_try; st = st_try; break
                end
                step *= 0.5
            end
        end
    end

    idem_err = norm(R * R .- R)
    n_0g92 = real(tr(ctx.PS.P_g92 * st.rho))
    n_0g92_p = sum(st.rho[i, i] for i in ctx.idx_p if ctx.data.morbs[i].orbit == 4)
    n_0g92_n = sum(st.rho[i, i] for i in ctx.idx_n if ctx.data.morbs[i].orbit == 8)
    qf = quadrupole_tensor_invariants(st.rho, ctx.Q_full)
    qi = quadrupole_tensor_invariants(st.rho, ctx.Q_intra)
    sr = fast_pnp_sum_rules(R, ctx; Z_val=Z_val, N_val=N_val, M_p=16, M_n=16)

    @assert idem_err < 1e-11 "Idempotency error $idem_err for $nuc w=$omega"
    @assert abs(st.Np - Z_val) < 1e-4 "Np=$(st.Np) != $Z_val for $nuc w=$omega"
    @assert abs(st.Nn - N_val) < 1e-4 "Nn=$(st.Nn) != $N_val for $nuc w=$omega"
    @assert abs(sr.sum_P - 1.0) < 1e-6 "sum_P=$(sr.sum_P) != 1 for $nuc w=$omega"
    @assert sr.sum_diff < 1e-8 "sum_diff=$(sr.sum_diff) for $nuc w=$omega"

    dpp = norm(st.Delta[idx_p, idx_p])
    dnn = norm(st.Delta[idx_n, idx_n])
    dpn = norm(st.Delta[idx_p, idx_n])
    dtot = norm(st.Delta)

    rho_c = ComplexF64.(st.rho)
    J_vec = [real(tr(Jops.Jx * rho_c)), real(tr(Jops.Jy * rho_c)), real(tr(Jops.Jz * rho_c))]

    return Dict{Symbol, Any}(
        :nucleus => nuc, :A => ctx.A_target, :Z_val => Z_val, :N_val => N_val,
        :Tz => 0.5 * (N_val - Z_val), :omega => omega, :seed_tag => seed_tag,
        :Np => st.Np, :Nn => st.Nn,
        :E_hfb => st.E_hfb, :E_pnp => sr.E_pnp, :P_target => sr.P_target,
        :P_Tz_diag => sr.diag_weight, :sum_P => sr.sum_P, :sum_diff => sr.sum_diff,
        :dpp => dpp, :dnn => dnn, :dpn => dpn, :dtot => dtot,
        :jx => J_vec[1], :J_norm => norm(J_vec),
        :n_0g92 => n_0g92, :n_0g92_p => n_0g92_p, :n_0g92_n => n_0g92_n,
        :Q_full => qf.Qtot, :gamma_full => qf.gamma_deg,
        :Q_intra => qi.Qtot, :gamma_intra => qi.gamma_deg,
        :idem_err => idem_err, :R => R, :rho => st.rho,
    )
end

function main()
    snt56 = "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt"
    ctx_map = Dict{Int, SpaceContext}(
        64 => build_space_context(snt56, 64, "56Ni"),
        66 => build_space_context(snt56, 66, "56Ni"),
        68 => build_space_context(snt56, 68, "56Ni"),
    )
    Jops = build_J_operators(ctx_map[64].data)

    specs = [
        ("64Ge", 64, 4, 4, 0.00, 0.08, "fp_seed"),
        ("64Ge", 64, 4, 4, 0.20, 0.15, "g92_seed"),
        ("66Ge", 66, 4, 6, 0.00, 0.08, "fp_seed"),
        ("66Ge", 66, 4, 6, 0.00, 0.30, "g92_seed"),
        ("66Ge", 66, 4, 6, 0.20, 0.25, "g92_seed"),
        ("68Ge", 68, 4, 8, 0.00, 0.08, "fp_seed"),
        ("68Ge", 68, 4, 8, 0.00, 0.35, "g92_seed"),
        ("68Ge", 68, 4, 8, 0.20, 0.30, "g92_seed"),
        ("64Zn", 64, 2, 6, 0.00, 0.08, "fp_seed"),
        ("64Zn", 64, 2, 6, 0.00, 0.30, "g92_seed"),
        ("64Zn", 64, 2, 6, 0.20, 0.25, "g92_seed"),
    ]

    println("==========================================================================================================================================")
    println("  72Kr* EVAPORATION CHANNEL Tz = 0 -> +1 -> +2 SUPPORTING BENCHMARKS (56Ni core, SO(88)/U(44), Z16xZ16 PNP, Full-HO r^2 Y2)")
    println("==========================================================================================================================================")
    @printf("%-6s %4s %4s %-8s | %9s %9s | %6s | %15s | %6s %7s | %7s %6s | %8s %8s\n",
            "Nuc", "Tz", "hw", "Seed", "E_HFB", "E_PNP", "P(Z,N)", "||Δ||(pp/nn/pn)", "<Jx>", "n(g9/2)", "Q_full", "γ_fu°", "|ΔPE|", "||R2-R||")
    println("-"^148)

    results = Dict{Symbol, Any}[]
    for (nuc, A_t, zv, nv, w, gw, stag) in specs
        ctx = ctx_map[A_t]
        r = run_even_case(ctx, Jops, nuc, zv, nv; omega=w, g92_weight=gw, seed_tag=stag)
        push!(results, r)
        @printf("%-6s %+4.1f %4.2f %-8s | %9.4f %9.4f | %6.4f | %4.2f/%4.2f/%4.2f   | %6.3f %7.4f | %7.3f %6.2f | %8.1e %8.1e\n",
                nuc, r[:Tz], w, stag, r[:E_hfb], r[:E_pnp], r[:P_target],
                r[:dpp], r[:dnn], r[:dpn], r[:jx], r[:n_0g92],
                r[:Q_full], r[:gamma_full], r[:sum_diff], r[:idem_err])
    end

    # Cross-check cached static 64Ge ground state
    cache64 = "/home/goutev/ge64-model/runs/64Ge/64Ge_56Ni_gs_w0.00.jls"
    if isfile(cache64)
        st_c = deserialize(cache64)
        qf_c = quadrupole_tensor_invariants(Matrix{Float64}(st_c[:rho]), ctx_map[64].Q_full)
        @printf("\nCached 64Ge check: E_HFB = %.5f MeV (fresh %.5f MeV), Q_full = %.4f (%.2f deg)\n",
                st_c[:E_hfb], results[1][:E_hfb], qf_c.Qtot, qf_c.gamma_deg)
    end

    out_jls = "/home/goutev/ge64-model/runs/tz_chain_loisupport.jls"
    serialize(out_jls, results)
    println("Saved results to $out_jls.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
