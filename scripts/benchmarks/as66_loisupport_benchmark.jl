#!/usr/bin/env julia
"""
Supporting 66As (Z=33, N=33 => 5p + 5n above 56Ni core) Odd-Odd & Isoscalar-Pair HFB Benchmark
for the AGATA@LNL 64Ge RDDS LOI (F.F. Zeng, G. de Angelis, T.R. Rodriguez, D. Tonev et al.).

Runs 5 targeted Grassmannian HFB + Z_16 x Z_16 PNP + Full-HO (Q_full, gamma_full) + PA J-alignment cases:
  1. O^-(44)/U(22) x O^-(44)/U(22) blocked p(1p3/2) x n(1p3/2) at hbar*omega = 0.00 MeV
  2. O^-(44)/U(22) x O^-(44)/U(22) blocked p(0g9/2) x n(0g9/2) at hbar*omega = 0.00 MeV
  3. O^-(44)/U(22) x O^-(44)/U(22) blocked p(0g9/2) x n(0g9/2) at hbar*omega = 0.40 MeV
  4. Coupled SO(88)/U(44) seeded from p(0g9/2) x n(0g9/2) at hbar*omega = 0.00 MeV
  5. Coupled SO(88)/U(44) seeded from p(0g9/2) x n(0g9/2) at hbar*omega = 0.40 MeV
"""

using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "..", "..", "unified_nuclear_framework.jl"))

function find_pair_index(data, tz_target::Int, l_target::Int, j2_target::Int; highest_m::Bool=false)
    cands = Int[]
    N = length(data.morbs)
    for k in 1:(N ÷ 2)
        m = data.morbs[2k - 1]
        orb = data.orbits[m.orbit]
        if m.tz == tz_target && orb.l == l_target && orb.j2 == j2_target
            push!(cands, k)
        end
    end
    @assert !isempty(cands) "No pair found for tz=$tz_target l=$l_target j2=$j2_target"
    if highest_m
        sort!(cands; by = k -> abs(data.morbs[2k - 1].m2), rev=true)
    end
    return cands[1]
end

function make_as66_seed(data; block_p_pair::Int, block_n_pair::Int, allow_pn_mix::Bool=false)
    N = length(data.morbs)
    rho0 = zeros(Float64, N, N)
    kappa0 = zeros(Float64, N, N)
    v2 = zeros(Float64, N ÷ 2)
    for k in 1:(N ÷ 2)
        if k == block_p_pair || k == block_n_pair
            v2[k] = 0.0
        else
            m_rep = data.morbs[2k - 1]
            orb = data.orbits[m_rep.orbit]
            v2[k] = (orb.l == 1 && orb.j2 == 3) ? 0.65 :
                    (orb.l == 3 && orb.j2 == 5) ? 0.45 :
                    (orb.l == 1 && orb.j2 == 1) ? 0.25 : 0.15
        end
    end
    p_unblk = [k for k in 1:(N ÷ 2) if data.morbs[2k - 1].tz < 0 && k != block_p_pair]
    n_unblk = [k for k in 1:(N ÷ 2) if data.morbs[2k - 1].tz > 0 && k != block_n_pair]
    v2[p_unblk] .= clamp.(v2[p_unblk] .* (2.0 / sum(v2[p_unblk])), 0.01, 0.99)
    v2[n_unblk] .= clamp.(v2[n_unblk] .* (2.0 / sum(v2[n_unblk])), 0.01, 0.99)

    for k in 1:(N ÷ 2)
        i, j = 2k - 1, 2k
        if k == block_p_pair || k == block_n_pair
            rho0[i, i] = 1.0
            rho0[j, j] = 0.0
        else
            vk = sqrt(v2[k]); uk = sqrt(1.0 - v2[k])
            rho0[i, i] = v2[k]; rho0[j, j] = v2[k]
            kappa0[i, j] = uk * vk; kappa0[j, i] = -uk * vk
        end
    end

    A_seed = zeros(Float64, N, N)
    for p in 1:N, q in (p+1):N
        if data.morbs[p].tz == data.morbs[q].tz && abs(data.morbs[p].m2 - data.morbs[q].m2) == 4
            A_seed[p, q] += 0.05; A_seed[q, p] -= 0.05
        end
    end
    K_seed = zeros(Float64, N, N)
    if allow_pn_mix
        idx_p = [m.idx for m in data.morbs if m.tz < 0]
        idx_n = [m.idx for m in data.morbs if m.tz > 0]
        for p in idx_p, n_i in idx_n
            if data.morbs[p].m2 == -data.morbs[n_i].m2
                A_seed[p, n_i] += 0.04; A_seed[n_i, p] -= 0.04
                K_seed[p, n_i] += 0.05; K_seed[n_i, p] -= 0.05
            end
        end
    end
    G0 = [A_seed K_seed; K_seed A_seed]
    I2N = Matrix{Float64}(I, 2N, 2N)
    U0 = (I2N .+ 0.5 .* G0) \ (I2N .- 0.5 .* G0)
    return 0.5 .* (U0 * pack_R(rho0, kappa0) * U0' .+ (U0 * pack_R(rho0, kappa0) * U0')')
end

function run_as66_case(ctx::SpaceContext, Jops, label::String;
                       block_p_pair::Int, block_n_pair::Int,
                       allow_pn_mix::Bool, omega::Float64)
    N = ctx.N
    spe = ctx.data.spe
    idx_p = ctx.idx_p
    idx_n = ctx.idx_n
    I2N = Matrix{Float64}(I, 2N, 2N)

    R = make_as66_seed(ctx.data; block_p_pair=block_p_pair, block_n_pair=block_n_pair,
                       allow_pn_mix=allow_pn_mix)
    pen = 20.0
    mu_p, mu_n = -3.0, -3.0
    eta = 0.08
    st = eval_hfb(R, spe, ctx.V_hf_mat, ctx.V_pair_mat, idx_p, idx_n;
                  Np_target=5.0, Nn_target=5.0, pen=pen, mu_p=mu_p, mu_n=mu_n,
                  omega=omega, Jx=ctx.Jx_real)

    for it in 1:1000
        G = st.H_gen * R .- R * st.H_gen
        G = 0.5 .* (G .- G')
        if !allow_pn_mix
            G[idx_p, idx_n] .= 0.0; G[idx_n, idx_p] .= 0.0
            G[idx_p, N .+ idx_n] .= 0.0; G[N .+ idx_n, idx_p] .= 0.0
            G[N .+ idx_p, idx_n] .= 0.0; G[idx_n, N .+ idx_p] .= 0.0
            G[N .+ idx_p, N .+ idx_n] .= 0.0; G[N .+ idx_n, N .+ idx_p] .= 0.0
            G = 0.5 .* (G .- G')
        end
        gnorm = norm(G)
        if gnorm < 1e-6 && abs(st.Np - 5.0) < 1e-5 && abs(st.Nn - 5.0) < 1e-5
            break
        end
        accepted = false
        step = eta
        for _ in 1:25
            A = (0.5 * step) .* G
            U = (I2N .+ A) \ (I2N .- A)
            R_try = 0.5 .* (U * R * U' .+ (U * R * U')')
            st_try = eval_hfb(R_try, spe, ctx.V_hf_mat, ctx.V_pair_mat, idx_p, idx_n;
                              Np_target=5.0, Nn_target=5.0, pen=pen, mu_p=mu_p, mu_n=mu_n,
                              omega=omega, Jx=ctx.Jx_real)
            if st_try.K_tot <= st.K_tot + 1e-13
                R = R_try; st = st_try; eta = min(0.25, step * 1.15); accepted = true; break
            end
            step *= 0.5
        end
        !accepted && (eta *= 0.25)
        if it % 15 == 0
            mu_p -= pen * (st.Np - 5.0)
            mu_n -= pen * (st.Nn - 5.0)
            st = eval_hfb(R, spe, ctx.V_hf_mat, ctx.V_pair_mat, idx_p, idx_n;
                          Np_target=5.0, Nn_target=5.0, pen=pen, mu_p=mu_p, mu_n=mu_n,
                          omega=omega, Jx=ctx.Jx_real)
        end
    end

    idem_err = norm(R * R .- R)
    n_0g92 = real(tr(ctx.PS.P_g92 * st.rho))
    qf = quadrupole_tensor_invariants(st.rho, ctx.Q_full)
    sr = fast_pnp_sum_rules(R, ctx; Z_val=5, N_val=5, M_p=16, M_n=16)

    # Pairing channel decomposition
    dpp = norm(st.Delta[idx_p, idx_p])
    dnn = norm(st.Delta[idx_n, idx_n])
    dpn = norm(st.Delta[idx_p, idx_n])
    dtot = norm(st.Delta)

    # Angular momentum expectation vector & principal-axis alignment (short <= mid <= long)
    rho_c = ComplexF64.(st.rho)
    J_vec = [real(tr(Jops.Jx * rho_c)), real(tr(Jops.Jy * rho_c)), real(tr(Jops.Jz * rho_c))]
    F_T = eigen(Symmetric(qf.T)) # ascending: short (min), inter (mid), long (max)
    J_pa = abs.(F_T.vectors' * J_vec)

    return Dict(
        :label => label, :omega => omega, :allow_pn_mix => allow_pn_mix,
        :E_hfb => st.E_hfb, :E_pnp => sr.E_pnp, :P55 => sr.P_target,
        :P_diag => sr.diag_weight, :sum_P => sr.sum_P, :sum_diff => sr.sum_diff,
        :dpp => dpp, :dnn => dnn, :dpn => dpn, :dtot => dtot,
        :jx => J_vec[1], :J_norm => norm(J_vec), :J_pa => J_pa,
        :n_0g92 => n_0g92, :Q_full => qf.Qtot, :gamma_full => qf.gamma_deg,
        :T_evals => F_T.values, :idem_err => idem_err, :R => R, :rho => st.rho,
    )
end

function main()
    snt56 = "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt"
    ctx = build_space_context(snt56, 66, "56Ni")
    Jops = build_J_operators(ctx.data)

    p_p32 = find_pair_index(ctx.data, -1, 1, 3)
    n_p32 = find_pair_index(ctx.data,  1, 1, 3)
    p_g92 = find_pair_index(ctx.data, -1, 4, 9; highest_m=true)
    n_g92 = find_pair_index(ctx.data,  1, 4, 9; highest_m=true)

    cases = [
        ("O^- x O^- p(1p3/2)x n(1p3/2) w=0.00", p_p32, n_p32, false, 0.00),
        ("O^- x O^- p(0g9/2)x n(0g9/2) w=0.00", p_g92, n_g92, false, 0.00),
        ("O^- x O^- p(0g9/2)x n(0g9/2) w=0.40", p_g92, n_g92, false, 0.40),
        ("Coupled SO(88) g9/2^2 seed w=0.00",   p_g92, n_g92, true,  0.00),
        ("Coupled SO(88) g9/2^2 seed w=0.40",   p_g92, n_g92, true,  0.40),
    ]

    println("============================================================================================================================")
    println("  66As (Z=33, N=33 => 5p+5n, 56Ni core) SUPPORTING BENCHMARK FOR AGATA@LNL 64Ge LOI")
    println("============================================================================================================================")
    @printf("%-34s | %9s %9s | %6s %6s | %15s | %6s %6s | %7s %6s | %s\n",
            "Case", "E_HFB", "E_PNP", "P(5,5)", "P_diag", "||Δ||(pp/nn/pn)", "<Jx>", "n(g9)", "Q_full", "γ_fu°", "PA(|Js|,|Ji|,|Jl|)")
    println("-"^142)

    results = Dict{Symbol, Any}[]
    for (lbl, bp, bn, pn_mix, w) in cases
        r = run_as66_case(ctx, Jops, lbl; block_p_pair=bp, block_n_pair=bn,
                          allow_pn_mix=pn_mix, omega=w)
        push!(results, r)
        epnp_s = isnan(r[:E_pnp]) ? "      NaN" : @sprintf("%9.4f", r[:E_pnp])
        @printf("%-34s | %9.4f %s | %6.4f %6.4f | %4.2f/%4.2f/%4.2f   | %6.3f %6.4f | %7.3f %6.2f | (%.2f, %.2f, %.2f)\n",
                lbl, r[:E_hfb], epnp_s, r[:P55], r[:P_diag],
                r[:dpp], r[:dnn], r[:dpn], r[:jx], r[:n_0g92],
                r[:Q_full], r[:gamma_full], r[:J_pa][1], r[:J_pa][2], r[:J_pa][3])
    end

    mkpath("/home/goutev/ge64-model/runs/66As")
    out_jls = "/home/goutev/ge64-model/runs/66As/as66_loisupport.jls"
    serialize(out_jls, results)
    println("\nSaved 66As results cleanly to $out_jls.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
