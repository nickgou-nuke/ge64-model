#!/usr/bin/env julia
# Odd-Odd 64Ga (Z=3, N=5 above 56Ni core) Quasiparticle-Blocked HFB Benchmark
# Tests O^-(2N_p)/U(N_p) x O^-(2N_n)/U(N_n) species-factorized odd blocking
# inside SO(88)/U(44) (combined det = (-1)(-1) = +1) on Ge64_Ni56core_fpg92.snt,
# plus full 3x3 quadrupole tensor (Q_tot, gamma) and Z_16 x Z_16 Peirce PNP.

using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "ge64_hfb_grassmann.jl"))
include(joinpath(@__DIR__, "peirce_projectors.jl"))

function build_cartesian_quadrupole_ga(data)
    N = length(data.morbs)
    Jx = zeros(ComplexF64, N, N)
    Jy = zeros(ComplexF64, N, N)
    Jz = zeros(ComplexF64, N, N)
    for p in 1:N, q in 1:N
        mp = data.morbs[p]; mq = data.morbs[q]
        mp.orbit != mq.orbit && continue
        if p == q
            Jz[p, p] = mp.m2 / 2.0
        elseif mp.m2 == mq.m2 + 2
            val = 0.5 * sqrt(Float64(mq.j2 * (mq.j2 + 2) - mq.m2 * (mq.m2 + 2)))
            Jx[p, q] = 0.5 * val; Jy[p, q] = -0.5im * val
        elseif mp.m2 + 2 == mq.m2
            val = 0.5 * sqrt(Float64(mp.j2 * (mp.j2 + 2) - mp.m2 * (mp.m2 + 2)))
            Jx[p, q] = 0.5 * val; Jy[p, q] = 0.5im * val
        end
    end
    J2 = Jx * Jx + Jy * Jy + Jz * Jz
    Js = [Jx, Jy, Jz]
    ops = [zeros(ComplexF64, N, N) for _ in 1:3, _ in 1:3]
    for a in 1:3, b in 1:3
        ops[a, b] = 1.5 * (Js[a] * Js[b] + Js[b] * Js[a]) - (a == b ? J2 : zeros(ComplexF64, N, N))
    end
    return ops
end

function quad_invariants_ga(rho::AbstractMatrix{<:Number}, Qops)
    Q = zeros(Float64, 3, 3)
    for a in 1:3, b in 1:3
        Q[a, b] = real(tr(Qops[a, b] * ComplexF64.(rho)))
    end
    Q = 0.5 * (Q + Q')
    evs = sort(eigvals(Symmetric(Q)))
    Q_tot = sqrt((2.0 / 3.0) * sum(evs .^ 2))
    gamma_deg = Q_tot > 1e-8 ? acosd(clamp(evs[3] / Q_tot, -1.0, 1.0)) : 0.0
    return (Qzz=Q[3, 3], Q_tot=Q_tot, gamma_deg=gamma_deg, eigs=evs)
end

function make_odd_odd_blocked_seed(data; block_p_pair::Int, block_n_pair::Int,
                                   Np_target::Float64=3.0, Nn_target::Float64=5.0,
                                   allow_pn_mix::Bool=false)
    N = length(data.morbs)
    rho0 = zeros(Float64, N, N)
    kappa0 = zeros(Float64, N, N)

    # Pair weights for unblocked time-reversed Kramers pairs
    v2 = zeros(Float64, N ÷ 2)
    for k in 1:(N ÷ 2)
        if k == block_p_pair || k == block_n_pair
            v2[k] = 0.0
        else
            m_rep = data.morbs[2k - 1]
            v2[k] = m_rep.orbit in (1, 5) ? 0.55 : (m_rep.orbit in (2, 6) ? 0.30 : (m_rep.orbit in (3, 7) ? 0.20 : 0.05))
        end
    end
    p_unblk = [k for k in 1:(N ÷ 2) if data.morbs[2k - 1].tz < 0 && k != block_p_pair]
    n_unblk = [k for k in 1:(N ÷ 2) if data.morbs[2k - 1].tz > 0 && k != block_n_pair]
    v2[p_unblk] .= clamp.(v2[p_unblk] .* (((Np_target - 1.0) / 2.0) / sum(v2[p_unblk])), 0.01, 0.99)
    v2[n_unblk] .= clamp.(v2[n_unblk] .* (((Nn_target - 1.0) / 2.0) / sum(v2[n_unblk])), 0.01, 0.99)

    for k in 1:(N ÷ 2)
        i, j = 2k - 1, 2k
        if k == block_p_pair || k == block_n_pair
            # Blocked quasiparticle: orbital i occupied (1), time-reversed partner j empty (0)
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
                A_seed[p, n_i] += 0.03; A_seed[n_i, p] -= 0.03
            end
        end
    end
    G0 = [A_seed K_seed; K_seed A_seed]
    I2N = Matrix{Float64}(I, 2N, 2N)
    U0 = (I2N .+ 0.5 .* G0) \ (I2N .- 0.5 .* G0)
    R = 0.5 .* (U0 * pack_R(rho0, kappa0) * U0' .+ (U0 * pack_R(rho0, kappa0) * U0')')
    return R
end

function run_ga64_case(data, V_hf_mat, V_pair_mat, Jx, Qops, label::String;
                       block_p_pair::Int, block_n_pair::Int, allow_pn_mix::Bool)
    N = length(data.morbs)
    spe = data.spe
    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]
    g92_idx = [m.idx for m in data.morbs if m.orbit in (4, 8)]
    I2N = Matrix{Float64}(I, 2N, 2N)
    SigX = [zeros(N, N) Matrix{Float64}(I, N, N); Matrix{Float64}(I, N, N) zeros(N, N)]

    R = make_odd_odd_blocked_seed(data; block_p_pair=block_p_pair, block_n_pair=block_n_pair,
                                  Np_target=3.0, Nn_target=5.0, allow_pn_mix=allow_pn_mix)

    pen = 20.0
    mu_p, mu_n = -3.0, -3.0
    eta = 0.08
    st = eval_hfb(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                  Np_target=3.0, Nn_target=5.0, pen=pen, mu_p=mu_p, mu_n=mu_n, omega=0.0, Jx=Jx)
    gnorm = Inf
    for it in 1:1600
        G = st.H_gen * R .- R * st.H_gen
        G = 0.5 .* (G .- G')
        if !allow_pn_mix
            # Enforce exact O^-(44)/U(22) x O^-(44)/U(22) species factorization
            G[idx_p, idx_n] .= 0.0; G[idx_n, idx_p] .= 0.0
            G[idx_p, N .+ idx_n] .= 0.0; G[N .+ idx_n, idx_p] .= 0.0
            G[N .+ idx_p, idx_n] .= 0.0; G[idx_n, N .+ idx_p] .= 0.0
            G[N .+ idx_p, N .+ idx_n] .= 0.0; G[N .+ idx_n, N .+ idx_p] .= 0.0
            G = 0.5 .* (G .- G')
        end
        gnorm = norm(G)
        if gnorm < 1e-7 && abs(st.Np - 3.0) < 1e-6 && abs(st.Nn - 5.0) < 1e-6
            break
        end
        accepted = false
        step = eta
        for _ in 1:25
            A = (0.5 * step) .* G
            U = (I2N .+ A) \ (I2N .- A)
            R_try = 0.5 .* (U * R * U' .+ (U * R * U')')
            st_try = eval_hfb(R_try, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                              Np_target=3.0, Nn_target=5.0, pen=pen, mu_p=mu_p, mu_n=mu_n, omega=0.0, Jx=Jx)
            if st_try.K_tot <= st.K_tot + 1e-13
                R = R_try; st = st_try; eta = min(0.25, step * 1.15); accepted = true; break
            end
            step *= 0.5
        end
        !accepted && (eta *= 0.25)
        if it % 15 == 0
            mu_p -= pen * (st.Np - 3.0)
            mu_n -= pen * (st.Nn - 5.0)
            st = eval_hfb(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                          Np_target=3.0, Nn_target=5.0, pen=pen, mu_p=mu_p, mu_n=mu_n, omega=0.0, Jx=Jx)
        end
    end

    # Check factorized O^-(44)/U(22) x O^-(44)/U(22) topology via bogoliubov determinant parity
    V_blk, U_blk = extract_bogoliubov_UV(R)
    det_tot = real(det([V_blk; U_blk]' * [I(N); zeros(N, N)]))
    idem_err = norm(R * R .- R)
    ph_err = norm(SigX * R * SigX .- (I2N .- R))
    qinv = quad_invariants_ga(st.rho, Qops)
    n_g92 = sum(st.rho[idx, idx] for idx in g92_idx)
    e_pnp = NaN
    norm_pnp = 0.0
    neighbor_hits = String[]
    try
        pnp = peirce_pnp_energy(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                                Z_target=3, N_target=5, M_p=16, M_n=16)
        e_pnp = pnp.E_pnp
        norm_pnp = pnp.norm_pnp
    catch err
        if err isa AssertionError
            for (zp, zn) in ((2, 6), (4, 4), (2, 4), (4, 6))
                try
                    pnp_nb = peirce_pnp_energy(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                                               Z_target=zp, N_target=zn, M_p=16, M_n=16)
                    if pnp_nb.norm_pnp > 1e-4
                        push!(neighbor_hits, @sprintf("(%d,%d): norm=%.4f E=%.5f", zp, zn, pnp_nb.norm_pnp, pnp_nb.E_pnp))
                    end
                catch err_nb
                    err_nb isa AssertionError || rethrow(err_nb)
                end
            end
        else
            rethrow(err)
        end
    end

    @printf("%-24s | E_HFB=%10.5f | E_PNP=%10.5f (norm=%.4f) | ||Δ||=%.4f (pp=%.3f,nn=%.3f,pn=%.3f) | <n(g9)>=%.4f | Q=%.2f γ=%.1f° | ||R²-R||=%.2e\n",
            label, st.E_hfb, e_pnp, norm_pnp, norm(st.Delta),
            norm(st.Delta[idx_p, idx_p]), norm(st.Delta[idx_n, idx_n]), norm(st.Delta[idx_p, idx_n]),
            n_g92, qinv.Q_tot, qinv.gamma_deg, idem_err)
    if !isempty(neighbor_hits)
        println("  -> P(3,5) ≈ 0; nonzero even-even neighbor weights: ", join(neighbor_hits, "; "))
    end
    return (label=label, R=R, rho=st.rho, E_hfb=st.E_hfb, E_pnp=e_pnp,
            norm_pnp=norm_pnp, Q_tot=qinv.Q_tot, gamma=qinv.gamma_deg)
end

function main()
    snt_path = joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt")
    data = load_snt_mscheme(snt_path; A_target=64)
    N = length(data.morbs)
    V_hf_mat = reshape(permutedims(data.V, (1, 3, 4, 2)), N * N, N * N)
    V_pair_mat = reshape(data.V, N * N, N * N)
    Jx = build_Jx_matrix(data)
    Qops = build_cartesian_quadrupole_ga(data)

    # Pairs: orb 1 (p 1p3/2): pairs 1..2; orb 5 (n 1p3/2): pairs 3..4; orb 2 (p 0f5/2): pairs 5..7; orb 6 (n 0f5/2): pairs 8..10
    p1 = findfirst(k -> data.morbs[2k - 1].orbit == 1, 1:(N ÷ 2))
    n1 = findfirst(k -> data.morbs[2k - 1].orbit == 5, 1:(N ÷ 2))
    p2 = findfirst(k -> data.morbs[2k - 1].orbit == 2, 1:(N ÷ 2))
    n2 = findfirst(k -> data.morbs[2k - 1].orbit == 6, 1:(N ÷ 2))

    println("==============================================================================================================================")
    println("  Odd-Odd 64Ga (Z=3, N=5 above 56Ni) Blocked HFB Benchmark: O^-(44)/U(22) x O^-(44)/U(22) vs Coupled SO(88)/U(44)")
    println("==============================================================================================================================")
    r1 = run_ga64_case(data, V_hf_mat, V_pair_mat, Jx, Qops, "Factorized p(p3/2)xn(p3/2)"; block_p_pair=p1, block_n_pair=n1, allow_pn_mix=false)
    r2 = run_ga64_case(data, V_hf_mat, V_pair_mat, Jx, Qops, "Factorized p(f5/2)xn(p3/2)"; block_p_pair=p2, block_n_pair=n1, allow_pn_mix=false)
    r3 = run_ga64_case(data, V_hf_mat, V_pair_mat, Jx, Qops, "Coupled SO(88) p3/2xn3/2";  block_p_pair=p1, block_n_pair=n1, allow_pn_mix=true)
    r4 = run_ga64_case(data, V_hf_mat, V_pair_mat, Jx, Qops, "Coupled SO(88) f5/2xn3/2";  block_p_pair=p2, block_n_pair=n1, allow_pn_mix=true)

    out_dir = "/home/goutev/ge64-model/runs/64Ga"
    mkpath(out_dir)
    serialize(joinpath(out_dir, "ga64_hfb_blocked.jls"), (r1=r1, r2=r2, r3=r3, r4=r4))
    println("Saved converged 64Ga odd-odd states to ", joinpath(out_dir, "ga64_hfb_blocked.jls"))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
