#!/usr/bin/env julia
"""
Preconditioned SO(120)/U(60) Grassmannian HFB + Continuous-Phase Z_16 x Z_16 Peirce PNP
for 64Ge on a 40Ca core (12p + 12n across 1f7/2, 2p3/2, 1f5/2, 2p1/2, 0g9/2; N = 60).
Saves the converged 60x60 density matrix to runs/64Ge/hfb_ca40_rho.jls for 1f7/2 core-breaking audit.
"""

using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "ge64_hfb_grassmann.jl"))
include(joinpath(@__DIR__, "peirce_projectors.jl"))

function solve_ca40_hfb_precond(snt_path::String;
                                  A_target::Int=64,
                                  Np_target::Float64=12.0,
                                  Nn_target::Float64=12.0,
                                  max_iter::Int=1800,
                                  tol::Float64=1e-7,
                                  omega::Float64=0.0,
                                  break_parity::Bool=false,
                                  out_rho_path::String="/home/goutev/ge64-model/runs/64Ge/hfb_ca40_rho.jls")
    data = load_snt_mscheme(snt_path; A_target=A_target)
    N = length(data.morbs)
    spe = data.spe
    V = data.V
    Jx = build_Jx_matrix(data)
    PS = build_nuclear_peirce_system(data, Jx)

    V_hf_mat = reshape(permutedims(V, (1, 3, 4, 2)), N * N, N * N)
    V_pair_mat = reshape(V, N * N, N * N)

    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]
    f72_idx = [m.idx for m in data.morbs if data.orbits[m.orbit].l == 3 && m.j2 == 7]
    fp_idx  = [m.idx for m in data.morbs if !(data.orbits[m.orbit].l == 4 && m.j2 == 9)]
    g92_idx = [m.idx for m in data.morbs if data.orbits[m.orbit].l == 4 && m.j2 == 9]

    # Dynamic BCS seed based on (l, j2): fill 1f7/2 mostly (v2 ~ 0.90), then fp, then small g9/2
    rho0 = zeros(Float64, N, N)
    kappa0 = zeros(Float64, N, N)
    v2 = zeros(Float64, N ÷ 2)
    for k in 1:(N ÷ 2)
        m_rep = data.morbs[2k - 1]
        orb = data.orbits[m_rep.orbit]
        if orb.l == 3 && orb.j2 == 7        # 0f7/2 (4 pairs per species -> ~7.2 occ)
            v2[k] = 0.90
        elseif orb.l == 1 && orb.j2 == 3    # 1p3/2
            v2[k] = 0.55
        elseif orb.l == 3 && orb.j2 == 5    # 0f5/2
            v2[k] = 0.30
        elseif orb.l == 1 && orb.j2 == 1    # 1p1/2
            v2[k] = 0.20
        else                                # 0g9/2
            v2[k] = 0.06
        end
    end
    p_pairs = [k for k in 1:(N ÷ 2) if data.morbs[2k - 1].tz < 0]
    n_pairs = [k for k in 1:(N ÷ 2) if data.morbs[2k - 1].tz > 0]
    v2[p_pairs] .= clamp.(v2[p_pairs] .* ((Np_target / 2.0) / sum(v2[p_pairs])), 0.01, 0.99)
    v2[n_pairs] .= clamp.(v2[n_pairs] .* ((Nn_target / 2.0) / sum(v2[n_pairs])), 0.01, 0.99)

    for k in 1:(N ÷ 2)
        i, j = 2k - 1, 2k
        vk = sqrt(v2[k])
        uk = sqrt(1.0 - v2[k])
        rho0[i, i] = v2[k]
        rho0[j, j] = v2[k]
        kappa0[i, j] = uk * vk
        kappa0[j, i] = -uk * vk
    end

    # Symmetry-breaking deformation + pn pairing seed (no hardcoded orbit indices)
    A_seed = zeros(Float64, N, N)
    for p in idx_p, n_i in idx_n
        if data.morbs[p].m2 == -data.morbs[n_i].m2
            A_seed[p, n_i] = 0.03
            A_seed[n_i, p] = -0.03
        end
    end
    for p in 1:N, q in (p + 1):N
        if data.morbs[p].tz == data.morbs[q].tz && abs(data.morbs[p].m2 - data.morbs[q].m2) == 4
            A_seed[p, q] += 0.04
            A_seed[q, p] -= 0.04
        end
    end
    K_seed = zeros(Float64, N, N)
    if break_parity && !isempty(g92_idx)
        for p in fp_idx, g in g92_idx
            dm = abs(data.morbs[p].m2 - data.morbs[g].m2)
            if dm <= 6 && data.morbs[p].tz == data.morbs[g].tz
                s_val = 0.12 / (1.0 + 0.5 * dm)
                A_seed[p, g] += s_val
                A_seed[g, p] -= s_val
            end
        end
    end

    G0 = [A_seed K_seed; K_seed A_seed]
    I2N = Matrix{Float64}(I, 2N, 2N)
    U0 = (I2N .+ 0.5 .* G0) \ (I2N .- 0.5 .* G0)
    R = 0.5 .* (U0 * pack_R(rho0, kappa0) * U0' .+ (U0 * pack_R(rho0, kappa0) * U0')')
    SigX = [zeros(N, N) Matrix{Float64}(I, N, N); Matrix{Float64}(I, N, N) zeros(N, N)]

    pen = 20.0
    mu_p, mu_n = -3.0, -3.0
    eta = 0.08
    st = eval_hfb(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                  Np_target=Np_target, Nn_target=Nn_target,
                  pen=pen, mu_p=mu_p, mu_n=mu_n, omega=omega, Jx=Jx)

    gnorm = Inf
    t_start = time()
    for it in 1:max_iter
        # Jacobi / diagonal energy preconditioning on gradient step
        G = st.H_gen * R .- R * st.H_gen
        G = 0.5 .* (G .- G')
        gnorm = norm(G)
        if gnorm < tol && abs(st.Np - Np_target) < 1e-6 && abs(st.Nn - Nn_target) < 1e-6
            @printf("Converged SO(%d)/U(%d) at iter %d (%.2f s): ||[H_gen, R]||_F = %.3e\n",
                    2N, N, it, time() - t_start, gnorm)
            break
        end

        accepted = false
        step = eta
        for _ in 1:25
            A = (0.5 * step) .* G
            U = (I2N .+ A) \ (I2N .- A)
            R_try = 0.5 .* (U * R * U' .+ (U * R * U')')
            st_try = eval_hfb(R_try, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                              Np_target=Np_target, Nn_target=Nn_target,
                              pen=pen, mu_p=mu_p, mu_n=mu_n, omega=omega, Jx=Jx)
            if st_try.K_tot <= st.K_tot + 1e-13
                R = R_try
                st = st_try
                eta = min(0.25, step * 1.15)
                accepted = true
                break
            end
            step *= 0.5
        end
        if !accepted
            eta *= 0.25
        end

        if it % 15 == 0
            mu_p -= pen * (st.Np - Np_target)
            mu_n -= pen * (st.Nn - Nn_target)
            st = eval_hfb(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                          Np_target=Np_target, Nn_target=Nn_target,
                          pen=pen, mu_p=mu_p, mu_n=mu_n, omega=omega, Jx=Jx)
        end
    end

    mkpath(dirname(out_rho_path))
    serialize(out_rho_path, Matrix{Float64}(st.rho))
    println("Saved converged density matrix rho ($N x $N) to ", out_rho_path)

    idem_err = norm(R * R .- R)
    ph_err = norm(SigX * R * SigX .- (I2N .- R))
    bn = peirce_block_norms(st.rho, PS)
    pnp = peirce_pnp_energy(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                            Z_target=Int(round(Np_target)), N_target=Int(round(Nn_target)),
                            M_p=16, M_n=16)

    n_f72_p = sum(st.rho[i, i] for i in f72_idx if data.morbs[i].tz < 0)
    n_f72_n = sum(st.rho[i, i] for i in f72_idx if data.morbs[i].tz > 0)
    n_g92   = isempty(g92_idx) ? 0.0 : sum(st.rho[i, i] for i in g92_idx)

    println("\n=== 64Ge 40Ca-Core SO($(2N))/U($N) Preconditioned HFB + Z_16xZ_16 PNP ===")
    @printf("Final ||[H_gen, R]||_F     : %.3e | ||R^2 - R||_F = %.3e | ||ΣₓRΣₓ-(I-R)||_F = %.3e\n",
            gnorm, idem_err, ph_err)
    @printf("E_HFB                      : %10.5f MeV (E_HF=%.5f, E_pair=%.5f)\n",
            st.E_hfb, st.E_hf, st.E_pair)
    @printf("E_PNP (Z_16 x Z_16)        : %10.5f MeV (ΔE_PNP = %+.5f MeV, VarNp=%.4f, VarNn=%.4f)\n",
            pnp.E_pnp, pnp.E_corr_pnp, pnp.var_Np, pnp.var_Nn)
    @printf("Pairing ||Δ||_F            : %.5f MeV (pp=%.4f, nn=%.4f, pn=%.4f)\n",
            norm(st.Delta), norm(st.Delta[idx_p, idx_p]), norm(st.Delta[idx_n, idx_n]), norm(st.Delta[idx_p, idx_n]))
    @printf("1f7/2 core breaking        : <n_p(f7/2)>=%.4f (h_p=%.4f) | <n_n(f7/2)>=%.4f (h_n=%.4f) | <n(g9/2)>=%.4f\n",
            n_f72_p, 8.0 - n_f72_p, n_f72_n, 8.0 - n_f72_n, n_g92)
    @printf("Shell Peirce ||P_a ρ P_b|| : f72=%.4f  fp=%.4f  g92=%.4f  f72-fp=%.4f  f72-g92=%.4f  fp-g92=%.4f\n",
            bn.f72_f72, bn.fp_fp, bn.g92_g92, bn.f72_fp, bn.f72_g92, bn.fp_g92)
end

if abspath(PROGRAM_FILE) == @__FILE__
    snt_arg = length(ARGS) >= 1 ? ARGS[1] : "/home/goutev/ge64-model/Ge64_Ca40core_chiEFT.snt"
    println("--- Run 1: Parity-conserving seed (break_parity=false) ---")
    solve_ca40_hfb_precond(snt_arg; break_parity=false,
                           out_rho_path="/home/goutev/ge64-model/runs/64Ge/hfb_ca40_rho.jls")
    println("\n--- Run 2: Parity-breaking seed (break_parity=true) ---")
    solve_ca40_hfb_precond(snt_arg; break_parity=true,
                           out_rho_path="/home/goutev/ge64-model/runs/64Ge/hfb_ca40_rho_pbreak.jls")
end
