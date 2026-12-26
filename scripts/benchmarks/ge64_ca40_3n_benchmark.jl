#!/usr/bin/env julia
"""
Track 3 Physics Frontier Benchmark:
Preconditioned SO(120)/U(60) Grassmannian HFB + Continuous-Phase Z_16 x Z_16 Peirce PNP
+ Shell Peirce Decomposition + Full-HO Quadrupole Tensor for 64Ge on a 40Ca core:
NN-only (Ge64_Ca40core_chiEFT.snt) vs. NN+2n3n (Ge64_Ca40core_chiEFT_2n3n.snt).

Tests:
  1. Parity-conserving default BCS seed (break_parity=false)
  2. Parity-breaking fp <-> 0g9/2 seed (break_parity=true)
  3. Strong-pairing broadened BCS seed (seed_mode=:strong_pairing) to probe whether
     chiral 2n3n lifts or shifts the NN-only static pairing collapse (||Delta||_F = 0).

Saves the converged NN+2n3n (break_parity=false) 60x60 density matrix to
runs/64Ge/hfb_ca40_3n_rho.jls and writes the full side-by-side comparison table to
runs/64Ge/ge64_ca40_3n_benchmark.txt.
"""

using Dates
using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "ge64_hfb_grassmann.jl"))
include(joinpath(@__DIR__, "peirce_projectors.jl"))
include(joinpath(@__DIR__, "full_quadrupole_tensor.jl"))

const SNT_NN   = "/home/goutev/ge64-model/Ge64_Ca40core_chiEFT.snt"
const SNT_2N3N = "/home/goutev/ge64-model/Ge64_Ca40core_chiEFT_2n3n.snt"
const REF_NN_RHO_JLS = "/home/goutev/ge64-model/runs/64Ge/hfb_ca40_rho.jls"
const OUT_3N_RHO_JLS = "/home/goutev/ge64-model/runs/64Ge/hfb_ca40_3n_rho.jls"
const OUT_BENCH_TXT  = "/home/goutev/ge64-model/runs/64Ge/ge64_ca40_3n_benchmark.txt"

function solve_ca40_hfb_benchmark(snt_path::String, label::String;
                                  A_target::Int=64,
                                  Np_target::Float64=12.0,
                                  Nn_target::Float64=12.0,
                                  max_iter::Int=4000,
                                  tol::Float64=1e-7,
                                  omega::Float64=0.0,
                                  break_parity::Bool=false,
                                  seed_mode::Symbol=:default,
                                  out_rho_path::Union{Nothing, String}=nothing)
    data = load_snt_mscheme(snt_path; A_target=A_target)
    @assert data.max_j_err < 1e-12 "J-scheme round-trip error too large for $snt_path: $(data.max_j_err)"
    N = length(data.morbs)
    @assert N == 60 "Expected N=60 m-scheme orbitals for 40Ca-core 64Ge, got $N"

    spe = data.spe
    V = data.V
    Jx = build_Jx_matrix(data)
    PS = build_nuclear_peirce_system(data, Jx)
    Qpack = build_full_quadrupole_tensors(data; intra_only=false)

    V_hf_mat = reshape(permutedims(V, (1, 3, 4, 2)), N * N, N * N)
    V_pair_mat = reshape(V, N * N, N * N)

    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]
    f72_idx = [m.idx for m in data.morbs if data.orbits[m.orbit].l == 3 && m.j2 == 7]
    fp_idx  = [m.idx for m in data.morbs if !(data.orbits[m.orbit].l == 4 && m.j2 == 9)]
    g92_idx = [m.idx for m in data.morbs if data.orbits[m.orbit].l == 4 && m.j2 == 9]

    rho0 = zeros(Float64, N, N)
    kappa0 = zeros(Float64, N, N)
    v2 = zeros(Float64, N ÷ 2)
    for k in 1:(N ÷ 2)
        m_rep = data.morbs[2k - 1]
        orb = data.orbits[m_rep.orbit]
        if seed_mode == :strong_pairing
            # Broadened BCS occupancy near Fermi surface to avoid trivial HF local trap
            if orb.l == 3 && orb.j2 == 7        # 0f7/2
                v2[k] = 0.72
            elseif orb.l == 1 && orb.j2 == 3    # 1p3/2
                v2[k] = 0.50
            elseif orb.l == 3 && orb.j2 == 5    # 0f5/2
                v2[k] = 0.45
            elseif orb.l == 1 && orb.j2 == 1    # 1p1/2
                v2[k] = 0.35
            else                                # 0g9/2
                v2[k] = 0.18
            end
        else
            if orb.l == 3 && orb.j2 == 7
                v2[k] = 0.90
            elseif orb.l == 1 && orb.j2 == 3
                v2[k] = 0.55
            elseif orb.l == 3 && orb.j2 == 5
                v2[k] = 0.30
            elseif orb.l == 1 && orb.j2 == 1
                v2[k] = 0.20
            else
                v2[k] = 0.06
            end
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
    if seed_mode == :strong_pairing
        for p in idx_p, n_i in idx_n
            if data.morbs[p].m2 == -data.morbs[n_i].m2 && data.morbs[p].j2 == data.morbs[n_i].j2
                kv = 0.05 * sign(data.morbs[p].m2)
                K_seed[p, n_i] = kv
                K_seed[n_i, p] = -kv
            end
        end
    end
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
    R0_init = U0 * pack_R(rho0, kappa0) * U0'
    R = 0.5 .* (R0_init .+ R0_init')
    SigX = [zeros(N, N) Matrix{Float64}(I, N, N); Matrix{Float64}(I, N, N) zeros(N, N)]

    pen = 20.0
    st0 = eval_hfb(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                   Np_target=Np_target, Nn_target=Nn_target,
                   pen=0.0, mu_p=0.0, mu_n=0.0, omega=omega, Jx=Jx)
    h_p_sorted = sort(diag(st0.H_gen[1:N, 1:N])[idx_p])
    h_n_sorted = sort(diag(st0.H_gen[1:N, 1:N])[idx_n])
    ip_f = Int(round(Np_target))
    in_f = Int(round(Nn_target))
    mu_p = 0.5 * (h_p_sorted[ip_f] + h_p_sorted[min(ip_f + 1, length(h_p_sorted))])
    mu_n = 0.5 * (h_n_sorted[in_f] + h_n_sorted[min(in_f + 1, length(h_n_sorted))])
    eta = 0.08
    st = eval_hfb(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                  Np_target=Np_target, Nn_target=Nn_target,
                  pen=pen, mu_p=mu_p, mu_n=mu_n, omega=omega, Jx=Jx)

    gnorm = Inf
    iters_done = 0
    prev_R = copy(R)
    prev_D = zeros(Float64, 2N, 2N)
    mu_updated = true
    t_start = time()
    for it in 1:max_iter
        iters_done = it
        G = st.H_gen * R .- R * st.H_gen
        G = 0.5 .* (G .- G')
        G = 0.5 .* (G .+ SigX * G * SigX)
        gnorm = norm(G)
        if gnorm < tol && abs(st.Np - Np_target) < 1e-6 && abs(st.Nn - Nn_target) < 1e-6
            break
        end

        D_R = R * G .- G * R
        D_R = 0.5 .* (D_R .+ D_R')
        step = eta
        if !mu_updated
            dR = R .- prev_R
            dGrad = prev_D .- D_R # since descent direction is +D_R, gradient is -D_R
            denom = dot(dR, dGrad)
            if denom > 1e-20
                bb_step = dot(dR, dR) / denom
                if isfinite(bb_step) && bb_step > 1e-4
                    step = clamp(bb_step, 1e-4, 0.35)
                end
            end
        end

        prev_R .= R
        prev_D .= D_R
        mu_updated = false

        accepted = false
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
            eta = eta < 1e-7 ? 0.02 : eta * 0.25
        end

        if it % 15 == 0 && (abs(st.Np - Np_target) > 1e-9 || abs(st.Nn - Nn_target) > 1e-9)
            mu_p -= pen * (st.Np - Np_target)
            mu_n -= pen * (st.Nn - Nn_target)
            st = eval_hfb(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                          Np_target=Np_target, Nn_target=Nn_target,
                          pen=pen, mu_p=mu_p, mu_n=mu_n, omega=omega, Jx=Jx)
            mu_updated = true
        end
    end
    elapsed = time() - t_start

    idem_err = norm(R * R .- R)
    ph_err = norm(SigX * R * SigX .- (I2N .- R))
    @assert gnorm < 1e-6 "HFB did not converge for $label: ||[H_gen, R]||_F = $gnorm"
    @assert idem_err < 1e-11 "Idempotency failed for $label: ||R^2-R||_F = $idem_err"
    @assert ph_err < 1e-10 "Particle-hole symmetry failed for $label: $ph_err"
    @assert abs(st.Np - Np_target) < 1e-4 && abs(st.Nn - Nn_target) < 1e-4 "Particle number mismatch for $label"

    if out_rho_path !== nothing
        mkpath(dirname(out_rho_path))
        serialize(out_rho_path, Matrix{Float64}(st.rho))
    end

    bn = peirce_block_norms(st.rho, PS)
    pnp = peirce_pnp_energy(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                            Z_target=Int(round(Np_target)), N_target=Int(round(Nn_target)),
                            M_p=16, M_n=16)
    @assert abs(pnp.Np_proj - Np_target) < 1e-4 && abs(pnp.Nn_proj - Nn_target) < 1e-4 "Projected particle number mismatch"

    q_inv = quadrupole_tensor_invariants(st.rho, Qpack)
    n_f72_p = sum(st.rho[i, i] for i in f72_idx if data.morbs[i].tz < 0)
    n_f72_n = sum(st.rho[i, i] for i in f72_idx if data.morbs[i].tz > 0)
    h_p = 8.0 - n_f72_p
    h_n = 8.0 - n_f72_n
    n_g92 = isempty(g92_idx) ? 0.0 : sum(st.rho[i, i] for i in g92_idx)

    D_tot = norm(st.Delta)
    D_pp  = norm(st.Delta[idx_p, idx_p])
    D_nn  = norm(st.Delta[idx_n, idx_n])
    D_pn  = norm(st.Delta[idx_p, idx_n])

    return (
        label=label, snt=basename(snt_path),
        iters=iters_done, elapsed=elapsed, gnorm=gnorm, idem_err=idem_err, ph_err=ph_err,
        E_hfb=st.E_hfb, E_hf=st.E_hf, E_pair=st.E_pair,
        E_pnp=pnp.E_pnp, E_corr_pnp=pnp.E_corr_pnp,
        var_Np=pnp.var_Np, var_Nn=pnp.var_Nn,
        D_tot=D_tot, D_pp=D_pp, D_nn=D_nn, D_pn=D_pn,
        n_f72_p=n_f72_p, n_f72_n=n_f72_n, h_p=h_p, h_n=h_n, n_g92=n_g92,
        bn=bn, Q_full=q_inv.Qtot, gamma_full=q_inv.gamma_deg,
        mu_p=mu_p, mu_n=mu_n, rho=Matrix{Float64}(st.rho), data=data
    )
end

function format_report(results, spe_diffs, ref_rho_err)
    io = IOBuffer()
    println(io, "================================================================================================================================")
    println(io, "  TRACK 3 PHYSICS FRONTIER: 64Ge / 40Ca-Core SO(120)/U(60) HFB + Z_16xZ_16 PNP — NN-Only vs. Chiral NN+2n3n")
    println(io, "  Timestamp: ", Dates.now())
    println(io, "================================================================================================================================")
    println(io, "NN-only interaction : ", SNT_NN)
    println(io, "NN+2n3n interaction : ", SNT_2N3N)
    @printf(io, "Saved 3N density    : %s (60x60 Float64)\n", OUT_3N_RHO_JLS)
    @printf(io, "Baseline NN rho chk : ||rho_NN - hfb_ca40_rho.jls||_F = %.3e (read-only cross-check)\n", ref_rho_err)
    println(io, "")
    println(io, "--- Interaction Comparison: 40Ca-Core SPEs (MeV) & TBME Shifts (NN+2n3n minus NN-only) ---")
    @printf(io, "%-14s | %12s | %12s | %12s\n", "Orbit (p/n)", "SPE NN-only", "SPE NN+2n3n", "ΔSPE (3N)")
    println(io, "-"^60)
    for (name, s_nn, s_3n) in spe_diffs
        @printf(io, "%-14s | %12.6f | %12.6f | %+12.6f\n", name, s_nn, s_3n, s_3n - s_nn)
    end
    println(io, "")
    println(io, "--- Side-by-Side HFB + Z_16 x Z_16 PNP + Shell Peirce + Full-HO Quadrupole Table ---")
    @printf(io, "%-24s | %11s | %11s | %8s | %8s | %8s | %7s | %7s | %9s | %8s | %7s | %9s | %9s\n",
            "Run / Seed", "E_HFB", "E_PNP", "||Δ_pp||", "||Δ_nn||", "||Δ_pn||",
            "h_p(f7)", "h_n(f7)", "||P_f7ρP_fp||", "Q_full", "γ_full", "||[H,R]||", "||R²-R||")
    println(io, "-"^146)
    for r in results
        @printf(io, "%-24s | %11.5f | %11.5f | %8.5f | %8.5f | %8.5f | %7.4f | %7.4f | %13.5f | %8.4f | %6.2f° | %9.2e | %9.2e\n",
                r.label, r.E_hfb, r.E_pnp, r.D_pp, r.D_nn, r.D_pn,
                r.h_p, r.h_n, r.bn.f72_fp, r.Q_full, r.gamma_full, r.gnorm, r.idem_err)
    end
    println(io, "-"^146)
    println(io, "")
    println(io, "--- Detailed Diagnostics per Run ---")
    for r in results
        @printf(io, "[%s] (%s, %d iters, %.2f s)\n", r.label, r.snt, r.iters, r.elapsed)
        @printf(io, "  E_HFB = %.5f MeV (E_HF = %.5f, E_pair = %.5f) | E_PNP = %.5f MeV (ΔE_PNP = %+.5f MeV)\n",
                r.E_hfb, r.E_hf, r.E_pair, r.E_pnp, r.E_corr_pnp)
        @printf(io, "  Pairing ||Δ||_F = %.5f MeV (pp=%.5f, nn=%.5f, pn=%.5f) | VarNp=%.5f, VarNn=%.5f\n",
                r.D_tot, r.D_pp, r.D_nn, r.D_pn, r.var_Np, r.var_Nn)
        @printf(io, "  Core breaking: <n_p(f7/2)>=%.4f (h_p=%.4f) | <n_n(f7/2)>=%.4f (h_n=%.4f) | <n(g9/2)>=%.4f\n",
                r.n_f72_p, r.h_p, r.n_f72_n, r.h_n, r.n_g92)
        @printf(io, "  Shell Peirce ||P_a ρ P_b||_F: f72=%.4f  fp=%.4f  g92=%.4f  f72-fp=%.4f  f72-g92=%.4f  fp-g92=%.4f\n",
                r.bn.f72_f72, r.bn.fp_fp, r.bn.g92_g92, r.bn.f72_fp, r.bn.f72_g92, r.bn.fp_g92)
        @printf(io, "  Full-HO Quadrupole: Q_full=%.4f, γ_full=%.2f° | μ_p=%.4f, μ_n=%.4f | ||ΣRΣ-(I-R)||=%.2e\n\n",
                r.Q_full, r.gamma_full, r.mu_p, r.mu_n, r.ph_err)
    end

    r_nn = results[1]
    r_3n = results[3]
    @printf(io, "--- NN-Only vs. NN+2n3n Summary (Parity-Conserving Default Seed) ---\n")
    @printf(io, "  ΔE_HFB (2n3n - NN)            = %+.5f MeV\n", r_3n.E_hfb - r_nn.E_hfb)
    @printf(io, "  ΔE_PNP (2n3n - NN)            = %+.5f MeV\n", r_3n.E_pnp - r_nn.E_pnp)
    @printf(io, "  Δ||Δ||_F (2n3n - NN)          = %+.5f MeV (NN=%.5f, NN+2n3n=%.5f)\n",
            r_3n.D_tot - r_nn.D_tot, r_nn.D_tot, r_3n.D_tot)
    @printf(io, "  Δ(h_p + h_n) (2n3n - NN)      = %+.4f (NN=%.4f, NN+2n3n=%.4f)\n",
            (r_3n.h_p + r_3n.h_n) - (r_nn.h_p + r_nn.h_n), r_nn.h_p + r_nn.h_n, r_3n.h_p + r_3n.h_n)
    @printf(io, "  Δ||P_f72 ρ P_fp||_F           = %+.5f (NN=%.5f, NN+2n3n=%.5f)\n",
            r_3n.bn.f72_fp - r_nn.bn.f72_fp, r_nn.bn.f72_fp, r_3n.bn.f72_fp)
    @printf(io, "  ΔQ_full / Δγ_full             = %+.4f / %+.2f° (NN=%.4f @ %.2f°, NN+2n3n=%.4f @ %.2f°)\n",
            r_3n.Q_full - r_nn.Q_full, r_3n.gamma_full - r_nn.gamma_full,
            r_nn.Q_full, r_nn.gamma_full, r_3n.Q_full, r_3n.gamma_full)

    max_3n_pair = maximum(r.D_tot for r in results[3:end])
    println(io, "  Pairing-collapse status (3N)  : ",
            max_3n_pair > 1e-3 ? "LIFTED (max ||Δ||_F = $(round(max_3n_pair, digits=5)) MeV)" :
                                 "PERSISTS at ω=0 (max ||Δ||_F = $(round(max_3n_pair, digits=6)) MeV across default, pbreak, and strong-pairing BCS seeds)")
    return String(take!(io))
end

function main()
    @assert isfile(SNT_NN) "Missing NN-only interaction: $SNT_NN"
    @assert isfile(SNT_2N3N) "Missing NN+2n3n interaction: $SNT_2N3N"

    # Read SPE table directly for clean orbit-level comparison
    d_nn = load_snt_mscheme(SNT_NN; A_target=64)
    d_3n = load_snt_mscheme(SNT_2N3N; A_target=64)
    @assert d_nn.max_j_err < 1e-12 && d_3n.max_j_err < 1e-12
    orb_names = ["p 0f7/2", "p 1p3/2", "p 0f5/2", "p 1p1/2", "p 0g9/2",
                 "n 0f7/2", "n 1p3/2", "n 0f5/2", "n 1p1/2", "n 0g9/2"]
    spe_diffs = Tuple{String, Float64, Float64}[]
    for o in 1:10
        m_nn = d_nn.orb_to_morbs[o][1]
        m_3n = d_3n.orb_to_morbs[o][1]
        push!(spe_diffs, (orb_names[o], d_nn.spe[m_nn], d_3n.spe[m_3n]))
    end

    results = [
        solve_ca40_hfb_benchmark(SNT_NN,   "NN pcons (default)";       break_parity=false, seed_mode=:default,        out_rho_path=nothing),
        solve_ca40_hfb_benchmark(SNT_NN,   "NN strong-pair seed";      break_parity=false, seed_mode=:strong_pairing, out_rho_path=nothing),
        solve_ca40_hfb_benchmark(SNT_2N3N, "NN+2n3n pcons (default)";  break_parity=false, seed_mode=:default,        out_rho_path=OUT_3N_RHO_JLS),
        solve_ca40_hfb_benchmark(SNT_2N3N, "NN+2n3n pbreak";           break_parity=true,  seed_mode=:default,        out_rho_path=nothing),
        solve_ca40_hfb_benchmark(SNT_2N3N, "NN+2n3n strong-pair seed"; break_parity=false, seed_mode=:strong_pairing, out_rho_path=nothing),
    ]

    ref_rho_err = isfile(REF_NN_RHO_JLS) ? norm(results[1].rho .- Matrix{Float64}(deserialize(REF_NN_RHO_JLS))) : NaN
    report = format_report(results, spe_diffs, ref_rho_err)
    mkpath(dirname(OUT_BENCH_TXT))
    write(OUT_BENCH_TXT, report)
    println(report)
    println("Wrote benchmark table to ", OUT_BENCH_TXT)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
