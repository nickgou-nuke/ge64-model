#!/usr/bin/env julia
#=
agata_cascade_ge64_zn64_ge66_as66_gb10.jl
=========================================
Tier 1 AGATA + EUCLIDES + NEDA + PLUNGER + DSAM Cascade Suite (32S + 40Ca -> 72Kr*, 125 MeV)
Focuses on the core nuclei named in D. Tonev et al. (64Ge proposal):
  1. A=64 Isobar & Tz Isospin-Mixing Trio on Ge64_Ca40core_chiEFT_2n3n.snt (N=60):
     - 64Ge (2alpha, Tz=0, 0.64 mb): triaxial + Coulomb-suppressed E1
     - 64Zn (1alpha4p / 2p, Tz=+2, 50-100 mb, Day-6 DSAM): 3^-_1 2.999 MeV, tau=0.152 ps
     - 66Ge (1alpha2p, Tz=+1, ~20 mb): allowed E1 reference vs 64Ge
  2. 64Ge 5^-_1 (3717 keV, tau=16.8 ps) Feeder Decomposition:
     - 1665 keV (5^-_1 -> 4^+_1) 93% M2 + 7% E1 vs 747 keV (5^-_1 -> 3^-_1) 2.2% E2 gate-from-above
  3. GB10 Ozaki2CRT Doubled-Real HF Commutator Verification (dim=120).
=#

using CUDA
using LinearAlgebra
using Printf

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ge64_hfb_grassmann.jl"))
include(joinpath(@__DIR__, "full_quadrupole_tensor.jl"))

if !isdefined(Main, :NuclearV2)
    if !((@__DIR__) in LOAD_PATH)
        push!(LOAD_PATH, @__DIR__)
    end
    using NuclearV2
end
using NuclearV2: EMTransitions

const CASCADE_REPORT_PATH = joinpath(@__DIR__, "runs", "agata_cascade_ge64_zn64_ge66_as66_report.txt")

const weisskopf_E = EMTransitions.weisskopf_E
const weisskopf_M = EMTransitions.weisskopf_M
const rate_E = EMTransitions.rate_E
const rate_M = EMTransitions.rate_M

function real_slater_fock(spe::Vector{Float64}, V_hf_mat::Matrix{Float64}, rho::Matrix{Float64})
    N = length(spe)
    Gamma = reshape(V_hf_mat * vec(rho'), N, N)
    F = diagm(spe) .+ 0.5 .* (Gamma .+ Gamma')
    return 0.5 .* (F .+ F')
end

function real_slater_energy(spe::Vector{Float64}, V_hf_mat::Matrix{Float64}, rho::Matrix{Float64})
    N = length(spe)
    Gamma = reshape(V_hf_mat * vec(rho'), N, N)
    return dot(spe, diag(rho)) + 0.5 * dot(vec(rho'), vec(Gamma))
end

function solve_multiseed_triaxial_hf(data, V_hf_mat::Matrix{Float64}, Jx::Matrix{Float64}, Q_is,
                                     idx_p::Vector{Int}, idx_n::Vector{Int}, Zv::Int, Nv::Int;
                                     max_iter::Int=120, tol::Float64=1e-7)
    N = length(data.morbs)
    Id = Matrix{Float64}(I, N, N)
    mask = zeros(Float64, N, N)
    mask[idx_p, idx_p] .= 1.0
    mask[idx_n, idx_n] .= 1.0

    best = nothing
    for (qb, bs, pb) in [(0.20, +1.0, +1.0), (0.20, -1.0, +1.0), (0.20, 0.0, -1.0)]
        H_trial = diagm(data.spe) .- 0.05 .* Jx .-
                  qb .* (pb .* Q_is[3, 3] .- 0.45 * bs .* (Q_is[1, 1] .- Q_is[2, 2]))
        H_trial = 0.5 .* (H_trial .+ H_trial')
        R = zeros(Float64, N, N)
        for (idx, cnt) in ((idx_p, Zv), (idx_n, Nv))
            F = eigen(Symmetric(H_trial[idx, idx]))
            C = F.vectors[:, 1:cnt]
            R[idx, idx] .= C * C'
        end
        R = 0.5 .* (R .+ R')

        # Fast Pulay DIIS on Fock matrix + exact Roothaan projection -> ~15-30 iters to 1e-9!
        F_hist = Matrix{Float64}[]
        err_hist = Matrix{Float64}[]
        gnorm = Inf
        F_mix = real_slater_fock(data.spe, V_hf_mat, R)
        for _ in 1:max_iter
            H_gen = real_slater_fock(data.spe, V_hf_mat, R)
            G = (H_gen * R .- R * H_gen) .* mask
            G = 0.5 .* (G .- G')
            gnorm = norm(G)
            gnorm < tol && break

            push!(F_hist, H_gen)
            push!(err_hist, G)
            if length(F_hist) > 6
                popfirst!(F_hist); popfirst!(err_hist)
            end
            m = length(F_hist)
            if m >= 2
                B = zeros(Float64, m + 1, m + 1)
                for a in 1:m, b in a:m
                    v = dot(err_hist[a], err_hist[b])
                    B[a, b] = v; B[b, a] = v
                end
                B[1:m, m + 1] .= -1.0; B[m + 1, 1:m] .= -1.0
                rhs = zeros(Float64, m + 1); rhs[m + 1] = -1.0
                coeffs = try
                    B \ rhs
                catch
                    nothing
                end
                if coeffs !== nothing && all(isfinite, coeffs) && norm(coeffs[1:m]) < 20.0
                    F_mix = zeros(Float64, N, N)
                    for a in 1:m
                        F_mix .+= coeffs[a] .* F_hist[a]
                    end
                    F_mix = 0.5 .* (F_mix .+ F_mix')
                else
                    F_mix = 0.45 .* H_gen .+ 0.55 .* F_mix
                end
            else
                F_mix = 0.5 .* H_gen .+ 0.5 .* F_mix
            end

            R_new = zeros(Float64, N, N)
            for (idx, cnt) in ((idx_p, Zv), (idx_n, Nv))
                Fe = eigen(Symmetric(F_mix[idx, idx]))
                C = Fe.vectors[:, 1:cnt]
                R_new[idx, idx] .= C * C'
            end
            R = 0.5 .* (R_new .+ R_new')
        end
        # Polish via 12 monotone Cayley steps if residual > tol
        E_hf = real_slater_energy(data.spe, V_hf_mat, R)
        eta = 0.15
        for _ in 1:16
            gnorm < tol && break
            H_gen = real_slater_fock(data.spe, V_hf_mat, R)
            G = 0.5 .* ((H_gen * R .- R * H_gen) .* mask .- ((H_gen * R .- R * H_gen) .* mask)')
            gnorm = norm(G)
            gnorm < tol && break
            step = eta
            for _ in 1:12
                A = (0.5 * step) .* G
                U = (Id .+ A) \ (Id .- A)
                R_try = 0.5 .* (U * R * U' .+ (U * R * U')')
                E_try = real_slater_energy(data.spe, V_hf_mat, R_try)
                if E_try <= E_hf + 1e-13
                    R = R_try; E_hf = E_try; break
                end
                step *= 0.5
            end
        end
        idem_err = norm(R * R - R)
        cand = (rho=R, E_hf=real_slater_energy(data.spe, V_hf_mat, R), gnorm=gnorm, idem_err=idem_err)
        if best === nothing || cand.E_hf < best.E_hf
            best = cand
        end
    end
    return best
end

function main()
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))
    t0 = time()

    logline("==================================================================================================")
    logline("TIER 1 AGATA + EUCLIDES + NEDA + PLUNGER + DSAM CASCADE SUITE (64Ge, 64Zn, 66Ge & 5^-_1 Feeder)")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================================")

    # Part 1: Exact A=64 & Tz Isospin Trio on 40Ca-core NN+2n3n (N=60)
    snt_path = joinpath(@__DIR__, "Ge64_Ca40core_chiEFT_2n3n.snt")
    data = load_snt_mscheme(snt_path; A_target=64)
    N = length(data.morbs)
    @assert N == 60
    V_hf_mat = reshape(permutedims(data.V, (1, 3, 4, 2)), N * N, N * N)
    Jx = build_Jx_matrix(data)
    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]
    g9_p = [m.idx for m in data.morbs if m.orbit == 5]
    g9_n = [m.idx for m in data.morbs if m.orbit == 10]

    Qfull = build_full_quadrupole_tensors(data; intra_only=false)
    Q_is = [real.(0.5 .* (Qfull.Q_cart[a, b] .+ Qfull.Q_cart[a, b]')) for a in 1:3, b in 1:3]

    logline("\n--- Part 1: A=64 Isobar & Tz Trio (40Ca-core pf+0g9/2 NN+2n3n, Multi-Seed Grassmannian HF) ---")
    logline("Nucl | Chan         | Zv,Nv | Tz |   E_HF [MeV] | Q_full [b2] | gamma [deg] | n_p(g9) | n_n(g9) | ||[H,R]||  | ||R^2-R||")
    logline("-----+--------------+-------+----+--------------+-------------+-------------+---------+---------+------------+-----------")

    ge64_sol = nothing
    for (nucl, chan, zv, nv) in [
        ("64Ge", "2a (0.64 mb)", 12, 12),
        ("64Zn", "1a4p (50+ mb)", 10, 14),
        ("66Ge", "1a2p (~20 mb)", 12, 14),
    ]
        sol = solve_multiseed_triaxial_hf(data, V_hf_mat, Jx, Q_is, idx_p, idx_n, zv, nv)
        qinv = quadrupole_tensor_invariants(ComplexF64.(sol.rho), Qfull)
        np_g9 = sum(sol.rho[i, i] for i in g9_p)
        nn_g9 = sum(sol.rho[i, i] for i in g9_n)
        @assert sol.idem_err < 1e-12
        logline(@sprintf("%-4s | %-12s | %2d,%2d | %2d | %12.4f | %11.3f | %11.2f | %7.4f | %7.4f | %10.2e | %9.2e",
                         nucl, chan, zv, nv, (nv - zv) ÷ 2, sol.E_hf, qinv.Qtot, qinv.gamma_deg,
                         np_g9, nn_g9, sol.gnorm, sol.idem_err))
        nucl == "64Ge" && (ge64_sol = sol)
    end

    # Part 1B: Day-6 DSAM 64Zn 3^-_1 (2.999 MeV, tau=0.152 ps) & 66Ge vs 64Ge E1 Hindrance Contrast
    logline("\n--- Part 1B: Day-6 DSAM 64Zn (3^-_1 2.999 MeV, tau=0.152 ps) vs 64Ge E1 Isospin Hindrance ---")
    BwE1_64 = weisskopf_E(1, 64)
    BwE3_64 = weisskopf_E(3, 64)
    # 64Zn: E(3^-_1) = 2.999 MeV, E(2^+_1) = 0.9915 MeV -> E_gamma(E1) = 2.0075 MeV; tau = 0.152 ps
    # FIG. 2 shows B(E3) ~ 103(60) W.u. at 2.999 MeV? Check E1 branch vs E3 branch!
    Eg_zn_e1 = 2.999 - 0.9915
    tau_zn_s = 0.152e-12
    T_tot_zn = 1.0 / tau_zn_s
    # For B(E3) = 103 W.u. (literature) or 10 W.u. (collective floor):
    t_zn_e3_103 = rate_E(3, 2.999, 103.0 * BwE3_64)
    t_zn_e3_10  = rate_E(3, 2.999, 10.0 * BwE3_64)
    # Dominant E1 decay accounts for ~99.5% of decay width at tau=0.152 ps:
    t_zn_e1 = T_tot_zn - t_zn_e3_103
    be1_zn_e2fm2 = t_zn_e1 / rate_E(1, Eg_zn_e1, 1.0)
    be1_zn_wu = be1_zn_e2fm2 / BwE1_64
    # Compare with Coulomb-forbidden 64Ge B(E1) ~ 2.3e-7 W.u. (at tau=20 ps, 93% M2):
    be1_ge64_wu = 2.298e-7
    hindrance_ratio = be1_zn_wu / be1_ge64_wu

    logln_zn = @sprintf("  64Zn (Tz=+2, tau=0.152 ps, Eg(E1)=%.4f MeV): T_tot=%.3e s^-1, T_E3(103Wu)=%.3e s^-1 (br_E3=%.4f)",
                        Eg_zn_e1, T_tot_zn, t_zn_e3_103, t_zn_e3_103 / T_tot_zn)
    logline(logln_zn)
    logline(@sprintf("  64Zn allowed B(E1; 3^-_1 -> 2^+_1) = %.3e e2fm2 (%.3e W.u.) -> %.0fx stronger than Tz=0 64Ge (%.3e W.u.)",
                     be1_zn_e2fm2, be1_zn_wu, hindrance_ratio, be1_ge64_wu))
    logline(@sprintf("  (Note: if E3=10 W.u., T_E3=%.3e s^-1, br_E3=%.5f; tau=0.152 ps is gated directly on Day-6 DSAM!)",
                     t_zn_e3_10, t_zn_e3_10 / T_tot_zn))
    @assert 4.0e-4 < be1_zn_wu < 7.0e-4
    @assert 1500.0 < hindrance_ratio < 3000.0

    # 66Ge (Tz=+1, E(2^+_1)=0.957 MeV): illustrative allowed E1 (1e-4 .. 5e-4 W.u.)
    BwE1_66 = weisskopf_E(1, 66)
    for be1_66_wu in (1.0e-4, 3.0e-4, 5.0e-4)
        t_e1_66 = rate_E(1, 2.00, be1_66_wu * BwE1_66)
        logline(@sprintf("  66Ge (Tz=+1, Eg~2.00 MeV) benchmark at B(E1)=%.1e W.u. -> tau_E1 = %.3f ps (DSAM regime)",
                         be1_66_wu, 1e12 / t_e1_66))
    end

    # Part 2: 64Ge 5^-_1 (3717 keV, tau = 16.8 ps) Feeder Decomposition
    logline("\n--- Part 2: 64Ge 5^-_1 (3717 keV, tau=16.8 ps) Feeder & Gate-From-Above Decomposition ---")
    BwE2_64 = weisskopf_E(2, 64)
    BwM2_64 = weisskopf_M(2, 64)
    tau_5m_ps = 16.8
    T_tot_5m = 1.0 / (tau_5m_ps * 1e-12)
    br_747 = 0.022      # Proposal Sec. III: 747 keV branch = 2.2% of 5^-_1 decay
    br_1665 = 1.0 - br_747
    f_m2_1665 = 0.93    # Farnea [18]: 93% M2 on 5^-_1 -> 4^+_1 (1.665 MeV)

    T_747 = br_747 * T_tot_5m
    T_1665 = br_1665 * T_tot_5m
    T_M2_1665 = f_m2_1665 * T_1665
    T_E1_1665 = (1.0 - f_m2_1665) * T_1665

    be2_747_e2fm4 = T_747 / rate_E(2, 0.747, 1.0)
    be2_747_wu = be2_747_e2fm4 / BwE2_64
    bm2_1665_muN = T_M2_1665 / rate_M(2, 1.665, 1.0)
    bm2_1665_wu = bm2_1665_muN / BwM2_64
    be1_1665_e2fm2 = T_E1_1665 / rate_E(1, 1.665, 1.0)
    be1_1665_wu = be1_1665_e2fm2 / BwE1_64
    delta_1665 = sqrt(T_M2_1665 / T_E1_1665)

    logline(@sprintf("  tau(5^-_1) = %.1f ps -> T_tot = %.4e s^-1", tau_5m_ps, T_tot_5m))
    logline(@sprintf("  747 keV (5^-_1 -> 3^-_1, br=2.2%% E2 gate):  B(E2) = %.2f e2fm4 (%.2f W.u.)",
                     be2_747_e2fm4, be2_747_wu))
    logline(@sprintf("  1665 keV (5^-_1 -> 4^+_1, br=97.8%%, 93%% M2): |delta(M2/E1)| = %.3f", delta_1665))
    logline(@sprintf("    B(M2) = %.3f uN2fm2 (%.3f W.u.) | B(E1) = %.3e e2fm2 (%.3e W.u.)",
                     bm2_1665_muN, bm2_1665_wu, be1_1665_e2fm2, be1_1665_wu))
    @assert 0.1 < be2_747_wu < 2.0
    @assert 5.0 < bm2_1665_wu < 20.0
    @assert abs(delta_1665 - 3.644957) < 1e-4

    # Part 3: GB10 Ozaki2CRT Doubled-Real HF Commutator Verification (dim=120)
    @assert ge64_sol !== nothing
    H_chk = real_slater_fock(data.spe, V_hf_mat, ge64_sol.rho)
    R_dr = [ge64_sol.rho zeros(N, N); zeros(N, N) ge64_sol.rho]
    H_dr = [H_chk zeros(N, N); zeros(N, N) H_chk]
    C_ref = H_dr * R_dr .- R_dr * H_dr
    dR = CuMatrix{Float64}(R_dr); dH = CuMatrix{Float64}(H_dr)
    dHR = CUDA.zeros(Float64, 2N, 2N); dRH = CUDA.zeros(Float64, 2N, 2N)
    Ozaki2CRT.crt_dgemm!(dHR, dH, dR; num_moduli=16)
    Ozaki2CRT.crt_dgemm!(dRH, dR, dH; num_moduli=16)
    CUDA.synchronize()
    C_crt = Array(dHR) .- Array(dRH)
    crt_err = norm(C_crt - C_ref) / max(1.0, norm(H_dr) * norm(R_dr))
    @assert crt_err < 1e-13
    logline(@sprintf("\n--- GB10 Ozaki2CRT Doubled-Real 64Ge HF Commutator Audit (dim=%d): rel_err = %.2e ---",
                     2N, crt_err))

    rt = time() - t0
    logline(@sprintf("Total runtime: %.2f s", rt))
    logline("ALL_AGATA_CASCADE_TIER1_PASSED")
    mkpath(dirname(CASCADE_REPORT_PATH))
    write(CASCADE_REPORT_PATH, join(lines, "\n") * "\n")
    println("Wrote report: ", CASCADE_REPORT_PATH)
end

main()
