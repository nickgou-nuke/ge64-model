#!/usr/bin/env julia
#=
kr72_cascade_testbed_gb10.jl
============================
32S + 40Ca -> 72Kr* (125 MeV) Evaporation-Residue Cascade Testbed (40Ca-core NN+2n3n, N=60)

Validates the unified AGATA+EUCLIDES+NEDA experimental cascade across two batches:
  Batch 1 (7 Even-Even Evaporation Residues):
    60Zn (3alpha, Tz=0), 62Zn (2alpha2p, Tz=+1, ~130 mb),
    64Ge (2alpha, Tz=0, 0.6-0.7 mb), 66Ge (alpha2p, Tz=+1, ~20 mb),
    68Ge (4p, Tz=+2), 68Se (alpha, Tz=0), 72Kr (compound, Tz=0).
    Extracts triaxial global minima (multi-seed Grassmannian Slater/HF),
    (Q_full, gamma_full), <n(0g9/2)>, and Tz=0 vs Tz>0 E1 isospin-hindrance signature.

  Batch 2 (6 Odd-A 1qp & Odd-Odd 2qp Blocked 0g9/2 Intruder Probes):
    63Ga (2alpha1p, ~20 mb): pf vs pi 0g9/2 (9/2+)
    65Ga (1alpha3p, ~150 mb strongest channel): pf vs pi 0g9/2 (9/2+)
    65Ge (1alpha2pn): pf vs nu 0g9/2 (9/2+) mirror probe
    66As (alphapn, N=Z): cranked (pi 0g9/2 x nu 0g9/2)_{I=9+, T=0} axis-flip test (w=0..0.6 MeV)
    62Ga (2alphapn, N=Z) & 64Ga (pn backup): pf vs aligned g9/2 pair

  Hardware Verification:
    GB10 Ozaki2CRT INT8 commutator fidelity on doubled-real 2N=120 blocks.
=#

using CUDA
using LinearAlgebra
using Printf

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ge64_hfb_grassmann.jl"))
include(joinpath(@__DIR__, "full_quadrupole_tensor.jl"))

const REPORT_PATH = joinpath(@__DIR__, "runs", "kr72_cascade_testbed_report.txt")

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

# Lund cranked triaxial observables around cranking axis x (axis 1)
function cranked_lund_observables(rho::Matrix{Float64}, Q_p, Q_n, A_mass::Int)
    T_is = zeros(Float64, 3, 3)
    T_el = zeros(Float64, 3, 3)
    rho_c = ComplexF64.(rho)
    for a in 1:3, b in 1:3
        qp = real(tr(Q_p[a, b] * rho_c))
        qn = real(tr(Q_n[a, b] * rho_c))
        T_is[a, b] = qp + qn
        T_el[a, b] = 1.5 * qp + 0.5 * qn
    end
    T_is = 0.5 .* (T_is .+ T_is')
    T_el = 0.5 .* (T_el .+ T_el')

    F = eigen(Symmetric(T_is))
    ix = argmax(abs.(F.vectors[1, :]))
    Qx = F.values[ix]
    perp_vals = sort([F.values[k] for k in 1:3 if k != ix])
    Qy, Qz = perp_vals[1], perp_vals[2]

    Qtot_is = sqrt(max(0.0, (2.0 / 3.0) * sum(F.values .^ 2)))
    gamma_lund = Qtot_is > 1e-8 ? rad2deg(atan((Qy - Qx) / sqrt(3.0), Qz)) : 0.0

    b2_fm2 = (197.3269804^2) / (938.9187 * 41.0 * Float64(A_mass)^(-1.0 / 3.0))
    R0 = 1.2 * Float64(A_mass)^(1.0 / 3.0)
    Z_tot = A_mass ÷ 2
    beta2 = sqrt(5.0 * pi) / (3.0 * Float64(Z_tot) * R0^2) * (Qtot_is * 0.5 * b2_fm2)
    return (Qx=Qx, Qy=Qy, Qz=Qz, Qtot=Qtot_is, beta2=beta2, gamma_lund=gamma_lund)
end

function make_triaxial_seed(data, Jx::Matrix{Float64}, Q_is,
                            idx_p::Vector{Int}, idx_n::Vector{Int},
                            Zp::Int, Nn::Int, Q_blk::Matrix{Float64};
                            q_bias::Float64=0.18, bias_sign::Float64=1.0,
                            prolate_bias::Float64=1.0)
    N = length(data.morbs)
    H_trial = diagm(data.spe) .- 0.08 .* Jx .-
              q_bias .* (prolate_bias .* Q_is[3, 3] .- 0.45 * bias_sign .* (Q_is[1, 1] .- Q_is[2, 2]))
    H_trial = 0.5 .* (H_trial .+ H_trial')

    function pick_species(idx::Vector{Int}, count::Int)
        count == 0 && return zeros(Float64, N, N)
        P_s = zeros(Float64, N, N)
        for i in idx
            P_s[i, i] = 1.0
        end
        P_free = Q_blk * P_s * Q_blk
        F_sub = eigen(Symmetric(0.5 .* (P_free .+ P_free')))
        keep = findall(>(0.5), F_sub.values)
        B = F_sub.vectors[:, keep]
        Hb = 0.5 .* (B' * H_trial * B .+ (B' * H_trial * B)')
        F_h = eigen(Symmetric(Hb))
        C = B * F_h.vectors[:, 1:count]
        return C * C'
    end

    rho_core = pick_species(idx_p, Zp) .+ pick_species(idx_n, Nn)
    return 0.5 .* (rho_core .+ rho_core')
end

function solve_cranked_grassmann_hf(spe::Vector{Float64}, V_hf_mat::Matrix{Float64},
                                   Jx::Matrix{Float64}, idx_p::Vector{Int}, idx_n::Vector{Int},
                                   rho_core_init::Matrix{Float64}, rho_blk::Matrix{Float64};
                                   omega::Float64=0.0, max_iter::Int=120, tol::Float64=1e-7)
    N = length(spe)
    Id = Matrix{Float64}(I, N, N)
    Q_blk = Id .- rho_blk
    mask = zeros(Float64, N, N)
    mask[idx_p, idx_p] .= 1.0
    mask[idx_n, idx_n] .= 1.0

    R_core = 0.5 .* (Q_blk * rho_core_init * Q_blk .+ (Q_blk * rho_core_init * Q_blk)')
    rho_tot = R_core .+ rho_blk
    Zp = round(Int, sum(R_core[i, i] for i in idx_p))
    Nn = round(Int, sum(R_core[i, i] for i in idx_n))

    # Build active (Q_blk-projected) proton and neutron orthonormal bases once per solve
    function active_basis(idx::Vector{Int})
        P_s = zeros(Float64, N, N)
        for i in idx; P_s[i, i] = 1.0; end
        P_free = 0.5 .* (Q_blk * P_s * Q_blk .+ (Q_blk * P_s * Q_blk)')
        F_sub = eigen(Symmetric(P_free))
        return F_sub.vectors[:, findall(>(0.5), F_sub.values)]
    end
    Bp = active_basis(idx_p)
    Bn = active_basis(idx_n)

    # Pulay DIIS inside active (Q_blk) Roothaan subspace -> ~15-30 iterations
    F_hist = Matrix{Float64}[]
    err_hist = Matrix{Float64}[]
    F_mix = real_slater_fock(spe, V_hf_mat, rho_tot) .- omega .* Jx
    gnorm = Inf
    for _ in 1:max_iter
        H_gen = real_slater_fock(spe, V_hf_mat, rho_tot) .- omega .* Jx
        H_eff = 0.5 .* ((Q_blk * H_gen * Q_blk) .+ (Q_blk * H_gen * Q_blk)')
        G = (H_eff * R_core .- R_core * H_eff) .* mask
        G = 0.5 .* (G .- G')
        gnorm = norm(G)
        gnorm < tol && break

        push!(F_hist, H_eff)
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
            coeffs = try B \ rhs catch; nothing end
            if coeffs !== nothing && all(isfinite, coeffs) && norm(coeffs[1:m]) < 20.0
                F_mix = zeros(Float64, N, N)
                for a in 1:m; F_mix .+= coeffs[a] .* F_hist[a]; end
                F_mix = 0.5 .* (F_mix .+ F_mix')
            else
                F_mix = 0.45 .* H_eff .+ 0.55 .* F_mix
            end
        else
            F_mix = 0.5 .* H_eff .+ 0.5 .* F_mix
        end

        Rc_new = zeros(Float64, N, N)
        for (Bs, cnt) in ((Bp, Zp), (Bn, Nn))
            cnt == 0 && continue
            Hb = 0.5 .* (Bs' * F_mix * Bs .+ (Bs' * F_mix * Bs)')
            C = Bs * eigen(Symmetric(Hb)).vectors[:, 1:cnt]
            Rc_new .+= C * C'
        end
        R_core = 0.5 .* (Rc_new .+ Rc_new')
        rho_tot = R_core .+ rho_blk
    end

    # Cayley polish if needed
    E_hf = real_slater_energy(spe, V_hf_mat, rho_tot)
    E_routh = E_hf - omega * dot(Jx, rho_tot)
    eta = 0.15
    for _ in 1:16
        gnorm < tol && break
        H_gen = real_slater_fock(spe, V_hf_mat, rho_tot) .- omega .* Jx
        H_eff = 0.5 .* ((Q_blk * H_gen * Q_blk) .+ (Q_blk * H_gen * Q_blk)')
        G = 0.5 .* ((H_eff * R_core .- R_core * H_eff) .* mask .- ((H_eff * R_core .- R_core * H_eff) .* mask)')
        gnorm = norm(G)
        gnorm < tol && break
        step = eta
        for _ in 1:12
            A = (0.5 * step) .* G
            U = (Id .+ A) \ (Id .- A)
            Rc_try = 0.5 .* (U * R_core * U' .+ (U * R_core * U')')
            rt_try = Rc_try .+ rho_blk
            E_try = real_slater_energy(spe, V_hf_mat, rt_try) - omega * dot(Jx, rt_try)
            if E_try <= E_routh + 1e-13
                R_core = Rc_try; rho_tot = rt_try; E_routh = E_try; break
            end
            step *= 0.5
        end
    end

    E_hf = real_slater_energy(spe, V_hf_mat, rho_tot)
    jx_tot = dot(Jx, rho_tot)
    E_routh = E_hf - omega * jx_tot
    idem_err = norm(rho_tot * rho_tot - rho_tot)
    return (rho_tot=rho_tot, rho_core=R_core, E_hf=E_hf, E_routh=E_routh,
            jx=jx_tot, gnorm=gnorm, idem_err=idem_err)
end

function solve_multiseed_hf(data, V_hf_mat, Jx, Q_is, idx_p, idx_n,
                            Z_core::Int, N_core::Int, rho_blk::Matrix{Float64};
                            omega::Float64=0.0, max_iter::Int=450)
    N = length(data.morbs)
    Id = Matrix{Float64}(I, N, N)
    Q_blk = Id .- rho_blk
    best = nothing
    seeds = [
        (0.20, +1.0, +1.0),
        (0.20, -1.0, +1.0),
        (0.20, +0.0, -1.0),
        (0.05, +0.5, +1.0),
    ]
    for (qb, bs, pb) in seeds
        r0 = make_triaxial_seed(data, Jx, Q_is, idx_p, idx_n, Z_core, N_core, Q_blk;
                                q_bias=qb, bias_sign=bs, prolate_bias=pb)
        sol = solve_cranked_grassmann_hf(data.spe, V_hf_mat, Jx, idx_p, idx_n, r0, rho_blk;
                                         omega=omega, max_iter=max_iter, tol=1e-7)
        if best === nothing || sol.E_routh < best.E_routh
            best = sol
        end
    end
    return best
end

function build_g92_block(data, Jx::Matrix{Float64}; block_p::Bool=false, block_n::Bool=false)
    N = length(data.morbs)
    rho_blk = zeros(Float64, N, N)
    if block_p
        idx_pg9 = [m.idx for m in data.morbs if m.tz < 0 && m.orbit == 5] # 40Ca-core pi 0g9/2
        @assert length(idx_pg9) == 10
        Fp = eigen(Symmetric(Jx[idx_pg9, idx_pg9]))
        vp = zeros(Float64, N); vp[idx_pg9] .= Fp.vectors[:, end]
        @assert abs(Fp.values[end] - 4.5) < 1e-12
        rho_blk .+= vp * vp'
    end
    if block_n
        idx_ng9 = [m.idx for m in data.morbs if m.tz > 0 && m.orbit == 10] # 40Ca-core nu 0g9/2
        @assert length(idx_ng9) == 10
        Fn = eigen(Symmetric(Jx[idx_ng9, idx_ng9]))
        vn = zeros(Float64, N); vn[idx_ng9] .= Fn.vectors[:, end]
        @assert abs(Fn.values[end] - 4.5) < 1e-12
        rho_blk .+= vn * vn'
    end
    return 0.5 .* (rho_blk .+ rho_blk')
end

function main()
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))
    t0 = time()

    logline("=====================================================================================================")
    logline("32S + 40Ca -> 72Kr* (125 MeV) EVAPORATION CASCADE TESTBED (40Ca-core pf+0g9/2 NN+2n3n, N=60)")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("=====================================================================================================")

    snt_path = joinpath(@__DIR__, "Ge64_Ca40core_chiEFT_2n3n.snt")
    data = load_snt_mscheme(snt_path; A_target=64) # Shared frozen A_ref=64 VS-IMSRG NN+2n3n Hamiltonian
    N = length(data.morbs)
    @assert N == 60
    V_hf_mat = reshape(permutedims(data.V, (1, 3, 4, 2)), N * N, N * N)
    Jx = build_Jx_matrix(data)
    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]
    g9_p_idx = [m.idx for m in data.morbs if m.orbit == 5]
    g9_n_idx = [m.idx for m in data.morbs if m.orbit == 10]

    Qfull = build_full_quadrupole_tensors(data; intra_only=false)
    mask_p = Diagonal([m.tz < 0 ? 1.0 : 0.0 for m in data.morbs])
    mask_n = Diagonal([m.tz > 0 ? 1.0 : 0.0 for m in data.morbs])
    Q_p = [real.(0.5 .* (mask_p * Qfull.Q_cart[a, b] * mask_p .+ (mask_p * Qfull.Q_cart[a, b] * mask_p)')) for a in 1:3, b in 1:3]
    Q_n = [real.(0.5 .* (mask_n * Qfull.Q_cart[a, b] * mask_n .+ (mask_n * Qfull.Q_cart[a, b] * mask_n)')) for a in 1:3, b in 1:3]
    Q_is = [Q_p[a, b] .+ Q_n[a, b] for a in 1:3, b in 1:3]

    rho_zero = zeros(Float64, N, N)
    max_idem = 0.0

    # --------------------------------------------------------------------------
    # BATCH 1: 7 Even-Even Evaporation-Residue Cascade Nuclei
    # --------------------------------------------------------------------------
    logline("\n--- Batch 1: Even-Even Evaporation-Residue Cascade Grid (7 Nuclei, Multi-Seed Global HF) ---")
    logline("Nucl | Chan     | Zv,Nv | Tz   |   E_HF [MeV] | Q_full [b2] | gamma [deg] | n_p(g9) | n_n(g9) | ||[H,R]||  | ||R^2-R||  | E1 Rule")
    logline("-----+----------+-------+------+--------------+-------------+-------------+---------+---------+------------+------------+-----------------------------")

    batch1_specs = [
        ("60Zn", "3alpha",   10, 10, 60, "T=0 forbidden (Coulomb ~3e-3)"),
        ("62Zn", "2alpha2p", 10, 12, 62, "Tz=+1 allowed (~130 mb anchor)"),
        ("64Ge", "2alpha",   12, 12, 64, "T=0 forbidden (Proposal 0.7 mb)"),
        ("66Ge", "alpha2p",  12, 14, 66, "Tz=+1 allowed (~20 mb contrast)"),
        ("68Ge", "4p",       12, 16, 68, "Tz=+2 allowed (f5/2-g9/2)"),
        ("68Se", "alpha",    14, 14, 68, "T=0 forbidden (N=Z=34 coexist)"),
        ("72Kr", "compound", 16, 16, 72, "T=0 forbidden (N=Z=36 compound)"),
    ]
    ge64_sol = nothing
    for (nucl, chan, zv, nv, Am, rule_note) in batch1_specs
        sol = solve_multiseed_hf(data, V_hf_mat, Jx, Q_is, idx_p, idx_n, zv, nv, rho_zero; omega=0.0)
        qinv = quadrupole_tensor_invariants(ComplexF64.(sol.rho_tot), Qfull)
        np_g9 = sum(sol.rho_tot[i, i] for i in g9_p_idx)
        nn_g9 = sum(sol.rho_tot[i, i] for i in g9_n_idx)
        @assert abs(sum(sol.rho_tot[i, i] for i in idx_p) - zv) < 1e-10
        @assert abs(sum(sol.rho_tot[i, i] for i in idx_n) - nv) < 1e-10
        @assert sol.idem_err < 1e-12
        max_idem = max(max_idem, sol.idem_err)
        tz_str = @sprintf("%+.0f", 0.5 * (nv - zv))
        logline(@sprintf("%-4s | %-8s | %2d,%2d | %-4s | %12.4f | %11.3f | %11.2f | %7.4f | %7.4f | %10.2e | %10.2e | %s",
                         nucl, chan, zv, nv, tz_str, sol.E_hf, qinv.Qtot, qinv.gamma_deg,
                         np_g9, nn_g9, sol.gnorm, sol.idem_err, rule_note))
        if nucl == "64Ge"
            ge64_sol = sol
        end
    end

    # --------------------------------------------------------------------------
    # BATCH 2: Odd-A 1qp & Odd-Odd 2qp Blocked 0g9/2 Intruder Probes
    # --------------------------------------------------------------------------
    logline("\n--- Batch 2A: Odd-A 1qp & Odd-Odd 2qp Blocked 0g9/2 Intruder Bandheads (6 Nuclei, hbar*w=0) ---")
    logline("Nucl | Chan     | Config                      |   E_HF [MeV] | dE(g9) [MeV] | Q_full | gamma(deg) | <Jx>   | n_p(g9)/n_n(g9)")
    logline("-----+----------+-----------------------------+--------------+--------------+--------+------------+--------+----------------")

    rho_blk_p = build_g92_block(data, Jx; block_p=true, block_n=false)
    rho_blk_n = build_g92_block(data, Jx; block_p=false, block_n=true)
    rho_blk_pn = build_g92_block(data, Jx; block_p=true, block_n=true)
    @assert abs(dot(Jx, rho_blk_pn) - 9.0) < 1e-12

    odd_specs = [
        ("63Ga", "2alpha1p",  11, 12, 63, "pf gs",          rho_zero,   0, 0, nothing),
        ("63Ga", "2alpha1p",  10, 12, 63, "pi g9/2 (9/2+)", rho_blk_p,  1, 0, "gs"),
        ("65Ga", "1alpha3p",  11, 14, 65, "pf gs (150mb)",  rho_zero,   0, 0, nothing),
        ("65Ga", "1alpha3p",  10, 14, 65, "pi g9/2 (9/2+)", rho_blk_p,  1, 0, "gs"),
        ("65Ge", "1alpha2pn", 12, 13, 65, "pf gs",          rho_zero,   0, 0, nothing),
        ("65Ge", "1alpha2pn", 12, 12, 65, "nu g9/2 (9/2+)", rho_blk_n,  0, 1, "gs"),
        ("62Ga", "2alphapn",  11, 11, 62, "pf odd-odd",     rho_zero,   0, 0, nothing),
        ("62Ga", "2alphapn",  10, 10, 62, "pi x nu g9 (9+)",rho_blk_pn, 1, 1, "gs"),
        ("64Ga", "pn backup", 11, 13, 64, "pf odd-odd",     rho_zero,   0, 0, nothing),
        ("64Ga", "pn backup", 10, 12, 64, "pi x nu g9 (9+)",rho_blk_pn, 1, 1, "gs"),
        ("66As", "alphapn",   13, 13, 66, "pf odd-odd",     rho_zero,   0, 0, nothing),
        ("66As", "alphapn",   12, 12, 66, "pi x nu g9 (9+)",rho_blk_pn, 1, 1, "gs"),
    ]
    gs_energies = Dict{String, Float64}()
    for (nucl, chan, zc, nc, Am, cfg, rblk, bp, bn, tag) in odd_specs
        sol = solve_multiseed_hf(data, V_hf_mat, Jx, Q_is, idx_p, idx_n, zc, nc, rblk; omega=0.0)
        qinv = quadrupole_tensor_invariants(ComplexF64.(sol.rho_tot), Qfull)
        np_g9 = sum(sol.rho_tot[i, i] for i in g9_p_idx)
        nn_g9 = sum(sol.rho_tot[i, i] for i in g9_n_idx)
        @assert sol.idem_err < 1e-12
        max_idem = max(max_idem, sol.idem_err)
        if bp == 1
            @assert np_g9 >= 0.999
        end
        if bn == 1
            @assert nn_g9 >= 0.999
        end
        if tag === nothing
            gs_energies[nucl] = sol.E_hf
            de_str = "         ---"
        else
            de_str = @sprintf("%+12.3f", sol.E_hf - gs_energies[nucl])
        end
        logline(@sprintf("%-4s | %-8s | %-27s | %12.4f | %s | %6.3f | %10.2f | %6.3f | %6.3f / %6.3f",
                         nucl, chan, cfg, sol.E_hf, de_str, qinv.Qtot, qinv.gamma_deg,
                         sol.jx, np_g9, nn_g9))
    end

    # Batch 2B: Cranked 66As (pi g9/2 x nu g9/2)_{I=9+, T=0} Triaxial Axis-Flip Test (40Ca core)
    logline("\n--- Batch 2B: Cranked 64Ge vs 66As (pi g9/2 x nu g9/2)_{I=9+, T=0} Triaxial Axis-Flip (40Ca core) ---")
    logline("  hbar*w | 64Ge: E_Routh   | <Jx>  | gam_Lund | 66As: E_Routh   | <Jx>  | n(g9)  | gam_Lund | Axis Flip?")
    logline("  -------+-----------------+-------+----------+-----------------+-------+--------+----------+-----------")
    as66_sol_ref = nothing
    for w in [0.0, 0.2, 0.4, 0.6]
        s_ge = solve_multiseed_hf(data, V_hf_mat, Jx, Q_is, idx_p, idx_n, 12, 12, rho_zero; omega=w)
        s_as = solve_multiseed_hf(data, V_hf_mat, Jx, Q_is, idx_p, idx_n, 12, 12, rho_blk_pn; omega=w)
        q_ge = cranked_lund_observables(s_ge.rho_tot, Q_p, Q_n, 64)
        q_as = cranked_lund_observables(s_as.rho_tot, Q_p, Q_n, 66)
        ng9_as = sum(s_as.rho_tot[i, i] for i in vcat(g9_p_idx, g9_n_idx))
        @assert ng9_as >= 1.999
        flip_lbl = (q_as.gamma_lund > q_ge.gamma_lund + 10.0 && q_as.gamma_lund > 0.0) ? "YES (short/prolate shift)" : "aligned"
        logline(@sprintf("   %4.2f  | %15.4f | %5.2f | %8.2f | %15.4f | %5.2f | %6.3f | %8.2f | %s",
                         w, s_ge.E_routh, s_ge.jx, q_ge.gamma_lund,
                         s_as.E_routh, s_as.jx, ng9_as, q_as.gamma_lund, flip_lbl))
        if abs(w - 0.6) < 1e-9
            as66_sol_ref = s_as
        end
    end

    # --------------------------------------------------------------------------
    # Hardware Verification: GB10 Ozaki2CRT INT8 Doubled-Real Commutator (2N=120)
    # --------------------------------------------------------------------------
    @assert ge64_sol !== nothing && as66_sol_ref !== nothing
    max_crt_err = 0.0
    logline("\n--- GB10 Ozaki2CRT Doubled-Real HF Commutator Fidelity (dim = $(2N)) ---")
    for (lbl, sol, w) in [("64Ge (w=0.0)", ge64_sol, 0.0), ("66As (w=0.6)", as66_sol_ref, 0.6)]
        H_chk = real_slater_fock(data.spe, V_hf_mat, sol.rho_tot) .- w .* Jx
        R_dr = [sol.rho_tot zeros(N, N); zeros(N, N) sol.rho_tot]
        H_dr = [H_chk zeros(N, N); zeros(N, N) H_chk]
        C_ref = H_dr * R_dr .- R_dr * H_dr
        dR = CuMatrix{Float64}(R_dr); dH = CuMatrix{Float64}(H_dr)
        dHR = CUDA.zeros(Float64, 2N, 2N); dRH = CUDA.zeros(Float64, 2N, 2N)
        Ozaki2CRT.crt_dgemm!(dHR, dH, dR; num_moduli=16)
        Ozaki2CRT.crt_dgemm!(dRH, dR, dH; num_moduli=16)
        CUDA.synchronize()
        C_crt = Array(dHR) .- Array(dRH)
        rel_err = norm(C_crt - C_ref) / max(1.0, norm(H_dr) * norm(R_dr))
        max_crt_err = max(max_crt_err, rel_err)
        @assert rel_err < 1e-13
        logline(@sprintf("  %-14s | ||[H,R]_CRT - [H,R]_FP64|| / (||H|| ||R||) = %.2e | ||R^2-R|| = %.2e",
                         lbl, rel_err, sol.idem_err))
    end

    rt = time() - t0
    logline(@sprintf("\nTotal runtime: %.2f s | max ||R^2-R|| = %.2e | max Ozaki2CRT rel_err = %.2e",
                     rt, max_idem, max_crt_err))
    logline("ALL_KR72_CASCADE_TESTBED_PASSED")

    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
    println("Wrote report: ", REPORT_PATH)
end

main()
