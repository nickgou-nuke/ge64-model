#!/usr/bin/env julia
"""
Track 3 Benchmark: 16O-Core (sd-shell, N=24) Mirror Pair 31S (8p+7n) / 31P (7p+8n)
on Species-Factorized SO(24)/U(12) x O^-(24)/U(12) Grassmannian Manifolds.

Checks:
  1. Exact 16O-core Full-HO r^2 Y_{2mu} SU(2)/SO(3) invariance (<0d|r^2/b^2|1s> = -sqrt(10)).
  2. Topological O^-(24)/U(12) odd-nucleon parity locking via Cayley det U = +1 updates.
  3. Z_16 x Z_16 Onishi PNP sum rules (sum P = 1, |sum P E - E_HFB| < 1e-8) and MED.
  4. Full-HO (Q_full, gamma_full) invariants and doubled-real Krein M_96(R) + Gr(2,4).
  5. Mirror Kato Overlap Upsilon_T = (R(31S) + T_iso R(31P) T_iso' - I)^2 quantifying
     microscopic isospin-symmetry breaking (Coulomb + NN ISB from EM500 N3LO VS-IMSRG).
"""

using Dates
using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "unified_nuclear_framework.jl"))

const BIN_SNT_PATH  = "/home/goutev/ge64-model/ntk_work/tbme_em500n3lo_srg2.0hw18emax4.snt.bin"
const O16_WORK_DIR  = "/home/goutev/ge64-model/ntk_work_o16"
const VS_O16_MG24   = joinpath(O16_WORK_DIR, "vsimsrg_sd-shell_coreO16refMg24_Mg24_hw18e4_Delta0.0.snt")
const NTK_ENV_DIR   = "/home/goutev/ge64-model/ntk_env"
const OUT_MIRROR_JLS = "/home/goutev/ge64-model/runs/31S_31P/s31_p31_mirror.jls"
const OUT_MIRROR_MD  = "/home/goutev/ge64-model/runs/31S_31P/s31_p31_mirror_report.md"

function ensure_o16_snt()
    @assert isfile(BIN_SNT_PATH) "Expected cached free-space chiral EFT .snt.bin at $BIN_SNT_PATH"
    mkpath(O16_WORK_DIR)
    params_o16 = joinpath(O16_WORK_DIR, "optional_parameters_o16.jl")
    if !isfile(params_o16)
        write(params_o16, """
### --- IMSRG ---
smax = 20.0
dsmax = 0.5
denominatorDelta = 0.0
""")
    end
    if !isfile(VS_O16_MG24)
        println("  [O16 Cache] Generating $VS_O16_MG24 via NuclearToolkit subprocess in $O16_WORK_DIR...")
        jl_expr = """
using NuclearToolkit
cd($(repr(O16_WORK_DIR)))
hf_main(["Mg24"], $(repr(BIN_SNT_PATH)), 18.0, 4;
        verbose=false, is_show=false, doIMSRG=true,
        valencespace="sd-shell", corenuc="O16", ref="nucl",
        return_obj=true, fn_params="optional_parameters_o16.jl")
"""
        julia_exe = joinpath(Sys.BINDIR, "julia")
        run(Cmd(`$julia_exe --project=$NTK_ENV_DIR -e $jl_expr`; dir=O16_WORK_DIR))
    else
        println("  [O16 Cache] Reusing isolated O16 VS-IMSRG interaction: $VS_O16_MG24")
    end
    @assert isfile(VS_O16_MG24) "Failed to produce or locate $VS_O16_MG24"
    return VS_O16_MG24
end

function build_o16_space_context(snt_path::String, A_target::Int, core_label::String)
    lines = readlines(snt_path)
    nonempty_line_idxs = Int[]
    toks_list = Vector{Vector{String}}()
    for (li, ln) in pairs(lines)
        tk = _clean_tokens(ln)
        if !isempty(tk)
            push!(nonempty_line_idxs, li)
            push!(toks_list, tk)
        end
    end
    n_orbs = parse(Int, toks_list[1][1]) + parse(Int, toks_list[1][2])
    spe_hdr_pos = 1 + n_orbs + 1
    n_spe = parse(Int, toks_list[spe_hdr_pos][1])
    tbme_hdr_pos = spe_hdr_pos + n_spe + 1
    tbme_hdr_tk = toks_list[tbme_hdr_pos]

    if length(tbme_hdr_tk) >= 4
        return build_space_context(snt_path, A_target, core_label)
    end

    @assert length(tbme_hdr_tk) == 3 && parse(Int, tbme_hdr_tk[2]) == 0 "Unsupported TBME header in $snt_path: $(tbme_hdr_tk)"
    hdr_li = nonempty_line_idxs[tbme_hdr_pos]
    lines_norm = copy(lines)
    parts = split(lines_norm[hdr_li], '!'; limit=2)
    lines_norm[hdr_li] = length(parts) == 2 ? string(rstrip(parts[1]), " 0.0 !", parts[2]) : string(rstrip(parts[1]), " 0.0")

    tmp_path, io = mktemp()
    try
        for ln in lines_norm
            println(io, ln)
        end
        close(io)
        ctx_tmp = build_space_context(tmp_path, A_target, core_label)
        return SpaceContext(snt_path, ctx_tmp.A_target, ctx_tmp.core_label, ctx_tmp.data, ctx_tmp.N,
                            ctx_tmp.V_hf_mat, ctx_tmp.V_pair_mat, ctx_tmp.idx_p, ctx_tmp.idx_n,
                            ctx_tmp.Jx_real, ctx_tmp.PS, ctx_tmp.Q_intra, ctx_tmp.Q_full)
    finally
        isopen(io) && close(io)
        rm(tmp_path; force=true)
    end
end

function build_isospin_swap(ctx::SpaceContext)
    N = ctx.N
    P_iso = zeros(Float64, N, N)
    for i in 1:N
        mi = ctx.data.morbs[i]
        oi = ctx.data.orbits[mi.orbit]
        matches = [j for j in 1:N if
                   ctx.data.morbs[j].tz == -mi.tz &&
                   ctx.data.morbs[j].m2 == mi.m2 &&
                   ctx.data.orbits[ctx.data.morbs[j].orbit].n == oi.n &&
                   ctx.data.orbits[ctx.data.morbs[j].orbit].l == oi.l &&
                   ctx.data.orbits[ctx.data.morbs[j].orbit].j2 == oi.j2]
        @assert length(matches) == 1 "Expected unique isospin partner for m-orbital $i"
        P_iso[matches[1], i] = 1.0
    end
    @assert norm(P_iso * P_iso' - I) < 1e-14
    @assert norm(P_iso - P_iso') < 1e-14
    Z_mat = zeros(Float64, N, N)
    return P_iso, [P_iso Z_mat; Z_mat P_iso]
end

function find_kramers_pairs(ctx::SpaceContext)
    N = ctx.N
    pairs = Tuple{Int, Int}[]
    used = falses(N)
    for i in 1:N
        used[i] && continue
        mi = ctx.data.morbs[i]
        j = findfirst(k -> !used[k] &&
                           ctx.data.morbs[k].orbit == mi.orbit &&
                           ctx.data.morbs[k].tz == mi.tz &&
                           ctx.data.morbs[k].m2 == -mi.m2, 1:N)
        @assert j !== nothing && j != i "Missing time-reversed partner for orbital $i"
        used[i] = true
        used[j] = true
        if mi.m2 > 0
            push!(pairs, (i, j))
        else
            push!(pairs, (j, i))
        end
    end
    return pairs
end

function make_odd_even_seed(ctx::SpaceContext; Z_val::Int, N_val::Int,
                            block_species::Int, block_j2::Int, block_n::Int)
    # block_species = -1 (proton odd, 31P) or +1 (neutron odd, 31S)
    N = ctx.N
    pairs = find_kramers_pairs(ctx)
    n_pairs = length(pairs)
    rho0 = zeros(Float64, N, N)
    kappa0 = zeros(Float64, N, N)

    block_k = findfirst(k -> begin
        i = pairs[k][1]
        m = ctx.data.morbs[i]
        o = ctx.data.orbits[m.orbit]
        m.tz == block_species && o.j2 == block_j2 && o.n == block_n && m.m2 == 1
    end, 1:n_pairs)
    @assert block_k !== nothing "Could not locate blocked pair (tz=$block_species, n=$block_n, j2=$block_j2, m2=+1)"

    v2 = zeros(Float64, n_pairs)
    for k in 1:n_pairs
        if k == block_k
            v2[k] = 0.0
        else
            o = ctx.data.orbits[ctx.data.morbs[pairs[k][1]].orbit]
            v2[k] = o.j2 == 5 ? 0.90 : (o.j2 == 1 ? 0.35 : 0.12)
        end
    end

    p_unblk = [k for k in 1:n_pairs if ctx.data.morbs[pairs[k][1]].tz < 0 && k != block_k]
    n_unblk = [k for k in 1:n_pairs if ctx.data.morbs[pairs[k][1]].tz > 0 && k != block_k]
    p_occ_target = block_species < 0 ? (Z_val - 1.0) / 2.0 : Z_val / 2.0
    n_occ_target = block_species > 0 ? (N_val - 1.0) / 2.0 : N_val / 2.0
    v2[p_unblk] .= clamp.(v2[p_unblk] .* (p_occ_target / sum(v2[p_unblk])), 0.01, 0.99)
    v2[n_unblk] .= clamp.(v2[n_unblk] .* (n_occ_target / sum(v2[n_unblk])), 0.01, 0.99)

    for k in 1:n_pairs
        i, j = pairs[k]
        if k == block_k
            rho0[i, i] = 1.0
            rho0[j, j] = 0.0
        else
            vk = sqrt(v2[k]); uk = sqrt(1.0 - v2[k])
            rho0[i, i] = v2[k]; rho0[j, j] = v2[k]
            kappa0[i, j] = uk * vk; kappa0[j, i] = -uk * vk
        end
    end

    # Small symmetry-preserving axial + Delta m=+-4 mixing within each species (exact O^- x SO lock)
    A_seed = zeros(Float64, N, N)
    for p in 1:N, q in (p + 1):N
        mp = ctx.data.morbs[p]; mq = ctx.data.morbs[q]
        if mp.tz == mq.tz && (mp.m2 == mq.m2 || abs(mp.m2 - mq.m2) == 4)
            A_seed[p, q] += 0.04; A_seed[q, p] -= 0.04
        end
    end
    I2N = Matrix{Float64}(I, 2N, 2N)
    G0 = [A_seed zeros(N, N); zeros(N, N) A_seed]
    U0 = (I2N .+ 0.5 .* G0) \ (I2N .- 0.5 .* G0)
    R0 = U0 * pack_R(rho0, kappa0) * U0'
    return 0.5 .* (R0 .+ R0'), block_k
end

function solve_factorized_mirror_hfb(ctx::SpaceContext, R_init::Matrix{Float64};
                                     Z_val::Int, N_val::Int, max_iter::Int=6000, tol::Float64=1e-7)
    N = ctx.N
    spe = ctx.data.spe
    idx_p = ctx.idx_p
    idx_n = ctx.idx_n
    I2N = Matrix{Float64}(I, 2N, 2N)

    R = copy(R_init)
    pen = 20.0
    mu_p, mu_n = -3.0, -3.0
    eta = 0.08
    st = eval_hfb(R, spe, ctx.V_hf_mat, ctx.V_pair_mat, idx_p, idx_n;
                  Np_target=Float64(Z_val), Nn_target=Float64(N_val),
                  pen=pen, mu_p=mu_p, mu_n=mu_n, omega=0.0, Jx=ctx.Jx_real)

    G = zeros(Float64, 2N, 2N)
    gnorm = Inf
    iters_used = 0
    for it in 1:max_iter
        iters_used = it
        G = st.H_gen * R .- R * st.H_gen
        G = 0.5 .* (G .- G')
        # Zero pn off-diagonal blocks so U_p and U_n stay in independent O(24) components
        G[idx_p, idx_n] .= 0.0; G[idx_n, idx_p] .= 0.0
        G[idx_p, N .+ idx_n] .= 0.0; G[N .+ idx_n, idx_p] .= 0.0
        G[N .+ idx_p, idx_n] .= 0.0; G[idx_n, N .+ idx_p] .= 0.0
        G[N .+ idx_p, N .+ idx_n] .= 0.0; G[N .+ idx_n, N .+ idx_p] .= 0.0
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
                              pen=pen, mu_p=mu_p, mu_n=mu_n, omega=0.0, Jx=ctx.Jx_real)
            cond = if gnorm > 1e-4
                st_try.K_tot <= st.K_tot + 1e-13
            else
                G_try = st_try.H_gen * R_try .- R_try * st_try.H_gen
                G_try = 0.5 .* (G_try .- G_try')
                G_try[idx_p, idx_n] .= 0.0; G_try[idx_n, idx_p] .= 0.0
                G_try[idx_p, N .+ idx_n] .= 0.0; G_try[N .+ idx_n, idx_p] .= 0.0
                G_try[N .+ idx_p, idx_n] .= 0.0; G_try[idx_n, N .+ idx_p] .= 0.0
                G_try[N .+ idx_p, N .+ idx_n] .= 0.0; G_try[N .+ idx_n, N .+ idx_p] .= 0.0
                norm(G_try) < gnorm && st_try.K_tot <= st.K_tot + 1e-12
            end
            if cond
                R = R_try; st = st_try; eta = min(0.25, step * 1.15); accepted = true; break
            end
            step *= 0.5
        end
        !accepted && (eta = eta < 1e-7 ? 0.02 : eta * 0.25)
        if it % 15 == 0 && (abs(st.Np - Z_val) > 1e-8 || abs(st.Nn - N_val) > 1e-8)
            mu_p -= pen * (st.Np - Z_val)
            mu_n -= pen * (st.Nn - N_val)
            st = eval_hfb(R, spe, ctx.V_hf_mat, ctx.V_pair_mat, idx_p, idx_n;
                          Np_target=Float64(Z_val), Nn_target=Float64(N_val),
                          pen=pen, mu_p=mu_p, mu_n=mu_n, omega=0.0, Jx=ctx.Jx_real)
        end
    end

    idem_err = norm(R * R .- R)
    @assert gnorm < 1e-6 "Not converged for (Z=$Z_val, N=$N_val): ||G||=$gnorm"
    @assert idem_err < 1e-11 "Idempotency failed: $idem_err"
    @assert abs(st.Np - Z_val) < 1e-4 && abs(st.Nn - N_val) < 1e-4 "Np=$(st.Np), Nn=$(st.Nn)"

    qi = quadrupole_tensor_invariants(st.rho, ctx.Q_intra)
    qf = quadrupole_tensor_invariants(st.rho, ctx.Q_full)
    sr = fast_pnp_sum_rules(R, ctx; Z_val=Z_val, N_val=N_val, M_p=16, M_n=16)
    @assert abs(sr.sum_P - 1.0) < 1e-6 "sum_P = $(sr.sum_P)"
    @assert sr.sum_diff < 1e-8 "sum_diff = $(sr.sum_diff)"
    @assert sr.P_target > 0.30 "Odd-parity topological lock lost! P_target=$(sr.P_target)"
    kr = verify_krein_and_plucker(R, ctx)
    @assert kr.dim_real == 96 && kr.idem_err < 1e-11 && kr.comm_JC_err < 1e-12

    dpp = norm(st.Delta[idx_p, idx_p])
    dnn = norm(st.Delta[idx_n, idx_n])
    return (
        Z_val=Z_val, N_val=N_val, Np=st.Np, Nn=st.Nn, iters=iters_used, gnorm=gnorm,
        E_hfb=st.E_hfb, E_pnp=sr.E_pnp, P_target=sr.P_target,
        sum_P=sr.sum_P, sum_diff=sr.sum_diff,
        Q_intra=qi.Qtot, gamma_intra=qi.gamma_deg,
        Q_full=qf.Qtot, gamma_full=qf.gamma_deg,
        dpp=dpp, dnn=dnn, idem_err=idem_err, kr=kr,
        R=R, rho=st.rho, kappa=st.kappa
    )
end

function write_mirror_report_md(out_path::String; snt_path::String, r0d1s::Float64,
                                res_S31, res_P31, p31_mir_diff_hfb::Float64,
                                dE_med_hfb::Float64, dE_med_pnp::Float64,
                                kato_T, frob_ISB::Float64, timestamp::String)
    mkpath(dirname(out_path))
    open(out_path, "w") do io
        println(io, raw"# Track 3 Benchmark Report: $^{31}\mathrm{S} / ^{31}\mathrm{P}$ Mirror Symmetry Breaking")
        println(io)
        println(io, "- **Timestamp:** `", timestamp, "`")
        println(io, "- **Free-space chiral EFT cache (read-only):** `", BIN_SNT_PATH, "`")
        println(io, raw"- **Isolated $^{16}\mathrm{O}$-core VS-IMSRG interaction:** `", snt_path, "` (`corenuc=\"O16\"`, `valencespace=\"sd-shell\"`, `ref=\"nucl\"`, `Mg24`, `hw=18.0` MeV, `emax=4`, `Delta=0.0`)")
        println(io, raw"- **Manifold:** $\mathrm{SO}(24)/\mathrm{U}(12) \times \mathrm{O}^-(24)/\mathrm{U}(12)$ ($N_{\mathrm{m\text{-}orb}} = 24$, doubled-real Krein $M_{96}(\mathbb{R})$)")
        @printf(io, "- **Full-HO radial overlap check:** \$\\langle 0d | r^2/b^2 | 1s \\rangle = %.15f\$ (\$|\\Delta + \\sqrt{10}| = %.2e\$)\n",
                r0d1s, abs(r0d1s + sqrt(10.0)))
        @printf(io, "- **Mirror basin uniqueness (\$^{31}\\mathrm{P}\$ direct vs. \$T_{\\mathrm{iso}}\$-mirrored seed):** \$|E_{\\mathrm{HFB}}(^{31}\\mathrm{P}) - E_{\\mathrm{HFB}}(^{31}\\mathrm{P}_{\\mathrm{mir}})| = %.3e\$ MeV\n",
                p31_mir_diff_hfb)
        println(io)
        println(io, "## Nucleus-by-Nucleus Observables & Algebraic Verification")
        println(io)
        println(io, raw"| Observable | $^{31}\mathrm{S}$ ($Z_{\mathrm{val}}=8, N_{\mathrm{val}}=7$) | $^{31}\mathrm{P}$ ($Z_{\mathrm{val}}=7, N_{\mathrm{val}}=8$) |")
        println(io, "| :--- | ---: | ---: |")
        @printf(io, "| Iterations | %d | %d |\n", res_S31.iters, res_P31.iters)
        @printf(io, "| Gradient norm \$\\|G\\|_F\$ | %.3e | %.3e |\n", res_S31.gnorm, res_P31.gnorm)
        @printf(io, "| Idempotency \$\\|R^2 - R\\|_F\$ | %.3e | %.3e |\n", res_S31.idem_err, res_P31.idem_err)
        @printf(io, "| Valence particle numbers \$(N_p, N_n)\$ | (%.6f, %.6f) | (%.6f, %.6f) |\n",
                res_S31.Np, res_S31.Nn, res_P31.Np, res_P31.Nn)
        @printf(io, "| \$E_{\\mathrm{HFB}}\$ (MeV) | %.6f | %.6f |\n", res_S31.E_hfb, res_P31.E_hfb)
        @printf(io, "| \$E_{\\mathrm{PNP}}\$ (MeV) | %.6f | %.6f |\n", res_S31.E_pnp, res_P31.E_pnp)
        @printf(io, "| \$P_{\\mathrm{target}}(Z_{\\mathrm{val}}, N_{\\mathrm{val}})\$ (\$\\mathrm{O}^-\$ parity lock) | %.6f | %.6f |\n",
                res_S31.P_target, res_P31.P_target)
        @printf(io, "| \$\\sum P(Z',N')\$ | %.10f | %.10f |\n", res_S31.sum_P, res_P31.sum_P)
        @printf(io, "| \$|\\sum P E - E_{\\mathrm{HFB}}|\$ (MeV) | %.3e | %.3e |\n", res_S31.sum_diff, res_P31.sum_diff)
        @printf(io, "| \$Q_{\\mathrm{intra}}\$ (\$b^2\$) / \$\\gamma_{\\mathrm{intra}}\$ (deg) | %.4f / %.2f | %.4f / %.2f |\n",
                res_S31.Q_intra, res_S31.gamma_intra, res_P31.Q_intra, res_P31.gamma_intra)
        @printf(io, "| \$Q_{\\mathrm{full}}\$ (\$b^2\$) / \$\\gamma_{\\mathrm{full}}\$ (deg) | %.4f / %.2f | %.4f / %.2f |\n",
                res_S31.Q_full, res_S31.gamma_full, res_P31.Q_full, res_P31.gamma_full)
        @printf(io, "| Pairing norms \$\\Delta_{pp}\$ / \$\\Delta_{nn}\$ (MeV) | %.4f / %.4f | %.4f / %.4f |\n",
                res_S31.dpp, res_S31.dnn, res_P31.dpp, res_P31.dnn)
        @printf(io, "| Krein \$M_{96}(\\mathbb{R})\$ idempotency \$\\|\\Phi(R)^2 - \\Phi(R)\\|_F\$ | %.3e | %.3e |\n",
                res_S31.kr.idem_err, res_P31.kr.idem_err)
        @printf(io, "| Krein commutant \$\\|[\\Phi(R), J_C]\\|_F\$ | %.3e | %.3e |\n",
                res_S31.kr.comm_JC_err, res_P31.kr.comm_JC_err)
        @printf(io, "| \$\\mathrm{Gr}(2,4)\$ Pl\\\"ucker-Klein quadric error | %.3e | %.3e |\n",
                res_S31.kr.quadric_err, res_P31.kr.quadric_err)
        println(io)
        println(io, raw"## Mirror Energy Differences & Kato Overlap Invariant $\Upsilon_T$")
        println(io)
        println(io, "| Diagnostic | Value |")
        println(io, "| :--- | ---: |")
        @printf(io, "| \$\\mathrm{MED}_{\\mathrm{HFB}} = E_{\\mathrm{HFB}}(^{31}\\mathrm{S}) - E_{\\mathrm{HFB}}(^{31}\\mathrm{P})\$ | %+.6f MeV (%+.2f keV) |\n",
                dE_med_hfb, 1e3 * dE_med_hfb)
        @printf(io, "| \$\\mathrm{MED}_{\\mathrm{PNP}} = E_{\\mathrm{PNP}}(^{31}\\mathrm{S}) - E_{\\mathrm{PNP}}(^{31}\\mathrm{P})\$ | %+.6f MeV (%+.2f keV) |\n",
                dE_med_pnp, 1e3 * dE_med_pnp)
        @printf(io, "| \$\\lambda_{\\min}(\\Upsilon_T)\$ | %.10f |\n", kato_T.lambda_min)
        @printf(io, "| \$\\sigma_{\\min}(W_S^\\dagger T_{\\mathrm{iso}} W_P)\$ | %.10f |\n", kato_T.sigma_min)
        @printf(io, "| Kato identity error \$|\\lambda_{\\min} - \\sigma_{\\min}^2|\$ | %.3e |\n", kato_T.kato_identity_error)
        @printf(io, "| Frobenius ISB \$\\|R_S - T_{\\mathrm{iso}} R_P T_{\\mathrm{iso}}^\\top\\|_F\$ | %.6f |\n", frob_ISB)
    end
end

function run_mirror_31S_31P()
    t0 = time()
    println("=====================================================================================================")
    println("  TRACK 3: 16O-CORE MIRROR PAIR 31S (Z=16,N=15) vs 31P (Z=15,N=16) ON SO(24)/U(12) x O^-(24)/U(12)")
    println("=====================================================================================================")

    snt_o16_path = ensure_o16_snt()
    ctx_s = build_o16_space_context(snt_o16_path, 31, "16O")
    P_iso, T_iso = build_isospin_swap(ctx_s)
    r0d1s = ho_r2_radial(0, 2, 1, 0)
    @assert abs(r0d1s + sqrt(10.0)) < 1e-13
    @printf("  [PASS] 16O sd-shell (N=%d, 2N=%d): <0d|r^2/b^2|1s>=%.15f | P_iso orth=%.1e\n",
            ctx_s.N, 2 * ctx_s.N, r0d1s, norm(P_iso * P_iso' - I))

    # Ground state 1/2+ blocks 1s1/2 (n=1, l=0, j2=1)
    R0_S31, bk_s = make_odd_even_seed(ctx_s; Z_val=8, N_val=7, block_species=+1, block_j2=1, block_n=1)
    R0_P31, bk_p = make_odd_even_seed(ctx_s; Z_val=7, N_val=8, block_species=-1, block_j2=1, block_n=1)

    res_S31 = solve_factorized_mirror_hfb(ctx_s, R0_S31; Z_val=8, N_val=7)
    res_P31 = solve_factorized_mirror_hfb(ctx_s, R0_P31; Z_val=7, N_val=8)

    # Also test exact mirror seed (T_iso * R0_S31 * T_iso') for 31P to check basin uniqueness
    R0_P31_mir = 0.5 .* (T_iso * R0_S31 * T_iso' .+ (T_iso * R0_S31 * T_iso')')
    res_P31_mir = solve_factorized_mirror_hfb(ctx_s, R0_P31_mir; Z_val=7, N_val=8)
    p31_mir_diff_hfb = abs(res_P31.E_hfb - res_P31_mir.E_hfb)
    @assert p31_mir_diff_hfb < 1e-7 "31P mirror basin mismatch!"

    for (name, r) in (("31S (8p+7n)", res_S31), ("31P (7p+8n)", res_P31))
        @printf("  %-12s | it=%4d ||G||=%.2e | E_HFB=%11.5f MeV | E_PNP=%11.5f MeV | P_tgt=%.6f | sumP=%.10f | |ΣPE-E|=%.2e\n",
                name, r.iters, r.gnorm, r.E_hfb, r.E_pnp, r.P_target, r.sum_P, r.sum_diff)
        @printf("               | Q_int=%.4f (%.2f°) -> Q_full=%.4f (%.2f°) | Δ_pp=%.4f Δ_nn=%.4f | M_96 idem=%.2e Q_K=%.2e\n",
                r.Q_intra, r.gamma_intra, r.Q_full, r.gamma_full, r.dpp, r.dnn, r.kr.idem_err, r.kr.quadric_err)
    end

    # Mirror Energy Difference & Mirror Kato Overlap Upsilon_T
    dE_med_hfb = res_S31.E_hfb - res_P31.E_hfb
    dE_med_pnp = res_S31.E_pnp - res_P31.E_pnp
    R_P31_swapped = 0.5 .* (T_iso * res_P31.R * T_iso' .+ (T_iso * res_P31.R * T_iso')')
    kato_T = kato_projection_pair(res_S31.R, R_P31_swapped)
    @assert kato_T.kato_identity_error < 1e-11
    frob_ISB = norm(res_S31.R .- R_P31_swapped)

    println("\n--- Mirror Isospin-Symmetry-Breaking (ISB) & Kato Overlap Diagnostics ---")
    @printf("  MED E_HFB(31S) - E_HFB(31P) = %+.5f MeV (%+.2f keV)\n", dE_med_hfb, 1e3 * dE_med_hfb)
    @printf("  MED E_PNP(31S) - E_PNP(31P) = %+.5f MeV (%+.2f keV)\n", dE_med_pnp, 1e3 * dE_med_pnp)
    @printf("  Mirror Kato Overlap Υ_T: λ_min(Υ_T)=%.10f | σ_min(W_S' T_iso W_P)=%.10f | |λ-σ²|=%.2e | ||R_S - T R_P T'||_F=%.6f\n",
            kato_T.lambda_min, kato_T.sigma_min, kato_T.kato_identity_error, frob_ISB)

    ts = string(Dates.now())
    mkpath(dirname(OUT_MIRROR_JLS))
    serialize(OUT_MIRROR_JLS, Dict(
        :timestamp => ts,
        :bin_snt_path => BIN_SNT_PATH,
        :vs_snt_path => snt_o16_path,
        :r0d1s => r0d1s,
        :p31_mir_diff_hfb => p31_mir_diff_hfb,
        :s31 => res_S31,
        :p31 => res_P31,
        :dE_med_hfb => dE_med_hfb,
        :dE_med_pnp => dE_med_pnp,
        :kato_lambda_min => kato_T.lambda_min,
        :kato_sigma_min => kato_T.sigma_min,
        :kato_identity_error => kato_T.kato_identity_error,
        :frob_ISB => frob_ISB,
    ))
    write_mirror_report_md(OUT_MIRROR_MD; snt_path=snt_o16_path, r0d1s=r0d1s,
                           res_S31=res_S31, res_P31=res_P31, p31_mir_diff_hfb=p31_mir_diff_hfb,
                           dE_med_hfb=dE_med_hfb, dE_med_pnp=dE_med_pnp,
                           kato_T=kato_T, frob_ISB=frob_ISB, timestamp=ts)
    @printf("\nSerialized %s and wrote %s (elapsed %.2f s).\n", OUT_MIRROR_JLS, OUT_MIRROR_MD, time() - t0)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_mirror_31S_31P()
end
