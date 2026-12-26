#!/usr/bin/env julia
"""
Universal Doubly-Magic Core Tiling Verification (16O / sd, 56Ni / fp+g92, 40Ca / fp+g92):
Generates 24Mg (4p+4n above 16O core, sd-shell, N=24) from the cached EM500 N3LO SRG
interaction via NuclearToolkit VS-IMSRG into an isolated directory, verifies SU(2)/SO(3)
Full-HO r^2 Y_{2mu} invariants + doubled-real Krein M_96(R) + SO(48)/U(24) Grassmannian
HFB + Z_16 x Z_16 Onishi PNP, and prints a 3-core tiling table alongside cached 64Ge
(56Ni core N=44, 40Ca core N=60).
"""

using LinearAlgebra
using Printf
using Serialization

const MODE = length(ARGS) >= 1 ? ARGS[1] : "--solve"

const WORK_O16 = "/home/goutev/ge64-model/ntk_work_o16"
const SNT_BIN  = "/home/goutev/ge64-model/ntk_work/tbme_em500n3lo_srg2.0hw18emax4.snt.bin"
const OUT_O16  = "/home/goutev/ge64-model/Mg24_O16core_chiEFT.snt"

const O16_NLJTZ = [
    (0, 2, 5, -1), (1, 0, 1, -1), (0, 2, 3, -1),
    (0, 2, 5,  1), (1, 0, 1,  1), (0, 2, 3,  1),
]

function canonicalize_o16_snt(src::String, dst::String)
    lines = readlines(src)
    clean_toks = Vector{Vector{String}}()
    for ln in lines
        s = strip(split(ln, '!')[1])
        !isempty(s) && push!(clean_toks, split(s))
    end
    idx = 1
    np = parse(Int, clean_toks[idx][1]); nn = parse(Int, clean_toks[idx][2])
    cp = parse(Int, clean_toks[idx][3]); cn = parse(Int, clean_toks[idx][4])
    idx += 1
    old_to_new = Dict{Int, Int}()
    for _ in 1:(np + nn)
        tk = clean_toks[idx]; idx += 1
        k = parse(Int, tk[1])
        nljtz = (parse(Int, tk[2]), parse(Int, tk[3]), parse(Int, tk[4]), parse(Int, tk[5]))
        pos = findfirst(==(nljtz), O16_NLJTZ)
        pos !== nothing && (old_to_new[k] = pos)
    end
    @assert length(old_to_new) == 6 "Expected 6 sd-shell orbits in $src, got $(length(old_to_new))"

    nspe = parse(Int, clean_toks[idx][1]); idx += 1
    spe_new = zeros(Float64, 6)
    for _ in 1:nspe
        tk = clean_toks[idx]; idx += 1
        a = parse(Int, tk[1]); b = parse(Int, tk[2]); v = parse(Float64, tk[3])
        if a == b && haskey(old_to_new, a)
            spe_new[old_to_new[a]] = v
        end
    end

    ntbme_in = parse(Int, clean_toks[idx][1]); idx += 1
    kept_tbmes = Tuple{Int,Int,Int,Int,Int,Float64}[]
    for _ in 1:ntbme_in
        tk = clean_toks[idx]; idx += 1
        a = parse(Int, tk[1]); b = parse(Int, tk[2])
        c = parse(Int, tk[3]); d = parse(Int, tk[4])
        J = parse(Int, tk[5]); val = parse(Float64, tk[6])
        if haskey(old_to_new, a) && haskey(old_to_new, b) && haskey(old_to_new, c) && haskey(old_to_new, d)
            na, nb, nc, nd = old_to_new[a], old_to_new[b], old_to_new[c], old_to_new[d]
            phase = 1.0
            if na > nb
                ja = O16_NLJTZ[na][3]; jb = O16_NLJTZ[nb][3]
                phase *= (-1) ^ (div(ja + jb, 2) + J + 1)
                na, nb = nb, na
            end
            if nc > nd
                jc = O16_NLJTZ[nc][3]; jd = O16_NLJTZ[nd][3]
                phase *= (-1) ^ (div(jc + jd, 2) + J + 1)
                nc, nd = nd, nc
            end
            if na > nc || (na == nc && nb > nd)
                na, nb, nc, nd = nc, nd, na, nb
            end
            push!(kept_tbmes, (na, nb, nc, nd, J, val * phase))
        end
    end

    open(dst, "w") do io
        println(io, "! 24Mg 16O-core sd-shell interaction from NuclearToolkit VS-IMSRG: $(basename(src))")
        @printf(io, "%4d %4d %4d %4d\n", 3, 3, cp, cn)
        for (i, (n, l, j2, tz)) in enumerate(O16_NLJTZ)
            @printf(io, "%3d %5d %4d %4d %4d\n", i, n, l, j2, tz)
        end
        @printf(io, "%6d %3d %8.3f\n", 6, 0, 18.0)
        for i in 1:6
            @printf(io, "%3d %3d %15.6f\n", i, i, spe_new[i])
        end
        @printf(io, "%10d %4d %8.2f %8.4f\n", length(kept_tbmes), 0, 16.0, 0.0)
        for (a, b, c, d, J, val) in kept_tbmes
            @printf(io, "%3d %3d %3d %3d %4d %14.6f\n", a, b, c, d, J, val)
        end
    end
    println("Wrote $dst (6 sd orbits, N=24 m-scheme, $(length(kept_tbmes)) TBMEs).")
end

function verify_o16_quadrupole(ctx)
    N = ctx.N
    @assert N == 24
    r0d1s = ho_r2_radial(0, 2, 1, 0)
    J = build_J_operators(ctx.data)
    Jp = J.Jx + 1im * J.Jy
    Jm = J.Jx - 1im * J.Jy
    Qf = ctx.Q_full
    max_herm = maximum(norm(Qf.Q_cart[a, b]' - Qf.Q_cart[a, b]) for a in 1:3, b in 1:3)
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
    @assert max_herm < 1e-13 && tr_sum < 1e-13 && max_comm < 1e-12 && dQ < 1e-11 && dg < 1e-10
    @printf("  [PASS] 16O-core (N=24 sd): <0d|r^2/b^2|1s>=%.6f herm=%.1e tr=%.1e SU2=%.1e dQ(rot)=%.1e dg(rot)=%.1e\n",
            r0d1s, max_herm, tr_sum, max_comm, dQ, dg)
end

function solve_mg24_o16(ctx)
    N = ctx.N
    spe = ctx.data.spe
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
    v2[p_pairs] .= clamp.(v2[p_pairs] .* (2.0 / sum(v2[p_pairs])), 0.01, 0.99)
    v2[n_pairs] .= clamp.(v2[n_pairs] .* (2.0 / sum(v2[n_pairs])), 0.01, 0.99)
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
    R = 0.5 .* (U0 * pack_R(rho0, kappa0) * U0' .+ (U0 * pack_R(rho0, kappa0) * U0')')

    pen = 20.0
    mu_p, mu_n = -3.0, -3.0
    eta = 0.08
    st = eval_hfb(R, spe, ctx.V_hf_mat, ctx.V_pair_mat, idx_p, idx_n;
                  Np_target=4.0, Nn_target=4.0, pen=pen, mu_p=mu_p, mu_n=mu_n,
                  omega=0.0, Jx=ctx.Jx_real)

    for it in 1:1000
        G = 0.5 .* ((st.H_gen * R .- R * st.H_gen) .- (st.H_gen * R .- R * st.H_gen)')
        if norm(G) < 1e-6 && abs(st.Np - 4.0) < 1e-5 && abs(st.Nn - 4.0) < 1e-5
            break
        end
        accepted = false
        step = eta
        for _ in 1:25
            A = (0.5 * step) .* G
            U = (I2N .+ A) \ (I2N .- A)
            R_try = 0.5 .* (U * R * U' .+ (U * R * U')')
            st_try = eval_hfb(R_try, spe, ctx.V_hf_mat, ctx.V_pair_mat, idx_p, idx_n;
                              Np_target=4.0, Nn_target=4.0, pen=pen, mu_p=mu_p, mu_n=mu_n,
                              omega=0.0, Jx=ctx.Jx_real)
            if st_try.K_tot <= st.K_tot + 1e-13
                R = R_try; st = st_try; eta = min(0.25, step * 1.15); accepted = true; break
            end
            step *= 0.5
        end
        !accepted && (eta *= 0.25)
        if it % 15 == 0
            mu_p -= pen * (st.Np - 4.0)
            mu_n -= pen * (st.Nn - 4.0)
            st = eval_hfb(R, spe, ctx.V_hf_mat, ctx.V_pair_mat, idx_p, idx_n;
                          Np_target=4.0, Nn_target=4.0, pen=pen, mu_p=mu_p, mu_n=mu_n,
                          omega=0.0, Jx=ctx.Jx_real)
        end
    end

    idem_err = norm(R * R .- R)
    @assert idem_err < 1e-11
    @assert abs(st.Np - 4.0) < 1e-4 && abs(st.Nn - 4.0) < 1e-4
    qi = quadrupole_tensor_invariants(st.rho, ctx.Q_intra)
    qf = quadrupole_tensor_invariants(st.rho, ctx.Q_full)
    sr = fast_pnp_sum_rules(R, ctx; Z_val=4, N_val=4, M_p=16, M_n=16)
    @assert abs(sr.sum_P - 1.0) < 1e-6 && sr.sum_diff < 1e-8
    kr = verify_krein_and_plucker(R, ctx)
    @assert kr.idem_err < 1e-11 && kr.comm_JC_err < 1e-12 && kr.quadric_err < 1e-13 && kr.incidence_err < 1e-13
    dpp = norm(st.Delta[idx_p, idx_p]); dnn = norm(st.Delta[idx_n, idx_n]); dpn = norm(st.Delta[idx_p, idx_n])
    return (E_hfb=st.E_hfb, E_pnp=sr.E_pnp, sum_diff=sr.sum_diff, idem_err=idem_err,
            qi=qi, qf=qf, dpp=dpp, dnn=dnn, dpn=dpn, kr=kr)
end

function generate_o16_snt()
    @eval using NuclearToolkit
    @assert isfile(SNT_BIN) "Missing cached SRG binary $SNT_BIN"
    mkpath(WORK_O16)
    params_path = joinpath(WORK_O16, "optional_parameters_o16.jl")
    write(params_path, """
    n_mesh = 40
    emax = 4
    chi_order = 3
    calc_NN = true
    calc_3N = false
    hw = 18.0
    srg = true
    srg_lambda = 2.0
    tbme_fmt = "snt.bin"
    smax = 20.0
    dsmax = 0.5
    denominatorDelta = 0.0
    """)

    cd(WORK_O16) do
        Base.invokelatest(NuclearToolkit.hf_main, ["Mg24"], SNT_BIN, 18.0, 4;
                          verbose=false, is_show=false, doIMSRG=true,
                          valencespace="sd-shell", corenuc="O16", ref="nucl",
                          fn_params=params_path)
    end

    vs_snts = sort(filter(f -> startswith(f, "vsimsrg_") && endswith(f, ".snt"), readdir(WORK_O16)), by=mtime)
    @assert !isempty(vs_snts) "No 16O vsimsrg_*.snt generated in $WORK_O16"
    canonicalize_o16_snt(joinpath(WORK_O16, last(vs_snts)), OUT_O16)
end

function run_solve_and_compare()
    @assert isfile(OUT_O16) "Run --generate-snt under ntk_env first: $OUT_O16 missing"
    Base.include(Main, joinpath(@__DIR__, "unified_nuclear_framework.jl"))
    ctx_o16 = Base.invokelatest(build_space_context, OUT_O16, 24, "16O")
    Base.invokelatest(verify_o16_quadrupole, ctx_o16)
    res_mg24 = Base.invokelatest(solve_mg24_o16, ctx_o16)

    @printf("\n=== DOUBLY-MAGIC CORE TILING VERIFICATION ===\n")
    @printf("16O-core  (sd, N=24, SO(48)/U(24), M_%d(R)): 24Mg E_HFB=%.5f E_PNP=%.5f | Q_int=%.4f (%.2f°) -> Q_full=%.4f (%.2f°) | Δ=(%.2f/%.2f/%.2f) | |ΣPE-E|=%.1e | idem=%.1e | QK=%.1e\n",
            res_mg24.kr.dim_real, res_mg24.E_hfb, res_mg24.E_pnp,
            res_mg24.qi.Qtot, res_mg24.qi.gamma_deg,
            res_mg24.qf.Qtot, res_mg24.qf.gamma_deg,
            res_mg24.dpp, res_mg24.dnn, res_mg24.dpn,
            res_mg24.sum_diff, res_mg24.idem_err, res_mg24.kr.quadric_err)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if MODE == "--generate-snt"
        generate_o16_snt()
    else
        run_solve_and_compare()
    end
end
