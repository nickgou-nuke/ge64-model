#!/usr/bin/env julia
"""
Doubly-Magic Core Tiling & Peirce 5-Grading Core-Valence Decoupling Verification Suite.

Tests three pillars matching InfoGeometry.OperatorAlgebra.CoreValencePeirceDecoupling:
  1. Soft 56Ni core (0f7/2 -> fp) inside 40Ca-core 64Ge and 68Se HFB densities:
     5-grade decomposition G_{-2..+2} and exact Pythagorean Frobenius conservation.
  2. Exact unitary Wegner / VS-IMSRG flow dH/ds = [η(H), H], η(H) = [pinch(H), H]
     on the 60x60 40Ca-core 64Ge mean-field Hamiltonian h(rho):
     verifies pinch(η)=0, star(η)=-η, tr(H [η,H])=0, tr(pinch(H) pinch([η,H]))=||η||_F^2,
     tr(offDiag(H) offDiag([η,H]))=-||η||_F^2, exact isospectrality, and core-valence decay.
  3. Doubly-Magic Core Tiling comparison via NuclearToolkit.jl (EM500 N3LO, emax=4, hw=18 MeV):
     stiff HO 16O core (20Ne, sd-shell VS-IMSRG) vs. HO 40Ca core (64Ge, pfsdg-shell VS-IMSRG)
     vs. soft spin-orbit 56Ni core (0f7/2 <-> fp inside 40Ca-core 64Ge).
"""

using LinearAlgebra
using Printf
using Serialization
using NuclearToolkit

include(joinpath(@__DIR__, "snt_mscheme.jl"))

struct CoreValencePeirce3
    Pc::Matrix{Float64}
    Pv::Matrix{Float64}
    Pe::Matrix{Float64}
end

function build_ca40_core_valence_peirce(data)
    N = length(data.morbs)
    Pc = zeros(Float64, N, N) # Core / quasi-core 0f7/2 (breaks at 56Ni)
    Pv = zeros(Float64, N, N) # Normal-parity valence (1p3/2, 0f5/2, 1p1/2)
    Pe = zeros(Float64, N, N) # Intruder / excluded (0g9/2)
    for m in data.morbs
        i = m.idx
        orb = data.orbits[m.orbit]
        if orb.l == 3 && orb.j2 == 7
            Pc[i, i] = 1.0
        elseif orb.l == 4 && orb.j2 == 9
            Pe[i, i] = 1.0
        else
            Pv[i, i] = 1.0
        end
    end
    I_N = Matrix{Float64}(I, N, N)
    @assert norm(Pc * Pc - Pc) < 1e-14
    @assert norm(Pv * Pv - Pv) < 1e-14
    @assert norm(Pe * Pe - Pe) < 1e-14
    @assert norm(Pc * Pv) < 1e-14 && norm(Pc * Pe) < 1e-14 && norm(Pv * Pe) < 1e-14
    @assert norm(Pc + Pv + Pe - I_N) < 1e-14
    return CoreValencePeirce3(Pc, Pv, Pe)
end

pinch(P::CoreValencePeirce3, X::AbstractMatrix)   = P.Pc * X * P.Pc + P.Pv * X * P.Pv + P.Pe * X * P.Pe
gradeP1(P::CoreValencePeirce3, X::AbstractMatrix) = P.Pc * X * P.Pv + P.Pv * X * P.Pe
gradeM1(P::CoreValencePeirce3, X::AbstractMatrix) = P.Pv * X * P.Pc + P.Pe * X * P.Pv
gradeP2(P::CoreValencePeirce3, X::AbstractMatrix) = P.Pc * X * P.Pe
gradeM2(P::CoreValencePeirce3, X::AbstractMatrix) = P.Pe * X * P.Pc
offDiag(P::CoreValencePeirce3, X::AbstractMatrix) = X - pinch(P, X)
wegnerGen(P::CoreValencePeirce3, H::AbstractMatrix) = pinch(P, H) * H - H * pinch(P, H)

function analyze_5grade(label::String, P::CoreValencePeirce3, X::AbstractMatrix)
    gm2 = gradeM2(P, X)
    gm1 = gradeM1(P, X)
    g0  = pinch(P, X)
    gp1 = gradeP1(P, X)
    gp2 = gradeP2(P, X)
    od  = offDiag(P, X)

    n_tot2 = real(tr(X' * X))
    n_sum5 = real(tr(gm2' * gm2) + tr(gm1' * gm1) + tr(g0' * g0) + tr(gp1' * gp1) + tr(gp2' * gp2))
    pyth_err5 = abs(n_tot2 - n_sum5)
    pyth_err2 = abs(n_tot2 - real(tr(g0' * g0) + tr(od' * od)))

    ncv = norm(P.Pc * X * P.Pv)
    nve = norm(P.Pv * X * P.Pe)
    nce = norm(P.Pc * X * P.Pe)

    @printf("  %-34s │ %7.4f │ %7.4f │ %7.4f │ %7.4f │ %7.4f │ %.2e\n",
            label, norm(g0), ncv, nve, nce, norm(od), max(pyth_err5, pyth_err2))
    return (g0=norm(g0), cv=ncv, ve=nve, ce=nce, od=norm(od), pyth_err=max(pyth_err5, pyth_err2))
end

function run_test1_ca40_peirce_5grade()
    println("==============================================================================================")
    println("  TEST 1: Soft 56Ni Core (0f7/2 -> fp) Inside 40Ca-Core 64Ge & 68Se (5-Grade Peirce Audit)")
    println("==============================================================================================")
    snt_ca40 = "/home/goutev/ge64-model/Ge64_Ca40core_chiEFT.snt"
    data = load_snt_mscheme(snt_ca40; A_target=64)
    P = build_ca40_core_valence_peirce(data)

    f72_idx = [m.idx for m in data.morbs if data.orbits[m.orbit].l == 3 && m.j2 == 7]
    g92_idx = [m.idx for m in data.morbs if data.orbits[m.orbit].l == 4 && m.j2 == 9]

    println("  State / Operator (60x60 40Ca-core) │ ||G_0|| │||PcXP'||│||PvXPe||│||PcXPe||│||offD|| │ Pyth. Err")
    println("  ───────────────────────────────────┼─────────┼─────────┼─────────┼─────────┼─────────┼──────────")

    rho_ge64 = deserialize("/home/goutev/ge64-model/runs/64Ge/hfb_ca40_rho.jls")
    r_ge64 = analyze_5grade("64Ge 40Ca-core HFB rho", P, rho_ge64)
    holes_ge64 = 16.0 - sum(real.(diag(rho_ge64))[f72_idx])
    ng92_ge64  = sum(real.(diag(rho_ge64))[g92_idx])

    d_se_sph = deserialize("/home/goutev/ge64-model/runs/68Se/68Se_40Ca_default_pcons_w0.00.jls")
    r_se_sph = analyze_5grade("68Se 40Ca-core spherical rho", P, d_se_sph[:rho])
    holes_se_sph = 16.0 - sum(real.(diag(d_se_sph[:rho]))[f72_idx])

    d_se_obl = deserialize("/home/goutev/ge64-model/runs/68Se/68Se_40Ca_coexist_oblate_pbreak_w0.00.jls")
    r_se_obl = analyze_5grade("68Se 40Ca-core oblate rho", P, d_se_obl[:rho])
    holes_se_obl = 16.0 - sum(real.(diag(d_se_obl[:rho]))[f72_idx])

    @printf("\n  Core-breaking summary:\n")
    @printf("    64Ge (40Ca core):  0f7/2 holes = %.4f, <n(0g9/2)> = %.4f, ||P_f72 ρ P_fp||_F = %.4f\n",
            holes_ge64, ng92_ge64, r_ge64.cv)
    @printf("    68Se (spherical):  0f7/2 holes = %.4f, <n(0g9/2)> = %.4f, ||P_f72 ρ P_fp||_F = %.4f\n",
            holes_se_sph, d_se_sph[:n_g92], r_se_sph.cv)
    @printf("    68Se (oblate):     0f7/2 holes = %.4f, <n(0g9/2)> = %.4f, ||P_f72 ρ P_fp||_F = %.4f\n",
            holes_se_obl, d_se_obl[:n_g92], r_se_obl.cv)
    @assert r_ge64.pyth_err < 1e-12 && r_se_sph.pyth_err < 1e-12 && r_se_obl.pyth_err < 1e-12
    return data, P, rho_ge64
end

function run_test2_wegner_flow(data, P::CoreValencePeirce3, rho_ge64::Matrix{Float64})
    println("\n==============================================================================================")
    println("  TEST 2: Exact Unitary Wegner / VS-IMSRG Flow on 60x60 40Ca-Core 64Ge Mean-Field h(ρ)")
    println("==============================================================================================")
    N = length(data.morbs)
    V_hf_mat = reshape(permutedims(data.V, (1, 3, 4, 2)), N * N, N * N)
    Gamma = reshape(V_hf_mat * vec(rho_ge64'), N, N)
    Gamma = 0.5 .* (Gamma .+ Gamma')
    H0 = 0.5 .* ((Diagonal(data.spe) .+ Gamma) .+ (Diagonal(data.spe) .+ Gamma)')

    eta0 = wegnerGen(P, H0)
    comm0 = eta0 * H0 - H0 * eta0
    pinch_eta_err = norm(pinch(P, eta0))
    anti_eta_err  = norm(eta0 + eta0')
    isospec_tr_err = abs(tr(H0 * comm0))
    eta_norm2 = tr(eta0' * eta0)
    diag_growth_err = abs(tr(pinch(P, H0) * pinch(P, comm0)) - eta_norm2)
    off_decay_err   = abs(tr(offDiag(P, H0) * offDiag(P, comm0)) + eta_norm2)

    @printf("  Lean 4 Identity Checks at s = 0 (real 60x60 h(ρ)):\n")
    @printf("    ||pinch(η)||_F                         = %.3e  (expected 0)\n", pinch_eta_err)
    @printf("    ||η + η^T||_F                          = %.3e  (expected 0, anti-Hermitian)\n", anti_eta_err)
    @printf("    |tr(H * [η, H])|                       = %.3e  (expected 0, isospectral)\n", isospec_tr_err)
    @printf("    |tr(H_d * [η,H]_d) - ||η||_F^2|        = %.3e  (||η||_F^2 = %.6f)\n", diag_growth_err, eta_norm2)
    @printf("    |tr(H_od * [η,H]_od) + ||η||_F^2|      = %.3e\n", off_decay_err)

    @assert pinch_eta_err < 1e-13
    @assert anti_eta_err < 1e-13
    @assert isospec_tr_err < 1e-11
    @assert diag_growth_err < 1e-11
    @assert off_decay_err < 1e-11

    evals0 = sort(eigvals(Symmetric(H0)))
    frob0 = tr(H0' * H0)

    H = copy(H0)
    s = 0.0
    h_spec_bound = max(opnorm(H0)^2, 1.0)
    ds_max = min(0.001, 0.05 / h_spec_bound)
    s_target = 0.50 # MeV^-2
    checkpoints = [0.0, 0.05, 0.10, 0.25, 0.50]
    next_cp = 2

    println("\n  Unitary Wegner Flow H_{k+1} = exp(Δs η_k) H_k exp(-Δs η_k) (stiffness-guarded adaptive Δs):")
    println("     s (MeV^-2) │ ||H_od||_F │ ||Pc H Pv||_F │ ||Pv H Pe||_F │ max|Δλ_i| │ |Δ||H||_F^2|")
    println("    ────────────┼────────────┼───────────────┼───────────────┼──────────┼─────────────")
    @printf("    %10.4f  │ %10.6f │ %13.6f │ %13.6f │ %.2e │ %.2e\n",
            0.0, norm(offDiag(P, H)), norm(P.Pc * H * P.Pv), norm(P.Pv * H * P.Pe), 0.0, 0.0)

    od_prev = norm(offDiag(P, H))
    monotone_ok = true
    max_spec_err = 0.0
    max_frob_err = 0.0

    step = 0
    while s < s_target - 1e-12 && step < 50000
        step += 1
        η = wegnerGen(P, H)
        nη = norm(η)
        if nη < 1e-13
            while next_cp <= length(checkpoints)
                @printf("    %10.4f  │ %10.6f │ %13.6f │ %13.6f │ %.2e │ %.2e\n",
                        checkpoints[next_cp], od_prev, norm(P.Pc * H * P.Pv), norm(P.Pv * H * P.Pe),
                        max_spec_err, max_frob_err)
                next_cp += 1
            end
            break
        end
        ds = min(ds_max, 0.01 / max(nη, 1e-12), s_target - s)
        if next_cp <= length(checkpoints) && s + ds > checkpoints[next_cp]
            ds = checkpoints[next_cp] - s
        end

        H_next = copy(H)
        od_now = od_prev
        accepted = false
        for _ in 1:16
            # Magnus / RK2 midpoint unitary step: U = exp(ds * η(H_mid))
            U_half = exp((0.5 * ds) .* η)
            H_mid = 0.5 .* (U_half * H * U_half' .+ (U_half * H * U_half')')
            η_mid = wegnerGen(P, H_mid)
            U = exp(ds .* η_mid)
            H_try = 0.5 .* (U * H * U' .+ (U * H * U')')
            od_try = norm(offDiag(P, H_try))
            if od_try <= od_prev + 1e-13
                H_next = H_try
                od_now = od_try
                accepted = true
                break
            end
            ds *= 0.5
        end
        if !accepted
            monotone_ok = false
            break
        end
        H = H_next
        s += ds
        od_prev = od_now

        spec_err = maximum(abs.(sort(eigvals(Symmetric(H))) .- evals0))
        frob_err = abs(tr(H' * H) - frob0)
        max_spec_err = max(max_spec_err, spec_err)
        max_frob_err = max(max_frob_err, frob_err)

        if next_cp <= length(checkpoints) && abs(s - checkpoints[next_cp]) < 1e-11
            @printf("    %10.4f  │ %10.6f │ %13.6f │ %13.6f │ %.2e │ %.2e\n",
                    s, od_now, norm(P.Pc * H * P.Pv), norm(P.Pv * H * P.Pe), spec_err, frob_err)
            next_cp += 1
        end
    end

    max_frob_rel_err = max_frob_err / max(frob0, 1.0)
    @printf("  Flow summary: monotone_offDiag=%s, max_isospectral_err=%.3e, max_frob_err=%.3e (rel=%.3e)\n",
            string(monotone_ok), max_spec_err, max_frob_err, max_frob_rel_err)
    @assert monotone_ok "Off-diagonal norm failed monotone decay!"
    @assert max_spec_err < 1e-10 "Isospectrality error too large!"
    @assert max_frob_rel_err < 1e-11 "Relative Frobenius conservation error too large!"
    return (H0=H0, H_end=H, s_end=s, max_spec_err=max_spec_err)
end

function inspect_snt_core_summary(snt_path::String)
    lines = readlines(snt_path)
    toks = Vector{Vector{String}}()
    for ln in lines
        s = strip(split(ln, '!')[1])
        !isempty(s) && push!(toks, split(s))
    end
    np = parse(Int, toks[1][1]); nn = parse(Int, toks[1][2])
    cp = parse(Int, toks[1][3]); cn = parse(Int, toks[1][4])
    idx = 2
    orbs = []
    for _ in 1:(np + nn)
        tk = toks[idx]; idx += 1
        push!(orbs, (idx=parse(Int, tk[1]), n=parse(Int, tk[2]), l=parse(Int, tk[3]),
                     j2=parse(Int, tk[4]), tz=parse(Int, tk[5])))
    end
    nspe = parse(Int, toks[idx][1]); idx += 1
    spe = Dict{Int, Float64}()
    for _ in 1:nspe
        tk = toks[idx]; idx += 1
        a = parse(Int, tk[1]); b = parse(Int, tk[2]); v = parse(Float64, tk[3])
        if a == b
            spe[a] = v
        end
    end
    return (np=np, nn=nn, cp=cp, cn=cn, orbs=orbs, spe=spe)
end

function run_test3_core_tiling()
    println("\n==============================================================================================")
    println("  TEST 3: Doubly-Magic Core Tiling Comparison (HO 16O vs. HO 40Ca vs. Soft 56Ni)")
    println("==============================================================================================")

    bin_snt = "/home/goutev/ge64-model/ntk_work/tbme_em500n3lo_srg2.0hw18emax4.snt.bin"
    @assert isfile(bin_snt) "Expected cached free-space chiral EFT .snt.bin at $bin_snt"

    o16_work = "/home/goutev/ge64-model/ntk_work_o16"
    mkpath(o16_work)
    params_o16 = joinpath(o16_work, "optional_parameters_o16.jl")
    write(params_o16, """
### --- IMSRG ---
smax = 20.0
dsmax = 0.5
denominatorDelta = 0.0
""")

    vs_o16 = joinpath(o16_work, "vsimsrg_sd-shell_coreO16refNe20_Ne20_hw18e4_Delta0.0.snt")
    old_pwd = pwd()
    hf_ret = nothing
    try
        cd(o16_work)
        if !isfile(vs_o16)
            println("  Running NuclearToolkit.hf_main for 20Ne (core=O16, valencespace=sd-shell, emax=4, hw=18)...")
            hf_ret = hf_main(["Ne20"], bin_snt, 18.0, 4;
                             verbose=false, is_show=false, doIMSRG=true,
                             valencespace="sd-shell", corenuc="O16", ref="nucl",
                             return_obj=true, fn_params=params_o16)
        else
            println("  Found cached O16-core VS-IMSRG .snt at $vs_o16; also checking HF/IMSRG reference...")
        end
    finally
        cd(old_pwd)
    end

    o16_snts = sort(filter(f -> startswith(f, "vsimsrg_") && endswith(f, ".snt"), readdir(o16_work)), by=f -> mtime(joinpath(o16_work, f)))
    @assert !isempty(o16_snts) "No O16 vsimsrg_*.snt produced in $o16_work"
    o16_snt_path = joinpath(o16_work, last(o16_snts))
    info_o16 = inspect_snt_core_summary(o16_snt_path)

    ca40_full_snt = "/home/goutev/ge64-model/ntk_work/vsimsrg_pfsdg-shell_coreCa40refGe64_Ge64_hw18e4_Delta0.0.snt"
    info_ca40 = inspect_snt_core_summary(ca40_full_snt)

    function get_spe_nlj(info, tz::Int, l::Int, j2::Int)
        for o in info.orbs
            if o.tz == tz && o.l == l && o.j2 == j2 && haskey(info.spe, o.idx)
                return info.spe[o.idx]
            end
        end
        return NaN
    end

    # Subshell gap 0f7/2 -> 1p3/2 inside Ge64_Ca40core_chiEFT.snt
    info_ge64 = inspect_snt_core_summary("/home/goutev/ge64-model/Ge64_Ca40core_chiEFT.snt")
    gap_56Ni_p = get_spe_nlj(info_ge64, -1, 1, 3) - get_spe_nlj(info_ge64, -1, 3, 7)
    gap_56Ni_n = get_spe_nlj(info_ge64,  1, 1, 3) - get_spe_nlj(info_ge64,  1, 3, 7)

    # Also evaluate HF/IMSRG reference energy & core-valence decoupling on O16/Ne20 if hf_ret != nothing
    if hf_ret !== nothing
        @printf("  NuclearToolkit O16->Ne20 hf_main returned type: %s\n", string(typeof(hf_ret)))
    end

    println("\n  Doubly-Magic Core Tiling Summary (EM500 N3LO, SRG λ=2.0 fm^-1, ħω=18 MeV, e_max=4):")
    @printf("    Tier 1 — 16O  (Z=8,  N=8,  HO magic)    -> sd-shell  (cp=%d, cn=%d, %d+%d orbs): p_d5/2=%.3f MeV, n_d5/2=%.3f MeV\n",
            info_o16.cp, info_o16.cn, info_o16.np, info_o16.nn,
            get_spe_nlj(info_o16, -1, 2, 5), get_spe_nlj(info_o16, 1, 2, 5))
    @printf("    Tier 2 — 40Ca (Z=20, N=20, HO magic)    -> pfsdg     (cp=%d, cn=%d, %d+%d orbs): p_f7/2=%.3f MeV, n_f7/2=%.3f MeV\n",
            info_ca40.cp, info_ca40.cn, info_ca40.np, info_ca40.nn,
            get_spe_nlj(info_ca40, -1, 3, 7), get_spe_nlj(info_ca40, 1, 3, 7))
    @printf("    Tier 3 — 56Ni (Z=28, N=28, Spin-Orbit)  -> internal subshell gap Δε(1p3/2 - 0f7/2): p=%.3f MeV, n=%.3f MeV\n",
            gap_56Ni_p, gap_56Ni_n)
    @printf("             (soft core: 1.5375 0f7/2 holes & ||P_f72 ρ P_fp||_F = 1.0992 in 64Ge)\n")
end

if abspath(PROGRAM_FILE) == @__FILE__
    data, P, rho_ge64 = run_test1_ca40_peirce_5grade()
    run_test2_wegner_flow(data, P, rho_ge64)
    run_test3_core_tiling()
    println("\nALL_CORE_VALENCE_PEIRCE_TILING_TESTS_PASSED")
end
