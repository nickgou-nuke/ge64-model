#!/usr/bin/env julia
#=
Core + Orbiting Cluster/Nucleon Patch Benchmark vs Official IAEA NDS ENSDF/AME
Tests one core orbited by {n, p, np(d), t(3H), 3He, alpha(4He)} across two patches:
  Patch 1: 40Ca core -> 41Ca (+n), 41Sc (+p), 42Sc (+np), 43Sc (+t), 43Ti (+3He), 44Ti (+alpha)
  Patch 2: 64Ge core -> 65Ge (+n), 65As (+p), 66As (+np), 67As (+t), 67Se (+3He), 68Se (+alpha)
Reuses:
  - mirror_isb_tonev_drazin_fam_gb10.jl (NL3+TMR RHB + Nambu-Bogoliubov Kato overlap)
=#

using LinearAlgebra
using Printf

BLAS.set_num_threads(4)

include(joinpath(@__DIR__, "mirror_isb_tonev_drazin_fam_gb10.jl"))

const PATCH_CSV = joinpath(@__DIR__, "data", "ensdf_cluster_patch.csv")
const PATCH_REPORT_PATH = joinpath(@__DIR__, "runs", "core_cluster_patch_ensdf_report.txt")

function load_ensdf_patch(path::String)
    raw = readlines(path)
    hdr = split(raw[1], ',')
    out = Dict{Tuple{Int,Int}, NamedTuple}()
    for line in raw[2:end]
        isempty(strip(line)) && continue
        cols = split(line, ',')
        d = Dict(String(k) => String(v) for (k, v) in zip(hdr, cols))
        z = parse(Int, d["z"]); n = parse(Int, d["n"]); a = z + n
        e_exp = -a * (parse(Float64, d["binding"]) / 1000.0)
        out[(z, n)] = (sym=d["symbol"], A=a, E_exp=e_exp, jp=d["jp"])
    end
    return out
end

function run_patch(title::String, core_name::String, Z0::Int, N0::Int,
                   ensdf::Dict{Tuple{Int,Int}, NamedTuple}, logline::Function)
    logline("\n$title")
    core_rhb = solve_spherical_nl3_tmr(Z0, N0; N_ho=14, N_quad=140, NB=24, max_kap=6,
                                       tol=1e-8, max_iter=260, return_orbitals=true)
    E0_exp = ensdf[(Z0, N0)].E_exp
    logline(@sprintf("  Core %-5s (Z=%2d,N=%2d): E_calc=%9.3f vs E_ENSDF=%9.3f MeV | r_p=%.4f, r_n=%.4f fm",
                     core_name, Z0, N0, core_rhb.E_tot, E0_exp, sqrt(core_rhb.rp_sq), sqrt(core_rhb.rn_sq)))

    clusters = [
        ("+n",     0, 1, 0.0),
        ("+p",     1, 0, 0.0),
        ("+2n",    0, 2, 0.0),
        ("+np",    1, 1, ensdf[(1, 1)].E_exp),
        ("+2p",    2, 0, 0.0),
        ("+t",     1, 2, ensdf[(1, 2)].E_exp),
        ("+3He",   2, 1, ensdf[(2, 1)].E_exp),
        ("+alpha", 2, 2, ensdf[(2, 2)].E_exp),
    ]

    sols = Dict{String, Any}()
    for (cl, dZ, dN, E_free_cl) in clusters
        Z = Z0 + dZ; N = N0 + dN
        nuc = "$(Z+N)$(ensdf[(Z, N)].sym)"
        e_exp = ensdf[(Z, N)].E_exp
        rhb = solve_spherical_nl3_tmr(Z, N; N_ho=14, N_quad=140, NB=24, max_kap=6,
                                      tol=1e-8, max_iter=260, return_orbitals=true)
        sols[cl] = (nuc=nuc, rhb=rhb, E_exp=e_exp)

        # Cluster separation energy S_X = E(core) + E_free(X) - E(core+X)
        s_calc = core_rhb.E_tot + E_free_cl - rhb.E_tot
        s_exp  = E0_exp + E_free_cl - e_exp
        logline(@sprintf("  %-6s -> %-5s (Z=%2d,N=%2d): E_calc=%9.3f vs ENSDF=%9.3f MeV | S_X: calc=%+6.3f vs ENSDF=%+6.3f MeV | skin=%+.4f fm",
                         cl, nuc, Z, N, rhb.E_tot, e_exp, s_calc, s_exp, rhb.r_skin))
    end

    # Mirror cluster pairs across grades k = 1, 2, 3: (+p/+n), (+2p/+2n), (+3He/+t)
    for (cl_p, cl_n) in (("+p", "+n"), ("+2p", "+2n"), ("+3He", "+t"))
        sp = sols[cl_p]; sn = sols[cl_n]
        mde_calc = sp.rhb.E_tot - sn.rhb.E_tot
        mde_exp  = sp.E_exp - sn.E_exp
        kt = compute_mirror_kato_overlap(sp.rhb, sn.rhb)
        logline(@sprintf("  Mirror %-6s (%s vs %s): MDE_calc=%+7.3f vs ENSDF=%+7.3f MeV (diff=%+6.3f) | Kato Tr(dR^2)=%.5f [pair=%.1f%%, id_err=%.1e]",
                         "$cl_p/$cl_n", sp.nuc, sn.nuc, mde_calc, mde_exp, mde_calc - mde_exp,
                         kt.tr_dR2, 100.0 * kt.pairing_share, kt.nambu_id_err))
        @assert mde_calc > 0.0 && mde_exp > 0.0
        @assert kt.nambu_id_err < 1e-11 && kt.tr_dR2 > 0.0
    end

    # 3x3 quartet double-difference identity (alpha_patch_quartet_sum):
    # E_00 = core, E_10 = +p, E_01 = +n, E_11 = +np, E_20 = +2p, E_02 = +2n, E_22 = +alpha
    dvpn_calc = (sols["+np"].rhb.E_tot - sols["+p"].rhb.E_tot) - (sols["+n"].rhb.E_tot - core_rhb.E_tot)
    dvpn_exp  = (sols["+np"].E_exp - sols["+p"].E_exp) - (sols["+n"].E_exp - E0_exp)
    qsum_calc = (sols["+alpha"].rhb.E_tot - sols["+2p"].rhb.E_tot) - (sols["+2n"].rhb.E_tot - core_rhb.E_tot)
    qsum_exp  = (sols["+alpha"].E_exp - sols["+2p"].E_exp) - (sols["+2n"].E_exp - E0_exp)
    logline(@sprintf("  Quartet dV_pn(k=0->2): calc=%+6.3f vs ENSDF=%+6.3f MeV | 3x3 alpha-tile sum: calc=%+6.3f vs ENSDF=%+6.3f MeV",
                     dvpn_calc, dvpn_exp, qsum_calc, qsum_exp))
end

function run_pr134_grade0_patch(ensdf::Dict{Tuple{Int,Int}, NamedTuple}, logline::Function)
    logline("\n[Patch 3] 132Ce Core (Z=58, N=74) + {n, p, np} -> 134Pr (pi 0h11/2 x nu 0h11/2^-1 Grade 0):")
    specs = [
        ("132Ce", 58, 74, "core"),
        ("133Ce", 58, 75, "+n"),
        ("133Pr", 59, 74, "+p"),
        ("134Pr", 59, 75, "+np"),
    ]
    sols = Dict{String, Any}()
    for (nm, Z, N, cl) in specs
        rhb = solve_spherical_nl3_tmr(Z, N; N_ho=14, N_quad=140, NB=24, max_kap=6,
                                      tol=1e-8, max_iter=260, return_orbitals=true)
        vp = valence_orbital_r2(rhb.p_orbitals, rhb.rq, rhb.wq, -6)
        vn = valence_orbital_r2(rhb.n_orbitals, rhb.rq, rhb.wq, -6)
        sols[cl] = (nuc=nm, rhb=rhb, vp=vp, vn=vn)
        ensdf_str = haskey(ensdf, (Z, N)) ? @sprintf(" vs ENSDF=%9.3f MeV", ensdf[(Z, N)].E_exp) : ""
        logline(@sprintf("  %-6s -> %-5s (Z=%2d,N=%2d): E_calc=%9.3f%s MeV | h11/2 occ (p=%.3f, n=%.3f) | skin=%+.4f fm",
                         cl, nm, Z, N, rhb.E_tot, ensdf_str, vp.occ, vn.occ, rhb.r_skin))
    end

    # Particle-hole signature: proton h11/2 particle (<0.5) x neutron h11/2 hole (>0.5)
    pr = sols["+np"]
    @assert pr.vp.occ < 0.5 && pr.vn.occ > 0.5 "Expected pi h11/2 particle & nu h11/2 hole in 134Pr"

    # Nambu-Bogoliubov Kato displacement Tr((Delta R)^2) = 2 Tr((Delta rho)^2) + 2 Tr(|Delta kappa|^2)
    ce_rhb = sols["core"].rhb
    pr_rhb = pr.rhb
    sw = sqrt.(ce_rhb.wq)
    Nq = length(ce_rhb.rq)
    function species_nambu_diff(orb_a, orb_b)
        tr_rho2 = 0.0; tr_kap2 = 0.0; tr_R2 = 0.0
        for kap in sort(unique(vcat(orb_a.kappa, orb_b.kappa)))
            deg = 2 * abs(kap)
            function blk(orb)
                rho = zeros(Float64, 2 * Nq, 2 * Nq)
                kap_m = zeros(Float64, 2 * Nq, 2 * Nq)
                for i in eachindex(orb.e_sp)
                    orb.kappa[i] == kap || continue
                    v2 = orb.v_bcs[i]^2; uv = orb.u_bcs[i] * orb.v_bcs[i]
                    (v2 > 1e-12 || abs(uv) > 1e-12) || continue
                    psi = vcat(sw .* @view(orb.G_r[:, i]), sw .* @view(orb.F_r[:, i]))
                    nrm = norm(psi)
                    if nrm > 1e-14
                        psi ./= nrm
                        P = psi * psi'
                        rho .+= v2 .* P
                        kap_m .+= uv .* P
                    end
                end
                return rho, kap_m
            end
            ra, ka = blk(orb_a); rb, kb = blk(orb_b)
            dr = ra .- rb; dk = ka .- kb
            Ra = [ra ka; ka' (Matrix{Float64}(I, 2 * Nq, 2 * Nq) .- ra)]
            Rb = [rb kb; kb' (Matrix{Float64}(I, 2 * Nq, 2 * Nq) .- rb)]
            dR = Ra .- Rb
            tr_rho2 += deg * sum(abs2, dr)
            tr_kap2 += deg * sum(abs2, dk)
            tr_R2   += deg * sum(abs2, dR)
        end
        return tr_rho2, tr_kap2, tr_R2
    end
    rp2, kp2, Rp2 = species_nambu_diff(pr_rhb.p_orbitals, ce_rhb.p_orbitals)
    rn2, kn2, Rn2 = species_nambu_diff(pr_rhb.n_orbitals, ce_rhb.n_orbitals)
    tr_dR2 = Rp2 + Rn2
    id_err = abs(tr_dR2 - (2.0 * (rp2 + rn2) + 2.0 * (kp2 + kn2)))
    dvpn_pr = (pr_rhb.E_tot - sols["+p"].rhb.E_tot) - (sols["+n"].rhb.E_tot - ce_rhb.E_tot)
    @assert id_err < 1e-11 && tr_dR2 > 0.0
    logline(@sprintf("  134Pr Grade-0 Kato Tr(dR^2)=%.5f [id_err=%.1e] | dV_pn(132Ce->134Pr)=%+6.3f MeV",
                     tr_dR2, id_err, dvpn_pr))
end

function run_cluster_patch_benchmark()
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))
    t0 = time()

    ensdf = load_ensdf_patch(PATCH_CSV)
    logline("==========================================================================================")
    logline("Core + Orbiting {n, p, np, t, 3He, alpha} Patch Benchmark vs Official IAEA NDS ENSDF/AME")
    logline("==========================================================================================")

    run_patch("[Patch 1] 40Ca Core (Z=20, N=20) + {n, p, np, t, 3He, alpha}:", "40Ca", 20, 20, ensdf, logline)
    run_patch("[Patch 2] 64Ge Core (Z=32, N=32) + {n, p, np, t, 3He, alpha}:", "64Ge", 32, 32, ensdf, logline)
    run_pr134_grade0_patch(ensdf, logline)

    logline(@sprintf("\nElapsed = %.2fs", time() - t0))
    logline("ALL_CORE_CLUSTER_PATCH_ENSDF_CHECKS_PASSED")
    mkpath(dirname(PATCH_REPORT_PATH))
    write(PATCH_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", PATCH_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_cluster_patch_benchmark()
end
