#!/usr/bin/env julia
"""
Canonical Natural-Orbital + Fiedler-Ordered 4-QN (Z, N, M2, P) Fermionic DMRG
for 64Ge (56Ni core, N = 44 M-scheme orbitals): 3_1^- (M2 = 6, P = 1) Sector
and Rotated E3 Transition Matrix Element <3_1^- | O_E3 | 0_1^+>.

Loads the converged 0_1^+ state (E_0p_no, psi_0p_no, U, perm_no) from
ge64_canonical_no_0p.jls, preserves exact siteinds(psi_0p_no), transforms H and
the 1-body E3 operator into the rotated (U, perm_no) natural-orbital basis,
builds/caches H_mpo_no, runs progressive 4-QN DMRG in the 3_1^- sector, and
evaluates |<3_1^- | O_E3 | 0_1^+>| with proton/neutron decomposition.
"""

using Dates
using ITensors
using ITensorMPS
using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "ge64_dmrg_canonical_hfb.jl"))

function build_e3_matrix(data; e_p::Float64=1.5, e_n::Float64=0.5, mu2::Int=6)
    N = length(data.morbs)
    O = zeros(Float64, N, N)
    nterms = 0
    for p in 1:N, q in 1:N
        mp = data.morbs[p]; mq = data.morbs[q]
        mp.tz != mq.tz && continue
        op = data.orbits[mp.orbit]; oq = data.orbits[mq.orbit]
        mod(op.l + oq.l, 2) != 1 && continue
        mp.m2 - mq.m2 != mu2 && continue
        cg = _cg_racah(oq.j2, mq.m2, 6, mu2, op.j2, mp.m2)
        abs(cg) < 1e-12 && continue
        eff_q = mp.tz < 0 ? e_p : e_n
        w = eff_q * cg * sqrt(Float64(oq.j2 + 1) / Float64(op.j2 + 1))
        O[p, q] += w
        nterms += 1
    end
    return O, nterms
end

function build_rotated_e3_mpo(O_orig::Matrix{Float64}, U::Matrix{Float64},
                              perm_no::Vector{Int}, data_no, sites_no;
                              tol::Float64=1e-12, mu2::Int=6)
    N = length(data_no.morbs)
    O_no = U' * O_orig * U
    O_no_p = O_no[perm_no, perm_no]

    norm_orig = norm(O_orig)
    norm_no_p = norm(O_no_p)
    norm_diff = abs(norm_no_p - norm_orig)
    @assert norm_diff < 1e-13 "Rotated E3 norm mismatch: |$norm_no_p - $norm_orig| = $norm_diff"

    os_e3 = OpSum()
    nterms = 0
    for p in 1:N, q in 1:N
        val = O_no_p[p, q]
        abs(val) <= tol && continue
        mp = data_no.morbs[p]; mq = data_no.morbs[q]
        op = data_no.orbits[mp.orbit]; oq = data_no.orbits[mq.orbit]
        @assert mp.tz == mq.tz "E3 QN violation (tz) at ($p, $q)"
        @assert mod(op.l + oq.l, 2) == 1 "E3 QN violation (parity) at ($p, $q)"
        @assert mp.m2 - mq.m2 == mu2 "E3 QN violation (m2) at ($p, $q)"
        os_e3 += val, "Cdag", p, "C", q
        nterms += 1
    end
    return MPO(os_e3, sites_no), O_no_p, nterms, norm_orig, norm_no_p, norm_diff
end

function spherical_subshell_occupancies(psi::MPS, U::Matrix{Float64}, perm_no::Vector{Int}, data)
    N = length(data.morbs)
    gamma_no_p = real.(correlation_matrix(psi, "Cdag", "C"))
    gamma_no = zeros(Float64, N, N)
    gamma_no[perm_no, perm_no] .= gamma_no_p
    gamma_orig = U * gamma_no * transpose(U)
    occ_orig = real.(diag(gamma_orig))
    return [sum(occ_orig[idx] for idx in data.orb_to_morbs[s]) for s in 1:length(data.orbits)]
end

function run_canonical_no_3m(; snt_path::String=joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt"),
                             no_0p_path::String=joinpath(@__DIR__, "ge64_canonical_no_0p.jls"),
                             mpo_cache_path::String=joinpath(@__DIR__, "ge64_canonical_no_mpo.jls"),
                             out_jls_path::String=joinpath(@__DIR__, "ge64_canonical_no_3m.jls"),
                             out_txt_path::String=joinpath(@__DIR__, "runs", "64Ge", "ge64_canonical_no_3m.txt"),
                             maxdim_schedule::Vector{Int}=[32, 64, 128, 256, 384])
    mkpath(dirname(out_txt_path))
    buf = IOBuffer()
    function logp(s::AbstractString)
        print(stdout, s)
        print(buf, s)
        flush(stdout)
    end

    logp(@sprintf("=== Canonical Natural-Orbital 4-QN DMRG: 3_1^- & E3 (%s) ===\n",
                  Dates.format(now(), "yyyy-mm-dd HH:MM:SS")))

    E_0p_no, psi_0p_no, U, perm_no = deserialize(no_0p_path)
    data = load_snt_mscheme(snt_path; A_target=64)
    N = length(data.morbs)
    @assert length(psi_0p_no) == N
    @assert size(U) == (N, N)
    @assert length(perm_no) == N && sort(perm_no) == collect(1:N)

    target_0p_qn = QN(("Z", 4), ("N", 4), ("M2", 0), ("P", 0, 2))
    @assert flux(psi_0p_no) == target_0p_qn "Unexpected 0+_1 flux: $(flux(psi_0p_no))"
    logp(@sprintf("Loaded 0+_1 NO reference: E_NO(0+_1) = %.8f MeV (maxlinkdim = %d, flux = %s)\n",
                  E_0p_no, maxlinkdim(psi_0p_no), string(flux(psi_0p_no))))

    Ut = transpose(U)
    ortho_err = norm(Ut * U - Matrix{Float64}(I, N, N))
    @assert ortho_err < 1e-13 "Natural-orbital U not orthogonal: ||U'U - I|| = $ortho_err"

    h_orig = Matrix{Float64}(Diagonal(data.spe))
    h_no = 0.5 .* (Ut * h_orig * U .+ transpose(Ut * h_orig * U))
    t_v = time()
    V_no = transform_two_body(Ut, data.V)
    dt_v = time() - t_v
    data_no = build_no_permuted_data(data, h_no, V_no, perm_no)

    tr_err = abs(tr(h_no) - tr(h_orig))
    h_norm_err = abs(norm(h_no) - norm(h_orig))
    V_norm_err = abs(norm(V_no) - norm(data.V))
    @assert tr_err < 1e-12
    @assert h_norm_err < 1e-12
    @assert V_norm_err < 1e-10
    logp(@sprintf("Basis transformation check (%.3fs): ||Ut*U-I||=%.3e, |Δtr(h)|=%.3e, |Δ||h|||=%.3e, |Δ||V|||=%.3e\n",
                  dt_v, ortho_err, tr_err, h_norm_err, V_norm_err))

    # Extract exact sites_no directly from psi_0p_no (preserving exact Index IDs)
    sites_no = siteinds(psi_0p_no)
    sites_ref = build_4qn_sites(data_no)
    for i in 1:N
        @assert space(sites_no[i]) == space(sites_ref[i]) && tags(sites_no[i]) == tags(sites_ref[i]) "Site $i QN/tag mismatch vs build_4qn_sites(data_no)"
    end
    logp("Verified all 44 siteinds(psi_0p_no) QN spaces & tags match build_4qn_sites(data_no) (preserving Index IDs).\n")

    local H_mpo_no::MPO
    if isfile(mpo_cache_path)
        t_mpo = time()
        logp(@sprintf("\nLoading cached H_mpo_no from %s...\n", mpo_cache_path))
        H_mpo_no = deserialize(mpo_cache_path)
        for i in 1:N
            @assert sites_no[i] in inds(H_mpo_no[i]) "Cached MPO site $i Index ID mismatch with psi_0p_no"
        end
        logp(@sprintf("Cached H_mpo_no loaded in %.2f s (maxlinkdim = %d)\n",
                      time() - t_mpo, maxlinkdim(H_mpo_no)))
    else
        logp("\nBuilding Natural-Orbital 4-QN Fermionic MPO (cutoff=1e-10)...\n")
        t_mpo = time()
        os = OpSum()
        n1 = 0
        for p in 1:N
            if abs(data_no.h[p, p]) > 1e-12
                os += data_no.h[p, p], "N", p
                n1 += 1
            end
            for q in 1:N
                if p != q && abs(data_no.h[p, q]) > 1e-12
                    os += data_no.h[p, q], "Cdag", p, "C", q
                    n1 += 1
                end
            end
        end
        n2 = 0
        for p in 1:N, q in (p+1):N, r in 1:N, s in (r+1):N
            val = data_no.V[p, q, r, s]
            if abs(val) > 1e-12
                os += val, "Cdag", p, "Cdag", q, "C", s, "C", r
                n2 += 1
            end
        end
        H_mpo_no = MPO(os, sites_no; cutoff=1e-10)
        dt_mpo = time() - t_mpo
        os = nothing
        GC.gc()
        logp(@sprintf("H_mpo_no built in %.2f s (%d 1-body terms, %d 2-body terms, maxlinkdim = %d)\n",
                      dt_mpo, n1, n2, maxlinkdim(H_mpo_no)))
        serialize(mpo_cache_path, H_mpo_no)
        logp(@sprintf("Serialized H_mpo_no cache to %s\n", mpo_cache_path))
    end

    # Free dense 4-index V tensors before DMRG sweeps to minimize peak memory
    V_no = nothing
    data_no = (orbits=data_no.orbits, morbs=data_no.morbs, spe=data_no.spe, h=data_no.h)
    GC.gc()

    E_0p_check = real(inner(psi_0p_no', H_mpo_no, psi_0p_no))
    E_0p_err = abs(E_0p_check - E_0p_no)
    @assert E_0p_err < 1e-8 "Energy mismatch <psi_0p_no|H_mpo_no|psi_0p_no> = $E_0p_check vs E_0p_no = $E_0p_no"
    logp(@sprintf("Exact MPO-MPS verification: <0+_1|H_NO|0+_1> = %.8f MeV (|ΔE| = %.3e MeV < 1e-8)\n",
                  E_0p_check, E_0p_err))

    # Build 3_1^- (M2=6, P=1) sector initial state
    psi3m_init = make_sector_init_state(data_no, sites_no, 6, 1; z_val=4, n_val=4)
    target_3m_qn = QN(("Z", 4), ("N", 4), ("M2", 6), ("P", 1, 2))
    @assert flux(psi3m_init) == target_3m_qn "Unexpected 3-_1 init flux: $(flux(psi3m_init))"
    E_init_3m = real(inner(psi3m_init', H_mpo_no, psi3m_init))
    logp(@sprintf("\nInitial 3-_1 product state: flux = %s, <psi3m_init|H_NO|psi3m_init> = %.5f MeV\n",
                  string(flux(psi3m_init)), E_init_3m))

    logp(@sprintf("\nRunning progressive Canonical-NO 4-QN DMRG in 3-_1 sector (chi = %s)...\n",
                  string(maxdim_schedule)))
    logp("  Stage | nsweeps |   noise   |  time(s) |   E_NO(3-_1) [MeV]  |  E_x [MeV] | maxlinkdim\n")
    logp("  ------+---------+-----------+----------+---------------------+------------+-----------\n")

    psi_3m_no = psi3m_init
    E_3m_no = E_init_3m
    t_dmrg_start = time()
    sweep_records = NamedTuple{(:chi, :nsweeps, :noise, :time_s, :E_3m, :E_x, :maxlinkdim),
                               Tuple{Int, Int, Float64, Float64, Float64, Float64, Int}}[]

    for (sw, chi) in enumerate(maxdim_schedule)
        ns = sw <= 2 ? 2 : 1
        noise_val = chi <= 128 ? 1e-3 * 10.0^(-(sw - 1)) : (chi == 256 ? 1e-6 : 0.0)
        t_sw = time()
        E_3m_no, psi_3m_no = dmrg(H_mpo_no, psi_3m_no; nsweeps=ns, maxdim=fill(chi, ns),
                                  cutoff=fill(1e-8, ns), noise=fill(noise_val, ns), outputlevel=1)
        dt_sw = time() - t_sw
        ex_cur = E_3m_no - E_0p_no
        mld = maxlinkdim(psi_3m_no)
        push!(sweep_records, (chi=chi, nsweeps=ns, noise=noise_val, time_s=dt_sw,
                              E_3m=E_3m_no, E_x=ex_cur, maxlinkdim=mld))
        logp(@sprintf("   %3d  |    %d    | %9.2e |  %7.2f |  %18.8f |  %9.5f |    %3d\n",
                      chi, ns, noise_val, dt_sw, E_3m_no, ex_cur, mld))
    end
    dt_dmrg_total = time() - t_dmrg_start

    @assert flux(psi_3m_no) == target_3m_qn "Final 3-_1 flux mismatch: $(flux(psi_3m_no))"
    E_3m_check = real(inner(psi_3m_no', H_mpo_no, psi_3m_no))
    @assert abs(E_3m_check - E_3m_no) < 1e-8 "Final 3-_1 <H> mismatch: $E_3m_check vs $E_3m_no"
    E_x_mev = E_3m_no - E_0p_no
    E_x_kev = E_x_mev * 1000.0

    # Rotated 1-body E3 operator matrix & MPO (total + proton/neutron decomposition)
    logp("\nConstructing rotated 1-body E3 (mu2 = +6) operator MPOs in (U, perm_no) basis...\n")
    O_tot, nterms_orig = build_e3_matrix(data; e_p=1.5, e_n=0.5, mu2=6)
    O_p, nterms_p_orig = build_e3_matrix(data; e_p=1.0, e_n=0.0, mu2=6)
    O_n, nterms_n_orig = build_e3_matrix(data; e_p=0.0, e_n=1.0, mu2=6)

    O_e3_no, O_tot_no_p, nterms_tot_no, norm_orig, norm_no_p, norm_diff =
        build_rotated_e3_mpo(O_tot, U, perm_no, data_no, sites_no; mu2=6)
    O_e3_p_no, _, nterms_p_no, _, _, _ =
        build_rotated_e3_mpo(O_p, U, perm_no, data_no, sites_no; mu2=6)
    O_e3_n_no, _, nterms_n_no, _, _, _ =
        build_rotated_e3_mpo(O_n, U, perm_no, data_no, sites_no; mu2=6)

    diag_0p = real(inner(psi_0p_no', O_e3_no, psi_0p_no))
    @assert abs(diag_0p) < 1e-12 "Non-zero diagonal <0+_1|O_E3|0+_1> = $diag_0p"
    diag_3m = real(inner(psi_3m_no', O_e3_no, psi_3m_no))
    @assert abs(diag_3m) < 1e-12 "Non-zero diagonal <3-_1|O_E3|3-_1> = $diag_3m"

    e3_amp = real(inner(psi_3m_no', O_e3_no, psi_0p_no))
    M_p = real(inner(psi_3m_no', O_e3_p_no, psi_0p_no))
    M_n = real(inner(psi_3m_no', O_e3_n_no, psi_0p_no))
    decomp_err = abs((1.5 * M_p + 0.5 * M_n) - e3_amp)
    @assert decomp_err < 1e-12 "Proton/neutron E3 decomposition mismatch: $decomp_err"

    logp(@sprintf("E3 operator invariants: ||O||_F = %.12f, ||O_no_p||_F = %.12f, |Δ||O||| = %.3e\n",
                  norm_orig, norm_no_p, norm_diff))
    logp(@sprintf("E3 MPO terms: orig = %d, rotated NO = %d (p: %d, n: %d), maxlinkdim(O_e3_no) = %d\n",
                  nterms_orig, nterms_tot_no, nterms_p_no, nterms_n_no, maxlinkdim(O_e3_no)))
    logp(@sprintf("Selection-rule checks: <0+_1|O_E3|0+_1> = %.3e, <3-_1|O_E3|3-_1> = %.3e, |1.5*M_p + 0.5*M_n - e3_amp| = %.3e\n",
                  diag_0p, diag_3m, decomp_err))

    # Spherical subshell occupancies for physical comparison
    occ_0p = spherical_subshell_occupancies(psi_0p_no, U, perm_no, data)
    occ_3m = spherical_subshell_occupancies(psi_3m_no, U, perm_no, data)

    serialize(out_jls_path, (E_3m_no, psi_3m_no, E_0p_no, E_x_mev, e3_amp, M_p, M_n))
    logp(@sprintf("\nSerialized (E_3m_no, psi_3m_no, E_0p_no, E_x_mev, e3_amp, M_p, M_n) to %s\n", out_jls_path))

    logp("\n===============================================================================\n")
    logp("  64Ge Canonical-NO 4-QN DMRG Summary (56Ni core, fp+g9/2, maxchi=$(maximum(maxdim_schedule)))\n")
    logp("===============================================================================\n")
    logp(@sprintf("E_NO(0+_1)             : %10.5f MeV  (Spherical DMRG: -30.05608 | KSHELL: -32.27321)\n", E_0p_no))
    logp(@sprintf("E_NO(3-_1)             : %10.5f MeV  (Spherical DMRG: -25.68643 | DMRG time: %.1f s)\n", E_3m_no, dt_dmrg_total))
    logp(@sprintf("E_x(3-_1)              : %10.5f MeV  (%8.2f keV)\n", E_x_mev, E_x_kev))
    logp(@sprintf("  vs Spherical DMRG    :    4.36965 MeV  (ΔE_x = %+.5f MeV)\n", E_x_mev - 4.36965))
    logp(@sprintf("  vs KSHELL Exact      :    2.60800 MeV  (ΔE_x = %+.5f MeV)\n", E_x_mev - 2.60800))
    logp(@sprintf("  vs Experiment        :    2.97000 MeV  (ΔE_x = %+.5f MeV)\n", E_x_mev - 2.97000))
    logp(@sprintf("<3-_1,M=3|O_E3|0+_1,0> : %+10.5f      (|amp| = %.5f vs Spherical DMRG: 0.10960)\n",
                  e3_amp, abs(e3_amp)))
    logp(@sprintf("  Proton / Neutron M_E3: M_p = %+.5f, M_n = %+.5f  (1.5*M_p + 0.5*M_n = %+.5f)\n",
                  M_p, M_n, 1.5 * M_p + 0.5 * M_n))

    names = ["1p_3/2", "0f_5/2", "1p_1/2", "0g_9/2"]
    kshell_p = [1.670, 1.276, 0.441, 0.613]
    kshell_n = [1.670, 1.274, 0.437, 0.619]
    logp("\nSpherical subshell occupancies (Canonical-NO 0+_1 vs 3-_1 vs KSHELL 0+_1):\n")
    for s in 1:4
        logp(@sprintf("  %s : p 0+=%.3f 3-=%.3f (KSHELL %.3f) | n 0+=%.3f 3-=%.3f (KSHELL %.3f)\n",
                      names[s], occ_0p[s], occ_3m[s], kshell_p[s], occ_0p[s + 4], occ_3m[s + 4], kshell_n[s]))
    end

    write(out_txt_path, String(take!(buf)))
    println("Saved log to ", out_txt_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_canonical_no_3m()
end
