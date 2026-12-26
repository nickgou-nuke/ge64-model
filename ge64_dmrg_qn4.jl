# Exact 4-Component (Z, N, M2, P) QN-Conserving Fermionic DMRG for 64Ge (44 orbitals fp+g9/2)
# Computes 0+_1 (M=0, pi=+), 3-_1 (M=3, pi=-), E_x(3-_1), shell occupancies,
# two-orbital mutual information I_ij, and direct MPS E3 transition matrix elements.

using ITensors
using ITensorMPS
using LinearAlgebra
using Printf
using Serialization
using SHA

include(joinpath(@__DIR__, "snt_mscheme.jl"))

const TARGET_NUCLEUS = get(ENV, "TARGET_NUCLEUS", "64Ge")
const TARGET_A       = parse(Int, get(ENV, "TARGET_A", "64"))
const Z_VAL          = parse(Int, get(ENV, "Z_VAL", "4"))
const N_VAL          = parse(Int, get(ENV, "N_VAL", "4"))
const SNT_PATH       = get(ENV, "SNT_PATH", joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt"))
const CHI_MAX        = parse(Int, get(ENV, "CHI_MAX", "384"))
const OUT_DIR        = get(ENV, "OUT_DIR", @__DIR__)

function _bin_ent(p::Float64)::Float64
    (p <= 1e-15 || p >= 1.0 - 1e-15) ? 0.0 : -p * log(p)
end

function build_4qn_sites(data)
    sites = Vector{Index}(undef, length(data.morbs))
    for (idx, m) in enumerate(data.morbs)
        orb = data.orbits[m.orbit]
        dz = m.tz < 0 ? 1 : 0
        dn = m.tz > 0 ? 1 : 0
        prty = mod(orb.l, 2)
        q0 = QN(("Z", 0), ("N", 0), ("M2", 0), ("P", 0, 2))
        q1 = QN(("Z", dz), ("N", dn), ("M2", m.m2), ("P", prty, 2))
        sites[idx] = Index(q0 => 1, q1 => 1; tags="Fermion,Site,n=$idx")
    end
    return sites
end

function _comb_search(pool::Vector{Int}, k::Int, start::Int, cur::Vector{Int},
                      cb::Function)
    if length(cur) == k
        return cb(cur)
    end
    need = k - length(cur)
    limit = length(pool) - need + 1
    for i in start:limit
        push!(cur, pool[i])
        res = _comb_search(pool, k, i + 1, cur, cb)
        res !== nothing && return res
        pop!(cur)
    end
    return nothing
end

function make_sector_init_state(data, sites, target_M2::Int, target_P::Int;
                                z_val::Int=Z_VAL, n_val::Int=N_VAL)
    p_sites = [m.idx for m in data.morbs if m.tz < 0]
    n_sites = [m.idx for m in data.morbs if m.tz > 0]
    res = _comb_search(p_sites, z_val, 1, Int[], ps -> begin
        m2p = sum(data.morbs[s].m2 for s in ps; init=0)
        pp = sum(data.orbits[data.morbs[s].orbit].l for s in ps; init=0)
        _comb_search(n_sites, n_val, 1, Int[], ns -> begin
            m2n = sum(data.morbs[s].m2 for s in ns; init=0)
            pn = sum(data.orbits[data.morbs[s].orbit].l for s in ns; init=0)
            if m2p + m2n == target_M2 && mod(pp + pn, 2) == target_P
                occ_set = Set(vcat(ps, ns))
                labels = [s in occ_set ? "1" : "0" for s in 1:length(sites)]
                return MPS(sites, labels)
            end
            return nothing
        end)
    end)
    res === nothing && error("No $(z_val)p+$(n_val)n basis state found for M2=$target_M2, P=$target_P")
    return res
end

function build_e3_operator_mpo(data, sites; e_p::Float64=1.5, e_n::Float64=0.5, mu2::Int=6)
    # Construct single-particle octupole transition operator O_{E3, mu=+3} connecting fp (l=1,3) <-> g9/2 (l=4)
    # with selection rule Δm = mu2 = +6 (i.e. m_p - m_q = +3) weighted by Clebsch-Gordan C(j_q m_q, 3 +3 | j_p m_p)
    # and shell E3 reduced strength factor.
    os_e3 = OpSum()
    N = length(data.morbs)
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
        # Parity-selected radial+angular weight (unit R^3 scale, exact angular CG selection)
        w = eff_q * cg * sqrt(Float64(oq.j2 + 1) / Float64(op.j2 + 1))
        os_e3 += w, "Cdag", p, "C", q
        nterms += 1
    end
    return MPO(os_e3, sites), nterms
end

function build_h_mpo(data, sites; batch_size::Int=1000, cutoff::Float64=1e-12)
    N = length(data.morbs)
    prev_threads = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    try
        terms_list = Tuple{Float64, NTuple{4, Int}}[]
        for p in 1:N, q in (p + 1):N, r in 1:N, s in (r + 1):N
            val = data.V[p, q, r, s]
            if abs(val) > 1e-12
                push!(terms_list, (val, (p, q, r, s)))
            end
        end
        mpos = MPO[]
        os1 = OpSum()
        has1 = false
        for p in 1:N
            if abs(data.spe[p]) > 1e-12
                os1 += data.spe[p], "N", p
                has1 = true
            end
        end
        if has1
            push!(mpos, MPO(os1, sites; cutoff=cutoff))
        end
        for i in 1:batch_size:length(terms_list)
            osb = OpSum()
            for j in i:min(i + batch_size - 1, length(terms_list))
                val, (p, q, r, s) = terms_list[j]
                osb += val, "Cdag", p, "Cdag", q, "C", s, "C", r
            end
            push!(mpos, MPO(osb, sites; cutoff=cutoff))
        end
        isempty(mpos) && error("Hamiltonian OpSum has no nonzero terms")
        while length(mpos) > 1
            nxt = MPO[]
            for i in 1:2:length(mpos)
                if i == length(mpos)
                    push!(nxt, mpos[i])
                else
                    push!(nxt, add(mpos[i], mpos[i + 1]; cutoff=cutoff))
                end
            end
            mpos = nxt
        end
        return mpos[1]
    finally
        BLAS.set_num_threads(prev_threads)
    end
end

function build_j2_mpo(data, sites)
    N = length(data.morbs)
    jz = [m.m2 / 2.0 for m in data.morbs]
    jp = zeros(Float64, N, N)
    jm = zeros(Float64, N, N)
    for p in 1:N, q in 1:N
        mp = data.morbs[p]
        mq = data.morbs[q]
        if mp.orbit == mq.orbit && mp.m2 == mq.m2 + 2
            val = 0.5 * sqrt(Float64(mq.j2 * (mq.j2 + 2) - mq.m2 * (mq.m2 + 2)))
            jp[p, q] = val
            jm[q, p] = val
        end
    end
    os = OpSum()
    for p in 1:N
        j2p = data.morbs[p].j2
        os += 0.25 * j2p * (j2p + 2), "N", p
    end
    for p in 1:N, q in (p + 1):N, r in 1:N, s in (r + 1):N
        M_pqrs = (p == r ? jz[p] : 0.0) * (q == s ? jz[q] : 0.0) +
                 0.5 * (jp[p, r] * jm[q, s] + jm[p, r] * jp[q, s])
        M_pqsr = (p == s ? jz[p] : 0.0) * (q == r ? jz[q] : 0.0) +
                 0.5 * (jp[p, s] * jm[q, r] + jm[p, s] * jp[q, r])
        val = 2.0 * (M_pqrs - M_pqsr)
        if abs(val) > 1e-12
            os += val, "Cdag", p, "Cdag", q, "C", s, "C", r
        end
    end
    return MPO(os, sites; cutoff=1e-12)
end

function krylov_j2_project(psi::MPS, J2_mpo::MPO, j2_target::Float64; k::Int=3, maxdim::Int=512)
    phis = MPS[psi / norm(psi)]
    for _ in 1:(k - 1)
        nxt = apply(J2_mpo, phis[end]; cutoff=1e-11, maxdim=maxdim)
        for prev in phis
            c = inner(prev, nxt)
            nxt = add(nxt, -c * prev; cutoff=1e-11, maxdim=maxdim)
        end
        nrm = norm(nxt)
        nrm < 1e-12 && break
        push!(phis, nxt / nrm)
    end
    m = length(phis)
    J_mat = zeros(Float64, m, m)
    for a in 1:m, b in a:m
        v = real(inner(phis[a]', J2_mpo, phis[b]))
        J_mat[a, b] = v
        J_mat[b, a] = v
    end
    F = eigen(Symmetric(J_mat))
    best_i = argmin(abs.(F.values .- j2_target))
    coeffs = F.vectors[:, best_i]
    psi_out = coeffs[1] * phis[1]
    for a in 2:m
        psi_out = add(psi_out, coeffs[a] * phis[a]; cutoff=1e-11, maxdim=maxdim)
    end
    psi_out /= norm(psi_out)
    return psi_out
end

function solve_j_projected_sector(H_mpo::MPO, J2_mpo::MPO, psi_init::MPS, j_target::Int,
                                  maxdim_schedule::Vector{Int}, cutoff::Vector{Float64},
                                  noise::Vector{Float64})
    j2_target = Float64(j_target * (j_target + 1))
    chi_max = maximum(maxdim_schedule)
    @assert chi_max >= 384 "CHI_MAX must be >= 384 (got $chi_max)"
    @assert length(maxdim_schedule) >= 5 "nsweeps must be >= 5 (got $(length(maxdim_schedule)))"

    _, psi = dmrg([H_mpo, 2.0 * J2_mpo], psi_init;
                  nsweeps=length(maxdim_schedule), maxdim=maxdim_schedule,
                  cutoff=cutoff, noise=noise, outputlevel=1)
    j2_val = real(inner(psi', J2_mpo, psi))

    if abs(j2_val - j2_target) >= 1e-4
        _, psi = dmrg([H_mpo, 200.0 * J2_mpo], psi;
                      nsweeps=2, maxdim=fill(chi_max, 2),
                      cutoff=fill(1e-9, 2), outputlevel=1)
        j2_val = real(inner(psi', J2_mpo, psi))
        proj_dim = max(chi_max, 512)
        for _ in 1:4
            abs(j2_val - j2_target) < 1e-4 && break
            psi = krylov_j2_project(psi, J2_mpo, j2_target; k=3, maxdim=proj_dim)
            j2_val = real(inner(psi', J2_mpo, psi))
        end
    end

    if abs(j2_val - j2_target) >= 1e-4
        proj_dim = max(chi_max, 512)
        _, psi = dmrg([H_mpo, 500.0 * J2_mpo], psi;
                      nsweeps=2, maxdim=fill(proj_dim, 2),
                      cutoff=fill(1e-9, 2), outputlevel=1)
        psi = krylov_j2_project(psi, J2_mpo, j2_target; k=3, maxdim=proj_dim)
        j2_val = real(inner(psi', J2_mpo, psi))
    end

    E_phys = real(inner(psi', H_mpo, psi))
    @assert abs(j2_val - j2_target) < 1e-4 "Spin projection failed for J=$j_target: <J^2>=$j2_val vs J(J+1)=$j2_target"
    return E_phys, psi, j2_val
end

function report_mutual_info(psi, data; label::String="state")
    N = length(data.morbs)
    n_occ = real.(expect(psi, "N"))
    nn_mat = real.(correlation_matrix(psi, "N", "N"))
    cdag_c = real.(correlation_matrix(psi, "Cdag", "C"))
    s1 = [_bin_ent(clamp(n_occ[i], 0.0, 1.0)) + _bin_ent(clamp(1.0 - n_occ[i], 0.0, 1.0)) for i in 1:N]

    pairs_all = Tuple{Float64, Int, Int, String}[]
    pairs_cross = Tuple{Float64, Int, Int, String}[]
    for i in 1:N, j in (i+1):N
        p11 = clamp(nn_mat[i, j], 0.0, 1.0)
        p10 = clamp(n_occ[i] - p11, 0.0, 1.0)
        p01 = clamp(n_occ[j] - p11, 0.0, 1.0)
        p00 = clamp(1.0 - n_occ[i] - n_occ[j] + p11, 0.0, 1.0)
        c = cdag_c[i, j]
        tr1 = p10 + p01
        disc = sqrt(max(0.0, (p10 - p01)^2 + 4.0 * c^2))
        s2 = _bin_ent(p00) + _bin_ent(p11) +
             _bin_ent(clamp(0.5 * (tr1 + disc), 0.0, 1.0)) +
             _bin_ent(clamp(0.5 * (tr1 - disc), 0.0, 1.0))
        I_ij = max(0.0, s1[i] + s1[j] - s2)
        mi = data.morbs[i]; mj = data.morbs[j]
        kind = if mi.orbit == mj.orbit && mi.m2 == -mj.m2
            "time-rev"
        elseif mi.tz != mj.tz
            ((mi.orbit in (4, 8) || mj.orbit in (4, 8)) ? "pn-octupole" : "pn-fp")
        else
            "same-tz"
        end
        push!(pairs_all, (I_ij, i, j, kind))
        if kind == "pn-octupole" || kind == "pn-fp"
            push!(pairs_cross, (I_ij, i, j, kind))
        end
    end
    sort!(pairs_all, by = x -> -x[1])
    sort!(pairs_cross, by = x -> -x[1])
    orb_short = [o.name for o in data.orbits]
    @printf("\n[%s] Total single-orbital entropy ∑ s_i = %.4f\n", label, sum(s1))
    println("  Top 6 overall I_ij:")
    for (rk, (I_ij, i, j, kind)) in enumerate(pairs_all[1:min(6, end)])
        mi = data.morbs[i]; mj = data.morbs[j]
        @printf("    %d. I(%2d:%s %+d/2, %2d:%s %+d/2) = %.5f [%s]\n",
                rk, i, orb_short[mi.orbit], mi.m2, j, orb_short[mj.orbit], mj.m2, I_ij, kind)
    end
    println("  Top 6 proton-neutron cross I_ij (α-quartet / octupole):")
    for (rk, (I_ij, i, j, kind)) in enumerate(pairs_cross[1:min(6, end)])
        mi = data.morbs[i]; mj = data.morbs[j]
        @printf("    %d. I(%2d:%s %+d/2, %2d:%s %+d/2) = %.5f [%s]\n",
                rk, i, orb_short[mi.orbit], mi.m2, j, orb_short[mj.orbit], mj.m2, I_ij, kind)
    end
    return n_occ
end

function _default_maxdim_schedule(chi_max::Int)
    sched = [b for b in [32, 64, 128, 256, 384] if b < chi_max]
    push!(sched, chi_max)
    return sched
end

function run_ge64_qn4(; maxdim_schedule=_default_maxdim_schedule(CHI_MAX),
                      target_nucleus::String=TARGET_NUCLEUS,
                      A_target::Int=TARGET_A,
                      z_val::Int=Z_VAL,
                      n_val::Int=N_VAL,
                      snt_path::String=SNT_PATH,
                      out_dir::String=OUT_DIR)
    mkpath(out_dir)
    data = load_snt_mscheme(snt_path; A_target=A_target)
    N = length(data.morbs)
    snt_hash16 = bytes2hex(sha256(read(snt_path)))[1:16]
    mpo_name = "$(target_nucleus)_qn4_mpo_$(snt_hash16).jls"
    mpo_cache = joinpath(out_dir, mpo_name)

    if isfile(mpo_cache)
        println("Loading cached 4-QN (Z, N, M2, P) Fermionic MPO + J^2 MPO from $mpo_cache...")
        flush(stdout)
        t0 = time()
        cached = deserialize(mpo_cache)
        (cached.N == N && cached.A_target == A_target && cached.snt_hash16 == snt_hash16 && length(cached.sites) == N) ||
            error("MPO cache verification failed for $mpo_cache: expected (N=$N, A_target=$A_target, snt_hash16=$snt_hash16), got (N=$(cached.N), A_target=$(cached.A_target), snt_hash16=$(cached.snt_hash16))")
        sites, H_mpo, J2_mpo = cached.sites, cached.H_mpo, cached.J2_mpo
        @printf("Cached 4-QN MPO + J^2 MPO loaded in %.2f s (H maxlinkdim = %d, J^2 maxlinkdim = %d)\n",
                time() - t0, maxlinkdim(H_mpo), maxlinkdim(J2_mpo))
        flush(stdout)
    else
        sites = build_4qn_sites(data)
        println("Building exact 4-QN (Z, N, M2, P) Fermionic MPO and exact J^2 MPO (snt_hash16=$snt_hash16)...")
        flush(stdout)
        t0 = time()
        H_mpo = build_h_mpo(data, sites; batch_size=1000, cutoff=1e-12)
        J2_mpo = build_j2_mpo(data, sites)
        @printf("4-QN H_mpo + J2_mpo built in %.2f s (H maxlinkdim = %d, J^2 maxlinkdim = %d)\n",
                time() - t0, maxlinkdim(H_mpo), maxlinkdim(J2_mpo))
        serialize(mpo_cache, (sites=sites, H_mpo=H_mpo, J2_mpo=J2_mpo,
                              N=N, A_target=A_target, snt_hash16=snt_hash16))
        println("Saved 4-QN (sites, H_mpo, J2_mpo) cache to $mpo_cache")
        flush(stdout)
    end

    nsweeps = length(maxdim_schedule)
    cutoff = fill(1e-8, nsweeps)
    noise = [i <= 3 ? 1e-3 * 10.0^(-(i - 1)) : (i == 4 ? 1e-6 : 0.0) for i in 1:nsweeps]

    println("\n--- Sector 1: 0+_1 (Z=$(z_val), N=$(n_val), M2=0, P=+, J=0) ---")
    flush(stdout)
    psi0_init = make_sector_init_state(data, sites, 0, 0; z_val=z_val, n_val=n_val)
    t1 = time()
    E_0p, psi_0p, j2_0p = solve_j_projected_sector(H_mpo, J2_mpo, psi0_init, 0, maxdim_schedule, cutoff, noise)
    dt_0p = time() - t1
    @printf("0+_1 converged: E = %.5f MeV, <J^2> = %.6e (|Δ| = %.2e < 1e-4)\n",
            E_0p, j2_0p, abs(j2_0p - 0.0))
    flush(stdout)

    println("\n--- Sector 2: 3-_1 (Z=$(z_val), N=$(n_val), M2=+6, P=-, J=3) ---")
    flush(stdout)
    psi3m_init = make_sector_init_state(data, sites, 6, 1; z_val=z_val, n_val=n_val)
    t2 = time()
    E_3m, psi_3m, j2_3m = solve_j_projected_sector(H_mpo, J2_mpo, psi3m_init, 3, maxdim_schedule, cutoff, noise)
    dt_3m = time() - t2
    @printf("3-_1 converged: E = %.5f MeV, <J^2> = %.6f (|Δ| = %.2e < 1e-4)\n",
            E_3m, j2_3m, abs(j2_3m - 12.0))
    flush(stdout)

    states_name = (target_nucleus == "64Ge" && out_dir == @__DIR__) ? "ge64_qn4_states.jls" : "$(target_nucleus)_qn4_states.jls"
    states_cache = joinpath(out_dir, states_name)
    serialize(states_cache, (E_0p, psi_0p, E_3m, psi_3m))
    println("Saved converged 4-QN DMRG states to $states_cache")
    flush(stdout)

    n0p = report_mutual_info(psi_0p, data; label="0+_1")
    n3m = report_mutual_info(psi_3m, data; label="3-_1")

    O_e3, n_e3 = build_e3_operator_mpo(data, sites; e_p=1.5, e_n=0.5, mu2=6)
    e3_amp = real(inner(psi_3m', O_e3, psi_0p))

    println("\n===============================================================================")
    println("  $(target_nucleus) 4-QN Fermionic DMRG Summary (snt_hash16=$(snt_hash16), maxχ=$(maximum(maxdim_schedule)))")
    println("===============================================================================")
    @printf("E(0+_1) [DMRG, %.1f s] : %10.5f MeV  (<J^2>=%.2e, target 0)\n", dt_0p, E_0p, j2_0p)
    @printf("E(3-_1) [DMRG, %.1f s] : %10.5f MeV  (<J^2>=%.6f, target 12)\n", dt_3m, E_3m, j2_3m)
    @printf("E_x(3-_1)              : %10.2f keV\n", (E_3m - E_0p) * 1000.0)
    @printf("MPS E3 Transition Amp  : |<3-_1,M=3 | O_E3(+3) | 0+_1,M=0>| = %.5f (%d terms)\n",
            abs(e3_amp), n_e3)

    n_p_orbs = count(o -> o.tz < 0, data.orbits)
    println("\nSubshell occupancies (0+_1 vs 3-_1):")
    for s in 1:n_p_orbs
        op0 = sum(n0p[idx] for idx in data.orb_to_morbs[s])
        on0 = sum(n0p[idx] for idx in data.orb_to_morbs[s + n_p_orbs])
        op3 = sum(n3m[idx] for idx in data.orb_to_morbs[s])
        on3 = sum(n3m[idx] for idx in data.orb_to_morbs[s + n_p_orbs])
        @printf("  %-10s : p 0+=%.3f 3-=%.3f | n 0+=%.3f 3-=%.3f\n",
                data.orbits[s].name, op0, op3, on0, on3)
    end
    flush(stdout)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_ge64_qn4()
end
