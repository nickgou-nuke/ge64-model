# Fermionic DMRG & Two-Orbital Mutual Information for 64Ge (4p + 4n in fp + g9/2)
# Uses ITensors.jl + ITensorMPS.jl on the 44-orbital m-scheme Hamiltonian from Ge64_Ni56core_fpg92.snt.

using ITensors
using ITensorMPS
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "snt_mscheme.jl"))

function _binary_entropy(p::Float64)::Float64
    if p <= 1e-15 || p >= 1.0 - 1e-15
        return 0.0
    end
    return -p * log(p)
end

function run_ge64_dmrg(; maxdim_schedule=[20, 40, 80, 120, 180, 250, 300],
                       mpo_cutoff::Float64=1e-10)
    data = load_snt_mscheme(joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt"); A_target=64)
    N = length(data.morbs)
    spe = data.spe
    V = data.V
    idx_p = [m.idx for m in data.morbs if m.tz < 0]

    println("Building 44-orbital QN-conserving fermionic OpSum & MPO...")
    t0 = time()
    sites = siteinds("Fermion", N; conserve_qns=true)
    os = OpSum()

    for p in 1:N
        if abs(spe[p]) > 1e-12
            os += spe[p], "N", p
        end
    end

    nterms = 0
    for p in 1:N, q in (p+1):N, r in 1:N, s in (r+1):N
        val = V[p, q, r, s]
        if abs(val) > 1e-12
            os += val, "Cdag", p, "Cdag", q, "C", s, "C", r
            nterms += 1
        end
    end

    # Isospin-projection anchor λ_iso * (N_p - 4)^2 = λ_iso * (-7 ∑ n_p + 2 ∑_{p<q} n_p n_q + 16)
    # Kept separate by subtracting 16 * λ_iso at energy readout (or checking <N_p>=4, Var(N_p)=0)
    lam_iso = 4.0
    for p in idx_p
        os += -7.0 * lam_iso, "N", p
    end
    for a in 1:length(idx_p), b in (a+1):length(idx_p)
        os += 2.0 * lam_iso, "N", idx_p[a], "N", idx_p[b]
    end
    os += 16.0 * lam_iso, "Id", 1

    H_mpo = MPO(os, sites; cutoff=mpo_cutoff)
    @printf("MPO built in %.2f s (%d two-body terms, max MPO linkdim = %d)\n",
            time() - t0, nterms, maxlinkdim(H_mpo))

    # Initial product state: 4 protons in p 1p3/2 (sites 1..4) and 4 neutrons in n 1p3/2 (sites 5..8)
    state = [((m.orbit == 1) || (m.orbit == 5)) ? "Occ" : "Emp" for m in data.morbs]
    psi0 = MPS(sites, state)
    @printf("Initial product state <H> = %.5f MeV\n", real(inner(psi0', H_mpo, psi0)))

    nsweeps = length(maxdim_schedule)
    cutoff = fill(1e-8, nsweeps)
    noise = [i <= 3 ? 1e-3 * 10.0^(-(i - 1)) : (i == 4 ? 1e-6 : 0.0) for i in 1:nsweeps]

    t1 = time()
    energy, psi = dmrg(H_mpo, psi0; nsweeps=nsweeps, maxdim=maxdim_schedule,
                       cutoff=cutoff, noise=noise, outputlevel=1)
    dt_dmrg = time() - t1

    n_occ = real.(expect(psi, "N"))
    nn_mat = real.(correlation_matrix(psi, "N", "N"))
    cdag_c = real.(correlation_matrix(psi, "Cdag", "C"))

    Np = sum(n_occ[p] for p in idx_p)
    Nn = sum(n_occ) - Np
    Np2 = sum(nn_mat[idx_p[a], idx_p[b]] for a in 1:length(idx_p), b in 1:length(idx_p))
    var_Np = Np2 - Np^2

    println("\n=== 64Ge Fermionic DMRG (ITensors.jl, 44 orbitals fp+g9/2) ===")
    @printf("Runtime (DMRG %d sweeps, maxχ=%d) : %.2f s\n", nsweeps, maximum(maxdim_schedule), dt_dmrg)
    @printf("E_DMRG (0+_1 candidate)           : %10.5f MeV\n", energy)
    @printf("Exact KSHELL 0+_1                 :  -32.27321 MeV  (ΔE = %+.5f MeV)\n", energy - (-32.27321))
    @printf("<N_p> = %.6f (Var = %.3e) | <N_n> = %.6f\n", Np, var_Np, Nn)

    kshell_p = [1.670, 1.276, 0.441, 0.613]
    kshell_n = [1.670, 1.274, 0.437, 0.619]
    names = ["1p_3/2", "0f_5/2", "1p_1/2", "0g_9/2"]
    println("\nSubshell occupancies (DMRG vs exact KSHELL 0+_1):")
    for s in 1:4
        occ_p = sum(n_occ[idx] for idx in data.orb_to_morbs[s])
        occ_n = sum(n_occ[idx] for idx in data.orb_to_morbs[s + 4])
        @printf("  %s : p DMRG=%.3f (KSHELL %.3f) | n DMRG=%.3f (KSHELL %.3f)\n",
                names[s], occ_p, kshell_p[s], occ_n, kshell_n[s])
    end

    # Single-orbital entropies s_i and two-orbital mutual information I_ij = s_i + s_j - s_ij
    s1 = [_binary_entropy(clamp(n_occ[i], 0.0, 1.0)) + _binary_entropy(clamp(1.0 - n_occ[i], 0.0, 1.0))
          for i in 1:N]
    total_s1 = sum(s1)

    pairs_info = Tuple{Float64, Int, Int, String}[]
    for i in 1:N, j in (i+1):N
        p11 = clamp(nn_mat[i, j], 0.0, 1.0)
        p10 = clamp(n_occ[i] - p11, 0.0, 1.0)
        p01 = clamp(n_occ[j] - p11, 0.0, 1.0)
        p00 = clamp(1.0 - n_occ[i] - n_occ[j] + p11, 0.0, 1.0)
        c = cdag_c[i, j]
        # 2x2 block eigenvalues in N_ij = 1 sector
        tr1 = p10 + p01
        disc = sqrt(max(0.0, (p10 - p01)^2 + 4.0 * c^2))
        ev1 = clamp(0.5 * (tr1 + disc), 0.0, 1.0)
        ev2 = clamp(0.5 * (tr1 - disc), 0.0, 1.0)
        s2 = _binary_entropy(p00) + _binary_entropy(p11) + _binary_entropy(ev1) + _binary_entropy(ev2)
        I_ij = max(0.0, s1[i] + s1[j] - s2)
        mi = data.morbs[i]; mj = data.morbs[j]
        kind = if mi.orbit == mj.orbit && mi.m2 == -mj.m2
            "time-rev pair"
        elseif mi.tz != mj.tz && mi.orbit == mj.orbit - 4 && mi.m2 == -mj.m2
            "pn T=0/1 quartet partner"
        elseif mi.tz != mj.tz
            "cross-pn"
        else
            "same-species"
        end
        push!(pairs_info, (I_ij, i, j, kind))
    end
    sort!(pairs_info, by = x -> -x[1])

    @printf("\nTotal single-orbital entropy ∑ s_i = %.4f\n", total_s1)
    println("Top 12 entangled orbital pairs (mutual information I_ij):")
    orb_short = ["p1p3/2", "p0f5/2", "p1p1/2", "p0g9/2", "n1p3/2", "n0f5/2", "n1p1/2", "n0g9/2"]
    for (rank, (I_ij, i, j, kind)) in enumerate(pairs_info[1:12])
        mi = data.morbs[i]; mj = data.morbs[j]
        @printf("  %2d. I(%2d:%s m=%+d/2, %2d:%s m=%+d/2) = %.5f  [%s]\n",
                rank, i, orb_short[mi.orbit], mi.m2, j, orb_short[mj.orbit], mj.m2, I_ij, kind)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_ge64_dmrg()
end
