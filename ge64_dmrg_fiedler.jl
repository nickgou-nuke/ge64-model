#!/usr/bin/env julia
# I_ij Fiedler-Ordered (+ Optional Axial Canonical) 4-QN (Z, N, M2, P) Fermionic DMRG
# for 64Ge (56Ni core, 44 M-scheme orbitals). Compresses p-n entanglement across 1D MPS cuts.

using ITensors
using ITensorMPS
using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "ge64_dmrg_qn4.jl"))

function compute_mutual_info_matrix(psi::MPS, N::Int)
    n_occ = real.(expect(psi, "N"))
    nn_mat = real.(correlation_matrix(psi, "N", "N"))
    cdag_c = real.(correlation_matrix(psi, "Cdag", "C"))
    s1 = [_bin_ent(clamp(n_occ[i], 0.0, 1.0)) + _bin_ent(clamp(1.0 - n_occ[i], 0.0, 1.0)) for i in 1:N]

    I_mat = zeros(Float64, N, N)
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
        I_mat[i, j] = I_ij
        I_mat[j, i] = I_ij
    end
    return 0.5 .* (I_mat .+ I_mat')
end

function build_permuted_data(data, perm::Vector{Int})
    N = length(data.morbs)
    morbs_new = MOrbital[]
    for (new_idx, old_idx) in enumerate(perm)
        m = data.morbs[old_idx]
        push!(morbs_new, MOrbital(new_idx, m.orbit, m.tz, m.j2, m.m2, m.eps))
    end
    spe_new = data.spe[perm]
    V_new = data.V[perm, perm, perm, perm]
    return (orbits=data.orbits, morbs=morbs_new, spe=spe_new, V=V_new)
end

function run_fiedler_dmrg(; snt_path::String=joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt"),
                          states_path::String=joinpath(@__DIR__, "ge64_qn4_states.jls"),
                          maxdim_schedule::Vector{Int}=[32, 64, 128, 256, 384])
    data = load_snt_mscheme(snt_path; A_target=64)
    N = length(data.morbs)

    println("Deserializing $states_path to extract 0+_1 mutual information I_ij...")
    E0_orig, psi0_orig, _, _ = deserialize(states_path)
    @printf("Original (unpermuted) 0+_1 energy: %.5f MeV (KSHELL exact: -32.27321 MeV, gap = %.5f MeV)\n",
            E0_orig, E0_orig - (-32.27321))

    I_mat = compute_mutual_info_matrix(psi0_orig, N)
    # Graph Laplacian L = D - I_mat; use weighted Fiedler vector v2 (smallest positive eigenvalue)
    L = Diagonal(vec(sum(I_mat, dims=2))) - I_mat
    F_lap = eigen(Symmetric(L))
    v2 = F_lap.vectors[:, 2]
    perm = sortperm(v2)

    orb_short = ["p1p3/2", "p0f5/2", "p1p1/2", "p0g9/2", "n1p3/2", "n0f5/2", "n1p1/2", "n0g9/2"]
    println("\nFiedler vector λ₂ = ", round(F_lap.values[2]; sigdigits=5),
            " | Reordered 1D MPS chain (first 16 & interleaved p-n pairs):")
    for k in 1:N
        m = data.morbs[perm[k]]
        if k <= 16
            @printf("  site %2d <- orig %2d (%s %+d/2)\n", k, m.idx, orb_short[m.orbit], m.m2)
        end
    end

    data_f = build_permuted_data(data, perm)
    sites_f = build_4qn_sites(data_f)

    println("\nBuilding Fiedler-reordered 4-QN (Z, N, M2, P) Fermionic MPO...")
    t0 = time()
    os = OpSum()
    for p in 1:N
        if abs(data_f.spe[p]) > 1e-12
            os += data_f.spe[p], "N", p
        end
    end
    for p in 1:N, q in (p+1):N, r in 1:N, s in (r+1):N
        val = data_f.V[p, q, r, s]
        if abs(val) > 1e-12
            os += val, "Cdag", p, "Cdag", q, "C", s, "C", r
        end
    end
    H_mpo_f = MPO(os, sites_f; cutoff=1e-10)
    @printf("Fiedler 4-QN MPO built in %.2f s (maxlinkdim = %d)\n", time() - t0, maxlinkdim(H_mpo_f))

    psi_cur = make_sector_init_state(data_f, sites_f, 0, 0; z_val=4, n_val=4)
    println("\nRunning progressive Fiedler 4-QN DMRG (chi = ", maxdim_schedule, ")...")
    flush(stdout)
    E_cur = 0.0
    t_start = time()
    for (sw, chi) in enumerate(maxdim_schedule)
        ns = sw <= 2 ? 2 : 1
        noise_val = chi <= 128 ? 1e-3 * 10.0^(-(sw - 1)) : (chi == 256 ? 1e-6 : 0.0)
        t_sw = time()
        E_cur, psi_cur = dmrg(H_mpo_f, psi_cur; nsweeps=ns, maxdim=fill(chi, ns),
                              cutoff=fill(1e-8, ns), noise=fill(noise_val, ns), outputlevel=1)
        @printf("  [chi=%3d, %.1f s] E_Fiedler(0+_1) = %10.5f MeV (gap to KSHELL = %+.5f MeV, improvement vs orig χ=384 = %+.5f MeV)\n",
                chi, time() - t_sw, E_cur, E_cur - (-32.27321), E0_orig - E_cur)
        flush(stdout)
    end

    out_path = joinpath(@__DIR__, "ge64_fiedler_0p.jls")
    serialize(out_path, (E_cur, psi_cur, perm))
    @printf("\n=== Fiedler 4-QN DMRG Final (%.1f s total): E = %.5f MeV (orig %.5f, KSHELL -32.27321) ===\n",
            time() - t_start, E_cur, E0_orig)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_fiedler_dmrg()
end
