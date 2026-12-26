#!/usr/bin/env julia
"""
Canonical Natural-Orbital + Fiedler-Ordered 4-QN (Z, N, M2, P) Fermionic DMRG
Prototype (Approach A) for 64Ge (56Ni core, N = 44 M-scheme orbitals).

Constructs the exact 4-QN-preserving block-diagonal unitary rotation U inside every
(tz, m2, parity) symmetry block by diagonalizing the 1-RDM gamma = <Cdag_a C_b>
of the Fiedler 4-QN DMRG ground state, unitarily transforms (spe -> h_NO, V -> V_NO)
with exact Frobenius/trace/antisymmetry verification, and runs progressive 4-QN
DMRG sweeps (chi = 32 -> 64 -> 128 -> 256 -> 384).
"""

using Dates
using ITensors
using ITensorMPS
using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "ge64_dmrg_fiedler.jl"))

function build_block_natural_orbital_unitary(data, gamma::Matrix{Float64})
    N = length(data.morbs)
    blocks = Dict{Tuple{Int, Int, Int}, Vector{Int}}()
    for m in data.morbs
        orb = data.orbits[m.orbit]
        key = (m.tz, m.m2, mod(orb.l, 2))
        push!(get!(blocks, key, Int[]), m.idx)
    end

    # Verify gamma is 4-QN block-diagonal
    max_offblk = 0.0
    for (k1, idx1) in blocks, (k2, idx2) in blocks
        if k1 != k2 && !isempty(idx1) && !isempty(idx2)
            max_offblk = max(max_offblk, maximum(abs.(gamma[idx1, idx2])))
        end
    end
    @assert max_offblk < 1e-10 "1-RDM gamma violates (tz, m2, P) symmetry: max_offblk=$max_offblk"

    U = zeros(Float64, N, N)
    nat_occ = zeros(Float64, N)
    dom_orig = zeros(Int, N)

    # For each block, diagonalize symmetric gamma[idxs, idxs]
    # Assign column p back to dominant original orbital greedily within the block (1-to-1)
    used_cols = Set{Int}()
    for (_, idxs) in blocks
        F = eigen(Symmetric(gamma[idxs, idxs]))
        ord = sortperm(F.values; rev=true)
        U_blk = F.vectors[:, ord]
        occ_blk = F.values[ord]

        # Ensure deterministic sign convention on columns (largest magnitude entry positive)
        for c in 1:length(idxs)
            kmax = argmax(abs.(U_blk[:, c]))
            if U_blk[kmax, c] < 0
                U_blk[:, c] .= -U_blk[:, c]
            end
        end

        U[idxs, idxs] .= U_blk
        for (c, col_idx) in enumerate(idxs)
            nat_occ[col_idx] = occ_blk[c]
        end

        # Map each original index in idxs to a unique canonical index in idxs
        # by matching occupation rank so Fiedler ordering transfers cleanly 1-to-1
        orig_ord = sortperm([gamma[a, a] for a in idxs]; rev=true)
        for r in 1:length(idxs)
            col_idx = idxs[r]
            orig_idx = idxs[orig_ord[r]]
            dom_orig[col_idx] = orig_idx
        end
    end

    Ut = transpose(U)
    @assert norm(Ut * U - Matrix{Float64}(I, N, N)) < 1e-13 "Natural-orbital U not orthogonal"
    return U, nat_occ, dom_orig, max_offblk
end

function transform_two_body(Ut::AbstractMatrix{Float64}, V::Array{Float64, 4})
    N = size(V, 1)
    V1 = permutedims(reshape(Ut * reshape(V, N, N^3), N, N, N, N), (2, 1, 3, 4))
    V2 = permutedims(reshape(Ut * reshape(V1, N, N^3), N, N, N, N), (2, 1, 3, 4))
    V3 = permutedims(reshape(Ut * reshape(permutedims(V2, (3, 1, 2, 4)), N, N^3), N, N, N, N), (2, 3, 1, 4))
    V4 = permutedims(reshape(Ut * reshape(permutedims(V3, (4, 1, 2, 3)), N, N^3), N, N, N, N), (2, 3, 4, 1))
    return V4
end

function build_no_permuted_data(data, h_no::Matrix{Float64}, V_no::Array{Float64, 4}, perm_no::Vector{Int})
    N = length(data.morbs)
    morbs_new = MOrbital[]
    for (new_idx, old_no_idx) in enumerate(perm_no)
        m = data.morbs[old_no_idx]
        push!(morbs_new, MOrbital(new_idx, m.orbit, m.tz, m.j2, m.m2, h_no[old_no_idx, old_no_idx]))
    end
    h_p = h_no[perm_no, perm_no]
    V_p = V_no[perm_no, perm_no, perm_no, perm_no]
    return (orbits=data.orbits, morbs=morbs_new, spe=diag(h_p), h=h_p, V=V_p)
end

function run_canonical_no_dmrg(; snt_path::String=joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt"),
                               fiedler_path::String=joinpath(@__DIR__, "ge64_fiedler_0p.jls"),
                               maxdim_schedule::Vector{Int}=[32, 64, 128, 256, 384])
    out_txt = joinpath(@__DIR__, "runs", "64Ge", "ge64_canonical_no_dmrg.txt")
    mkpath(dirname(out_txt))
    buf = IOBuffer()
    function logp(s::AbstractString)
        print(stdout, s)
        print(buf, s)
        flush(stdout)
    end

    logp(@sprintf("=== Approach A: Canonical Natural-Orbital 4-QN DMRG (%s) ===\n",
                  Dates.format(now(), "yyyy-mm-dd HH:MM:SS")))

    data = load_snt_mscheme(snt_path; A_target=64)
    N = length(data.morbs)

    E_f, psi_f, perm_f = deserialize(fiedler_path)
    logp(@sprintf("Loaded Fiedler 0+_1 reference: E_Fiedler = %.5f MeV (unpermuted = -30.05600 MeV, KSHELL = -32.27321 MeV)\n",
                  E_f))

    gamma_perm = real.(correlation_matrix(psi_f, "Cdag", "C"))
    gamma = zeros(Float64, N, N)
    gamma[perm_f, perm_f] .= gamma_perm
    gamma .= 0.5 .* (gamma .+ transpose(gamma))

    U, nat_occ, dom_orig, max_offblk = build_block_natural_orbital_unitary(data, gamma)
    Ut = transpose(U)
    h_orig = Matrix{Float64}(Diagonal(data.spe))
    h_no = 0.5 .* (Ut * h_orig * U .+ transpose(Ut * h_orig * U))
    t_c = time()
    V_no = transform_two_body(Ut, data.V)
    dt_c = time() - t_c

    tr_err = abs(tr(h_no) - tr(h_orig))
    h_norm_err = abs(norm(h_no) - norm(h_orig))
    V_norm_err = abs(norm(V_no) - norm(data.V))
    asym12 = maximum(abs.(V_no .+ permutedims(V_no, (2, 1, 3, 4))))
    asym34 = maximum(abs.(V_no .+ permutedims(V_no, (1, 2, 4, 3))))
    u_mix = maximum(abs.(U - Diagonal(diag(U))))

    @assert tr_err < 1e-12
    @assert h_norm_err < 1e-12
    @assert V_norm_err < 1e-10
    @assert asym12 < 1e-12 && asym34 < 1e-12

    logp(@sprintf("Unitary U check: max_offblk=%.3e, ||U'U-I||=%.3e, max|U-diag|=%.4f, max|h_NO off-diag|=%.4f MeV\n",
                  max_offblk, norm(Ut * U - Matrix{Float64}(I, N, N)), u_mix,
                  maximum(abs.(h_no - Diagonal(diag(h_no))))))
    logp(@sprintf("Hamiltonian invariants (%.3fs): |Δtr(h)|=%.3e, |Δ||h|||F|=%.3e, |Δ||V|||F|=%.3e, antisym=%.3e\n",
                  dt_c, tr_err, h_norm_err, V_norm_err, max(asym12, asym34)))

    # Lift Fiedler ordering perm_f onto natural-orbital indices via 1-to-1 rank map dom_orig
    inv_dom = Dict(orig => col for (col, orig) in enumerate(dom_orig))
    perm_no = [inv_dom[orig] for orig in perm_f]
    @assert sort(perm_no) == collect(1:N)

    data_no = build_no_permuted_data(data, h_no, V_no, perm_no)
    sites_no = build_4qn_sites(data_no)

    logp("\nBuilding Natural-Orbital Fiedler 4-QN Fermionic MPO (including off-diag h_NO[p,q])...\n")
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
    logp(@sprintf("MPO built in %.2f s (%d 1-body terms, %d 2-body terms, maxlinkdim = %d)\n",
                  time() - t_mpo, n1, n2, maxlinkdim(H_mpo_no)))

    # Initialize in lowest-energy / highest-occupancy 4p+4n canonical natural-orbital product state
    # while preserving exact M2=0, P=0 via make_sector_init_state
    psi_cur = make_sector_init_state(data_no, sites_no, 0, 0; z_val=4, n_val=4)
    logp(@sprintf("Initial product energy <psi_0|H_NO|psi_0> = %.5f MeV\n", real(inner(psi_cur', H_mpo_no, psi_cur))))
    logp(@sprintf("\nRunning progressive Canonical-NO 4-QN DMRG (chi = %s)...\n", string(maxdim_schedule)))

    E_cur = 0.0
    t_start = time()
    for (sw, chi) in enumerate(maxdim_schedule)
        ns = sw <= 2 ? 2 : 1
        noise_val = chi <= 128 ? 1e-3 * 10.0^(-(sw - 1)) : (chi == 256 ? 1e-6 : 0.0)
        t_sw = time()
        E_cur, psi_cur = dmrg(H_mpo_no, psi_cur; nsweeps=ns, maxdim=fill(chi, ns),
                              cutoff=fill(1e-8, ns), noise=fill(noise_val, ns), outputlevel=1)
        logp(@sprintf("  [chi=%3d, %.1f s] E_NO(0+_1) = %10.5f MeV (gap to KSHELL = %+.5f MeV, gain vs Fiedler = %+.5f MeV)\n",
                      chi, time() - t_sw, E_cur, E_cur - (-32.27321), E_f - E_cur))
    end

    out_jls = joinpath(@__DIR__, "ge64_canonical_no_0p.jls")
    serialize(out_jls, (E_cur, psi_cur, U, perm_no))
    logp(@sprintf("\n=== Canonical-NO 4-QN DMRG Final (%.1f s total): E = %.5f MeV (Fiedler %.5f, orig -30.05600, KSHELL -32.27321) ===\n",
                  time() - t_start, E_cur, E_f))
    write(out_txt, String(take!(buf)))
    println("Saved log to ", out_txt)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_canonical_no_dmrg()
end
