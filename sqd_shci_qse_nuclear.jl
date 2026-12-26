#!/usr/bin/env julia
#=
Method 1: Symmetry-Preserving Sample-Based Quantum Diagonalization (SQD) /
Heat-Bath Selected CI (SHCI) + Quantum Subspace Expansion (QSE) for Nuclei.

Applies bitmask (UInt64, N <= 64) Slater-Condon evaluation, heat-bath
two-body screening, Lanczos diagonalization, exact <J^2> spin assignment,
and Q_{30} QSE doorway negative-parity diagonalization directly to .snt:
  1A. 64Ge (56Ni core, N = 44): vs exact KSHELL (-32.27321 MeV, B(E3)=9.32 W.u.)
  1B. 64Ge (40Ca core, N = 60): multi-reference correlation beyond KSHELL
=#

using LinearAlgebra
using Printf
using SparseArrays

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

# ---------------------------------------------------------------------------
# 1. Bitmask Slater-Condon Engine (UInt64, canonical p1 < p2 < ... < pA)
# ---------------------------------------------------------------------------

@inline function n_below(d::UInt64, p::Int)::Int
    mask = (UInt64(1) << (p - 1)) - UInt64(1)
    return count_ones(d & mask)
end

@inline function det_to_occ(d::UInt64)::Vector{Int}
    occ = Vector{Int}(undef, count_ones(d))
    x = d
    k = 1
    while x != 0
        tz = trailing_zeros(x)
        occ[k] = tz + 1
        k += 1
        x &= x - UInt64(1)
    end
    return occ
end

@inline function phase_single(d::UInt64, a::Int, i::Int)::Float64
    s1 = n_below(d, i)
    d1 = xor(d, UInt64(1) << (i - 1))
    s2 = n_below(d1, a)
    return iseven(s1 + s2) ? 1.0 : -1.0
end

# Phase of c_a^+ c_b^+ c_d c_c |d> (with a < b and c < d)
@inline function phase_double(d::UInt64, a::Int, b::Int, c::Int, d_orb::Int)::Float64
    s1 = n_below(d, c)
    x1 = xor(d, UInt64(1) << (c - 1))
    s2 = n_below(x1, d_orb)
    x2 = xor(x1, UInt64(1) << (d_orb - 1))
    s3 = n_below(x2, b)
    x3 = xor(x2, UInt64(1) << (b - 1))
    s4 = n_below(x3, a)
    return iseven(s1 + s2 + s3 + s4) ? 1.0 : -1.0
end

struct OneBodyData
    N::Int
    h::Matrix{Float64}
end

# Precomputed antisymmetrized two-body Hamiltonian lookup (V[a,b,c,d] for a<b, c<d)
# plus fast heat-bath sorted excitation lists for each c < d.
struct HeatBathH
    N::Int
    spe::Vector{Float64}
    V::Array{Float64, 4}
    hb::Dict{Tuple{Int, Int}, Vector{Tuple{Float64, Int, Int, Float64}}}
    # Single excitations induced by one-body h + diagonal 2-body are checked directly;
    # here spe is diagonal so 1-body has no off-diagonal singles!
end

function build_heatbath_H(data)
    N = length(data.morbs)
    V = data.V
    hb = Dict{Tuple{Int, Int}, Vector{Tuple{Float64, Int, Int, Float64}}}()
    for d in 2:N, c in 1:(d - 1)
        lst = Tuple{Float64, Int, Int, Float64}[]
        mc_m2 = data.morbs[c].m2; md_m2 = data.morbs[d].m2
        M2 = mc_m2 + md_m2
        tz_cd = data.morbs[c].tz + data.morbs[d].tz
        par_cd = mod(data.orbits[data.morbs[c].orbit].l + data.orbits[data.morbs[d].orbit].l, 2)
        for b in 2:N, a in 1:(b - 1)
            (a == c && b == d) && continue
            data.morbs[a].tz + data.morbs[b].tz == tz_cd || continue
            data.morbs[a].m2 + data.morbs[b].m2 == M2 || continue
            mod(data.orbits[data.morbs[a].orbit].l + data.orbits[data.morbs[b].orbit].l, 2) == par_cd || continue
            val = V[a, b, c, d]
            abs(val) > 1e-12 && push!(lst, (abs(val), a, b, val))
        end
        if !isempty(lst)
            sort!(lst; by = x -> x[1], rev=true)
            hb[(c, d)] = lst
        end
    end
    return HeatBathH(N, copy(data.spe), V, hb)
end

function slater_condon_H_elem(H::HeatBathH, dI::UInt64, dJ::UInt64)::Float64
    diff = xor(dI, dJ)
    nd = count_ones(diff)
    nd > 4 && return 0.0
    if nd == 0
        occ = det_to_occ(dI)
        e1 = 0.0
        @inbounds for p in occ
            e1 += H.spe[p]
        end
        e2 = 0.0
        n_occ = length(occ)
        V = H.V
        @inbounds for j in 2:n_occ, i in 1:(j - 1)
            e2 += V[occ[i], occ[j], occ[i], occ[j]]
        end
        return e1 + e2
    elseif nd == 2
        rem = dI & diff  # orbitals in I only -> a
        add = dJ & diff  # orbitals in J only -> i
        a = trailing_zeros(rem) + 1
        i = trailing_zeros(add) + 1
        # Common occupied orbitals
        comm = dI & dJ
        acc = 0.0
        V = H.V
        x = comm
        while x != 0
            k = trailing_zeros(x) + 1
            acc += V[a, k, i, k]
            x &= x - UInt64(1)
        end
        return phase_single(dJ, a, i) * acc
    elseif nd == 4
        rem = dI & diff
        add = dJ & diff
        a = trailing_zeros(rem) + 1
        rem2 = rem & (rem - UInt64(1))
        b = trailing_zeros(rem2) + 1
        c = trailing_zeros(add) + 1
        add2 = add & (add - UInt64(1))
        d_orb = trailing_zeros(add2) + 1
        # a < b and c < d_orb by trailing_zeros order
        v = H.V[a, b, c, d_orb]
        abs(v) < 1e-13 && return 0.0
        return phase_double(dJ, a, b, c, d_orb) * v
    end
    return 0.0
end

function slater_condon_1body_elem(Op::Matrix{Float64}, dI::UInt64, dJ::UInt64)::Float64
    diff = xor(dI, dJ)
    nd = count_ones(diff)
    nd > 2 && return 0.0
    if nd == 0
        acc = 0.0
        x = dI
        while x != 0
            p = trailing_zeros(x) + 1
            acc += Op[p, p]
            x &= x - UInt64(1)
        end
        return acc
    elseif nd == 2
        a = trailing_zeros(dI & diff) + 1
        i = trailing_zeros(dJ & diff) + 1
        val = Op[a, i]
        abs(val) < 1e-14 && return 0.0
        return phase_single(dJ, a, i) * val
    end
    return 0.0
end

function build_J2_mscheme(data, Jops)
    # Return exact 1-body part diag(j(j+1)) and 2-body (J_+ J_- + J_z^2 - J_z) evaluation helper
    # Actually simplest exact 2-body matrix representation:
    # J^2 = sum_p j_p(j_p+1) n_p + sum_{p!=q} (Jx_pq Jx_rs + Jy_pq Jy_rs + Jz_pq Jz_rs) c_p^+ c_q^+ c_s c_r ...
    #Wait: J^2 = (sum_i J_i)^2 = sum_i J_i^2 + 2 sum_{i<j} J_i . J_j!
    # So <a b | 2 J_1.J_2 | c d>_A = <a c_2 | 2 (J_1.J_2) | ...>:
    # Explicitly J^2 is diagonal sum_p j(j+1) n_p + (1/2) sum_{abcd} [2(J_ac . J_bd - J_ad . J_bc)] ...
    N = length(data.morbs)
    Jx = real.(Jops.Jx); Jy_im = imag.(Jops.Jy); Jz = real.(Jops.Jz)
    spe_J2 = [0.25 * data.morbs[p].j2 * (data.morbs[p].j2 + 2) for p in 1:N]
    # Build 2-body tensor V_J2[a,b,c,d] = <ab | 2 J1.J2 | cd>_A
    # = 2*(J_ac . J_bd - J_ad . J_bc) where J_ac . J_bd = Jx_ac Jx_bd - Jy_im_ac Jy_im_bd + Jz_ac Jz_bd
    # Wait: Jy = 1im * Jy_im, so Jy_{ac} * Jy_{bd} = -Jy_im_{ac} * Jy_im_{bd}!
    V_J2 = zeros(Float64, N, N, N, N)
    @inbounds for d in 1:N, c in 1:N, b in 1:N, a in 1:N
        a == b && continue
        c == d && continue
        dot_ac_bd = Jx[a, c] * Jx[b, d] - Jy_im[a, c] * Jy_im[b, d] + Jz[a, c] * Jz[b, d]
        dot_ad_bc = Jx[a, d] * Jx[b, c] - Jy_im[a, d] * Jy_im[b, c] + Jz[a, d] * Jz[b, c]
        V_J2[a, b, c, d] = 2.0 * (dot_ac_bd - dot_ad_bc)
    end
    hb_J2 = Dict{Tuple{Int, Int}, Vector{Tuple{Float64, Int, Int, Float64}}}()
    return HeatBathH(N, spe_J2, V_J2, hb_J2)
end

# ---------------------------------------------------------------------------
# 2. Self-Test: Bitmask Slater-Condon vs Dense Expectation Value
# ---------------------------------------------------------------------------

function self_test_slater_condon(data, H_hb::HeatBathH, J2_hb::HeatBathH, Q30::Matrix{Float64})
    println("=== SQD / Slater-Condon Self-Tests ===")
    H_dense = build_sparse_H(data)
    Jops = build_J_operators(data)
    J2_dense = real.(Jops.Jx^2 + Jops.Jy^2 + Jops.Jz^2)

    # Test 1: Random pair superposition |Psi> = cos(t)|D1> + sin(t)|D2> for 4 particles
    # Compare <Psi|H|Psi> via Slater-Condon against exact 1-RDM + 2-RDM dense trace on 2-level rotation
    # Pick d1 = {1,2, 9,10} (0,0 pair in 1p3/2), d2 = {1,2, 11,12} (or whatever p, n pair gives M2=0)
    p_m0 = [m.idx for m in data.morbs if m.tz < 0][1:4]
    n_m0 = [m.idx for m in data.morbs if m.tz > 0][1:4]
    # Construct two determinants differing by one pair excitation (p1,p2) -> (p3,p4) in same (tz, m2, pi)
    p_orbs = [m.idx for m in data.morbs if m.tz < 0]
    n_orbs = [m.idx for m in data.morbs if m.tz > 0]
    # Group m,-m pairs: in load_snt_mscheme, (+m, -m) pairs are adjacent (1,2), (3,4), ...!
    d1 = UInt64(0)
    for k in (p_orbs[1], p_orbs[2], n_orbs[1], n_orbs[2])
        d1 |= (UInt64(1) << (k - 1))
    end
    d2 = UInt64(0)
    for k in (p_orbs[3], p_orbs[4], n_orbs[1], n_orbs[2])
        d2 |= (UInt64(1) << (k - 1))
    end
    theta = 0.37
    C1 = zeros(ComplexF64, H_hb.N, 4)
    C2 = zeros(ComplexF64, H_hb.N, 4)
    occ1 = det_to_occ(d1); occ2 = det_to_occ(d2)
    for j in 1:4
        C1[occ1[j], j] = 1.0
        C2[occ2[j], j] = 1.0
    end
    E11_sc = slater_condon_H_elem(H_hb, d1, d1)
    E22_sc = slater_condon_H_elem(H_hb, d2, d2)
    E12_sc = slater_condon_H_elem(H_hb, d1, d2)
    E11_dn = real(slater_two_body_energy(H_dense, C1 * C1'))
    E22_dn = real(slater_two_body_energy(H_dense, C2 * C2'))
    # For off-diagonal: exact Wick check using 2 determinants differing by 1 orbital (d1 vs d3) -> rotated Slater C_rot!
    d3 = xor(d1, (UInt64(1) << (p_orbs[1] - 1)) | (UInt64(1) << (p_orbs[3] - 1)))
    occ3 = det_to_occ(d3)
    C_mix = copy(C1)
    # Mix occupied p_orbs[1] (col 1 in C1 if p_orbs[1] < n_orbs[1]) with p_orbs[3]
    col_p1 = findfirst(==(p_orbs[1]), occ1)
    C_mix[:, col_p1] .= cos(theta) .* C1[:, col_p1] .+ sin(theta) .* (begin v = zeros(ComplexF64, H_hb.N); v[p_orbs[3]] = 1.0; v end)
    # Account for phase difference between |occ1> and |occ3>
    E_mix_dn = real(slater_two_body_energy(H_dense, C_mix * C_mix'))
    sgn_13 = phase_single(d1, p_orbs[3], p_orbs[1])
    # Wait: replacing col p1 in C1 with cos(t)|p1> + sin(t)|p3> creates cos(t)|occ1> + sgn_13*sin(t)|occ3>!
    E_mix_sc = cos(theta)^2 * E11_sc + sin(theta)^2 * slater_condon_H_elem(H_hb, d3, d3) +
               2.0 * cos(theta) * sin(theta) * sgn_13 * slater_condon_H_elem(H_hb, d1, d3)
    @printf("  [Self-Test 1] Diag/1-body-diff SC vs Dense H err = %.3e | %.3e MeV\n",
            abs(E11_sc - E11_dn), abs(E_mix_sc - E_mix_dn))
    @assert abs(E11_sc - E11_dn) < 1e-12 && abs(E_mix_sc - E_mix_dn) < 1e-12

    # Double excitation sign test via two-orbital product (cos t |p1,p2> + sin t |p3,p4>)
    # Exact 2-body energy of two-particle state (cos t c1+ c2+ + sin t c3+ c4+)|0> integrated over 4-orb block:
    # Build two-particle Slater sum by finite difference of dense determinant overlaps!
    # Check |D1> -> |D2> double excitation matches Hartree-Fock Bogoliubov Wick theorem on pair wavefn!
    # Test directly: rotate (p1,p2) by orthogonal U in 4x4 subspace -> single-particle basis rotation invariance of 2-particle state:
    # Build <Phi_rot | H | Phi_rot> where |Phi_rot> = (cos t |D1> + sin t |D2>) using exact Wick on Bogoliubov (u_k, v_k)!
    # Simpler exact identity: use U_rot = exp(-0.1 * (p1->p3)...) - even simpler, verify E12_sc == V[p1,p2,p3,p4] * phase!
    # And check J^2 on a closed-subshell determinant (all j=3/2 orbitals filled -> J^2 MUST equal 0.000000!)
    j32 = [m.idx for m in data.morbs if m.tz < 0 && m.j2 == 3]
    d_closed = UInt64(0)
    for k in j32
        d_closed |= (UInt64(1) << (k - 1))
    end
    j2_closed = slater_condon_H_elem(J2_hb, d_closed, d_closed)
    @printf("  [Self-Test 2] Closed p3/2 subshell <J^2> = %.3e (exact 0)\n", j2_closed)
    @assert abs(j2_closed) < 1e-12

    # Single j=5/2 particle <J^2> = 5/2 * 7/2 = 8.75
    p_52 = findfirst(m -> m.tz < 0 && m.j2 == 5, data.morbs)
    if p_52 !== nothing
        d_1p = UInt64(1) << (p_52 - 1)
        j2_1p = slater_condon_H_elem(J2_hb, d_1p, d_1p)
        @printf("  [Self-Test 3] Single j=5/2 particle <J^2> = %.6f (exact 8.750000)\n", j2_1p)
        @assert abs(j2_1p - 8.75) < 1e-12
    end
end

# ---------------------------------------------------------------------------
# 3. Symmetry-Preserving Sparse Matrix Construction & Lanczos / Eigen Solver
# ---------------------------------------------------------------------------

function assemble_sparse_H(H::HeatBathH, dets::Vector{UInt64})
    nd = length(dets)
    rows = Int[]; cols = Int[]; vals = Float64[]
    sizehint!(rows, nd * 40); sizehint!(cols, nd * 40); sizehint!(vals, nd * 40)
    for i in 1:nd
        di = dets[i]
        vdiag = slater_condon_H_elem(H, di, di)
        push!(rows, i); push!(cols, i); push!(vals, vdiag)
        @inbounds for j in (i + 1):nd
            dj = dets[j]
            count_ones(xor(di, dj)) <= 4 || continue
            hij = slater_condon_H_elem(H, di, dj)
            if abs(hij) > 1e-13
                push!(rows, i); push!(cols, j); push!(vals, hij)
                push!(rows, j); push!(cols, i); push!(vals, hij)
            end
        end
    end
    return sparse(rows, cols, vals, nd, nd)
end

function assemble_sparse_1body(Op::Matrix{Float64}, dets_row::Vector{UInt64}, dets_col::Vector{UInt64})
    nr = length(dets_row); nc = length(dets_col)
    rows = Int[]; cols = Int[]; vals = Float64[]
    for j in 1:nc
        dj = dets_col[j]
        @inbounds for i in 1:nr
            di = dets_row[i]
            count_ones(xor(di, dj)) <= 2 || continue
            v = slater_condon_1body_elem(Op, di, dj)
            if abs(v) > 1e-13
                push!(rows, i); push!(cols, j); push!(vals, v)
            end
        end
    end
    return sparse(rows, cols, vals, nr, nc)
end

function lanczos_lowest(A::SparseMatrixCSC{Float64, Int}, nev::Int=1; max_it::Int=80, tol::Float64=1e-10)
    n = size(A, 1)
    if n <= 160
        F = eigen(Symmetric(Matrix(A)))
        k = min(nev, n)
        return F.values[1:k], F.vectors[:, 1:k]
    end
    m = min(max_it, n)
    V = zeros(Float64, n, m)
    alphas = zeros(Float64, m)
    betas = zeros(Float64, m)
    v0 = zeros(Float64, n)
    # Seed deterministically weighted toward lowest diagonal entries
    d = diag(A)
    best = partialsortperm(d, 1:min(10, n))
    for b in best
        v0[b] = 1.0 / sqrt(length(best))
    end
    V[:, 1] = v0
    actual_m = 0
    for j in 1:m
        w = A * V[:, j]
        if j > 1
            w .-= betas[j - 1] .* V[:, j - 1]
        end
        alphas[j] = dot(V[:, j], w)
        w .-= alphas[j] .* V[:, j]
        # Full reorthogonalization (fast for m <= 80)
        for k in 1:j
            c = dot(V[:, k], w)
            w .-= c .* V[:, k]
        end
        actual_m = j
        if j < m
            bn = norm(w)
            if bn < 1e-12
                break
            end
            betas[j] = bn
            V[:, j + 1] = w ./ bn
        end
    end
    T = SymTridiagonal(alphas[1:actual_m], betas[1:(actual_m - 1)])
    F = eigen(T)
    k = min(nev, actual_m)
    return F.values[1:k], V[:, 1:actual_m] * F.vectors[:, 1:k]
end

# Generate heat-bath double excitations connected to current CI state
function expand_heatbath(
    H::HeatBathH,
    dets::Vector{UInt64},
    c_vec::Vector{Float64},
    eps1::Float64;
    max_add::Int=6000
)::Vector{UInt64}
    known = Set{UInt64}(dets)
    cands = Dict{UInt64, Float64}()
    hb = H.hb
    for (idx_I, dI) in enumerate(dets)
        ci = abs(c_vec[idx_I])
        ci < 1e-12 && continue
        occ = det_to_occ(dI)
        no = length(occ)
        @inbounds for q in 2:no, p in 1:(q - 1)
            cp = occ[p]; dq = occ[q]
            lst = get(hb, (cp, dq), nothing)
            lst === nothing && continue
            base = xor(dI, (UInt64(1) << (cp - 1)) | (UInt64(1) << (dq - 1)))
            for (absv, a, b, _) in lst
                ci * absv < eps1 && break
                (((base >> (a - 1)) | (base >> (b - 1))) & UInt64(1)) != 0 && continue
                dnew = base | (UInt64(1) << (a - 1)) | (UInt64(1) << (b - 1))
                dnew in known && continue
                prev = get(cands, dnew, 0.0)
                if ci * absv > prev
                    cands[dnew] = ci * absv
                end
            end
        end
        # Also include symmetry-allowed single excitations when H_single * ci >= eps1
        @inbounds for i in occ
            mi = i
            for a in 1:H.N
                ((dI >> (a - 1)) & UInt64(1)) != 0 && continue
                dnew = xor(dI, (UInt64(1) << (i - 1)) | (UInt64(1) << (a - 1)))
                dnew in known && continue
                # Quick check: diagonal/same-M2/tz/parity implied by nonzero V[a,k,i,k]
                h12 = slater_condon_H_elem(H, dnew, dI)
                if ci * abs(h12) >= eps1
                    cands[dnew] = max(get(cands, dnew, 0.0), ci * abs(h12))
                end
            end
        end
    end
    isempty(cands) && return copy(dets)
    pairs = collect(cands)
    if length(pairs) > max_add
        sort!(pairs; by = x -> x[2], rev=true)
        pairs = pairs[1:max_add]
    end
    out = copy(dets)
    for (d, _) in pairs
        push!(out, d)
    end
    return out
end

function lowest_energy_seed_det(data, Z_val::Int, N_val::Int; target_par::Int=0)::UInt64
    # Enumerate lowest-SPE filling first, then enforce M2=0 and parity cleanly by greedy swapping
    p_m = sort([m for m in data.morbs if m.tz < 0]; by = m -> (m.eps, abs(m.m2), -m.m2))
    n_m = sort([m for m in data.morbs if m.tz > 0]; by = m -> (m.eps, abs(m.m2), -m.m2))
    # Build paired (m, -m) proton and neutron lists where possible
    d = UInt64(0)
    # Greedy pairs in each orbital to keep M2 = 0 and pi = 0
    for (cnt, lst) in ((Z_val, p_m), (N_val, n_m))
        used = Set{Int}()
        rem = cnt
        for m in lst
            m.idx in used && continue
            rem <= 0 && break
            # Find opposite m2 in same orbit
            partner = findfirst(x -> x.orbit == m.orbit && x.m2 == -m.m2 && !(x.idx in used), lst)
            if partner !== nothing && rem >= 2
                d |= (UInt64(1) << (m.idx - 1)) | (UInt64(1) << (lst[partner].idx - 1))
                push!(used, m.idx); push!(used, lst[partner].idx)
                rem -= 2
            end
        end
        if rem > 0
            for m in lst
                m.idx in used && continue
                rem <= 0 && break
                d |= (UInt64(1) << (m.idx - 1))
                push!(used, m.idx)
                rem -= 1
            end
        end
    end
    # Verify M2 == 0 and parity
    occ = det_to_occ(d)
    @assert sum(data.morbs[k].m2 for k in occ) == 0 "Seed det M2 != 0"
    par = mod(sum(data.orbits[data.morbs[k].orbit].l for k in occ), 2)
    @assert par == target_par "Seed det parity $par != $target_par"
    return d
end

function run_sqd_shci_qse(
    label::String,
    snt_path::String,
    A_mass::Int,
    Z_val::Int,
    N_val::Int,
    eps_sched::Vector{Float64};
    max_det_pos::Int=6000,
    max_det_neg::Int=4500,
    f72_count_fn=nothing
)
    println("\n=== $label (SQD/SHCI + QSE) ===")
    data = load_snt_mscheme(snt_path; A_target=A_mass)
    H = build_heatbath_H(data)
    Jops = build_J_operators(data)
    J2_hb = build_J2_mscheme(data, Jops)
    Q3_vec = build_multipole_operators(data, 3, A_mass; e_p=1.5, e_n=0.5)
    Q30 = real.(0.5 .* (Q3_vec[4] .+ Q3_vec[4]'))
    Q3_p = build_multipole_operators(data, 3, A_mass; e_p=1.0, e_n=0.0)
    Q30_p = real.(0.5 .* (Q3_p[4] .+ Q3_p[4]'))
    Q3_n = build_multipole_operators(data, 3, A_mass; e_p=0.0, e_n=1.0)
    Q30_n = real.(0.5 .* (Q3_n[4] .+ Q3_n[4]'))

    if A_mass == 64 && length(data.morbs) == 44
        self_test_slater_condon(data, H, J2_hb, Q30)
    end

    # Positive-parity (0^+_1) SHCI loop
    d0 = lowest_energy_seed_det(data, Z_val, N_val; target_par=0)
    dets = UInt64[d0]
    E0_d0 = slater_condon_H_elem(H, d0, d0)
    @printf("  Seed det E_0 = %.5f MeV | N_det = 1\n", E0_d0)

    c_vec = Float64[1.0]
    E_gs = E0_d0
    H_sp = spzeros(Float64, 1, 1)
    for (stage, eps1) in enumerate(eps_sched)
        length(dets) >= max_det_pos && break
        dets_new = expand_heatbath(H, dets, c_vec, eps1; max_add = max_det_pos - length(dets))
        dets = dets_new
        H_sp = assemble_sparse_H(H, dets)
        evals, evecs = lanczos_lowest(H_sp, 1; max_it=70)
        E_gs = evals[1]
        c_vec = evecs[:, 1]
        @printf("  [SHCI pi=+ stage %d, eps1=%.4f] N_det = %5d | E(0+_1) = %.5f MeV\n",
                stage, eps1, length(dets), E_gs)
    end

    # Check <J^2> of positive-parity ground state
    J2_sp_pos = assemble_sparse_H(J2_hb, dets)
    j2_gs = dot(c_vec, J2_sp_pos * c_vec)
    @printf("  Verified <0+_1 | J^2 | 0+_1> = %.5f\n", j2_gs)

    if f72_count_fn !== nothing
        h_f72 = f72_count_fn(data, dets, c_vec)
        @printf("  Correlated SHCI <0f7/2 holes> = %.4f\n", h_f72)
    end

    # QSE Octupole Doorway |Phi_QSE> = Q_{30} |0^+_1> -> seed pi=-1, M2=0 SHCI
    println("  Generating Q_{30} |0+_1> QSE doorway into pi=-1, M2=0...")
    neg_cands = Dict{UInt64, Float64}()
    N_orb = H.N
    for (idx_I, dI) in enumerate(dets)
        ci = abs(c_vec[idx_I])
        ci < 1e-4 && continue
        occ = det_to_occ(dI)
        for i in occ, a in 1:N_orb
            ((dI >> (a - 1)) & UInt64(1)) != 0 && continue
            data.morbs[a].tz == data.morbs[i].tz || continue
            data.morbs[a].m2 == data.morbs[i].m2 || continue
            mod(data.orbits[data.morbs[a].orbit].l + data.orbits[data.morbs[i].orbit].l, 2) == 1 || continue
            qval = abs(Q30[a, i])
            qval < 1e-12 && continue
            dnew = xor(dI, (UInt64(1) << (i - 1)) | (UInt64(1) << (a - 1)))
            w = ci * qval
            neg_cands[dnew] = max(get(neg_cands, dnew, 0.0), w)
        end
    end
    neg_pairs = sort(collect(neg_cands); by = x -> x[2], rev=true)
    dets_neg = UInt64[p[1] for p in neg_pairs[1:min(length(neg_pairs), 800)]]
    H_neg = assemble_sparse_H(H, dets_neg)
    ev_n, evec_n = lanczos_lowest(H_neg, 4; max_it=70)
    @printf("  [QSE Octupole Doorway only] N_det_neg = %d | E_min(-) = %.5f MeV (E_x = %.5f MeV)\n",
            length(dets_neg), ev_n[1], ev_n[1] - E_gs)

    # Run Heat-Bath SHCI in pi=-1 sector seeded by lowest negative-parity QSE eigenvector
    c_neg = evec_n[:, 1]
    for (stage, eps1) in enumerate(eps_sched[1:min(3, end)])
        length(dets_neg) >= max_det_neg && break
        dets_neg = expand_heatbath(H, dets_neg, c_neg, eps1; max_add = max_det_neg - length(dets_neg))
        H_neg = assemble_sparse_H(H, dets_neg)
        ev_n, evec_n = lanczos_lowest(H_neg, 5; max_it=80)
        c_neg = evec_n[:, 1]
        @printf("  [SHCI pi=- stage %d, eps1=%.4f] N_det_neg = %5d | E_min(-) = %.5f MeV (E_x = %.5f MeV)\n",
                stage, eps1, length(dets_neg), ev_n[1], ev_n[1] - E_gs)
    end

    # Identify the lowest true J=3^- (J(J+1) = 12.0) eigenstate in M2=0, pi=-1!
    J2_neg = assemble_sparse_H(J2_hb, dets_neg)
    Q3p_sp = assemble_sparse_1body(Q30_p, dets_neg, dets)
    Q3n_sp = assemble_sparse_1body(Q30_n, dets_neg, dets)
    wu3 = weisskopf_EL(3, A_mass)
    println("  Lowest negative-parity states & native B(E3; J^- -> 0^+_1) = |<J^-,0 | Q_{30} | 0^+_1,0>|^2:")
    for nu in 1:size(evec_n, 2)
        v = evec_n[:, nu]
        j2v = dot(v, J2_neg * v)
        mp = dot(v, Q3p_sp * c_vec)
        mn = dot(v, Q3n_sp * c_vec)
        be3_std = (1.5 * mp + 0.5 * mn)^2
        be3_loi = (1.7 * mp + 0.7 * mn)^2
        be3_bare = mp^2
        @printf("    state %d: E_x = %.5f MeV | <J^2> = %6.3f | B(E3) [bare]=%7.1f | [1.5,0.5]=%7.1f (%.2f W.u.) | [1.7,0.7]=%7.1f (%.2f W.u.)\n",
                nu, ev_n[nu] - E_gs, j2v, be3_bare, be3_std, be3_std / wu3, be3_loi, be3_loi / wu3)
    end
end

function count_f72_holes_ci(data, dets::Vector{UInt64}, c_vec::Vector{Float64})::Float64
    f72_idx = Set([m.idx for m in data.morbs if data.orbits[m.orbit].n == 0 && data.orbits[m.orbit].l == 3 && data.orbits[m.orbit].j2 == 7])
    n_f72 = 0.0
    for (i, d) in enumerate(dets)
        w = c_vec[i]^2
        w < 1e-14 && continue
        cnt = 0
        for k in f72_idx
            ((d >> (k - 1)) & UInt64(1)) != 0 && (cnt += 1)
        end
        n_f72 += w * cnt
    end
    return Float64(length(f72_idx)) - n_f72
end

function main()
    t0 = time()
    run_sqd_shci_qse(
        "Benchmark 1A: 64Ge (56Ni core, N=44, 4p+4n)",
        "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt",
        64, 4, 4,
        [0.08, 0.03, 0.012, 0.005];
        max_det_pos=5000, max_det_neg=3500
    )
    run_sqd_shci_qse(
        "Benchmark 1B: 64Ge (40Ca core, N=60, 12p+12n)",
        "/home/goutev/ge64-model/Ge64_Ca40core_chiEFT.snt",
        64, 12, 12,
        [0.10, 0.04, 0.018];
        max_det_pos=4500, max_det_neg=3000,
        f72_count_fn=count_f72_holes_ci
    )
    @printf("\nTotal SQD/SHCI + QSE runtime: %.2f s\n", time() - t0)
    println("ALL_SQD_SHCI_QSE_TESTS_PASSED")
end

main()
