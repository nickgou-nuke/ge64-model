#!/usr/bin/env julia
# Symmetry-Blocked Variational 2-RDM (P/Q/G 2-POS SDP) Lower Bound for 64Ge
# on Ge64_Ni56core_fpg92.snt (4p + 4n, N = 44 M-scheme orbitals).
# Exploits exact (Z, N, M2, P) conservation to block-diagonalize D1, D2 (P), Q2, and G2,
# yielding a rigorous lower bound E_v2RDM <= E_KSHELL <= E_DMRG <= E_HFB.

using JuMP
using Clarabel
using LinearAlgebra
using Printf

const MOI = JuMP.MOI

include(joinpath(@__DIR__, "snt_mscheme.jl"))

function build_blocks(data)
    morbs = data.morbs
    orbits = data.orbits
    N = length(morbs)
    dz = [m.tz < 0 ? 1 : 0 for m in morbs]
    dn = [m.tz > 0 ? 1 : 0 for m in morbs]
    m2 = [m.m2 for m in morbs]
    pr = [mod(orbits[m.orbit].l, 2) for m in morbs]

    # 1-body blocks: (dz, dn, m2, pr)
    blk1 = Dict{NTuple{4, Int}, Vector{Int}}()
    for p in 1:N
        k = (dz[p], dn[p], m2[p], pr[p])
        push!(get!(blk1, k, Int[]), p)
    end

    # 2-body pair blocks (p < q): (dz_p+dz_q, dn_p+dn_q, m2_p+m2_q, pr_p xor pr_q)
    blk2 = Dict{NTuple{4, Int}, Vector{Tuple{Int, Int}}}()
    pair_to_blk2 = Dict{Tuple{Int, Int}, Tuple{NTuple{4, Int}, Int}}()
    for p in 1:N, q in (p+1):N
        k = (dz[p] + dz[q], dn[p] + dn[q], m2[p] + m2[q], xor(pr[p], pr[q]))
        lst = get!(blk2, k, Tuple{Int, Int}[])
        push!(lst, (p, q))
        pair_to_blk2[(p, q)] = (k, length(lst))
    end

    # Particle-hole G blocks (all (p, q)): (dz_p - dz_q, dn_p - dn_q, m2_p - m2_q, pr_p xor pr_q)
    blkG = Dict{NTuple{4, Int}, Vector{Tuple{Int, Int}}}()
    ph_to_blkG = Dict{Tuple{Int, Int}, Tuple{NTuple{4, Int}, Int}}()
    for p in 1:N, q in 1:N
        k = (dz[p] - dz[q], dn[p] - dn[q], m2[p] - m2[q], xor(pr[p], pr[q]))
        lst = get!(blkG, k, Tuple{Int, Int}[])
        push!(lst, (p, q))
        ph_to_blkG[(p, q)] = (k, length(lst))
    end

    return (N=N, dz=dz, dn=dn, m2=m2, pr=pr,
            blk1=blk1, blk2=blk2, pair_to_blk2=pair_to_blk2,
            blkG=blkG, ph_to_blkG=ph_to_blkG)
end

function verify_pqg_maps_on_slater(data, binfo; Z_val::Int=4, N_val::Int=4)
    N = binfo.N
    occ_p = [m.idx for m in data.morbs if m.tz < 0][1:Z_val]
    occ_n = [m.idx for m in data.morbs if m.tz > 0][1:N_val]
    # Random unitary mixing within each (dz, dn, m2, pr) block to test off-diagonals
    rng_U = Matrix{Float64}(I, N, N)
    for (_, idxs) in binfo.blk1
        m = length(idxs)
        if m > 1
            A = sin.(collect(1:m) * collect(1:m)') + 0.3 * I
            Q_loc = Matrix(qr(A).Q)
            rng_U[idxs, idxs] .= Q_loc
        end
    end
    occ_all = vcat(occ_p, occ_n)
    C_occ = rng_U[:, occ_all]
    D1_ref = C_occ * C_occ'

    d2(p, q, r, s) = D1_ref[p, r] * D1_ref[q, s] - D1_ref[p, s] * D1_ref[q, r]
    q2_ref(p, q, r, s) = (p == r ? 1.0 : 0.0) * (q == s ? 1.0 : 0.0) -
                         (p == r ? 1.0 : 0.0) * D1_ref[q, s] -
                         (q == s ? 1.0 : 0.0) * D1_ref[p, r] +
                         (p == s ? 1.0 : 0.0) * D1_ref[q, r] +
                         (q == r ? 1.0 : 0.0) * D1_ref[p, s] +
                         d2(p, q, r, s)
    g2_ref(p, q, r, s) = (q == s ? D1_ref[p, r] : 0.0) + d2(p, s, q, r)

    # Check contraction & PSD of D1, P, Q, G
    err_tr = abs(sum(D1_ref[i, i] for i in 1:N if binfo.dz[i] == 1) - Z_val) +
             abs(sum(D1_ref[i, i] for i in 1:N if binfo.dn[i] == 1) - N_val)
    max_neg = 0.0
    for (_, pairs) in binfo.blk2
        m = length(pairs)
        Pm = [d2(pairs[i]..., pairs[j]...) for i in 1:m, j in 1:m]
        Qm = [q2_ref(pairs[i]..., pairs[j]...) for i in 1:m, j in 1:m]
        max_neg = max(max_neg, -minimum(eigvals(Symmetric(0.5*(Pm+Pm')))),
                               -minimum(eigvals(Symmetric(0.5*(Qm+Qm')))))
    end
    for (_, phs) in binfo.blkG
        m = length(phs)
        Gm = [g2_ref(phs[i]..., phs[j]...) for i in 1:m, j in 1:m]
        max_neg = max(max_neg, -minimum(eigvals(Symmetric(0.5*(Gm+Gm')))))
    end
    @assert err_tr < 1e-12 && max_neg < 1e-12 "PQG map self-check failed: err_tr=$err_tr max_neg=$max_neg"
    @printf("Verified exact symmetry-blocked P/Q/G linear maps on rotated Slater det (err=%.2e).\n", max(err_tr, max_neg))
end

function solve_ge64_v2rdm(; snt_path::String=joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt"),
                          A_target::Int=64,
                          Z_val::Int=4, N_val::Int=4)
    data = load_snt_mscheme(snt_path; A_target=A_target)
    binfo = build_blocks(data)
    N = binfo.N
    verify_pqg_maps_on_slater(data, binfo; Z_val=Z_val, N_val=N_val)

    max_b2 = maximum(length(v) for v in values(binfo.blk2))
    max_bg = maximum(length(v) for v in values(binfo.blkG))
    @printf("Symmetry blocks: %d 1-body | %d 2-body (max dim %d) | %d ph-G (max dim %d)\n",
            length(binfo.blk1), length(binfo.blk2), max_b2, length(binfo.blkG), max_bg)

    model = Model(Clarabel.Optimizer)
    set_optimizer_attribute(model, "verbose", false)
    set_optimizer_attribute(model, "tol_gap_abs", 1e-7)
    set_optimizer_attribute(model, "tol_gap_rel", 1e-7)
    if Clarabel.ldlsolver_is_available(:cholmod)
        set_optimizer_attribute(model, "direct_solve_method", :cholmod)
    end

    # 1-body blocks: 0 <= D1 <= I
    D1_vars = Dict{NTuple{4, Int}, Any}()
    for (k, idxs) in binfo.blk1
        m = length(idxs)
        if m == 1
            v = @variable(model, lower_bound = 0.0, upper_bound = 1.0)
            D1_vars[k] = reshape([v], 1, 1)
        else
            M = @variable(model, [1:m, 1:m], PSD)
            @constraint(model, Symmetric(Matrix{Float64}(I, m, m) - M) in PSDCone())
            D1_vars[k] = M
        end
    end

    idx_to_blk1 = Dict{Int, Tuple{NTuple{4, Int}, Int}}()
    for (k, idxs) in binfo.blk1, (pos, orb_i) in enumerate(idxs)
        idx_to_blk1[orb_i] = (k, pos)
    end
    function d1_entry(p::Int, r::Int)
        kp, pos_p = idx_to_blk1[p]
        kr, pos_r = idx_to_blk1[r]
        kp != kr && return 0.0
        return D1_vars[kp][pos_p, pos_r]
    end

    # Exact particle numbers
    @constraint(model, sum(d1_entry(i, i) for i in 1:N if binfo.dz[i] == 1) == Z_val)
    @constraint(model, sum(d1_entry(i, i) for i in 1:N if binfo.dn[i] == 1) == N_val)

    # 2-body P blocks (D2 >= 0) and Q blocks (Q2 >= 0)
    P_vars = Dict{NTuple{4, Int}, Any}()
    for (k, pairs) in binfo.blk2
        m = length(pairs)
        if m == 1
            P_vars[k] = reshape([@variable(model, lower_bound = 0.0)], 1, 1)
        else
            P_vars[k] = @variable(model, [1:m, 1:m], PSD)
        end
    end

    function d2_expr(p::Int, q::Int, r::Int, s::Int)
        (p == q || r == s) && return AffExpr(0.0)
        sgn = 1.0
        pp, qq = p, q
        if pp > qq
            pp, qq = qq, pp
            sgn = -sgn
        end
        rr, ss = r, s
        if rr > ss
            rr, ss = ss, rr
            sgn = -sgn
        end
        kpq, idx_pq = binfo.pair_to_blk2[(pp, qq)]
        krs, idx_rs = binfo.pair_to_blk2[(rr, ss)]
        kpq != krs && return AffExpr(0.0)
        return sgn * P_vars[kpq][idx_pq, idx_rs]
    end

    # Species-resolved 2-RDM -> 1-RDM contractions
    for (k1, idxs) in binfo.blk1
        m = length(idxs)
        is_p = (k1[1] == 1)
        same_species = [q for q in 1:N if (binfo.dz[q] == 1) == is_p]
        other_species = [q for q in 1:N if (binfo.dz[q] == 1) != is_p]
        n_same = is_p ? (Z_val - 1) : (N_val - 1)
        n_other = is_p ? N_val : Z_val
        for a in 1:m, b in a:m
            p = idxs[a]; r = idxs[b]
            @constraint(model, sum(d2_expr(p, q, r, q) for q in same_species) == n_same * D1_vars[k1][a, b])
            @constraint(model, sum(d2_expr(p, q, r, q) for q in other_species) == n_other * D1_vars[k1][a, b])
        end
    end

    # Q-condition: Q2 >= 0 on every 2-body block
    for (k, pairs) in binfo.blk2
        m = length(pairs)
        Qm = Matrix{AffExpr}(undef, m, m)
        for i in 1:m, j in i:m
            p, q = pairs[i]
            r, s = pairs[j]
            ex = ((p == r && q == s) ? 1.0 : 0.0) -
                 (p == r ? d1_entry(q, s) : 0.0) -
                 (q == s ? d1_entry(p, r) : 0.0) +
                 (p == s ? d1_entry(q, r) : 0.0) +
                 (q == r ? d1_entry(p, s) : 0.0) +
                 P_vars[k][i, j]
            Qm[i, j] = ex
            Qm[j, i] = ex
        end
        if m == 1
            @constraint(model, Qm[1, 1] >= 0.0)
        else
            @constraint(model, Symmetric(Qm) in PSDCone())
        end
    end

    # G-condition: G2 >= 0 on every particle-hole block
    for (k, phs) in binfo.blkG
        m = length(phs)
        Gm = Matrix{AffExpr}(undef, m, m)
        for i in 1:m, j in i:m
            p, q = phs[i]
            r, s = phs[j]
            ex = (q == s ? d1_entry(p, r) : AffExpr(0.0)) + d2_expr(p, s, q, r)
            Gm[i, j] = ex
            Gm[j, i] = ex
        end
        if m == 1
            @constraint(model, Gm[1, 1] >= 0.0)
        else
            @constraint(model, Symmetric(Gm) in PSDCone())
        end
    end

    # Hamiltonian objective
    obj = AffExpr(0.0)
    for i in 1:N
        abs(data.spe[i]) > 1e-12 && add_to_expression!(obj, data.spe[i], d1_entry(i, i))
    end
    for (k, pairs) in binfo.blk2
        m = length(pairs)
        for i in 1:m, j in 1:m
            p, q = pairs[i]; r, s = pairs[j]
            v = data.V[p, q, r, s]
            abs(v) > 1e-12 && add_to_expression!(obj, v, P_vars[k][i, j])
        end
    end
    @objective(model, Min, obj)

    println("Solving symmetry-blocked P/Q/G v2RDM SDP with Clarabel...")
    flush(stdout)
    t0 = time()
    optimize!(model)
    dt = time() - t0
    stat = termination_status(model)
    stat == MOI.OPTIMAL || error("Clarabel did not reach MOI.OPTIMAL (got $stat) for $(basename(snt_path)) (Z_val=$Z_val, N_val=$N_val)")
    E_sdp = objective_value(model)
    E_dual = dual_objective_value(model)
    duality_gap = abs(E_sdp - E_dual)
    @printf("Clarabel status: %s (%.2f s)\n", string(stat), dt)
    @printf("E_v2RDM primal (P/Q/G lower bound) = %12.6f MeV\n", E_sdp)
    @printf("E_v2RDM dual_objective_value       = %12.6f MeV\n", E_dual)
    @printf("Duality gap |primal - dual|        = %12.3e MeV\n", duality_gap)
    if basename(snt_path) == "Ge64_Ni56core_fpg92.snt" && Z_val == 4 && N_val == 4
        @printf("Exact KSHELL 0+_1                  =  -32.273210 MeV  (gap = %.6f MeV)\n", -32.27321 - E_sdp)
    end

    # Subshell occupancies from converged v2RDM 1-RDM
    D1_val = zeros(Float64, N)
    for i in 1:N
        k, pos = idx_to_blk1[i]
        D1_val[i] = value(D1_vars[k][pos, pos])
    end
    n_p_orbs = count(o -> o.tz < 0, data.orbits)
    println("\nv2RDM Subshell Occupancies:")
    for s in 1:n_p_orbs
        op = sum(D1_val[idx] for idx in data.orb_to_morbs[s])
        on = sum(D1_val[idx] for idx in data.orb_to_morbs[s + n_p_orbs])
        @printf("  %-10s : p=%.3f | n=%.3f\n", data.orbits[s].name, op, on)
    end
    flush(stdout)
    return (status=stat, objective_value=E_sdp, dual_objective_value=E_dual,
            duality_gap=duality_gap, runtime_s=dt, D1_occ=D1_val)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if haskey(ENV, "SNT_PATH")
        snt_p = ENV["SNT_PATH"]
        a_tgt = parse(Int, get(ENV, "TARGET_A", "64"))
        zv = parse(Int, get(ENV, "Z_VAL", "4"))
        nv = parse(Int, get(ENV, "N_VAL", "4"))
        println("=== v2RDM SDP on $(basename(snt_p)) (Z_val=$zv, N_val=$nv, A_target=$a_tgt) ===")
        solve_ge64_v2rdm(; snt_path=snt_p, A_target=a_tgt, Z_val=zv, N_val=nv)
    else
        mg_snt = joinpath(@__DIR__, "Mg24_O16core_chiEFT.snt")
        if isfile(mg_snt)
            println("=== 24Mg (Z=4, N=4) on Mg24_O16core_chiEFT.snt P/Q/G v2RDM SDP ===")
            solve_ge64_v2rdm(; snt_path=mg_snt, A_target=24, Z_val=4, N_val=4)
            println()
        end
        println("=== 64Ge (Z=4, N=4) on Ge64_Ni56core_fpg92.snt P/Q/G v2RDM SDP ===")
        solve_ge64_v2rdm(; snt_path=joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt"), A_target=64, Z_val=4, N_val=4)
        println("\n=== 64Ga (Z=3, N=5) on Ge64_Ni56core_fpg92.snt P/Q/G v2RDM SDP ===")
        solve_ge64_v2rdm(; snt_path=joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt"), A_target=64, Z_val=3, N_val=5)
    end
end
