# Exact .snt (KSHELL J-scheme) to m-scheme Hamiltonian parser and verifier
# for 64Ge (56Ni core + fp+g9/2, 44 single-particle m-orbitals).

using LinearAlgebra

struct SntOrbit
    idx::Int      # 1..8 in .snt
    n::Int
    l::Int
    j2::Int       # 2*j
    tz::Int       # -1 = proton, +1 = neutron
    name::String
end

struct MOrbital
    idx::Int      # 1..44 in DMRG/m-scheme order
    orbit::Int    # 1..8
    tz::Int       # -1 (proton) or +1 (neutron)
    j2::Int
    m2::Int       # 2*m
    eps::Float64  # single-particle energy
end

function _cg_racah(j1_2::Int, m1_2::Int, j2_2::Int, m2_2::Int, J2::Int, M2::Int)::Float64
    if m1_2 + m2_2 != M2
        return 0.0
    end
    if J2 < abs(j1_2 - j2_2) || J2 > j1_2 + j2_2 || ((j1_2 + j2_2 + J2) & 1) != 0
        return 0.0
    end
    if abs(m1_2) > j1_2 || abs(m2_2) > j2_2 || abs(M2) > J2
        return 0.0
    end
    a1 = (j1_2 + j2_2 - J2) ÷ 2
    a2 = (j1_2 - j2_2 + J2) ÷ 2
    a3 = (-j1_2 + j2_2 + J2) ÷ 2
    a4 = (j1_2 + j2_2 + J2) ÷ 2 + 1
    b1 = (j1_2 + m1_2) ÷ 2
    b2 = (j1_2 - m1_2) ÷ 2
    b3 = (j2_2 + m2_2) ÷ 2
    b4 = (j2_2 - m2_2) ÷ 2
    b5 = (J2 + M2) ÷ 2
    b6 = (J2 - M2) ÷ 2

    pref = sqrt(Float64(J2 + 1) *
        Float64(factorial(big(a1)) * factorial(big(a2)) * factorial(big(a3))) /
        Float64(factorial(big(a4))) *
        Float64(factorial(big(b1)) * factorial(big(b2)) * factorial(big(b3)) *
                factorial(big(b4)) * factorial(big(b5)) * factorial(big(b6))))

    kmin = max(0, (j2_2 - J2 - m1_2) ÷ 2, (j1_2 - J2 + m2_2) ÷ 2)
    kmax = min(a1, b2, b3)
    s = 0.0
    for k in kmin:kmax
        denom = Float64(factorial(big(k)) *
                        factorial(big(a1 - k)) *
                        factorial(big(b2 - k)) *
                        factorial(big(b3 - k)) *
                        factorial(big((J2 - j2_2 + m1_2) ÷ 2 + k)) *
                        factorial(big((J2 - j1_2 - m2_2) ÷ 2 + k)))
        s += (isodd(k) ? -1.0 : 1.0) / denom
    end
    return pref * s
end

function _clean_tokens(line::AbstractString)::Vector{String}
    s = split(line, '!')[1]
    return split(strip(s))
end

"""
    load_snt_mscheme(path::AbstractString; A_target::Int=64)

Parses a KSHELL `.snt` file, orders the 44 m-scheme orbitals by shell `(p 1p3/2, n 1p3/2, ...)`
with `(m, -m)` time-reversed pairs adjacent, and returns a named tuple `(orbits, morbs, spe, V, tbmes)`
where `V[p, q, r, s] = ⟨p q | V | r s⟩_A` is the full antisymmetrized 4-index m-scheme tensor
verified against all J-scheme TBMEs in the file.
"""
function load_snt_mscheme(path::AbstractString; A_target::Int=64)
    lines = readlines(path)
    toks_list = Vector{Vector{String}}()
    for ln in lines
        tk = _clean_tokens(ln)
        !isempty(tk) && push!(toks_list, tk)
    end

    idx = 1
    np_orbs = parse(Int, toks_list[idx][1])
    nn_orbs = parse(Int, toks_list[idx][2])
    n_orbs = np_orbs + nn_orbs
    idx += 1

    orbits = Vector{SntOrbit}(undef, n_orbs)
    for o in 1:n_orbs
        tk = toks_list[idx]; idx += 1
        k = parse(Int, tk[1])
        n = parse(Int, tk[2])
        l = parse(Int, tk[3])
        j2 = parse(Int, tk[4])
        tz = parse(Int, tk[5])
        sp = tz < 0 ? "p" : "n"
        orbits[k] = SntOrbit(k, n, l, j2, tz, "$(sp) $(n)l$(l)_$(j2)/2")
    end

    n_spe = parse(Int, toks_list[idx][1]); idx += 1
    spe_orb = zeros(Float64, n_orbs)
    for _ in 1:n_spe
        tk = toks_list[idx]; idx += 1
        a = parse(Int, tk[1])
        b = parse(Int, tk[2])
        val = parse(Float64, tk[3])
        @assert a == b "Off-diagonal one-body terms not supported in spe_orb"
        spe_orb[a] = val
    end

    n_tbme = parse(Int, toks_list[idx][1])
    mass_flag = parse(Int, toks_list[idx][2])
    A_ref = parse(Float64, toks_list[idx][3])
    p_mass = parse(Float64, toks_list[idx][4])
    idx += 1

    mass_scale = mass_flag == 1 ? (Float64(A_target) / A_ref) ^ p_mass : 1.0

    # Group paired shells (1,5), (2,6), (3,7), (4,8) and time-reversed (m, -m) pairs
    shell_order = Int[]
    for s in 1:np_orbs
        push!(shell_order, s)
        push!(shell_order, s + np_orbs)
    end

    morbs = MOrbital[]
    orb_m_to_idx = Dict{Tuple{Int, Int}, Int}()
    orb_to_morbs = [Int[] for _ in 1:n_orbs]

    for o in shell_order
        j2 = orbits[o].j2
        # m2 from j2 down to 1 in steps of -2, placing (+m, -m) adjacent
        for m2_pos in j2:-2:1
            for m2 in (m2_pos, -m2_pos)
                k_idx = length(morbs) + 1
                push!(morbs, MOrbital(k_idx, o, orbits[o].tz, j2, m2, spe_orb[o]))
                orb_m_to_idx[(o, m2)] = k_idx
                push!(orb_to_morbs[o], k_idx)
            end
        end
    end

    N_m = length(morbs)
    spe = [m.eps for m in morbs]
    V = zeros(Float64, N_m, N_m, N_m, N_m)

    function add_directed_tbme!(a::Int, b::Int, c::Int, d::Int, J::Int, v_nas::Float64)
        J2 = 2 * J
        Nab = (a == b) ? sqrt(2.0) : 1.0
        Ncd = (c == d) ? sqrt(2.0) : 1.0
        v_raw_unnorm = v_nas * Nab * Ncd
        # For a < b, an antisymmetrized pair satisfies <a b|V|c d>_A = v_unnorm = -<b a|V|c d>_A
        # When a == b, summing C_J(p,q) C_J(r,s) directly over all p,q in orb(a) vanishes for odd J
        # and automatically equals the antisymmetrized bracket for even J.
        for p in orb_to_morbs[a], q in orb_to_morbs[b]
            (p == q) && continue
            mp = morbs[p].m2; mq = morbs[q].m2
            M2 = mp + mq
            abs(M2) > J2 && continue
            cpq = _cg_racah(orbits[a].j2, mp, orbits[b].j2, mq, J2, M2)
            cpq == 0.0 && continue
            for r in orb_to_morbs[c], s in orb_to_morbs[d]
                (r == s) && continue
                mr = morbs[r].m2; ms = morbs[s].m2
                mr + ms != M2 && continue
                crs = _cg_racah(orbits[c].j2, mr, orbits[d].j2, ms, J2, M2)
                crs == 0.0 && continue
                val = v_raw_unnorm * cpq * crs
                V[p, q, r, s] += val
                if a != b
                    V[q, p, r, s] -= val
                end
                if c != d
                    V[p, q, s, r] -= val
                end
                if a != b && c != d
                    V[q, p, s, r] += val
                end
            end
        end
    end

    # Deduplicate/overwrite by (a, b, c, d, J) matching KSHELL's last-entry-wins table semantics
    tbme_map = Dict{NTuple{5, Int}, Float64}()
    tbme_keys = NTuple{5, Int}[]
    for _ in 1:n_tbme
        tk = toks_list[idx]; idx += 1
        a = parse(Int, tk[1])
        b = parse(Int, tk[2])
        c = parse(Int, tk[3])
        d = parse(Int, tk[4])
        J = parse(Int, tk[5])
        v_nas = parse(Float64, tk[6]) * mass_scale
        key = (a, b, c, d, J)
        if !haskey(tbme_map, key)
            push!(tbme_keys, key)
        end
        tbme_map[key] = v_nas
    end

    tbmes = Vector{NamedTuple{(:a, :b, :c, :d, :J, :val), Tuple{Int, Int, Int, Int, Int, Float64}}}()
    for key in tbme_keys
        a, b, c, d, J = key
        v_nas = tbme_map[key]
        push!(tbmes, (a=a, b=b, c=c, d=d, J=J, val=v_nas))
        add_directed_tbme!(a, b, c, d, J, v_nas)
        if (a, b) != (c, d)
            add_directed_tbme!(c, d, a, b, J, v_nas)
        end
    end

    # Round-trip check against every J-scheme TBME in the file
    max_j_err = 0.0
    for t in tbmes
        J2 = 2 * t.J
        Nab = (t.a == t.b) ? sqrt(2.0) : 1.0
        Ncd = (t.c == t.d) ? sqrt(2.0) : 1.0
        # Evaluate <ab; J M=0 or min|V|cd; J M> from V[p,q,r,s]
        M2 = isodd(J2) ? 1 : 0
        rec = 0.0
        for p in orb_to_morbs[t.a], q in orb_to_morbs[t.b]
            (p == q) && continue
            morbs[p].m2 + morbs[q].m2 != M2 && continue
            cpq = _cg_racah(orbits[t.a].j2, morbs[p].m2, orbits[t.b].j2, morbs[q].m2, J2, M2)
            for r in orb_to_morbs[t.c], s in orb_to_morbs[t.d]
                (r == s) && continue
                morbs[r].m2 + morbs[s].m2 != M2 && continue
                crs = _cg_racah(orbits[t.c].j2, morbs[r].m2, orbits[t.d].j2, morbs[s].m2, J2, M2)
                rec += cpq * V[p, q, r, s] * crs
            end
        end
        rec /= (Nab * Ncd)
        max_j_err = max(max_j_err, abs(rec - t.val))
    end

    return (orbits=orbits, morbs=morbs, spe=spe, V=V, tbmes=tbmes,
            orb_to_morbs=orb_to_morbs, mass_scale=mass_scale, max_j_err=max_j_err)
end

if abspath(PROGRAM_FILE) == @__FILE__
    data = load_snt_mscheme(joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt"); A_target=64)
    println("Parsed N_m = ", length(data.morbs), " orbitals, mass_scale = ", round(data.mass_scale, digits=6))
    println("Max J-scheme round-trip error across ", length(data.tbmes), " TBMEs: ", data.max_j_err)
    V = data.V
    asym_err = max(maximum(abs.(V .+ permutedims(V, (2,1,3,4)))),
                   maximum(abs.(V .+ permutedims(V, (1,2,4,3)))))
    herm_err = maximum(abs.(V .- permutedims(V, (3,4,1,2))))
    println("Max antisymmetry error: ", asym_err, " | Max Hermiticity error: ", herm_err)
end
