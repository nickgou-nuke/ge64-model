#!/usr/bin/env julia
"""
Multi-Nucleus Broader-Scope Calculations for the 40Ca(32S, x p y n z alpha) Campaign
around 64Ge (72Kr* compound nucleus, E_beam = 125 MeV entrance / 119 MeV mid-target).

Evaluates across 7 co-populated even-even residues in the 56Ni-core (fp + 0g9/2, N=44)
JUN45 valence space:
  3a   -> 60Zn (Z=30, N=30, Tz=0)
  2a2p -> 62Zn (Z=30, N=32, Tz=+1)
  a4p  -> 64Zn (Z=30, N=34, Tz=+2)
  2a   -> 64Ge (Z=32, N=32, Tz=0)
  a2p  -> 66Ge (Z=32, N=34, Tz=+1)
  4p   -> 68Ge (Z=32, N=36, Tz=+2)
  2p   -> 70Se (Z=34, N=36, Tz=+1)
For each residue, computes converged Grassmannian HFB ground state, full-HO r^2 Y_{2 mu}
quadrupole invariants (Q_full, gamma_full), <n(0g9/2)>, HO r^3 Y_{3 mu} NEWSR(E3)
(bare proton vs. effective charges 1.5/0.5), and the 2x2 {p-Q30, n-Q30} doorway splitting
(H_pp, H_nn, V_pn, E_-, E_+). Also inspects saved 66As (a pn, Z=N=33) results if present.
"""

using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "ge64_loi_octupole_support.jl"))

function fusion_kinematics()
    # 32S + 40Ca -> 72Kr*
    m_p, m_t = 32.0, 40.0
    mu = m_p * m_t / (m_p + m_t) # ~17.7778 u
    r0 = 1.26
    R_bar = r0 * (m_p^(1/3) + m_t^(1/3)) + 2.0 # Bass-like touching/interaction radius ~10.30 fm
    # Coulomb Bass estimate: Z1*Z2*e^2 / R_int (approximate reference)
    V_C_approx = 1.43996 * (16 * 20) / 9.57
    out = String[]
    for (lbl, Elab) in [("Entrance (after 2 mg/cm2 Au)", 125.0), ("Mid-target (0.5 mg/cm2 Ca)", 119.0)]
        Ecm = Elab * m_t / (m_p + m_t)
        # Grazing angular momentum l_gr = k * R_bar * sqrt(1 - V_C/E_cm) with R_bar = 1.22*(32^(1/3)+40^(1/3)) fm
        R_gr = 1.22 * (m_p^(1/3) + m_t^(1/3)) + 1.5
        k_fm = sqrt(2.0 * mu * 931.494 * Ecm) / HBAR_C
        l_gr = Ecm > V_C_approx ? k_fm * R_gr * sqrt(1.0 - V_C_approx / Ecm) : 0.0
        push!(out, @sprintf("  %-30s: Elab=%.1f MeV, E_cm=%.2f MeV, l_gr~%.1f hbar (V_C~%.1f MeV)",
                            lbl, Elab, Ecm, l_gr, V_C_approx))
    end
    return out
end

function make_triaxial_seed(data, Zv::Int, Nv::Int)
    N = length(data.morbs)
    rho0 = zeros(Float64, N, N)
    kappa0 = zeros(Float64, N, N)
    v2 = zeros(Float64, N ÷ 2)
    for k in 1:(N ÷ 2)
        orb = data.orbits[data.morbs[2k - 1].orbit]
        v2[k] = (orb.l == 1 && orb.j2 == 3) ? 0.65 :
                (orb.l == 3 && orb.j2 == 5) ? 0.45 :
                (orb.l == 1 && orb.j2 == 1) ? 0.25 : 0.10
    end
    idx_p = [k for k in 1:(N ÷ 2) if data.morbs[2k - 1].tz < 0]
    idx_n = [k for k in 1:(N ÷ 2) if data.morbs[2k - 1].tz > 0]
    v2[idx_p] .= clamp.(v2[idx_p] .* ((0.5 * Zv) / sum(v2[idx_p])), 0.01, 0.99)
    v2[idx_n] .= clamp.(v2[idx_n] .* ((0.5 * Nv) / sum(v2[idx_n])), 0.01, 0.99)
    for k in 1:(N ÷ 2)
        i, j = 2k - 1, 2k
        uk, vk = sqrt(1.0 - v2[k]), sqrt(v2[k])
        rho0[i, i] = v2[k]; rho0[j, j] = v2[k]
        kappa0[i, j] = uk * vk; kappa0[j, i] = -uk * vk
    end
    A_seed = zeros(Float64, N, N)
    for p in 1:N, q in (p+1):N
        if data.morbs[p].tz == data.morbs[q].tz && abs(data.morbs[p].m2 - data.morbs[q].m2) == 4
            A_seed[p, q] += 0.04; A_seed[q, p] -= 0.04
        end
    end
    G0 = [A_seed zeros(N, N); zeros(N, N) A_seed]
    I2N = Matrix{Float64}(I, 2N, 2N)
    U0 = (I2N .+ 0.5 .* G0) \ (I2N .- 0.5 .* G0)
    return 0.5 .* (U0 * pack_R(rho0, kappa0) * U0' .+ (U0 * pack_R(rho0, kappa0) * U0')')
end

function analyze_residue(chan::String, nuc::String, Ztot::Int, Ntot::Int,
                         Zv::Int, Nv::Int, snt_path::String;
                         cached_jls::Union{Nothing, String}=nothing)
    Atot = Ztot + Ntot
    Tz = 0.5 * (Ntot - Ztot)
    data = load_snt_mscheme(snt_path; A_target=Atot)
    N = length(data.morbs)

    R_mat = nothing
    rho = nothing
    E_hfb = NaN
    dnorm = NaN
    if cached_jls !== nothing && isfile(cached_jls)
        obj = deserialize(cached_jls)
        R_mat = Matrix{Float64}(obj[:R])
        rho = Matrix{Float64}(obj[:rho])
        E_hfb = Float64(obj[:E_hfb])
        dnorm = norm(R_mat[1:N, (N+1):2N])
    else
        R_init = make_triaxial_seed(data, Zv, Nv)
        res = solve_hfb_grassmann(; max_iter=1200, tol=1e-6, break_parity=false, omega=0.0,
                                  init_R=R_init, verbose=false, A_target=Atot, snt_path=snt_path,
                                  Np_target=Float64(Zv), Nn_target=Float64(Nv))
        R_mat = Matrix{Float64}(res.R)
        rho = Matrix{Float64}(R_mat[1:N, 1:N])
        E_hfb = res.E_hfb
        dnorm = res.delta_norm
    end
    idem_err = norm(R_mat * R_mat .- R_mat)
    @assert idem_err < 1e-10 "HFB idempotency failed for $nuc: $idem_err"

    # g9/2 occupation & Full-HO quadrupole invariants
    PS = build_nuclear_peirce_system(data, build_Jx_matrix(data))
    n_g92 = real(tr(PS.P_g92 * rho))
    Q_full = build_full_quadrupole_tensors(data; intra_only=false)
    qf = quadrupole_tensor_invariants(rho, Q_full)

    # Exact A-dependent HO E3 operator & NEWSR
    wu = weisskopf_units(Atot)
    hw_std = 41.0 * Atot^(-1/3)
    b2 = HBAR_C^2 / (938.9187 * hw_std)
    Q3_p   = build_full_octupole_tensors(data; e_p=1.0, e_n=0.0)
    Q3_n   = build_full_octupole_tensors(data; e_p=0.0, e_n=1.0)
    Q3_eff = build_full_octupole_tensors(data; e_p=1.5, e_n=0.5)
    s_p   = newsr_e3(rho, Q3_p, b2)
    s_n   = newsr_e3(rho, Q3_n, b2)
    s_eff = newsr_e3(rho, Q3_eff, b2)

    # 2x2 {p-Q30, n-Q30} doorway splitting
    I_N = Matrix{Float64}(I, N, N)
    Dp = (I_N .- rho) * real.(Q3_p[4]) * rho
    Dn = (I_N .- rho) * real.(Q3_n[4]) * rho
    Dp ./= max(norm(Dp), 1e-14)
    Dn ./= max(norm(Dn), 1e-14)
    V_hf_mat = reshape(permutedims(data.V, (1, 3, 4, 2)), N * N, N * N)
    Gamma0 = reshape(V_hf_mat * vec(rho'), N, N)
    h_hf = 0.5 .* (Diagonal(data.spe) .+ Gamma0 .+ (Diagonal(data.spe) .+ Gamma0)')
    function dH(Amat::Matrix{Float64}, Bmat::Matrix{Float64})
        e1 = real(tr(Amat' * (h_hf * Bmat .- Bmat * h_hf)))
        V_ph_B = reshape(V_hf_mat * vec(Bmat'), N, N)
        e2 = real(tr(Amat' * ((I_N .- rho) * V_ph_B * rho)))
        return e1 + e2
    end
    H2 = 0.5 .* ([dH(Dp, Dp) dH(Dp, Dn); dH(Dn, Dp) dH(Dn, Dn)] .+
                 [dH(Dp, Dp) dH(Dp, Dn); dH(Dn, Dp) dH(Dn, Dn)]')
    F2 = eigen(Symmetric(H2))
    cp = abs(F2.vectors[1, 1])
    cn = F2.vectors[1, 1] * F2.vectors[2, 1] >= 0 ? abs(F2.vectors[2, 1]) : -abs(F2.vectors[2, 1])
    be3_sym_eff_wu = (1.5 * cp * sqrt(s_p) + 0.5 * cn * sqrt(s_n))^2 / wu.E3

    return (chan=chan, nuc=nuc, Z=Ztot, N=Ntot, Tz=Tz, E_hfb=E_hfb, dnorm=dnorm,
            n_g92=n_g92, Q_full=qf.Qtot, gamma=qf.gamma_deg,
            s_p_wu=s_p / wu.E3, s_n_wu=s_n / wu.E3, s_eff_wu=s_eff / wu.E3,
            Vpn=H2[1, 2], Em=F2.values[1], Ep=F2.values[2],
            be3_sym_eff_wu=be3_sym_eff_wu, idem_err=idem_err)
end

function main()
    snt56 = "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt"
    out_path = "/home/goutev/ge64-model/runs/64Ge/ge64_loi_broader_channels.txt"
    io = open(out_path, "w")
    logln(s="") = (println(s); println(io, s))

    logln("============================================================================================================================")
    logln("  72Kr* COMPOUND-NUCLEUS EXIT-CHANNEL BENCHMARK: 32S(125 MeV) + 40Ca (56Ni-core JUN45, Full-HO Q2 + HO Q3 Doorway)")
    logln("============================================================================================================================")
    for line in fusion_kinematics()
        logln(line)
    end
    logln("")
    logln(@sprintf("%-6s | %-5s | %4s | %9s | %6s | %14s | %7s | %7s | %6s | %6s | %6s | %8s",
                   "Chan", "Nuc", "Tz", "E_HFB", "n_g92", "Q_full(gamma)", "Sp_Wu", "Seff_Wu", "Vpn", "E_-", "E_+", "SymEffWu"))
    logln("-"^124)

    specs = [
        ("3a",   "60Zn", 30, 30, 2, 2, nothing),
        ("2a2p", "62Zn", 30, 32, 2, 4, nothing),
        ("a4p",  "64Zn", 30, 34, 2, 6, nothing),
        ("2a",   "64Ge", 32, 32, 4, 4, "/home/goutev/ge64-model/runs/64Ge/64Ge_56Ni_gs_w0.00.jls"),
        ("a2p",  "66Ge", 32, 34, 4, 6, nothing),
        ("4p",   "68Ge", 32, 36, 4, 8, nothing),
        ("2p",   "70Se", 34, 36, 6, 8, nothing),
    ]
    for (ch, nuc, Zt, Nt, Zv, Nv, cj) in specs
        r = analyze_residue(ch, nuc, Zt, Nt, Zv, Nv, snt56; cached_jls=cj)
        logln(@sprintf("%-6s | %-5s | %+4.1f | %9.4f | %6.3f | %6.2f (%5.2f°) | %7.2f | %7.2f | %+6.3f | %6.3f | %6.3f | %8.2f",
                       r.chan, r.nuc, r.Tz, r.E_hfb, r.n_g92, r.Q_full, r.gamma,
                       r.s_p_wu, r.s_eff_wu, r.Vpn, r.Em, r.Ep, r.be3_sym_eff_wu))
    end

    # Inspect saved 66As odd-odd N=Z benchmark if available
    as66_path = "/home/goutev/ge64-model/runs/66As/as66_loisupport.jls"
    if isfile(as66_path)
        as_obj = deserialize(as66_path)
        logln("\nSaved 66As (a pn, Z=N=33) summary from $as66_path:")
        println(io, "  Keys: ", collect(keys(as_obj)))
        for (k, v) in sort(collect(pairs(as_obj)); by=x->string(x[1]))
            if v isa AbstractDict || v isa NamedTuple
                logln("  [$k]: $v")
            elseif v isa AbstractVector
                for (idx, item) in enumerate(v)
                    if item isa NamedTuple
                        parts = [string(p, "=", item[p]) for p in propertynames(item) if !(item[p] isa AbstractArray)]
                        logln("  [$k][$idx]: " * join(parts, ", "))
                    end
                end
            end
        end
    end
    close(io)
    println("\nSaved broader channels table to $out_path")
end

main()
