#!/usr/bin/env julia
"""
Proposal-Support Calculations for 64Ge AGATA + Plunger + EUCLIDES + SAURON LOI:
1. Exact Harmonic-Oscillator E3 (r^3 Y_{3 mu}) Operator & SU(2)/SO(3) Self-Tests
   on 56Ni-core (N=44) and 40Ca-core (N=60) model spaces.
2. Exact Non-Energy-Weighted E3 Particle-Hole Sum Rule S_NEWSR(E3) and Orbital
   Channel Breakdown (1p3/2 <-> 0g9/2, 0f5/2 <-> 0g9/2, 0f7/2 <-> 0g9/2) comparing
   proton-only vs. coherent p+n (isoscalar and effective-charge) modes.
3. Exact RDDS Plunger Lifetime / B(E3) / E1+M2 / Flight-Distance Sensitivity Table
   for the 2970 keV 3- state (I_g(2068):I_g(2970) = 100:5, v/c = 4.07%).
"""

using LinearAlgebra
using Printf
using Serialization
using WignerSymbols

include(joinpath(@__DIR__, "full_quadrupole_tensor.jl"))
include(joinpath(@__DIR__, "peirce_projectors.jl"))

# Physical constants (CODATA)
const HBAR_C = 197.3269804          # MeV fm
const C_FM_S = 2.99792458e23        # fm / s
const ALPHA_EM = 1.0 / 137.035999084
const MU_N_OVER_E_FM = 0.10515446   # hbar / (2 m_p c) in fm

function weisskopf_units(A::Int)
    bw_e1 = 0.06446 * A^(2/3)
    bw_m2 = 1.651 * A^(2/3)
    bw_e3 = 0.05940 * A^2
    return (E1=bw_e1, M2=bw_m2, E3=bw_e3)
end

function em_rate_prefactors()
    c_e1 = (8 * pi * 2 / (1 * 3^2)) * (ALPHA_EM * C_FM_S / HBAR_C^3)
    c_m2 = (8 * pi * 3 / (2 * 15^2)) * (ALPHA_EM * C_FM_S / HBAR_C^5) * MU_N_OVER_E_FM^2
    c_e3 = (8 * pi * 4 / (3 * 105^2)) * (ALPHA_EM * C_FM_S / HBAR_C^7)
    return (E1=c_e1, M2=c_m2, E3=c_e3)
end

"""
    ho_r3_radial(na, la, nb, lb)

Exact dimensionless radial HO matrix element <n_a l_a | (r/b)^3 | n_b l_b>
for odd parity change (la + lb odd).
"""
function ho_r3_radial(na::Int, la::Int, nb::Int, lb::Int)::Float64
    iseven(la + lb) && return 0.0
    ca = laguerre_coeffs_halfint(na, la)
    cb = laguerre_coeffs_halfint(nb, lb)
    norm_a = sqrt(factorial(na) / half_int_gamma(2 * na + 2 * la + 3))
    norm_b = sqrt(factorial(nb) / half_int_gamma(2 * nb + 2 * lb + 3))
    half_sum_l3 = (la + lb + 3) ÷ 2
    acc = 0.0
    for p in 0:na, q in 0:nb
        # Integrate x^{half_sum_l3 + p + q + 1/2} e^{-x} dx = Gamma((half_sum_l3 + p + q) + 3/2)
        acc += ca[p + 1] * cb[q + 1] * half_int_gamma(2 * (half_sum_l3 + p + q) + 3)
    end
    return norm_a * norm_b * acc
end

"""
    build_full_octupole_tensors(data; e_p=1.0, e_n=0.0, orbit_pair=nothing)

Builds the 7 spherical rank-3 octupole operators Q_{3 mu} = e_{tz} (r/b)^3 Y_{3 mu}
(dimensionless radial length units; multiply matrix elements squared by b^6 for e^2 fm^6).
Indices mu in -3:3 are stored at k = mu + 4.
"""
function build_full_octupole_tensors(data; e_p::Float64=1.0, e_n::Float64=0.0, orbit_pair=nothing)
    N = length(data.morbs)
    Q3 = [zeros(ComplexF64, N, N) for _ in 1:7]

    for p in 1:N, q in 1:N
        mp = data.morbs[p]; mq = data.morbs[q]
        mp.tz == mq.tz || continue
        oa = data.orbits[mp.orbit]; ob = data.orbits[mq.orbit]
        if orbit_pair !== nothing
            k1, k2 = orbit_pair
            ka = (oa.n, oa.l, oa.j2)
            kb = (ob.n, ob.l, ob.j2)
            ((ka == k1 && kb == k2) || (ka == k2 && kb == k1)) || continue
        end

        iseven(oa.l + ob.l) && continue
        (abs(oa.l - ob.l) <= 3 <= oa.l + ob.l) || continue
        dmu2 = mp.m2 - mq.m2
        isodd(dmu2) && continue
        mu = dmu2 ÷ 2
        (-3 <= mu <= 3) || continue
        (abs(oa.j2 - ob.j2) <= 6 <= oa.j2 + ob.j2) || continue

        R_rad = ho_r3_radial(oa.n, oa.l, ob.n, ob.l)
        abs(R_rad) < 1e-14 && continue

        ja = 0.5 * oa.j2; jb = 0.5 * ob.j2
        ma = 0.5 * mp.m2; mb = 0.5 * mq.m2
        # <l_a 1/2 j_a || Y_3 || l_b 1/2 j_b> for l_a + l_b + 3 even:
        # (-1)^(j_a + 3 - 1/2) * sqrt((2j_a+1)(2j_b+1)*7 / (4pi)) * 3j(j_a, 3, j_b; 1/2, 0, -1/2)
        rme = ((-1)^((oa.j2 + 5) ÷ 2)) * sqrt(7.0 * Float64((oa.j2 + 1) * (ob.j2 + 1)) / (4.0 * pi)) *
              Float64(wigner3j(ja, 3, jb, 0.5, 0, -0.5))
        we = ((-1)^((oa.j2 - mp.m2) ÷ 2)) * Float64(wigner3j(ja, 3, jb, -ma, mu, mb))
        eff = mp.tz < 0 ? e_p : e_n
        Q3[mu + 4][p, q] = eff * R_rad * rme * we
    end
    return Q3
end

function run_octupole_self_tests()
    for (label, snt) in [
        ("56Ni-core (N=44)", "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt"),
        ("40Ca-core (N=60)", "/home/goutev/ge64-model/Ge64_Ca40core_chiEFT.snt"),
    ]
        data = load_snt_mscheme(snt; A_target=64)
        J = build_J_operators(data)
        Q3 = build_full_octupole_tensors(data; e_p=1.0, e_n=1.0)
        # 1. Tensor adjointness Q_{3,mu}^dag = (-1)^mu Q_{3,-mu}
        adj_err = maximum(norm(Q3[mu + 4]' .- ((-1.0)^mu) .* Q3[-mu + 4]) for mu in -3:3)
        # 2. SU(2) rank-3 spherical tensor commutators
        Jz_err = maximum(norm((J.Jz * Q3[mu + 4] .- Q3[mu + 4] * J.Jz) .- mu .* Q3[mu + 4]) for mu in -3:3)
        Jp = J.Jx .+ 1im .* J.Jy
        Jm = J.Jx .- 1im .* J.Jy
        Jp_err = 0.0
        Jm_err = 0.0
        for mu in -3:3
            comm_p = Jp * Q3[mu + 4] .- Q3[mu + 4] * Jp
            rhs_p = mu < 3 ? sqrt(Float64((3 - mu) * (4 + mu))) .* Q3[mu + 5] : zero(comm_p)
            Jp_err = max(Jp_err, norm(comm_p .- rhs_p))

            comm_m = Jm * Q3[mu + 4] .- Q3[mu + 4] * Jm
            rhs_m = mu > -3 ? sqrt(Float64((3 + mu) * (4 - mu))) .* Q3[mu + 3] : zero(comm_m)
            Jm_err = max(Jm_err, norm(comm_m .- rhs_m))
        end
        # 3. SO(3) invariance of sum_mu |tr(Q_{3 mu} rho)|^2 and S_NEWSR
        N = length(data.morbs)
        rng_mat = [sin(0.37 * p + 0.19 * q) for p in 1:N, q in 1:N]
        rho_test = 0.5 .* (rng_mat .+ rng_mat')
        U = exp(-1im * (0.41 * J.Jx .- 0.29 * J.Jy .+ 0.63 * J.Jz))
        rho_rot = U * rho_test * U'
        s1 = real(sum(tr(Q3[k]' * rho_test * Q3[k] * (I - rho_test)) for k in 1:7))
        s2 = real(sum(tr(Q3[k]' * rho_rot * Q3[k] * (I - rho_rot)) for k in 1:7))
        so3_err = abs(s1 - s2) / max(1.0, abs(s1))
        @printf("  [PASS] %-17s: adj_err=%.2e  Jz_err=%.2e  J+_err=%.2e  J-_err=%.2e  SO(3)_rel=%.2e\n",
                label, adj_err, Jz_err, Jp_err, Jm_err, so3_err)
        @assert adj_err < 1e-13 && Jz_err < 1e-13 && Jp_err < 1e-12 && Jm_err < 1e-12 && so3_err < 1e-12
    end
end

function newsr_e3(rho::AbstractMatrix{<:Number}, Q3, b2::Float64)
    rho_c = ComplexF64.(rho)
    I_N = Matrix{ComplexF64}(I, size(rho_c, 1), size(rho_c, 1))
    I_minus_rho = I_N .- rho_c
    # S_NEWSR = sum_{mu=-3}^3 tr(Q_{3 mu}^dag * rho * Q_{3 mu} * (I - rho))
    val_dimless = real(sum(tr(Q3[k]' * rho_c * Q3[k] * I_minus_rho) for k in 1:7))
    return val_dimless * (b2^3)
end

function main()
    out_path = "/home/goutev/ge64-model/runs/64Ge/ge64_loi_support_output.txt"
    io = open(out_path, "w")
    logln(s="") = (println(s); println(io, s))

    logln("======================================================================================================")
    logln("  64Ge AGATA+PLUNGER LOI SUPPORT: HO E3 OPERATOR, NEWSR(E3) COHERENCE & RDDS SENSITIVITY")
    logln("======================================================================================================")
    run_octupole_self_tests()

    A = 64
    wu = weisskopf_units(A)
    rates = em_rate_prefactors()
    hw_std = 41.0 * A^(-1/3)
    hw_bm  = 45.0 * A^(-1/3) - 25.0 * A^(-2/3)
    b2_std = HBAR_C^2 / (938.9187 * hw_std)   # ~4.046 fm^2
    b2_bm  = HBAR_C^2 / (938.9187 * hw_bm)    # ~4.281 fm^2
    logln(@sprintf("\nOscillator baseline (A=64): b^2 = %.4f fm^2 (hw=41 A^-1/3=%.3f MeV), b^6 = %.3f fm^6; BM hw=%.3f MeV => b^2=%.4f fm^2 (b^6=%.3f fm^6, +%.1f%%)",
                   b2_std, hw_std, b2_std^3, hw_bm, b2_bm, b2_bm^3, 100 * (b2_bm^3 / b2_std^3 - 1)))
    logln(@sprintf("Weisskopf units (A=64): B_W(E1) = %.4f e^2 fm^2, B_W(M2) = %.4f mu_N^2 fm^2, B_W(E3) = %.3f e^2 fm^6\n",
                   wu.E1, wu.M2, wu.E3))

    # 1. NEWSR(E3) on cached 64Ge states
    cases = [
        ("64Ge / 56Ni (N=44 g.s.)", "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt",
         "/home/goutev/ge64-model/runs/64Ge/64Ge_56Ni_gs_w0.00.jls"),
        ("64Ge / 40Ca (N=60 core-broken)", "/home/goutev/ge64-model/Ge64_Ca40core_chiEFT.snt",
         "/home/goutev/ge64-model/runs/64Ge/hfb_ca40_rho.jls"),
    ]
    logln("PART 1: Non-Energy-Weighted E3 Particle-Hole Sum Rule S_NEWSR(E3) = sum_f B(E3; g.s. -> f)")
    logln("------------------------------------------------------------------------------------------------------")
    for (clabel, snt_path, jls_path) in cases
        data = load_snt_mscheme(snt_path; A_target=64)
        obj = deserialize(jls_path)
        rho = obj isa AbstractMatrix ? Float64.(obj) : Float64.(obj[:rho])

        Q3_p   = build_full_octupole_tensors(data; e_p=1.0, e_n=0.0)
        Q3_n   = build_full_octupole_tensors(data; e_p=0.0, e_n=1.0)
        Q3_is  = build_full_octupole_tensors(data; e_p=1.0, e_n=1.0)
        Q3_eff = build_full_octupole_tensors(data; e_p=1.5, e_n=0.5)

        s_p   = newsr_e3(rho, Q3_p, b2_std)
        s_n   = newsr_e3(rho, Q3_n, b2_std)
        s_is  = newsr_e3(rho, Q3_is, b2_std)
        s_eff = newsr_e3(rho, Q3_eff, b2_std)

        logln(@sprintf("\n[%s]", clabel))
        logln(@sprintf("  Bare proton-only  (ep=1.0, en=0.0): %8.1f e^2 fm^6 (%5.2f W.u.)", s_p, s_p / wu.E3))
        logln(@sprintf("  Bare neutron-only (ep=0.0, en=1.0): %8.1f e^2 fm^6 (%5.2f W.u.)", s_n, s_n / wu.E3))
        logln(@sprintf("  Isoscalar matrix  (ep=1.0, en=1.0): %8.1f e^2 fm^6 (%5.2f W.u.)  [sum_f |M_p + M_n|^2; = %.2fx proton sum rule]",
                       s_is, s_is / wu.E3, s_is / s_p))
        logln(@sprintf("  Std eff. charges  (ep=1.5, en=0.5): %8.1f e^2 fm^6 (%5.2f W.u.)  [BM hw: %.1f e^2 fm^6 = %5.2f W.u.]",
                       s_eff, s_eff / wu.E3, s_eff * (b2_bm^3 / b2_std^3), s_eff * (b2_bm^3 / b2_std^3) / wu.E3))

        # Exact 2x2 proton-neutron Q3 doorway Hamiltonian check (V_pp, V_nn, V_pn in the 1p-1h octupole doorway)
        idx_p = [m.idx for m in data.morbs if m.tz < 0]
        idx_n = [m.idx for m in data.morbs if m.tz > 0]
        # Construct particle-hole doorway operators D_p = (1 - rho) Q_{3,0}^p rho and D_n = (1 - rho) Q_{3,0}^n rho
        I_N = Matrix{Float64}(I, length(data.spe), length(data.spe))
        Dp = (I_N .- rho) * real.(Q3_p[4]) * rho
        Dn = (I_N .- rho) * real.(Q3_n[4]) * rho
        norm_p = norm(Dp)
        norm_n = norm(Dn)
        if norm_p > 1e-10 && norm_n > 1e-10
            Dp ./= norm_p
            Dn ./= norm_n
            # HF effective 1p-1h matrix element: <0| [D_a^dag, [H, D_b]] |0>
            # For HF H = h rho + V_ph: Delta E_HF(D) = tr((h_mat) * (D D' - D' D)) + tr(D' * Gamma_ph(D))
            V_hf_mat = reshape(permutedims(data.V, (1, 3, 4, 2)), length(data.spe)^2, length(data.spe)^2)
            Gamma0 = reshape(V_hf_mat * vec(rho'), length(data.spe), length(data.spe))
            h_hf = 0.5 .* (Diagonal(data.spe) .+ Gamma0 .+ (Diagonal(data.spe) .+ Gamma0)')
            function doorway_H(A::Matrix{Float64}, B::Matrix{Float64})
                e1 = real(tr(A' * (h_hf * B .- B * h_hf)))
                V_ph_B = reshape(V_hf_mat * vec(B'), length(data.spe), length(data.spe))
                e2 = real(tr(A' * ((I_N .- rho) * V_ph_B * rho)))
                return e1 + e2
            end
            H2 = [doorway_H(Dp, Dp) doorway_H(Dp, Dn);
                  doorway_H(Dn, Dp) doorway_H(Dn, Dn)]
            H2 = 0.5 .* (H2 .+ H2')
            F2 = eigen(Symmetric(H2))
            cp = abs(F2.vectors[1, 1])
            cn = F2.vectors[1, 1] * F2.vectors[2, 1] >= 0 ? abs(F2.vectors[2, 1]) : -abs(F2.vectors[2, 1])
            be3_sym_eff = (1.5 * cp * sqrt(s_p) + 0.5 * cn * sqrt(s_n))^2
            be3_sym_bare = (1.0 * cp * sqrt(s_p))^2
            logln(@sprintf("  2x2 Q3 doorway Hamiltonian (MeV): [[%.3f, %.3f], [%.3f, %.3f]] => E_-=%.3f MeV (v=[%+.3f,%+.3f]), E_+=%.3f MeV",
                           H2[1,1], H2[1,2], H2[2,1], H2[2,2],
                           F2.values[1], F2.vectors[1,1], F2.vectors[2,1], F2.values[2]))
            logln(@sprintf("  Doorway E_- B(E3) capacity: bare=(ep=1,en=0) %.1f e^2 fm^6 (%.2f W.u.), eff(1.5,0.5)=%.1f e^2 fm^6 (%.2f W.u.)",
                           be3_sym_bare, be3_sym_bare / wu.E3, be3_sym_eff, be3_sym_eff / wu.E3))
        end

        # Orbital channel decomposition (using (n, l, 2j) tuples matching SntOrbit)
        pairs = [("1p3/2 <-> 0g9/2", ((1, 1, 3), (0, 4, 9))),
                 ("0f5/2 <-> 0g9/2", ((0, 3, 5), (0, 4, 9))),
                 ("0f7/2 <-> 0g9/2", ((0, 3, 7), (0, 4, 9)))]
        for (pname, op) in pairs
            any(o -> (o.n, o.l, o.j2) == op[1], data.orbits) || continue
            Q3_ch_p   = build_full_octupole_tensors(data; e_p=1.0, e_n=0.0, orbit_pair=op)
            Q3_ch_eff = build_full_octupole_tensors(data; e_p=1.5, e_n=0.5, orbit_pair=op)
            sp_ch   = newsr_e3(rho, Q3_ch_p, b2_std)
            seff_ch = newsr_e3(rho, Q3_ch_eff, b2_std)
            logln(@sprintf("    Channel %-18s: proton=%.1f (%.2f W.u.), eff(1.5,0.5)=%.1f (%.2f W.u.)",
                           pname, sp_ch, sp_ch / wu.E3, seff_ch, seff_ch / wu.E3))
        end
    end

    # 2. Exact RDDS Plunger Sensitivity Table for 3- (2970 keV, Ig(2068):Ig(2970) = 100:5)
    Eg_E3 = 2.970
    Eg_E1 = 2.068
    br_E3 = 5.0 / 105.0
    br_2068 = 100.0 / 105.0
    v_um_per_ps = 0.0407 * 2.99792458e2  # 0.0407 * c = 12.2016 um/ps

    logln("\nPART 2: Exact 3-1 (2970 keV) RDDS Plunger & E1+M2 Sensitivity (v/c = 4.07% = 12.20 um/ps, BR(E3)=5/105)")
    logln("------------------------------------------------------------------------------------------------------")
    logln(@sprintf("%-10s | %-10s | %-9s | %-9s | %-14s | %-13s | %-13s",
                   "B(E3) W.u.", "B(E3) e2fm6", "tau (ps)", "v*tau (um)", "B(M2)[93% M2]", "B(E1)[7% E1]", "B(E1)[100% E1]"))
    for bw_val in [2.2, 5.0, 9.0, 15.0, 25.0, 40.0]
        be3 = bw_val * wu.E3
        t_e3 = rates.E3 * (Eg_E3^7) * be3
        tau_ps = (br_E3 / t_e3) * 1e12
        t_2068 = t_e3 * 20.0
        b_m2_93 = (0.93 * t_2068) / (rates.M2 * Eg_E1^5) / wu.M2
        b_e1_07 = (0.07 * t_2068) / (rates.E1 * Eg_E1^3) / wu.E1
        b_e1_100 = t_2068 / (rates.E1 * Eg_E1^3) / wu.E1
        logln(@sprintf("%10.1f | %11.1f | %9.2f | %9.1f | %8.3f W.u.  | %6.2e W.u. | %6.2e W.u.",
                       bw_val, be3, tau_ps, v_um_per_ps * tau_ps, b_m2_93, b_e1_07, b_e1_100))
    end
    close(io)
    println("\nSaved LOI support output to $out_path")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
