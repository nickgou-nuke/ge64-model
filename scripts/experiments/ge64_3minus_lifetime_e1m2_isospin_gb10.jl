#!/usr/bin/env julia
#=
Microscopic ⁴⁰Ca-Core ⁶⁴Ge 3⁻₁ Lifetime, Coulomb E1 Isospin-Mixing & M2 Competition
=====================================================================================
Companion to the AGATA+EUCLIDES+NEDA+PLUNGER ⁶⁴Ge 3⁻₁ (2.970 MeV) proposal
(Tonev, de Angelis, Kim, Zeng):

  1. Exact isovector E1 (e_p = +N/A = +0.5, e_n = -Z/A = -0.5), E3 (1.5, 0.5), and
     magnetic quadrupole M2 = mu_N * sqrt(10) * r * [Y_1 x (2/3 g_l l + g_s s)]_{2mu}
     in the uncoupled |n, l, m_l>|1/2, m_s> ⁴⁰Ca-core fp+0g9/2 basis.
  2. Exact isospin-symmetric control run verifying E1 vanishes (< 1e-12) without Coulomb.
  3. Full Coulomb-broken 3D AMP+GCM (Ozaki-II CRT Hill-Wheeler whitening) computing
     B(E3; 3⁻₁ -> 0⁺₁), B(E1; 3⁻₁ -> 2⁺₁), B(M2; 3⁻₁ -> 2⁺₁) (bare & 0.7 quenched),
     100 : X branching ratio, and total lifetime tau(3⁻₁) both at raw model energies
     and at experimental gamma energies E_gamma(E3)=2.970 MeV, E_gamma(E1+M2)=2.068 MeV.
=#

using CUDA
using LinearAlgebra
using Printf
using Serialization
using WignerSymbols

BLAS.set_num_threads(1)
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

const REPORT_PATH = joinpath(@__DIR__, "runs", "ge64_3minus_lifetime_e1m2_isospin_report.txt")

const HBAR_MEV_S   = 6.582119569e-22
const HBARC_MEV_FM = 197.3269804
const ALPHA_HBARC  = 1.439964547842567
const M_PROTON_MEV = 938.27208816

# Nuclear g-factors (free nucleon values)
const GL_P = 1.0
const GL_N = 0.0
const GS_P = 5.5856946893
const GS_N = -3.82608545

function solve_constrained_octupole_grassmann(H::SparseH, Q30::Matrix{Float64},
                                              C_start::Matrix{ComplexF64}, lam3::Float64;
                                              n_iter::Int=180, step::Float64=0.02)
    C = copy(C_start)
    for _ in 1:n_iter
        rho = C * C'
        F = ComplexF64.(slater_fock_matrix(H, real.(rho)) .- lam3 .* Q30)
        G = (I - rho) * (F * C)
        C_new = Matrix(qr(C .- step .* G).Q)
        if norm(G) < 1e-7
            C = C_new
            break
        end
        C = C_new
    end
    return C
end

function symmetrize_isospin_snt_data(data)
    # Build exact p <-> n partner map over all N m-scheme orbitals (proton tz<0 <-> neutron tz>0)
    N = length(data.morbs)
    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]
    @assert length(idx_p) == length(idx_n)
    swap = Vector{Int}(undef, N)
    for k in 1:length(idx_p)
        mp = data.morbs[idx_p[k]]; mn = data.morbs[idx_n[k]]
        @assert mp.m2 == mn.m2 && data.orbits[mp.orbit].l == data.orbits[mn.orbit].l && data.orbits[mp.orbit].j2 == data.orbits[mn.orbit].j2
        swap[idx_p[k]] = idx_n[k]
        swap[idx_n[k]] = idx_p[k]
    end

    # Symmetrize ALL N m-scheme SPEs (not just 1..n_orb)
    spe_sym = copy(data.spe)
    for k in 1:length(idx_p)
        pa, na = idx_p[k], idx_n[k]
        avg_sp = 0.5 * (data.spe[pa] + data.spe[na])
        spe_sym[pa] = avg_sp
        spe_sym[na] = avg_sp
    end

    # Symmetrize ALL p-p, n-n, and p-n TBMEs under full p <-> n swap
    V_sym = similar(data.V)
    @inbounds for d in 1:N, c in 1:N, b in 1:N, a in 1:N
        V_sym[a, b, c, d] = 0.5 * (data.V[a, b, c, d] + data.V[swap[a], swap[b], swap[c], swap[d]])
    end
    return (orbits=data.orbits, morbs=data.morbs, spe=spe_sym, V=V_sym), swap
end

"""
    build_m2_operators(data, A_mass; gs_quench=1.0)

Constructs M(M2, mu) = mu_N * sqrt(10) * r * [Y_1(rhat) x (2/3 g_l l + g_s s)]_{2,mu}
in units of mu_N * fm by expanding |n, l, 1/2, j, m> into uncoupled |n, l, m_l>|1/2, m_s>.
"""
function build_m2_operators(data, A_mass::Int; gs_quench::Float64=1.0)
    N = length(data.morbs)
    b = sqrt(ho_b2(A_mass))
    M2 = [zeros(ComplexF64, N, N) for _ in 1:5]

    for p in 1:N, q in 1:N
        mp = data.morbs[p]; mq = data.morbs[q]
        mp.tz == mq.tz || continue
        oa = data.orbits[mp.orbit]; ob = data.orbits[mq.orbit]
        # Parity change (-1)^(la + lb) = -1 required for M2
        isodd(oa.l + ob.l) || continue
        abs(oa.l - ob.l) <= 1 || continue
        dmu2 = mp.m2 - mq.m2
        isodd(dmu2) && continue
        mu = dmu2 ÷ 2
        (-2 <= mu <= 2) || continue

        R1 = b * ho_r_pow_radial(oa.n, oa.l, ob.n, ob.l, 1)
        abs(R1) < 1e-14 && continue

        la = oa.l; lb = ob.l
        ja = 0.5 * oa.j2; jb = 0.5 * ob.j2
        ma = 0.5 * mp.m2; mb = 0.5 * mq.m2

        gl = mp.tz < 0 ? GL_P : GL_N
        gs = (mp.tz < 0 ? GS_P : GS_N) * gs_quench

        # Reduced matrix element <l_a || Y_1 || l_b>
        sgn_l = iseven(la) ? 1.0 : -1.0
        y1_rme = sgn_l * sqrt(3.0 * (2 * la + 1) * (2 * lb + 1) / (4.0 * pi)) *
                 Float64(wigner3j(la, 1, lb, 0, 0, 0))
        abs(y1_rme) < 1e-14 && continue

        # Reduced matrix elements of l and s on ket b
        l_rme = lb > 0 ? sqrt(Float64(lb * (lb + 1) * (2 * lb + 1))) : 0.0
        s_rme = sqrt(1.5) # sqrt(1/2 * 3/2 * 2)

        acc = 0.0
        for s2a in (-1, 1), s2b in (-1, 1)
            msa = 0.5 * s2a; msb = 0.5 * s2b
            mla = ma - msa; mlb = mb - msb
            (abs(mla) <= la && abs(msb) <= 0.5 && abs(mlb) <= lb) || continue
            cga = Float64(clebschgordan(la, mla, 0.5, msa, ja, ma))
            cgb = Float64(clebschgordan(lb, mlb, 0.5, msb, jb, mb))
            (cga == 0.0 || cgb == 0.0) && continue

            for q1 in -1:1
                nu = mu - q1
                abs(nu) <= 1 || continue
                cg_tens = Float64(clebschgordan(1, q1, 1, nu, 2, mu))
                cg_tens == 0.0 && continue

                # 1. Orbital term: 2/3 * gl * <la mla | Y_{1,q1} | lb mlb'> <lb mlb' | l_nu | lb mlb> (delta_{s,s'})
                orb_term = 0.0
                if s2a == s2b && l_rme > 0.0
                    ml_mid = mlb + nu
                    if abs(ml_mid) <= lb && mla == ml_mid + q1
                        we_y1 = (iseven(la - round(Int, mla)) ? 1.0 : -1.0) *
                                Float64(wigner3j(la, 1, lb, -mla, q1, ml_mid))
                        we_l  = (iseven(lb - round(Int, ml_mid)) ? 1.0 : -1.0) *
                                Float64(wigner3j(lb, 1, lb, -ml_mid, nu, mlb))
                        orb_term = (2.0 / 3.0) * gl * (y1_rme * we_y1) * (l_rme * we_l)
                    end
                end

                # 2. Spin term: gs * <la mla | Y_{1,q1} | lb mlb> * <1/2 msa | s_nu | 1/2 msb>
                spin_term = 0.0
                if mla == mlb + q1 && round(Int, round(2 * msa)) == round(Int, round(2 * (msb + nu)))
                    we_y1 = (iseven(la - round(Int, mla)) ? 1.0 : -1.0) *
                            Float64(wigner3j(la, 1, lb, -mla, q1, mlb))
                    we_s  = (iseven(round(Int, 1 - s2a) ÷ 2) ? 1.0 : -1.0) *
                            Float64(wigner3j(0.5, 1, 0.5, -msa, nu, msb))
                    spin_term = gs * (y1_rme * we_y1) * (s_rme * we_s)
                end

                acc += cga * cgb * cg_tens * (orb_term + spin_term)
            end
        end
        M2[mu + 3][p, q] = sqrt(10.0) * R1 * acc
    end

    # Assert exact spherical tensor Hermiticity: (M_{2,mu})^\dagger = (-1)^mu M_{2,-mu}
    for mu in -2:2
        sgn = iseven(mu) ? 1.0 : -1.0
        err = norm(M2[mu + 3]' - sgn .* M2[-mu + 3])
        @assert err < 1e-13 "M2 Hermiticity failed for mu=$mu: err=$err"
    end
    return M2
end

double_factorial(n::Int) = n <= 1 ? 1.0 : Float64(n) * double_factorial(n - 2)

function rate_EL(L::Int, E_gamma::Float64, B_EL::Float64)::Float64
    E_gamma <= 0.0 && return 0.0
    pref = (8.0 * pi * (L + 1)) / (L * double_factorial(2 * L + 1)^2)
    return (pref / HBAR_MEV_S) * ALPHA_HBARC * (E_gamma / HBARC_MEV_FM)^(2 * L + 1) * B_EL
end

function rate_ML(L::Int, E_gamma::Float64, B_ML::Float64)::Float64
    E_gamma <= 0.0 && return 0.0
    pref = (8.0 * pi * (L + 1)) / (L * double_factorial(2 * L + 1)^2)
    muN2_over_e2 = (HBARC_MEV_FM / (2.0 * M_PROTON_MEV))^2
    return (pref / HBAR_MEV_S) * ALPHA_HBARC * muN2_over_e2 * (E_gamma / HBARC_MEV_FM)^(2 * L + 1) * B_ML
end

function main()
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))
    t0 = time()

    logline("==================================================================================")
    logline("64Ge (40Ca-Core fp+0g9/2) 3-_1 Lifetime, Coulomb Isospin-Mixing E1 & M2 Competition")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    snt_ca40 = joinpath(@__DIR__, "Ge64_Ca40core_chiEFT.snt")
    rho_init = real.(deserialize(joinpath(@__DIR__, "runs", "64Ge", "hfb_ca40_rho.jls")))
    data = load_snt_mscheme(snt_ca40; A_target=64)
    Jops = build_J_operators(data)
    Pi_op = build_parity_operator(data)
    grid = build_euler_grid(data, Jops; n_alpha=8, n_beta=12, n_gamma=8)

    # Exact E1 (isovector), E3 (1.5, 0.5), M2 (bare and 0.7 quenched)
    E1_iv_ops = build_multipole_operators(data, 1, 64; e_p=0.5, e_n=-0.5)
    E1_pad5   = vcat(E1_iv_ops, [zeros(ComplexF64, length(data.morbs), length(data.morbs)) for _ in 1:2])
    E3_std    = build_multipole_operators(data, 3, 64; e_p=1.5, e_n=0.5)
    M2_bare   = build_m2_operators(data, 64; gs_quench=1.0)
    M2_quench = build_m2_operators(data, 64; gs_quench=0.7)
    M2_q_pad7 = vcat(M2_quench, [zeros(ComplexF64, length(data.morbs), length(data.morbs)) for _ in 1:2])

    # 1. Isospin-Symmetric Control Check (no Coulomb => E1 vanishes)
    data_sym, swap = symmetrize_isospin_snt_data(data)
    H_sym = build_sparse_H(data_sym)
    N_morb = length(data.morbs)
    P_pn = zeros(Float64, N_morb, N_morb)
    for i in 1:N_morb
        P_pn[i, swap[i]] = 1.0
    end
    rho_init_sym = 0.5 .* (rho_init .+ P_pn * rho_init * P_pn')
    # Construct exact p<->n identical 12p + 12n Slater orbitals from proton density eigenvectors
    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]
    Fp_sym = eigen(Symmetric(rho_init_sym[idx_p, idx_p]))
    C_p0 = ComplexF64.(Fp_sym.vectors[:, end-11:end])
    C_seed_sym = zeros(ComplexF64, N_morb, 24)
    C_seed_sym[idx_p, 1:12] .= C_p0
    C_seed_sym[idx_n, 13:24] .= C_p0

    Q30_zero = zeros(Float64, N_morb, N_morb)
    Q3_is_sym = [a .+ b for (a, b) in zip(build_multipole_operators(data_sym, 3, 64; e_p=1.0, e_n=0.0),
                                          build_multipole_operators(data_sym, 3, 64; e_p=0.0, e_n=1.0))]
    Q30_sym = real.(0.5 .* (Q3_is_sym[4] .+ Q3_is_sym[4]'))
    C0_sym = solve_constrained_octupole_grassmann(H_sym, Q30_zero,
                 solve_constrained_octupole_slater(H_sym, Q30_zero, C_seed_sym, 0.0; n_iter=100),
                 0.0; n_iter=160)
    C1_sym = solve_constrained_octupole_grassmann(H_sym, Q30_sym, C0_sym, 0.05; n_iter=140)
    ker_sym_pos = compute_amp_gcm_kernels([C0_sym, C1_sym], H_sym, Pi_op, grid, [2];
                                          parity=+1, need_parity_mix=true, Q2=E1_pad5, pi_Q_source=+1)
    ker_sym_neg = compute_amp_gcm_kernels([C0_sym, C1_sym], H_sym, Pi_op, grid, [3];
                                          parity=-1, need_parity_mix=true)
    g2_sym = solve_hill_wheeler_ozaki(ker_sym_pos.Nmat[2], ker_sym_pos.Hmat[2]; norm_cut=1e-6, use_gpu=true, use_crt=true, min_dim=1)
    g3_sym = solve_hill_wheeler_ozaki(ker_sym_neg.Nmat[3], ker_sym_neg.Hmat[3]; norm_cut=1e-6, use_gpu=true, use_crt=true, min_dim=1)
    rme_e1_sym = compute_BEL(1, 2, g2_sym.vecs[:, 1], 3, g3_sym.vecs[:, 1], ker_sym_pos.Q2int[2], 2).rme
    b_e1_sym = abs2(rme_e1_sym) / 7.0
    @assert b_e1_sym < 1e-12 "Zero-Coulomb control failed: B(E1)=$b_e1_sym"
    logline(@sprintf("\n1. Zero-Coulomb Isospin-Symmetric Control: B(E1; 3-_1 -> 2+_1) = %.2e e^2 fm^2 (vanishes < 1e-12)", b_e1_sym))
    flush(stdout)

    # 2. Full Coulomb-Broken 40Ca-Core 3-State Octupole 3D AMP+GCM
    H = build_sparse_H(data)
    Q3_p = build_multipole_operators(data, 3, 64; e_p=1.0, e_n=0.0)
    Q3_n = build_multipole_operators(data, 3, 64; e_p=0.0, e_n=1.0)
    Q3_is = [Q3_p[m] .+ Q3_n[m] for m in 1:7]
    Q30_op = real.(0.5 .* (Q3_is[4] .+ Q3_is[4]'))

    C0 = solve_constrained_octupole_grassmann(H, Q30_zero,
             solve_constrained_octupole_slater(H, Q30_zero, extract_slater_orbitals(rho_init, 24), 0.0; n_iter=120),
             0.0; n_iter=200)
    C_oct1 = solve_constrained_octupole_grassmann(H, Q30_op, C0, 0.035; n_iter=180)
    C_oct2 = solve_constrained_octupole_grassmann(H, Q30_op, C_oct1, 0.075; n_iter=180)
    basis3 = [C0, C_oct1, C_oct2]

    ker_pos_e1 = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [0, 2];
                                         parity=+1, need_parity_mix=true, Q2=E1_pad5, Q3=E3_std, pi_Q_source=+1)
    ker_pos_m2 = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [2];
                                         parity=+1, need_parity_mix=true, Q2=M2_bare, Q3=M2_q_pad7, pi_Q_source=+1)
    ker_neg = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [3];
                                      parity=-1, need_parity_mix=true)
    # Reverse-projection consistency check for E1 (pi_Q_source = -1 on |3^->, projected to 2^+)
    ker_neg_rev = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [3];
                                          parity=-1, need_parity_mix=true, Q2=E1_pad5, pi_Q_source=-1)

    g0 = solve_hill_wheeler_ozaki(ker_pos_e1.Nmat[0], ker_pos_e1.Hmat[0]; norm_cut=1e-6, use_gpu=true, use_crt=true, min_dim=1)
    g2 = solve_hill_wheeler_ozaki(ker_pos_e1.Nmat[2], ker_pos_e1.Hmat[2]; norm_cut=1e-6, use_gpu=true, use_crt=true, min_dim=1)
    g3 = solve_hill_wheeler_ozaki(ker_neg.Nmat[3], ker_neg.Hmat[3]; norm_cut=1e-6, use_gpu=true, use_crt=true, min_dim=1)

    E0 = g0.evals[1]; E2 = g2.evals[1]; E3 = g3.evals[1]
    Ex2_raw = E2 - E0
    Ex3_raw = E3 - E0
    Eg_32_raw = E3 - E2

    rme_e3  = compute_BEL(3, 0, g0.vecs[:, 1], 3, g3.vecs[:, 1], ker_pos_e1.Q3int[0], 3).rme
    rme_e1  = compute_BEL(1, 2, g2.vecs[:, 1], 3, g3.vecs[:, 1], ker_pos_e1.Q2int[2], 3).rme
    rme_e1_rev = compute_BEL(1, 3, g3.vecs[:, 1], 2, g2.vecs[:, 1], ker_neg_rev.Q2int[3], 3).rme
    rme_m2b = compute_BEL(2, 2, g2.vecs[:, 1], 3, g3.vecs[:, 1], ker_pos_m2.Q2int[2], 3).rme
    rme_m2q = compute_BEL(2, 2, g2.vecs[:, 1], 3, g3.vecs[:, 1], ker_pos_m2.Q3int[2], 3).rme

    rev_rel = abs(abs(rme_e1) - abs(rme_e1_rev)) / max(1e-15, abs(rme_e1))
    @assert rev_rel < 1e-10 "E1 reverse-projection mismatch: rev_rel=$rev_rel"

    B_E3 = abs2(rme_e3) / 7.0
    B_E1 = abs2(rme_e1) / 7.0
    B_M2_bare   = abs2(rme_m2b) / 7.0
    B_M2_quench = abs2(rme_m2q) / 7.0

    wu_E1 = 0.06446 * 64.0^(2.0 / 3.0)
    wu_M2 = 1.651 * 64.0^(2.0 / 3.0)
    wu_E3 = weisskopf_EL(3, 64)

    logline("\n2. Coulomb-Broken 40Ca-Core 64Ge Reduced Matrix Elements & Transitions:")
    logline(@sprintf("   E(0+_1) = %.5f MeV | E_x(2+_1) = %.5f MeV | E_x(3-_1) = %.5f MeV | E_gamma(3-->2+)_raw = %.5f MeV",
                     E0, Ex2_raw, Ex3_raw, Eg_32_raw))
    logline(@sprintf("   Wigner reverse-projection check |rme_E1(2+->3-) - rme_E1(3-->2+)| / |rme_E1| = %.2e", rev_rel))
    logline(@sprintf("   B(E3; 3-_1 -> 0+_1)             = %10.4f e^2 fm^6  (%6.3f W.u.)", B_E3, B_E3 / wu_E3))
    logline(@sprintf("   B(E1; 3-_1 -> 2+_1) [Coulomb]   = %10.6f e^2 fm^2  (%6.4f mW.u.)", B_E1, 1e3 * B_E1 / wu_E1))
    logline(@sprintf("   B(M2; 3-_1 -> 2+_1) [bare gs]   = %10.4f mu_N^2 fm^2 (%6.4f W.u.)", B_M2_bare, B_M2_bare / wu_M2))
    logline(@sprintf("   B(M2; 3-_1 -> 2+_1) [0.7*gs]    = %10.4f mu_N^2 fm^2 (%6.4f W.u.)", B_M2_quench, B_M2_quench / wu_M2))

    # 3. Decay Rates, Mixing Ratios & Total Lifetime tau(3-)
    logline("\n3. 3-_1 Transition Rates, 100 : X Branching & Lifetime tau(3-) [Proposal Window: 20..110 ps]:")
    for (regime, eg_30, eg_32) in (("Raw model energies", Ex3_raw, Eg_32_raw),
                                    ("Exp kinematics (2.970 / 2.068 MeV)", 2.970, 2.068))
        logline(@sprintf("   [%s] (E_gamma_E3=%.3f MeV, E_gamma_32=%.3f MeV):", regime, eg_30, eg_32))
        t_e3 = rate_EL(3, eg_30, B_E3)
        t_e1 = rate_EL(1, eg_32, B_E1)
        for (mlbl, bm2) in (("bare gs=1.0", B_M2_bare), ("quenched 0.7", B_M2_quench))
            t_m2 = rate_ML(2, eg_32, bm2)
            t_32 = t_e1 + t_m2
            t_tot = t_e3 + t_32
            tau_ps = 1e12 / t_tot
            e1_frac = 100.0 * t_e1 / max(t_32, 1e-30)
            m2_frac = 100.0 * t_m2 / max(t_32, 1e-30)
            br_e3_per100 = 100.0 * t_e3 / max(t_32, 1e-30)
            logline(@sprintf("     (%s) T_E3=%.3e s^-1 | T_E1=%.3e s^-1 | T_M2=%.3e s^-1 | E1/M2=%.1f%%/%.1f%% | Branch(32:30)=100:%.2f | tau=%.3f ps",
                             mlbl, t_e3, t_e1, t_m2, e1_frac, m2_frac, br_e3_per100, tau_ps))
        end
    end

    @printf("\nRuntime: %.2f s\n", time() - t0)
    push!(lines, @sprintf("\nRuntime: %.2f s", time() - t0))
    logline("ALL_GE64_3MINUS_LIFETIME_E1M2_ISOSPIN_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
end

main()
