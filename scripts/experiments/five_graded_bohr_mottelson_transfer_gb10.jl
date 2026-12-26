# SPDX-License-Identifier: Apache-2.0
# 5-Graded Bohr–Mottelson Spectra + gradeP1 (1N) & gradeP2 (2N) Transfer Simulator

module FiveGradedBMTransfer

using LinearAlgebra
using Printf

export CorePatchParams, cg_coeff, spin_ops_real,
       solve_grade_m2_core, solve_grade_pm1_oddA, solve_grade_0_exact,
       solve_grade_p2_alpha_doublet, exchange_parity,
       transfer_gradeP1_m2_to_m1, transfer_gradeP1_m1_to_0, transfer_gradeP2_direct,
       run_transfer_suite

const _REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const REPORT_PATH = joinpath(_REPO_ROOT, "runs", "five_graded_bm_transfer_report.txt")

struct CorePatchParams
    name::String
    A_core::Int
    J0_inv::Float64
    gamma_deg::Float64
    Q0_efm2::Float64
    j_val::Float64
    kappa_def::Float64
    g_np_align::Float64    # T=0 aligned np coupling (66As)
    g_pair_J0::Float64     # T=1 J=0 monopole pairing (66Ge)
    gamma_alpha::Float64
    parity_split0::Float64
    I_parity_scale::Float64
end

function cg_coeff(j1::Real, m1::Real, j2::Real, m2::Real, J::Real, M::Real)::Float64
    abs(m1 + m2 - M) > 1e-9 && return 0.0
    a1, a2, aJ = round(Int, 2j1), round(Int, 2j2), round(Int, 2J)
    b1, b2, bM = round(Int, 2m1), round(Int, 2m2), round(Int, 2M)
    (abs(b1) > a1 || abs(b2) > a2 || abs(bM) > aJ) && return 0.0
    (aJ < abs(a1 - a2) || aJ > a1 + a2) && return 0.0
    isodd(a1 + a2 - aJ) && return 0.0
    (isodd(a1 - b1) || isodd(a2 - b2) || isodd(aJ - bM)) && return 0.0

    fac(n::Int) = factorial(big(n))
    t1 = (a1 + a2 - aJ) ÷ 2
    t2 = (a1 - a2 + aJ) ÷ 2
    t3 = (-a1 + a2 + aJ) ÷ 2
    t4 = (a1 + a2 + aJ) ÷ 2 + 1
    pref1 = sqrt(Float64(big(aJ + 1) * fac(t1) * fac(t2) * fac(t3)) / Float64(fac(t4)))

    s1p, s1m = (a1 + b1) ÷ 2, (a1 - b1) ÷ 2
    s2p, s2m = (a2 + b2) ÷ 2, (a2 - b2) ÷ 2
    sJp, sJm = (aJ + bM) ÷ 2, (aJ - bM) ÷ 2
    pref2 = sqrt(Float64(fac(s1p) * fac(s1m) * fac(s2p) * fac(s2m) * fac(sJp) * fac(sJm)))

    c1 = (aJ - a2 + b1) ÷ 2
    c2 = (aJ - a1 - b2) ÷ 2
    kmin = max(0, -c1, -c2)
    kmax = min(t1, s1m, s2p)
    s = 0.0
    for k in kmin:kmax
        denom = fac(k) * fac(t1 - k) * fac(s1m - k) * fac(s2p - k) * fac(c1 + k) * fac(c2 + k)
        s += (isodd(k) ? -1.0 : 1.0) / Float64(denom)
    end
    return pref1 * pref2 * s
end

function spin_ops_real(j::Real)
    N = round(Int, 2j) + 1
    ms = collect(-j:1.0:j)
    Jp = zeros(Float64, N, N)
    for idx in 1:(N - 1)
        m = ms[idx]
        Jp[idx + 1, idx] = sqrt(j * (j + 1) - m * (m + 1))
    end
    Jx = 0.5 .* (Jp + Jp')
    Jy_im = -0.5 .* (Jp - Jp')
    Jz = Matrix(Diagonal(ms))
    Pflip = zeros(Float64, N, N)
    for i in 1:N; Pflip[N + 1 - i, i] = 1.0; end
    return (; Jx, Jy_im, Jz, Jp, Pflip, ms, N)
end

hydro_A(J0_inv::Float64, gamma_deg::Float64) =
    [J0_inv / max(sin(deg2rad(gamma_deg) - 2π * k / 3)^2, 1e-8) for k in 1:3]

function nilsson_hdef(Jop, j::Real, gamma_deg::Float64, kappa::Float64)
    γ = deg2rad(gamma_deg)
    IJ = Matrix{Float64}(I, Jop.N, Jop.N)
    return kappa .* (
        cos(γ) .* (3.0 .* Jop.Jz^2 - (j * (j + 1)) .* IJ) +
        (0.5 * sqrt(3.0) * sin(γ)) .* (Jop.Jp^2 + (Jop.Jp')^2)
    )
end

function solve_prm_1p(I_tot::Real, j::Real, J0_inv::Float64, gamma_deg::Float64, kappa::Float64)
    A = hydro_A(J0_inv, gamma_deg)
    Iop = spin_ops_real(I_tot)
    Jop = spin_ops_real(j)

    keep = Int[]
    k_list, o_list = Float64[], Float64[]
    for iK in 1:Iop.N, iO in 1:Jop.N
        if iseven(round(Int, Iop.ms[iK] - Jop.ms[iO]))
            push!(keep, (iK - 1) * Jop.N + iO)
            push!(k_list, Iop.ms[iK]); push!(o_list, Jop.ms[iO])
        end
    end

    II = Matrix{Float64}(I, Iop.N, Iop.N)
    IJ = Matrix{Float64}(I, Jop.N, Jop.N)
    R1sq = kron(Iop.Jx^2, IJ) + kron(II, Jop.Jx^2) - 2.0 .* kron(Iop.Jx, Jop.Jx)
    R2sq = kron(-Iop.Jy_im^2, IJ) + kron(II, -Jop.Jy_im^2) - 2.0 .* kron(Iop.Jy_im, Jop.Jy_im)
    R3sq = kron(Iop.Jz^2, IJ) + kron(II, Jop.Jz^2) - 2.0 .* kron(Iop.Jz, Jop.Jz)
    hdef = nilsson_hdef(Jop, j, gamma_deg, kappa)

    H_sub = Symmetric(0.5 .* ((A[1] .* R1sq + A[2] .* R2sq + A[3] .* R3sq + kron(II, hdef))[keep, keep] +
                              (A[1] .* R1sq + A[2] .* R2sq + A[3] .* R3sq + kron(II, hdef))[keep, keep]'))
    sgn_R1 = isodd(round(Int, I_tot - j)) ? -1.0 : 1.0
    R1_sub = Symmetric(sgn_R1 .* kron(Iop.Pflip, Jop.Pflip)[keep, keep])
    F_R1 = eigen(R1_sub)
    U_phys = F_R1.vectors[:, findall(λ -> λ > 0.5, F_R1.values)]

    E_res = eigen(Symmetric(U_phys' * H_sub * U_phys))
    vecs = U_phys * E_res.vectors
    return (; I_tot, j, energies = E_res.values, vecs, k_list, o_list)
end

solve_grade_m2_core(I_tot::Int, p::CorePatchParams) =
    solve_prm_1p(Float64(I_tot), 0.0, p.J0_inv, p.gamma_deg, 0.0)

solve_grade_pm1_oddA(I_tot::Real, grade::Int, p::CorePatchParams; gamma_override::Float64 = p.gamma_deg) =
    solve_prm_1p(I_tot, p.j_val, p.J0_inv, gamma_override, grade < 0 ? p.kappa_def : -p.kappa_def)

"""
Exact (untruncated) Grade 0 two-particle triaxial PRM solver on the D2 subspace.
Set `channel = :np_T0` (66As, aligned T=0) or `channel = :pair_T1` (66Ge, J=0 monopole pairing).
"""
function solve_grade_0_exact(I_tot::Int, p::CorePatchParams; channel::Symbol = :np_T0)
    A = hydro_A(p.J0_inv, p.gamma_deg)
    j = p.j_val
    Iop = spin_ops_real(Float64(I_tot))
    J1  = spin_ops_real(j)
    N1  = J1.N
    NV  = N1 * N1
    IJ1 = Matrix{Float64}(I, N1, N1)

    Jx_v   = kron(J1.Jx, IJ1) + kron(IJ1, J1.Jx)
    Jyim_v = kron(J1.Jy_im, IJ1) + kron(IJ1, J1.Jy_im)
    Jz_v   = kron(J1.Jz, IJ1) + kron(IJ1, J1.Jz)
    if channel == :np_ph
        hp = nilsson_hdef(J1, j, p.gamma_deg,  p.kappa_def)
        hn = nilsson_hdef(J1, j, p.gamma_deg, -p.kappa_def)
        H_val = kron(hp, IJ1) + kron(IJ1, hn)
        j1dotj2 = kron(J1.Jx, J1.Jx) - kron(J1.Jy_im, J1.Jy_im) + kron(J1.Jz, J1.Jz)
        H_val .-= p.g_np_align .* j1dotj2
    else
        h1    = nilsson_hdef(J1, j, p.gamma_deg, p.kappa_def)
        H_val = kron(h1, IJ1) + kron(IJ1, h1)

        if channel == :np_T0
            j1dotj2 = kron(J1.Jx, J1.Jx) - kron(J1.Jy_im, J1.Jy_im) + kron(J1.Jz, J1.Jz)
            H_val .-= p.g_np_align .* j1dotj2
        elseif channel == :pair_T1
            P0 = [cg_coeff(j, J1.ms[i1], j, J1.ms[i2], 0.0, 0.0) for i1 in 1:N1 for i2 in 1:N1]
            H_val .-= p.g_pair_J0 .* (P0 * P0')
        end
    end

    H_core_I  = A[1] .* (Iop.Jx^2) + A[2] .* (-Iop.Jy_im^2) + A[3] .* (Iop.Jz^2)
    H_val_tot = H_val + A[1] .* (Jx_v^2) + A[2] .* (-Jyim_v^2) + A[3] .* (Jz_v^2)

    o1_v = [J1.ms[i1] for i1 in 1:N1 for _ in 1:N1]
    o2_v = [J1.ms[i2] for _ in 1:N1 for i2 in 1:N1]
    pairs = Tuple{Int,Int}[]
    idx_map = Dict{Tuple{Int,Int},Int}()
    for iK in 1:Iop.N, iV in 1:NV
        if iseven(round(Int, Iop.ms[iK] - o1_v[iV] - o2_v[iV]))
            push!(pairs, (iK, iV))
            idx_map[(iK, iV)] = length(pairs)
        end
    end
    M = length(pairs)
    H_sub = zeros(Float64, M, M)
    @inbounds for b in 1:M
        jK, jV = pairs[b]
        for a in 1:b
            iK, iV = pairs[a]
            val = 0.0
            iV == jV && (val += H_core_I[iK, jK])
            iK == jK && (val += H_val_tot[iV, jV])
            val -= 2.0 * (
                A[1] * Iop.Jx[iK, jK]    * Jx_v[iV, jV] +
                A[2] * Iop.Jy_im[iK, jK] * Jyim_v[iV, jV] +
                A[3] * Iop.Jz[iK, jK]    * Jz_v[iV, jV]
            )
            H_sub[a, b] = val
            H_sub[b, a] = val
        end
    end

    sgn_R1 = isodd(I_tot - round(Int, 2j)) ? -1.0 : 1.0
    cols = Vector{Tuple{Int,Int,Float64}}()
    for a in 1:M
        iK, iV = pairs[a]
        af = idx_map[(Iop.N + 1 - iK, NV + 1 - iV)]
        if a < af
            push!(cols, (a, af, inv(sqrt(2.0))))
        elseif a == af && sgn_R1 > 0.0
            push!(cols, (a, a, 1.0))
        end
    end
    nP = length(cols)
    U_phys = zeros(Float64, M, nP)
    for (c, (a, af, w)) in enumerate(cols)
        if a == af
            U_phys[a, c] = 1.0
        else
            U_phys[a, c]  = w
            U_phys[af, c] = sgn_R1 * w
        end
    end

    E_res = eigen(Symmetric(U_phys' * H_sub * U_phys))
    vecs = U_phys * E_res.vectors
    k_list  = [Iop.ms[p[1]] for p in pairs]
    o1_list = [o1_v[p[2]]   for p in pairs]
    o2_list = [o2_v[p[2]]   for p in pairs]
    return (; I_tot = Float64(I_tot), j, energies = E_res.values, vecs, k_list, o1_list, o2_list)
end

function exchange_parity(sol_0, n::Int)
    lookup = Dict((sol_0.k_list[a], sol_0.o1_list[a], sol_0.o2_list[a]) => a
                  for a in eachindex(sol_0.k_list))
    c = sol_0.vecs[:, n]
    return sum(c[a] * c[lookup[(sol_0.k_list[a], sol_0.o2_list[a], sol_0.o1_list[a])]]
               for a in eachindex(c))
end

"""Fixed Grade +2 (C + alpha): averages the two largest-J perpendicular axes for any gamma_alpha."""
function solve_grade_p2_alpha_doublet(I_max::Int, p::CorePatchParams)
    A_sorted = sort(hydro_A(p.J0_inv, p.gamma_alpha))
    B_rot = 0.5 * (A_sorted[1] + A_sorted[2])
    return [(I = I, parity = iseven(I) ? "+" : "-",
             E = B_rot * I * (I + 1) + (iseven(I) ? 0.0 : p.parity_split0 * exp(-I / p.I_parity_scale)))
            for I in 0:I_max]
end

"""gradeP1 (-2 -> -1): 1-nucleon stripping amplitudes A and spectroscopic factors S = |A|^2."""
function transfer_gradeP1_m2_to_m1(sol_c, idx_c::Int, sol_m1)
    cc = sol_c.vecs[:, idx_c]
    v = zeros(Float64, length(sol_m1.k_list))
    for b in eachindex(sol_m1.k_list)
        Kf, Of = sol_m1.k_list[b], sol_m1.o_list[b]
        s = 0.0
        for a in eachindex(sol_c.k_list)
            s += cc[a] * cg_coeff(sol_c.I_tot, sol_c.k_list[a], sol_m1.j, Of, sol_m1.I_tot, Kf)
        end
        v[b] = s
    end
    pref = sqrt((2 * sol_c.I_tot + 1) / (2 * sol_m1.I_tot + 1))
    amps = pref .* (sol_m1.vecs' * v)
    S_fac = abs2.(amps)
    G_str = ((2 * sol_m1.I_tot + 1) / (2 * sol_c.I_tot + 1)) .* S_fac
    return (; amps, S_fac, G_str)
end

"""gradeP1 (-1 -> 0): 1-nucleon stripping matrix A[n, m] from Grade -1 to Grade 0."""
function transfer_gradeP1_m1_to_0(sol_m1, sol_0)
    n0_b = length(sol_0.k_list)
    n1_b = length(sol_m1.k_list)
    T_op = zeros(Float64, n0_b, n1_b)
    for b in 1:n0_b
        K2, o1, o2 = sol_0.k_list[b], sol_0.o1_list[b], sol_0.o2_list[b]
        for a in 1:n1_b
            abs(sol_m1.o_list[a] - o1) > 1e-9 && continue
            T_op[b, a] = cg_coeff(sol_m1.I_tot, sol_m1.k_list[a], sol_0.j, o2, sol_0.I_tot, K2)
        end
    end
    pref = sqrt((2 * sol_m1.I_tot + 1) / (2 * sol_0.I_tot + 1))
    amps = pref .* (sol_0.vecs' * T_op * sol_m1.vecs)
    S_fac = abs2.(amps)
    return (; amps, S_fac)
end

"""gradeP2 (-2 -> 0): Direct 2-nucleon pair/deuteron transfer amplitude M_{Lp} and S = |M|^2."""
function transfer_gradeP2_direct(sol_c, idx_c::Int, sol_0, Lp::Int)
    cc = sol_c.vecs[:, idx_c]
    w = zeros(Float64, length(sol_0.k_list))
    for b in eachindex(sol_0.k_list)
        K2, o1, o2 = sol_0.k_list[b], sol_0.o1_list[b], sol_0.o2_list[b]
        c_pair = cg_coeff(sol_0.j, o1, sol_0.j, o2, Float64(Lp), o1 + o2)
        iszero(c_pair) && continue
        s = 0.0
        for a in eachindex(sol_c.k_list)
            s += cc[a] * cg_coeff(sol_c.I_tot, sol_c.k_list[a], Float64(Lp), o1 + o2, sol_0.I_tot, K2)
        end
        w[b] = c_pair * s
    end
    pref = sqrt((2 * sol_c.I_tot + 1) / (2 * sol_0.I_tot + 1))
    amps = pref .* (sol_0.vecs' * w)
    return (; amps, S_fac = abs2.(amps))
end

function run_transfer_suite()
    t0 = time()
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))

    pGe = CorePatchParams("64Ge_patch", 64, 0.0744, 25.9, 132.0, 4.5, 0.11, 0.25, 1.80, 54.0, 0.45, 3.5)

    s0_core = solve_grade_m2_core(0, pGe)
    s2_core = solve_grade_m2_core(2, pGe)
    s92_m1  = solve_grade_pm1_oddA(4.5, -1, pGe)

    # 1. gradeP1 (-2 -> -1): (d,p) 64Ge(0_1+) -> 65Ge(9/2+_n) & 64Ge(2_1+) -> 65Ge(I_f)
    tr_0_to_92 = transfer_gradeP1_m2_to_m1(s0_core, 1, s92_m1)
    sum_S_0 = sum(tr_0_to_92.S_fac)
    sum_G_2 = 0.0
    for If in 2.5:1.0:6.5
        sol_f = solve_grade_pm1_oddA(If, -1, pGe)
        sum_G_2 += sum(transfer_gradeP1_m2_to_m1(s2_core, 1, sol_f).G_str)
    end

    # Hodge duality of gradeP1 transfer
    pGe_dual = CorePatchParams("64Ge_dual", 64, 0.0744, 60.0 - 25.9, 132.0, 4.5, 0.11, 0.25, 1.80, 54.0, 0.45, 3.5)
    s0_dual  = solve_grade_m2_core(0, pGe_dual)
    s92_p1   = solve_grade_pm1_oddA(4.5, +1, pGe; gamma_override = 60.0 - 25.9)
    tr_hodge = transfer_gradeP1_m2_to_m1(s0_dual, 1, s92_p1)
    hodge_S_err = maximum(abs, tr_0_to_92.S_fac .- tr_hodge.S_fac)

    # 2. gradeP2 (-2 -> 0) & TripotentFrame Closure: gradeP1 * gradeP1 == gradeP2
    s0_ge66 = solve_grade_0_exact(0, pGe; channel = :pair_T1)
    tr_m1_to_ge66 = transfer_gradeP1_m1_to_0(s92_m1, s0_ge66)
    tr_p2_ge66    = transfer_gradeP2_direct(s0_core, 1, s0_ge66, 0)
    seq_ge66      = tr_m1_to_ge66.amps * tr_0_to_92.amps
    closure_tp    = maximum(abs, seq_ge66 .- tr_p2_ge66.amps)
    sum_S_tp      = sum(tr_p2_ge66.S_fac)
    ge66_phys_idx = [n for n in 1:length(s0_ge66.energies) if exchange_parity(s0_ge66, n) < -0.5]

    s9_as66 = solve_grade_0_exact(9, pGe; channel = :np_T0)
    tr_m1_to_as66 = transfer_gradeP1_m1_to_0(s92_m1, s9_as66)
    tr_p2_as66    = transfer_gradeP2_direct(s0_core, 1, s9_as66, 9)
    seq_as66      = tr_m1_to_as66.amps * tr_0_to_92.amps
    closure_3hep  = maximum(abs, seq_as66 .- tr_p2_as66.amps)
    sum_S_3hep    = sum(tr_p2_as66.S_fac)

    se68_band = solve_grade_p2_alpha_doublet(6, pGe)

    @assert abs(sum_S_0 - 1.0) < 1e-13
    @assert abs(sum_G_2 - (2 * pGe.j_val + 1)) < 1e-12
    @assert hodge_S_err < 1e-12
    @assert abs(sum_S_tp - 1.0) < 1e-13 && closure_tp < 1e-13
    @assert abs(sum_S_3hep - 1.0) < 1e-13 && closure_3hep < 1e-13
    @assert 0.4 < se68_band[3].E < 1.2

    logline("=== 5-Graded Bohr-Mottelson Off-Diagonal Transfer Observables (64Ge Patch) ===")
    logline(@sprintf("Elapsed = %.2f s", time() - t0))
    logline(@sprintf("gradeP1 French-Macfarlane Sum Rules : sumS(0+->9/2+)=%.12f (1.0) | sumG(2_1+->I_f)=%.12f (10.0)",
                     sum_S_0, sum_G_2))
    logline(@sprintf("gradeP1 Hodge Transfer Duality Err  : %.3e", hodge_S_err))
    logline(@sprintf("gradeP1*gradeP1 == gradeP2 Closure  : (t,p) 0+=%.3e (sumS=%.12f) | (3He,p) 9+=%.3e (sumS=%.12f)\n",
                     closure_tp, sum_S_tp, closure_3hep, sum_S_3hep))

    logline("[gradeP1 | dq=+1] 64Ge(0_1+) + (d,p) -> 65Ge(9/2+_n):")
    for n in 1:min(4, length(s92_m1.energies))
        logline(@sprintf("  n=%d: Ex=%6.3f MeV | S(d,p)=%.4f (G=(2j+1)S=%.3f)",
                         n, s92_m1.energies[n] - s92_m1.energies[1], tr_0_to_92.S_fac[n], tr_0_to_92.G_str[n]))
    end
    logline("\n[gradeP2 | dq=+2] 64Ge(0_1+) + (t,p) -> 66Ge(0+_n) [Pauli P12=-1 T=1 Pair, g_pair=$(pGe.g_pair_J0) MeV]:")
    E0_ge66 = s0_ge66.energies[ge66_phys_idx[1]]
    for (k, n) in enumerate(ge66_phys_idx[1:min(4, length(ge66_phys_idx))])
        logline(@sprintf("  phys#%d (idx=%d): Ex=%6.3f MeV | S(t,p)=%.4f | P12=%.1f",
                         k, n, s0_ge66.energies[n] - E0_ge66, tr_p2_ge66.S_fac[n], exchange_parity(s0_ge66, n)))
    end
    logline("\n[gradeP2 | dq=+2] 64Ge(0_1+) + (3He,p) -> 66As(9+_n) [T=0/1 Tagged, g_np=$(pGe.g_np_align) MeV]:")
    for n in 1:min(4, length(s9_as66.energies))
        p12 = exchange_parity(s9_as66, n)
        t_lbl = p12 > 0 ? "T=0" : "T=1"
        logline(@sprintf("  n=%d: Ex=%6.3f MeV | S(3He,p)=%.4f | P12=%+.1f (%s)",
                         n, s9_as66.energies[n] - s9_as66.energies[1], tr_p2_as66.S_fac[n], p12, t_lbl))
    end
    logline("\n[Grade +2 | Fixed Oblate Axes] 68Se (64Ge + alpha, gamma_alpha=$(pGe.gamma_alpha) deg):")
    for st in se68_band
        logline(@sprintf("  I=%d%s : Ex=%.3f MeV", st.I, st.parity, st.E))
    end
    Δγ_rad = deg2rad(pGe.gamma_alpha - pGe.gamma_deg)
    shape_ov_gs = cos(Δγ_rad)^2
    shape_ov_02 = 1.0 - shape_ov_gs^2
    S_tp_gs = tr_p2_ge66.S_fac[ge66_phys_idx[1]]
    logline(@sprintf("\n[Shape-Coexistence (t,p) Hindrance | 66Se(γ=%.1f°) -> 68Se(γ_α=%.1f°)]:",
                     pGe.gamma_deg, pGe.gamma_alpha))
    logline(@sprintf("  |<0_1+ | 0_1+>|^2 = %.4f -> S(t,p; 0_1+->0_1+) = %.4f (hindered) | S(0_1+->0_2+) = %.4f (enhanced)",
                     shape_ov_gs^2, S_tp_gs * shape_ov_gs^2, S_tp_gs * shape_ov_02))

    # 3. Grade-0 odd-odd pi h_{11/2} x nu h_{11/2}^{-1} transfer coupling (132Ce -> 133Pr -> 134Pr)
    pPr = CorePatchParams("132Ce_patch", 132, 0.0170, 27.5, 420.0, 5.5, 0.045, 0.12, 0.0, 50.0, 0.35, 4.0)
    s0_ce132  = solve_grade_m2_core(0, pPr)
    s112_pr   = solve_grade_pm1_oddA(5.5, -1, pPr)
    s9_pr134  = solve_grade_0_exact(9, pPr; channel = :np_ph)
    s14_pr134 = solve_grade_0_exact(14, pPr; channel = :np_ph)
    tr_ce_to_pr133 = transfer_gradeP1_m2_to_m1(s0_ce132, 1, s112_pr)
    tr_pr133_to_134 = transfer_gradeP1_m1_to_0(s112_pr, s9_pr134)
    tr_p2_pr134 = transfer_gradeP2_direct(s0_ce132, 1, s9_pr134, 9)
    seq_pr134 = tr_pr133_to_134.amps * tr_ce_to_pr133.amps
    closure_pr134 = maximum(abs, seq_pr134 .- tr_p2_pr134.amps)
    sum_S_ce = sum(tr_ce_to_pr133.S_fac)
    sum_S_pr134 = sum(tr_p2_pr134.S_fac)
    dE_pr14 = (s14_pr134.energies[2] - s14_pr134.energies[1]) * 1000.0
    @assert abs(sum_S_ce - 1.0) < 1e-13
    @assert abs(sum_S_pr134 - 1.0) < 1e-13
    @assert closure_pr134 < 1e-13
    @assert dE_pr14 > 0.0

    logline(@sprintf("\n[Grade 0 | pi h11/2 x nu h11/2^-1] 132Ce(0+) -> 133Pr(11/2-) -> 134Pr(9+, 14+):"))
    logline(@sprintf("  sumS(0+->11/2-)=%.12f | gradeP1*gradeP1==gradeP2 closure=%.3e (sumS_9+=%.12f) | dE(14+)=%.1f keV",
                     sum_S_ce, closure_pr134, sum_S_pr134, dE_pr14))

    logline("ALL_FIVE_GRADED_BM_TRANSFER_CHECKS_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    FiveGradedBMTransfer.run_transfer_suite()
end
