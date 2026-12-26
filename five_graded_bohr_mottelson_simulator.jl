# SPDX-License-Identifier: Apache-2.0
# 5-Graded Triaxial Bohr-Mottelson Core + Valence/Cluster Simple Spectra Simulator
# Grades q = k - 2 in {-2 (C), -1 (C+n/p), 0 (C+np), +1 (C+t/3He), +2 (C+alpha)}

module FiveGradedBohrMottelson

using LinearAlgebra
using Printf

export CorePatchParams, spin_ops_real, cg_coeff,
       solve_grade_m2_core, solve_grade_pm1_oddA, solve_grade_0_oddodd,
       solve_grade_p2_alpha_doublet, compute_core_BE2,
       transfer_gradeP1_core_to_oddA, transfer_gradeP1_oddA_to_oddodd,
       transfer_gradeP2_core_to_pair, verify_transfer_laws,
       gradeP1_transfer_S, gradeP1_m1_to_0, gradeP1_0_to_p1, gradeP1_p1_to_p2,
       gradeP2_pair_transfer_S, gradeP2_0_to_p2, run_patch_simulation

const REPORT_PATH = joinpath(@__DIR__, "runs", "five_graded_bohr_mottelson_report.txt")

struct CorePatchParams
    name::String
    A_core::Int
    J0_inv::Float64       # hbar^2 / (2 J0) in MeV (hydrodynamic scale)
    gamma_deg::Float64    # triaxiality gamma in (0 deg, 60 deg)
    Q0_efm2::Float64      # intrinsic quadrupole moment Q0 (e*fm^2)
    j_val::Float64        # valence intruder spin (e.g. 4.5 for 0g_{9/2})
    kappa_def::Float64    # Nilsson quadrupole splitting scale kappa > 0 (MeV)
    g_np_align::Float64   # T=0 isoscalar np alignment coupling (MeV)
    gamma_alpha::Float64  # gamma_deg of C+alpha core (e.g. oblate 54 deg for 68Se)
    parity_split0::Float64 # octupole/alpha parity-doublet splitting Delta0 (MeV)
    I_parity_scale::Float64
end

"""Exact Racah Clebsch-Gordan <j1 m1, j2 m2 | J M> for integer & half-integer spins."""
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

    num1 = big(aJ + 1) * fac(t1) * fac(t2) * fac(t3)
    pref1 = sqrt(Float64(num1) / Float64(fac(t4)))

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

"""Real-arithmetic spin matrices: Jx, Jz real symmetric; Jy = im * Jy_im (real skew)."""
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
    for i in 1:N
        Pflip[N + 1 - i, i] = 1.0
    end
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

"""Core solver for 0 or 1 valence particle (grade = -2 with j=0; grade = -1/+1 with +-kappa)."""
function solve_prm_1p(I_tot::Real, j::Real, J0_inv::Float64, gamma_deg::Float64, kappa::Float64)
    A = hydro_A(J0_inv, gamma_deg)
    Iop = spin_ops_real(I_tot)
    Jop = spin_ops_real(j)

    keep = Int[]
    k_list = Float64[]
    o_list = Float64[]
    for iK in 1:Iop.N, iO in 1:Jop.N
        if iseven(round(Int, Iop.ms[iK] - Jop.ms[iO]))
            push!(keep, (iK - 1) * Jop.N + iO)
            push!(k_list, Iop.ms[iK])
            push!(o_list, Jop.ms[iO])
        end
    end

    II = Matrix{Float64}(I, Iop.N, Iop.N)
    IJ = Matrix{Float64}(I, Jop.N, Jop.N)
    I1sq = kron(Iop.Jx^2, IJ)
    I2sq = kron(-Iop.Jy_im^2, IJ)
    I3sq = kron(Iop.Jz^2, IJ)

    R1sq = I1sq + kron(II, Jop.Jx^2) - 2.0 .* kron(Iop.Jx, Jop.Jx)
    R2sq = I2sq + kron(II, -Jop.Jy_im^2) - 2.0 .* kron(Iop.Jy_im, Jop.Jy_im)
    R3sq = I3sq + kron(II, Jop.Jz^2) - 2.0 .* kron(Iop.Jz, Jop.Jz)
    hdef = nilsson_hdef(Jop, j, gamma_deg, kappa)

    H_sub = (A[1] .* R1sq + A[2] .* R2sq + A[3] .* R3sq + kron(II, hdef))[keep, keep]
    H_sub = Symmetric(0.5 .* (H_sub + H_sub'))

    sgn_R1 = isodd(round(Int, I_tot - j)) ? -1.0 : 1.0
    R1_sub = Symmetric(sgn_R1 .* kron(Iop.Pflip, Jop.Pflip)[keep, keep])
    F_R1 = eigen(R1_sub)
    pos = findall(λ -> λ > 0.5, F_R1.values)
    U_phys = F_R1.vectors[:, pos]

    E_res = eigen(Symmetric(U_phys' * H_sub * U_phys))
    vecs = U_phys * E_res.vectors
    axes = [
        (I1 = dot(vecs[:, n], I1sq[keep, keep] * vecs[:, n]),
         I2 = dot(vecs[:, n], I2sq[keep, keep] * vecs[:, n]),
         I3 = dot(vecs[:, n], I3sq[keep, keep] * vecs[:, n]))
        for n in 1:length(E_res.values)
    ]
    return (; I_tot, j, energies = E_res.values, vecs, k_list, o_list, axes)
end

solve_grade_m2_core(I_tot::Int, p::CorePatchParams) =
    solve_prm_1p(Float64(I_tot), 0.0, p.J0_inv, p.gamma_deg, 0.0)

solve_grade_pm1_oddA(I_tot::Real, grade::Int, p::CorePatchParams; gamma_override::Float64 = p.gamma_deg) =
    solve_prm_1p(I_tot, p.j_val, p.J0_inv, gamma_override, grade < 0 ? p.kappa_def : -p.kappa_def)

"""Exact untruncated D₂-projected Grade 0 (k=2): Core + πj ⊗ νj solver."""
function solve_grade_0_oddodd(I_tot::Int, p::CorePatchParams)
    A = hydro_A(p.J0_inv, p.gamma_deg)
    j = p.j_val
    Iop = spin_ops_real(Float64(I_tot))
    J1  = spin_ops_real(j)
    IJ1 = Matrix{Float64}(I, J1.N, J1.N)
    NV  = J1.N * J1.N

    Jx_v   = kron(J1.Jx, IJ1) + kron(IJ1, J1.Jx)
    Jyim_v = kron(J1.Jy_im, IJ1) + kron(IJ1, J1.Jy_im)
    Jz_v   = kron(J1.Jz, IJ1) + kron(IJ1, J1.Jz)
    Pfl_v  = kron(J1.Pflip, J1.Pflip)
    h1     = nilsson_hdef(J1, j, p.gamma_deg, p.kappa_def)
    j1dotj2 = kron(J1.Jx, J1.Jx) - kron(J1.Jy_im, J1.Jy_im) + kron(J1.Jz, J1.Jz)
    H_val  = kron(h1, IJ1) + kron(IJ1, h1) - p.g_np_align .* j1dotj2

    keep = Int[]
    k_list, o1_list, o2_list = Float64[], Float64[], Float64[]
    for iK in 1:Iop.N, i1 in 1:J1.N, i2 in 1:J1.N
        K, o1, o2 = Iop.ms[iK], J1.ms[i1], J1.ms[i2]
        if iseven(round(Int, K - (o1 + o2)))
            push!(keep, (iK - 1) * NV + (i1 - 1) * J1.N + i2)
            push!(k_list, K); push!(o1_list, o1); push!(o2_list, o2)
        end
    end

    II = Matrix{Float64}(I, Iop.N, Iop.N)
    IV = Matrix{Float64}(I, NV, NV)
    I1sq = kron(Iop.Jx^2, IV)
    I2sq = kron(-Iop.Jy_im^2, IV)
    I3sq = kron(Iop.Jz^2, IV)

    R1sq = I1sq + kron(II, Jx_v^2)     - 2.0 .* kron(Iop.Jx, Jx_v)
    R2sq = I2sq + kron(II, -Jyim_v^2)  - 2.0 .* kron(Iop.Jy_im, Jyim_v)
    R3sq = I3sq + kron(II, Jz_v^2)     - 2.0 .* kron(Iop.Jz, Jz_v)
    H_sub = (A[1] .* R1sq + A[2] .* R2sq + A[3] .* R3sq + kron(II, H_val))[keep, keep]
    H_sub = Symmetric(0.5 .* (H_sub + H_sub'))

    sgn_R1 = isodd(I_tot - round(Int, 2j)) ? -1.0 : 1.0
    R1_sub = Symmetric(sgn_R1 .* kron(Iop.Pflip, Pfl_v)[keep, keep])
    F_R1 = eigen(R1_sub)
    U_phys = F_R1.vectors[:, findall(λ -> λ > 0.5, F_R1.values)]

    E_res = eigen(Symmetric(U_phys' * H_sub * U_phys))
    vecs = U_phys * E_res.vectors
    ψ = vecs[:, 1]
    ax = (I1 = dot(ψ, I1sq[keep, keep] * ψ),
          I2 = dot(ψ, I2sq[keep, keep] * ψ),
          I3 = dot(ψ, I3sq[keep, keep] * ψ))
    return (; I_tot, j, energies = E_res.values, vecs, k_list, o1_list, o2_list, yrast_axes = ax)
end

"""Grade +2 (k=4): C + alpha parity-doublet cluster-core band (0+, 1-, 2+, 3-, 4+...)."""
function solve_grade_p2_alpha_doublet(I_max::Int, p::CorePatchParams)
    out = NamedTuple[]
    A_eff = hydro_A(p.J0_inv, p.gamma_alpha)
    A_perp = sort(A_eff)[1:2]
    B_rot = 0.5 * (A_perp[1] + A_perp[2])
    for I in 0:I_max
        pi_sign = iseven(I) ? "+" : "-"
        E_rot = B_rot * I * (I + 1)
        E_par = iseven(I) ? 0.0 : p.parity_split0 * exp(-I / p.I_parity_scale)
        push!(out, (I = I, parity = pi_sign, E = E_rot + E_par))
    end
    return out
end

"""Exact collective B(E2; I_i -> I_f) in e^2 fm^4 and W.u. between two PRM eigenstates."""
function compute_core_BE2(sol_i, idx_i::Int, sol_f, idx_f::Int, p::CorePatchParams)
    γ = deg2rad(p.gamma_deg)
    ci, cf = sol_i.vecs[:, idx_i], sol_f.vecs[:, idx_f]
    amp = 0.0
    for a in eachindex(cf), b in eachindex(ci)
        abs(sol_f.o_list[a] - sol_i.o_list[b]) > 1e-9 && continue
        Ki, Kf = sol_i.k_list[b], sol_f.k_list[a]
        m0 = cos(γ) * cg_coeff(sol_i.I_tot, Ki, 2.0, 0.0, sol_f.I_tot, Kf)
        m2 = (sin(γ) / sqrt(2.0)) * (
            cg_coeff(sol_i.I_tot, Ki, 2.0,  2.0, sol_f.I_tot, Kf) +
            cg_coeff(sol_i.I_tot, Ki, 2.0, -2.0, sol_f.I_tot, Kf)
        )
        amp += cf[a] * ci[b] * (m0 + m2)
    end
    BE2_efm4 = (5.0 / (16π)) * (p.Q0_efm2^2) * (amp^2)
    wu = 0.05940 * (p.A_core^(4 / 3))
    return (; BE2_efm4, BE2_Wu = BE2_efm4 / wu)
end

"""gradeP1 (Δq = +1): 1-nucleon stripping Core (q=-2) -> Odd-A (q=-1), e.g. 64Ge(d,p)65Ge."""
function transfer_gradeP1_core_to_oddA(sol_c, idx_c::Int, sol_f, idx_f::Int; u_bcs::Float64 = 1.0)
    cc, cf = sol_c.vecs[:, idx_c], sol_f.vecs[:, idx_f]
    amp = 0.0
    for a in eachindex(cf), b in eachindex(cc)
        cg = cg_coeff(sol_c.I_tot, sol_c.k_list[b], sol_f.j, sol_f.o_list[a], sol_f.I_tot, sol_f.k_list[a])
        cg == 0.0 && continue
        amp += cf[a] * cc[b] * cg
    end
    A = u_bcs * sqrt((2 * sol_c.I_tot + 1) / (2 * sol_f.I_tot + 1)) * amp
    return (; amplitude = A, S_factor = A^2)
end

"""gradeP1 (Δq = +1): 1-nucleon stripping Odd-A (q=-1) -> Odd-Odd (q=0), e.g. 65Ge(³He,d)66As."""
function transfer_gradeP1_oddA_to_oddodd(sol_1, idx_1::Int, sol_0, idx_0::Int;
                                         add_slot::Int = 1, u_bcs::Float64 = 1.0)
    c1, c0 = sol_1.vecs[:, idx_1], sol_0.vecs[:, idx_0]
    amp = 0.0
    for a in eachindex(c0), b in eachindex(c1)
        o_spec = add_slot == 1 ? sol_0.o2_list[a] : sol_0.o1_list[a]
        abs(o_spec - sol_1.o_list[b]) > 1e-9 && continue
        o_add = add_slot == 1 ? sol_0.o1_list[a] : sol_0.o2_list[a]
        cg = cg_coeff(sol_1.I_tot, sol_1.k_list[b], sol_1.j, o_add, sol_0.I_tot, sol_0.k_list[a])
        cg == 0.0 && continue
        amp += c0[a] * c1[b] * cg
    end
    A = u_bcs * sqrt((2 * sol_1.I_tot + 1) / (2 * sol_0.I_tot + 1)) * amp
    return (; amplitude = A, S_factor = A^2)
end

"""
gradeP2 (Δq = +2): 2-nucleon pair transfer Core (q=-2) -> q=0:
  - Odd  J_pair (1, 3, ..., 9): T=0 isoscalar np transfer (³He, p), e.g. 64Ge(0⁺) -> 66As(9⁺)
  - Even J_pair (0, 2, ..., 8): T=1 identical-pair transfer (t, p), e.g. 64Ge(0⁺) -> 66Ge(0⁺, 2⁺)
"""
function transfer_gradeP2_core_to_pair(sol_c, idx_c::Int, sol_0, idx_0::Int, J_pair::Int;
                                       pair_bcs::Float64 = 1.0)
    cc, c0 = sol_c.vecs[:, idx_c], sol_0.vecs[:, idx_0]
    amp = 0.0
    for a in eachindex(c0), b in eachindex(cc)
        o_pair = sol_0.o1_list[a] + sol_0.o2_list[a]
        cg_p = cg_coeff(sol_0.j, sol_0.o1_list[a], sol_0.j, sol_0.o2_list[a], Float64(J_pair), o_pair)
        cg_p == 0.0 && continue
        cg_r = cg_coeff(sol_c.I_tot, sol_c.k_list[b], Float64(J_pair), o_pair, sol_0.I_tot, sol_0.k_list[a])
        cg_r == 0.0 && continue
        amp += c0[a] * cc[b] * cg_p * cg_r
    end
    A = pair_bcs * sqrt((2 * sol_c.I_tot + 1) / (2 * sol_0.I_tot + 1)) * amp
    return (; amplitude = A, S_2n = A^2)
end

"""Verify exact Macfarlane–French sum rules AND `gradeP1 * gradeP1 = gradeP2` closure."""
function verify_transfer_laws(p::CorePatchParams)
    s0_core = solve_grade_m2_core(0, p)
    s92_odd = solve_grade_pm1_oddA(p.j_val, -1, p)
    s9_oo   = solve_grade_0_oddodd(9, p)
    s0_oo   = solve_grade_0_oddodd(0, p)

    sum_1n_a = sum(transfer_gradeP1_core_to_oddA(s0_core, 1, s92_odd, n).S_factor
                   for n in 1:length(s92_odd.energies))
    sum_1n_b = sum(transfer_gradeP1_oddA_to_oddodd(s92_odd, 1, s9_oo, n).S_factor
                   for n in 1:length(s9_oo.energies))

    sum_2n_T0 = sum(transfer_gradeP2_core_to_pair(s0_core, 1, s9_oo, n, 9).S_2n
                    for n in 1:length(s9_oo.energies))
    sum_2n_T1 = sum(transfer_gradeP2_core_to_pair(s0_core, 1, s0_oo, n, 0).S_2n
                    for n in 1:length(s0_oo.energies))

    J_p = 9
    sgn_exch = isodd(round(Int, 2 * p.j_val) - J_p) ? -1.0 : 1.0
    seq_amp = sum(
        transfer_gradeP1_oddA_to_oddodd(s92_odd, n1, s9_oo, 1).amplitude *
        transfer_gradeP1_core_to_oddA(s0_core, 1, s92_odd, n1).amplitude
        for n1 in 1:length(s92_odd.energies)
    )
    dir_amp = transfer_gradeP2_core_to_pair(s0_core, 1, s9_oo, 1, J_p).amplitude
    closure_err = abs(seq_amp - sgn_exch * dir_amp)

    @assert abs(sum_1n_a - 1.0) < 1e-13 && abs(sum_1n_b - 1.0) < 1e-13
    @assert abs(sum_2n_T0 - 1.0) < 1e-13 && abs(sum_2n_T1 - 1.0) < 1e-13
    @assert closure_err < 1e-13

    S_dp   = transfer_gradeP1_core_to_oddA(s0_core, 1, s92_odd, 1).S_factor
    S_3Hed = transfer_gradeP1_oddA_to_oddodd(s92_odd, 1, s9_oo, 1).S_factor
    S_3Hep = transfer_gradeP2_core_to_pair(s0_core, 1, s9_oo, 1, 9).S_2n
    S_tp   = transfer_gradeP2_core_to_pair(s0_core, 1, s0_oo, 1, 0).S_2n

    return (; sum_1n_a, sum_1n_b, sum_2n_T0, sum_2n_T1, closure_err,
              S_dp, S_3Hed, S_3Hep, S_tp)
end

gradeP1_transfer_S(sol_core, idx_core::Int, sol_odd, idx_odd::Int) =
    transfer_gradeP1_core_to_oddA(sol_core, idx_core, sol_odd, idx_odd)

gradeP2_pair_transfer_S(sol_c, idx_c::Int, sol_0, idx_0::Int; J_pair::Int = 9) =
    transfer_gradeP2_core_to_pair(sol_c, idx_c, sol_0, idx_0, J_pair)

gradeP1_m1_to_0(sol_odd, idx_odd::Int, sol_oddodd, idx_np::Int) =
    transfer_gradeP1_oddA_to_oddodd(sol_odd, idx_odd, sol_oddodd, idx_np)

function gradeP1_0_to_p1(sol_oddodd, idx_np::Int, sol_hole, idx_hole::Int)
    ci, cf = sol_oddodd.vecs[:, idx_np], sol_hole.vecs[:, idx_hole]
    amp = 0.0
    for a in eachindex(cf), b in eachindex(ci)
        abs(sol_oddodd.o1_list[b] - sol_hole.o_list[a]) > 1e-9 && continue
        Om2 = sol_oddodd.o2_list[b]
        cg = cg_coeff(sol_oddodd.I_tot, sol_oddodd.k_list[b], sol_hole.j, -Om2, sol_hole.I_tot, sol_hole.k_list[a])
        cg == 0.0 && continue
        phase = isodd(round(Int, sol_hole.j - Om2)) ? -1.0 : 1.0
        amp += cf[a] * ci[b] * phase * cg
    end
    A = sqrt((2 * sol_oddodd.I_tot + 1) / (2 * sol_hole.I_tot + 1)) * amp
    return (; amplitude = A, S_factor = A^2)
end

function gradeP1_p1_to_p2(sol_hole, idx_hole::Int, I_p2::Int)
    ci = sol_hole.vecs[:, idx_hole]
    amp = 0.0
    for b in eachindex(ci)
        Ki, Omh = sol_hole.k_list[b], sol_hole.o_list[b]
        phase = isodd(round(Int, sol_hole.j - Omh)) ? -1.0 : 1.0
        amp += ci[b] * phase * cg_coeff(sol_hole.I_tot, Ki, sol_hole.j, -Omh, Float64(I_p2), 0.0)
    end
    A = sqrt((2 * sol_hole.I_tot + 1) / (2 * I_p2 + 1)) * amp
    return (; amplitude = A, S_factor = A^2)
end

function gradeP2_0_to_p2(sol_oddodd, idx_np::Int, I_p2::Int; J_pair::Int = round(Int, 2 * sol_oddodd.j))
    c0 = sol_oddodd.vecs[:, idx_np]
    amp = 0.0
    for a in eachindex(c0)
        o_pair = sol_oddodd.o1_list[a] + sol_oddodd.o2_list[a]
        cg_p = cg_coeff(sol_oddodd.j, sol_oddodd.o1_list[a], sol_oddodd.j, sol_oddodd.o2_list[a], Float64(J_pair), o_pair)
        cg_p == 0.0 && continue
        cg_r = cg_coeff(sol_oddodd.I_tot, sol_oddodd.k_list[a], Float64(J_pair), -o_pair, Float64(I_p2), 0.0)
        cg_r == 0.0 && continue
        amp += c0[a] * cg_p * cg_r
    end
    A = sqrt((2 * sol_oddodd.I_tot + 1) / (2 * I_p2 + 1)) * amp
    return (; J_pair, amplitude = A, S_2n = A^2)
end

"""
    feshbach_p0_doorway_self_energy(sol_m1, sol_0, E; eta=0.10, g_coup=0.25)

Computes the Feshbach P0 doorway self-energy
`Sigma_Q(E) = H_PQ * (E - H_QQ + i*eta)^(-1) * H_QP`
built directly from the `gradeP1` spectroscopic amplitudes linking `sol_m1` (Grade -1)
to the `sol_0` (Grade 0) doorway spectrum `H_QQ`, returning `(DeltaE_pol, Gamma_down, sum_err)`.
"""
function feshbach_p0_doorway_self_energy(sol_m1, sol_0, E::Float64;
                                         eta::Float64 = 0.10, g_coup::Float64 = 0.25)
    E_base = sol_0.energies[1]
    E_Q = sol_0.energies .- E_base
    # Build exact gradeP1 coupling vector H_QP (m_0 x 1) from m1 yrast state (idx=1) -> Grade 0 doorway states
    n0 = length(E_Q)
    V_QP = Vector{Float64}(undef, n0)
    for m in 1:n0
        V_QP[m] = g_coup * gradeP1_m1_to_0(sol_m1, 1, sol_0, m).amplitude
    end
    # Schur complement self-energy H_PQ * (E - H_QQ + i*eta)^(-1) * H_QP
    G_Q = ComplexF64.(1.0 ./ ((E .- E_Q) .+ im * eta))
    Sigma = sum(abs2(V_QP[m]) * G_Q[m] for m in 1:n0)
    DeltaE_pol = real(Sigma)
    Gamma_down = -2.0 * imag(Sigma)
    # Macfarlane-French sum rule check: sum_m |V_QP[m]|^2 == g_coup^2 * sum_m S_m == g_coup^2
    sum_err = abs(sum(abs2, V_QP) - g_coup^2)
    return (; DeltaE_pol, Gamma_down, sum_err)
end

function run_patch_simulation()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    t0 = time()
    p30 = CorePatchParams("DF30", 64, 0.25, 30.0, 100.0, 4.5, 0.12, 0.15, 55.0, 0.4, 4.0)
    s0_30 = solve_grade_m2_core(0, p30)
    s2_30 = solve_grade_m2_core(2, p30)
    df_ratio_err = abs(s2_30.energies[2] / s2_30.energies[1] - 2.0)
    df_forb_be2  = compute_core_BE2(s2_30, 2, s0_30, 1, p30).BE2_efm4
    @assert df_ratio_err < 1e-13 && df_forb_be2 < 1e-13

    pax = CorePatchParams("Axial", 64, 0.25, 0.05, 100.0, 4.5, 0.12, 0.15, 55.0, 0.4, 4.0)
    s0_ax, s2_ax, s4_ax = solve_grade_m2_core(0, pax), solve_grade_m2_core(2, pax), solve_grade_m2_core(4, pax)
    alaga_err = abs(compute_core_BE2(s4_ax, 1, s2_ax, 1, pax).BE2_efm4 /
                    compute_core_BE2(s2_ax, 1, s0_ax, 1, pax).BE2_efm4 - 10.0 / 7.0)
    @assert alaga_err < 1e-6

    pGe = CorePatchParams("64Ge_patch", 64, 0.0744, 25.9, 132.0, 4.5, 0.11, 0.25, 54.0, 0.45, 3.5)
    g_m1 = solve_grade_pm1_oddA(6.5, -1, pGe; gamma_override = 25.9)
    g_p1 = solve_grade_pm1_oddA(6.5, +1, pGe; gamma_override = 60.0 - 25.9)
    hodge_err = maximum(abs, g_m1.energies .- g_p1.energies)
    @assert hodge_err < 1e-12

    logline("=== 5-Graded Bohr-Mottelson Core+Cluster Patch: 64Ge -> 68Se ===")
    logline(@sprintf("Self-Checks: DF30_ratio=%.2e, DF30_B(E2;2_2->0_1)=%.2e, Alaga=%.2e, Hodge(-1<->+1)=%.2e\n",
                     df_ratio_err, df_forb_be2, alaga_err, hodge_err))

    s0 = solve_grade_m2_core(0, pGe)
    s2 = solve_grade_m2_core(2, pGe)
    s3 = solve_grade_m2_core(3, pGe)
    s4 = solve_grade_m2_core(4, pGe)
    b21_01 = compute_core_BE2(s2, 1, s0, 1, pGe)
    b22_21 = compute_core_BE2(s2, 2, s2, 1, pGe)
    b22_01 = compute_core_BE2(s2, 2, s0, 1, pGe)
    logline("[Grade -2 | k=0] 64Ge Core (gamma = $(pGe.gamma_deg) deg):")
    logline(@sprintf("  Ex(2_1+)=%.3f, Ex(2_2+)=%.3f, Ex(3_1+)=%.3f, Ex(4_1+)=%.3f MeV",
                     s2.energies[1], s2.energies[2], s3.energies[1], s4.energies[1]))
    logline(@sprintf("  B(E2; 2_1+->0_1+)=%.2f W.u. | B(E2; 2_2+->2_1+)=%.2f W.u. | B(E2; 2_2+->0_1+)=%.2f W.u.\n",
                     b21_01.BE2_Wu, b22_21.BE2_Wu, b22_01.BE2_Wu))

    logline("[Grade -1 | k=1] 65Ge/65As (64Ge + 0g9/2 particle, +kappa):")
    s92 = solve_grade_pm1_oddA(4.5, -1, pGe)
    E0_m1 = s92.energies[1]
    for I in (4.5, 5.5, 6.5, 7.5, 8.5)
        sol = solve_grade_pm1_oddA(I, -1, pGe)
        ax = sol.axes[1]
        logline(@sprintf("  I=%4.1f+ : Ex=%6.3f MeV | <I1^2,I2^2,I3^2>=(%5.1f, %5.1f, %5.1f)",
                         I, sol.energies[1] - E0_m1, ax.I1, ax.I2, ax.I3))
    end
    logline("")

    logline("[Grade  0 | k=2] 66As (64Ge + pi g9/2 x nu g9/2, g_np=$(pGe.g_np_align) MeV):")
    s9 = solve_grade_0_oddodd(9, pGe)
    E0_0 = s9.energies[1]
    for I in (9, 11, 13)
        sol = solve_grade_0_oddodd(I, pGe)
        ax = sol.yrast_axes
        logline(@sprintf("  I=%2d+   : Ex=%6.3f MeV | <I1^2,I2^2,I3^2>=(%5.1f, %5.1f, %5.1f)",
                         I, sol.energies[1] - E0_0, ax.I1, ax.I2, ax.I3))
    end
    logline("")

    logline("[Grade +1 | k=3] 67As/67Se (64Ge + t/3He Hodge-dual hole, -kappa):")
    s92_h = solve_grade_pm1_oddA(4.5, +1, pGe)
    E0_p1 = s92_h.energies[1]
    for I in (4.5, 5.5, 6.5, 7.5)
        sol = solve_grade_pm1_oddA(I, +1, pGe)
        ax = sol.axes[1]
        logline(@sprintf("  I=%4.1f+ : Ex=%6.3f MeV | <I1^2,I2^2,I3^2>=(%5.1f, %5.1f, %5.1f)",
                         I, sol.energies[1] - E0_p1, ax.I1, ax.I2, ax.I3))
    end
    logline("")

    logline("[Grade +2 | k=4] 68Se (64Ge + alpha cluster parity doublet, gamma_alpha=$(pGe.gamma_alpha) deg):")
    for st in solve_grade_p2_alpha_doublet(6, pGe)
        logline(@sprintf("  I=%d%s : Ex=%.3f MeV", st.I, st.parity, st.E))
    end
    logline("")

    # --- Transfer Observables: Δq = +1 (d,p)/(³He,d) & Δq = +2 (³He,p)/(t,p) ---
    tl = verify_transfer_laws(pGe)
    s0_0 = solve_grade_0_oddodd(0, pGe)
    s_p1_0_p1 = gradeP1_0_to_p1(s9, 1, s92_h, 1).S_factor
    s_p1_p1_p2_0 = gradeP1_p1_to_p2(s92_h, 1, 0).S_factor
    s_p1_p1_p2_2 = gradeP1_p1_to_p2(s92_h, 1, 2).S_factor
    s_p2_0_p2_ge = gradeP2_0_to_p2(s0_0, 1, 0; J_pair = 0).S_2n
    s_p2_0_p2_as = gradeP2_0_to_p2(s9, 1, 0; J_pair = 9).S_2n

    logline("[Transfer Observables | TripotentFrame Off-Diagonal Blocks]:")
    logline(@sprintf("  Macfarlane-French Sum Rules: S1a=%.15f, S1b=%.15f, S2(T=0)=%.15f, S2(T=1)=%.15f",
                     tl.sum_1n_a, tl.sum_1n_b, tl.sum_2n_T0, tl.sum_2n_T1))
    logline(@sprintf("  gradeP1 * gradeP1 = gradeP2 Closure Err: %.2e", tl.closure_err))
    logline(@sprintf("  gradeP1 (-2 -> -1, 64Ge(0+)->65Ge(9/2+))  [(d,p)]    : S=%.4f", tl.S_dp))
    logline(@sprintf("  gradeP1 (-1 ->  0, 65Ge(9/2+)->66As(9+))  [(3He,d)]  : S=%.4f", tl.S_3Hed))
    logline(@sprintf("  gradeP1 ( 0 -> +1, 66As(9+)->67Se(9/2+))  [Hodge]    : S=%.4f", s_p1_0_p1))
    logline(@sprintf("  gradeP1 (+1 -> +2, 67Se(9/2+)->68Se(0+,2+)): S(0+)=%.4f, S(2+)=%.4f", s_p1_p1_p2_0, s_p1_p1_p2_2))
    logline(@sprintf("  gradeP2 (-2 ->  0 -> +2, 64Ge->66Ge(0+)->68Se(0+)) [(t,p)]   : S_in=%.4f, S_out=%.4f",
                     tl.S_tp, s_p2_0_p2_ge))
    logline(@sprintf("  gradeP2 (-2 ->  0 -> +2, 64Ge->66As(9+)->68Se(0+)) [(3He,p)] : S_in=%.4f, S_out=%.4f",
                     tl.S_3Hep, s_p2_0_p2_as))

    # --- Feshbach P0 Doorway Self-Energy from gradeP1/gradeM1 ---
    s92_m1 = solve_grade_pm1_oddA(4.5, -1, pGe)
    fb_lo = feshbach_p0_doorway_self_energy(s92_m1, s9, 0.50)
    fb_hi = feshbach_p0_doorway_self_energy(s92_m1, s9, 4.00)
    @assert fb_lo.Gamma_down >= 0.0 && fb_hi.Gamma_down >= 0.0
    @assert fb_lo.sum_err < 1e-12 && fb_hi.sum_err < 1e-12
    logline("[Feshbach P0 Doorway Self-Energy | H_PQ (E - H_QQ + i*eta)^(-1) H_QP]:")
    logline(@sprintf("  E=0.50 MeV: DeltaE_pol=%+.5f MeV, Gamma_down=%.5f MeV, sum_err=%.2e",
                     fb_lo.DeltaE_pol, fb_lo.Gamma_down, fb_lo.sum_err))
    logline(@sprintf("  E=4.00 MeV: DeltaE_pol=%+.5f MeV, Gamma_down=%.5f MeV, sum_err=%.2e",
                     fb_hi.DeltaE_pol, fb_hi.Gamma_down, fb_hi.sum_err))

    elapsed = time() - t0
    logline(@sprintf("Runtime: %.2f s", elapsed))
    logline("ALL_FIVE_GRADED_BOHR_MOTTELSON_CHECKS_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    FiveGradedBohrMottelson.run_patch_simulation()
end
