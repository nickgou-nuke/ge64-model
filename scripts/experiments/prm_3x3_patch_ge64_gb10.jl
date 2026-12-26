#!/usr/bin/env julia
#=
Millisecond-Speed Triaxial Bohr-Mottelson Particle-Rotor Model (PRM)
for the 64Ge (Z=32, N=32) 3x3 Patch:
  - k = 0: Bare triaxial core 64Ge (0+_1, 2+_1, 2+_2, 3+_1, 4+_1)
  - k = 1: Odd-A 65Ge / 65As (core + 0g9/2, decoupled 9/2+, 13/2+, 17/2+, 21/2+)
  - k = 2: Odd-odd 66As (core + pi g9/2 x nu g9/2, watching I1_sq [int] -> I2_sq [short] axis flip!)
Seeded by converged 64Ge core triaxiality (gamma = 27.6 deg from 3D AMP+GCM)
and checked against MajoranaQGTDiagnostics.jl.
=#

using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "MajoranaQGTDiagnostics.jl"))

const PRM_REPORT_PATH = joinpath(@__DIR__, "runs", "prm_3x3_patch_ge64_report.txt")

"""Real-representation spin matrices: Jx, Jz real sym; Jy = im * Jy_im (Jy_im real skew)."""
function spin_ops_real(j::Real)
    N = Int(round(2j)) + 1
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

function solve_triaxial_prm_1p(I_tot::Real, j::Real;
                               J0_inv::Float64=0.22,
                               gamma_deg::Float64=27.6,
                               kappa_def::Float64=0.12)
    γ = deg2rad(gamma_deg)
    A = [J0_inv / max(sin(γ - 2π * k / 3)^2, 1e-6) for k in 1:3]
    Iop = spin_ops_real(I_tot)
    Jop = spin_ops_real(j)

    keep = Int[]
    for iK in 1:Iop.N, iO in 1:Jop.N
        if iseven(Int(round(Iop.ms[iK] - Jop.ms[iO])))
            push!(keep, (iK - 1) * Jop.N + iO)
        end
    end

    II = Matrix{Float64}(I, Iop.N, Iop.N)
    IJ = Matrix{Float64}(I, Jop.N, Jop.N)
    R1sq = kron(Iop.Jx^2, IJ) + kron(II, Jop.Jx^2) - 2.0 .* kron(Iop.Jx, Jop.Jx)
    R2sq = kron(-Iop.Jy_im^2, IJ) + kron(II, -Jop.Jy_im^2) - 2.0 .* kron(Iop.Jy_im, Jop.Jy_im)
    R3sq = kron(Iop.Jz^2, IJ) + kron(II, Jop.Jz^2) - 2.0 .* kron(Iop.Jz, Jop.Jz)

    j2 = j * (j + 1)
    h_def = kappa_def .* (
        cos(γ) .* (3.0 .* Jop.Jz^2 - j2 .* IJ) +
        (0.5 * sqrt(3.0) * sin(γ)) .* (Jop.Jp^2 + (Jop.Jp')^2)
    )
    H_full = A[1] .* R1sq + A[2] .* R2sq + A[3] .* R3sq + kron(II, h_def)

    sgn_R1 = isodd(Int(round(I_tot - j))) ? -1.0 : 1.0
    R1_sub = sgn_R1 .* kron(Iop.Pflip, Jop.Pflip)[keep, keep]
    H_sub  = Symmetric(0.5 .* (H_full[keep, keep] + H_full[keep, keep]'))
    F_R1 = eigen(Symmetric(R1_sub))
    U_phys = F_R1.vectors[:, findall(λ -> λ > 0.5, F_R1.values)]
    E_res = eigen(Symmetric(U_phys' * H_sub * U_phys))

    ψ = U_phys * E_res.vectors[:, 1]
    I1_yr = dot(ψ, kron(Iop.Jx^2, IJ)[keep, keep] * ψ)
    I2_yr = dot(ψ, kron(-Iop.Jy_im^2, IJ)[keep, keep] * ψ)
    I3_yr = dot(ψ, kron(Iop.Jz^2, IJ)[keep, keep] * ψ)
    return (; energies=E_res.values, vecs_keep=U_phys * E_res.vectors, keep, Iop,
              yrast_axes=(I1_sq=I1_yr, I2_sq=I2_yr, I3_sq=I3_yr))
end

"""
2-particle triaxial PRM (66As: pi g9/2 x nu g9/2, j1 = j2 = 9/2) with exact D2 phase
R1(pi) = (-1)^(I - j1 - j2) (Pflip_I x Pflip_j1 x Pflip_j2) = +1.
"""
function solve_triaxial_prm_2p(I_tot::Real, j1::Real, j2::Real;
                               J0_inv::Float64=0.22,
                               gamma_deg::Float64=27.6,
                               kappa1::Float64=0.12,
                               kappa2::Float64=0.12,
                               v_pn::Float64=-0.35)
    γ = deg2rad(gamma_deg)
    A = [J0_inv / max(sin(γ - 2π * k / 3)^2, 1e-6) for k in 1:3]
    Iop = spin_ops_real(I_tot)
    J1 = spin_ops_real(j1)
    J2 = spin_ops_real(j2)

    I1 = Matrix{Float64}(I, J1.N, J1.N)
    I2 = Matrix{Float64}(I, J2.N, J2.N)
    II = Matrix{Float64}(I, Iop.N, Iop.N)

    # Combined 2-particle valence operators J = j1 + j2
    Jx = kron(J1.Jx, I2) + kron(I1, J2.Jx)
    Jy_im = kron(J1.Jy_im, I2) + kron(I1, J2.Jy_im)
    Jz = kron(J1.Jz, I2) + kron(I1, J2.Jz)
    IJ = Matrix{Float64}(I, J1.N * J2.N, J1.N * J2.N)
    Pflip_J = kron(J1.Pflip, J2.Pflip)

    ms_J = [J1.ms[i1] + J2.ms[i2] for i1 in 1:J1.N for i2 in 1:J2.N]
    keep = Int[]
    for iK in 1:Iop.N, iO in eachindex(ms_J)
        if iseven(Int(round(Iop.ms[iK] - ms_J[iO])))
            push!(keep, (iK - 1) * length(ms_J) + iO)
        end
    end

    R1sq = kron(Iop.Jx^2, IJ) + kron(II, Jx^2) - 2.0 .* kron(Iop.Jx, Jx)
    R2sq = kron(-Iop.Jy_im^2, IJ) + kron(II, -Jy_im^2) - 2.0 .* kron(Iop.Jy_im, Jy_im)
    R3sq = kron(Iop.Jz^2, IJ) + kron(II, Jz^2) - 2.0 .* kron(Iop.Jz, Jz)

    h1 = kappa1 .* (cos(γ) .* (3.0 .* J1.Jz^2 - j1 * (j1 + 1) .* I1) +
                    (0.5 * sqrt(3.0) * sin(γ)) .* (J1.Jp^2 + (J1.Jp')^2))
    h2 = kappa2 .* (cos(γ) .* (3.0 .* J2.Jz^2 - j2 * (j2 + 1) .* I2) +
                    (0.5 * sqrt(3.0) * sin(γ)) .* (J2.Jp^2 + (J2.Jp')^2))
    # Attractive T=0 pn alignment j1 . j2 = J1x J2x + J1y_im J2y_im + J1z J2z (real!)
    JdotJ = kron(J1.Jx, J2.Jx) - kron(J1.Jy_im, J2.Jy_im) + kron(J1.Jz, J2.Jz)
    h_val = kron(h1, I2) + kron(I1, h2) + v_pn .* JdotJ

    H_full = A[1] .* R1sq + A[2] .* R2sq + A[3] .* R3sq + kron(II, h_val)
    sgn_R1 = isodd(Int(round(I_tot - j1 - j2))) ? -1.0 : 1.0
    R1_sub = sgn_R1 .* kron(Iop.Pflip, Pflip_J)[keep, keep]
    H_sub  = Symmetric(0.5 .* (H_full[keep, keep] + H_full[keep, keep]'))
    F_R1 = eigen(Symmetric(R1_sub))
    U_phys = F_R1.vectors[:, findall(λ -> λ > 0.5, F_R1.values)]
    E_res = eigen(Symmetric(U_phys' * H_sub * U_phys))

    ψ = U_phys * E_res.vectors[:, 1]
    I1_yr = dot(ψ, kron(Iop.Jx^2, IJ)[keep, keep] * ψ)
    I2_yr = dot(ψ, kron(-Iop.Jy_im^2, IJ)[keep, keep] * ψ)
    I3_yr = dot(ψ, kron(Iop.Jz^2, IJ)[keep, keep] * ψ)
    return (; energies=E_res.values, yrast_axes=(I1_sq=I1_yr, I2_sq=I2_yr, I3_sq=I3_yr))
end

function run_prm_patch()
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))
    t0 = time()

    gam = 27.6  # Seeded from converged 64Ge 3D AMP+GCM core
    logline("==========================================================================================")
    logline(@sprintf("Millisecond Triaxial PRM for 64Ge Patch (gamma=%.1f deg, J0_inv=0.22 MeV)", gam))
    logline("Axis convention: Axis 1 = Intermediate, Axis 2 = Short, Axis 3 = Long")
    logline("==========================================================================================")

    # k = 0: Bare Davydov-Filippov core 64Ge
    e0 = solve_triaxial_prm_1p(0, 0; gamma_deg=gam).energies[1]
    s2 = solve_triaxial_prm_1p(2, 0; gamma_deg=gam)
    s3 = solve_triaxial_prm_1p(3, 0; gamma_deg=gam)
    s4 = solve_triaxial_prm_1p(4, 0; gamma_deg=gam)
    @assert length(s2.energies) == 2 && length(s3.energies) == 1
    logline(@sprintf("\n[k=0 Core 64Ge]: E(2+_1)=%.3f, E(2+_2)=%.3f, E(3+_1)=%.3f, E(4+_1)=%.3f MeV | E(2_2)/E(2_1)=%.3f",
                     s2.energies[1] - e0, s2.energies[2] - e0, s3.energies[1] - e0, s4.energies[1] - e0,
                     (s2.energies[2] - e0) / (s2.energies[1] - e0)))

    # Majorana J=2 stars for 2+_1 and 2+_2 core states
    for (idx, lbl) in ((1, "2+_1"), (2, "2+_2"))
        ck = zeros(ComplexF64, 5)
        ck[s2.keep] .= ComplexF64.(s2.vecs_keep[:, idx])
        ck ./= norm(ck)
        maj = MajoranaQGTDiagnostics.majorana_stars(2.0, ck)
        mult = MajoranaQGTDiagnostics.constellation_multipoles(maj.stars_S2)
        logline(@sprintf("  Core %s Majorana: T2=%.4f, T4=%.4f, min_sep=%.4f", lbl, mult.T2, mult.T4, maj.min_star_separation))
    end

    # k = 1: Odd-A 65Ge / 65As (core + 0g9/2)
    logline("\n[k=1 Odd-A 65Ge / 65As (core + 0g9/2)]:")
    r_half = solve_triaxial_prm_1p(0.5, 0.5; gamma_deg=gam)
    @assert abs(r_half.energies[1]) < 1e-12 "Exact R=0 singlet check failed at I=j=1/2!"
    e_92 = solve_triaxial_prm_1p(4.5, 4.5; gamma_deg=gam).energies[1]
    for (I_val, lbl) in ((4.5, "9/2+"), (6.5, "13/2+"), (8.5, "17/2+"), (10.5, "21/2+"))
        res = solve_triaxial_prm_1p(I_val, 4.5; gamma_deg=gam)
        logline(@sprintf("  %-5s: Ex=%6.3f MeV | <I1^2(int)>=%6.2f, <I2^2(short)>=%6.2f, <I3^2(long)>=%6.2f",
                         lbl, res.energies[1] - e_92, res.yrast_axes.I1_sq, res.yrast_axes.I2_sq, res.yrast_axes.I3_sq))
    end

    # k = 2: Odd-odd 66As (core + pi g9/2 x nu g9/2) -- watching I1_sq (int) -> I2_sq (short) axis flip!
    logline("\n[k=2 Odd-Odd 66As (pi g9/2 x nu g9/2, I = 1+ .. 13+)]:")
    e_ref2 = solve_triaxial_prm_2p(1, 4.5, 4.5; gamma_deg=gam).energies[1]
    i1_low = 0.0; i2_low = 0.0; i1_hi = 0.0; i2_hi = 0.0
    for I_val in (1, 3, 5, 7, 9, 11, 13)
        res = solve_triaxial_prm_2p(I_val, 4.5, 4.5; gamma_deg=gam)
        ax = res.yrast_axes
        dom = ax.I2_sq > ax.I1_sq ? "SHORT (I2)" : "INTERMEDIATE (I1)"
        logline(@sprintf("  I=%2d+: Ex=%6.3f MeV | <I1^2(int)>=%6.2f, <I2^2(short)>=%6.2f, <I3^2(long)>=%6.2f -> %s",
                         I_val, res.energies[1] - e_ref2, ax.I1_sq, ax.I2_sq, ax.I3_sq, dom))
        if I_val == 1; i1_low = ax.I1_sq; i2_low = ax.I2_sq; end
        if I_val == 11; i1_hi = ax.I1_sq; i2_hi = ax.I2_sq; end
    end
    @assert i2_hi > i1_hi "Expected short-axis (I2) alignment at high spin I=11+ in 66As!"

    logline(@sprintf("\nElapsed = %.3fs", time() - t0))
    logline("ALL_PRM_3X3_PATCH_CHECKS_PASSED")
    mkpath(dirname(PRM_REPORT_PATH))
    write(PRM_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", PRM_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_prm_patch()
end
