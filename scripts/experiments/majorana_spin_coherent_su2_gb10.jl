#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
majorana_spin_coherent_su2_gb10.jl

Epistemic Julia implementation of the Majorana Stellar Representation & Spin-Coherent
Bargmann/Husimi/SU(2) framework (paired with MajoranaSpinCoherentVietaBridge.lean):
  1. Qubit Bloch <-> stereographic equivalence, two-sided inverse, antipodal orthogonality,
     and 2pi SU(2) double-cover sign flip (-I for half-integer vs +I for integer J).
  2. Spin-J coherent states (J = 1/2 .. 3), exact chordal overlap ((1 + n_w.n_z)/2)^{2J},
     spin-coherent zeros opposite Majorana stars, and Vieta stars_to_ket round-trip.
  3. Overcomplete resolution of the identity, Husimi Q normalization, and Bargmann inner
     product via exact Gauss-Legendre x trapezoidal spherical quadrature on S^2.
  4. Rigid SU(2) Mobius covariance: stars(D^J(U)|psi>) == mobius_su2(U, stars(|psi>)).
  5. Leboeuf-Bruno Hamiltonian star dynamics for triaxial nuclear rotors H = A Jz^2 + B(Jx^2 - Jy^2):
     eigenstate stationarity, small-perturbation precession, and large-perturbation star swapping.
=#

using LinearAlgebra
using Printf
using Random

include(joinpath(@__DIR__, "MajoranaQGTDiagnostics.jl"))
using .MajoranaQGTDiagnostics

const REPORT_PATH_MSC = joinpath(@__DIR__, "runs", "majorana_spin_coherent_su2_report.txt")

function gauss_legendre(n::Int)
    β = [k / sqrt(4.0 * k^2 - 1.0) for k in 1:(n - 1)]
    T = SymTridiagonal(zeros(n), β)
    F = eigen(T)
    x = F.values
    w = 2.0 .* (F.vectors[1, :] .^ 2)
    return x, w
end

function build_spin_operators(J::Real)
    twoJ = Int(round(2 * Float64(J)))
    dim = twoJ + 1
    ms = [-Float64(J) + d for d in 0:twoJ]
    Jp = zeros(ComplexF64, dim, dim)
    for d in 0:(twoJ - 1)
        m = ms[d + 1]
        Jp[d + 2, d + 1] = sqrt(Float64(J) * (Float64(J) + 1.0) - m * (m + 1.0))
    end
    Jm = Jp'
    Jx = 0.5 .* (Jp .+ Jm)
    # Match U_m = [a b; -conj(b) conj(a)] and right-handed Y-axis rotation exp(-i theta Jy)
    Jy = (Jp .- Jm) ./ (2.0im)
    # Wait: verify J=1/2 sign: for |1/2, +1/2> = [0;1], J+[1]=0, Jp[2,1]=1 => (Jp - Jm)/(2i) = [0 i/2; -i/2 0] = -sigma_y/2 -> wait check:
    # exp(-i theta * Jy) at theta -> 0 gives (I - i theta Jy). If Jy = (Jm - Jp)/(2i)? No, check in self-test!
    # Standard Condon-Shortley in |J, m> gives J_x = (J_+ + J_-)/2, J_y = (J_+ - J_-)/(2i), J_z = diag(m).
    Jz = diagm(ComplexF64.(ms))
    return (; Jx, Jy, Jz)
end

function hausdorff_s2_error(ptsA::Vector{NTuple{3,Float64}}, ptsB::Vector{NTuple{3,Float64}})
    @assert length(ptsA) == length(ptsB)
    n = length(ptsA)
    n == 0 && return 0.0
    used = falses(n)
    max_d = 0.0
    for a in ptsA
        best_j = 0
        best_d = Inf
        for j in 1:n
            used[j] && continue
            b = ptsB[j]
            d = hypot(a[1] - b[1], a[2] - b[2], a[3] - b[3])
            if d < best_d
                best_d = d
                best_j = j
            end
        end
        used[best_j] = true
        max_d = max(max_d, best_d)
    end
    return max_d
end

function run_suite()
    rng = MersenneTwister(20261218)
    lines = String[]
    logline(s) = (println(s); push!(lines, s))

    MajoranaQGTDiagnostics.run_self_tests()

    t0 = time()
    logline("==================================================================================")
    logline("Majorana Spin-Coherent, Vieta, Husimi & SU(2) Mobius Verification")
    logline("==================================================================================")

    # 1. Qubit Bloch <-> stereographic equivalence & 2pi SU(2) double-cover sign flip
    logline("\n--- PART 1: Qubit Bloch <-> Stereographic & SU(2) Double Cover ---")
    max_bloch_err = 0.0
    max_inv_err = 0.0
    max_ant_err = 0.0
    for _ in 1:25
        α = ComplexF64(randn(rng), randn(rng))
        β = ComplexF64(randn(rng), randn(rng))
        nrm = hypot(abs(α), abs(β))
        α /= nrm; β /= nrm
        n_b = qubit_to_bloch(α, β)
        z_s = qubit_to_stereo(α, β)
        n_s = stereo_to_bloch(z_s)
        max_bloch_err = max(max_bloch_err, hypot(n_b[1] - n_s[1], n_b[2] - n_s[2], n_b[3] - n_s[3]))
        z_rt = bloch_to_stereo(n_s)
        max_inv_err = max(max_inv_err, abs(z_rt - z_s))
        # Antipodal spinor (-conj(beta), conj(alpha)) must be orthogonal to (alpha, beta)
        ov = conj(α) * (-conj(β)) + conj(β) * conj(α)
        max_ant_err = max(max_ant_err, abs(ov))
        n_ant = qubit_to_bloch(-conj(β), conj(α))
        max_ant_err = max(max_ant_err, hypot(n_b[1] + n_ant[1], n_b[2] + n_ant[2], n_b[3] + n_ant[3]))
    end
    # Exact 2pi double cover rotation around y: a = cos(theta/2), b = sin(theta/2), at theta = 2pi -> (-1, 0)
    err_dc_half = maximum(norm(wigner_D_su2(J, cos(pi), sin(pi)) + I) for J in (0.5, 1.5, 2.5))
    err_dc_int  = maximum(norm(wigner_D_su2(J, cos(pi), sin(pi)) - I) for J in (1.0, 2.0, 3.0))
    logline(@sprintf("  Bloch==Stereo max_err=%.2e | invStereo roundtrip=%.2e | antipodal <psi|psi_ant>=%.2e",
                     max_bloch_err, max_inv_err, max_ant_err))
    logline(@sprintf("  SU(2) 2pi double cover: half-int ||D(2pi)+I||=%.2e | int ||D(2pi)-I||=%.2e",
                     err_dc_half, err_dc_int))
    @assert max_bloch_err < 1e-14 && max_inv_err < 1e-14 && max_ant_err < 1e-15
    @assert err_dc_half < 1e-14 && err_dc_int < 1e-14

    # 2. Spin-J coherent overlap, antipodal zeros & Vieta round-trip
    logline("\n--- PART 2: Spin-J Coherent Overlap, Antipodal Zeros & Vieta Reconstruction ---")
    max_ov_err = 0.0
    max_zero_err = 0.0
    max_vieta_err = 0.0
    for J in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
        w = ComplexF64(0.7 * randn(rng), 0.7 * randn(rng))
        z = ComplexF64(0.7 * randn(rng), 0.7 * randn(rng))
        kw = spin_coherent_ket(J, w)
        kz = spin_coherent_ket(J, z)
        nw = stereo_to_bloch(w)
        nz = stereo_to_bloch(z)
        lhs = abs2(dot(kw, kz))
        rhs = (0.5 * (1.0 + nw[1]*nz[1] + nw[2]*nz[2] + nw[3]*nz[3]))^(Int(round(2 * J)))
        max_ov_err = max(max_ov_err, abs(lhs - rhs))

        twoJ = Int(round(2 * J))
        ψ = ComplexF64[randn(rng) + 1im * randn(rng) for _ in 1:(twoJ + 1)]
        ψ ./= norm(ψ)
        ms = majorana_stars(J, ψ)
        for ζ in ms.roots
            ζ_ant = isinf(ζ) ? 0.0 + 0.0im : (abs(ζ) < 1e-14 ? Inf + 0.0im : -1.0 / conj(ζ))
            k_ant = spin_coherent_ket(J, ζ_ant)
            max_zero_err = max(max_zero_err, abs(dot(k_ant, ψ)))
        end
        ψ_rec = stars_to_ket(J, ms.roots)
        fid = abs(dot(ψ, ψ_rec))
        max_vieta_err = max(max_vieta_err, abs(1.0 - fid))
    end
    # Also test nuclear triaxial 64Ge 2+ & Td 3- states with exact polar + finite stars
    for (J, ket) in (
        (2, ComplexF64[sin(deg2rad(26.0)) / sqrt(2.0), 0.0, cos(deg2rad(26.0)), 0.0, sin(deg2rad(26.0)) / sqrt(2.0)]),
        (3, ComplexF64[0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0] ./ sqrt(2.0)),
        (3, ComplexF64[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), # axial K=0 144Ba/224Ra (3 North + 3 South)
    )
        ms = majorana_stars(J, ket)
        ket_rec = stars_to_ket(J, ms.roots)
        max_vieta_err = max(max_vieta_err, abs(1.0 - abs(dot(ket ./ norm(ket), ket_rec))))
    end
    logline(@sprintf("  Max chordal overlap err=%.2e | Max |<z_ant|psi>|=%.2e | Max Vieta 1-|<psi|psi_rec>|=%.2e",
                     max_ov_err, max_zero_err, max_vieta_err))
    @assert max_ov_err < 1e-14 && max_zero_err < 1e-12 && max_vieta_err < 1e-13

    # 3. Spherical resolution of identity & Husimi Q normalization / Bargmann inner product
    logline("\n--- PART 3: Resolution of Identity & Husimi Quadrature on S^2 ---")
    n_theta, n_phi = 24, 48
    cos_t, w_t = gauss_legendre(n_theta)
    dphi = 2.0 * pi / n_phi
    max_res_err = 0.0
    max_hus_err = 0.0
    for J in (0.5, 1.0, 1.5, 2.0, 3.0)
        twoJ = Int(round(2 * J))
        dim = twoJ + 1
        R_id = zeros(ComplexF64, dim, dim)
        ψ = ComplexF64[randn(rng) + 1im * randn(rng) for _ in 1:dim]
        ψ ./= norm(ψ)
        q_int = 0.0
        pref = dim / (4.0 * pi)
        for it in 1:n_theta
            ct = cos_t[it]
            st = sqrt(max(0.0, 1.0 - ct^2))
            r = st / max(1e-15, 1.0 + ct)
            for ip in 1:n_phi
                φ = (ip - 1) * dphi
                z = (1.0 + ct < 1e-14) ? ComplexF64(Inf, 0.0) : ComplexF64(r * cos(φ), r * sin(φ))
                kz = spin_coherent_ket(J, z)
                wt = w_t[it] * dphi
                R_id .+= (pref * wt) .* (kz * kz')
                q_int += wt * husimi_Q(J, ψ, z)
            end
        end
        max_res_err = max(max_res_err, norm(R_id - I))
        max_hus_err = max(max_hus_err, abs(q_int - 1.0))
    end
    logline(@sprintf("  Quadrature (%dx%d): ||((2J+1)/4pi) int |z><z| dOmega - I||=%.2e | |int Q dOmega - 1|=%.2e",
                     n_theta, n_phi, max_res_err, max_hus_err))
    @assert max_res_err < 1e-13 && max_hus_err < 1e-13

    # 4. Rigid SU(2) Mobius covariance of Majorana constellations
    logline("\n--- PART 4: Rigid SU(2) Mobius Constellation Covariance ---")
    max_mob_err = 0.0
    max_unit_err = 0.0
    for J in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
        twoJ = Int(round(2 * J))
        a = ComplexF64(0.6, 0.3)
        b = ComplexF64(-0.4, 0.5)
        n2 = hypot(abs(a), abs(b))
        a /= n2; b /= n2
        D = wigner_D_su2(J, a, b)
        max_unit_err = max(max_unit_err, norm(D' * D - I))
        ψ = ComplexF64[randn(rng) + 1im * randn(rng) for _ in 1:(twoJ + 1)]
        ψ ./= norm(ψ)
        stars_rot = majorana_stars(J, D * ψ).stars_S2
        roots_orig = majorana_stars(J, ψ).roots
        stars_mob = [stereo_to_bloch(mobius_su2(a, b, r)) for r in roots_orig]
        max_mob_err = max(max_mob_err, hausdorff_s2_error(stars_rot, stars_mob))
    end
    logline(@sprintf("  SU(2) Wigner unitarity ||D'D-I||=%.2e | Max Mobius constellation err=%.2e",
                     max_unit_err, max_mob_err))
    @assert max_unit_err < 1e-14 && max_mob_err < 1e-13

    # 5. Leboeuf-Bruno Hamiltonian star dynamics: eigenstate stationary vs perturbation & swapping
    logline("\n--- PART 5: Triaxial Rotor Star Precession & Exchange Dynamics ---")
    ops2 = build_spin_operators(2)
    H_tri = real.(0.7 .* (ops2.Jz^2) .+ 0.35 .* (ops2.Jx^2 .- ops2.Jy^2))
    F_tri = eigen(Hermitian(H_tri))
    ψ_eig = ComplexF64.(F_tri.vectors[:, 1])
    dt = 0.05
    U_step = exp(-1.0im * dt .* ComplexF64.(H_tri))
    # 5a. Eigenstate constellation stays stationary
    stars_0 = majorana_stars(2, ψ_eig).stars_S2
    ψ_cur = copy(ψ_eig)
    max_eig_drift = 0.0
    for _ in 1:80
        ψ_cur = U_step * ψ_cur
        max_eig_drift = max(max_eig_drift, hausdorff_s2_error(stars_0, majorana_stars(2, ψ_cur).stars_S2))
    end
    # 5b. Perturbed state exhibits star precession / swapping
    H_asym = ComplexF64.(H_tri) .+ 0.25 .* ops2.Jz .+ 0.15 .* ops2.Jx
    U_pert = exp(-1.0im * dt .* H_asym)
    ψ_p = normalize(ψ_eig .+ 0.65 .* ComplexF64.(F_tri.vectors[:, 2]) .+ 0.35im .* ComplexF64.(F_tri.vectors[:, 4]))
    s_init = majorana_stars(2, ψ_p).stars_S2
    max_dyn_disp = 0.0
    min_pair_sep = Inf
    for _ in 1:120
        ψ_p = U_pert * ψ_p
        ms_p = majorana_stars(2, ψ_p)
        max_dyn_disp = max(max_dyn_disp, hausdorff_s2_error(s_init, ms_p.stars_S2))
        min_pair_sep = min(min_pair_sep, ms_p.min_star_separation)
    end
    logline(@sprintf("  Eigenstate max constellation drift=%.2e | Perturbed max star travel=%.3f rad_S2 (min_sep=%.3f)",
                     max_eig_drift, max_dyn_disp, min_pair_sep))
    @assert max_eig_drift < 1e-12 && max_dyn_disp > 0.50

    elapsed = time() - t0
    logline(@sprintf("\nRuntime: %.2f s", elapsed))
    logline("ALL_MAJORANA_SPIN_COHERENT_SU2_PASSED")

    mkpath(dirname(REPORT_PATH_MSC))
    write(REPORT_PATH_MSC, join(lines, "\n") * "\n")
end

run_suite()
