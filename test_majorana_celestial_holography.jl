# SPDX-License-Identifier: Apache-2.0
#=
test_majorana_celestial_holography.jl

Independent black-box Julia acceptance & regression test suite for Milestone M4:
  1. Archetype A — Vieta / Majorana P(z), k = 2J - d parity, Inf stars, & inv_stereo
  2. Archetype B — d log P(z), C^x projective invariance, Wirtinger dbar = 0,
                   2*pi*i contour winding periods, Res_inf = -n_fin, & Z2 monodromy
  3. Archetype C — Two-sheet DeWitt-Peirce split (P_+ + P_- = 1), Bloch-Peirce QGT,
                   Nambu-Dirac 0^+/0^- pairing, TripotentFrame P0 = 0, & Krein sheet swap
=#

using Test
using LinearAlgebra
using Random

if !@isdefined(MajoranaQGTDiagnostics)
    include(joinpath(@__DIR__, "MajoranaQGTDiagnostics.jl"))
end
if !@isdefined(MajoranaCelestialHolography)
    include(joinpath(@__DIR__, "MajoranaCelestialHolography.jl"))
end

using .MajoranaQGTDiagnostics
using .MajoranaCelestialHolography

const MCH = MajoranaCelestialHolography
const MQD = MajoranaQGTDiagnostics

# Helper: verify two vectors represent the same projective ray up to a nonzero scalar
function projective_ray_distance(u::AbstractVector{<:Number}, v::AbstractVector{<:Number})::Float64
    nu, nv = norm(u), norm(v)
    (nu == 0.0 || nv == 0.0) && return Inf
    un = ComplexF64.(u) ./ nu
    vn = ComplexF64.(v) ./ nv
    ov = dot(un, vn)
    phase = abs(ov) > 0.0 ? (ov / abs(ov)) : (1.0 + 0.0im)
    return norm(vn .- phase .* un)
end

# Helper: build random generic ket deterministically
function random_dicke_ket(rng::AbstractRNG, J::Real)::Vector{ComplexF64}
    twoJ = Int(round(2 * Float64(J)))
    v = randn(rng, ComplexF64, twoJ + 1)
    return v ./ norm(v)
end

# Helper: independent 8th-order central finite difference of projector P_+(z) for QGT cross-check
function numerical_bloch_projector_derivs(z::ComplexF64; h::Float64=5e-3)
    inv840h = 1.0 / (840.0 * h)
    P(w) = MCH.bloch_peirce_projectors(w).P_plus
    dPx = (
        672.0 .* (P(z + h) .- P(z - h)) .-
        168.0 .* (P(z + 2h) .- P(z - 2h)) .+
         32.0 .* (P(z + 3h) .- P(z - 3h)) .-
          3.0 .* (P(z + 4h) .- P(z - 4h))
    ) .* inv840h
    ih = 1.0im * h
    dPy = (
        672.0 .* (P(z + ih) .- P(z - ih)) .-
        168.0 .* (P(z + 2ih) .- P(z - 2ih)) .+
         32.0 .* (P(z + 3ih) .- P(z - 3ih)) .-
          3.0 .* (P(z + 4ih) .- P(z - 4ih))
    ) .* inv840h
    return (P(z), dPx, dPy)
end

@testset "M4: Majorana Celestial Holography Black-Box Acceptance Suite" begin
    rng = MersenneTwister(20261219)
    probe_points = ComplexF64[0.43 - 0.27im, -1.15 + 0.62im, 0.18 + 1.35im, -0.71 - 0.89im]

    # ==========================================================================
    # Archetype A — Vieta / Majorana P(z), k = 2J - d Parity, Inf Stars, inv_stereo
    # ==========================================================================
    @testset "Archetype A: Vieta / Majorana P(z), k = 2J - d Parity, & inv_stereo" begin
        @testset "k = 2J - d polynomial parity across spins J ∈ {1/2, 1, 3/2, 2, 5/2} & shapes" begin
            test_cases = Tuple{String, Float64, Vector{ComplexF64}}[]

            # Spins J in {1/2, 1, 3/2, 2, 5/2}: coherent, axial/cat, random generic, leading-zero Inf-star states
            for J in (0.5, 1.0, 1.5, 2.0, 2.5)
                twoJ = Int(round(2 * J))
                alpha = 0.35 + 0.55im * (J - 1.0)
                push!(test_cases, ("coherent J=$J", J, MQD.spin_coherent_ket(J, alpha)))

                # Cat state (|J, -J> + e^{i*0.7}|J, +J>)/sqrt(2)
                cat = zeros(ComplexF64, twoJ + 1)
                cat[1] = 1.0 / sqrt(2.0)
                cat[end] = exp(0.7im) / sqrt(2.0)
                push!(test_cases, ("cat J=$J", J, cat))

                # Leading zero -> Inf star(s)
                inf_ket = random_dicke_ket(rng, J)
                inf_ket[end] = 0.0
                if twoJ >= 2
                    inf_ket[end - 1] = 0.0
                end
                inf_ket ./= norm(inf_ket)
                push!(test_cases, ("leading-zero Inf J=$J", J, inf_ket))

                # Generic random ket
                push!(test_cases, ("random J=$J", J, random_dicke_ket(rng, J)))
            end

            # Special nuclear/Platonic constellations
            # Equatorial square (J = 2)
            push!(test_cases, ("equatorial square J=2", 2.0, ComplexF64[1.0, 0.0, 0.0, 0.0, 1.0] ./ sqrt(2.0)))
            # Tetrahedral (J = 2)
            push!(test_cases, ("tetrahedral J=2", 2.0, ComplexF64[-1.0, 0.0, sqrt(2.0), 0.0, 1.0] ./ 2.0))
            # Axial K = 0 (J = 2)
            push!(test_cases, ("axial K=0 J=2", 2.0, ComplexF64[0.0, 0.0, 1.0, 0.0, 0.0]))
            # Octahedral (J = 3)
            push!(test_cases, ("octahedral J=3", 3.0, ComplexF64[0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0] ./ sqrt(2.0)))

            for (label, J, cK) in test_cases
                psi = MCH.dicke_to_lean_ket(cK)
                @test MCH.lean_ket_to_dicke(psi) == cK
                for z in probe_points
                    p_qgt = MQD.majorana_poly_eval(J, cK, z)
                    p_lean = MCH.majorana_poly_lean(psi, z)
                    @test abs(p_qgt - p_lean) < 1e-12
                end
            end
        end

        @testset "spin_coherent_unnorm vs spin_coherent_ket and (z - alpha)^n" begin
            alphas = ComplexF64[0.0, 0.65 - 0.4im, -1.2 + 0.85im, 2.1 - 0.3im]
            for J in (0.5, 1.0, 1.5, 2.0, 2.5)
                n = Int(round(2 * J))
                for alpha in alphas
                    psi_unnorm = MCH.spin_coherent_unnorm(n, alpha)
                    cK_unnorm = MCH.lean_ket_to_dicke(psi_unnorm)
                    cK_norm = MQD.spin_coherent_ket(J, alpha)
                    @test projective_ray_distance(cK_unnorm, cK_norm) < 1e-12
                    for z in probe_points
                        @test abs(MCH.majorana_poly_lean(psi_unnorm, z) - (z - alpha)^n) < 1e-12
                    end
                end
            end
        end

        @testset "Vieta reconstruction (vieta_ket / vieta_dicke_ket) & Inf-star filtering" begin
            root_sets = [
                (0.5, ComplexF64[0.4 - 0.8im]),
                (1.0, ComplexF64[0.3 + 0.5im, -0.9 + 0.2im]),
                (1.5, ComplexF64[0.2 + 0.1im, -0.6 - 0.4im, 1.1 + 0.7im]),
                (2.0, ComplexF64[0.5 + 0.2im, -0.5 + 0.3im, 0.8 - 0.7im, -1.2 - 0.1im]),
                (2.5, ComplexF64[0.1 + 0.9im, -0.4 - 0.3im, 0.7 + 0.2im, -0.8 + 0.6im, 1.3 - 0.5im]),
            ]
            for (J, roots) in root_sets
                psi_v = MCH.vieta_ket(roots)
                cK_v = MCH.vieta_dicke_ket(J, roots)
                cK_stars = MQD.stars_to_ket(J, roots)
                @test projective_ray_distance(cK_v, cK_stars) < 1e-12
                @test projective_ray_distance(MCH.lean_ket_to_dicke(psi_v), cK_v) < 1e-12
                for z in probe_points
                    p_lean = MCH.majorana_poly_lean(psi_v, z)
                    p_star = MCH.majorana_star_poly_eval(roots, z)
                    @test abs(p_lean - p_star) < 1e-12
                    # Normalized Dicke ket reproduces polynomial up to nonzero scalar
                    p_norm = MQD.majorana_poly_eval(J, cK_v, z)
                    ratio = p_norm / p_star
                    @test abs(ratio) > 1e-12
                    @test abs(p_norm - ratio * p_star) < 1e-12
                end
            end

            # States with n_inf > 0 (leading zero coefficients -> South Pole Inf stars)
            inf_cases = [
                (1.5, ComplexF64[0.4 + 0.2im, ComplexF64(Inf, 0.0), ComplexF64(Inf, 0.0)], 1, 2),
                (2.0, ComplexF64[0.0 + 0.0im, 0.0 + 0.0im, ComplexF64(Inf, 0.0), ComplexF64(Inf, 0.0)], 2, 2),
                (2.5, ComplexF64[0.3 - 0.4im, -0.7 + 0.5im, 1.1 + 0.1im, ComplexF64(Inf, 0.0), ComplexF64(Inf, 0.0)], 3, 2),
                (2.0, fill(ComplexF64(Inf, 0.0), 4), 0, 4),
            ]
            for (J, roots, exp_fin, exp_inf) in inf_cases
                twoJ = Int(round(2 * J))
                fres = MCH.filter_infinite_stars(J, roots)
                @test fres.n_fin == exp_fin
                @test fres.n_inf == exp_inf
                @test fres.n_fin + fres.n_inf == twoJ

                cK_inf = MCH.vieta_dicke_ket(J, roots)
                ms = MQD.majorana_stars(J, cK_inf)
                @test ms.n_south == exp_inf
                @test count(isinf, ms.roots) == exp_inf
                @test count(!isinf, ms.roots) == exp_fin

                # Verify effective polynomial degree matches n_fin and matches star polynomial up to scalar
                coeffs = MCH.majorana_poly_coeffs(J, cK_inf)
                eff = MCH.effective_poly_coeffs(coeffs)
                @test length(eff) - 1 == exp_fin
                if exp_fin > 0
                    z0 = 0.77 - 0.31im
                    scale = MQD.majorana_poly_eval(J, cK_inf, z0) / MCH.majorana_star_poly_eval(roots, z0)
                    for z in probe_points
                        @test abs(MQD.majorana_poly_eval(J, cK_inf, z) - scale * MCH.majorana_star_poly_eval(roots, z)) < 1e-12
                    end
                else
                    # All-Inf state |J, -J> -> constant Majorana polynomial
                    vals = [MQD.majorana_poly_eval(J, cK_inf, z) for z in probe_points]
                    @test maximum(abs.(vals .- vals[1])) < 1e-12
                end
            end
        end

        @testset "inv_stereo vs stereo_to_bloch round-trip" begin
            test_z = ComplexF64[0.0, 1.0, -1.0im, 0.65 - 0.4im, -2.3 + 1.1im, ComplexF64(Inf, 0.0)]
            for z in test_z
                n = MQD.stereo_to_bloch(z)
                @test abs(n[1]^2 + n[2]^2 + n[3]^2 - 1.0) < 1e-12
                z_back = MCH.inv_stereo(n[1], n[2], n[3])
                if isinf(z)
                    @test isinf(z_back)
                    @test hypot(n[1], n[2], n[3] + 1.0) < 1e-12
                else
                    @test abs(z_back - z) < 1e-12
                end
            end
        end
    end

    # ==========================================================================
    # Archetype B — d log P(z), C^x Invariance, Wirtinger, Winding, Res_inf, Monodromy
    # ==========================================================================
    @testset "Archetype B: d log P(z), C^x Invariance, Wirtinger, Winding, Res_inf, & Monodromy" begin
        @testset "Coefficient-based d log P(z) vs sum 1/(z - z_m) & coalesced formula" begin
            # Simple distinct roots (J = 2, plus J = 5/2 with 1 Inf star)
            r_distinct = ComplexF64[0.3 + 0.4im, -0.8 + 0.2im, 1.2 - 0.5im, -0.1 - 1.1im]
            cK_distinct = MCH.vieta_dicke_ket(2.0, r_distinct)
            for z in probe_points
                w_coeff = MCH.log_deriv_majorana(2.0, cK_distinct, z)
                w_lean = MCH.log_deriv_majorana_lean(MCH.dicke_to_lean_ket(cK_distinct), z)
                w_stars = MCH.log_deriv_stars(r_distinct, z)
                @test abs(w_coeff - w_stars) < 1e-12
                @test abs(w_lean - w_stars) < 1e-12
            end

            # Coalesced spin-coherent state: exact n / (z - alpha) vs eigvals splitting
            # Evaluate away from the 5-fold root alpha (|z - alpha| >= 0.9) to avoid
            # monomial-basis cancellation ((|z|+|alpha|)/|z-alpha|)^5 * eps_mach
            alpha = 0.65 - 0.4im
            J_coh = 2.5
            n_coh = 5
            cK_coh = MQD.spin_coherent_ket(J_coh, alpha)
            coh_probes = ComplexF64[-0.85 - 0.45im, 1.4 + 0.8im, -0.7 + 1.2im, 0.2 - 1.5im]
            for z in coh_probes
                w_coeff = MCH.log_deriv_majorana(J_coh, cK_coh, z)
                w_exact = n_coh / (z - alpha)
                @test abs(w_coeff - w_exact) < 1e-12
            end
            # Demonstrate companion-matrix eigvals O(eps^(1/m)) splitting at coalesced non-polar cluster
            ms_coh = MQD.majorana_stars(J_coh, cK_coh)
            max_root_split = maximum(abs(r - alpha) for r in ms_coh.roots)
            @test max_root_split > 1e-4
        end

        @testset "Projective C^x invariance of d log P(z)" begin
            cK_tet = ComplexF64[-1.0, 0.0, sqrt(2.0), 0.0, 1.0] ./ 2.0
            psi_tet = MCH.dicke_to_lean_ket(cK_tet)
            lambdas = ComplexF64[3.7 * exp(1.23im), -0.05im, 42.0, -1.0 - 2.5im]
            for lam in lambdas
                for z in probe_points
                    @test abs(MCH.log_deriv_majorana(2.0, lam .* cK_tet, z) -
                              MCH.log_deriv_majorana(2.0, cK_tet, z)) < 1e-12
                    @test abs(MCH.log_deriv_majorana_lean(lam .* psi_tet, z) -
                              MCH.log_deriv_majorana_lean(psi_tet, z)) < 1e-12
                end
            end
        end

        @testset "Wirtinger dbar(omega_P) = 0 vs non-holomorphic control" begin
            cK_rand = random_dicke_ket(rng, 2.5)
            omega_fn(z) = MCH.log_deriv_majorana(2.5, cK_rand, z)
            # Pick evaluation points safely away from stars
            ms_rand = MQD.majorana_stars(2.5, cK_rand)
            safe_pts = filter(z -> minimum(abs(z - r) for r in ms_rand.roots if !isinf(r)) > 0.25,
                              ComplexF64[2.5 + 1.0im, -2.0 + 1.5im, 0.0 - 2.5im])
            @test !isempty(safe_pts)
            for z in safe_pts
                w = MCH.wirtinger_derivatives(omega_fn, z)
                @test w.dbar_norm < 1e-12
                @test abs(MCH.wirtinger_dbar(omega_fn, z)) < 1e-12
            end

            # Non-holomorphic control: f(z) = conj(z) + 2*z^2 has df/dzbar = 1, df/dz = 4*z
            nonholo(z) = conj(ComplexF64(z)) + 2.0 * ComplexF64(z)^2
            for z in probe_points
                w_ctrl = MCH.wirtinger_derivatives(nonholo, z)
                @test abs(w_ctrl.dbar - 1.0) < 1e-12
                @test abs(w_ctrl.dz - 4.0 * z) < 1e-12
            end
        end

        @testset "Contour winding periods, Res_inf = -n_fin, & CP1 residue sum = 0" begin
            # 1. Simple stars + empty disc (tetrahedral state J=2)
            cK_tet = ComplexF64[-1.0, 0.0, sqrt(2.0), 0.0, 1.0] ./ 2.0
            ms_tet = MQD.majorana_stars(2.0, cK_tet)
            cl_tet = MCH.cluster_roots(ms_tet.roots; cluster_tol=1e-2)
            @test length(cl_tet.clusters) == 4
            for cl in cl_tet.clusters
                nu = MCH.contour_winding_period(2.0, cK_tet, cl.center, cl.radius)
                @test abs(nu - 1.0) < 1e-12
            end
            # All-enclosing disc
            @test abs(MCH.contour_winding_period(2.0, cK_tet, 0.0, 4.0) - 4.0) < 1e-12
            # Empty disc
            @test abs(MCH.contour_winding_period(2.0, cK_tet, 5.0 + 5.0im, 0.5)) < 1e-12

            # 2. Coalesced spin-coherent star cluster (multiplicity 2J, even at J = 5/2 where eigvals split)
            alpha = 0.65 - 0.4im
            for J in (0.5, 1.0, 1.5, 2.0, 2.5)
                twoJ = Int(round(2 * J))
                cK_coh = MQD.spin_coherent_ket(J, alpha)
                # Tight circle around alpha (radius 0.25) avoids companion splitting completely
                nu_coh = MCH.contour_winding_period(J, cK_coh, alpha, 0.25)
                @test abs(nu_coh - twoJ) < 1e-12
                res_inf_coh = MCH.residue_at_infinity(J, cK_coh)
                @test abs(res_inf_coh - (-twoJ)) < 1e-12
            end

            # 3. Multi-root cluster + Inf star: multiplicity-3 at z1, multiplicity-2 at z2, 1 at Inf (J = 3)
            z1_c, z2_c = 0.7 + 0.35im, -0.85 - 0.25im
            roots_multi = ComplexF64[z1_c, z1_c, z1_c, z2_c, z2_c, ComplexF64(Inf, 0.0)]
            cK_multi = MCH.vieta_dicke_ket(3.0, roots_multi)
            cp1_multi = MCH.cp1_residue_sum(3.0, cK_multi; cluster_tol=5e-2)
            @test cp1_multi.n_fin == 5
            @test cp1_multi.n_inf == 1
            @test sort(round.(Int, real.(cp1_multi.finite_residues))) == [2, 3]
            for m in eachindex(cp1_multi.clusters)
                @test abs(cp1_multi.finite_residues[m] - cp1_multi.clusters[m].multiplicity) < 1e-12
            end
            @test abs(cp1_multi.residue_inf - (-5.0)) < 1e-12
            @test abs(cp1_multi.total_sum) < 1e-12

            # 4. Axial K=0 (n_fin = 2, n_inf = 2) and Octahedral (n_fin = 5, n_inf = 1)
            cK_ax = ComplexF64[0.0, 0.0, 1.0, 0.0, 0.0]
            cp1_ax = MCH.cp1_residue_sum(2.0, cK_ax; cluster_tol=1e-2)
            @test cp1_ax.n_fin == 2 && cp1_ax.n_inf == 2
            @test abs(cp1_ax.residue_inf - (-2.0)) < 1e-12
            @test abs(cp1_ax.total_sum) < 1e-12

            cK_oct = ComplexF64[0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0] ./ sqrt(2.0)
            cp1_oct = MCH.cp1_residue_sum(3.0, cK_oct; cluster_tol=1e-2)
            @test cp1_oct.n_fin == 5 && cp1_oct.n_inf == 1
            @test abs(cp1_oct.residue_inf - (-5.0)) < 1e-12
            @test abs(cp1_oct.total_sum) < 1e-12

            # 5. All-Inf state |2, -2> (n_fin = 0, n_inf = 4) -> Res_inf = 0
            cK_all_inf = ComplexF64[1.0, 0.0, 0.0, 0.0, 0.0]
            cp1_all_inf = MCH.cp1_residue_sum(2.0, cK_all_inf)
            @test cp1_all_inf.n_fin == 0 && cp1_all_inf.n_inf == 4
            @test abs(cp1_all_inf.residue_inf) < 1e-12
            @test abs(cp1_all_inf.total_sum) < 1e-12

            # 6. Regression (Challenger Bug 1): Coalesced spin-coherent cp1_residue_sum at J = 4.0, 4.5, 5.0
            #    plus distinct close pairs (Delta_z = 1e-5, 1e-3)
            for J_hi in (4.0, 4.5, 5.0)
                twoJ_hi = Int(round(2 * J_hi))
                cK_hi = MQD.spin_coherent_ket(J_hi, alpha)
                cp1_hi = MCH.cp1_residue_sum(J_hi, cK_hi)
                @test cp1_hi.n_fin == twoJ_hi
                @test cp1_hi.n_inf == 0
                @test length(cp1_hi.clusters) == 1
                @test abs(cp1_hi.finite_residues[1] - twoJ_hi) < 1e-12
                @test abs(cp1_hi.residue_inf - (-twoJ_hi)) < 1e-12
                @test abs(cp1_hi.total_sum) < 1e-12
            end
            for dz in (1e-5, 1e-3)
                r_close = ComplexF64[0.2 + 0.3im, (0.2 + dz) + 0.3im, -0.7 - 0.4im, 0.8 - 0.6im]
                cK_close = MCH.vieta_dicke_ket(2.0, r_close)
                cp1_close = MCH.cp1_residue_sum(2.0, cK_close)
                @test cp1_close.n_fin == 4 && cp1_close.n_inf == 0
                @test length(cp1_close.clusters) == 3
                @test sort(round.(Int, real.(cp1_close.finite_residues))) == [1, 1, 2]
                @test abs(cp1_close.residue_inf - (-4.0)) < 1e-12
                @test abs(cp1_close.total_sum) < 1e-12
            end

            # 7. Regression (Challenger Bug 2): Large-modulus finite stars [1e4, 1e4+1, -1e4, -1e4-1]
            #    must not be deflated as Inf stars, while genuine Inf-star states still pass
            roots_big = ComplexF64[1e4, 1e4 + 1.0, -1e4, -1e4 - 1.0]
            cK_big = MCH.vieta_dicke_ket(2.0, roots_big)
            coeffs_big = MCH.majorana_poly_coeffs(2.0, cK_big)
            @test length(MCH.effective_poly_coeffs(coeffs_big)) - 1 == 4
            @test abs(MCH.residue_at_infinity(2.0, cK_big) - (-4.0)) < 1e-12
            cp1_big = MCH.cp1_residue_sum(2.0, cK_big)
            @test cp1_big.n_fin == 4 && cp1_big.n_inf == 0
            @test abs(cp1_big.residue_inf - (-4.0)) < 1e-12
            @test abs(cp1_big.total_sum) < 1e-12

            for (J_inf, n_fin_m, n_inf_m) in ((3.0, 2, 4), (5.0, 3, 7))
                r_fin_m = ComplexF64[0.35 * k + 0.2im * (-1)^k for k in 1:n_fin_m]
                r_full_m = vcat(r_fin_m, fill(ComplexF64(Inf, 0.0), n_inf_m))
                cK_inf_m = MCH.vieta_dicke_ket(J_inf, r_full_m)
                cp1_inf_m = MCH.cp1_residue_sum(J_inf, cK_inf_m)
                @test cp1_inf_m.n_fin == n_fin_m && cp1_inf_m.n_inf == n_inf_m
                @test abs(cp1_inf_m.residue_inf - (-n_fin_m)) < 1e-12
                @test abs(cp1_inf_m.total_sum) < 1e-12
            end
        end

        @testset "Continuous log P phase-unwrap monodromy & Z2 sheet sign (-1)^nu" begin
            # Test odd and even multiplicities nu ∈ {0, 1, 2, 3, 4, 5}
            z0 = 0.4 - 0.3im
            # Empty loop (nu = 0) around 2.0 + 2.0im for state with star at z0
            cK_1 = MQD.spin_coherent_ket(0.5, z0)
            m0 = MCH.unwrap_log_monodromy(0.5, cK_1, 2.0 + 2.0im, 0.3)
            @test m0.integer_winding == 0
            @test abs(m0.delta_W) < 1e-12
            @test m0.z2_sign == 1
            @test abs(m0.z2_complex - 1.0) < 1e-12
            @test m0.max_exp_residual < 1e-12

            for nu in 1:5
                J = 0.5 * nu
                cK = MQD.spin_coherent_ket(J, z0)
                mono = MCH.unwrap_log_monodromy(J, cK, z0, 0.45)
                expected_sign = isodd(nu) ? -1 : 1
                @test mono.integer_winding == nu
                @test abs(mono.delta_W - 2.0im * pi * nu) < 1e-12
                @test mono.max_exp_residual < 1e-12
                @test mono.z2_sign == expected_sign
                @test MCH.two_sheet_monodromy_sign(nu) == expected_sign
                @test MCH.two_sheet_monodromy_sign(mono.winding) == expected_sign
                @test abs(mono.z2_complex - ComplexF64(expected_sign, 0.0)) < 1e-12
            end

            # Regression (Challenger Bug 3): Near-contour multi-star cluster (mult = 4)
            # z_c = 0.995 inside C(0, 1) -> winding 4; z_c = 1.001 outside C(0, 1) -> winding 0
            cK_near_in = MCH.vieta_dicke_ket(2.0, fill(0.995 + 0.0im, 4))
            m_near_in = MCH.unwrap_log_monodromy(2.0, cK_near_in, 0.0, 1.0)
            @test m_near_in.integer_winding == 4
            @test abs(m_near_in.delta_W - 2.0im * pi * 4) < 1e-12
            @test m_near_in.z2_sign == 1
            @test m_near_in.max_exp_residual < 1e-12

            cK_near_out = MCH.vieta_dicke_ket(2.0, fill(1.001 + 0.0im, 4))
            m_near_out = MCH.unwrap_log_monodromy(2.0, cK_near_out, 0.0, 1.0)
            @test m_near_out.integer_winding == 0
            @test abs(m_near_out.delta_W) < 1e-12
            @test m_near_out.z2_sign == 1
            @test m_near_out.max_exp_residual < 1e-12
        end
    end

    # ==========================================================================
    # Archetype C — Two-Sheet DeWitt-Peirce Split, QGT, Nambu-Dirac, & Krein
    # ==========================================================================
    @testset "Archetype C: DeWitt-Peirce Split, Bloch-Peirce QGT, Nambu-Dirac, & Krein" begin
        @testset "Bloch-Peirce projectors P_±(z), homogeneous CP1, Pauli grading, & non-commutativity" begin
            I2 = ComplexF64[1.0 0.0; 0.0 1.0]
            test_z = ComplexF64[0.0, 1.0, -0.5 + 0.8im, 1.7 - 0.9im, ComplexF64(Inf, 0.0)]
            for z in test_z
                bp = MCH.bloch_peirce_projectors(z)
                n_vec = MQD.stereo_to_bloch(z)
                @test norm(bp.P_plus * bp.P_plus - bp.P_plus) < 1e-12
                @test norm(bp.P_minus * bp.P_minus - bp.P_minus) < 1e-12
                @test norm(bp.P_plus * bp.P_minus) < 1e-12
                @test norm(bp.P_minus * bp.P_plus) < 1e-12
                @test norm(bp.P_plus + bp.P_minus - I2) < 1e-12
                @test norm(bp.P_plus - adjoint(bp.P_plus)) < 1e-12
                @test norm(bp.P_minus - adjoint(bp.P_minus)) < 1e-12
                @test norm(bp.G - MCH.pauli_bloch_operator(n_vec)) < 1e-12
            end

            # Homogeneous [z1 : z2] invariance under C^x and parity with affine chart
            hom_pairs = [
                (0.0, 1.0, 0.0 + 0.0im),
                (1.0, 0.0, ComplexF64(Inf, 0.0)),
                (0.65 - 0.4im, 1.0, 0.65 - 0.4im),
                (1.3 - 0.8im, -0.4 + 0.9im, (1.3 - 0.8im) / (-0.4 + 0.9im)),
            ]
            lam = -2.3 * exp(0.81im)
            for (z1, z2, z_aff) in hom_pairs
                bh = MCH.bloch_peirce_projectors_homogeneous(z1, z2)
                bh_scaled = MCH.bloch_peirce_projectors_homogeneous(lam * z1, lam * z2)
                ba = MCH.bloch_peirce_projectors(z_aff)
                @test norm(bh.P_plus - bh_scaled.P_plus) < 1e-12
                @test norm(bh.P_minus - bh_scaled.P_minus) < 1e-12
                @test norm(bh.P_plus - ba.P_plus) < 1e-12
                @test norm(bh.P_minus - ba.P_minus) < 1e-12
            end

            # Regression (Challenger Boundary Note 4): Extreme-scale homogeneous coordinates 1e+-200
            for (z1, z2, _) in hom_pairs
                bh_base = MCH.bloch_peirce_projectors_homogeneous(z1, z2)
                for lam_ext in (1e200 + 0.0im, -1e200im, 1e-200 + 0.0im, 1e-200 * exp(0.5im))
                    bh_ext = MCH.bloch_peirce_projectors_homogeneous(lam_ext * z1, lam_ext * z2)
                    @test all(isfinite, bh_ext.P_plus) && all(isfinite, bh_ext.P_minus)
                    @test norm(bh_ext.P_plus - bh_base.P_plus) < 1e-12
                    @test norm(bh_ext.P_minus - bh_base.P_minus) < 1e-12
                    @test norm(bh_ext.G - bh_base.G) < 1e-12
                end
            end

            # SU(2) Mobius covariance: U * P_±(z) * U' == P_±(mobius_su2(a, b, z))
            su2_params = [
                (0.6 + 0.0im, 0.8im),
                (0.5 + 0.3im, -0.4 + 0.7im),
            ]
            for (a_raw, b_raw) in su2_params
                nrm_ab = hypot(a_raw, b_raw)
                a_u, b_u = a_raw / nrm_ab, b_raw / nrm_ab
                U = ComplexF64[conj(a_u) -conj(b_u); b_u a_u]
                @test norm(U * adjoint(U) - I2) < 1e-12
                @test abs(det(U) - 1.0) < 1e-12
                z_pole = conj(a_u) / conj(b_u)
                for z in (0.0 + 0.0im, 1.0 + 1.0im, -0.35 + 0.8im, ComplexF64(Inf, 0.0), z_pole)
                    bp_z = MCH.bloch_peirce_projectors(z)
                    bp_w = MCH.bloch_peirce_projectors(MQD.mobius_su2(a_u, b_u, z))
                    @test norm(U * bp_z.P_plus * adjoint(U) - bp_w.P_plus) < 1e-12
                    @test norm(U * bp_z.P_minus * adjoint(U) - bp_w.P_minus) < 1e-12
                    @test norm(U * bp_z.G * adjoint(U) - bp_w.G) < 1e-12
                end
            end

            # Non-commutativity of Matrix{2,2,ComplexF64} space (T16 witness)
            P1 = MCH.bloch_peirce_projectors(0.5 + 0.2im).P_plus
            P2 = MCH.bloch_peirce_projectors(-0.7 + 0.4im).P_plus
            @test norm(P1 * P2 - P2 * P1) > 1e-2
            pm = MCH.pauli_matrices()
            @test norm(pm.sx * pm.sy - pm.sy * pm.sx - 2.0im * pm.sz) < 1e-12

            # TripotentFrame degenerate P0 = 0 limit reproduces ChiralPeirceSystem
            X_test = ComplexF64[1.1 - 0.4im  0.3 + 0.9im; -0.6 + 0.2im  -0.8 + 0.5im]
            tf = MCH.tripotent_frame(P1, I2 - P1)
            cp = MCH.chiral_peirce_decompose(P1, I2 - P1, X_test)
            @test tf.is_chiral_limit
            @test norm(tf.P0) < 1e-12
            @test norm(tf.J * tf.J - I2) < 1e-12
            @test norm(tf.gradeP1(X_test)) < 1e-12
            @test norm(tf.gradeM1(X_test)) < 1e-12
            @test norm(tf.grade0(X_test) - cp.body) < 1e-12
            @test norm((tf.gradeP2(X_test) + tf.gradeM2(X_test)) - cp.soul) < 1e-12
            @test norm(cp.body + cp.soul - X_test) < 1e-12
            @test norm(cp.soul_LR * cp.soul_LR) < 1e-12
            @test norm(cp.soul_RL * cp.soul_RL) < 1e-12
        end

        @testset "Bloch-Peirce QGT & projector_qgt_pair vs analytical Fubini-Study metric" begin
            qgt_pts = ComplexF64[0.0, 0.35 - 0.25im, -0.9 + 0.6im, 1.4 + 0.8im]
            for z in qgt_pts
                d = 1.0 + abs2(z)
                g_exact = 1.0 / (d * d)
                omega_exact = -2.0 / (d * d)

                # Analytical derivatives via bloch_peirce_qgt
                res = MCH.bloch_peirce_qgt(z)
                @test abs(res.qgt.g11 - g_exact) < 1e-12
                @test abs(res.qgt.g22 - g_exact) < 1e-12
                @test abs(res.qgt.g12) < 1e-12
                @test abs(res.qgt.omega - omega_exact) < 1e-12
                @test abs(res.qgt.excess) < 1e-12

                # Direct call to MQD.projector_qgt_pair with independent 8th-order finite-difference dP
                P0_num, dPx_num, dPy_num = numerical_bloch_projector_derivs(z)
                qgt_num = MQD.projector_qgt_pair(P0_num, dPx_num, dPy_num)
                @test abs(qgt_num.g11 - g_exact) < 1e-12
                @test abs(qgt_num.g22 - g_exact) < 1e-12
                @test abs(qgt_num.g12) < 1e-12
                @test abs(qgt_num.omega - omega_exact) < 1e-12
                @test abs(qgt_num.excess) < 1e-12
            end
        end

        @testset "Nambu-Dirac (++, -+, +-, --) 0^+ / 0^- pairing selection & RHB trace" begin
            nd = MCH.nambu_dirac_peirce_system()
            I4 = Matrix{ComplexF64}(I, 4, 4)
            I2 = Matrix{ComplexF64}(I, 2, 2)

            # Completeness & orthogonality of 4-block projectors
            @test norm(nd.PL_dirac + nd.PR_dirac - I4) < 1e-12
            @test norm(nd.PL_nambu + nd.PR_nambu - I4) < 1e-12
            @test norm(nd.PL_dirac * nd.PR_dirac) < 1e-12
            @test norm(nd.PL_nambu * nd.PR_nambu) < 1e-12
            blocks = (nd.pPP, nd.pMP, nd.pPM, nd.pMM)
            @test norm(sum(blocks) - I4) < 1e-12
            for i in 1:4, j in 1:4
                expected = (i == j) ? blocks[i] : zeros(ComplexF64, 4, 4)
                @test norm(blocks[i] * blocks[j] - expected) < 1e-12
            end

            # body + soul == X for arbitrary 4x4 matrix
            X4 = randn(rng, ComplexF64, 4, 4)
            dec_dirac = MCH.chiral_peirce_decompose(nd.PL_dirac, nd.PR_dirac, X4)
            dec_nambu = MCH.chiral_peirce_decompose(nd.PL_nambu, nd.PR_nambu, X4)
            @test norm(dec_dirac.body + dec_dirac.soul - X4) < 1e-12
            @test norm(dec_nambu.body + dec_nambu.soul - X4) < 1e-12

            # 0^+ even-parity pairing lies purely in body (norm(soul) < 1e-12)
            H_even = MCH.rhb_block4(0.0, 0.0, 0.0, 0.0, 0.0, 0.55 + 0.15im, 0.0, 0.0, -0.35 + 0.2im)
            dec_even4 = MCH.chiral_peirce_decompose(nd.PL_dirac, nd.PR_dirac, H_even)
            @test norm(dec_even4.soul) < 1e-12
            @test norm(dec_even4.body - H_even) < 1e-12

            D_even2 = MCH.pairing_block(0.55 + 0.15im, 0.0, 0.0, -0.35 + 0.2im)
            dec_even2 = MCH.chiral_peirce_decompose(nd.PL_dirac2, nd.PR_dirac2, D_even2)
            @test norm(dec_even2.soul) < 1e-12
            @test norm(dec_even2.body - D_even2) < 1e-12

            # 0^- parity-breaking pairing lies purely in soul (norm(body) < 1e-12)
            H_odd = MCH.rhb_block4(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4 - 0.25im, -0.2 + 0.3im, 0.0)
            dec_odd4 = MCH.chiral_peirce_decompose(nd.PL_dirac, nd.PR_dirac, H_odd)
            @test norm(dec_odd4.body) < 1e-12
            @test norm(dec_odd4.soul - H_odd) < 1e-12

            D_odd2 = MCH.pairing_block(0.0, 0.4 - 0.25im, -0.2 + 0.3im, 0.0)
            dec_odd2 = MCH.chiral_peirce_decompose(nd.PL_dirac2, nd.PR_dirac2, D_odd2)
            @test norm(dec_odd2.body) < 1e-12
            @test norm(dec_odd2.soul - D_odd2) < 1e-12

            # Full RHB operator trace vanishes identically
            H_full = MCH.rhb_block4(1.1, -0.45, 0.32, 0.18, 0.09, 0.4 + 0.1im, 0.2 - 0.1im, -0.15, -0.35)
            @test abs(tr(H_full)) < 1e-12
            @test norm(nd.PL_dirac2 + nd.PR_dirac2 - I2) < 1e-12
        end

        @testset "Krein doubled-real representation & sheet swap" begin
            # Scalar eta in {+1, -1}
            for eta in (1.0, -1.0)
                kr = MCH.krein_operators(eta)
                I2 = Matrix{Float64}(I, 2, 2)
                @test norm(kr.J_doubled * kr.J_doubled + I2) < 1e-12
                @test norm(kr.K_parakahler * kr.K_parakahler - I2) < 1e-12
                @test norm(kr.P_plus + kr.P_minus - I2) < 1e-12
                @test norm(kr.K_parakahler * kr.P_plus * kr.K_parakahler - kr.P_minus) < 1e-12
                @test norm(kr.K_parakahler * kr.P_minus * kr.K_parakahler - kr.P_plus) < 1e-12
                dr = MCH.doubled_real(1.3, -0.7)
                @test norm(kr.J_doubled * dr - dr * kr.J_doubled) < 1e-12
            end

            # Matrix involution eta (Dirac beta4) -> 8x8 Krein operators & Majorana packing homomorphism
            beta4_real = Diagonal(Float64[1.0, -1.0, 1.0, -1.0]) |> Matrix
            kr4 = MCH.krein_operators(beta4_real)
            I8 = Matrix{Float64}(I, 8, 8)
            @test norm(kr4.J_doubled * kr4.J_doubled + I8) < 1e-12
            @test norm(kr4.K_parakahler * kr4.K_parakahler - I8) < 1e-12
            @test norm(kr4.K_parakahler * kr4.P_plus * kr4.K_parakahler - kr4.P_minus) < 1e-12
            @test norm(kr4.K_parakahler * kr4.P_minus * kr4.K_parakahler - kr4.P_plus) < 1e-12

            A = randn(rng, ComplexF64, 4, 4)
            B = randn(rng, ComplexF64, 4, 4)
            @test norm(MCH.krein_majorana_pack(A * B) - MCH.krein_majorana_pack(A) * MCH.krein_majorana_pack(B)) < 1e-12
            @test norm(MCH.krein_majorana_unpack(MCH.krein_majorana_pack(A)) - A) < 1e-12
        end

        @testset "MajoranaCelestialHolography.run_celestial_holography_diagnostics" begin
            res = MCH.run_celestial_holography_diagnostics(verbose=false)
            @test res.err_vieta < 1e-12
            @test res.err_coh_dlog < 1e-12
            @test res.err_proj < 1e-12
            @test res.dbar_norm < 1e-12
            @test res.err_cluster_periods < 1e-12
            @test res.err_res_inf < 1e-12
            @test res.err_cp1_sum < 1e-12
            @test res.err_peirce < 1e-12
            @test res.err_qgt < 1e-12
            @test res.err_rhb < 1e-12
            @test res.err_tripotent < 1e-12
            @test res.err_krein < 1e-12
        end
    end
end
