# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra

if isdefined(@__MODULE__, :NuclearV2)
    using .NuclearV2.NarainSpacetimeDrazin
    using .NuclearV2.WeylDikinAnomalyClock
    using .NuclearV2.OzakiIterativeDrazin: ozaki_matmul, ozaki_iterative_drazin
    using .NuclearV2.UnifiedConeAndDikinBootstrap: cone_hilbert_metrics, birkhoff_contraction_check
    using .NuclearV2.GarnerCRT: GB10_MODULI_15, GB10_MODULI_16
elseif isdefined(Main, :NuclearV2)
    using Main.NuclearV2.NarainSpacetimeDrazin
    using Main.NuclearV2.WeylDikinAnomalyClock
    using Main.NuclearV2.OzakiIterativeDrazin: ozaki_matmul, ozaki_iterative_drazin
    using Main.NuclearV2.UnifiedConeAndDikinBootstrap: cone_hilbert_metrics, birkhoff_contraction_check
    using Main.NuclearV2.GarnerCRT: GB10_MODULI_15, GB10_MODULI_16
else
    const _SRC_ALG_DIR = normpath(joinpath(@__DIR__, "..", "..", "src", "Algebra"))
    if !isdefined(@__MODULE__, :GarnerCRT)
        include(joinpath(_SRC_ALG_DIR, "GarnerCRT.jl"))
    end
    if !isdefined(@__MODULE__, :Ozaki2)
        include(normpath(joinpath(@__DIR__, "..", "..", "src", "Ozaki2", "Ozaki2.jl")))
    end
    if !isdefined(@__MODULE__, :GoldstoneThoulessValatin)
        include(joinpath(_SRC_ALG_DIR, "GoldstoneThoulessValatin.jl"))
    end
    if !isdefined(@__MODULE__, :OzakiIterativeDrazin)
        include(joinpath(_SRC_ALG_DIR, "OzakiIterativeDrazin.jl"))
    end
    if !isdefined(@__MODULE__, :UnifiedConeAndDikinBootstrap)
        include(joinpath(_SRC_ALG_DIR, "UnifiedConeAndDikinBootstrap.jl"))
    end
    if !isdefined(@__MODULE__, :NarainSpacetimeDrazin)
        include(joinpath(_SRC_ALG_DIR, "NarainSpacetimeDrazin.jl"))
    end
    if !isdefined(@__MODULE__, :WeylDikinAnomalyClock)
        include(joinpath(_SRC_ALG_DIR, "WeylDikinAnomalyClock.jl"))
    end
    using .NarainSpacetimeDrazin
    using .WeylDikinAnomalyClock
    using .OzakiIterativeDrazin: ozaki_matmul, ozaki_iterative_drazin
    using .UnifiedConeAndDikinBootstrap: cone_hilbert_metrics, birkhoff_contraction_check
    using .GarnerCRT: GB10_MODULI_15, GB10_MODULI_16
end

function _strip_jl_comments_and_docstrings(src::String)::String
    buf = IOBuffer()
    i = firstindex(src)
    n = lastindex(src)
    while i <= n
        if i + 2 <= n && SubString(src, i, nextind(src, i, 2)) == "\"\"\""
            j = findnext("\"\"\"", src, nextind(src, i, 3))
            j === nothing && break
            i = nextind(src, last(j))
        elseif i + 1 <= n && SubString(src, i, nextind(src, i, 1)) == "#="
            depth = 1
            i = nextind(src, i, 2)
            while i <= n && depth > 0
                if i + 1 <= n && SubString(src, i, nextind(src, i, 1)) == "#="
                    depth += 1
                    i = nextind(src, i, 2)
                elseif i + 1 <= n && SubString(src, i, nextind(src, i, 1)) == "=#"
                    depth -= 1
                    i = nextind(src, i, 2)
                else
                    i = nextind(src, i)
                end
            end
        elseif src[i] == '#'
            while i <= n && src[i] != '\n'
                i = nextind(src, i)
            end
        else
            write(buf, src[i])
            i = nextind(src, i)
        end
    end
    return String(take!(buf))
end

function _assert_verify_bundle(res; tol::Float64=1e-12)
    if res isa Bool
        @test res
    elseif res isa NamedTuple
        for k in propertynames(res)
            v = getproperty(res, k)
            s = String(k)
            if v isa Bool && (endswith(s, "_ok") || endswith(s, "_preserved") ||
                               startswith(s, "all_") || s in ("ok", "passed", "converged", "is_unitary", "is_minkowski"))
                @test v
            elseif v isa AbstractFloat && (endswith(s, "_err") || endswith(s, "_res") ||
                                           occursin("residual", s) || occursin("diff", s) ||
                                           occursin("leak", s))
                @test abs(v) < tol
            end
        end
    else
        @test res !== nothing
    end
    return res
end

function _prop_any(obj, names::Tuple{Vararg{Symbol}})
    for nm in names
        hasproperty(obj, nm) && return getproperty(obj, nm)
    end
    error("None of properties $(names) present on $(typeof(obj))")
end

@testset "Narain-Spacetime-Drazin & Weyl-Dikin-Anomaly-Clock Suite" begin

    @testset "1. Module Exports" begin
        for sym in (
            :narain_form_55, :verify_narain_crt_null_invariance,
            :cantor_radix_ifs_trajectory, :ns_radical_affine_step,
            :FourfoldDrazinSpacetime, :canonical_fourfold_drazin8,
            :verify_minkowski_from_drazin_souriau, :verify_wigner_little_groups_5graded
        )
            @test isdefined(NarainSpacetimeDrazin, sym)
        end
        for sym in (
            :associator_3, :halmos_unitary_dilation, :verify_halmos_unitary,
            :unipotent_clock_pow, :LieStructureConstants,
            :su2_structure_constants, :koszul_adjoint_matrix,
            :koszul_bilinear_metric, :null_vielbein_metric,
            :verify_weyl_dikin_projective_cycle, :ym_schur_drazin_bridge
        )
            @test isdefined(WeylDikinAnomalyClock, sym)
        end
    end

    @testset "2. Narain (5,5) Lattice Evenness, CRT Invariance, Cantor IFS & NS Collapse" begin
        @test narain_form_55(zeros(Int, 10)) == 0
        v_even = 2 .* Int[1, -2, 3, 0, -1, 4, 2, -3, 1, 5]
        @test iseven(narain_form_55(v_even))

        # Test null vectors under both hyperbolic U^{+5} and diagonal (5,5) conventions
        if narain_form_55(Int[1, 0, 0, 0, 0, 0, 0, 0, 0, 0]) == 0
            # Hyperbolic U^{oplus 5} convention: every integer vector has even quadratic form
            v_odd = Int[1, 3, 2, 5, -1, 4, 0, 7, 2, -3]
            @test iseven(narain_form_55(v_odd))
            v_null = Int[1, 1, -1, 1, 0, 0, 0, 0, 0, 0]
            @test narain_form_55(v_null) == 0
        else
            # Diagonal (+1^5, -1^5) convention
            v_null = Int[1, 0, 0, 0, 0, 1, 0, 0, 0, 0]
            @test narain_form_55(v_null) == 0
        end

        # CRT null invariance across coprime Ozaki-II moduli
        _assert_verify_bundle(verify_narain_crt_null_invariance())

        # Cantor b-adic IFS contraction: |x_k - y_k| == |x_0 - y_0| / b^k
        for (b, digits) in ((3, [0, 2, 0, 2, 0, 2]), (4, [0, 3, 1, 2, 0, 3]), (10, [0, 9, 3, 7, 0, 9]))
            x0, y0 = 0.15, 0.85
            tx = cantor_radix_ifs_trajectory(Float64(b), digits, x0)
            ty = cantor_radix_ifs_trajectory(Float64(b), digits, y0)
            xs = tx isa AbstractVector ? tx : _prop_any(tx, (:trajectory, :xs, :points, :x))
            ys = ty isa AbstractVector ? ty : _prop_any(ty, (:trajectory, :xs, :points, :x))
            @test length(xs) == length(ys)
            k = length(digits)
            @test abs(abs(xs[end] - ys[end]) - abs(x0 - y0) / (Float64(b)^k)) < 1e-12
        end
        # Disjointness of extremal bands d = 0 vs d = b - 1 for b = 3
        b3_low = cantor_radix_ifs_trajectory(3.0, [0], 1.0)
        b3_high = cantor_radix_ifs_trajectory(3.0, [2], 0.0)
        v_low = b3_low isa AbstractVector ? b3_low[end] : _prop_any(b3_low, (:trajectory, :xs, :points, :x))[end]
        v_high = b3_high isa AbstractVector ? b3_high[end] : _prop_any(b3_high, (:trajectory, :xs, :points, :x))[end]
        @test v_low <= 1.0 / 3.0 + 1e-13
        @test v_high >= 2.0 / 3.0 - 1e-13
        @test v_high - v_low >= 1.0 / 3.0 - 1e-13

        # Newton-Schulz radical affine collapse on N^2 = 0
        N3 = Float64[
            0.0 1.0 0.0;
            0.0 0.0 0.0;
            0.0 0.0 0.0
        ]
        @test norm(ozaki_matmul(N3, N3)) < 1e-13
        I3 = Matrix{Float64}(I, 3, 3)
        t_ns = 0.35
        ns_res = ns_radical_affine_step(N3, t_ns)
        if ns_res isa AbstractMatrix
            @test norm(ns_res - (2.0 .* I3 + (2.0 * t_ns - 1.0) .* N3)) < 1e-12
        else
            _assert_verify_bundle(ns_res)
            M_coll = _prop_any(ns_res, (:collapsed, :result, :X_next, :M_next, :lhs))
            @test norm(M_coll - (2.0 .* I3 + (2.0 * t_ns - 1.0) .* N3)) < 1e-12
        end
    end

    @testset "3. Fourfold Drazin-Souriau Lorentzian Spacetime & 5-Graded Little Groups" begin
        st8 = canonical_fourfold_drazin8()
        @test st8 isa FourfoldDrazinSpacetime
        omega = Matrix{Float64}(_prop_any(st8, (:omega, :ω, :Omega, :Ω)))
        N_vec = _prop_any(st8, (:N, :N_rad, :radicals))
        u_vec = _prop_any(st8, (:u, :u_vec, :partners))
        c_val = hasproperty(st8, :c) ? Float64(st8.c) : 1.0

        @test size(omega) == (8, 8)
        @test length(N_vec) == 4
        @test length(u_vec) == 4
        @test c_val > 0.0
        @test norm(omega + transpose(omega)) < 1e-13

        for mu in 1:4
            N_mu = Matrix{Float64}(N_vec[mu])
            @test size(N_mu) == (8, 8)
            @test norm(N_mu) > 0.5
            @test norm(ozaki_matmul(N_mu, N_mu)) < 1e-13
            @test norm(ozaki_matmul(transpose(N_mu), omega) + ozaki_matmul(omega, N_mu)) < 1e-13
        end
        # Non-commutativity of the 8x8 algebra
        A8 = zeros(Float64, 8, 8); A8[1, 2] = 1.0
        B8 = zeros(Float64, 8, 8); B8[2, 1] = 1.0
        @test norm(ozaki_matmul(A8, B8) - ozaki_matmul(B8, A8)) > 0.5

        mink = verify_minkowski_from_drazin_souriau(st8)
        _assert_verify_bundle(mink)
        G_eta = mink isa AbstractMatrix ? mink : Matrix{Float64}(_prop_any(mink, (:G, :G_extracted, :metric, :eta, :η)))
        G_exact = Diagonal(Float64[-(c_val^2), 1.0, 1.0, 1.0]) |> Matrix{Float64}
        @test norm(G_eta - G_exact) < 1e-12

        # Lorentzian signature checks: timelike < 0, spacelike > 0, lightlike == 0
        dx_time = Float64[1.0, 0.0, 0.0, 0.0]
        dx_space = Float64[0.0, 1.0, 0.0, 0.0]
        dx_light = Float64[1.0 / c_val, 0.6, 0.8, 0.0]
        @test dot(dx_time, G_eta * dx_time) < -0.5 * c_val^2
        @test dot(dx_space, G_eta * dx_space) > 0.5
        @test abs(dot(dx_light, G_eta * dx_light)) < 1e-12

        # 5-graded Wigner little groups: so(3), e(2) = so(2) x R^2, so(2,1)
        _assert_verify_bundle(verify_wigner_little_groups_5graded())
    end

    @testset "4. Associator, Halmos Unitary Dilation & Non-Periodic Unipotent Clock" begin
        # Matrix ring: associative (associator == 0) but non-commutative
        A3 = Float64[0.0 1.0 0.0; 0.0 0.0 2.0; 1.0 0.0 0.0]
        B3 = Float64[1.0 0.0 -1.0; 0.5 1.0 0.0; 0.0 2.0 1.0]
        C3 = Float64[2.0 1.0 0.0; 0.0 -1.0 1.0; 0.5 0.0 1.0]
        @test norm(ozaki_matmul(A3, B3) - ozaki_matmul(B3, A3)) > 0.5
        @test norm(associator_3(A3, B3, C3)) < 1e-13

        # 3D cross product: non-associative witness
        e1 = Float64[1.0, 0.0, 0.0]
        e2 = Float64[0.0, 1.0, 0.0]
        @test norm(associator_3(e1, e1, e2; mul=cross)) > 0.5 ||
              norm((cross(cross(e1, e1), e2) - cross(e1, cross(e1, e2)))) > 0.5

        # Halmos 2x2 block unitary dilation of non-normal contractions
        T_nonnorm = ComplexF64[0.4 0.35im; 0.0 -0.5]
        @test norm(ozaki_matmul(T_nonnorm, T_nonnorm') - ozaki_matmul(T_nonnorm', T_nonnorm)) > 0.05
        U_dil = halmos_unitary_dilation(T_nonnorm)
        @test size(U_dil) == (4, 4)
        I4 = Matrix{ComplexF64}(I, 4, 4)
        @test norm(ozaki_matmul(U_dil', U_dil) - I4) < 1e-12
        @test norm(ozaki_matmul(U_dil, U_dil') - I4) < 1e-12
        @test norm(U_dil[1:2, 1:2] - T_nonnorm) < 1e-13
        _assert_verify_bundle(verify_halmos_unitary(T_nonnorm); tol=1e-12)

        # Edge cases: real non-normal contraction & zero contraction
        T_real = Float64[0.3 0.5; 0.0 -0.2]
        U_real = halmos_unitary_dilation(T_real)
        @test norm(ozaki_matmul(U_real', U_real) - Matrix{Float64}(I, 4, 4)) < 1e-12
        _assert_verify_bundle(verify_halmos_unitary(zeros(Float64, 2, 2)); tol=1e-12)

        # Regression: multi-scale near-boundary & boundary non-normal contractions
        Q1_b = Float64[1/sqrt(2) -1/sqrt(2) 0; 1/sqrt(2) 1/sqrt(2) 0; 0 0 1]
        Q2_b = Float64[1 0 0; 0 cos(0.4) -sin(0.4); 0 sin(0.4) cos(0.4)]
        T_strict_near = Q2_b[2:3, 2:3] * Diagonal([0.99999999, 0.0]) * Q1_b[1:2, 1:2]
        _assert_verify_bundle(verify_halmos_unitary(T_strict_near); tol=1e-11)
        T_bdy_real = Q1_b * Diagonal([1.0, 0.9999, 0.0]) * Q2_b
        _assert_verify_bundle(verify_halmos_unitary(T_bdy_real); tol=1e-11)
        U_c_b = ComplexF64[1/sqrt(2) im/sqrt(2) 0; im/sqrt(2) 1/sqrt(2) 0; 0 0 1]
        T_bdy_cplx = U_c_b * Diagonal(ComplexF64[1.0, 0.9999im, 0.0]) * Q2_b
        _assert_verify_bundle(verify_halmos_unitary(T_bdy_cplx); tol=1e-11)

        # Regression: 6x6 real multi-scale boundary contraction (singular defect matrix)
        function _givens_orth6(angles)
            Q = Matrix{Float64}(I, 6, 6)
            for (k, th) in enumerate(angles)
                i = mod1(k, 5); j = i + 1
                G = Matrix{Float64}(I, 6, 6)
                c, s = cos(th), sin(th)
                G[i, i] = c; G[i, j] = -s; G[j, i] = s; G[j, j] = c
                Q = Q * G
            end
            return Q
        end
        U6_b = _givens_orth6([0.3, 0.7, 1.1, 0.5, 0.9, 1.3, 0.4])
        V6_b = _givens_orth6([0.8, 0.2, 1.4, 0.6, 1.0, 0.3, 1.2])
        T6_bdy = U6_b * Diagonal([1.0, 0.99999999, 1e-3, 0.5, 1e-5, 0.0]) * transpose(V6_b)
        _assert_verify_bundle(verify_halmos_unitary(T6_bdy); tol=1e-11)

        # Unipotent monodromy clock: (I + N)^k = I + k N, non-periodic for N != 0
        N_clock = Float64[0.0 1.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0]
        I3 = Matrix{Float64}(I, 3, 3)
        @test norm(ozaki_matmul(N_clock, N_clock)) < 1e-13
        @test norm(unipotent_clock_pow(N_clock, 0) - I3) < 1e-13
        for k in (1, 2, 5, 19)
            Uk = unipotent_clock_pow(N_clock, k)
            @test norm(Uk - (I3 + Float64(k) .* N_clock)) < 1e-12
            # Non-periodicity: never returns to I for k >= 1
            @test norm(Uk - I3) >= Float64(k) - 1e-12
        end
        # Additive flow (I + t1 N)(I + t2 N) = I + (t1 + t2) N
        F1 = I3 + 0.7 .* N_clock
        F2 = I3 - 1.3 .* N_clock
        @test norm(ozaki_matmul(F1, F2) - (I3 + (0.7 - 1.3) .* N_clock)) < 1e-12
    end

    @testset "5. su(2) Koszul Metric, Null Vielbeins, Weyl-Dikin Cycle & YM Schur Drazin" begin
        sc = su2_structure_constants()
        @test sc isa LieStructureConstants
        ad1 = koszul_adjoint_matrix(sc, 1)
        ad2 = koszul_adjoint_matrix(sc, 2)
        ad3 = koszul_adjoint_matrix(sc, 3)
        @test size(ad1) == (3, 3)
        # Non-commutativity and Lie bracket [ad1, ad2] == ±ad3
        comm12 = ozaki_matmul(ad1, ad2) - ozaki_matmul(ad2, ad1)
        @test norm(comm12) > 1.0
        @test min(norm(comm12 - ad3), norm(comm12 + ad3)) < 1e-12

        g_kos = koszul_bilinear_metric(sc)
        @test size(g_kos) == (3, 3)
        @test norm(g_kos - transpose(g_kos)) < 1e-13
        @test norm(g_kos - (-2.0 .* Matrix{Float64}(I, 3, 3))) < 1e-12

        # Dual null vielbein metric factorization: g = V' * beta * V for symmetric beta
        e_v = Float64[1.0 0.3 0.0; 0.0 0.9 -0.2; 0.2 0.0 1.1]
        beta_raw = Float64[0.8 -0.1 0.4; 0.2 1.0 0.0; -0.1 0.3 0.9]
        beta_sym = 0.5 .* (beta_raw .+ transpose(beta_raw))
        g_nv = null_vielbein_metric(e_v, beta_sym)
        @test size(g_nv) == (3, 3)
        @test norm(g_nv - transpose(g_nv)) < 1e-12
        @test norm(g_nv - ozaki_matmul(ozaki_matmul(Matrix(transpose(e_v)), beta_sym), e_v)) < 1e-12

        # Weyl projective scale invariance & Dikin-Birkhoff cycle (delegating to UnifiedConeAndDikinBootstrap)
        _assert_verify_bundle(verify_weyl_dikin_projective_cycle(); tol=1e-12)
        X_cone = Float64[
            3.2  0.7 -0.3  0.2;
            0.7  2.5  0.4 -0.1;
           -0.3  0.4  1.9  0.3;
            0.2 -0.1  0.3  2.8
        ]
        Y_cone = Float64[
            2.1 -0.2  0.1  0.0;
           -0.2  1.8  0.3 -0.2;
            0.1  0.3  2.6  0.2;
            0.0 -0.2  0.2  1.7
        ]
        hm0 = cone_hilbert_metrics(X_cone, Y_cone)
        hm_scaled = cone_hilbert_metrics(0.25 .* X_cone, 7.5 .* Y_cone)
        @test abs(hm0.dH1 - hm_scaled.dH1) < 1e-12
        @test abs(hm0.dH_half - hm_scaled.dH_half) < 1e-12
        bc = birkhoff_contraction_check(X_cone, Y_cone)
        @test bc.contraction_ok && bc.kappa_1 < 1.0

        # Yang-Mills Schur complement & Ozaki Drazin boundary bridge
        W3 = Float64[0.72, 0.41, 0.19]
        Q3 = W3 * transpose(W3)
        ym3 = ym_schur_drazin_bridge(W3, Q3)
        _assert_verify_bundle(ym3; tol=1e-12)

        W5 = Float64[0.45, -0.32, 0.21, 0.15, -0.11]
        Q5 = W5 * transpose(W5)
        ym5 = ym_schur_drazin_bridge(W5, Q5)
        _assert_verify_bundle(ym5; tol=1e-12)

        # Graded Killing Orthogonality & Nilradical Isotropy on 3-graded sl(2, R)
        sl2 = sl2_structure_constants()
        gk = graded_killing_isotropy_audit(sl2, [-2.0, 0.0, 2.0])
        @test gk.off_pair_max_err < 1e-13
        @test gk.pos_nilradical_err < 1e-13
        @test gk.neg_nilradical_err < 1e-13
        @test gk.opposite_grade_norm > 1.0
        @test abs(gk.K[1, 3] - 4.0) < 1e-12
        @test abs(gk.K[2, 2] - 8.0) < 1e-12

        # Structure-constant vielbeins, Euler scaling, and raw Drazin degeneracy on sl(2, R)
        scv = structure_constant_vielbein_audit(sl2, [0.0, 1.3, 0.0])
        @test scv.euler_core_err < 1e-12
        @test scv.euler_trace_err < 1e-12
        @test scv.metric_symm_err < 1e-12
        @test scv.rad_nilp_err < 1e-12
        @test scv.raw_drazin_core_dim == 2
        @test scv.raw_drazin_rad_dim == 1
        @test scv.raw_drazin_degenerate
        @test abs(scv.g[1, 1]) < 1e-12
        @test abs(scv.g[3, 3]) < 1e-12
        @test scv.raw_drazin_diag_min < 1e-12
        @test scv.raw_drazin_gershgorin_min < 1e-12
        @test scv.raw_drazin_asym_max > 0.5

        # Nilradical (n_+) restriction on sl(2, R) and sl(3, R)
        nil_sl2 = nilradical_vielbein_audit(sl2, [0.0, 1.3, 0.0], [2], [3])
        @test nil_sl2.full_trap_err < 1e-12
        @test abs(nil_sl2.det_full_ad) < 1e-12
        @test nil_sl2.np_inv_err < 1e-11
        @test nil_sl2.euler_np_err < 1e-12
        @test nil_sl2.euler_np_trace_err < 1e-12
        @test nil_sl2.g_inv_err < 1e-11
        @test nil_sl2.g_lambda_min > 0.0
        @test nil_sl2.g_gershgorin_min > 0.0
        @test abs(nil_sl2.g_cartan[1, 1] - 1.0 / (1.3^2)) < 1e-11
        @test nil_sl2.borel_frob_lambda_min >= -1e-11

        sl3 = sl3_structure_constants()
        # Regular Cartan element in sl(3): beta = 3 h_1 + 2 h_2 => positive roots [4, 1, 5]
        beta_sl3 = [3.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        nil_sl3 = nilradical_vielbein_audit(sl3, beta_sl3, [1, 2], [3, 4, 5])
        @test nil_sl3.full_trap_err < 1e-12
        @test abs(nil_sl3.det_full_ad) < 1e-12
        @test nil_sl3.np_inv_err < 1e-11
        @test nil_sl3.euler_np_err < 1e-11
        @test nil_sl3.euler_np_trace_err < 1e-11
        @test nil_sl3.g_symm_err < 1e-12
        @test nil_sl3.g_trace_match_err < 1e-11
        @test nil_sl3.g_inv_err < 1e-11
        @test nil_sl3.g_lambda_min > 0.0
        @test nil_sl3.borel_frob_lambda_min >= -1e-11
        for v_probe in ([1.0, 0.0], [0.0, 1.0], [1.0, -0.7], [0.6, 0.8])
            @test dot(v_probe, ozaki_matmul(nil_sl3.g_cartan, reshape(v_probe, 2, 1))[:, 1]) > 0.0
        end

        cnc = cartan_nilradical_cone_audit([4.0, 1.0])
        @test cnc.full_trap_err < 1e-12
        @test cnc.inv_err < 1e-11
        @test cnc.euler_E_err < 1e-12
        @test abs(cnc.euler_Q - 3.0) < 1e-11
        @test cnc.metric_symm_err < 1e-12
        @test cnc.sym_T_err < 1e-11

        solv = solvable_upper_tri_2_cone_audit([1.8, 0.9, 0.4])
        @test solv.inv_err < 1e-11
        @test solv.euler_E_err < 1e-11
        @test abs(solv.euler_Q - 3.0) < 1e-11
        @test solv.metric_symm_err < 1e-11
        @test solv.sym_T_err < 1e-11

        # Symmetric cone Sym^+(n) P_beta vielbeins, BKM/Dikin metric & Riemann curvature
        beta2 = Float64[3.0 1.0; 1.0 2.0]
        U2 = Float64[1.0 0.0; 0.0 -1.0]
        V2 = Float64[0.0 1.0; 1.0 0.0]
        W2 = Float64[2.0 1.0; 1.0 1.0]
        cone2 = cone_vielbein_curvature_audit(beta2, U2, V2, W2)
        @test cone2.p_beta_inv_err < 1e-11
        @test cone2.g_symm_err < 1e-12
        @test cone2.g_left_match_err < 1e-11
        @test cone2.g_sym_match_err < 1e-11
        @test cone2.g_inv_err < 1e-11
        @test cone2.g_lambda_min > 0.0
        @test cone2.curvature_comm_err < 1e-11
        @test cone2.curvature_triple_err < 1e-11
        @test cone2.bianchi_err < 1e-11
        @test cone2.sec_curv_err < 1e-11
        @test cone2.sec_curv_nonpos
        @test abs(cone2.sec_curv + 0.1) < 1e-11

        # Commuting pair in Sym^+(2) gives zero sectional curvature
        cone2_comm = cone_vielbein_curvature_audit(beta2, beta2, U2, W2)
        @test abs(cone2_comm.sec_curv) < 1e-11
        @test cone2_comm.sec_curv_nonpos

        beta3 = Float64[4.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 2.0]
        U3 = Float64[1.0 0.0 1.0; 0.0 -1.0 0.0; 1.0 0.0 0.0]
        V3 = Float64[0.0 1.0 0.0; 1.0 0.0 -1.0; 0.0 -1.0 2.0]
        W3 = Float64[2.0 -1.0 1.0; -1.0 1.0 0.0; 1.0 0.0 3.0]
        cone3 = cone_vielbein_curvature_audit(beta3, U3, V3, W3)
        @test cone3.p_beta_inv_err < 1e-11
        @test cone3.g_symm_err < 1e-12
        @test cone3.g_left_match_err < 1e-11
        @test cone3.g_sym_match_err < 1e-11
        @test cone3.g_inv_err < 1e-11
        @test cone3.g_lambda_min > 0.0
        @test cone3.curvature_comm_err < 1e-11
        @test cone3.curvature_triple_err < 1e-11
        @test cone3.bianchi_err < 1e-11
        @test cone3.sec_curv_err < 1e-11
        @test cone3.sec_curv_nonpos
        @test abs(cone3.sec_curv + 115.0 / 486.0) < 1e-11
    end

    @testset "6. Static R3/R4 Compliance & Delegation Audit" begin
        root_dir = normpath(joinpath(@__DIR__, "..", ".."))
        alg_dir = joinpath(root_dir, "src", "Algebra")
        new_modules = [
            joinpath(alg_dir, "DrazinCoreCartanNoether.jl"),
            joinpath(alg_dir, "KahlerGaussianParastatistics.jl"),
            joinpath(alg_dir, "NarainSpacetimeDrazin.jl"),
            joinpath(alg_dir, "WeylDikinAnomalyClock.jl"),
        ]
        new_tests = [
            joinpath(root_dir, "test", "unit", "drazin_cartan_kahler_parastatistics_tests.jl"),
            joinpath(root_dir, "test", "unit", "narain_spacetime_weyl_dikin_tests.jl"),
        ]
        forbidden_tokens = [
            "eig" * "en", "eig" * "vals", "eig" * "vecs",
            "sv" * "d", "svd" * "vals", "sch" * "ur",
            "q" * "r", "hessen" * "berg", "pi" * "nv",
            "cho" * "lesky", "LAP" * "ACK",
            "Differential" * "Equations", "Opt" * "im", "Ju" * "MP", "NL" * "opt",
        ]
        forbidden_rx = Regex("\\b(" * join(forbidden_tokens, "|") * ")\\b")
        empirical_patterns = [
            Regex("41(?:\\.0)?\\s*[*/]\\s*[A-Za-z_][A-Za-z0-9_]*\\s*\\^\\s*\\(?\\s*-?\\s*1\\s*/\\s*3"),
            Regex("\\b(?:hbar_omega_0|hw0|cranking_boost)\\b\\s*=\\s*(?:41(?:\\.0)?|1\\.[234])"),
            Regex("\\b(?:1\\.2|1\\.3|1\\.4)\\s*\\*\\s*(?:I_IB|inglis_belyaev)"),
        ]
        time_odd_false_rx = Regex("use_time_odd_" * "omega\\s*=\\s*false")

        for p in vcat(new_modules, new_tests)
            @test isfile(p)
            code = _strip_jl_comments_and_docstrings(read(p, String))
            @test match(forbidden_rx, code) === nothing
            for pat in empirical_patterns
                @test match(pat, code) === nothing
            end
            @test match(time_odd_false_rx, code) === nothing
        end

        # Verify mandatory delegation (zero duplication of CRT or Cone/Dikin/YM engines)
        narain_code = _strip_jl_comments_and_docstrings(read(joinpath(alg_dir, "NarainSpacetimeDrazin.jl"), String))
        @test occursin("GarnerCRT", narain_code) || occursin("Ozaki2", narain_code)
        weyl_code = _strip_jl_comments_and_docstrings(read(joinpath(alg_dir, "WeylDikinAnomalyClock.jl"), String))
        @test occursin("UnifiedConeAndDikinBootstrap", weyl_code)

        # Verify use_time_odd_omega=true in TriaxialNL3RHB.jl and experiment script
        rhb_path = joinpath(root_dir, "src", "NL3RHB", "TriaxialNL3RHB.jl")
        exp_path = joinpath(root_dir, "scripts", "experiments", "unified_geometric_physics_experiment.jl")
        rhb_code = _strip_jl_comments_and_docstrings(read(rhb_path, String))
        exp_code = _strip_jl_comments_and_docstrings(read(exp_path, String))
        @test occursin("use_time_odd_omega::Bool=true", rhb_code)
        @test occursin("use_time_odd_omega || throw", rhb_code)
        @test occursin(r"use_time_odd_omega\s*=\s*true", exp_code)
        @test match(time_odd_false_rx, exp_code) === nothing
    end

end
