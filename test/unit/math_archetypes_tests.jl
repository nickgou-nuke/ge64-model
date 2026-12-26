# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using Random

if !isdefined(@__MODULE__, :MathArchetypes)
    include(joinpath(@__DIR__, "..", "..", "MathArchetypes.jl"))
end
using .MathArchetypes

function _strip_comments_and_docstrings(src::String)::String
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

@testset "MathArchetypes Pure-Math Suite (Archetypes 1-8 & Follow-ups)" begin

    @testset "0. Zero-Physics-Coupling & Section-Scoped Eigen-Free Static Audit" begin
        ma_path = joinpath(@__DIR__, "..", "..", "MathArchetypes.jl")
        @test isfile(ma_path)
        src = read(ma_path, String)

        forbidden_physics = [
            "Nuclear", "Nucleon", "Hadronic", "RHB", "HFB", "QRPA", "PNQRPA",
            "NL3", "DDPC1", "Walecka", "Bogoliubov", "Nambu",
            "Fermi", "Fermion", "Boson", "Bosonic", "Quasiparticle",
            "Pauli", "Majorana", "Dirac",
            "Goldstone", "ThoulessValatin", "Cranking", "Inertia",
            "Souriau", "Massieu", "Thermodynamic", "Carnot", "Landauer",
            "Erasure", "Heat", "Bekenstein", "Chaitin",
            "Bianchi", "Hackl", "KMS", "Bohm", "Madelung", "AtiyahManton",
            "Skyrmion", "Baryon", "Narain", "CPT", "Twistor", "Spacetime",
            "Celestial", "Horizon", "Lightcone", "SuperPoincare",
            "Supercharge", "SUSY", "Hartree", "BCS", "Richardson",
        ]
        phys_rx = Regex("\\b(" * join(forbidden_physics, "|") * ")\\b", "i")
        @test match(phys_rx, src) === nothing
        for sym in names(MathArchetypes; all=false)
            @test match(phys_rx, String(sym)) === nothing
        end

        code = _strip_comments_and_docstrings(src)
        global_forbidden = r"\b(eigen|eigvals|eigvecs|svd|svdvals|pinv|LAPACK|DifferentialEquations|Optim|JuMP|NLopt)\b"
        @test match(global_forbidden, code) === nothing

        # Section-scoped check: schur/ordschur/sylvester allowed ONLY inside Archetype 4
        m4 = findfirst(r"# =+\r?\n# Archetype 4:", src)
        m5 = findfirst(r"# =+\r?\n# Archetype 5:", src)
        @test m4 !== nothing && m5 !== nothing
        @test first(m4) < first(m5)

        arch4_code = _strip_comments_and_docstrings(src[first(m4):prevind(src, first(m5))])
        outside_arch4_code = _strip_comments_and_docstrings(
            src[1:prevind(src, first(m4))] * "\n" * src[first(m5):end]
        )
        schur_rx = r"\b(schur|ordschur|sylvester|hessenberg)\b"
        @test match(schur_rx, outside_arch4_code) === nothing
        @test match(r"\b(schur|ordschur|sylvester)\b", arch4_code) !== nothing
    end

    @testset "1. Split Clifford-Krein Algebras & 5-Graded Tripotent Orbits" begin
        for p in (1, 2, 3)
            gs = clifford_split_gammas(p)
            @test length(gs) == 2 * p
            dim = 1 << p
            Id = Matrix{Float64}(I, dim, dim)
            eta = vcat(ones(Float64, p), -ones(Float64, p))
            for a in 1:(2 * p), b in 1:(2 * p)
                anti = gs[a] * gs[b] + gs[b] * gs[a]
                expected = a == b ? (2.0 * eta[a]) .* Id : zeros(Float64, dim, dim)
                @test norm(anti - expected) < 1e-13
            end
        end

        # Non-diagonal general tripotent T^3 = T via similarity conjugation on 6x6
        rng = MersenneTwister(101)
        D_trip = Diagonal([1.0, 1.0, 0.0, 0.0, -1.0, -1.0])
        M_sim = [1.0 0.3 -0.2 0.1 0.0 0.2;
                 -0.1 1.1 0.4 -0.2 0.3 0.0;
                 0.2 -0.1 0.9 0.3 -0.2 0.1;
                 0.0 0.2 -0.3 1.2 0.1 -0.2;
                 -0.2 0.0 0.1 0.2 1.0 0.3;
                 0.1 -0.3 0.0 -0.1 0.2 1.1]
        T = M_sim * D_trip / M_sim
        @test norm(T^3 - T) < 1e-13

        X = randn(rng, 6, 6)
        proj = tripotent_sandwich_projectors(T, X)
        @test norm((proj.P_pm2 + proj.P_pm1 + proj.P_0) - X) < 1e-13
        @test norm((proj.P_pm2 + proj.P_pm1) - proj.P_tan) < 1e-13
        @test norm(tripotent_tangent_projector(T, X) - proj.P_tan) < 1e-13

        # Idempotence and mutual orthogonality of sandwich projectors
        p2_of_p2 = tripotent_sandwich_projectors(T, proj.P_pm2)
        p1_of_p1 = tripotent_sandwich_projectors(T, proj.P_pm1)
        p0_of_p0 = tripotent_sandwich_projectors(T, proj.P_0)
        @test norm(p2_of_p2.P_pm2 - proj.P_pm2) < 1e-12
        @test norm(p2_of_p2.P_pm1) < 1e-12
        @test norm(p2_of_p2.P_0) < 1e-12
        @test norm(p1_of_p1.P_pm1 - proj.P_pm1) < 1e-12
        @test norm(p1_of_p1.P_pm2) < 1e-12
        @test norm(p1_of_p1.P_0) < 1e-12
        @test norm(p0_of_p0.P_0 - proj.P_0) < 1e-12
        @test norm(p0_of_p0.P_tan) < 1e-12

        # ad_T^3(X) = ad_T(X) - 3 T ad_T(X) T and group inverse (ad_T)^D identities
        ad(A, B) = A * B - B * A
        adX = ad(T, X)
        ad3X = ad(T, ad(T, adX))
        @test norm(ad3X - (adX - 3.0 .* (T * adX * T))) < 1e-12

        adD_X = tripotent_ad_drazin(T, X)
        @test norm(ad(T, adD_X) - proj.P_tan) < 1e-12
        @test norm(tripotent_ad_drazin(T, adX) - proj.P_tan) < 1e-12
        @test norm(ad(T, tripotent_ad_drazin(T, adX)) - adX) < 1e-12
        @test norm(tripotent_ad_drazin(T, ad(T, adD_X)) - adD_X) < 1e-12

        # Cl(2, 2) tripotent & Krein involution
        gs2 = clifford_split_gammas(2)
        T_cl = 0.5 .* (gs2[1] + gs2[2]) # ((G1+G2)/2)^3? check G1^2=I, G2^2=I, G1G2=-G2G1 => (G1+G2)^2 = 2I, so (G1+G2)/sqrt(2) is involutive hence tripotent
        T_cl = (gs2[1] + gs2[3]) * 0.5 * gs2[2] # nilpotent/tripotent mix: check (G1+G3) nilpotent, try projector diff
        P_cl = 0.5 .* (Matrix{Float64}(I, 4, 4) + gs2[1] * gs2[3]) # check (G1*G3)^2 = +I => P_cl is idempotent!
        T_cl = P_cl - 0.5 .* (Matrix{Float64}(I, 4, 4) - gs2[2] * gs2[4]) * 0.0
        T_cl2 = gs2[1] * (0.5 .* (Matrix{Float64}(I, 4, 4) + gs2[1] * gs2[3]))
        # Better: P_+ - P_- with commuting idempotents or G1 * P_+
        T_cl = 0.5 .* (gs2[1] + gs2[1] * gs2[2] * gs2[4]) # G2*G4 squares to -I? No, G2^2=1, G4^2=-1 => (G2G4)^2 = 1 and commutes with G1!
        @test norm(T_cl^3 - T_cl) < 1e-13

        gamma = Diagonal([1.0, 1.0, -1.0, -1.0]) |> Matrix{Float64}
        A_k = randn(rng, 4, 4)
        B_k = randn(rng, 4, 4)
        @test norm(krein_involution(gamma, krein_involution(gamma, A_k)) - A_k) < 1e-13
        @test norm(krein_involution(gamma, A_k * B_k) - krein_involution(gamma, B_k) * krein_involution(gamma, A_k)) < 1e-13

        # Krein-Cayley chart identity: gamma - S^H gamma S = 2 V^H (B^H gamma + gamma B) V
        B_cay = 0.25 .* randn(rng, 4, 4)
        chart = krein_cayley_chart(gamma, B_cay)
        @test chart.defect_residual < 1e-13

        # Krein Householder reflection & Pin(p,p) atlas factor when -1 in spectrum(S)
        u_noniso = [1.2, -0.4, 0.3, 0.2] # u' * gamma * u = 1.6 - 0.13 > 0
        R_u = krein_householder_reflection(gamma, u_noniso)
        @test norm(R_u * R_u - I) < 1e-13
        @test norm(R_u' * gamma * R_u - gamma) < 1e-13
        @test norm(R_u * u_noniso + u_noniso) < 1e-13
        @test_throws ArgumentError krein_householder_reflection(gamma, [1.0, 0.0, 1.0, 0.0])

        # Build Krein isometry S with -1 in spectrum via reflection * Cayley isometry
        B_skew = 0.2 .* (A_k - krein_involution(gamma, A_k))
        S_cay = krein_cayley_chart(gamma, B_skew).S
        @test norm(S_cay' * gamma * S_cay - gamma) < 1e-13
        S_sing = R_u * S_cay
        @test norm(S_sing' * gamma * S_sing - gamma) < 1e-13
        atlas = pin_reflection_atlas_factor(gamma, S_sing)
        @test atlas.residual < 1e-12
        @test atlas.chart_invertible
        @test !isempty(atlas.reflections)
        @test norm(atlas.S_chart' * gamma * atlas.S_chart - gamma) < 1e-12
        @test norm((I + atlas.B) \ (I - atlas.B) - atlas.S_chart) < 1e-12

        # Drift-free Cayley retraction preserving T^3 = T and Krein symmetry
        T_sa = Diagonal([1.0, 0.0, -1.0, 0.0]) |> Matrix{Float64}
        @test norm(krein_involution(gamma, T_sa) - T_sa) < 1e-14
        V_dir = randn(rng, 4, 4)
        T_cur = copy(T_sa)
        for _ in 1:6
            ret = tripotent_cayley_retract(T_cur, V_dir, gamma; dt=0.15)
            T_cur = ret.T_next
            @test ret.tripotent_residual < 1e-12
            @test norm(T_cur^3 - T_cur) < 1e-12
            @test norm(krein_involution(gamma, T_cur) - T_cur) < 1e-12
        end

        # Regression: 20 consecutive steps on 8x8 non-diagonal Krein-self-adjoint tripotent with dt = 0.35
        gamma8 = Diagonal([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]) |> Matrix{Float64}
        M8 = randn(rng, 8, 8)
        B8_skew = 0.05 .* (M8 - krein_involution(gamma8, M8))
        S8 = krein_cayley_chart(gamma8, B8_skew).S
        T8_diag = Diagonal([1.0, 1.0, 0.0, -1.0, 1.0, 0.0, -1.0, 0.0]) |> Matrix{Float64}
        T8_cur = (S8 * T8_diag) / S8
        @test norm(T8_cur^3 - T8_cur) < 1e-12
        @test norm(krein_involution(gamma8, T8_cur) - T8_cur) < 1e-12
        V8_dir = randn(rng, 8, 8)
        for _ in 1:20
            ret8 = tripotent_cayley_retract(T8_cur, V8_dir, gamma8; dt=0.35)
            T8_cur = ret8.T_next
            @test all(isfinite, T8_cur)
            @test norm(T8_cur) < 1e3
            @test norm(T8_cur^3 - T8_cur) < 1e-10
            @test norm(krein_involution(gamma8, T8_cur) - T8_cur) < 1e-10
        end
    end

    @testset "2. Symmetric Cones, Unified eps-Cayley Domains, & Legendre-Bregman Duality" begin
        rng = MersenneTwister(202)
        Q_rot = Matrix(qr(randn(rng, 4, 4)).Q)
        X = Q_rot * Diagonal([0.7, 1.3, 2.2, 3.5]) * Q_rot'
        X = 0.5 .* (X + X')
        B_raw = randn(rng, 4, 4)
        beta = 0.2 .* (0.5 .* (B_raw + B_raw') + 2.0 .* Matrix{Float64}(I, 4, 4))

        # Unified eps-Cayley for eps = -1 (Kahler) and eps = +1 (Para-Kahler)
        W_k = eps_cayley_transform(X, beta; eps=-1)
        def_k = eps_cayley_defect(X, beta; eps=-1)
        @test norm(W_k - def_k.W) < 1e-13
        @test def_k.defect_residual < 1e-13

        W_pk = eps_cayley_transform(X, beta; eps=+1)
        def_pk = eps_cayley_defect(X, beta; eps=+1)
        @test norm(W_pk - def_pk.W) < 1e-13
        @test def_pk.defect_residual < 1e-13

        pk_split = parakahler_peirce_split(X, beta)
        @test norm(pk_split.plus - (X + beta)) < 1e-14
        @test norm(pk_split.minus - (X - beta)) < 1e-14
        @test pk_split.defect_residual < 1e-13

        # Log-det potential, Legendre dual involution, dual potential, & Hessian metric isometry
        nu = 2.5
        n = 4
        psi = cone_logdet_potential(X, nu)
        y = cone_legendre_dual(X, nu)
        @test norm(cone_legendre_dual(y, nu) - X) < 1e-12
        S_dual = cone_dual_potential(y, nu)
        @test isapprox(S_dual, tr(X * y) + psi; atol=1e-12)
        @test isapprox(S_dual, n * nu + psi; atol=1e-12)

        # Scalar and vector overloads
        @test isapprox(cone_legendre_dual(cone_legendre_dual(3.2, nu), nu), 3.2; atol=1e-13)
        @test isapprox(cone_dual_potential(cone_legendre_dual(3.2, nu), nu), 3.2 * cone_legendre_dual(3.2, nu) + cone_logdet_potential(3.2, nu); atol=1e-13)
        xv = [1.2, 2.5, 0.8]
        yv = cone_legendre_dual(xv, nu)
        @test norm(cone_legendre_dual(yv, nu) - xv) < 1e-13
        @test isapprox(cone_dual_potential(yv, nu), dot(xv, yv) + cone_logdet_potential(xv, nu); atol=1e-13)

        # Hessian metric positivity and Legendre pushforward isometry
        dx1 = 0.5 .* (randn(rng, 4, 4) |> M -> M + M')
        dx2 = 0.5 .* (randn(rng, 4, 4) |> M -> M + M')
        @test cone_hessian_metric(X, dx1, dx1, nu) > 0.0
        Xinv = inv(X)
        dy1 = -nu .* (Xinv * dx1 * Xinv)
        dy2 = -nu .* (Xinv * dx2 * Xinv)
        g_primal = cone_hessian_metric(X, dx1, dx2, nu)
        g_dual = cone_hessian_metric(y, dy1, dy2, nu)
        @test isapprox(g_primal, g_dual; atol=1e-11)

        # matrix_log_quadrature vs exact diagonalizable reference Q * diag(log(d)) * Q'
        d_ref = [0.15, 0.85, 2.4, 9.7]
        A_spd = 0.5 .* (Q_rot * Diagonal(d_ref) * Q_rot' + (Q_rot * Diagonal(d_ref) * Q_rot')')
        logA_exact = Q_rot * Diagonal(log.(d_ref)) * Q_rot'
        logA_quad = matrix_log_quadrature(A_spd)
        @test norm(logA_quad - logA_exact) < 1e-11

        # Bregman divergence >= 0 and == 0 iff x == x0
        X0 = Q_rot * Diagonal([1.1, 0.9, 1.8, 2.7]) * Q_rot'
        X0 = 0.5 .* (X0 + X0')
        @test bregman_logdet_divergence(X, X0, nu) > 0.0
        @test abs(bregman_logdet_divergence(X0, X0, nu)) < 1e-13
        @test bregman_logdet_divergence(xv, [1.0, 2.0, 1.5], nu) > 0.0
        @test abs(bregman_logdet_divergence(xv, xv, nu)) < 1e-14

        # Dual Riccati RHS matching dy/dt for y(t) = nu * x(t)^(-1) along primal mirror-descent flow
        gamma = 0.8
        for t in (0.0, 0.35, 1.1)
            xt = primal_mirror_descent_flow(X, X0, gamma, t)
            @test isposdef(Hermitian(xt))
            dxdt = gamma .* (X0 - xt)
            yt = cone_legendre_dual(xt, nu)
            xt_inv = inv(xt)
            dydt_exact = -nu .* (xt_inv * dxdt * xt_inv)
            riccati = dual_riccati_rhs(yt, X0, nu, gamma)
            @test norm(riccati - dydt_exact) < 1e-11
        end

        # primal_mirror_descent_step strict cone interiority (0 <= gamma * dt <= 1) and DomainError outside
        x_step = primal_mirror_descent_step(X, X0, gamma, 0.5)
        @test isposdef(Hermitian(x_step))
        @test norm(primal_mirror_descent_step(X, X0, gamma, 0.0) - X) < 1e-14
        @test norm(primal_mirror_descent_step(X, X0, gamma, 1.0 / gamma) - X0) < 1e-13
        @test_throws DomainError primal_mirror_descent_step(X, X0, gamma, -0.01)
        @test_throws DomainError primal_mirror_descent_step(X, X0, gamma, 1.0 / gamma + 0.01)
        @test_throws DomainError primal_mirror_descent_step(-Matrix{Float64}(I, 4, 4), X0, gamma, 0.1)
    end

    @testset "3. Self-Concordant Barriers, Dikin Ellipsoids, & Hilbert-Birkhoff Contractions" begin
        rng = MersenneTwister(303)
        Q = Matrix(qr(randn(rng, 4, 4)).Q)
        X = 0.5 .* (Q * Diagonal([0.8, 1.4, 2.5, 4.0]) * Q' + (Q * Diagonal([0.8, 1.4, 2.5, 4.0]) * Q')')
        H = 0.5 .* (randn(rng, 4, 4) |> M -> M + M')

        @test isapprox(logdet_barrier(X), -logdet(Hermitian(X)); atol=1e-12)
        @test norm(logdet_grad(X) + inv(X)) < 1e-12
        @test norm(logdet_hessian_apply(X, H) - inv(X) * H * inv(X)) < 1e-12

        g = logdet_grad(X)
        @test isapprox(newton_decrement(X, g), sqrt(4.0); atol=1e-12)

        c = 0.5 .* (Q * Diagonal([1.5, 0.7, 2.2, 1.1]) * Q' + (Q * Diagonal([1.5, 0.7, 2.2, 1.1]) * Q')')
        step_res = damped_newton_barrier_step(X, c; mu=1.2)
        @test isposdef(Hermitian(step_res.X_next))
        @test isapprox(step_res.alpha, 1.0 / (1.0 + step_res.lambda); atol=1e-14)

        ipm = path_following_ipm(c, X; mu0=1.0, mu_min=1e-7, tau=0.5, inner_tol=1e-10)
        @test ipm.converged
        @test isposdef(Hermitian(ipm.X))
        X_star = ipm.mu .* inv(c)
        @test norm(ipm.X - X_star) < 1e-8

        # Randomized Dikin walk on tilted 3D polytope {x : A x < b}
        A_poly = [
             1.0  0.2  0.0;
            -1.0  0.0  0.1;
             0.1  1.0  0.2;
             0.0 -1.0  0.1;
             0.2  0.1  1.0;
             0.1  0.0 -1.0;
             1.0  1.0  1.0;
        ]
        b_poly = [1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 2.2]
        x0_poly = [0.1, -0.2, 0.3]
        walk = randomized_dikin_walk(x0_poly, A_poly, b_poly, 250; r=0.45, rng=rng)
        @test size(walk.samples) == (3, 250)
        @test walk.acceptance_rate > 0.1
        for k in 1:250
            @test all(A_poly * walk.samples[:, k] .< b_poly)
        end
        @test all(A_poly * walk.final .< b_poly)

        # Hilbert projective distance: scale invariance & triangle inequality on R_+^n and Sym^+(n)
        vx = [1.0, 2.5, 4.0, 0.7]
        vy = [2.0, 1.1, 3.0, 5.2]
        vz = [0.5, 3.3, 1.2, 2.4]
        @test isapprox(hilbert_projective_distance(3.7 .* vx, 0.19 .* vy), hilbert_projective_distance(vx, vy); atol=1e-13)
        @test hilbert_projective_distance(vx, vz) <= hilbert_projective_distance(vx, vy) + hilbert_projective_distance(vy, vz) + 1e-13
        @test abs(hilbert_projective_distance(vx, 4.2 .* vx)) < 1e-14

        Y_spd = 0.5 .* (Q * Diagonal([2.0, 0.9, 3.1, 1.6]) * Q' + (Q * Diagonal([2.0, 0.9, 3.1, 1.6]) * Q')')
        Z_spd = 0.5 .* (Q * Diagonal([1.2, 2.8, 0.6, 5.0]) * Q' + (Q * Diagonal([1.2, 2.8, 0.6, 5.0]) * Q')')
        @test isapprox(hilbert_projective_distance(2.3 .* X, 0.4 .* Y_spd), hilbert_projective_distance(X, Y_spd); atol=1e-11)
        @test hilbert_projective_distance(X, Z_spd) <= hilbert_projective_distance(X, Y_spd) + hilbert_projective_distance(Y_spd, Z_spd) + 1e-11

        # Birkhoff contraction bound for positive linear operator
        L_pos = [2.1 0.8 0.4 0.3;
                 0.5 1.9 0.7 0.2;
                 0.3 0.6 2.4 0.9;
                 0.4 0.3 0.5 1.7]
        bk = birkhoff_contraction_bound(L_pos, vx, vy)
        @test bk.satisfied
        @test bk.kappa < 1.0
        @test bk.d_after <= bk.bound + 1e-12

        # Positive cone endomorphism on Sym^+(3)
        K_op = [1.2 0.2 -0.1; 0.0 0.9 0.3; 0.1 -0.2 1.1]
        L_spd = M -> K_op * M * K_op' + 0.25 * tr(M) * Matrix{Float64}(I, 3, 3)
        S1 = [2.0 0.4 0.1; 0.4 1.5 -0.2; 0.1 -0.2 1.2]
        S2 = [1.1 -0.3 0.2; -0.3 2.4 0.1; 0.2 0.1 0.8]
        bk_spd = birkhoff_contraction_bound(L_spd, S1, S2)
        @test bk_spd.satisfied
        @test bk_spd.d_after < bk_spd.d_before

        # Binary prefix partition at beta = ln(2) matching sum 2^(-l(x))
        lengths = [1, 2, 3, 3]
        part = binary_prefix_partition(lengths, log(2.0))
        @test isapprox(part.Z, sum(l -> 2.0^(-l), lengths); atol=1e-14)
        @test isapprox(part.Z, 1.0; atol=1e-14)
        @test isapprox(part.kraft_sum, part.Z; atol=1e-14)
    end

    @testset "4. Singular Symmetric Response, Index-2 Drazin Splitting, & Symplectic Jordan Chains" begin
        rng = MersenneTwister(404)
        # Singular symmetric matrix S = S^T of rank 3 in dim 5
        Q = Matrix(qr(randn(rng, 5, 5)).Q)
        S = Q * Diagonal([2.5, -1.3, 0.8, 0.0, 0.0]) * Q'
        S = 0.5 .* (S + S')
        u1 = Q[:, 1] .* 1.2 + Q[:, 2] .* (-0.7) + Q[:, 3] .* 0.5
        u2 = Q[:, 1] .* (-0.4) + Q[:, 2] .* 0.9 + Q[:, 3] .* 1.1
        b1 = S * u1
        b2 = S * u2

        res1 = singular_symmetric_response(S, b1)
        res2 = singular_symmetric_response(S, b2)
        @test res1.compatible && res2.compatible
        @test res1.rank == 3 && res1.nullity == 2
        @test res1.residual < 1e-12
        # Gauge invariance under kernel shifts
        v_ker = 2.0 .* Q[:, 4] .- 1.5 .* Q[:, 5]
        @test norm(S * (res1.x + v_ker) - b1) < 1e-12
        @test isapprox(dot(b1, res1.x + v_ker), res1.response; atol=1e-12)
        # Reciprocity: b1^T x2 == b2^T x1
        @test isapprox(dot(b1, res2.x), dot(b2, res1.x); atol=1e-12)
        # Exact a posteriori identity: b^T x - b^T y == x^T (b - S y)
        y_probe = randn(rng, 5)
        @test isapprox(dot(b1, res1.x) - dot(b1, y_probe), dot(res1.x, b1 - S * y_probe); atol=1e-12)

        # Incompatible rhs with kernel component
        b_bad = b1 + 0.5 .* Q[:, 4]
        res_bad = singular_symmetric_response(S, b_bad)
        @test !res_bad.compatible
        @test isapprox(res_bad.ker_component, 0.5; atol=1e-12)

        # Non-trivial non-normal index-2 matrix L via oblique similarity
        C_blk = [2.2 0.7; -0.5 1.4]
        N_blk = [0.0 1.3 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0]
        L_blk = zeros(Float64, 5, 5)
        L_blk[1:2, 1:2] .= C_blk
        L_blk[3:5, 3:5] .= N_blk
        P_sim = [1.0 0.2 -0.3 0.4 0.1;
                 0.1 1.1 0.2 -0.2 0.3;
                 -0.2 0.3 1.0 0.1 -0.2;
                 0.3 -0.1 0.2 1.2 0.1;
                 0.0 0.2 -0.1 0.3 0.9]
        L_idx2 = (P_sim * L_blk) / P_sim
        # Default tol regression: index-2 Jordan nilpotent blocks split by O(sqrt(eps)) under similarity
        dz = drazin_index2_schur_sylvester(L_idx2)
        @test dz.core_dim == 2 && dz.rad_dim == 3
        @test norm(dz.L * dz.L_D - dz.L_D * dz.L) < 1e-11
        @test norm(dz.L_D * dz.L * dz.L_D - dz.L_D) < 1e-11
        @test norm(dz.L^3 * dz.L_D - dz.L^2) < 1e-11
        @test norm(dz.P_core^2 - dz.P_core) < 1e-11
        @test norm(dz.N_rad^2) < 1e-11

        # Regression at higher core condition numbers (cond ~ 50 and 100) using default tol
        for cond_core in (50.0, 100.0)
            C_ill = [cond_core 0.4; -0.2 1.0]
            L_ill_blk = zeros(Float64, 5, 5)
            L_ill_blk[1:2, 1:2] .= C_ill
            L_ill_blk[3:5, 3:5] .= N_blk
            L_ill = (P_sim * L_ill_blk) / P_sim
            dz_ill = drazin_index2_schur_sylvester(L_ill)
            @test dz_ill.core_dim == 2 && dz_ill.rad_dim == 3
            @test norm(dz_ill.L * dz_ill.L_D - dz_ill.L_D * dz_ill.L) < 1e-10
            @test norm(dz_ill.L_D * dz_ill.L * dz_ill.L_D - dz_ill.L_D) < 1e-10
            @test norm(dz_ill.L^3 * dz_ill.L_D - dz_ill.L^2) < 1e-9
            @test norm(dz_ill.N_rad^2) < 1e-10
        end

        # Symplectic index-2 operator L = J * S_sym with index-2 Jordan block
        J_std = [0.0 0.0 1.0 0.0;
                 0.0 0.0 0.0 1.0;
                -1.0 0.0 0.0 0.0;
                 0.0 -1.0 0.0 0.0]
        # Symplectic congruence matrix M_sp = [I_2 K; 0 I_2] with K symmetric satisfies M_sp^T J_std M_sp == J_std
        K_sym = [0.35 -0.2; -0.2 0.5]
        M_sp = [1.0 0.0 K_sym[1, 1] K_sym[1, 2];
                0.0 1.0 K_sym[2, 1] K_sym[2, 2];
                0.0 0.0 1.0 0.0;
                0.0 0.0 0.0 1.0]
        @test norm(transpose(M_sp) * J_std * M_sp - J_std) < 1e-14
        # S_local = diag(1.8, 2.5, 0.9, 0.0) => J_std * S_local has core 2x2 (1.8*0.9) and radical 2x2 Jordan block [0 0; -2.5 0]
        S_local = Diagonal([1.8, 2.5, 0.9, 0.0]) |> Matrix{Float64}
        S_sym = transpose(M_sp) * S_local * M_sp
        L_symp = J_std * S_sym
        cert = symplectic_drazin_certificates(L_symp, J_std)
        @test cert.all_valid
        @test cert.split.core_dim == 2 && cert.split.rad_dim == 2
        @test cert.core_rad_orth < 1e-11
        @test cert.index2_nilpotent < 1e-11
        xv = randn(rng, 4)
        yv = randn(rng, 4)
        @test abs(dot(cert.split.P_core * xv, J_std * (cert.split.Q_rad * yv))) < 1e-11

        # Nontrivial 4x4 symplectic radical regression (6x6: 2x2 core + two coupled 2x2 Jordan blocks) using default tol
        J6 = zeros(Float64, 6, 6)
        J6[1:3, 4:6] .= Matrix{Float64}(I, 3, 3)
        J6[4:6, 1:3] .= -Matrix{Float64}(I, 3, 3)
        K6 = 0.2 .* (randn(rng, 3, 3) |> M -> M + transpose(M))
        M6 = [Matrix{Float64}(I, 3, 3) K6; zeros(Float64, 3, 3) Matrix{Float64}(I, 3, 3)]
        S6_local = Diagonal([2.4, 1.7, 3.1, 1.3, 0.0, 0.0]) |> Matrix{Float64}
        L6_symp = J6 * (transpose(M6) * S6_local * M6)
        cert6 = symplectic_drazin_certificates(L6_symp, J6)
        @test cert6.all_valid
        @test cert6.split.core_dim == 2 && cert6.split.rad_dim == 4
        @test cert6.core_rad_orth < 1e-10
        @test cert6.index2_nilpotent < 1e-10

        # Parabolic symplectic flow Phi(t) = I + t N
        N_rad = cert.split.N_rad
        Phi_1 = parabolic_symplectic_flow(N_rad, 0.7)
        Phi_2 = parabolic_symplectic_flow(N_rad, -0.3)
        Phi_sum = parabolic_symplectic_flow(N_rad, 0.4)
        @test norm(Phi_1 * Phi_2 - Phi_sum) < 1e-12
        @test norm(transpose(Phi_1) * J_std * Phi_1 - J_std) < 1e-11
    end

    @testset "5. Noncommutative Sp_2(A), Metriplectic Flows, SU(1,1), & Lie-Cocycle Forms" begin
        rng = MersenneTwister(505)
        # Noncommutative Sp_2(M_2(C)) constructed from block generators
        # Upper triangular & Weyl S generators preserve Sp_2(A) relations
        A_s1 = 0.5 .* (randn(rng, 2, 2) + im .* randn(rng, 2, 2)); A_s1 = 0.5 .* (A_s1 + A_s1')
        A_s2 = 0.5 .* (randn(rng, 2, 2) + im .* randn(rng, 2, 2)); A_s2 = 0.5 .* (A_s2 + A_s2')
        I2 = Matrix{ComplexF64}(I, 2, 2)
        Z2 = zeros(ComplexF64, 2, 2)
        g_t1 = (a=I2, b=A_s1, c=Z2, d=I2)
        g_w = (a=Z2, b=-I2, c=I2, d=Z2)
        g_t2 = (a=I2, b=A_s2, c=Z2, d=I2)
        g1 = noncomm_sp2_mul(g_t1, g_w)
        g2 = noncomm_sp2_mul(g_w, g_t2)
        g12 = noncomm_sp2_mul(g1, g2)

        g1_inv = noncomm_sp2_inv(g1)
        id_check = noncomm_sp2_mul(g1, g1_inv)
        @test norm(id_check.a - I2) < 1e-13 && norm(id_check.b) < 1e-13
        @test norm(id_check.c) < 1e-13 && norm(id_check.d - I2) < 1e-13

        Z_op = (0.3 .* randn(rng, 2, 2)) + im .* (I2 + 0.2 .* (randn(rng, 2, 2) |> M -> M + M'))
        mob_12 = sp2_mobius_action(g12, Z_op)
        mob_comp = sp2_mobius_action(g1, sp2_mobius_action(g2, Z_op))
        @test norm(mob_12 - mob_comp) < 1e-12

        j_12 = sp2_automorphy_cocycle(g12, Z_op)
        j_cocycle = sp2_automorphy_cocycle(g1, sp2_mobius_action(g2, Z_op)) * sp2_automorphy_cocycle(g2, Z_op)
        @test norm(j_12 - j_cocycle) < 1e-12

        # Finite abelian DFT/IDFT on 1D and 3D product groups
        f1 = randn(rng, ComplexF64, 11)
        F1 = finite_abelian_dft(f1)
        @test norm(finite_abelian_idft(F1) - f1) < 1e-12
        @test isapprox(sum(abs2, F1) / length(f1), sum(abs2, f1); atol=1e-11)

        f3 = randn(rng, ComplexF64, 3, 4, 5)
        F3 = finite_abelian_dft(f3)
        @test norm(finite_abelian_idft(F3) - f3) < 1e-12
        @test isapprox(sum(abs2, F3) / length(f3), sum(abs2, f3); atol=1e-11)

        # Metriplectic double-bracket flow: conserves_H and monotone_S
        U_mp = Matrix(qr(randn(rng, ComplexF64, 4, 4)).Q)
        H_mp = 0.5 .* (U_mp * Diagonal([-1.5, -0.3, 0.7, 2.1]) * U_mp' + (U_mp * Diagonal([-1.5, -0.3, 0.7, 2.1]) * U_mp')')
        # C_S commutes with H_mp (same eigenbasis) so S(R) = Tr(C_S R) is purely metric-driven
        C_S = 0.5 .* (U_mp * Diagonal([0.2, 1.0, 2.5, 4.0]) * U_mp' + (U_mp * Diagonal([0.2, 1.0, 2.5, 4.0]) * U_mp')')
        R0_mp = 0.5 .* (randn(rng, ComplexF64, 4, 4) |> M -> M + M')
        R0_mp ./= tr(R0_mp)
        ev_mp = metriplectic_double_bracket_evolve(
            R0_mp, H_mp, _ -> C_S;
            dt=0.02, n_steps=40, project_energy=true,
            entropy_fn=(R -> Float64(real(tr(C_S * R)))),
        )
        @test ev_mp.conserves_H
        @test ev_mp.monotone_S
        @test ev_mp.dE_rhs_max < 1e-12
        @test ev_mp.energy_drift < 1e-2
        @test ev_mp.entropies[end] > ev_mp.entropies[1]
        # Halving dt shrinks step-discretization energy drift
        ev_mp_fine = metriplectic_double_bracket_evolve(
            R0_mp, H_mp, _ -> C_S;
            dt=0.005, n_steps=160, project_energy=true,
            entropy_fn=(R -> Float64(real(tr(C_S * R)))),
        )
        @test ev_mp_fine.energy_drift < 0.35 * ev_mp.energy_drift

        # su(1,1) element and hyperboloid invariant (Follow-up 3)
        r_val = 2.5
        eta_ell = 1.1 - 0.8im
        B_ell = su11_element(r_val, eta_ell)
        @test norm(B_ell * B_ell - (abs2(eta_ell) - r_val^2) .* Matrix{ComplexF64}(I, 2, 2)) < 1e-13

        # Cone boundary |eta|^2 == r^2 => exact nilpotency B^2 = 0
        eta_null = 1.5 + 2.0im # |eta|^2 = 6.25 = 2.5^2
        B_null = su11_element(r_val, eta_null)
        @test norm(B_null * B_null) < 1e-14
        Phi_null = parabolic_symplectic_flow(B_null, 1.4)
        @test norm(Phi_null * parabolic_symplectic_flow(B_null, -1.4) - I) < 1e-13

        hyp1 = su11_moment_hyperboloid(r_val, eta_ell, 3.2)
        @test hyp1.in_elliptic_cone
        @test hyp1.residual < 1e-13
        hyp2 = su11_moment_hyperboloid(hyp1.J1, hyp1.J2, hyp1.J3, 3.2)
        @test hyp2.residual < 1e-13
        @test_throws DomainError su11_moment_hyperboloid(r_val, eta_null, 1.0)

        # Lie two-cocycle induced form (Follow-up 1)
        # 1) so(3) with coboundary Q([x, y]) where Q is aligned with beta
        so3_bracket(x, y) = cross(x, y)
        e1, e2, e3 = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
        beta_so3 = [0.6, -0.8, 0.0]
        Q_so3 = 2.5 .* beta_so3
        res_so3 = lie_cocycle_induced_form(so3_bracket, (_, _) -> 0.0, Q_so3, beta_so3, [e1, e2, e3])
        @test res_so3.ker_res < 1e-13
        @test res_so3.sym_res < 1e-13
        @test res_so3.ker_ad_vanish_res < 1e-13
        @test norm(res_so3.G) > 1.0

        # 2) 4D Lie algebra sl(2, R) (+) R with nontrivial 2-cocycle f + shifted Q([x, y])
        # Basis: e1=h, e2=e, e3=f in sl(2) ([h,e]=2e, [h,f]=-2f, [e,f]=h), e4 central
        function sl2_plus_r_bracket(x, y)
            out = zeros(Float64, 4)
            out[1] = x[2] * y[3] - x[3] * y[2]
            out[2] = 2.0 * (x[1] * y[2] - x[2] * y[1])
            out[3] = -2.0 * (x[1] * y[3] - x[3] * y[1])
            return out
        end
        # Non-trivial cocycle on sl(2) x R? On R (+) R or sl(2) (+) R, any skew form f on central factor or Wait:
        # Take f(x, y) = 0 on sl(2) exceptWait: any skew form on 4D where one factor is R:
        # Better: f(x, y) = (x[1]*y[4] - x[4]*y[1]) is NOT a cocycle on sl(2) (+) R because [e, f] = h!
        # Instead take 3D Heisenberg + R (4D): [e1, e2] = e3, e4 central; then f(x, y) = x[1]*y[4] - x[4]*y[1] IS a nontrivial 2-cocycle!
        function heis_plus_r_bracket(x, y)
            return Float64[0.0, 0.0, x[1] * y[2] - x[2] * y[1], 0.0]
        end
        # Check f_heis(x, y) = x[1]*y[4] - x[4]*y[1] + 0.5*(x[2]*y[4] - x[4]*y[2]):
        # Since [u, v] lies in span(e3) and f(e3, .) = 0, f([u,v], w) = 0 identically => 2-cocycle!
        f_nontriv(x, y) = (x[1] * y[4] - x[4] * y[1]) + 0.5 * (x[2] * y[4] - x[4] * y[2])
        Q_h = [0.0, 0.0, 1.7, 0.0]
        beta_h = [0.0, 0.0, 1.0, 0.0] # central => beta in ker(f_Q)
        b4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        # Also test non-central beta in ker(f_Q): take beta_h2 = [1.0, -2.0, 0.3, 0.0] -> f_nontriv(beta_h2, e4) = 1 - 1 = 0!
        # Wait: f_Q(beta_h2, y) = f_nontriv(beta_h2, y) + Q_h([beta_h2, y]) = (1 - 2*0.5)*y4 + 1.7*(1*y2 + 2*y1) != 0 unless Q_h[3]=0.
        # On sl(2) with beta = e1 = h and Q = [2.0, 0.0, 0.0], f_Q(h, y) = Q([h, y]) = 2*[h,y]_1 = 0!
        # Combine sl(2) + R^2 (dim 5) where f lives on R^2 and Q lives on h in sl(2), with beta = h + 0*R^2:
        function sl2_plus_r2_bracket(x, y)
            out = zeros(Float64, 5)
            out[1] = x[2] * y[3] - x[3] * y[2]
            out[2] = 2.0 * (x[1] * y[2] - x[2] * y[1])
            out[3] = -2.0 * (x[1] * y[3] - x[3] * y[1])
            return out
        end
        f_5(x, y) = 1.3 * (x[4] * y[5] - x[5] * y[4])
        Q_5 = [3.0, 0.0, 0.0, 0.0, 0.0]
        beta_5 = [1.0, 0.0, 0.0, 0.0, 0.0]
        b5 = [Float64[i == j ? 1.0 : 0.0 for i in 1:5] for j in 1:5]
        res_5 = lie_cocycle_induced_form(sl2_plus_r2_bracket, f_5, Q_5, beta_5, b5)
        @test res_5.ker_res < 1e-13
        @test res_5.sym_res < 1e-13
        @test res_5.ker_ad_vanish_res < 1e-13
        @test norm(res_5.G) > 1.0
    end

    @testset "6. Binary Forms on CP^1, Moduli M_{0,N}, & Confluent Gaudin / Bethe Systems" begin
        # Finite roots: p(z) = (z - (1+2im))*(z + 0.5)*(z - (0.3 - 1.1im))*(z + 2im)
        true_roots = ComplexF64[1.0 + 2.0im, -0.5 + 0.0im, 0.3 - 1.1im, -2.0im]
        coeffs = ComplexF64[1.0]
        for r in true_roots
            coeffs = vcat(coeffs, 0.0 + 0.0im) .- r .* vcat(0.0 + 0.0im, coeffs)
        end
        est_roots = companion_matrix_cp1_roots(coeffs)
        @test length(est_roots) == 4
        for r in true_roots
            @test minimum(abs.(est_roots .- r)) < 1e-11
        end

        # Leading zeros => poles at Inf on CP^1
        coeffs_inf = vcat(ComplexF64[0.0, 0.0], coeffs)
        est_inf = companion_matrix_cp1_roots(coeffs_inf)
        @test length(est_inf) == 6
        @test count(!isfinite, est_inf) == 2
        fin_roots = filter(isfinite, est_inf)
        for r in true_roots
            @test minimum(abs.(fin_roots .- r)) < 1e-11
        end

        # Stereographic projection S^2 from CP^1
        @test norm(stereographic_s2_from_c(Inf) - [0.0, 0.0, 1.0]) < 1e-14
        @test norm(stereographic_s2_from_c(0.0) - [0.0, 0.0, -1.0]) < 1e-14
        for z in (1.0 + 2.0im, -0.7im, exp(im * 0.9), 3.4 - 0.8im)
            s = stereographic_s2_from_c(z)
            @test isapprox(norm(s), 1.0; atol=1e-14)
        end
        @test abs(stereographic_s2_from_c(exp(im * 1.23))[3]) < 1e-14

        # IBR tensor residues & Gaudin commuting family
        ibr = ibr_tensor_residues()
        @test ibr.ibr_residual < 1e-13
        z_poles = ComplexF64[0.3 + 0.2im, -1.1 + 0.5im, 2.0 - 0.4im]
        H_gaudin = gaudin_commuting_family(ibr.Omega, z_poles)
        @test length(H_gaudin) == 3
        for i in 1:3, j in (i + 1):3
            @test norm(H_gaudin[i] * H_gaudin[j] - H_gaudin[j] * H_gaudin[i]) < 1e-13
        end

        # Confluent Bethe homotopy + Newton solver
        poles = [0.0, 1.0, 2.4, 4.1]
        weights = [1.0, 1.0, 1.0, 1.0]
        hom = confluent_bethe_homotopy_solve(poles, weights, 0.65; n_steps=30, num_roots=2)
        @test hom.converged
        @test hom.residual < 1e-11
        sol_n = confluent_bethe_newton_solve(hom.t .+ 0.02 .* (1.0 + 0.5im), poles, weights, 0.65)
        @test sol_n.converged
        @test sol_n.residual < 1e-11
        @test norm(confluent_bethe_residual(sol_n.t, poles, weights, 0.65)) < 1e-11

        # Root-constellation barycenter vs Kempf-Ness moment separation
        sep = root_constellation_moment_check()
        @test sep.barycenter_norm < 1e-11
        @test isapprox(sep.moment_z, sep.exact_moment_z; atol=1e-12)
        @test abs(sep.moment_z) > 0.2
    end

    @testset "7. Involutive Z_2 Quotient Descent, Twisted Commutants, & Split Unimodular Lattices" begin
        rng = MersenneTwister(707)
        B1 = randn(rng, ComplexF64, 2, 2)
        B2 = randn(rng, ComplexF64, 3, 3)
        C1 = randn(rng, ComplexF64, 2, 2)
        C2 = randn(rng, ComplexF64, 3, 3)
        P1 = ParityBlockOperator(B1, B2)
        P2 = ParityBlockOperator(C1, C2)
        M1 = Matrix(P1)
        M2 = Matrix(P2)
        @test norm(Matrix(P1 + P2) - (M1 + M2)) < 1e-13
        @test norm(Matrix(P1 - P2) - (M1 - M2)) < 1e-13
        @test norm(Matrix(P1 * P2) - (M1 * M2)) < 1e-13
        @test norm(Matrix(P1') - M1') < 1e-13
        @test norm(Matrix(transpose(P1)) - transpose(M1)) < 1e-13
        @test norm(Matrix(inv(P1)) - inv(M1)) < 1e-12
        @test isapprox(tr(P1), tr(M1); atol=1e-13)
        @test norm(Matrix(2.5 * P1 - 0.3 * I) - (2.5 * M1 - 0.3 * I)) < 1e-13

        # Z_2 twisted commutant law
        sigma = Diagonal([1.0, 1.0, -1.0, -1.0]) |> Matrix{Float64}
        S_even = [ParityBlockOperator(randn(rng, 2, 2), randn(rng, 2, 2)) |> Matrix for _ in 1:3]
        X_odd = [zeros(2, 2) randn(rng, 2, 2); randn(rng, 2, 2) zeros(2, 2)]
        Y_odd = [zeros(2, 2) randn(rng, 2, 2); randn(rng, 2, 2) zeros(2, 2)]
        # Wait: x * s = alpha(s) * x requires s to commute with x up to sign:
        # Take S_even to be scalar blocks: s = diag(a*I_2, b*I_2) or general alpha(s) = -s?
        # Wait: for x = [0 A; B 0] and s = [D1 0; 0 D2], x*s = [0 A*D2; B*D1 0] while s*x = [D1*0 D1*A; D2*B 0].
        # For x*s = alpha(s)*x, take alpha(s) = [0 I; I 0] * s * [0 I; I 0] = [D2 0; 0 D1], and x = [0 I; I 0] (or any block-off-diag commuting with swap)
        # Or simpler: let S_even be scalar blocks [c1*I2 0; 0 c2*I2] and alpha(s) = swap * s * swap!
        Swap = [zeros(2, 2) Matrix{Float64}(I, 2, 2); Matrix{Float64}(I, 2, 2) zeros(2, 2)]
        S_sub = [vcat(hcat(c1 * Matrix{Float64}(I, 2, 2), zeros(2, 2)),
                      hcat(zeros(2, 2), c2 * Matrix{Float64}(I, 2, 2)))
                 for (c1, c2) in ((1.3, -0.7), (0.4, 2.1))]
        x_tw = [zeros(2, 2) randn(rng, 2, 2); randn(rng, 2, 2) zeros(2, 2)]
        y_tw = [zeros(2, 2) randn(rng, 2, 2); randn(rng, 2, 2) zeros(2, 2)]
        tw = z2_twisted_commutant_check(Swap, S_sub, x_tw, y_tw)
        @test tw.alpha_sq_res < 1e-13
        @test tw.x_twisted_res < 1e-13
        @test tw.y_twisted_res < 1e-13
        @test tw.xy_ordinary_res < 1e-13
        @test tw.graded_product_ok

        # Z_2 quotient descent
        U_z2 = Matrix(qr(randn(rng, 4, 4)).Q)
        sig_rot = U_z2 * sigma * U_z2'
        T_inv = U_z2 * Matrix(ParityBlockOperator(randn(rng, 2, 2), randn(rng, 2, 2))) * U_z2'
        desc = z2_quotient_descent(T_inv, sig_rot)
        @test desc.involution_sq_residual < 1e-13
        @test desc.descent_residual < 1e-12
        @test norm(desc.P_plus^2 - desc.P_plus) < 1e-12
        @test norm(desc.P_minus^2 - desc.P_minus) < 1e-12
        @test norm(desc.P_plus * desc.P_minus) < 1e-12
        @test size(desc.T_quot) == (2, 2)
        @test norm(desc.T_even - T_inv) < 1e-12
        @test norm(desc.T_odd) < 1e-12

        # Exterior Hodge star: *_k^2 == (-1)^(k(n-k)) I
        for n in 1:5, k in 0:n
            star_k = exterior_hodge_star(n, k)
            star_nk = exterior_hodge_star(n, n - k)
            sign_val = iseven(k * (n - k)) ? 1.0 : -1.0
            @test norm(star_nk * star_k - sign_val .* Matrix{Float64}(I, binomial(n, k), binomial(n, k))) < 1e-13
        end

        # Split hyperbolic metric & lattice theta
        for n in 1:3
            eta = split_hyperbolic_metric(n)
            @test norm(eta - transpose(eta)) < 1e-14
            @test norm(eta * eta - I) < 1e-14
            @test isapprox(det(eta), (-1.0)^n; atol=1e-13)
        end
        # Jacobi Poisson inversion on 1D positive-definite lattice: Theta(i/t) = sqrt(t) * Theta(i*t)
        t_lat = 1.6
        th1 = split_lattice_theta(im * t_lat, ones(1, 1); nmax=25)
        th2 = split_lattice_theta(im / t_lat, ones(1, 1); nmax=25)
        @test isapprox(real(th2), sqrt(t_lat) * real(th1); atol=1e-11)
        # Split (1, 1) lattice theta well-defined and real on imaginary axis tau = i*t
        th_split = split_lattice_theta(0.3 + 1.2im, split_hyperbolic_metric(1); nmax=8)
        @test isfinite(th_split)

        # Klein-cylinder Poisson pair
        for (t_kc, R_kc) in ((0.4, 1.3), (0.85, 0.7), (1.5, 1.9))
            kc = klein_cylinder_poisson_pair(t_kc, R_kc; Kmax=40)
            @test kc.residual < 1e-11
        end
    end

    @testset "8. Exact Modular/Radix Arithmetic (8a, 8b) & Hyperpower Drazin (8c)" begin
        rng = MersenneTwister(808)

        # 8a: Dyadic radix slicing (Ozaki Scheme I)
        A8 = randn(rng, 10, 12)
        B8 = randn(rng, 12, 8)
        sl = radix_mantissa_slice(A8; k=7, S=8)
        @test length(sl.slices) == 8
        @test norm(sum(sl.slices) + sl.remainder - A8) < 1e-14
        C_8a = radix_split_matmul(A8, B8; k=7, S=8, triangular=false)
        C_ref = Float64.(BigFloat.(A8) * BigFloat.(B8))
        @test norm(C_8a - C_ref) <= 1e-13 * max(1.0, norm(C_ref))

        # 8b: CRT moduli, smod, garner_reconstruct_exact, crt_exact_matmul (:accu vs :fast), crt_triple_matmul, crt_complex_mul
        ms15 = crt_moduli_15()
        ms16 = crt_moduli_16()
        @test length(ms15) == 15 && length(ms16) == 16
        @test all(m -> m <= 256, ms16)
        for i in eachindex(ms16), j in (i + 1):length(ms16)
            @test gcd(ms16[i], ms16[j]) == 1
        end

        for m in (191, 256), a in (-500, -128, -1, 0, 1, 127, 128, 500)
            r = smod(a, m)
            @test -div(m, 2) <= r <= div(m, 2)
            @test mod(r - a, m) == 0
        end

        for val in (Int128(0), Int128(42), Int128(-123456789012345), Int128(9876543210987654321))
            rs = [mod(val, m) for m in ms16]
            @test garner_reconstruct_exact(ms16, rs) == val
        end

        # Catastrophic-cancellation test distinguishing :accu (16 moduli, 52 bits) vs :fast (low moduli budget)
        eps_tail = 2.0^(-44)
        A_cancel = [1.0  1.0  eps_tail;
                    1.0 -1.0  2.0 * eps_tail;
                    0.5  0.5 -eps_tail]
        B_cancel = [ 1.0  2.0  1.0;
                    -1.0 -2.0  1.0;
                     1.0 -3.0  0.5]
        C_big_ab = Float64.(BigFloat.(A_cancel) * BigFloat.(B_cancel))
        C_accu = crt_exact_matmul(A_cancel, B_cancel; mode=:accu)
        @test norm(C_accu - C_big_ab) < 1e-15

        C_fast_default = crt_exact_matmul(A_cancel, B_cancel; mode=:fast)
        @test norm(C_fast_default - C_accu) > 1e-14
        # With reduced moduli (num_moduli=4), s_bits shrinks and loses the 2^(-44) tail while remaining valid
        C_fast_4 = crt_exact_matmul(A_cancel, B_cancel; mode=:fast, num_moduli=4)
        @test norm(C_fast_4 - C_accu) > 1e-14

        # Triple product A * B * C against BigFloat reference (including cancellation across all 3 factors)
        C_3 = [1.0 -0.5; 0.5 1.0; 2.0 3.0]
        ABC_big = Float64.(BigFloat.(A_cancel) * BigFloat.(B_cancel) * BigFloat.(C_3))
        ABC_crt = crt_triple_matmul(A_cancel, B_cancel, C_3; mode=:accu)
        @test norm(ABC_crt - ABC_big) < 1e-11

        # Complex CRT matrix multiplication
        Az = randn(rng, ComplexF64, 6, 8)
        Bz = randn(rng, ComplexF64, 8, 5)
        Cz_big = ComplexF64.(BigFloat.(real.(Az)) * BigFloat.(real.(Bz)) - BigFloat.(imag.(Az)) * BigFloat.(imag.(Bz)),
                            BigFloat.(real.(Az)) * BigFloat.(imag.(Bz)) + BigFloat.(imag.(Az)) * BigFloat.(real.(Bz)))
        Cz_crt = crt_complex_mul(Az, Bz; mode=:accu)
        @test norm(Cz_crt - Cz_big) < 1e-12 * max(1.0, norm(Cz_big))

        # 8c: Hyperpower Drazin convergence for p = 2, 3 on non-normal & symmetric index-2 matrices
        C_blk = [2.1 0.6; -0.4 1.5]
        N_blk = [0.0 1.2 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0]
        L_blk = zeros(Float64, 5, 5)
        L_blk[1:2, 1:2] .= C_blk
        L_blk[3:5, 3:5] .= N_blk
        P_sim = [1.0 0.2 -0.3 0.4 0.1;
                 0.1 1.1 0.2 -0.2 0.3;
                 -0.2 0.3 1.0 0.1 -0.2;
                 0.3 -0.1 0.2 1.2 0.1;
                 0.0 0.2 -0.1 0.3 0.9]
        M_idx2 = (P_sim * L_blk) / P_sim
        ref_dz = drazin_index2_schur_sylvester(M_idx2)

        for p_ord in (2, 3)
            hp = iterative_drazin_hyperpower(M_idx2; p=p_ord, index_k=2, tol=1e-12, maxiter=120)
            @test hp.converged
            @test hp.drazin_err < 1e-10
            @test hp.radical_pow_err < 1e-10
            @test norm(hp.M_D - ref_dz.L_D) < 1e-9
            # Verify hyperpower_step fixed point property
            @test norm(hyperpower_step(p_ord, M_idx2, hp.M_D) - hp.M_D) < 1e-9
        end

        # Regression: non-normal similarity-conjugated index-2 matrices at cond(core) = 10 and 100
        for cond_core in (10.0, 100.0)
            C_ill = [cond_core 0.3; -0.1 1.0]
            L_ill_blk = zeros(Float64, 5, 5)
            L_ill_blk[1:2, 1:2] .= C_ill
            L_ill_blk[3:5, 3:5] .= N_blk
            M_ill = (P_sim * L_ill_blk) / P_sim
            ref_ill = drazin_index2_schur_sylvester(M_ill)
            for p_ord in (2, 3)
                hp_ill = iterative_drazin_hyperpower(M_ill; p=p_ord, index_k=2, tol=1e-12, maxiter=200)
                @test hp_ill.converged
                @test hp_ill.drazin_err / max(1.0, norm(M_ill)^2) < 1e-10
                @test hp_ill.radical_pow_err < 1e-10
                @test norm(hp_ill.M_D - ref_ill.L_D) < 1e-8
            end
        end
    end
end
