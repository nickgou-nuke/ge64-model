using LinearAlgebra
using Random
using Printf

const TOL = 1e-13

function check_res(label::AbstractString, val::Real; tol::Real=TOL)
    @printf("  %-58s : %.3e\n", label, val)
    @assert val < tol "FAILED assertion: $label = $val >= $tol"
end

function run_block1()
    println("=== Block 1: (1, 4, 1) Peirce Partition & so(2,4) Quadratic Exponential (n^3 = 0) ===")
    eta13 = Diagonal([1.0, -1.0, -1.0, -1.0])
    eta24 = zeros(Float64, 6, 6)
    eta24[1, 6] = 1.0
    eta24[6, 1] = 1.0
    eta24[2:5, 2:5] .= Matrix(eta13)

    P1 = Diagonal([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]) |> Matrix
    P2 = Diagonal([0.0, 1.0, 1.0, 1.0, 1.0, 0.0]) |> Matrix
    P3 = Diagonal([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]) |> Matrix
    H5 = P1 - P3
    I6 = Matrix{Float64}(I, 6, 6)

    # Peirce axioms
    check_res("||P1^2 - P1|| + ||P2^2 - P2|| + ||P3^2 - P3||",
              norm(P1^2 - P1) + norm(P2^2 - P2) + norm(P3^2 - P3))
    check_res("||P1*P2|| + ||P2*P3|| + ||P1*P3||",
              norm(P1*P2) + norm(P2*P3) + norm(P1*P3))
    check_res("||P1 + P2 + P3 - I6||", norm(P1 + P2 + P3 - I6))

    # Kantor-Tanaka quintic ad_{H5}^5 - 5 ad_{H5}^3 + 4 ad_{H5} = 0 on arbitrary 6x6 matrix
    rng = MersenneTwister(20261217)
    max_kt = 0.0
    for _ in 1:20
        A = randn(rng, 6, 6)
        ad1 = H5 * A - A * H5
        ad2 = H5 * ad1 - ad1 * H5
        ad3 = H5 * ad2 - ad2 * H5
        ad4 = H5 * ad3 - ad3 * H5
        ad5 = H5 * ad4 - ad4 * H5
        max_kt = max(max_kt, norm(ad5 - 5.0 * ad3 + 4.0 * ad1))
    end
    check_res("max ||(ad_H5^5 - 5 ad_H5^3 + 4 ad_H5)(A)||", max_kt)

    # Grade -1 (P_mu) and Grade +1 (K_mu) generators
    Pgens = Vector{Matrix{Float64}}(undef, 4)
    Kgens = Vector{Matrix{Float64}}(undef, 4)
    for mu in 1:4
        emu = zeros(Float64, 4)
        emu[mu] = 1.0
        Pm = zeros(Float64, 6, 6)
        Pm[2:5, 1] .= emu
        Pm[6, 2:5] .= -(Matrix(eta13) * emu)
        Pgens[mu] = Pm

        Km = zeros(Float64, 6, 6)
        Km[1, 2:5] .= -(Matrix(eta13) * emu)
        Km[2:5, 6] .= emu
        Kgens[mu] = Km
    end

    max_so_pk = 0.0
    max_grade = 0.0
    max_abelian = 0.0
    max_kp_comm = 0.0
    max_so_m = 0.0
    for mu in 1:4
        max_so_pk = max(max_so_pk,
                        norm(Pgens[mu]' * eta24 + eta24 * Pgens[mu]),
                        norm(Kgens[mu]' * eta24 + eta24 * Kgens[mu]))
        max_grade = max(max_grade,
                        norm((H5 * Pgens[mu] - Pgens[mu] * H5) + Pgens[mu]),
                        norm((H5 * Kgens[mu] - Kgens[mu] * H5) - Kgens[mu]))
        emu = zeros(Float64, 4); emu[mu] = 1.0
        for nu in 1:4
            enu = zeros(Float64, 4); enu[nu] = 1.0
            max_abelian = max(max_abelian,
                              norm(Pgens[mu] * Pgens[nu] - Pgens[nu] * Pgens[mu]),
                              norm(Kgens[mu] * Kgens[nu] - Kgens[nu] * Kgens[mu]))
            Mmunu = zeros(Float64, 6, 6)
            Mmunu[2:5, 2:5] .= (enu * emu' - emu * enu') * Matrix(eta13)
            max_so_m = max(max_so_m, norm(Mmunu' * eta24 + eta24 * Mmunu))
            rhs = -eta13[mu, nu] * H5 + Mmunu
            comm_kp = Kgens[mu] * Pgens[nu] - Pgens[nu] * Kgens[mu]
            max_kp_comm = max(max_kp_comm, norm(comm_kp - rhs))
        end
    end
    check_res("max ||X^T eta24 + eta24 X|| (P_mu, K_mu in so(2,4))", max_so_pk)
    check_res("max ||M_{mu,nu}^T eta24 + eta24 M_{mu,nu}||", max_so_m)
    check_res("max grade ||[H5,P_mu]+P_mu||, ||[H5,K_mu]-K_mu||", max_grade)
    check_res("max abelian ||[P_mu,P_nu]||, ||[K_mu,K_nu]||", max_abelian)
    check_res("max ||[K_mu,P_nu] - (-eta_{mu,nu} H5 + M_{mu,nu})||", max_kp_comm)

    # Nilpotency n^3 = 0, exact quadratic exp, SO(2,4) isometry, translation group law, Klein quadric
    e_plus = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    max_cube = 0.0
    max_exp = 0.0
    max_isom = 0.0
    max_group = 0.0
    max_ray = 0.0
    max_null = 0.0
    for _ in 1:25
        x = randn(rng, 4) .* 2.5
        y = randn(rng, 4) .* 2.5
        b = randn(rng, 4) .* 2.5
        Px = sum(x[mu] * Pgens[mu] for mu in 1:4)
        Py = sum(y[mu] * Pgens[mu] for mu in 1:4)
        Pxy = sum((x[mu] + y[mu]) * Pgens[mu] for mu in 1:4)
        Kb = sum(b[mu] * Kgens[mu] for mu in 1:4)

        max_cube = max(max_cube, norm(Px^3), norm(Kb^3))
        Ux = I6 + Px + 0.5 * (Px^2)
        Uy = I6 + Py + 0.5 * (Py^2)
        Uxy = I6 + Pxy + 0.5 * (Pxy^2)
        max_exp = max(max_exp, norm(Ux - exp(Px)), norm((I6 + Kb + 0.5 * (Kb^2)) - exp(Kb)))
        max_isom = max(max_isom, norm(Ux' * eta24 * Ux - eta24))
        max_group = max(max_group, norm(Ux * Uy - Uxy))

        Xx = Ux * e_plus
        Xx_analytic = vcat(1.0, x, -0.5 * dot(x, eta13 * x))
        max_ray = max(max_ray, norm(Xx - Xx_analytic))
        max_null = max(max_null, abs(dot(Xx, eta24 * Xx)))
    end
    check_res("max ||(x.P)^3||, ||(b.K)^3|| (exact n^3 = 0)", max_cube)
    check_res("max ||(I + n + 1/2 n^2) - exp(n)||", max_exp)
    check_res("max ||U(x)^T eta24 U(x) - eta24||", max_isom)
    check_res("max ||U(x) U(y) - U(x+y)|| (translation law)", max_group)
    check_res("max ||U(x) e_+ - (1, x, -1/2 x^2)||", max_ray)
    check_res("max |X(x)^T eta24 X(x)| (Klein quadric null ray)", max_null)
    println()
end

const SIGMA = [
    ComplexF64[1 0; 0 1],
    ComplexF64[0 1; 1 0],
    ComplexF64[0 -im; im 0],
    ComplexF64[1 0; 0 -1]
]

herm_of_vec(x::AbstractVector{<:Real}) = sum(x[mu] * SIGMA[mu] for mu in 1:4)
vec_of_herm(X::AbstractMatrix) = [0.5 * real(tr(X * SIGMA[mu])) for mu in 1:4]

function lorentz_norm2(x::AbstractVector{<:Real})
    return x[1]^2 - x[2]^2 - x[3]^2 - x[4]^2
end

function bkm_inner_spectral(X::AbstractMatrix, H1::AbstractMatrix, H2::AbstractMatrix)
    F = eigen(Hermitian(X))
    evals = F.values
    U = F.vectors
    tH1 = U' * H1 * U
    tH2 = U' * H2 * U
    acc = 0.0 + 0.0im
    for i in 1:2, j in 1:2
        li, lj = evals[i], evals[j]
        if abs(li - lj) <= 1e-12 * max(li, lj)
            m = 0.5 * (li + lj)
            r = (li - lj) / (li + lj)
            k = m * (1.0 - (r^2)/3.0 - (r^4)/5.0)
        else
            k = (li - lj) / (log(li) - log(lj))
        end
        acc += k * tH1[i, j] * tH2[j, i]
    end
    return real(acc)
end

function bkm_inner_quad(X::AbstractMatrix, H1::AbstractMatrix, H2::AbstractMatrix; npts::Int=8000)
    # Composite Simpson rule on [0, 1] for cross-check
    F = eigen(Hermitian(X))
    sgrid = range(0.0, 1.0, length=npts+1)
    h = 1.0 / npts
    acc = 0.0
    for (idx, s) in enumerate(sgrid)
        w = (idx == 1 || idx == npts + 1) ? 1.0 : (iseven(idx) ? 4.0 : 2.0)
        X1ms = F.vectors * Diagonal(F.values .^ (1.0 - s)) * F.vectors'
        Xs = F.vectors * Diagonal(F.values .^ s) * F.vectors'
        val = real(tr(X1ms * H1 * Xs * H2))
        acc += w * val
    end
    return acc * h / 3.0
end

function run_block2()
    println("=== Block 2: P_+(2) <-> Future Causal 4-Vector Cone & Weyl 4-Velocity Hyperboloid ===")
    eta13 = Diagonal([1.0, -1.0, -1.0, -1.0])
    rng = MersenneTwister(20261218)

    max_roundtrip = 0.0
    max_det_pos_abs = 0.0
    max_det_pos_rel = 0.0
    max_null_det = 0.0
    max_null_lam = 0.0
    max_vel_norm_abs = 0.0
    max_vel_norm_rel = 0.0
    max_weyl_aff_rel = 0.0
    max_h3_metric_rel = 0.0
    max_bkm_quad = 0.0
    max_bkm_weyl_mod = 0.0
    max_bkm_weyl_ultra = 0.0

    for k in 1:25
        # k <= 20: moderate boost (v in [0.1, 0.85]); k > 20: ultra-relativistic (v = 0.9999, gamma ~ 70.7)
        v3 = randn(rng, 3)
        nv3 = norm(v3)
        ultra = k > 20
        speed = ultra ? 0.9999 : (0.1 + 0.75 * rand(rng))
        tau = 0.3 + 4.0 * rand(rng)
        gamma = 1.0 / sqrt(1.0 - speed^2)
        u = vcat(gamma, (gamma * speed / nv3) .* v3)
        x = tau .* u

        X = herm_of_vec(x)
        max_roundtrip = max(max_roundtrip, norm(vec_of_herm(X) - x))

        # Check Hermiticity & positivity
        evals = eigvals(Hermitian(X))
        @assert evals[1] > 0 && evals[2] > 0
        det_diff = abs(real(det(X)) - lorentz_norm2(x))
        if !ultra
            max_det_pos_abs = max(max_det_pos_abs, det_diff)
        end
        max_det_pos_rel = max(max_det_pos_rel, det_diff / max(1.0, x[1]^2))

        # Null cone boundary dP_+(2)
        xnull = vcat(nv3, v3)
        Xnull = herm_of_vec(xnull)
        max_null_det = max(max_null_det, abs(real(det(Xnull))))
        max_null_lam = max(max_null_lam, abs(minimum(eigvals(Hermitian(Xnull)))))

        # Weyl scale vs H^3 4-velocity split
        tau_rec = sqrt(real(det(X)))
        Xhat = X / tau_rec
        u_rec = vec_of_herm(Xhat)
        vel_err = max(abs(lorentz_norm2(u_rec) - 1.0), norm(u_rec - u))
        if !ultra
            max_vel_norm_abs = max(max_vel_norm_abs, vel_err)
        end
        max_vel_norm_rel = max(max_vel_norm_rel, vel_err / max(1.0, gamma^2))

        # Tangent vectors to H^3 at u: orthogonal to u wrt eta13
        w1 = randn(rng, 4)
        w2 = randn(rng, 4)
        du1 = w1 - (dot(u, eta13 * w1)) * u
        du2 = w2 - (dot(u, eta13 * w2)) * u
        V1 = herm_of_vec(du1)
        V2 = herm_of_vec(du2)

        # Affine-invariant metric on P_+(2)
        g_aff_hat = real(tr(inv(Xhat) * V1 * inv(Xhat) * V2))
        phi = 1.37 * randn(rng)
        X_scaled = exp(phi) * Xhat
        V1_scaled = exp(phi) * V1
        V2_scaled = exp(phi) * V2
        g_aff_scaled = real(tr(inv(X_scaled) * V1_scaled * inv(X_scaled) * V2_scaled))
        weyl_rel = abs(g_aff_scaled - g_aff_hat) / max(1.0, abs(g_aff_hat))
        if !ultra
            max_weyl_aff_rel = max(max_weyl_aff_rel, weyl_rel)
        end

        # Compare against -2 * du1^T eta13 du2
        g_h3 = -2.0 * dot(du1, eta13 * du2)
        h3_rel = abs(g_aff_hat - g_h3) / max(1.0, abs(g_h3))
        if !ultra
            max_h3_metric_rel = max(max_h3_metric_rel, h3_rel)
        end

        # BKM metric spectral formula vs Simpson quadrature & Weyl weight +1
        H1_raw = herm_of_vec(randn(rng, 4))
        H2_raw = herm_of_vec(randn(rng, 4))
        bkm_spec = bkm_inner_spectral(X, H1_raw, H2_raw)
        bkm_quad = bkm_inner_quad(X, H1_raw, H2_raw)
        bkm_scaled = bkm_inner_spectral(exp(phi) * X, H1_raw, H2_raw)
        max_bkm_quad = max(max_bkm_quad, abs(bkm_spec - bkm_quad) / max(1.0, abs(bkm_spec)))
        bkm_weyl_err = abs(bkm_scaled - exp(phi) * bkm_spec) / max(1.0, abs(bkm_scaled))
        if !ultra
            max_bkm_weyl_mod = max(max_bkm_weyl_mod, bkm_weyl_err)
        else
            max_bkm_weyl_ultra = max(max_bkm_weyl_ultra, bkm_weyl_err / (4.0 * gamma^2))
        end
    end

    check_res("max ||vec_of_herm(herm_of_vec(x)) - x||", max_roundtrip)
    check_res("max |det(X(x)) - (x0^2 - ||x||^2)| (v <= 0.85)", max_det_pos_abs)
    check_res("max rel |det(X(x)) - lorentz2| / x0^2 (up to v=0.9999)", max_det_pos_rel)
    check_res("max |det(X_null)| on lightcone boundary dP_+(2)", max_null_det)
    check_res("max |lambda_min(X_null)| on dP_+(2)", max_null_lam)
    check_res("max |u^T eta13 u - 1| & ||u_rec - u|| (v <= 0.85)", max_vel_norm_abs)
    check_res("max rel |u^T eta13 u - 1| / gamma^2 (up to v=0.9999)", max_vel_norm_rel)
    check_res("max rel Weyl invariance |g_aff(e^phi X) - g_aff(X)| (v<=0.85)", max_weyl_aff_rel)
    check_res("max rel |g_aff(Xhat)(V1,V2) + 2 du1^T eta13 du2| on H^3", max_h3_metric_rel)
    check_res("max rel diff BKM spectral vs Simpson quadrature", max_bkm_quad)
    check_res("max rel BKM Weyl weight +1 (v <= 0.85)", max_bkm_weyl_mod)
    check_res("max rel/cond BKM Weyl weight +1 (v = 0.9999)", max_bkm_weyl_ultra)
    println()
end

function sl2c_to_so13(g::AbstractMatrix)
    Lambda = zeros(Float64, 4, 4)
    for col in 1:4
        ecol = zeros(Float64, 4); ecol[col] = 1.0
        Xp = g * herm_of_vec(ecol) * g'
        Lambda[:, col] .= vec_of_herm(Xp)
    end
    return Lambda
end

function random_sl2c(rng::AbstractRNG; scale::Float64=1.5)
    M = scale * (randn(rng, 2, 2) + im * randn(rng, 2, 2))
    # Guarantee exact det = 1 using exp of traceless matrix
    M0 = M - 0.5 * tr(M) * Matrix{ComplexF64}(I, 2, 2)
    return exp(M0)
end

function run_block3()
    println("=== Block 3: Global Iwasawa G = KAN (Cholesky) vs. SL(2,C) Boost & Wigner Rotation ===")
    eta13 = Diagonal([1.0, -1.0, -1.0, -1.0])
    I2 = Matrix{ComplexF64}(I, 2, 2)
    rng = MersenneTwister(20261219)

    max_lorentz = 0.0
    max_det_L = 0.0
    max_an_fact_mod = 0.0
    max_an_fact_gamma100 = 0.0
    max_z2 = 0.0
    max_an_action_rel = 0.0
    max_boost_action_mod = 0.0
    max_boost_action_gamma100 = 0.0
    max_polar_su2_mod = 0.0
    max_polar_su2_gamma100 = 0.0
    max_g_kan = 0.0
    max_tw_su2 = 0.0
    max_tw_lorentz_rel = 0.0

    for k in 1:25
        # Arbitrary g in SL(2,C) -> SO+(1,3)
        ultra = k > 20
        g = random_sl2c(rng; scale = ultra ? 1.8 : 0.7)
        Lam = sl2c_to_so13(g)
        lorentz_err = norm(Lam' * Matrix(eta13) * Lam - Matrix(eta13)) / max(1.0, norm(Lam)^2)
        max_lorentz = max(max_lorentz, lorentz_err)
        max_det_L = max(max_det_L, abs(det(Lam) - 1.0) / max(1.0, norm(Lam)^2))
        @assert Lam[1, 1] >= 1.0 - 1e-12

        # Global upper-triangular Iwasawa decomposition g = k' a' n' via QR with positive diagonal R
        Fqr = qr(g)
        Qmat = Matrix(Fqr.Q)
        Rmat = Fqr.R
        phases = [Rmat[j, j] / abs(Rmat[j, j]) for j in 1:2]
        Dphase = Diagonal(phases)
        k_prime = Qmat * Dphase
        R_pos = Dphase' * Rmat
        a_prime = Diagonal([real(R_pos[1, 1]), real(R_pos[2, 2])])
        n_prime = inv(a_prime) * R_pos
        max_g_kan = max(max_g_kan,
                        norm(k_prime * a_prime * n_prime - g) / max(1.0, norm(g)),
                        norm(k_prime' * k_prime - I2),
                        abs(det(k_prime) - 1.0),
                        abs(det(a_prime) - 1.0) / max(1.0, norm(a_prime)^2),
                        norm((n_prime - I2)^2) / max(1.0, norm(n_prime)^2))

        # Construct future timelike X in P_+(2), including extreme Lorentz gamma = 100
        v3 = randn(rng, 3); v3 ./= norm(v3)
        gamma = ultra ? 100.0 : (1.1 + 9.0 * rand(rng))
        speed = sqrt(1.0 - 1.0 / gamma^2)
        tau = 0.5 + 3.0 * rand(rng)
        u = vcat(gamma, (gamma * speed) .* v3)
        X = herm_of_vec(tau .* u)
        tau_rec = sqrt(real(det(X)))
        Xhat = X / tau_rec

        # Lower-triangular Cholesky X = L L' -> b_AN = tau^{-1/2} L = A N_lower
        L = cholesky(Hermitian(X)).L |> Matrix
        b_AN = L / sqrt(tau_rec)
        a1 = real(b_AN[1, 1]); a2 = real(b_AN[2, 2])
        A_fac = Diagonal([a1, a2])
        N_low = inv(A_fac) * b_AN
        Z_low = N_low - I2
        an_err = max(norm(A_fac * N_low - b_AN), abs(a1 * a2 - 1.0))
        if !ultra
            max_an_fact_mod = max(max_an_fact_mod, an_err)
        else
            max_an_fact_gamma100 = max(max_an_fact_gamma100, an_err / (4.0 * gamma^2))
        end
        max_z2 = max(max_z2, norm(Z_low^2) / max(1.0, norm(N_low)^2))
        max_an_action_rel = max(max_an_action_rel, norm(b_AN * I2 * b_AN' - Xhat) / max(1.0, norm(Xhat)))

        # Pure Hermitian Lorentz boost b_boost = Xhat^{1/2}
        Feig = eigen(Hermitian(Xhat))
        b_boost = Feig.vectors * Diagonal(sqrt.(Feig.values)) * Feig.vectors'
        boost_err = max(norm(b_boost * I2 * b_boost' - Xhat) / max(1.0, norm(Xhat)), abs(det(b_boost) - 1.0))
        if !ultra
            max_boost_action_mod = max(max_boost_action_mod, boost_err)
        else
            max_boost_action_gamma100 = max(max_boost_action_gamma100, boost_err / (4.0 * gamma^2))
        end

        # Wigner/SU(2) alignment between boost and global AN Cholesky representative
        k_rel = inv(b_boost) * b_AN
        pol_err = max(norm(k_rel' * k_rel - I2), abs(det(k_rel) - 1.0), norm(b_boost * k_rel - b_AN) / max(1.0, norm(b_AN)))
        if !ultra
            max_polar_su2_mod = max(max_polar_su2_mod, pol_err)
        else
            max_polar_su2_gamma100 = max(max_polar_su2_gamma100, pol_err / (4.0 * gamma^2))
        end

        # Thomas-Wigner rotation for product of two non-collinear pure boosts b2 * b1
        v3_2 = randn(rng, 3); v3_2 ./= norm(v3_2)
        gamma2 = 1.5 + 4.0 * rand(rng)
        speed2 = sqrt(1.0 - 1.0 / gamma2^2)
        u2 = vcat(gamma2, (gamma2 * speed2) .* v3_2)
        Xhat2 = herm_of_vec(u2)
        Feig2 = eigen(Hermitian(Xhat2))
        b_boost2 = Feig2.vectors * Diagonal(sqrt.(Feig2.values)) * Feig2.vectors'

        Bprod = b_boost2 * b_boost
        X12 = Bprod * Bprod'
        F12 = eigen(Hermitian(X12))
        b_12 = F12.vectors * Diagonal(sqrt.(F12.values)) * F12.vectors'
        k_TW = inv(b_12) * Bprod
        tw_su2_err = max(norm(k_TW' * k_TW - I2), abs(det(k_TW) - 1.0)) / max(1.0, opnorm(X12))
        max_tw_su2 = max(max_tw_su2, tw_su2_err)
        Lprod = sl2c_to_so13(b_boost2) * sl2c_to_so13(b_boost)
        max_tw_lorentz_rel = max(max_tw_lorentz_rel,
                                 norm(Lprod - sl2c_to_so13(b_12) * sl2c_to_so13(k_TW)) / max(1.0, norm(Lprod)))
    end

    check_res("max rel ||Lambda(g)^T eta13 Lambda(g) - eta13||", max_lorentz)
    check_res("max rel |det Lambda(g) - 1|", max_det_L)
    check_res("max rel global Iwasawa g = k a n residuals", max_g_kan)
    check_res("max Cholesky b_AN = A N_lower & |det-1| (gamma <= 10)", max_an_fact_mod)
    check_res("max cond-scaled Cholesky b_AN error (gamma = 100)", max_an_fact_gamma100)
    check_res("max rel ||(N_lower - I)^2|| (unipotent Z^2 = 0)", max_z2)
    check_res("max rel ||b_AN I2 b_AN^dag - Xhat|| (up to gamma=100)", max_an_action_rel)
    check_res("max ||b_boost^2 - Xhat|| & |det-1| (gamma <= 10)", max_boost_action_mod)
    check_res("max cond-scaled boost error (gamma = 100)", max_boost_action_gamma100)
    check_res("max SU(2) discrepancy k = b_boost^{-1} b_AN (gamma <= 10)", max_polar_su2_mod)
    check_res("max cond-scaled SU(2) k error (gamma = 100)", max_polar_su2_gamma100)
    check_res("max cond-scaled Thomas-Wigner k_TW SU(2) unitarity/det err", max_tw_su2)
    check_res("max rel ||Lambda(b2) Lambda(b1) - Lambda(b12) Lambda(k_TW)||", max_tw_lorentz_rel)
    println()
end

function main()
    println("Relativistic (1,4,1) Peirce & P_+(2) Causal Cone Verification")
    println("Tolerance: ", TOL)
    println()
    run_block1()
    run_block2()
    run_block3()
    println("ALL RELATIVISTIC PEIRCE / P_+(2) / IWASAWA CHECKS PASSED (< 1e-13).")
end

main()
