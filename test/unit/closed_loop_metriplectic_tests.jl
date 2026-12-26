using Test
using LinearAlgebra
using Random

include("../../src/Algebra/ClosedLoopMetriplectic.jl")
using .ClosedLoopMetriplectic

@testset "ClosedLoopMetriplectic 4-Step Engine" begin
    rng = MersenneTwister(2026)
    n = 4
    N = 2 * n
    # Split Krein involution K = diag(I_n, -I_n)
    K = Diagonal(vcat(ones(Float64, n), -ones(Float64, n))) |> Matrix{ComplexF64}
    @test K * K ≈ I

    # Initial K-commuting projector R0 (half-filled particle + hole sheets)
    U_p = qr(randn(rng, ComplexF64, n, n)).Q |> Matrix
    U_h = qr(randn(rng, ComplexF64, n, n)).Q |> Matrix
    P_p = U_p[:, 1:2] * U_p[:, 1:2]'
    P_h = U_h[:, 1:2] * U_h[:, 1:2]'
    R0 = zeros(ComplexF64, N, N)
    R0[1:n, 1:n] .= P_p
    R0[(n + 1):N, (n + 1):N] .= P_h
    @test norm(R0 * R0 - R0) < 1e-13
    @test norm(R0 * K - K * R0) < 1e-13

    # Step 1: Maurer-Cartan & QGT uncertainty bound det(g) >= 0.25 * |omega|^2
    X1 = randn(rng, ComplexF64, n, n); X1 = X1 - X1'
    X2 = randn(rng, ComplexF64, n, n); X2 = X2 - X2'
    G1 = zeros(ComplexF64, N, N); G1[1:n, 1:n] .= X1
    G2 = zeros(ComplexF64, N, N); G2[1:n, 1:n] .= X2
    dR1 = G1 * R0 - R0 * G1
    dR2 = G2 * R0 - R0 * G2
    qgt = maurer_cartan_qgt(R0, [dR1, dR2])
    @test isapprox(qgt.g_metric, transpose(qgt.g_metric); atol=1e-12)
    @test isapprox(qgt.omega_berry, -transpose(qgt.omega_berry); atol=1e-12)
    @test det(qgt.g_metric) + 1e-12 >= 0.25 * (qgt.omega_berry[1, 2]^2)

    # Steps 2 & 3: Krein-self-adjoint metric step -> Krein-skew & K-commuting rotor
    H_raw = randn(rng, ComplexF64, N, N)
    H_raw = 0.5 .* (H_raw .+ krein_adjoint(K, H_raw))
    Or = omega_rot(R0, -H_raw)
    @test norm(krein_adjoint(K, Or) + Or) < 1e-12
    Os = omega_safe(K, Or)
    @test norm(krein_adjoint(K, Os) + Os) < 1e-12
    @test norm(Os * K - K * Os) < 1e-12

    # Step 4a: Separate Dirac-sea protection (K_sea = K) preserves [R, K_sea] = 0
    H_herm = zeros(ComplexF64, N, N)
    A_p = randn(rng, ComplexF64, n, n); H_herm[1:n, 1:n] .= 0.5 .* (A_p .+ A_p')
    A_h = randn(rng, ComplexF64, n, n); H_herm[(n + 1):N, (n + 1):N] .= 0.5 .* (A_h .+ A_h')

    res_sea = run_closed_loop_metriplectic(R0, H_herm, K; K_sea=K, tau0=0.8, max_iter=150, tol=1e-9)
    @test res_sea.max_idem_err < 1e-12
    @test res_sea.max_sea_err < 1e-12
    @test res_sea.energies[end] < res_sea.energies[1]
    @test all(i -> res_sea.energies[i + 1] <= res_sea.energies[i] + 1e-11, 1:(length(res_sea.energies) - 1))

    # Step 4b: Valence Nambu pairing/mass P_+ M P_- (K_sea=nothing) MUST NOT be killed!
    # With K_nambu = I_N (Euclidean adjoint on valence Nambu sheet), off-diagonal Δ couples P_+ and P_-.
    K_euclid = Matrix{ComplexF64}(I, N, N)
    h_sp = diagm(0 => Float64[-1.2, -0.4, 0.4, 1.2])
    Delta_pair = ComplexF64[0 0.8 0 0; -0.8 0 0 0; 0 0 0 0.8; 0 0 -0.8 0]
    H_nambu = zeros(ComplexF64, N, N)
    H_nambu[1:n, 1:n] .= h_sp
    H_nambu[(n + 1):N, (n + 1):N] .= -transpose(h_sp)
    H_nambu[1:n, (n + 1):N] .= Delta_pair
    H_nambu[(n + 1):N, 1:n] .= Delta_pair'
    R0_diag = zeros(ComplexF64, N, N)
    R0_diag[1:2, 1:2] .= Matrix{ComplexF64}(I, 2, 2)
    R0_diag[(n + 3):N, (n + 3):N] .= Matrix{ComplexF64}(I, 2, 2)
    E_unpaired = real(tr(H_nambu * R0_diag))

    res_pair = run_closed_loop_metriplectic(R0_diag, H_nambu, K_euclid; K_sea=nothing, tau0=0.8, max_iter=200, tol=1e-9)
    @test res_pair.max_idem_err < 1e-12
    @test norm(res_pair.R[1:n, (n + 1):N]) > 0.1 # P_+ R P_- pairing activated!
    @test res_pair.energies[end] < E_unpaired - 0.1 # Pairing lowers energy below unpaired limit!
    @test all(i -> res_pair.energies[i + 1] <= res_pair.energies[i] + 1e-11, 1:(length(res_pair.energies) - 1))

    # Step 5: Twin-sheeted celestial sphere (CP1_+ U CP1_-) Majorana star evolution
    include("../../MajoranaQGTDiagnostics.jl")
    I_spin = 1.5
    d_spin = 4
    psi_p0 = ComplexF64[1.0, 0.2, 0.0, 0.0]; psi_p0 ./= norm(psi_p0)
    psi_m0 = ComplexF64[0.0, 0.0, 0.3, 1.0]; psi_m0 ./= norm(psi_m0)
    H_p = diagm(0 => Float64[-1.0, -0.3, 0.4, 1.1])
    H_m = diagm(0 => Float64[1.1, 0.4, -0.3, -1.0])
    # 5a: Massless uncoupled sheets (M = 0, K_sea = K_sheet) -> sheet populations stay (0.5, 0.5)
    K_sheet = Diagonal(vcat(ones(Float64, d_spin), -ones(Float64, d_spin))) |> Matrix{ComplexF64}
    H_massless = zeros(ComplexF64, 2 * d_spin, 2 * d_spin)
    H_massless[1:d_spin, 1:d_spin] .= H_p
    H_massless[(d_spin + 1):(2 * d_spin), (d_spin + 1):(2 * d_spin)] .= H_m
    tw0 = evolve_twin_celestial_stars(I_spin, psi_p0, psi_m0, H_massless, MajoranaQGTDiagnostics.majorana_stars; K_sea=K_sheet, n_steps=10, dt_unitary=0.1)
    @test tw0.max_idem_err < 1e-12
    @test all(p -> isapprox(p[1], 0.5; atol=1e-10) && isapprox(p[2], 0.5; atol=1e-10), tw0.sheet_pops)
    @test length(tw0.stars_plus[end].stars_S2) == 3
    @test length(tw0.stars_minus[end].stars_S2) == 3

    # 5b: Massive coupled twin sheets (P_+ M P_- != 0) -> active Zitterbewegung star trembling
    M_couple = 0.6 * Matrix{ComplexF64}(I, d_spin, d_spin)
    H_massive = copy(H_massless)
    H_massive[1:d_spin, (d_spin + 1):(2 * d_spin)] .= M_couple
    H_massive[(d_spin + 1):(2 * d_spin), 1:d_spin] .= M_couple'
    twM = evolve_twin_celestial_stars(I_spin, psi_p0, psi_m0, H_massive, MajoranaQGTDiagnostics.majorana_stars; n_steps=15, dt_unitary=0.2)
    @test twM.max_idem_err < 1e-12
    @test maximum(twM.zitter_mixing) > 0.1
    @test twM.stars_plus[end].stars_S2 != twM.stars_plus[1].stars_S2
    @test twM.stars_minus[end].stars_S2 != twM.stars_minus[1].stars_S2

    # Step 6: CPT symmetry diagnostics, antipodal star duality, and 2x block-size reduction
    T_op = time_reversal_spin_op(I_spin)
    @test norm(T_op * conj.(T_op) + Matrix{ComplexF64}(I, d_spin, d_spin)) < 1e-13 # T^2 = -1 for half-integer I=3/2

    # Build exact CPT-symmetric H_cpt = [H_p  M_asym; M_asym'  -T conj(H_p) T']
    M_asym = 0.4 .* T_op
    H_cpt = zeros(ComplexF64, 2 * d_spin, 2 * d_spin)
    H_cpt[1:d_spin, 1:d_spin] .= H_p
    H_cpt[(d_spin + 1):(2 * d_spin), (d_spin + 1):(2 * d_spin)] .= -T_op * conj.(H_p) * T_op'
    H_cpt[1:d_spin, (d_spin + 1):(2 * d_spin)] .= M_asym
    H_cpt[(d_spin + 1):(2 * d_spin), 1:d_spin] .= M_asym'
    chk = cpt_hamiltonian_check(H_cpt, T_op)
    @test chk.total_err < 1e-13

    # Antipodal star duality: psi_- = T * conj(psi_+) => stars_- == -stars_+
    red = evolve_cpt_reduced_sheet(I_spin, psi_p0, H_p, T_op, MajoranaQGTDiagnostics.majorana_stars; n_steps=12, dt_unitary=0.15)
    @test red.max_idem_err < 1e-12
    @test maximum(red.duality_res) < 1e-11
end
