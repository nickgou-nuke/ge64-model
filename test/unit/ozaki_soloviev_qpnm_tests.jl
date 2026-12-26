using Test
using LinearAlgebra
using Random
using NuclearV2
using NuclearV2.OzakiSolovievQPNM

@testset "OzakiSolovievQPNM unit tests" begin
    rng = MersenneTwister(20261223)
    N_qp = 8
    N_ph = 4
    qp_energies = 1.0 .+ 0.25 .* collect(1:N_qp)
    phonon_omega = [0.8, 1.3, 2.1, 3.0]
    G0 = randn(rng, N_qp, N_qp)
    Gamma = 0.5 .* (G0 .+ G0')
    X_amp = randn(rng, N_qp, N_qp, N_ph)
    Y_amp = 0.1 .* randn(rng, N_qp, N_qp, N_ph)

    H_smmla = build_qpnm_secular_matrix_ozaki(qp_energies, phonon_omega, Gamma, X_amp, Y_amp; backend=:smmla)
    H_crt   = build_qpnm_secular_matrix_ozaki(qp_energies, phonon_omega, Gamma, X_amp, Y_amp; backend=:cpu_crt)

    setprecision(BigFloat, 256) do
        W_3d = permutedims(BigFloat.(X_amp) .+ BigFloat.(Y_amp), (1, 3, 2))
        W_ph = reshape(W_3d, N_qp, N_qp * N_ph)
        H_inter_ref = Float64.(BigFloat.(Gamma) * W_ph)
        H_block_smmla = H_smmla[1:N_qp, (N_qp + 1):end]
        H_block_crt   = H_crt[1:N_qp, (N_qp + 1):end]
        @test norm(H_block_smmla - H_inter_ref) / norm(H_inter_ref) < 1e-13
        @test norm(H_block_crt - H_inter_ref) / norm(H_inter_ref) < 1e-13
    end

    @test issymmetric(H_smmla)
    evals, evecs = solve_soloviev_phonons(H_smmla)
    @test length(evals) == N_qp + N_qp * N_ph
    @test issorted(evals)
    @test norm(H_smmla * evecs - evecs * Diagonal(evals)) / norm(H_smmla) < 1e-12
end
