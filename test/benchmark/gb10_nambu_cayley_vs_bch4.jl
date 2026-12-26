# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using Printf
using CUDA
using NuclearV2
using NuclearV2.TriaxialNL3RHB
using NuclearV2.CoordinateFreeMetriplecticSouriau
using NuclearV2.TwistedOrbitsFiveGradedConnection
using NuclearV2.ChiralDropletLaxGrassmannianBridge: bch4_mcweeny_step, mcweeny_purify
using NuclearV2.Ozaki2
using NuclearV2.CayleyIMSRG2: ozaki2_complex_mul

@inline _comm_oz(A, B) = ozaki2_complex_mul(A, B; use_ozaki2=true) .- ozaki2_complex_mul(B, A; use_ozaki2=true)

function _run_bch4_mcweeny_tc(P0::Matrix{ComplexF64}, H::Matrix{ComplexF64}; gamma::Float64=1.5, max_iters::Int=40, passes::Int=2, tol::Float64=1e-6)
    P = copy(P0)
    E0 = real(tr(ozaki2_complex_mul(P, H; use_ozaki2=true)))
    c0 = norm(_comm_oz(P, H))
    t0 = time_ns()
    iters = 0
    for k in 1:max_iters
        norm(_comm_oz(P, H)) < tol && break
        P = bch4_mcweeny_step(P, H, gamma; passes=passes, use_ozaki2=true).P
        iters = k
    end
    CUDA.synchronize()
    wall_ms = (time_ns() - t0) / 1e6
    return (
        method="BCH-4+McW(2) TC",
        iters=iters, wall_ms=wall_ms, c0=c0, cf=norm(_comm_oz(P, H)),
        dE=real(tr(ozaki2_complex_mul(P, H; use_ozaki2=true))) - E0,
        idem_err=norm(ozaki2_complex_mul(P, P; use_ozaki2=true) .- P),
        tr_drift=abs(real(tr(P) - tr(P0))),
    )
end

function _run_cayley_tc(P0::Matrix{ComplexF64}, H::Matrix{ComplexF64}; gamma::Float64=1.5, max_iters::Int=40, tol::Float64=1e-6)
    P = copy(P0)
    E0 = real(tr(ozaki2_complex_mul(P, H; use_ozaki2=true)))
    c0 = norm(_comm_oz(P, H))
    t0 = time_ns()
    iters = 0
    for k in 1:max_iters
        Ω = _comm_oz(P, H)
        norm(Ω) < tol && break
        U = cayley_unitary(gamma .* Ω; use_ozaki2=true, tol=1e-13, maxiter=80)
        Pn = ozaki2_complex_mul(ozaki2_complex_mul(U, P; use_ozaki2=true), Matrix(U'); use_ozaki2=true)
        P = 0.5 .* (Pn .+ Pn')
        iters = k
    end
    CUDA.synchronize()
    wall_ms = (time_ns() - t0) / 1e6
    return (
        method="Cayley (GB10-TC)",
        iters=iters, wall_ms=wall_ms, c0=c0, cf=norm(_comm_oz(P, H)),
        dE=real(tr(ozaki2_complex_mul(P, H; use_ozaki2=true))) - E0,
        idem_err=norm(ozaki2_complex_mul(P, P; use_ozaki2=true) .- P),
        tr_drift=abs(real(tr(P) - tr(P0))),
    )
end

function _run_hybrid_tc(P0::Matrix{ComplexF64}, H::Matrix{ComplexF64}; gamma::Float64=1.5, bch_iters::Int=25, max_iters::Int=60, passes::Int=2, tol::Float64=1e-6)
    P = copy(P0)
    E0 = real(tr(ozaki2_complex_mul(P, H; use_ozaki2=true)))
    c0 = norm(_comm_oz(P, H))
    G_prev = nothing
    R_prev = nothing
    t0 = time_ns()
    iters = 0
    for k in 1:max_iters
        Ω = _comm_oz(P, H)
        norm(Ω) < tol && break
        if k <= bch_iters
            P = bch4_mcweeny_step(P, H, gamma; passes=passes, use_ozaki2=true).P
        else
            E_cur = real(tr(ozaki2_complex_mul(P, H; use_ozaki2=true)))
            R = gamma .* _comm_oz(Ω, P)
            G = P .+ R
            Pm = if G_prev !== nothing
                dR = R .- R_prev
                denom = real(tr(dR' * dR))
                alpha = denom > 1e-24 ? clamp(real(tr(R' * dR)) / denom, -2.0, 2.0) : 0.0
                (1.0 - alpha) .* G .+ alpha .* G_prev
            else
                G
            end
            P_cand = mcweeny_purify(Pm; passes=passes, use_ozaki2=true)
            if real(tr(ozaki2_complex_mul(P_cand, H; use_ozaki2=true))) <= E_cur + 1e-12
                G_prev = G
                R_prev = R
                P = P_cand
            else
                G_prev = nothing
                R_prev = nothing
                P = bch4_mcweeny_step(P, H, gamma; passes=passes, use_ozaki2=true).P
            end
        end
        iters = k
    end
    CUDA.synchronize()
    wall_ms = (time_ns() - t0) / 1e6
    return (
        method="Hybrid BCH4->And1",
        iters=iters, wall_ms=wall_ms, c0=c0, cf=norm(_comm_oz(P, H)),
        dE=real(tr(ozaki2_complex_mul(P, H; use_ozaki2=true))) - E0,
        idem_err=norm(ozaki2_complex_mul(P, P; use_ozaki2=true) .- P),
        tr_drift=abs(real(tr(P) - tr(P0))),
    )
end

@testset "GB10 Ozaki-II TensorCore Live 64Ge Nambu Benchmark" begin
    @test CUDA.functional()
    @test Ozaki2.gpu_available()
    @test Ozaki2.AutoBackend().min_dim == 64

    # Warm up GB10 INT8 TensorCore kernel & cuBLAS handle at N=64 complex (128 real)
    W64 = Matrix{ComplexF64}(I, 64, 64)
    _ = ozaki2_complex_mul(W64, W64; use_ozaki2=true)
    CUDA.synchronize()

    sol = solve_triaxial_3d_nl3_tmr(
        "64Ge_triax30", 32, 32;
        beta_target=0.22, gamma_deg_target=30.0, C2=0.001,
        N_sh=5, N_B=16, N_1d=20, include_uehling=true,
        use_gpu=false, max_iter=350,
    )
    @test sol.converged

    println("\n=== GB10 TENSORCORE LIVE 64Ge NAMBU BENCHMARK (AutoBackend: num_moduli=16, min_dim=128) ===")
    @printf("%4s | %-18s | %5s | %8s | %10s -> %9s | %10s | %9s | %9s\n",
            "Dim", "Method", "Iters", "Wall(ms)", "||[P,H]||0", "||[P,H]||f", "dE", "idem_err", "tr_drift")
    println("-"^112)

    for m_blk in (2, 4, 8)
        emb = build_nambu_embedding_from_triaxial_rhb(sol; max_modes_per_block=m_blk)
        H_raw = emb.H_nambu
        N_dim = size(H_raw, 1)
        H = 0.5 .* (H_raw .+ H_raw') ./ max(1.0, norm(H_raw))
        rank_p = N_dim ÷ 2
        P_diag = zeros(ComplexF64, N_dim, N_dim)
        for i in 1:rank_p
            P_diag[i, i] = 1.0
        end
        U0 = cayley_unitary(0.35im .* H; use_ozaki2=true)
        P_init = ozaki2_complex_mul(ozaki2_complex_mul(U0, P_diag; use_ozaki2=true), Matrix(U0'); use_ozaki2=true)
        P_init = 0.5 .* (P_init .+ P_init')

        gamma = 1.5
        r_bm  = _run_bch4_mcweeny_tc(P_init, H; gamma=gamma, max_iters=40, passes=2, tol=1e-6)
        r_cay = _run_cayley_tc(P_init, H; gamma=gamma, max_iters=40, tol=1e-6)
        r_hyb = _run_hybrid_tc(P_init, H; gamma=gamma, bch_iters=25, max_iters=60, passes=2, tol=1e-6)

        for r in (r_bm, r_cay, r_hyb)
            @printf("%4d | %-18s | %5d | %8.2f | %10.3e -> %9.3e | %10.3e | %9.2e | %9.2e\n",
                    N_dim, r.method, r.iters, r.wall_ms, r.c0, r.cf, r.dE, r.idem_err, r.tr_drift)
            @test r.dE < -5.0
            @test r.idem_err < 1e-12
            @test r.tr_drift < 1e-10
        end
        println("-"^112)
    end
end
