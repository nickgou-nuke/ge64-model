# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using Printf
using CUDA
using NuclearV2
using NuclearV2.TriaxialNL3RHB
using NuclearV2.CoordinateFreeMetriplecticSouriau
using NuclearV2.Ozaki2
using NuclearV2.Ozaki2.Ozaki2CRT: doubled_real_embed, doubled_real_extract

"""
Pre-allocated GPU-resident doubled-real workspace (`2N × 2N` `CuMatrix{Float64}`)
for zero-copy, zero-allocation GB10 Ozaki-II INT8 TensorCore flows on unified memory.
"""
mutable struct Ozaki2ResidentWorkspace
    n2::Int
    num_moduli::Int
    P::CuMatrix{Float64}
    H::CuMatrix{Float64}
    Id::CuMatrix{Float64}
    Ω::CuMatrix{Float64}
    c1::CuMatrix{Float64}
    c2::CuMatrix{Float64}
    c3::CuMatrix{Float64}
    c4::CuMatrix{Float64}
    P_bch::CuMatrix{Float64}
    P2::CuMatrix{Float64}
    P3::CuMatrix{Float64}
    M_minus::CuMatrix{Float64}
    M_plus::CuMatrix{Float64}
    X::CuMatrix{Float64}
    MX::CuMatrix{Float64}
    R::CuMatrix{Float64}
    X_next::CuMatrix{Float64}
    U::CuMatrix{Float64}
    UP::CuMatrix{Float64}
end

function Ozaki2ResidentWorkspace(n_cplx::Int; num_moduli::Int=16)
    n2 = 2 * n_cplx
    z() = CUDA.zeros(Float64, n2, n2)
    Id_cpu = Matrix{Float64}(I, n2, n2)
    return Ozaki2ResidentWorkspace(
        n2, num_moduli,
        z(), z(), CuMatrix{Float64}(Id_cpu),
        z(), z(), z(), z(), z(),
        z(), z(), z(),
        z(), z(), z(), z(), z(), z(),
        z(), z(),
    )
end

@inline function _tc_mul!(ws::Ozaki2ResidentWorkspace, C::CuMatrix{Float64}, A::CuMatrix{Float64}, B::CuMatrix{Float64})
    Ozaki2.Ozaki2CRT.crt_dgemm!(C, A, B; num_moduli=ws.num_moduli)
end

@inline function _tc_comm!(ws::Ozaki2ResidentWorkspace, out::CuMatrix{Float64}, A::CuMatrix{Float64}, B::CuMatrix{Float64})
    _tc_mul!(ws, out, A, B)
    _tc_mul!(ws, ws.P2, B, A)
    out .-= ws.P2
    return out
end

function _tc_mcweeny!(ws::Ozaki2ResidentWorkspace, P::CuMatrix{Float64}; passes::Int=2)
    for _ in 1:passes
        _tc_mul!(ws, ws.P2, P, P)
        _tc_mul!(ws, ws.P3, ws.P2, P)
        @. P = 3.0 * ws.P2 - 2.0 * ws.P3
    end
    # Symmetrize real doubled matrix P ← 0.5 * (P + Pᵀ)
    ws.P2 .= transpose(P)
    @. P = 0.5 * (P + ws.P2)
    return P
end

function run_bch4_mcweeny_resident!(ws::Ozaki2ResidentWorkspace, P0_c::Matrix{ComplexF64}, H_c::Matrix{ComplexF64};
                                    gamma::Float64=1.5, n_steps::Int=40, passes::Int=2)
    copyto!(ws.P, doubled_real_embed(P0_c))
    copyto!(ws.H, doubled_real_embed(H_c))
    E0 = real(tr(P0_c * H_c))
    tr0 = real(tr(P0_c))
    CUDA.synchronize()

    g2 = 0.5 * gamma^2
    g3 = (gamma^3) / 6.0
    g4 = (gamma^4) / 24.0

    t0 = time_ns()
    for _ in 1:n_steps
        _tc_comm!(ws, ws.Ω, ws.P, ws.H)
        _tc_comm!(ws, ws.c1, ws.Ω, ws.P)
        _tc_comm!(ws, ws.c2, ws.Ω, ws.c1)
        _tc_comm!(ws, ws.c3, ws.Ω, ws.c2)
        _tc_comm!(ws, ws.c4, ws.Ω, ws.c3)
        @. ws.P = ws.P + gamma * ws.c1 + g2 * ws.c2 + g3 * ws.c3 + g4 * ws.c4
        ws.P2 .= transpose(ws.P)
        @. ws.P = 0.5 * (ws.P + ws.P2)
        _tc_mcweeny!(ws, ws.P; passes=passes)
    end
    CUDA.synchronize()
    wall_ms = (time_ns() - t0) / 1e6

    Pf = doubled_real_extract(Array(ws.P))
    return (
        method="BCH4+McW(2) RES",
        iters=n_steps,
        wall_ms=wall_ms,
        dE=real(tr(Pf * H_c)) - E0,
        idem_err=norm(Pf * Pf .- Pf),
        tr_drift=abs(real(tr(Pf)) - tr0),
    )
end

function run_cayley_resident!(ws::Ozaki2ResidentWorkspace, P0_c::Matrix{ComplexF64}, H_c::Matrix{ComplexF64};
                              gamma::Float64=1.5, n_steps::Int=40, ns_iters::Int=5)
    copyto!(ws.P, doubled_real_embed(P0_c))
    copyto!(ws.H, doubled_real_embed(H_c))
    E0 = real(tr(P0_c * H_c))
    tr0 = real(tr(P0_c))
    CUDA.synchronize()

    α = 0.5 * gamma
    t0 = time_ns()
    for _ in 1:n_steps
        _tc_comm!(ws, ws.Ω, ws.P, ws.H)
        @. ws.M_minus = ws.Id - α * ws.Ω
        @. ws.M_plus  = ws.Id + α * ws.Ω
        # Newton-Schulz inversion: X_{k+1} = X_k (2I - M_minus X_k)
        copyto!(ws.X, ws.M_plus)
        for _ in 1:ns_iters
            _tc_mul!(ws, ws.MX, ws.M_minus, ws.X)
            @. ws.R = 2.0 * ws.Id - ws.MX
            _tc_mul!(ws, ws.X_next, ws.X, ws.R)
            ws.X, ws.X_next = ws.X_next, ws.X
        end
        _tc_mul!(ws, ws.U, ws.X, ws.M_plus)
        # P ← U P Uᵀ (since U is real-orthogonal doubled representation of unitary)
        _tc_mul!(ws, ws.UP, ws.U, ws.P)
        ws.P2 .= transpose(ws.U)
        _tc_mul!(ws, ws.P, ws.UP, ws.P2)
        ws.P2 .= transpose(ws.P)
        @. ws.P = 0.5 * (ws.P + ws.P2)
    end
    CUDA.synchronize()
    wall_ms = (time_ns() - t0) / 1e6

    Pf = doubled_real_extract(Array(ws.P))
    return (
        method="Cayley RES (NS5)",
        iters=n_steps,
        wall_ms=wall_ms,
        dE=real(tr(Pf * H_c)) - E0,
        idem_err=norm(Pf * Pf .- Pf),
        tr_drift=abs(real(tr(Pf)) - tr0),
    )
end

@testset "GB10 Zero-Copy Resident Ozaki2Workspace Live 64Ge Benchmark" begin
    @test CUDA.functional()
    @test Ozaki2.gpu_available()

    sol = solve_triaxial_3d_nl3_tmr(
        "64Ge_triax30", 32, 32;
        beta_target=0.22, gamma_deg_target=30.0, C2=0.001,
        N_sh=5, N_B=16, N_1d=20, include_uehling=true,
        use_gpu=false, max_iter=350,
    )
    @test sol.converged

    println("\n=== GB10 ZERO-COPY RESIDENT WORKSPACE BENCHMARK (40 steps, num_moduli=16, NO per-call alloc/sync) ===")
    @printf("%4s | %-18s | %5s | %8s | %10s | %9s | %9s\n",
            "Dim", "Method", "Iters", "Wall(ms)", "dE", "idem_err", "tr_drift")
    println("-"^84)

    for m_blk in (2, 4, 8)
        emb = build_nambu_embedding_from_triaxial_rhb(sol; max_modes_per_block=m_blk)
        H_raw = emb.H_nambu
        N_dim = size(H_raw, 1)
        H = 0.5 .* (H_raw .+ H_raw') ./ max(1.0, norm(H_raw))
        P_diag = zeros(ComplexF64, N_dim, N_dim)
        for i in 1:(N_dim ÷ 2)
            P_diag[i, i] = 1.0
        end
        A_sk = 0.35im .* H
        U0 = (I - 0.5 .* A_sk) \ (I + 0.5 .* A_sk)
        P_init = U0 * P_diag * U0'
        P_init = 0.5 .* (P_init .+ P_init')

        ws = Ozaki2ResidentWorkspace(N_dim; num_moduli=16)
        # Warm-up 1 step of each so cuBLAS handles & kernels are hot
        _ = run_bch4_mcweeny_resident!(ws, P_init, H; gamma=1.5, n_steps=1, passes=2)
        _ = run_cayley_resident!(ws, P_init, H; gamma=1.5, n_steps=1, ns_iters=5)

        r_bm = run_bch4_mcweeny_resident!(ws, P_init, H; gamma=1.5, n_steps=40, passes=2)
        r_cy = run_cayley_resident!(ws, P_init, H; gamma=1.5, n_steps=40, ns_iters=5)

        for r in (r_bm, r_cy)
            @printf("%4d | %-18s | %5d | %8.2f | %10.3e | %9.2e | %9.2e\n",
                    N_dim, r.method, r.iters, r.wall_ms, r.dE, r.idem_err, r.tr_drift)
            @test r.dE < -5.0
            @test r.idem_err < 1e-12
            @test r.tr_drift < 1e-10
        end
        println("-"^84)
    end
end
