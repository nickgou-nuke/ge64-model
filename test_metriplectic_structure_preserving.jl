#!/usr/bin/env julia
# Black-box acceptance & regression tests for R4:
#   ge64_metriplectic_hfb.jl (Structure-Preserving Lie-Algebraic Kubo-Mori Solver)
#
# Verifies:
# 1. Exact Majorana <-> Nambu bijection and Fermi-Dirac logit map R(K) invariants
#    without ad-hoc Hermiticity/PH projections across multiple N and large ||K||.
# 2. Real-Schur BKM mobility J_K self-adjointness, strict positivity, PH-odd closure,
#    and exact match with directional Frechet derivative of R(K).
# 3. run_metriplectic_relaxation! on synthetic multi-N mixed & near-pure states
#    (no clamping, no early break) and full 64Ge (N=44) Mode 1 & Mode 2.
# 4. Static audit of ge64_metriplectic_hfb.jl confirming removal of ad-hoc
#    projections, qr(U).Q, and eigenvalue-bound early-break/clamp guardrails.

using Test
using LinearAlgebra
using Printf
using Random

BLAS.set_num_threads(1)

include(joinpath(@__DIR__, "ge64_metriplectic_hfb.jl"))

function _majorana_ops(N::Int)
    I_N = Matrix{ComplexF64}(I, N, N)
    Z_N = zeros(ComplexF64, N, N)
    Omega_M = (1.0 / sqrt(2.0)) .* [I_N  1.0im .* I_N;
                                    I_N -1.0im .* I_N]
    SigX = [Z_N I_N; I_N Z_N]
    return Omega_M, SigX
end

function _fermi_sigma(x::Float64)
    if x >= 0.0
        return 1.0 / (1.0 + exp(-x))
    else
        ex = exp(x)
        return ex / (1.0 + ex)
    end
end

function _bkm_phi(a::Float64, b::Float64)
    if abs(a - b) < 1e-7
        m = 0.5 * (a + b)
        sm = _fermi_sigma(m)
        d1 = sm * (1.0 - sm)
        d2 = d1 * (1.0 - 2.0 * sm)
        # 2nd-order Taylor around midpoint m: sigma'(m) + (a-b)^2/24 * sigma'''(m)
        d3 = d1 * (1.0 - 6.0 * sm * (1.0 - sm))
        return d1 + ((a - b)^2 / 24.0) * d3
    else
        return (_fermi_sigma(a) - _fermi_sigma(b)) / (a - b)
    end
end

function _logit_nambu_from_skew(K::Matrix{Float64})
    M = size(K, 1)
    @assert iseven(M)
    N = div(M, 2)
    Omega_M, _ = _majorana_ops(N)
    F = schur(K)
    Q = F.vectors
    T = F.T
    G_schur = zeros(Float64, M, M)
    i = 1
    while i <= M
        if i < M && abs(T[i + 1, i]) > 1e-13
            # Standard 2x2 real Schur block [0 theta; -theta 0] (up to tiny diagonal/sign)
            theta = 0.5 * (T[i, i + 1] - T[i + 1, i])
            th = tanh(0.5 * theta)
            G_schur[i, i + 1] = th
            G_schur[i + 1, i] = -th
            i += 2
        else
            i += 1
        end
    end
    G = Q * G_schur * transpose(Q)
    G = 0.5 .* (G .- transpose(G))
    I2N = Matrix{ComplexF64}(I, M, M)
    R = 0.5 .* (I2N .+ Omega_M * (1.0im .* ComplexF64.(G)) * Omega_M')
    return R, F
end

function _bkm_mobility_schur(F::Schur{Float64, Matrix{Float64}}, X::Matrix{Float64})
    M = size(X, 1)
    Q = F.vectors
    T = F.T
    # Identify 2x2 blocks and 1x1 zero blocks in real Schur form
    blocks = Tuple{Int, Int, Float64}[]
    i = 1
    while i <= M
        if i < M && abs(T[i + 1, i]) > 1e-13
            theta = 0.5 * (T[i, i + 1] - T[i + 1, i])
            push!(blocks, (i, 2, theta))
            i += 2
        else
            push!(blocks, (i, 1, 0.0))
            i += 1
        end
    end
    Xt = transpose(Q) * X * Q
    Yt = zeros(Float64, M, M)
    for (i1, sz1, th1) in blocks
        for (i2, sz2, th2) in blocks
            if sz1 == 2 && sz2 == 2
                a = Xt[i1, i2]; b = Xt[i1, i2 + 1]
                c = Xt[i1 + 1, i2]; d = Xt[i1 + 1, i2 + 1]
                pp = _bkm_phi(th1, th2)
                pm = _bkm_phi(th1, -th2)
                Yt[i1, i2]         = 0.5 * (pp * (a + d) + pm * (a - d))
                Yt[i1, i2 + 1]     = 0.5 * (pp * (b - c) + pm * (b + c))
                Yt[i1 + 1, i2]     = 0.5 * (pp * (c - b) + pm * (c + b))
                Yt[i1 + 1, i2 + 1] = 0.5 * (pp * (a + d) - pm * (a - d))
            elseif sz1 == 2 && sz2 == 1
                p = _bkm_phi(th1, 0.0)
                Yt[i1, i2] = p * Xt[i1, i2]
                Yt[i1 + 1, i2] = p * Xt[i1 + 1, i2]
            elseif sz1 == 1 && sz2 == 2
                p = _bkm_phi(0.0, th2)
                Yt[i1, i2] = p * Xt[i1, i2]
                Yt[i1, i2 + 1] = p * Xt[i1, i2 + 1]
            else
                Yt[i1, i2] = 0.25 * Xt[i1, i2]
            end
        end
    end
    Y = Q * Yt * transpose(Q)
    return 0.5 .* (Y .- transpose(Y))
end

function _synthetic_peirce_system(N::Int)
    half = div(N, 2)
    P_f72 = zeros(Float64, N, N)
    P_fp = zeros(Float64, N, N)
    P_g92 = zeros(Float64, N, N)
    for i in 1:half
        P_fp[i, i] = 1.0
    end
    for i in (half + 1):N
        P_g92[i, i] = 1.0
    end
    P_even = copy(P_g92)
    P_odd = copy(P_fp)
    Jx = zeros(Float64, N, N)
    for i in 1:N
        Jx[i, i] = isodd(i) ? 0.5 : -0.5
    end
    I_N = Matrix{ComplexF64}(I, N, N)
    Rx = exp(-1.0im * Float64(pi) * ComplexF64.(Jx))
    P_sig_p = 0.5 .* (I_N .- 1.0im .* Rx)
    P_sig_m = 0.5 .* (I_N .+ 1.0im .* Rx)
    return NuclearPeirceSystem(P_f72, P_fp, P_g92, P_even, P_odd, P_sig_p, P_sig_m), Jx
end

function _strip_julia_comments(src::String)
    # Remove single-line # comments and triple-quoted docstrings for static code audit
    no_docs = replace(src, r"\"\"\"[\s\S]*?\"\"\"" => "")
    lines = String[]
    for ln in split(no_docs, '\n')
        idx = findfirst('#', ln)
        push!(lines, idx === nothing ? String(ln) : String(ln[1:prevind(ln, idx)]))
    end
    return join(lines, "\n")
end

function main()
    rng = MersenneTwister(20261219)

    @testset "R4: Structure-Preserving Lie-Algebraic Metriplectic HFB" begin
        @testset "1. Majorana <-> Nambu Bijection & Logit Map R(K) Invariants" begin
            for N in (2, 3, 5, 8)
                Omega_M, SigX = _majorana_ops(N)
                I2N = Matrix{ComplexF64}(I, 2 * N, 2 * N)
                @test norm(Omega_M' * Omega_M - I2N) < 1e-14
                @test norm(SigX * conj.(Omega_M) - Omega_M) < 1e-14

                for scale in (0.4, 3.0, 18.0)
                    M_raw = randn(rng, 2 * N, 2 * N)
                    K = scale * 0.5 .* (M_raw .- transpose(M_raw)) / max(1.0, opnorm(M_raw))

                    # Bijection so(2N, R) <-> k_PH
                    A = Omega_M * (1.0im .* ComplexF64.(K)) * Omega_M'
                    @test norm(A - A') < 1e-14
                    @test norm(SigX * conj.(A) * SigX + A) < 1e-14
                    B_rec = real.(-1.0im .* (Omega_M' * A * Omega_M))
                    @test norm(B_rec - K) < 1e-14

                    # Logit map R(K) invariants without projections
                    R, _ = _logit_nambu_from_skew(K)
                    @test norm(R - R') < 1e-14
                    @test norm(SigX * conj.(R) * SigX - (I2N - R)) < 1e-14
                    @test abs(real(tr(R)) - Float64(N)) < 1e-14
                    evs = real.(eigvals(Hermitian(R)))
                    @test all(0.0 .< evs .< 1.0)

                    if scale <= 3.0
                        R_exp = inv(I2N + exp(-A))
                        @test norm(R - R_exp) < 1e-13
                    end
                end
            end
        end

        @testset "2. Real-Schur BKM Mobility J_K Properties" begin
            for N in (2, 4, 6)
                Omega_M, SigX = _majorana_ops(N)
                M_raw = randn(rng, 2 * N, 2 * N)
                K = 2.0 * 0.5 .* (M_raw .- transpose(M_raw)) / max(1.0, opnorm(M_raw))
                R, F = _logit_nambu_from_skew(K)

                X_raw = randn(rng, 2 * N, 2 * N)
                X = 0.5 .* (X_raw .- transpose(X_raw))
                Y_raw = randn(rng, 2 * N, 2 * N)
                Y = 0.5 .* (Y_raw .- transpose(Y_raw))

                JX = _bkm_mobility_schur(F, X)
                JY = _bkm_mobility_schur(F, Y)

                # Skew-symmetry closure, self-adjointness, strict positivity
                @test norm(JX + transpose(JX)) < 1e-14
                @test abs(dot(X, JY) - dot(JX, Y)) < 1e-13
                @test dot(X, JX) > 0.0

                # Tangent PH-odd closure & Frechet derivative check
                dR = Omega_M * (1.0im .* ComplexF64.(JX)) * Omega_M'
                @test norm(dR - dR') < 1e-14
                @test norm(SigX * conj.(dR) * SigX + dR) < 1e-14
                @test abs(tr(dR)) < 1e-14

                eps_fd = 1e-6
                R_p, _ = _logit_nambu_from_skew(K .+ eps_fd .* X)
                R_m, _ = _logit_nambu_from_skew(K .- eps_fd .* X)
                dR_fd = (R_p .- R_m) ./ (2.0 * eps_fd)
                @test norm(dR - dR_fd) < 1e-8

                # Also verify ge64_metriplectic_hfb.jl's own Majorana/BKM helpers directly
                res_m3 = nambu_from_majorana_log(K; OmM=Omega_M)
                @test norm(res_m3.R - R) < 1e-14
                @test norm(majorana_log_of_nambu(res_m3.R; OmM=Omega_M) - K) < 1e-12
                @test norm(bkm_mobility_schur(res_m3.sc, X) - JX) < 1e-13
            end
        end

        @testset "3. Multi-N & Near-Pure State Mode 1 Exact Invariants (No Clamping/Early Break)" begin
            for (N, scale) in ((4, 1.5), (6, 2.5), (4, 18.0))
                Omega_M, SigX = _majorana_ops(N)
                I2N = Matrix{ComplexF64}(I, 2 * N, 2 * N)
                PS, Jx = _synthetic_peirce_system(N)

                # Number-conserving PH-odd Hermitian Hamiltonian ([H_const, Op_p] = [H_const, Op_n] = 0)
                half = div(N, 2)
                hp_raw = randn(rng, half, half) + 1.0im * randn(rng, half, half)
                hn_raw = randn(rng, half, half) + 1.0im * randn(rng, half, half)
                hp = 0.5 .* (hp_raw .+ hp_raw')
                hn = 0.5 .* (hn_raw .+ hn_raw')
                h_sp = zeros(ComplexF64, N, N)
                h_sp[1:half, 1:half] .= hp
                h_sp[(half + 1):N, (half + 1):N] .= hn
                H_const = [h_sp zeros(ComplexF64, N, N); zeros(ComplexF64, N, N) -conj.(h_sp)]

                idx_p = collect(1:half)
                idx_n = collect((half + 1):N)
                Op_p, Op_n = build_ph_number_ops(N, idx_p, idx_n)
                @test norm(H_const * Op_p - Op_p * H_const) < 1e-14
                @test norm(H_const * Op_n - Op_n * H_const) < 1e-14

                # Build K0 in so(2N, R); for scale >= 15, place an explicit theta_1 = 18.0 block
                # so minimum(eigvals(R0)) < 1e-6 (below legacy early-break threshold)
                Q_orth = Matrix(qr(randn(rng, 2 * N, 2 * N)).Q)
                S0 = zeros(Float64, 2 * N, 2 * N)
                for m in 1:N
                    th = (scale >= 15.0 && m == 1) ? scale : (0.3 + 0.5 * m)
                    S0[2m - 1, 2m] = th
                    S0[2m, 2m - 1] = -th
                end
                K0 = Q_orth * S0 * transpose(Q_orth)
                K0 = 0.5 .* (K0 .- transpose(K0))
                R0, _ = _logit_nambu_from_skew(K0)

                if scale >= 15.0
                    @test minimum(real.(eigvals(Hermitian(R0)))) < 1e-6
                end

                E0 = real(tr(H_const * R0))
                Np0 = real(sum(R0[i, i] for i in idx_p))
                Nn0 = real(sum(R0[i, i] for i in idx_n))

                step_stats = NamedTuple{(:herm_err, :ph_err, :tr_err, :E, :Np, :Nn, :min_ev, :max_ev),
                                        NTuple{8, Float64}}[]
                function eval_const(R)
                    herm_err = norm(R - R')
                    ph_err = norm(SigX * conj.(R) * SigX - (I2N - R))
                    tr_err = abs(real(tr(R)) - Float64(N))
                    evs = real.(eigvals(Hermitian(0.5 .* (R .+ R'))))
                    E_val = real(tr(H_const * R))
                    Np_val = real(sum(R[i, i] for i in idx_p))
                    Nn_val = real(sum(R[i, i] for i in idx_n))
                    push!(step_stats, (herm_err=herm_err, ph_err=ph_err, tr_err=tr_err,
                                       E=E_val, Np=Np_val, Nn=Nn_val,
                                       min_ev=minimum(evs), max_ev=maximum(evs)))
                    return (E_hfb=E_val, H_gen=H_const, Np=Np_val, Nn=Nn_val)
                end

                n_steps = 25
                res = run_metriplectic_relaxation!(R0, eval_const, Jx, PS;
                                                   dt=0.05, n_steps=n_steps,
                                                   gamma_metric=0.10, gamma_rad=0.0, gamma_open=0.0,
                                                   constraints=[Op_p, Op_n])
                @test length(res.history) == n_steps
                @test maximum(s.herm_err for s in step_stats) < 1e-12
                @test maximum(s.ph_err for s in step_stats) < 1e-12
                @test maximum(s.tr_err for s in step_stats) < 1e-12
                @test maximum(abs(s.E - E0) for s in step_stats) < 1e-12
                @test maximum(abs(s.Np - Np0) for s in step_stats) < 1e-12
                @test maximum(abs(s.Nn - Nn0) for s in step_stats) < 1e-12
                @test all(0.0 < s.min_ev <= s.max_ev < 1.0 for s in step_stats)

                # Final state checks + strictly positive entropy production
                @test norm(res.R - res.R') < 1e-12
                @test norm(SigX * conj.(res.R) * SigX - (I2N - res.R)) < 1e-12
                @test abs(real(tr(res.R)) - Float64(N)) < 1e-12
                @test abs(real(tr(H_const * res.R)) - E0) < 1e-12
                @test abs(real(sum(res.R[i, i] for i in idx_p)) - Np0) < 1e-12
                @test abs(real(sum(res.R[i, i] for i in idx_n)) - Nn0) < 1e-12
                @test maximum(h.orth_err for h in res.history) < 1e-12

                S0 = von_neumann_entropy_nambu(R0)
                @test res.history[end].S_ent > S0
                @test all(res.history[k].S_ent >= res.history[k - 1].S_ent - 1e-12 for k in 2:n_steps)
            end
        end

        @testset "4. 64Ge (N=44) Mode 1 & Mode 2 Structure-Preserving Validation" begin
            snt_path = joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt")
            data = load_snt_mscheme(snt_path; A_target=64)
            N = length(data.morbs)
            N2 = 2 * N
            spe = data.spe
            V = data.V
            Jx = build_Jx_matrix(data)
            V_hf_mat = reshape(permutedims(V, (1, 3, 4, 2)), N * N, N * N)
            V_pair_mat = reshape(V, N * N, N * N)

            idx_p = [m.idx for m in data.morbs if m.tz < 0]
            idx_n = [m.idx for m in data.morbs if m.tz > 0]
            fp_idx = [m.idx for m in data.morbs if m.orbit in (1, 2, 3, 5, 6, 7)]
            g92_idx = [m.idx for m in data.morbs if m.orbit in (4, 8)]

            I_N = Matrix{ComplexF64}(I, N, N)
            I2N = Matrix{ComplexF64}(I, N2, N2)
            SigX = ComplexF64.([zeros(N, N) Matrix{Float64}(I, N, N);
                               Matrix{Float64}(I, N, N) zeros(N, N)])
            Op_p, Op_n = build_ph_number_ops(N, idx_p, idx_n)
            PS = build_nuclear_peirce_system(data, Jx)

            crank = solve_hfb_grassmann(; break_parity=true, omega=0.40, verbose=false,
                                        A_target=64, Np_target=4.0, Nn_target=4.0)

            st_crank = eval_hfb_complex(ComplexF64.(crank.R), spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                                        Np_target=4.0, Nn_target=4.0,
                                        mu_p=crank.mu[1], mu_n=crank.mu[2], omega=0.40, Jx=Jx, g92_idx=g92_idx)
            B_p = nambu_to_majorana_skew(Op_p)
            B_n = nambu_to_majorana_skew(Op_n)
            K_thermal = -(1.0 / 0.65) .* nambu_to_majorana_skew(st_crank.H_gen)
            K_mix = bkm_newton_manifold_project(K_thermal, [B_p, B_n], [Op_p, Op_n],
                                                [2.0 * 4.0 - length(idx_p), 2.0 * 4.0 - length(idx_n)]; max_iter=15)
            R_mix = nambu_from_majorana_log(K_mix).R

            hfb_bare_eval(R) = eval_hfb_complex(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                                                Np_target=4.0, Nn_target=4.0,
                                                mu_p=0.0, mu_n=0.0,
                                                omega=0.0, Jx=Jx, g92_idx=g92_idx)

            # 4a. Mode 1 (Closed GENERIC) with [H_prime; Op_p, Op_n]
            m1_obs = NamedTuple{(:Np, :Nn, :tr_R, :ph_err, :herm_err, :E_hfb), NTuple{6, Float64}}[]
            function eval_m1_obs(R)
                st = hfb_bare_eval(R)
                push!(m1_obs, (
                    Np=Float64(st.Np),
                    Nn=Float64(st.Nn),
                    tr_R=real(tr(R)),
                    ph_err=norm(SigX * conj.(R) * SigX .- (I2N .- R)),
                    herm_err=norm(R .- R'),
                    E_hfb=Float64(st.E_hfb),
                ))
                return (E_hfb=st.E_hfb, H_gen=st.H_bare, Np=st.Np, Nn=st.Nn)
            end

            res1 = run_metriplectic_relaxation!(R_mix, eval_m1_obs, Jx, PS;
                                                dt=0.02, n_steps=40,
                                                gamma_open=0.0, gamma_metric=0.08, gamma_rad=0.0,
                                                constraints=[Op_p, Op_n])
            st1_fin = hfb_bare_eval(res1.R)
            push!(m1_obs, (
                Np=Float64(st1_fin.Np),
                Nn=Float64(st1_fin.Nn),
                tr_R=real(tr(res1.R)),
                ph_err=norm(SigX * conj.(res1.R) * SigX .- (I2N .- res1.R)),
                herm_err=norm(res1.R .- res1.R'),
                E_hfb=Float64(st1_fin.E_hfb),
            ))

            @test length(res1.history) == 40
            @test maximum(abs(d.Np - 4.0) for d in m1_obs) < 1e-12
            @test maximum(abs(d.Nn - 4.0) for d in m1_obs) < 1e-12
            @test maximum(abs(d.tr_R - Float64(N)) for d in m1_obs) < 1e-12
            @test maximum(d.ph_err for d in m1_obs) < 1e-12
            @test maximum(d.herm_err for d in m1_obs) < 1e-12
            @test maximum(h.orth_err for h in res1.history) < 1e-12
            @test abs(m1_obs[end].E_hfb - m1_obs[1].E_hfb) < 1e-4
            @test res1.history[end].S_ent > von_neumann_entropy_nambu(R_mix)
            @test all(res1.history[k].S_ent >= res1.history[k - 1].S_ent - 1e-12 for k in 2:length(res1.history))

            # 4b. Mode 2 (Open / Radiative Cascade) with parity-twisted R_mix_open
            K_par = zeros(Float64, N, N)
            for p in fp_idx, g in g92_idx
                if data.morbs[p].tz == data.morbs[g].tz && abs(data.morbs[p].m2 - data.morbs[g].m2) <= 2
                    K_par[p, g] = 1.0
                    K_par[g, p] = -1.0
                end
            end
            K_2N = ComplexF64.([K_par zeros(N, N); zeros(N, N) K_par])
            U_par = (I2N .- 0.04 .* K_2N) / (I2N .+ 0.04 .* K_2N)
            R_mix_open = U_par * R_mix * U_par'
            R_mix_open = 0.5 .* (R_mix_open .+ R_mix_open')

            m2_obs = NamedTuple{(:tr_R, :ph_err, :herm_err), NTuple{3, Float64}}[]
            hfb_open_eval(R) = begin
                st = eval_hfb_complex(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                                      Np_target=4.0, Nn_target=4.0,
                                      mu_p=crank.mu[1], mu_n=crank.mu[2],
                                      omega=0.0, Jx=Jx, g92_idx=g92_idx)
                push!(m2_obs, (
                    tr_R=real(tr(R)),
                    ph_err=norm(SigX * conj.(R) * SigX .- (I2N .- R)),
                    herm_err=norm(R .- R'),
                ))
                return st
            end

            res2 = run_metriplectic_relaxation!(R_mix_open, hfb_open_eval, Jx, PS;
                                                dt=0.05, n_steps=40,
                                                gamma_open=0.05, gamma_rad=0.05, gamma_metric=0.08,
                                                constraints=[Op_p, Op_n])
            @test length(res2.history) == 40
            @test maximum(abs(d.tr_R - Float64(N)) for d in m2_obs) < 1e-12
            @test maximum(d.ph_err for d in m2_obs) < 1e-12
            @test maximum(d.herm_err for d in m2_obs) < 1e-12
            @test norm(res2.R .- res2.R') < 1e-12
            @test norm(SigX * conj.(res2.R) * SigX .- (I2N .- res2.R)) < 1e-12
            @test all(h.Gamma_rad > 0.0 for h in res2.history)
            @test res2.history[end].E_hfb < res2.history[1].E_hfb
            @test all(res2.history[k].E_hfb <= res2.history[k - 1].E_hfb + 1e-10
                      for k in 10:length(res2.history))
            @test maximum(h.orth_err for h in res2.history) < 1e-12
        end

        @testset "5. Static Audit: Absence of Ad-Hoc Projections & Guardrails" begin
            src_raw = read(joinpath(@__DIR__, "ge64_metriplectic_hfb.jl"), String)
            src = _strip_julia_comments(src_raw)

            @test !occursin("0.5 .* (D_metric .- SigX * conj.(D_metric) * SigX)", src)
            @test !occursin("0.5 * (D_metric .- SigX * conj.(D_metric) * SigX)", src)
            @test !occursin("SigX * conj.(D_metric) * SigX", src)
            @test !occursin("qr(U).Q", src)
            @test !occursin(r"min_ev\s*<=\s*1e-6", src)
            @test !occursin(r"max_ev\s*>=\s*1\.0\s*-\s*1e-6", src)
            @test !occursin(r"clamp\.\(p\s*\+\s*dt\s*\*\s*dp", src)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
