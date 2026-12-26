# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using SparseArrays
using NuclearV2

function _strip_julia_comments_and_docstrings(src::String)::String
    # Strip #=...=# block comments, """...""" docstrings, and #... line comments
    buf = IOBuffer()
    i = firstindex(src)
    n = lastindex(src)
    while i <= n
        if i + 2 <= n && SubString(src, i, nextind(src, i, 2)) == "\"\"\""
            j = findnext("\"\"\"", src, nextind(src, i, 3))
            if j === nothing
                break
            end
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

@testset "R3 Eigen-Free Functional Calculus, RHB Embedding & Static Audit" begin
    @testset "CoreNumerics.gauss_legendre_unit_ef polynomial quadrature" begin
        nodes, weights = NuclearV2.CoreNumerics.gauss_legendre_unit_ef(12)
        @test length(nodes) == 12 && length(weights) == 12
        @test all(0.0 .< nodes .< 1.0)
        @test all(weights .> 0.0)
        @test isapprox(sum(weights), 1.0; atol=1e-14)
        for k in 0:23
            quad = sum(weights[i] * (nodes[i]^k) for i in eachindex(nodes))
            @test isapprox(quad, 1.0 / (k + 1); atol=1e-13)
        end
    end

    @testset "SouriauNuclearThermodynamics: ozaki_pade_exp, ozaki_gl_log, Low-T T=0.05 MeV" begin
        S = NuclearV2.SouriauNuclearThermodynamics
        # Givens-rotated 4x4 Hermitian Hamiltonian with known analytic eigenvalues
        evals = Float64[-2.5, -0.4, 1.3, 3.85]
        th1, th2 = 0.43, -0.71
        U1 = ComplexF64[cos(th1) -sin(th1) 0 0; sin(th1) cos(th1) 0 0; 0 0 1 0; 0 0 0 1]
        U2 = ComplexF64[1 0 0 0; 0 cos(th2) 0 -sin(th2)im; 0 0 1 0; 0 -sin(th2)im 0 cos(th2)]
        U = U1 * U2
        H = U * Diagonal(ComplexF64.(evals)) * U'
        H = 0.5 .* (H .+ H')
        Jz = U * Diagonal(ComplexF64[-1.5, -0.5, 0.5, 1.5]) * U'
        sys = S.SouriauLieSystem([H, Jz], ["H", "Jz"])

        # Low-temperature test at T_MeV = 0.05 => beta_H = 20.0 (spread = 20 * 6.35 = 127)
        T_MeV = 0.05
        beta = [1.0 / T_MeV, 0.4]
        k_eigs = beta[1] .* evals .+ beta[2] .* [-1.5, -0.5, 0.5, 1.5]
        k_min = minimum(k_eigs)
        w_true = exp.(-(k_eigs .- k_min))
        Z_shift_true = sum(w_true)
        probs_true = w_true ./ Z_shift_true
        psi_true = -k_min + log(Z_shift_true)
        rho_true = U * Diagonal(ComplexF64.(probs_true)) * U'

        st = S.souriau_gibbs_state(sys, beta)
        @test isfinite(st.psi)
        @test isapprox(real(tr(st.rho)), 1.0; atol=1e-13)
        @test isapprox(st.psi, psi_true; atol=1e-11)
        @test norm(st.rho - rho_true) < 1e-11
        @test S.souriau_legendre_residual(sys, beta) < 1e-12

        # Direct ozaki_pade_exp & ozaki_gl_log round-trip + P_core isolation
        A_log = U * Diagonal(ComplexF64[-0.8, 0.2, 0.9, 1.5]) * U'
        A_log = 0.5 .* (A_log .+ A_log')
        expA_res = S.ozaki_pade_exp(-A_log)
        expA = expA_res.rho .* exp(expA_res.psi)
        @test norm(S.ozaki_gl_log(expA) - A_log) < 1e-11

        P_core = U * Diagonal(ComplexF64[1.0, 1.0, 0.0, 0.0]) * U'
        Q_rad = Matrix{ComplexF64}(I, 4, 4) - P_core
        R_sing = U * Diagonal(ComplexF64[0.7, 0.3, 0.0, 0.0]) * U'
        L_core = S.ozaki_gl_log(R_sing; P_core=P_core)
        @test norm(Q_rad * L_core) < 1e-12
        @test norm(L_core * Q_rad) < 1e-12
        L_exact_core = U * Diagonal(ComplexF64[log(0.7), log(0.3), 0.0, 0.0]) * U'
        @test norm(L_core - L_exact_core) < 1e-11
    end

    @testset "Generic SouriauLieSystem{Op} Preserves Sparse & ParityBlockOperator Types" begin
        S = NuclearV2.SouriauNuclearThermodynamics

        # 1. SparseMatrixCSC{ComplexF64, Int}
        H_sp = sparse(ComplexF64[-1.0 0.2im 0.0 0.0;
                                 -0.2im 0.5 0.0 0.0;
                                 0.0 0.0 1.2 0.1;
                                 0.0 0.0 0.1 2.0])
        N_sp = sparse(Diagonal(ComplexF64[1.0, 1.0, 2.0, 2.0]))
        sys_sp = S.SouriauLieSystem([H_sp, N_sp], ["H", "N"])
        @test sys_sp isa S.SouriauLieSystem{SparseMatrixCSC{ComplexF64,Int}}
        beta_sp = [2.0, -0.3]
        st_sp = S.souriau_gibbs_state(sys_sp, beta_sp)
        @test st_sp.rho isa SparseMatrixCSC{ComplexF64,Int}
        @test isapprox(real(tr(st_sp.rho)), 1.0; atol=1e-12)
        @test S.souriau_legendre_residual(sys_sp, beta_sp) < 1e-12
        g_sp = S.souriau_fisher_bkm_metric(sys_sp, beta_sp)
        @test issymmetric(round.(g_sp; digits=12)) || norm(g_sp - g_sp') < 1e-12
        R0_sp = sparse(ComplexF64[0.5 0.1 0.0 0.0;
                                  0.1 0.3 0.0 0.0;
                                  0.0 0.0 0.2 0.0;
                                  0.0 0.0 0.0 0.0])
        rhs_sp = S.souriau_metriplectic_rhs(R0_sp, sys_sp, beta_sp)
        @test rhs_sp isa SparseMatrixCSC{ComplexF64,Int}
        ev_sp = S.souriau_metriplectic_evolve(R0_sp, sys_sp, beta_sp; dt=0.04, nsteps=5, gamma=0.35)
        @test ev_sp.R_final isa SparseMatrixCSC{ComplexF64,Int}
        @test isapprox(ev_sp.trace_final, 1.0; atol=1e-12)
        cay_sp = S.souriau_supergrassmannian_cayley_evolve(R0_sp, sys_sp, beta_sp; tau0=0.04, nsteps=5, gamma_diss=0.35)
        @test cay_sp.R_final isa SparseMatrixCSC{ComplexF64,Int}
        @test isapprox(cay_sp.trace_final, 1.0; atol=1e-12)

        # 2. ParityBlockOperator{ComplexF64}
        B1 = ComplexF64[-1.4 0.3; 0.3 0.6]
        B2 = ComplexF64[0.2 -0.25im; 0.25im 1.5]
        H_pb = S.ParityBlockOperator([B1, B2])
        N_pb = S.ParityBlockOperator([Matrix{ComplexF64}(I, 2, 2), 2.0 .* Matrix{ComplexF64}(I, 2, 2)])
        sys_pb = S.SouriauLieSystem([H_pb, N_pb], ["H", "N"])
        @test sys_pb isa S.SouriauLieSystem{S.ParityBlockOperator{ComplexF64}}
        st_pb = S.souriau_gibbs_state(sys_pb, [5.0, -0.2])
        @test st_pb.rho isa S.ParityBlockOperator{ComplexF64}
        @test S.souriau_legendre_residual(sys_pb, [5.0, -0.2]) < 1e-12
        hmod_pb = S.souriau_modular_hamiltonian(sys_pb, [5.0, -0.2]).H_mod
        @test hmod_pb isa S.ParityBlockOperator{ComplexF64}
        log_pb = S.ozaki_gl_log(st_pb.rho)
        @test log_pb isa S.ParityBlockOperator{ComplexF64}
        R0_pb = S.ParityBlockOperator([ComplexF64[0.6 0.0; 0.0 0.2], ComplexF64[0.2 0.0; 0.0 0.0]])
        rhs_pb = S.souriau_metriplectic_rhs(R0_pb, sys_pb, [5.0, -0.2])
        @test rhs_pb isa S.ParityBlockOperator{ComplexF64}
        ev_pb = S.souriau_metriplectic_evolve(R0_pb, sys_pb, [5.0, -0.2]; dt=0.04, nsteps=5, gamma=0.35)
        @test ev_pb.R_final isa S.ParityBlockOperator{ComplexF64}
        @test isapprox(ev_pb.trace_final, 1.0; atol=1e-12)
        cay_pb = S.souriau_supergrassmannian_cayley_evolve(R0_pb, sys_pb, [5.0, -0.2]; tau0=0.04, nsteps=5, gamma_diss=0.35)
        @test cay_pb.R_final isa S.ParityBlockOperator{ComplexF64}
        @test isapprox(cay_pb.trace_final, 1.0; atol=1e-12)
    end

    @testset "Rank-Deficient Boundary & Core Evolution (Positivity, Trace, Monotonicity)" begin
        S = NuclearV2.SouriauNuclearThermodynamics
        # 8x8 system with rank(P_core) = 4 and 4 zero-mode radical directions
        th = 0.37
        G12 = ComplexF64[cos(th) -sin(th); sin(th) cos(th)]
        G34 = ComplexF64[cos(0.55) -sin(0.55)im; -sin(0.55)im cos(0.55)]
        U = zeros(ComplexF64, 8, 8)
        U[1:2, 1:2] .= G12; U[3:4, 3:4] .= G34; U[5:8, 5:8] .= Matrix{ComplexF64}(I, 4, 4)

        H_rk = U * Diagonal(ComplexF64[-1.6, -0.5, 0.4, 1.5, 0.0, 0.0, 0.0, 0.0]) * U'
        H_rk = 0.5 .* (H_rk .+ H_rk')
        Jz_rk = U * Diagonal(ComplexF64[-1.5, -0.5, 0.5, 1.5, 0.0, 0.0, 0.0, 0.0]) * U'
        Jz_rk = 0.5 .* (Jz_rk .+ Jz_rk')
        sys_rk = S.SouriauLieSystem([H_rk, Jz_rk], ["H", "Jz"])
        beta_rk = [1.8, 0.25]

        dr = S.souriau_drazin_core_split(sys_rk, beta_rk)
        P_core = Matrix{ComplexF64}(dr.P_core)
        Q_rad = Matrix{ComplexF64}(dr.Q_rad)
        @test isapprox(real(tr(P_core)), 4.0; atol=1e-11)

        # Rank-2 state strictly inside im(P_core)
        R0_rk2 = U * Diagonal(ComplexF64[0.65, 0.35, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) * U'
        R0_rk2 = 0.5 .* (R0_rk2 .+ R0_rk2')

        res_cay = S.souriau_supergrassmannian_cayley_evolve(
            R0_rk2, sys_rk, beta_rk; tau0=0.05, nsteps=20, gamma_diss=0.35
        )
        @test isapprox(res_cay.trace_final, 1.0; atol=1e-12)
        @test minimum(eigvals(Hermitian(res_cay.R_final))) >= -1e-12
        @test norm(Q_rad * res_cay.R_final) < 1e-12
        @test res_cay.max_core_leak_err < 1e-12
        @test all(diff(res_cay.Phi_hist) .<= 1e-11)
        @test res_cay.Phi_final <= res_cay.Phi_init + 1e-12

        res_met = S.souriau_metriplectic_evolve(
            R0_rk2, sys_rk, beta_rk; dt=0.04, nsteps=20, gamma=0.35
        )
        @test isapprox(res_met.trace_final, 1.0; atol=1e-12)
        @test minimum(eigvals(Hermitian(res_met.R_final))) >= -1e-12
        @test norm(Q_rad * res_met.R_final) < 1e-12
        @test all(diff(res_met.Phi_hist) .<= 1e-11)
        @test res_met.Phi_final <= res_met.Phi_init + 1e-12

        # Probe 1B: rank(P_core)=4, rank(Q_rad)=4 with [P_core, K_op] != 0
        U_mix = Matrix{ComplexF64}(I, 8, 8)
        for (a, b, ang) in ((1, 5, 0.42), (2, 6, -0.35), (3, 7, 0.51), (4, 8, -0.28))
            c, s = cos(ang), sin(ang)
            U_mix[a, a] = c; U_mix[a, b] = -s; U_mix[b, a] = s; U_mix[b, b] = c
        end
        H_1b = U_mix * Diagonal(ComplexF64[-1.6, -0.5, 0.4, 1.5, 0.0, 0.0, 0.0, 0.0]) * U_mix'
        H_1b = 0.5 .* (H_1b .+ H_1b')
        Jz_1b = U_mix * Diagonal(ComplexF64[-1.5, -0.5, 0.5, 1.5, 0.0, 0.0, 0.0, 0.0]) * U_mix'
        Jz_1b = 0.5 .* (Jz_1b .+ Jz_1b')
        sys_1b = S.SouriauLieSystem([H_1b, Jz_1b], ["H", "Jz"])
        beta_1b = [1.8, 0.25]
        dr_1b = S.souriau_drazin_core_split(sys_1b, beta_1b)
        P_core_1b = Matrix{ComplexF64}(dr_1b.P_core)
        Q_rad_1b = Matrix{ComplexF64}(dr_1b.Q_rad)
        K_op_1b = Diagonal(ComplexF64[1, 1, 1, 1, -1, -1, -1, -1]) |> Matrix{ComplexF64}
        @test isapprox(real(tr(P_core_1b)), 4.0; atol=1e-11)
        @test isapprox(real(tr(Q_rad_1b)), 4.0; atol=1e-11)
        @test norm(P_core_1b * K_op_1b - K_op_1b * P_core_1b) > 0.5

        R0_1b = P_core_1b * (U_mix * Diagonal(ComplexF64[0.7, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) * U_mix') * P_core_1b
        R0_1b = 0.5 .* (R0_1b .+ R0_1b')

        res_cay_1b = S.souriau_supergrassmannian_cayley_evolve(
            R0_1b, sys_1b, beta_1b; K_krein=K_op_1b, tau0=0.05, nsteps=20, gamma_diss=0.35
        )
        @test abs(res_cay_1b.trace_final - 1.0) < 1e-12
        @test minimum(eigvals(Hermitian(res_cay_1b.R_final))) >= -1e-12
        @test norm(Q_rad_1b * res_cay_1b.R_final) < 1e-12
        @test res_cay_1b.max_core_leak_err < 1e-12
        @test all(diff(res_cay_1b.Phi_hist) .<= 1e-11)
        @test res_cay_1b.Phi_final <= res_cay_1b.Phi_init + 1e-12

        res_met_1b = S.souriau_metriplectic_evolve(
            R0_1b, sys_1b, beta_1b; dt=0.04, nsteps=20, gamma=0.35
        )
        @test abs(res_met_1b.trace_final - 1.0) < 1e-12
        @test minimum(eigvals(Hermitian(res_met_1b.R_final))) >= -1e-12
        @test norm(Q_rad_1b * res_met_1b.R_final) < 1e-12
        @test all(diff(res_met_1b.Phi_hist) .<= 1e-11)
        @test res_met_1b.Phi_final <= res_met_1b.Phi_init + 1e-12
    end

    @testset "RHB-to-Nambu-to-Tripotent Embedding (Explicit Blocks & Live 16O TriaxialNL3RHB)" begin
        S = NuclearV2.SouriauNuclearThermodynamics
        # Spin-1/2 (dim 2) + Spin-3/2 (dim 4) parity blocks
        s1_x = 0.5 .* ComplexF64[0 1; 1 0]
        s1_y = 0.5 .* ComplexF64[0 -im; im 0]
        s1_z = 0.5 .* ComplexF64[1 0; 0 -1]

        j32_x = ComplexF64[0 sqrt(3)/2 0 0; sqrt(3)/2 0 1 0; 0 1 0 sqrt(3)/2; 0 0 sqrt(3)/2 0]
        j32_y = ComplexF64[0 -im*sqrt(3)/2 0 0; im*sqrt(3)/2 0 -im 0; 0 im 0 -im*sqrt(3)/2; 0 0 im*sqrt(3)/2 0]
        j32_z = Diagonal(ComplexF64[1.5, 0.5, -0.5, -1.5]) |> Matrix{ComplexF64}

        h0_blk = [ComplexF64[-2.0 0.1; 0.1 -1.2], ComplexF64[-0.8 0 0 0; 0 -0.2 0 0; 0 0 0.4 0; 0 0 0 1.1]]
        D0_blk = [ComplexF64[0.0 0.7; -0.7 0.0], ComplexF64[0 0.4 0 0; -0.4 0 0 0; 0 0 0 0.5; 0 0 -0.5 0]]
        Js_blk = [(s1_x, s1_y, s1_z), (j32_x, j32_y, j32_z)]

        emb = S.embed_triaxial_rhb_blocks_to_nambu_tripotent(h0_blk, D0_blk, Js_blk; Z=8, N=8)
        @test emb.algebraic_ok
        @test emb.H_in_grade0 == true
        @test emb.H_is_P0_g2 == false
        @test emb.intertwiner_claimed == false
        @test emb.ph_symmetry_err < 1e-13
        @test emb.antisymmetry_delta_err < 1e-13
        @test emb.krein_comm_err_conserved < 1e-13
        @test emb.so3_bracket_err < 1e-13
        @test emb.grade0_containment_err < 1e-13
        @test emb.grade_p2_zero_err < 1e-13
        @test emb.nambu_sys isa S.SouriauLieSystem{S.ParityBlockOperator{ComplexF64}}

        sys_trip = S.build_souriau_system_from_triaxial_rhb(h0_blk, D0_blk, Js_blk; Z=8, N=8, on_tripotent=true)
        @test sys_trip isa S.SouriauLieSystem{S.ParityBlockOperator{ComplexF64}}
        @test S.souriau_legendre_residual(sys_trip, [1.5, 0.05, 0.0, 0.1, -0.2, -0.2]) < 1e-12

        # Live TriaxialNL3RHB solve for 16O
        sol16 = NuclearV2.TriaxialNL3RHB.solve_triaxial_3d_nl3_tmr(
            "16O", 8, 8; N_sh=4, N_B=6, N_1d=10, max_iter=15, tol=1e-4, run_krein_cooling=false
        )
        emb_live = S.embed_triaxial_rhb_blocks_to_nambu_tripotent(sol16)
        @test emb_live.algebraic_ok
        @test emb_live.H_in_grade0 == true
        @test emb_live.H_is_P0_g2 == false
        @test emb_live.intertwiner_claimed == false
        @test emb_live.so3_bracket_err < 1e-6
        @test emb_live.grade0_containment_err < 1e-12
        @test emb_live.grade_p2_zero_err < 1e-12

        sys_live = S.build_souriau_system_from_triaxial_rhb(sol16)
        @test sys_live isa S.SouriauLieSystem{S.ParityBlockOperator{ComplexF64}}
    end

    @testset "ArnoldSDiff.helmholtz_project & NuclearCelestialAtlas.majorana_stars_from_spin_state" begin
        A = NuclearV2.ArnoldSDiff
        div_op = [1.0 -1.0 0.0 0.0; 0.0 1.0 -1.0 0.0; 0.0 0.0 1.0 -1.0]
        grad_op = Matrix(transpose(div_op))
        u = [1.2, -0.7, 0.4, 2.1]
        u_df, p = A.helmholtz_project(u, div_op, grad_op)
        @test norm(div_op * u_df) < 1e-12
        @test abs(dot(u_df, grad_op * p)) < 1e-12
        @test norm((u_df + grad_op * p) - u) < 1e-12

        C = NuclearV2.NuclearCelestialAtlas
        # |J=2, M=2> (z = 0 roots) => 4 stars at south pole (0, 0, -1)
        stars_z0 = C.majorana_stars_from_spin_state(2, ComplexF64[1, 0, 0, 0, 0])
        @test length(stars_z0) == 4
        @test all(s -> norm(s - [0.0, 0.0, -1.0]) < 1e-12, stars_z0)

        # |J=2, M=-2> (z = inf roots) => 4 stars at north pole (0, 0, 1)
        stars_zinf = C.majorana_stars_from_spin_state(2, ComplexF64[0, 0, 0, 0, 1])
        @test all(s -> norm(s - [0.0, 0.0, 1.0]) < 1e-12, stars_zinf)

        # GHZ-type state (|2,2> + |2,-2>)/sqrt(2): polynomial z^4 + 1 = 0 -> equatorial roots
        c_ghz = ComplexF64[1.0 / sqrt(2.0), 0.0, 0.0, 0.0, 1.0 / sqrt(2.0)]
        stars_ghz = C.majorana_stars_from_spin_state(2, c_ghz)
        @test length(stars_ghz) == 4
        @test all(s -> abs(s[3]) < 1e-12 && isapprox(norm(s), 1.0; atol=1e-12), stars_ghz)
        @test all(s -> abs(abs(s[1]) - sqrt(0.5)) < 1e-11 && abs(abs(s[2]) - sqrt(0.5)) < 1e-11, stars_ghz)
    end

    @testset "Static R3 Compliance Scan (Zero Classical Eigen/SVD Calls in Unified Core)" begin
        root_dir = normpath(joinpath(@__DIR__, "..", ".."))
        unified_core_files = [
            joinpath(root_dir, "src", "Algebra", "SouriauNuclearThermodynamics.jl"),
            joinpath(root_dir, "src", "Algebra", "NuclearCelestialAtlas.jl"),
            joinpath(root_dir, "src", "Algebra", "ArnoldSDiff.jl"),
            joinpath(root_dir, "src", "Algebra", "DrazinCoreNilpotentSchur.jl"),
            joinpath(root_dir, "src", "Algebra", "UnifiedConeAndDikinBootstrap.jl"),
            joinpath(root_dir, "src", "Algebra", "IterativeProjectorSplit.jl"),
            joinpath(root_dir, "src", "Algebra", "CoupledCoreWhiteningAndSpinorEvolution.jl"),
            joinpath(root_dir, "src", "Algebra", "ClosedLoopMetriplectic.jl"),
            joinpath(root_dir, "src", "Algebra", "RealKreinCPT.jl"),
            joinpath(root_dir, "src", "Algebra", "SuperPoincareObservables.jl"),
            joinpath(root_dir, "src", "Metriplectic", "ClosedLoopMetriplecticEngine.jl"),
            joinpath(root_dir, "src", "Metriplectic", "TwinSheetCelestialEvolution.jl"),
            joinpath(root_dir, "src", "Metriplectic", "ParaKahlerDikinFlow.jl"),
            joinpath(root_dir, "src", "SuperGrassmannian", "SuperGrassmannianKreinRHB.jl"),
            joinpath(root_dir, "src", "SuperGrassmannian", "TwistedOrbitsFiveGradedConnection.jl"),
            joinpath(root_dir, "src", "SuperGrassmannian", "CovariantMajoranaZornBdG.jl"),
            joinpath(root_dir, "src", "SuperGrassmannian", "ChiralDropletLaxGrassmannianBridge.jl"),
            joinpath(root_dir, "src", "SuperGrassmannian", "CovariantDiracBdGZornBridge.jl"),
            joinpath(root_dir, "src", "SuperGrassmannian", "CovariantMajoranaZornRHB.jl"),
            joinpath(root_dir, "src", "SuperGrassmannian", "generated_cl31_zorn_g22_cas.jl"),
            joinpath(root_dir, "src", "SuperGrassmannian", "OSpSuperGrassmannianBerezinian.jl"),
            joinpath(root_dir, "src", "Archetypes", "KreinGrassmannClifford.jl"),
            joinpath(root_dir, "src", "Archetypes", "OSpSuperTopologicalMatter.jl"),
            joinpath(root_dir, "src", "Archetypes", "SpectralCantorSynthesis.jl"),
            joinpath(root_dir, "src", "Archetypes", "SpectralCantorSynthesis", "CuntzCAR5Graded.jl"),
            joinpath(root_dir, "src", "Archetypes", "SpectralCantorSynthesis", "DrazinSchulz.jl"),
            joinpath(root_dir, "src", "Archetypes", "SpectralCantorSynthesis", "OzakiCantorCRT.jl"),
            joinpath(root_dir, "src", "Archetypes", "NuclearTDualityArchetypes.jl"),
            joinpath(root_dir, "src", "Archetypes", "NuclearTDualityArchetypes", "NarainKreinHFB.jl"),
            joinpath(root_dir, "src", "Archetypes", "NuclearTDualityArchetypes", "QuantumPhaseAndBohr.jl"),
            joinpath(root_dir, "src", "Archetypes", "NuclearTDualityArchetypes", "ClusterShellHodgeKlein.jl"),
            joinpath(root_dir, "src", "Archetypes", "CausalArchetypes.jl"),
            joinpath(root_dir, "src", "Archetypes", "CausalArchetypes", "CausalPoset.jl"),
            joinpath(root_dir, "src", "Archetypes", "CausalArchetypes", "AlgebraicAndFibrationArchetypes.jl"),
            joinpath(root_dir, "src", "Archetypes", "CausalArchetypes", "DynamicsAndNumerics.jl"),
            joinpath(root_dir, "MajoranaQGTDiagnostics.jl"),
        ]
        forbidden = r"\b(eigen|eigvals|eigvecs|svd|svdvals|schur|qr|hessenberg|pinv|LAPACK|DifferentialEquations|Optim|JuMP|NLopt)\b"
        for path in unified_core_files
            @test isfile(path)
            code = _strip_julia_comments_and_docstrings(read(path, String))
            m = match(forbidden, code)
            if m !== nothing
                @error "Forbidden R3 symbol $(m.match) found in $path"
            end
            @test m === nothing
        end
    end
end
