# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using Printf
using NuclearV2.TriaxialNL3RHB

@testset "NL3+TMR RHB finite-frequency self-consistent response" begin
    static_res = solve_triaxial_3d_nl3_tmr(
        "64Ge_triax30", 32, 32;
        beta_target=0.22, gamma_deg_target=30.0, C2=0.001,
        N_sh=5, N_B=16, N_1d=20, include_uehling=true,
        use_gpu=false, max_iter=400,
    )
    @test static_res.converged
    if static_res.converged
        response = compute_triaxial_ib_and_tv_moi(
        static_res; omega=0.002, use_time_odd_omega=true,
        max_self_consistency_iter=40, field_tol=1e-6,
        )
        @test response.omega == 0.002
        @test response.alg_err < 1e-11
        @test isfinite(response.field_residual)
        @test all(isfinite, response.axis_field_residuals)
        @test response.field_residual == maximum(response.axis_field_residuals)
        @test response.self_consistency_converged == all(r -> r < 1e-6, response.axis_field_residuals)
        @test all(isfinite, values(response.J_tv))
        @test all(all(values(check)) for check in values(response.dirac_generator_checks))
        @test norm(response.current_channels.baryon[2]) +
          norm(response.current_channels.baryon[3]) +
          norm(response.current_channels.baryon[4]) > 0.0

        @printf("64Ge triaxial: omega=%.4f, J_response=(%.8f, %.8f, %.8f), field residual=%.3e, converged=%s\n",
            response.omega, response.J_tv.Jx, response.J_tv.Jy,
            response.J_tv.Jz, response.field_residual, string(response.self_consistency_converged))
    else
        @info "RHB reference did not converge; static response not evaluated"
    end
end
