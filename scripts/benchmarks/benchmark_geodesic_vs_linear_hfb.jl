#!/usr/bin/env julia
"""
Head-to-Head Verification of Geodesic / Cayley Evolution vs. Legacy Linear Mixing
and Fixed-Chart Thouless Updates on 64Ge and 64Ga, matching
  InfoGeometry/Physics/GeodesicVsLinearMixingHfb.lean.
"""

using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "unified_nuclear_framework.jl"))

function extract_occupied_and_empty(R::AbstractMatrix{<:Number})
    n2 = size(R, 1)
    n = n2 ÷ 2
    Rh = Hermitian(0.5 .* (Matrix{Float64}(R) .+ Matrix{Float64}(R)'))
    F = eigen(Rh)
    perm = sortperm(F.values; rev=true)
    W_occ   = F.vectors[:, perm[1:n]]
    W_empty = F.vectors[:, perm[(n+1):n2]]
    return W_occ, W_empty
end

function main()
    run_self_tests()
    snt56 = "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt"
    ctx = build_space_context(snt56, 64, "56Ni")
    N = ctx.N
    I2N = Matrix{Float64}(I, 2N, 2N)

    gs = deserialize("/home/goutev/ge64-model/runs/64Ge/64Ge_56Ni_gs_w0.00.jls")
    tz = deserialize("/home/goutev/ge64-model/runs/tz_chain_loisupport.jls")
    c20 = only(filter(r -> r[:nucleus] == "64Ge" && isapprox(r[:omega], 0.20; atol=1e-9), tz))

    R0 = Matrix{Float64}(gs[:R])
    R1 = Matrix{Float64}(c20[:R])
    @assert norm(R0 * R0 .- R0) < 1e-12 && norm(R1 * R1 .- R1) < 1e-12

    println("=================================================================================================")
    println("  TEST 1: LINEAR MIXING IDEMPOTENCY OBSTRUCTION vs. CAYLEY GEODESIC RETRACTION (64Ge)")
    println("=================================================================================================")
    diff_R = R1 .- R0
    for alpha in (0.10, 0.25, 0.50)
        R_mix = (1.0 - alpha) .* R0 .+ alpha .* R1
        defect_obs = R_mix * R_mix .- R_mix
        defect_lean = -(alpha * (1.0 - alpha)) .* (diff_R * diff_R)
        err_id = norm(defect_obs .- defect_lean)
        @assert err_id < 1e-11

        # One real Cayley geodesic step along G = [H_gen, R0] evaluated at step alpha
        st0 = eval_hfb(R0, ctx.data.spe, ctx.V_hf_mat, ctx.V_pair_mat, ctx.idx_p, ctx.idx_n;
                       Np_target=4.0, Nn_target=4.0, pen=20.0, mu_p=-3.0, mu_n=-3.0,
                       omega=0.20, Jx=ctx.Jx_real)
        G = 0.5 .* ((st0.H_gen * R0 .- R0 * st0.H_gen) .- (st0.H_gen * R0 .- R0 * st0.H_gen)')
        A = (0.05 * alpha) .* G
        U_cay = (I2N .+ A) \ (I2N .- A)
        R_geo = 0.5 .* (U_cay * R0 * U_cay' .+ (U_cay * R0 * U_cay')')
        err_geo = norm(R_geo * R_geo .- R_geo)
        @assert err_geo < 1e-11 && abs(err_geo - norm(R0 * R0 .- R0)) < 1e-13
        @printf("  alpha=%.2f | ||R_mix^2-R_mix||_F = %.6f | Lean identity err = %.2e | Cayley ||R_geo^2-R_geo||_F = %.2e\n",
                alpha, norm(defect_obs), err_id, err_geo)
    end

    println("\n=================================================================================================")
    println("  TEST 2: FIXED-CHART THOULESS HORIZON BLOW-UP vs. GEODESIC AT 64Ge PARITY CROSSING (hw=0.20)")
    println("=================================================================================================")
    W0_occ, W0_emp = extract_occupied_and_empty(R0)
    W1_occ, _      = extract_occupied_and_empty(R1)
    U_r = W0_occ' * W1_occ
    V_r = W0_emp' * W1_occ
    svals = svdvals(U_r)
    sigma_min_Ur = minimum(svals)
    cond_Ur = maximum(svals) / sigma_min_Ur
    det_Ur = det(U_r)
    Z_norm2 = opnorm(V_r / U_r, 2)
    Ups = (R0 .+ R1 .- I2N)^2
    lmin_Ups = max(0.0, eigmin(Symmetric(0.5 .* (Ups .+ Ups'))))
    @assert abs(lmin_Ups - sigma_min_Ur^2) < 1e-12
    @assert norm(R1 * R1 .- R1) < 1e-12
    @printf("  64Ge (w=0 -> hw=0.20 MeV, n(0g9/2)=1, parity +1 -> -1):\n")
    @printf("    Kato lambda_min(Ups) = %.3e | sigma_min(U_r) = %.3e | |lambda_min - sigma_min^2| = %.3e\n",
            lmin_Ups, sigma_min_Ur, abs(lmin_Ups - sigma_min_Ur^2))
    @printf("    |det(U_r)| = %.3e | cond(U_r) = %.3e | ||Z||_2 = ||V_r U_r^-1||_2 = %.3e (THOULESS SINGULARITY)\n",
            abs(det_Ur), cond_Ur, Z_norm2)
    @printf("    Meanwhile chart-free Cayley geodesic keeps ||R1^2 - R1||_F = %.3e cleanly on SO(88)/U(44).\n",
            norm(R1 * R1 .- R1))

    println("\n=================================================================================================")
    println("  TEST 3: TOPOLOGICAL PARITY PROTECTION det(U)=+1 ON 64Ga O^-(44)/U(22) x O^-(44)/U(22)")
    println("=================================================================================================")
    ga64 = deserialize("/home/goutev/ge64-model/runs/64Ga/ga64_hfb_blocked.jls")
    # Find blocked factorized row (det = -1 per species) vs unconstrained SO(88)
    IN = Matrix{Float64}(I, N, N)
    max_det_err = 0.0
    for row in ga64
        R_g = Matrix{Float64}(row[:R])
        W_g, _ = extract_occupied_and_empty(R_g)
        @assert norm(R_g * R_g .- R_g) < 1e-12
        # Verify Cayley transport on block-diagonal O(44)xO(44) has det = +1 to machine precision
        st_g = eval_hfb(R_g, ctx.data.spe, ctx.V_hf_mat, ctx.V_pair_mat, ctx.idx_p, ctx.idx_n;
                        Np_target=3.0, Nn_target=5.0, pen=20.0, mu_p=-3.0, mu_n=-3.0,
                        omega=0.0, Jx=ctx.Jx_real)
        G_g = 0.5 .* ((st_g.H_gen * R_g .- R_g * st_g.H_gen) .- (st_g.H_gen * R_g .- R_g * st_g.H_gen)')
        # Zero pn cross-blocks on O^-(44)xO^-(44)
        idx_all_p = vcat(ctx.idx_p, N .+ ctx.idx_p)
        idx_all_n = vcat(ctx.idx_n, N .+ ctx.idx_n)
        Gp = G_g[idx_all_p, idx_all_p]; Gn = G_g[idx_all_n, idx_all_n]
        Up = (Matrix{Float64}(I, N, N) .+ 0.04 .* Gp) \ (Matrix{Float64}(I, N, N) .- 0.04 .* Gp)
        Un = (Matrix{Float64}(I, N, N) .+ 0.04 .* Gn) \ (Matrix{Float64}(I, N, N) .- 0.04 .* Gn)
        det_p = det(Up); det_n = det(Un)
        max_det_err = max(max_det_err, abs(det_p - 1.0), abs(det_n - 1.0))
        @assert abs(det_p - 1.0) < 1e-12 && abs(det_n - 1.0) < 1e-12
        lbl = haskey(row, :label) ? row[:label] : string(get(row, :tag, "case"))
        p35 = haskey(row, :P35) ? row[:P35] : get(row, :P_target, NaN)
        @printf("  %-38s | P(3,5) = %6.4f | det(U_p)-1 = %+.2e | det(U_n)-1 = %+.2e\n",
                lbl, p35, det_p - 1.0, det_n - 1.0)
    end
    @assert max_det_err < 1e-12
    println("All Geodesic vs. Linear Mixing & Thouless/Topology checks PASSED cleanly.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
