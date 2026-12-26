#!/usr/bin/env julia
#=
Self-Concordant Operator Exponential & Para-Kahler Log-Det Barrier Flow on NVIDIA GB10
======================================================================================
1. Matrix Exponential & Log-Det Remainder Around the Identity via GPU Ozaki2CRT:
   - Verifies exp(H) - I - H >= 0 (PSD remainder) and -logdet(I - H) - Tr(H) >= 0,
   - Verifies Nesterov-Nemirovski matrix 3rd-order barrier inequality
     |phi'''(A)[H,H,H]| <= 2 * (phi''(A)[H,H])^(3/2) using Ozaki2CRT.crt_dgemm!.
2. Para-Kahler Double-Barrier Self-Concordance on (0, 1) & Singularity-Preventing Flow:
   - Starts 64x64 density R0 near singular boundary: eigmin = 1e-7, eigmax = 1 - 1e-7,
   - Confirms undamped Newton step leaves (0, 1) (boundary singularity),
   - Executes damped self-concordant Dikin-Newton flow alpha_k = 1 / (1 + lambda_k):
     * lambda_k / (1 + lambda_k) < 1 at every iteration (exact Dikin barrier protection),
     * 0 < eigmin(R_k) < eigmax(R_k) < 1 at every iteration,
     * Monotone free-energy descent matching exact Fermi-Dirac R_* = (I + exp(H_mu/T))^-1.
=#

using CUDA
using LinearAlgebra
using Printf
using Random

BLAS.set_num_threads(2)
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

const SC_REPORT_PATH = joinpath(@__DIR__, "runs", "self_concordant_parakahler_flow_report.txt")

function gpu_crt_mul(A::Matrix{Float64}, B::Matrix{Float64})
    d = size(A, 1)
    p = max(64, d)
    Ap = zeros(Float64, p, p); Bp = zeros(Float64, p, p)
    Ap[1:d, 1:d] .= A; Bp[1:d, 1:d] .= B
    dA = CuMatrix{Float64}(Ap); dB = CuMatrix{Float64}(Bp); dC = CUDA.zeros(Float64, p, p)
    Ozaki2CRT.crt_dgemm!(dC, dA, dB; num_moduli=15)
    CUDA.synchronize()
    return Array(dC)[1:d, 1:d]
end

function free_energy_val(H_mu::Matrix{Float64}, R::Matrix{Float64}, T::Float64)
    ev = eigvals(Symmetric(0.5 .* (R .+ R')))
    S_bin = sum(r -> (r * log(r) + (1.0 - r) * log(1.0 - r)), ev)
    return tr(H_mu * R) + T * S_bin
end

function run_suite()
    lines = String[]
    function logline(s::String)
        println(s); flush(stdout); push!(lines, s)
    end
    t0 = time()
    rng = MersenneTwister(202699)

    logline("==================================================================================")
    logline("Self-Concordant Operator Exponential & Para-Kahler Dikin Flow on NVIDIA GB10")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    # Part 1: Operator Exp & Log-Det Remainders + Matrix Self-Concordance on GPU Ozaki2CRT
    N_dim = 64
    min_exp_rem_eig = Inf
    min_log_rem = Inf
    max_sc_ratio = 0.0
    max_crt_err = 0.0

    for trial in 1:10
        M1 = randn(rng, Float64, N_dim, N_dim)
        H = 0.5 .* (M1 .+ M1')
        H .*= (0.65 / opnorm(H, 2)) # ||H||_2 = 0.65 < 1

        exp_rem = exp(Symmetric(H)) - I - H
        min_exp_rem_eig = min(min_exp_rem_eig, eigmin(Symmetric(0.5 .* (exp_rem .+ exp_rem'))))

        log_rem = -logdet(Symmetric(I - H)) - tr(H)
        min_log_rem = min(min_log_rem, log_rem)

        M2 = randn(rng, Float64, N_dim, N_dim)
        A = 0.5 .* (M2 * M2') + 0.5 * I # SPD matrix A in S^N_{++}
        Ainv = inv(Symmetric(A))

        # B = A^-1 H computed via GPU Ozaki2CRT
        B_crt = gpu_crt_mul(Matrix(Ainv), H)
        B_ref = Matrix(Ainv) * H
        max_crt_err = max(max_crt_err, norm(B_crt - B_ref) / max(1.0, norm(B_ref)))

        B2_crt = gpu_crt_mul(B_crt, B_crt)
        B3_crt = gpu_crt_mul(B2_crt, B_crt)
        hess_phi = tr(B2_crt)
        third_phi = -2.0 * tr(B3_crt)
        sc_ratio = abs(third_phi) / (2.0 * hess_phi^(1.5))
        max_sc_ratio = max(max_sc_ratio, sc_ratio)
    end

    logline("\n1. Part 1 — Operator Exponential & Log-Det Remainders + GPU Ozaki2CRT Barrier:")
    logline(@sprintf("   min_eig(exp(H) - I - H)                     = %.3e (target >= 0)", min_exp_rem_eig))
    logline(@sprintf("   min(-logdet(I - H) - Tr(H))                 = %.3e (target >= 0)", min_log_rem))
    logline(@sprintf("   Max self-concordant ratio |phi'''|/(2 phi''^1.5) = %.6f (<= 1.0)", max_sc_ratio))
    logline(@sprintf("   GPU Ozaki2CRT A^-1 H rel_err                = %.3e", max_crt_err))
    @assert min_exp_rem_eig >= -1e-13
    @assert min_log_rem >= -1e-14
    @assert max_sc_ratio <= 1.0 + 1e-12
    @assert max_crt_err < 1e-14

    # Part 2: Singularity-Preventing Self-Concordant Para-Kahler Dikin Flow on 0 < R < I
    Qh = Matrix(qr(randn(rng, Float64, N_dim, N_dim)).Q)
    eigs_H = collect(range(-12.0, 14.0, length=N_dim))
    T_mev = 1.5
    H_mu = Qh * Diagonal(eigs_H) * Qh'
    H_mu = 0.5 .* (H_mu .+ H_mu')

    # Initialize dangerously close to singular faces 0 and 1: eigmin = 1e-7, eigmax = 1 - 1e-7
    Q0 = Matrix(qr(randn(rng, Float64, N_dim, N_dim)).Q)
    occ0 = collect(range(1e-7, 1.0 - 1e-7, length=N_dim))
    R = Q0 * Diagonal(occ0) * Q0'
    R = 0.5 .* (R .+ R')

    # Verify that an undamped Para-Kähler/Euclidean Newton step immediately hits boundary singularities!
    F0 = eigen(Symmetric(R))
    ev0 = F0.values; V0 = F0.vectors
    G0_eig = V0' * H_mu * V0 + Diagonal(T_mev .* log.(ev0 ./ (1.0 .- ev0)))
    # Inverse Dikin barrier / Hessian weighted step
    D0 = zeros(Float64, N_dim, N_dim)
    for j in 1:N_dim, i in 1:N_dim
        if abs(ev0[i] - ev0[j]) < 1e-10
            D0[i, j] = T_mev * (1.0 / ev0[i] + 1.0 / (1.0 - ev0[i]))
        else
            l1 = (log(ev0[i]) - log(ev0[j])) / (ev0[i] - ev0[j])
            l2 = (log(1.0 - ev0[j]) - log(1.0 - ev0[i])) / (ev0[i] - ev0[j])
            D0[i, j] = T_mev * (l1 + l2)
        end
    end
    step_undamped = -V0 * (G0_eig ./ D0) * V0'
    R_undamped = 0.5 .* ((R .+ step_undamped) .+ (R .+ step_undamped)')
    undamped_lmin = eigmin(Symmetric(R_undamped))
    undamped_lmax = eigmax(Symmetric(R_undamped))
    @assert (undamped_lmin <= 0.0) || (undamped_lmax >= 1.0) "Expected undamped Newton step to breach (0,1)!"

    function barrier_free_energy(Hm::Matrix{Float64}, Rm::Matrix{Float64}, T::Float64, mu_b::Float64)
        ev_b = eigvals(Symmetric(0.5 .* (Rm .+ Rm')))
        S_b = sum(r -> (r * log(r) + (1.0 - r) * log(1.0 - r) - mu_b * (log(r) + log(1.0 - r))), ev_b)
        return tr(Hm * Rm) + T * sum(r -> (r * log(r) + (1.0 - r) * log(1.0 - r)), ev_b) -
               mu_b * sum(r -> (log(r) + log(1.0 - r)), ev_b)
    end

    # Self-concordant Para-Kahler barrier central-path schedule mu -> 0
    F_init = free_energy_val(H_mu, R, T_mev)
    max_dikin_step = 0.0
    min_lam_seen = Inf
    max_lam_seen = 0.0
    monotone = true
    iters_done = 0
    grad_norm = Inf

    for (mu_b, stage_iters, stage_tol) in ((0.5, 45, 1e-4), (0.05, 40, 1e-5), (1e-3, 35, 1e-7), (1e-6, 30, 1e-9), (0.0, 40, 1e-11))
        Phi_curr = barrier_free_energy(H_mu, R, T_mev, mu_b)
        for _ in 1:stage_iters
            iters_done += 1
            F_r = eigen(Symmetric(R))
            ev = F_r.values; V = F_r.vectors
            min_lam_seen = min(min_lam_seen, ev[1])
            max_lam_seen = max(max_lam_seen, ev[end])
            @assert 0.0 < ev[1] && ev[end] < 1.0 "Singularity reached at iter $iters_done!"

            G_tot = V' * H_mu * V + Diagonal(T_mev .* log.(ev ./ (1.0 .- ev)) .- mu_b .* (1.0 ./ ev .- 1.0 ./ (1.0 .- ev)))
            grad_norm = norm(G_tot)
            grad_norm < stage_tol && break

            H_tot = zeros(Float64, N_dim, N_dim)
            W_dikin = zeros(Float64, N_dim, N_dim)
            @inbounds for j in 1:N_dim, i in 1:N_dim
                d_ent = if abs(ev[i] - ev[j]) < 1e-10
                    T_mev * (1.0 / ev[i] + 1.0 / (1.0 - ev[i]))
                else
                    l1 = (log(ev[i]) - log(ev[j])) / (ev[i] - ev[j])
                    l2 = (log(1.0 - ev[j]) - log(1.0 - ev[i])) / (ev[i] - ev[j])
                    T_mev * (l1 + l2)
                end
                w_ij = 1.0 / (ev[i] * ev[j]) + 1.0 / ((1.0 - ev[i]) * (1.0 - ev[j]))
                W_dikin[i, j] = w_ij
                H_tot[i, j] = d_ent + mu_b * w_ij
            end
            S_eig = -(G_tot ./ H_tot)
            lam_dikin = sqrt(sum(W_dikin[i, j] * S_eig[i, j]^2 for i in 1:N_dim, j in 1:N_dim))
            alpha = 1.0 / (1.0 + lam_dikin)
            dikin_eff = lam_dikin / (1.0 + lam_dikin)
            @assert dikin_eff < 1.0
            max_dikin_step = max(max_dikin_step, dikin_eff)

            dR = V * (alpha .* S_eig) * V'
            R = 0.5 .* ((R .+ dR) .+ (R .+ dR)')
            Phi_next = barrier_free_energy(H_mu, R, T_mev, mu_b)
            (Phi_next > Phi_curr + 1e-10) && (monotone = false)
            Phi_curr = Phi_next
        end
    end
    F_curr = free_energy_val(H_mu, R, T_mev)

    # Exact Fermi-Dirac fixed point R_* = (I + exp(H_mu / T))^-1
    f_exact = 1.0 ./ (1.0 .+ exp.(eigs_H ./ T_mev))
    R_exact = Qh * Diagonal(f_exact) * Qh'
    F_exact = free_energy_val(H_mu, R_exact, T_mev)
    sol_err = norm(R - R_exact) / norm(R_exact)
    fe_err = abs(F_curr - F_exact)

    # Scalar Para-Kahler barrier self-concordance scan on (0, 1)
    max_scalar_sc = 0.0
    for r in (1e-6, 1e-3, 0.05, 0.25, 0.5, 0.75, 0.99, 1.0 - 1e-6)
        h2 = 1.0 / r^2 + 1.0 / (1.0 - r)^2
        h3 = 2.0 / (1.0 - r)^3 - 2.0 / r^3
        ratio = h3^2 / (4.0 * h2^3)
        max_scalar_sc = max(max_scalar_sc, ratio)
        @assert ratio <= 1.0 + 1e-14
    end

    logline("\n2. Part 2 — Singularity-Preventing Self-Concordant Para-Kahler Flow (0 < R < I):")
    logline(@sprintf("   Undamped Newton breach check : eigmin=%.2e, eigmax=%.2e (singularity hit!)",
                     undamped_lmin, undamped_lmax))
    logline(@sprintf("   Damped Dikin flow (%2d it)    : F=%.6f -> %.6f (exact=%.6f, |ΔF|=%.2e)",
                     iters_done, F_init, F_curr, F_exact, fe_err))
    logline(@sprintf("   Barrier safety & convergence : max_dikin_step=%.6f < 1 | range=[%.2e, %.8f]",
                     max_dikin_step, min_lam_seen, max_lam_seen))
    logline(@sprintf("   Exact Fermi-Dirac rel_err    = %.3e | grad=%.2e | scalar (Phi''')^2/(4 Phi''^3)<=%.6f",
                     sol_err, grad_norm, max_scalar_sc))

    @assert monotone
    @assert max_dikin_step < 1.0
    @assert 0.0 < min_lam_seen && max_lam_seen < 1.0
    @assert grad_norm < 1e-10
    @assert sol_err < 1e-11 && fe_err < 1e-11

    logline(@sprintf("\nRuntime: %.2f s", time() - t0))
    logline("ALL_SELF_CONCORDANT_PARAKAHLER_FLOW_CHECKS_PASSED")
    mkpath(dirname(SC_REPORT_PATH))
    write(SC_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", SC_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_suite()
end
