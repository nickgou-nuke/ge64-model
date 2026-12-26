#!/usr/bin/env julia
#=
Self-Concordant Operator Barrier, Exponential Remainder Around Identity, and
Singularity-Preventing Para-Kahler Dikin Gradient Flow on NVIDIA GB10.

Reuses `load_snt_mscheme`, `build_sparse_H`, `build_sparse_fock64`,
`fermi_occupation_and_free_energy`, and `kms_density_from_F` from
`dirac_walecka_dikin_cayley_tdrhb_gb10.jl`.
=#

using CUDA
using LinearAlgebra
using Printf

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "dirac_walecka_dikin_cayley_tdrhb_gb10.jl"))

const DIKIN_FLOW_REPORT_PATH = joinpath(@__DIR__, "runs", "self_concordant_dikin_parakahler_flow_report.txt")

function log_hermitian(A::Matrix{Float64})
    ev = eigen(Symmetric(0.5 .* (A .+ A')))
    @assert all(v -> v > 0.0, ev.values) "Expected strictly positive definite matrix"
    L = ev.vectors * diagm(log.(ev.values)) * ev.vectors'
    return 0.5 .* (L .+ L')
end

function inv_sqrt_hermitian(A::Matrix{Float64})
    ev = eigen(Symmetric(0.5 .* (A .+ A')))
    @assert all(v -> v > 0.0, ev.values)
    S = ev.vectors * diagm(1.0 ./ sqrt.(ev.values)) * ev.vectors'
    return 0.5 .* (S .+ S')
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    t0 = time()
    logline("==================================================================================")
    logline("Self-Concordant Operator Barrier, Exp-Remainder & Para-Kahler Dikin Flow (GB10)")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    snt_2n3n = joinpath(@__DIR__, "Ge64_Ca40core_chiEFT_2n3n.snt")
    data = load_snt_mscheme(snt_2n3n; A_target=64)
    H = build_sparse_H(data)
    V_fock = build_sparse_fock64(H)
    N = H.N
    A_val = 24.0
    T_low = 0.5

    # Converge reference low-T KMS state strictly inside Dikin polytope 0 < R_ref < I
    R_ref, _ = kms_density_from_F(real.(H.h), A_val, 1.5)
    for _ in 1:250
        st = fermi_occupation_and_free_energy(H, V_fock, R_ref, T_low)
        R_tar, _ = kms_density_from_F(st.F_int, A_val, T_low)
        R_next = 0.80 .* R_ref .+ 0.20 .* R_tar
        norm(R_next - R_ref) < 1e-13 && (R_ref = R_next; break)
        R_ref = R_next
    end
    st_ref = fermi_occupation_and_free_energy(H, V_fock, R_ref, T_low)
    eigs_ref = eigvals(Symmetric(R_ref))
    logline(@sprintf("\n--- 1. Exp-Remainder & Nesterov LogDet Self-Concordant Barrier (64Ge, T=%.1f MeV) ---", T_low))
    logline(@sprintf("  Converged KMS equilibrium: F_free=%.6f MeV | eig(R) in [%.3e, 1 - %.3e]",
                     st_ref.F_free, minimum(eigs_ref), 1.0 - maximum(eigs_ref)))

    # Part 1: Verify r_exp(X) = exp(X) - I - X > 0, Itakura-Saito LogDet Bregman identity, & 3rd-order Nesterov bound
    R_other, _ = kms_density_from_F(real.(H.h), A_val, 2.5)
    IdN = Matrix{Float64}(I, N, N)
    # Build log-relative matrix X = log(B^{-1/2} A B^{-1/2})
    Bmh = inv_sqrt_hermitian(R_other)
    M_rel = 0.5 .* (Bmh * R_ref * Bmh .+ (Bmh * R_ref * Bmh)')
    X_rel = log_hermitian(M_rel)
    r_exp = exp(X_rel) .- IdN .- X_rel
    r_exp_min = minimum(eigvals(Symmetric(0.5 .* (r_exp .+ r_exp'))))
    @assert r_exp_min > 0.0 "Expected strictly positive exponential remainder operator: $r_exp_min"

    # LogDet Bregman divergence D_{-logdet}(A || B) = -logdet(A) + logdet(B) + Tr(B^{-1}(A - B))
    d_logdet = -logdet(Symmetric(R_ref)) + logdet(Symmetric(R_other)) + tr(inv(Symmetric(R_other)) * (R_ref .- R_other))
    d_exp_rem = tr(r_exp)
    breg_err = abs(d_logdet - d_exp_rem) / max(1.0, abs(d_logdet))
    @assert breg_err < 1e-10 "LogDet Bregman vs Tr(exp_rem) identity error: $breg_err"

    # Verify Nesterov 3rd-order self-concordance |d^3 Phi[H,H,H]| <= 2 * (d^2 Phi[H,H])^(3/2) on Fermi-barrier Phi = -logdet(R) - logdet(I-R)
    H_pert = 0.5 .* ((R_other .- R_ref) .+ (R_other .- R_ref)')
    R_inv = inv(Symmetric(R_ref))
    IR_inv = inv(Symmetric(IdN .- R_ref))
    d2_R = tr((R_inv * H_pert)^2)
    d3_R = -2.0 * tr((R_inv * H_pert)^3)
    d2_IR = tr((IR_inv * H_pert)^2)
    d3_IR = 2.0 * tr((IR_inv * H_pert)^3)
    sc_ratio_R = abs(d3_R) / (2.0 * d2_R^(1.5))
    sc_ratio_IR = abs(d3_IR) / (2.0 * d2_IR^(1.5))
    @assert sc_ratio_R <= 1.0 + 1e-12 && sc_ratio_IR <= 1.0 + 1e-12

    logline(@sprintf("  Exp remainder min eig(exp(X)-I-X) = %.3e (> 0)", r_exp_min))
    logline(@sprintf("  Itakura-Saito / LogDet Bregman    = %.6f | Tr(r_exp) rel_err = %.2e", d_logdet, breg_err))
    logline(@sprintf("  Nesterov 3rd-order ratios (< 1)   : R-cone=%.4f, (I-R)-cone=%.4f", sc_ratio_R, sc_ratio_IR))

    # Part 2: Singularity-Preventing Self-Concordant Damped Dikin Flow vs Unprotected Extrapolation
    logline("\n--- 2. Singularity Prevention & Monotonic Convergence on Live Stiff Low-T 64Ge ---")
    R_seed, _ = kms_density_from_F(real.(H.h), A_val, 3.0)

    # Demonstrate how an unprotected over-step in Euclidean density space leaves 0 <= R <= I!
    st0 = fermi_occupation_and_free_energy(H, V_fock, R_seed, T_low)
    R_tar0, _ = kms_density_from_F(st0.F_int, A_val, T_low)
    R_unprot = R_seed .+ 1.2 .* (R_tar0 .- R_seed)
    ev_unprot = eigvals(Symmetric(0.5 .* (R_unprot .+ R_unprot')))
    unprot_violated = (minimum(ev_unprot) < 0.0) || (maximum(ev_unprot) > 1.0)
    @assert unprot_violated "Expected unprotected overstep to exit (0, 1) occupancy polytope"

    # Canonical Para-Kahler Logit helpers preserving Tr(R) = A_val and 0 < R < I
    function to_logit(Rm::Matrix{Float64})
        ev = eigen(Symmetric(0.5 .* (Rm .+ Rm')))
        p = clamp.(ev.values, 1e-14, 1.0 - 1e-14)
        Th = ev.vectors * diagm(log.(p ./ (1.0 .- p))) * ev.vectors'
        return 0.5 .* (Th .+ Th')
    end
    function from_logit_exact_N(Th::Matrix{Float64})
        ev = eigen(Symmetric(0.5 .* (Th .+ Th')))
        lo, hi = -50.0, 50.0
        for _ in 1:85
            mid = 0.5 * (lo + hi)
            s = sum(1.0 / (1.0 + exp(clamp(-(th + mid), -60.0, 60.0))) for th in ev.values)
            if s > A_val; hi = mid; else; lo = mid; end
        end
        c = 0.5 * (lo + hi)
        p = [1.0 / (1.0 + exp(clamp(-(th + c), -60.0, 60.0))) for th in ev.values]
        Rm = ev.vectors * diagm(p) * ev.vectors'
        return 0.5 .* (Rm .+ Rm')
    end

    # Self-Concordant Damped Dikin Flow: alpha_k = 1 / (1 + lambda_k) in local Dikin norm
    R_cur = copy(R_seed)
    Th_cur = to_logit(R_cur)
    F_prev = fermi_occupation_and_free_energy(H, V_fock, R_cur, T_low).F_free
    min_eig_all = Inf
    max_eig_all = -Inf
    max_mono_viol = 0.0
    it_conv = 0
    alpha_first = 0.0
    alpha_last = 0.0
    res_final = Inf

    for it in 1:80
        it_conv = it
        st = fermi_occupation_and_free_energy(H, V_fock, R_cur, T_low)
        R_tar, mu = kms_density_from_F(st.F_int, A_val, T_low)
        dR = R_tar .- R_cur
        res_final = norm(dR)
        res_final < 1e-11 && break

        # Natural logit tangent delta_Theta = -(F_int - mu I)/T - Th_cur
        Th_tar = -(st.F_int .- mu .* IdN) ./ T_low
        dTh = Th_tar .- Th_cur

        # Local Nesterov self-concordant norm lambda_k = ||dTh||_Dikin / sqrt(A_val)
        # Note g_R(dR_inf, dR_inf) in logit coordinates equals Tr(R(I-R) dTh^2); normalize for step-control
        lam_k = sqrt(max(0.0, tr(R_cur * (IdN .- R_cur) * dTh * dTh) / A_val))
        alpha_k = 1.0 / (1.0 + lam_k)
        it == 1 && (alpha_first = alpha_k)
        alpha_last = alpha_k

        Th_try = Th_cur .+ alpha_k .* dTh
        R_try = from_logit_exact_N(Th_try)
        F_try = fermi_occupation_and_free_energy(H, V_fock, R_try, T_low).F_free
        # Line-search damping if nonlinear V_fock overshoots free energy
        bt = 0
        while F_try > F_prev + 1e-12 && bt < 8
            alpha_k *= 0.5
            bt += 1
            Th_try = Th_cur .+ alpha_k .* dTh
            R_try = from_logit_exact_N(Th_try)
            F_try = fermi_occupation_and_free_energy(H, V_fock, R_try, T_low).F_free
        end

        max_mono_viol = max(max_mono_viol, F_try - F_prev)
        Th_cur = to_logit(R_try)
        R_cur = R_try
        F_prev = F_try

        evs = eigvals(Symmetric(R_cur))
        min_eig_all = min(min_eig_all, minimum(evs))
        max_eig_all = max(max_eig_all, maximum(evs))
        @assert min_eig_all > 0.0 && max_eig_all < 1.0 "Dikin damped step exited open interior!"
    end

    dF_eq = abs(F_prev - st_ref.F_free)
    @assert res_final < 1e-10 "Damped Dikin flow did not converge: res=$res_final"
    @assert dF_eq < 1e-11 "Free energy mismatch vs KMS fixed point: $dF_eq"
    @assert max_mono_viol < 1e-11 "Free energy not monotonic: $max_mono_viol"

    logline(@sprintf("  Unprotected Euclidean step (1.2x) : EXITED polytope -> eig in [%.4f, %.4f]",
                     minimum(ev_unprot), maximum(ev_unprot)))
    logline(@sprintf("  Dikin Damped Flow alpha=1/(1+lam) : converged in %d iters (alpha: %.3f -> %.3f), res=%.2e",
                     it_conv, alpha_first, alpha_last, res_final))
    logline(@sprintf("  Strict Interior & Monotonicity    : eig(R) in [%.2e, 1-%.2e] | max ΔF_mono=%.2e | |ΔF_eq|=%.2e MeV",
                     min_eig_all, 1.0 - max_eig_all, max_mono_viol, dF_eq))

    logline(@sprintf("\nElapsed = %.2fs", time() - t0))
    logline("ALL_SELF_CONCORDANT_DIKIN_PARAKAHLER_FLOW_PASSED")
    mkpath(dirname(DIKIN_FLOW_REPORT_PATH))
    write(DIKIN_FLOW_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", DIKIN_FLOW_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
