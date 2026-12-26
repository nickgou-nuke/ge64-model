#!/usr/bin/env julia
"""
Black-box acceptance & regression suite for SO(2M) TDRHB + Split-Krein Cayley/[2/2] Pade-Cayley
propagator over the Ozaki-II CRT INT8 GEMM backend (GPU GB10 + CPU emulation).

Exercises:
1. Ozaki2CRT.crt_dgemm_cpu! and GPU crt_dgemm! fidelity (1e-14..1e-16) on random,
   wide-dynamic-range, and ill-conditioned doubled-real matrices.
2. Double-bracket sign-guard identity, Jacobi identity [[R,H],J] == [R,[H,J]],
   Omega_comm J-commutant projection, and strict energy descent vs uphill sign flip.
3. Doubled-real SO(2M) Cayley & [2/2] Pade-Cayley propagation via
   tdrhb_so2m_majorana_dualqgt_gb10.jl Part 4 operators (split_krein_omega_comm,
   ozaki2_ns_inverse, ozaki2_drazin_schulz_whiten, ozaki2_cayley_or_pade22_step,
   ozaki2_metriplectic_cooling_step) under both GPU and CPU Ozaki-II emulation.
4. Writes /home/goutev/ge64-model/runs/tdrhb_so2m_ozaki2_report.txt with
   ALL_TDRHB_SO2M_OZAKI2_CHECKS_PASSED.
"""

const _HAS_CUDA_TEST = try
    using CUDA
    CUDA.allowscalar(false)
    true
catch
    false
end

using LinearAlgebra
BLAS.set_num_threads(1)

using Printf
using Random

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

include(joinpath(@__DIR__, "ozaki2_drazin_pinv.jl"))
using .Ozaki2DrazinPinv

include(joinpath(@__DIR__, "scripts", "experiments", "tdrhb_so2m_majorana_dualqgt_gb10.jl"))

const REPORT_PATH_OZ2 = joinpath(@__DIR__, "runs", "tdrhb_so2m_ozaki2_report.txt")

function make_doubled_real_test_pair(rng::AbstractRNG, m_c::Int;
                                     cond_exp::Float64=0.0,
                                     dyn_scale::Float64=1.0)
    U1 = Matrix(qr(randn(rng, ComplexF64, m_c, m_c)).Q)
    V1 = Matrix(qr(randn(rng, ComplexF64, m_c, m_c)).Q)
    U2 = Matrix(qr(randn(rng, ComplexF64, m_c, m_c)).Q)
    V2 = Matrix(qr(randn(rng, ComplexF64, m_c, m_c)).Q)

    sig = cond_exp == 0.0 ? ones(m_c) : exp.(range(0.0, -cond_exp * log(10.0); length=m_c))
    row_s = dyn_scale == 1.0 ? ones(m_c) : exp.(range(-0.5 * log(dyn_scale), 0.5 * log(dyn_scale); length=m_c))
    col_s = dyn_scale == 1.0 ? ones(m_c) : exp.(range(0.5 * log(dyn_scale), -0.5 * log(dyn_scale); length=m_c))

    A_c = Diagonal(row_s) * (U1 .* sig') * V1'
    B_c = V2 * (Diagonal(sig) * U2') * Diagonal(col_s)
    return Ozaki2CRT.doubled_real_embed(A_c), Ozaki2CRT.doubled_real_embed(B_c)
end

function run_tdrhb_so2m_ozaki2_tests()
    t0 = time()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    use_gpu = Ozaki2CRT.has_gb10_ozaki2()
    logline("=== SO(2M) TDRHB Split-Krein Ozaki-II Verification Suite ===")
    if use_gpu
        logline("Backend: GB10 CUDA GPU ($(CUDA.name(CUDA.device()))) + CPU Ozaki-II INT8 emulation")
    else
        logline("Backend: CPU Ozaki-II INT8 emulation (GB10 CUDA GPU unavailable)")
    end

    rng = MersenneTwister(20261218)

    # ------------------------------------------------------------------
    # 1. Doubled-Real Ozaki-II GEMM Fidelity (Random, Wide-Range, Ill-Cond)
    # ------------------------------------------------------------------
    logline("\n--- 1. Doubled-Real Ozaki-II GEMM Fidelity (1e-14..1e-16) ---")
    for (label, m_c, cond_exp, dyn_scale) in (
        ("Random", 32, 0.0, 1.0),          # 64x64 doubled-real
        ("WideDynRange", 32, 4.0, 1e8),    # 64x64, span 1e8, kappa=1e4
        ("IllConditioned", 32, 8.0, 1.0),  # 64x64, kappa=1e8
    )
        A_r, B_r = make_doubled_real_test_pair(rng, m_c; cond_exp=cond_exp, dyn_scale=dyn_scale)
        n_r = size(A_r, 1)
        C_cpu15 = Matrix{Float64}(undef, n_r, n_r)
        C_cpu16 = Matrix{Float64}(undef, n_r, n_r)
        Ozaki2CRT.crt_dgemm_cpu!(C_cpu15, A_r, B_r; num_moduli=15)
        Ozaki2CRT.crt_dgemm_cpu!(C_cpu16, A_r, B_r; num_moduli=16)

        C_bf = setprecision(BigFloat, 256) do
            Float64.(BigFloat.(A_r) * BigFloat.(B_r))
        end
        rel15 = norm(C_cpu15 .- C_bf) / norm(C_bf)
        rel16 = norm(C_cpu16 .- C_bf) / norm(C_bf)
        bwd16 = norm(C_cpu16 .- C_bf) / (norm(A_r) * norm(B_r))
        @assert bwd16 < 1e-14 "Backward error exceeded 1e-14 for $label: $bwd16"
        @assert rel15 < 1e-13 && rel16 < 1e-13 "Relative error exceeded 1e-13 for $label: ($rel15, $rel16)"

        if use_gpu
            Ag = CuMatrix{Float64}(A_r)
            Bg = CuMatrix{Float64}(B_r)
            Cg16 = CUDA.zeros(Float64, n_r, n_r)
            Ozaki2CRT.crt_dgemm!(Cg16, Ag, Bg; num_moduli=16)
            CUDA.synchronize()
            C_gpu16 = Array(Cg16)
            gpu_rel16 = norm(C_gpu16 .- C_bf) / norm(C_bf)
            gpu_cpu_diff = norm(C_gpu16 .- C_cpu16) / norm(C_bf)
            @assert gpu_rel16 < 1e-13 && gpu_cpu_diff < 1e-14
            logline(@sprintf("  %-14s (2N=%3d): CPU15=%.2e | CPU16=%.2e | GPU16=%.2e | bwd16=%.2e | CPU/GPU=%.2e",
                             label, n_r, rel15, rel16, gpu_rel16, bwd16, gpu_cpu_diff))
        else
            logline(@sprintf("  %-14s (2N=%3d): CPU15=%.2e | CPU16=%.2e | bwd16=%.2e",
                             label, n_r, rel15, rel16, bwd16))
        end
    end

    # Also verify 256x256 GPU/CPU parity on ill-conditioned doubled-real matrices (min_dim=256)
    A_256, B_256 = make_doubled_real_test_pair(rng, 128; cond_exp=6.0, dyn_scale=1e6)
    C_cpu_256 = Matrix{Float64}(undef, 256, 256)
    Ozaki2CRT.ozaki2_gemm!(C_cpu_256, A_256, B_256; num_moduli=16, backend=:cpu_ozaki2)
    if use_gpu
        C_gpu_256 = Matrix{Float64}(undef, 256, 256)
        Ozaki2CRT.ozaki2_gemm!(C_gpu_256, A_256, B_256; num_moduli=16, min_dim=256, backend=:auto)
        diff_256 = norm(C_gpu_256 .- C_cpu_256) / (norm(A_256) * norm(B_256))
        @assert diff_256 < 1e-14
        logline(@sprintf("  TensorCore-256 (2N=256, kappa=1e6, scale=1e6): GPU vs CPU bwd_diff=%.2e", diff_256))
    end

    # ------------------------------------------------------------------
    # 2. Sign-Guard, Jacobi Identity, J-Commutant Omega_comm & Energy Sign
    # ------------------------------------------------------------------
    logline("\n--- 2. Sign-Guard, Jacobi Identity & J-Commutant Energy Sign Separation ---")
    # 2x2 strict witness matching Lean sign_guard_strict_witness_mat2 (-2 < 0 < 2)
    R2 = [1.0 0.0; 0.0 0.0]
    H2 = [0.0 1.0; 1.0 0.0]
    J2 = [1.0 0.0; 0.0 1.0]
    sk2 = split_krein_omega_comm(R2, H2, J2; backend=:cpu_ozaki2, num_moduli=16)
    @assert abs(sk2.tr_eff_desc - (-2.0)) < 1e-14 && abs(sk2.tr_eff_uph - 2.0) < 1e-14
    @assert abs(sk2.tr_comm_desc - (-2.0)) < 1e-14 && abs(sk2.tr_comm_uph - 2.0) < 1e-14

    # Doubled-real Nambu space (M=8 => 4M=32) with non-commuting Krein boost [H, J] != 0
    M = 8
    I_M = Matrix{Float64}(I, M, M)
    I_2M = Matrix{Float64}(I, 2 * M, 2 * M)
    I_4M = Matrix{Float64}(I, 4 * M, 4 * M)
    Sig_x = [zeros(M, M) I_M; I_M zeros(M, M)]
    Sig_eff = [Sig_x zeros(2 * M, 2 * M); zeros(2 * M, 2 * M) -Sig_x]
    J_doubled = [zeros(2 * M, 2 * M) -I_2M; I_2M zeros(2 * M, 2 * M)]
    eta0 = diagm(vcat(ones(M), -ones(M)))
    J_sk = [eta0 zeros(2 * M, 2 * M); zeros(2 * M, 2 * M) eta0]

    U_m = Matrix(qr(randn(rng, ComplexF64, M, M)).Q)
    P_occ = 0.5 .* (U_m[:, 1:div(M, 2)] * U_m[:, 1:div(M, 2)]' .+
                    (U_m[:, 1:div(M, 2)] * U_m[:, 1:div(M, 2)]')')
    R0_c = [P_occ zeros(ComplexF64, M, M);
            zeros(ComplexF64, M, M) (Matrix{ComplexF64}(I, M, M) .- conj.(P_occ))]
    R0 = Ozaki2CRT.doubled_real_embed(R0_c)

    h11 = Matrix(Symmetric(randn(rng, M, M)))
    B12 = Matrix(Symmetric(0.5 .* randn(rng, M, M)))
    H_c = ComplexF64.([h11 zeros(M, M); zeros(M, M) -h11] .+ [zeros(M, M) B12; -B12 zeros(M, M)])
    H0 = Ozaki2CRT.doubled_real_embed(H_c)
    @assert norm(H0 * J_sk .- J_sk * H0) > 0.5 "[H0, J_sk] must be nonzero"
    @assert norm(J_sk * H0' * J_sk .- H0) < 1e-13 "H0 must be Krein-Hermitian"

    sk_dr = split_krein_omega_comm(R0, H0, J_sk; backend=:cpu_ozaki2, num_moduli=16)
    # Explicit Jacobi identity check: [[R, H], J] == [R, [H, J]]
    jac_lhs = (sk_dr.Omega_eff * J_sk) .- (J_sk * sk_dr.Omega_eff)
    HJ = (H0 * J_sk) .- (J_sk * H0)
    jac_rhs = (R0 * HJ) .- (HJ * R0)
    jac_err = norm(jac_lhs .- jac_rhs)
    @assert jac_err < 1e-13 "Jacobi identity [[R, H], J] == [R, [H, J]] failed: $jac_err"
    @assert sk_dr.tr_comm_desc < 0.0 < sk_dr.tr_comm_uph
    @assert abs(sk_dr.tr_comm_desc + sk_dr.frob_sq) / max(1.0, sk_dr.frob_sq) < 1e-13
    logline(@sprintf("  2x2 witness=(-2, +2) OK | Jacobi err=%.2e | tr(H[Ω_comm,R])=%.4f == -||Ω_comm||_F²=%.4f < 0 < uphill=%.4f",
                     jac_err, sk_dr.tr_comm_desc, -sk_dr.frob_sq, sk_dr.tr_comm_uph))

    # ------------------------------------------------------------------
    # 3. SO(2M) Cayley & [2/2] Pade-Cayley + Whitener (CPU & GPU)
    # ------------------------------------------------------------------
    logline("\n--- 3. SO(2M) Cayley & [2/2] Pade-Cayley Propagation + Iterative Ozaki Moore-Penrose/Drazin Whitener ---")
    for (mode, inv_mode, bk) in (
        (:cayley, :ns, :cpu_ozaki2),
        (:pade22, :ns, :cpu_ozaki2),
        (:pade22, :lu, :cpu_ozaki2),
    )
        # Conservative step preserving [R, J_doubled] == 0 and Bogoliubov symmetry
        H_cons = Ozaki2CRT.doubled_real_embed(ComplexF64.([h11 zeros(M, M); zeros(M, M) -h11]))
        Om_cons = Ozaki2CRT.doubled_real_embed(1.0im .* ComplexF64.([h11 zeros(M, M); zeros(M, M) -h11]))
        R_cons = copy(R0)
        for _ in 1:5
            R_cons = ozaki2_cayley_or_pade22_step(R_cons, Om_cons, 0.01;
                                                  mode=mode, inv_mode=inv_mode,
                                                  backend=bk, num_moduli=16)
        end
        R_cons_c = Ozaki2CRT.doubled_real_extract(R_cons)
        @assert norm(R_cons * R_cons .- R_cons) < 1e-12
        @assert norm(R_cons .- R_cons') < 1e-13
        @assert norm(R_cons * J_doubled .- J_doubled * R_cons) < 1e-13
        @assert norm(Sig_eff * R_cons * Sig_eff .- (I_4M .- R_cons)) < 1e-12
        @assert norm(Sig_x * R_cons_c * Sig_x .- (Matrix{ComplexF64}(I, 2 * M, 2 * M) .- conj.(R_cons_c))) < 1e-12

        # Metriplectic cooling trajectory under H0 with [H0, J_sk] != 0
        R_cool = copy(R0)
        E0 = tr(H0 * R_cool)
        E_prev = E0
        for _ in 1:8
            res = ozaki2_metriplectic_cooling_step(R_cool, H0, J_sk;
                                                   tau=0.05, mode=mode, inv_mode=inv_mode,
                                                   backend=bk, num_moduli=16)
            @assert res.E_after < res.E_before
            @assert res.E_after <= E_prev + 1e-13
            E_prev = res.E_after
            R_cool = res.R_next
            R_cool_c = Ozaki2CRT.doubled_real_extract(R_cool)
            @assert norm(R_cool * R_cool .- R_cool) < 1e-12
            @assert norm(R_cool .- R_cool') < 1e-13
            @assert norm(R_cool * J_sk .- J_sk * R_cool) < 1e-13
            @assert norm(R_cool * J_doubled .- J_doubled * R_cool) < 1e-13
            @assert norm(Sig_eff * R_cool * Sig_eff .- (I_4M .- R_cool)) < 1e-12
            @assert norm(Sig_x * R_cool_c * Sig_x .- (Matrix{ComplexF64}(I, 2 * M, 2 * M) .- conj.(R_cool_c))) < 1e-12
        end
        logline(@sprintf("  %-6s (%s, %-10s): E=%.4f -> %.4f (ΔE=%.4f) | invariants & Bogoliubov OK",
                         string(mode), string(inv_mode), string(bk), E0, E_prev, E_prev - E0))
    end

    # Drazin-Schulz whitener check on rank-deficient symmetric PSD operator (dim=64, rank=48)
    U_w = Matrix(qr(randn(rng, 64, 64)).Q)
    ev_w = vcat(exp.(range(0.0, -4.0; length=48)), zeros(16))
    N_psd = 0.5 .* (U_w * Diagonal(ev_w) * U_w' .+ (U_w * Diagonal(ev_w) * U_w')')
    ds = ozaki2_drazin_schulz_whiten(N_psd; tol=1e-12, maxiter=60, backend=:cpu_ozaki2, num_moduli=16)
    # Cond-aware tolerances: rounding ~eps amplifies to ~eps*cond
    cond_est = maximum(ev_w[ev_w .> 1e-12]) / minimum(ev_w[ev_w .> 1e-12])
    mp_tol = max(1e-12, 1e-11 * cond_est)
    whitener_tol = max(1e-12, 1e-11 * cond_est)
    P_exact = U_w[:, 1:48] * U_w[:, 1:48]'
    X_exact = U_w[:, 1:48] * Diagonal(1.0 ./ ev_w[1:48]) * U_w[:, 1:48]'
    @assert ds.converged && ds.iters > 0 "Schulz/coupled whitener did not converge"
    @assert ds.proj_idem < 1e-12 "Projector idempotency failed: $(ds.proj_idem)"
    @assert ds.mp_left < mp_tol "MP left failed: $(ds.mp_left) > $(mp_tol)"
    @assert ds.mp_pinv < mp_tol "MP pinv failed: $(ds.mp_pinv) > $(mp_tol)"
    @assert ds.whitener_err < whitener_tol "Whitener residual failed: $(ds.whitener_err) > $(whitener_tol)"
    @assert ds.mp_reflexive < mp_tol && ds.mp_selfadjoint < mp_tol
    @assert norm(ds.P .- P_exact) / norm(P_exact) < 1e-9
    @assert norm(ds.X .- X_exact) / norm(X_exact) < 1e-8
    logline(@sprintf("  Inductive Ozaki Schulz/coupled Whitener (64x64, rank=48, %d iters): ||P²-P||=%.2e | rel ||XNX-X||=%.2e | ||PN-N||=%.2e | ||NP-N||=%.2e",
                     ds.iters, ds.proj_idem, ds.whitener_err, ds.mp_left, ds.mp_pinv))

    # Regression test: rank-deficient PSD with multi-scale spectrum (cond=1e4 on active range + zero nullspace)
    ev_w4 = vcat(exp.(range(0.0, -4.0 * log(10.0); length=48)), zeros(16))
    N_psd4 = 0.5 .* (U_w * Diagonal(ev_w4) * U_w' .+ (U_w * Diagonal(ev_w4) * U_w')')
    ds4 = ozaki2_drazin_schulz_whiten(N_psd4; tol=1e-12, maxiter=200, backend=:cpu_ozaki2, num_moduli=16)
    cond_est4 = maximum(ev_w4[ev_w4 .> 1e-12]) / minimum(ev_w4[ev_w4 .> 1e-12])
    whitener_tol4 = max(1e-12, 1e-11 * cond_est4)
    mp_tol4 = max(1e-12, 1e-11 * cond_est4)
    P_exact4 = U_w[:, 1:48] * U_w[:, 1:48]'
    X_exact4 = U_w[:, 1:48] * Diagonal(1.0 ./ ev_w4[1:48]) * U_w[:, 1:48]'
    @assert ds4.converged && ds4.iters > 0 "Conditioned Schulz/coupled whitener did not converge" 
    @assert ds4.proj_idem < 1e-12 "Projector idempotency failed: $(ds4.proj_idem)"
    @assert ds4.mp_left < mp_tol4 "MP left failed: $(ds4.mp_left) > $(mp_tol4)"
    @assert ds4.mp_pinv < mp_tol4 "MP pinv failed: $(ds4.mp_pinv) > $(mp_tol4)"
    @assert ds4.whitener_err < whitener_tol4 "Whitener residual $(ds4.whitener_err) exceeds cond-aware tol $(whitener_tol4)"
    @assert ds4.mp_reflexive < mp_tol4 && ds4.mp_selfadjoint < mp_tol4
    @assert norm(ds4.P .- P_exact4) / norm(P_exact4) < 1e-8
    @assert norm(ds4.X .- X_exact4) / norm(X_exact4) < 1e-7
    PN_test = similar(N_psd4); NP_test = similar(N_psd4)
    Ozaki2CRT.crt_dgemm_cpu!(PN_test, ds4.P, N_psd4; num_moduli=16)
    Ozaki2CRT.crt_dgemm_cpu!(NP_test, N_psd4, ds4.P; num_moduli=16)
    comm_err = norm(PN_test .- NP_test)
    @assert comm_err < 1e-10 "Cartan-sector commutation [P,N]=0 failed: $comm_err"
    logline(@sprintf("  Inductive Ozaki Schulz/coupled Whitener (64x64, rank=48, cond=1e4, %d iters): ||P²-P||=%.2e | rel ||XNX-X||=%.2e | ||PN-N||=%.2e | ||NP-N||=%.2e | [P,N]=%.2e",
                     ds4.iters, ds4.proj_idem, ds4.whitener_err, ds4.mp_left, ds4.mp_pinv, comm_err))

    # GPU Ozaki-II SO(2M) step check when GB10 GPU is available (M=64 => 4M=256 >= min_dim=256)
    if use_gpu
        M_g = 64
        N4_g = 4 * M_g
        I_Mg = Matrix{Float64}(I, M_g, M_g)
        I_2Mg = Matrix{Float64}(I, 2 * M_g, 2 * M_g)
        I_4Mg = Matrix{Float64}(I, N4_g, N4_g)
        Sig_xg = [zeros(M_g, M_g) I_Mg; I_Mg zeros(M_g, M_g)]
        Sig_effg = [Sig_xg zeros(2 * M_g, 2 * M_g); zeros(2 * M_g, 2 * M_g) -Sig_xg]
        J_dg = [zeros(2 * M_g, 2 * M_g) -I_2Mg; I_2Mg zeros(2 * M_g, 2 * M_g)]
        eta0_g = diagm(vcat(ones(M_g), -ones(M_g)))
        J_skg = [eta0_g zeros(2 * M_g, 2 * M_g); zeros(2 * M_g, 2 * M_g) eta0_g]

        U_g = Matrix(qr(randn(rng, ComplexF64, M_g, M_g)).Q)
        P_g = 0.5 .* (U_g[:, 1:div(M_g, 2)] * U_g[:, 1:div(M_g, 2)]' .+
                      (U_g[:, 1:div(M_g, 2)] * U_g[:, 1:div(M_g, 2)]')')
        R_gc = [P_g zeros(ComplexF64, M_g, M_g);
                zeros(ComplexF64, M_g, M_g) (Matrix{ComplexF64}(I, M_g, M_g) .- conj.(P_g))]
        R_g = Ozaki2CRT.doubled_real_embed(R_gc)

        h_g = Matrix(Symmetric(0.25 .* randn(rng, M_g, M_g)))
        b_g = Matrix(Symmetric(0.2 .* randn(rng, M_g, M_g)))
        H_g = Ozaki2CRT.doubled_real_embed(ComplexF64.([h_g b_g; -b_g -h_g]))

        res_gpu = ozaki2_metriplectic_cooling_step(R_g, H_g, J_skg;
                                                   tau=0.04, mode=:pade22, inv_mode=:ns,
                                                   backend=:gpu_ozaki2, num_moduli=16, min_dim=256)
        res_cpu = ozaki2_metriplectic_cooling_step(R_g, H_g, J_skg;
                                                   tau=0.04, mode=:pade22, inv_mode=:ns,
                                                   backend=:cpu_ozaki2, num_moduli=16, min_dim=256)
        R_gn = res_gpu.R_next
        R_gnc = Ozaki2CRT.doubled_real_extract(R_gn)
        @assert res_gpu.E_after < res_gpu.E_before
        @assert norm(R_gn * R_gn .- R_gn) < 1e-12
        @assert norm(R_gn .- R_gn') < 1e-13
        @assert norm(R_gn * J_skg .- J_skg * R_gn) < 1e-13
        @assert norm(R_gn * J_dg .- J_dg * R_gn) < 1e-13
        @assert norm(Sig_effg * R_gn * Sig_effg .- (I_4Mg .- R_gn)) < 1e-12
        @assert norm(Sig_xg * R_gnc * Sig_xg .- (Matrix{ComplexF64}(I, 2 * M_g, 2 * M_g) .- conj.(R_gnc))) < 1e-12
        gpu_cpu_step_diff = norm(res_gpu.R_next .- res_cpu.R_next)
        @assert gpu_cpu_step_diff < 1e-13
        logline(@sprintf("  GPU SO(2M) [2/2] Pade-Cayley (M=64, 4M=256): E=%.4f -> %.4f | GPU/CPU step diff=%.2e",
                         res_gpu.E_before, res_gpu.E_after, gpu_cpu_step_diff))
    end

    elapsed = time() - t0
    logline(@sprintf("\nElapsed = %.2fs", elapsed))
    logline("ALL_TDRHB_SO2M_OZAKI2_CHECKS_PASSED")
    mkpath(dirname(REPORT_PATH_OZ2))
    write(REPORT_PATH_OZ2, join(lines, "\n") * "\n")
    logline("Report written to: $REPORT_PATH_OZ2")
end

run_tdrhb_so2m_ozaki2_tests()
