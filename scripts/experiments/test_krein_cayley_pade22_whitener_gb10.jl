#!/usr/bin/env julia
#=
Unified R2 Verification Engine on NVIDIA GB10:
  Component 1: Sign-Corrected & J-Commutant-Symmetrized Doubled-Real Krein Cayley Rotor
               (2N = 256, non-commuting H with H^# = H and ||[H, J]||_F > 1.0)
               Modes: Symplectic (alpha = 0), Brockett SCF (K_symp = 0, alpha > 0),
               Joint Metriplectic (K_symp != 0, alpha > 0).
  Component 2: [2/2] Pade-Cayley Propagator (2N = 256) via Ozaki2CRT
               4th-order O(dt^5) error scaling vs exp(-A) & 500-step invariant conservation.
  Component 3: Range-Projected Newton-Schulz PSD Whitener (3A, n = 512, r = 384, kappa = 10)
               & Cline-Campbell-Meyer Drazin Inverse + Two-Stage Range Retraction (3B, n = 512, k = 2).

All GPU matrix multiplications with min(M, N, K) >= 256 route through Ozaki2CRT.crt_dgemm_auto!
with num_moduli = 16, min_dim = 256.
=#

using LinearAlgebra
BLAS.set_num_threads(2)

using CUDA
CUDA.allowscalar(false)

using Printf
using Random

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

const REPORT_PATH = joinpath(@__DIR__, "runs", "krein_cayley_pade22_whitener_report.txt")
const OZAKI_MODULI = 16
const OZAKI_MIN_DIM = 256

@inline function crt_gemm!(C::CuMatrix{Float64}, A::CuMatrix{Float64}, B::CuMatrix{Float64};
                           alpha::Float64=1.0, beta::Float64=0.0,
                           num_moduli::Int=OZAKI_MODULI, min_dim::Int=OZAKI_MIN_DIM)
    return Ozaki2CRT.crt_dgemm_auto!(C, A, B; alpha=alpha, beta=beta,
                                     num_moduli=num_moduli, min_dim=min_dim)
end

function gpu_mul(A_gpu::CuMatrix{Float64}, B_gpu::CuMatrix{Float64};
                 num_moduli::Int=OZAKI_MODULI, min_dim::Int=OZAKI_MIN_DIM)
    C_gpu = CUDA.zeros(Float64, size(A_gpu, 1), size(B_gpu, 2))
    crt_gemm!(C_gpu, A_gpu, B_gpu; num_moduli=num_moduli, min_dim=min_dim)
    return C_gpu
end

function gpu_comm!(out_gpu::CuMatrix{Float64}, A_gpu::CuMatrix{Float64}, B_gpu::CuMatrix{Float64},
                   tmp_gpu::CuMatrix{Float64}; num_moduli::Int=OZAKI_MODULI, min_dim::Int=OZAKI_MIN_DIM)
    crt_gemm!(out_gpu, A_gpu, B_gpu; num_moduli=num_moduli, min_dim=min_dim)
    crt_gemm!(tmp_gpu, B_gpu, A_gpu; num_moduli=num_moduli, min_dim=min_dim)
    @. out_gpu = out_gpu - tmp_gpu
    return out_gpu
end

function gpu_krein_sharp(J_gpu::CuMatrix{Float64}, X_gpu::CuMatrix{Float64},
                         tmp1::CuMatrix{Float64}, tmp2::CuMatrix{Float64};
                         num_moduli::Int=OZAKI_MODULI, min_dim::Int=OZAKI_MIN_DIM)
    Xt_gpu = CuMatrix{Float64}(transpose(X_gpu))
    crt_gemm!(tmp1, J_gpu, Xt_gpu; num_moduli=num_moduli, min_dim=min_dim)
    crt_gemm!(tmp2, tmp1, J_gpu; num_moduli=num_moduli, min_dim=min_dim)
    return copy(tmp2)
end

function gpu_j_symmetrize!(out_gpu::CuMatrix{Float64}, X_gpu::CuMatrix{Float64}, J_gpu::CuMatrix{Float64},
                           tmp1::CuMatrix{Float64}, tmp2::CuMatrix{Float64};
                           num_moduli::Int=OZAKI_MODULI, min_dim::Int=OZAKI_MIN_DIM)
    crt_gemm!(tmp1, J_gpu, X_gpu; num_moduli=num_moduli, min_dim=min_dim)
    crt_gemm!(tmp2, tmp1, J_gpu; num_moduli=num_moduli, min_dim=min_dim)
    @. out_gpu = 0.5 * (X_gpu + tmp2)
    return out_gpu
end

function cayley_rotor_real(Omega::Matrix{Float64}, tau::Float64)
    n = size(Omega, 1)
    Id = Matrix{Float64}(I, n, n)
    K = (0.5 * tau) .* Omega
    return (Id .- K) / (Id .+ K)
end

# ---------------------------------------------------------------------------
# Shared Doubled-Real Krein Carrier Construction (2N = 256)
# ---------------------------------------------------------------------------
function build_doubled_real_krein_system(; M::Int=64, seed::Int=20261218)
    rng = MersenneTwister(seed)
    N = 2 * M        # 128 per Krein sector
    N2 = 2 * N       # 256 total doubled-real space

    # Real complex structure I_C on R^N (N = 2M): I_C^2 = -I_N, I_C^T = -I_C
    I_M = Matrix{Float64}(I, M, M)
    Z_M = zeros(Float64, M, M)
    I_C = [Z_M -I_M; I_M Z_M]

    # Doubled-real Hermitian-symmetric Hamiltonian block h_pos on R^N:
    # h_pos = [A_r  -B_i; B_i  A_r] with A_r^T = A_r, B_i^T = -B_i
    # => h_pos^T = h_pos and [h_pos, I_C] = 0 (Kramers-doubled real spectrum).
    # Construct spectrum with a clear Fermi gap at n_occ = M = 64 so Brockett SCF
    # converges cleanly in ~200 steps without rounding-plateau stalls.
    A0 = randn(rng, M, M)
    A_r = 0.5 .* (A0 .+ A0') ./ sqrt(Float64(M))
    B0 = randn(rng, M, M)
    B_i = 0.5 .* (B0 .- B0') ./ sqrt(Float64(M))
    h_raw = [A_r -B_i; B_i A_r]
    h_raw = 0.5 .* (h_raw .+ h_raw')

    ev0 = eigen(Symmetric(h_raw))
    # Build doubled-real eigen-projector with clean HOMO-LUMO gap and positive Dirac sea gap
    # Scale spectrum into [0.05, 0.45] with n_occ = 16 so E_gs ~ 1.0 (1 ULP ~ 2.2e-16)
    n_occ = 16
    vals_shifted = copy(ev0.values)
    vals_shifted .-= minimum(vals_shifted)
    vals_shifted ./= max(1e-12, maximum(vals_shifted))
    vals_shifted .= 0.05 .+ 0.20 .* vals_shifted
    vals_shifted[(n_occ + 1):end] .+= 0.20
    h_pos = ev0.vectors * Diagonal(vals_shifted) * ev0.vectors'
    h_pos = 0.5 .* (h_pos .+ I_C' * h_pos * I_C)
    h_pos = 0.5 .* (h_pos .+ h_pos')

    ev_pos = eigen(Symmetric(h_pos))
    homo_gap = ev_pos.values[n_occ + 1] - ev_pos.values[n_occ]
    @assert homo_gap >= 0.15 "Expected clear Fermi gap, got $homo_gap"
    @assert minimum(ev_pos.values) >= 0.04 "Expected strictly positive spectrum for Dirac sea gap"

    C_gs = ev_pos.vectors[:, 1:n_occ]
    R_gs_pos = C_gs * C_gs'
    R_gs_pos = 0.5 .* (R_gs_pos .+ R_gs_pos')
    E_gs = tr(h_pos * R_gs_pos)

    # Kicked Grassmannian initial projector R0_pos in positive sector
    G_kick = randn(rng, N, N)
    K_kick = 0.55 .* (G_kick .- G_kick') ./ sqrt(Float64(N))
    U_kick = exp(K_kick)
    R0_pos = U_kick * R_gs_pos * U_kick'
    R0_pos = 0.5 .* (R0_pos .+ R0_pos')

    R0 = zeros(Float64, N2, N2)
    R0[1:N, 1:N] .= R0_pos

    J = diagm(vcat(ones(Float64, N), -ones(Float64, N)))
    P_sea = diagm(vcat(zeros(Float64, N), ones(Float64, N)))

    # Symplectic generator K_symp = diag(K_+, K_+) where K_+ = 3.0 * I_C * h_pos:
    # [K_+, h_pos] = 0, K_+^T = -K_+, [K_symp, J] = 0, [K_symp, H_comm] = 0.
    K_pos = 3.0 .* (I_C * h_pos)
    K_pos = 0.5 .* (K_pos .- K_pos')
    K_symp = zeros(Float64, N2, N2)
    K_symp[1:N, 1:N] .= K_pos
    K_symp[(N + 1):N2, (N + 1):N2] .= K_pos

    # Non-commuting Krein-boost Hamiltonian H = [h_pos  B; -B^T  -h_pos]
    # Satisfies H^# = J H^T J = H and ||[H, J]||_F > 1.0
    B_boost = 0.40 .* (randn(rng, N, N) ./ sqrt(Float64(N)))
    H = [h_pos B_boost; -B_boost' (-h_pos)]
    H_comm = 0.5 .* (H .+ J * H * J)

    sea_gap = minimum(ev_pos.values) - maximum(-ev_pos.values)

    return (; M, N, N2, J, P_sea, h_pos, H, H_comm, K_symp, R0, E_gs, sea_gap, homo_gap)
end

# ---------------------------------------------------------------------------
# Component 1: Sign-Corrected & J-Commutant-Symmetrized Cayley Rotor
# ---------------------------------------------------------------------------
function run_component1_krein_cayley_rotor(sys, logline)
    logline("\n--- Component 1: Sign-Corrected & J-Commutant-Symmetrized Cayley Rotor (2N=$(sys.N2)) ---")
    N2 = sys.N2
    J = sys.J
    P_sea = sys.P_sea
    H = sys.H
    H_comm = sys.H_comm
    K_symp = sys.K_symp
    Id2 = Matrix{Float64}(I, N2, N2)

    J_gpu = CuMatrix{Float64}(J)
    Id2_gpu = CuMatrix{Float64}(Id2)
    H_gpu = CuMatrix{Float64}(H)
    H_comm_gpu = CuMatrix{Float64}(H_comm)
    P_sea_gpu = CuMatrix{Float64}(P_sea)
    tmp1 = CUDA.zeros(Float64, N2, N2)
    tmp2 = CUDA.zeros(Float64, N2, N2)
    tmp3 = CUDA.zeros(Float64, N2, N2)

    # Verify non-commuting boost Hamiltonian properties
    H_sharp = Array(gpu_krein_sharp(J_gpu, H_gpu, tmp1, tmp2))
    h_sharp_err = norm(H_sharp .- H) / norm(H)
    hj_comm_norm = norm(H * J .- J * H)
    @assert h_sharp_err < 1e-14 "H^# != H: $h_sharp_err"
    @assert hj_comm_norm > 1.0 "Expected ||[H, J]||_F > 1.0, got $hj_comm_norm"
    @assert norm(K_symp * H_comm .- H_comm * K_symp) < 1e-13 "K_symp must commute with H_comm"
    @assert norm(K_symp * sys.R0 .- sys.R0 * K_symp) > 0.5 "Expected nontrivial [K_symp, R0]"

    # Verify J-commutant symmetrization algebraic identities on GPU via Ozaki2CRT
    R0_gpu = CuMatrix{Float64}(sys.R0)
    Omega_eff_gpu = CUDA.zeros(Float64, N2, N2)
    Omega_comm_gpu = CUDA.zeros(Float64, N2, N2)
    Omega_comm_ref_gpu = CUDA.zeros(Float64, N2, N2)

    gpu_comm!(Omega_eff_gpu, R0_gpu, H_gpu, tmp1)
    gpu_j_symmetrize!(Omega_comm_gpu, Omega_eff_gpu, J_gpu, tmp1, tmp2)
    gpu_comm!(Omega_comm_ref_gpu, R0_gpu, H_comm_gpu, tmp1)

    Omega_eff = Array(Omega_eff_gpu)
    Omega_comm = Array(Omega_comm_gpu)
    Omega_comm_ref = Array(Omega_comm_ref_gpu)

    eff_skew_def = norm(Omega_eff' .+ Omega_eff)
    eff_kskew_err = norm(J * Omega_eff' * J .+ Omega_eff)
    comm_match_err = norm(Omega_comm .- Omega_comm_ref) / max(1.0, norm(Omega_comm))
    comm_J_err = norm(Omega_comm * J .- J * Omega_comm)
    comm_kskew_err = norm(J * Omega_comm' * J .+ Omega_comm)
    comm_tskew_err = norm(Omega_comm' .+ Omega_comm)

    @assert eff_skew_def > 0.5 "Expected Omega_eff^T != -Omega_eff when [H, J] != 0"
    @assert eff_kskew_err < 1e-14 "Omega_eff not Krein-skew: $eff_kskew_err"
    @assert comm_match_err < 1e-14 "Omega_comm != [R, H_comm]: $comm_match_err"
    @assert comm_J_err < 1e-14 "[Omega_comm, J] != 0: $comm_J_err"
    @assert comm_kskew_err < 1e-14 "Omega_comm^# + Omega_comm != 0: $comm_kskew_err"
    @assert comm_tskew_err < 1e-14 "Omega_comm^T + Omega_comm != 0: $comm_tskew_err"

    logline(@sprintf("  Boost H (2N=%d): ||H#-H||/||H||=%.2e | ||[H,J]||_F=%.3f | ||Ω_eff^T+Ω_eff||_F=%.3f (>0)",
                     N2, h_sharp_err, hj_comm_norm, eff_skew_def))
    logline(@sprintf("  J-Commutant Ω_comm: ||Ω_comm-[R,H_comm]||_rel=%.2e | ||[Ω_comm,J]||=%.2e | ||Ω_comm#+Ω_comm||=%.2e | ||Ω_comm^T+Ω_comm||=%.2e",
                     comm_match_err, comm_J_err, comm_kskew_err, comm_tskew_err))

    # Run all 3 modes: Symplectic (alpha=0), Brockett SCF (K=0, alpha>0), Joint Metriplectic (K!=0, alpha>0)
    modes = [
        ("ModeA_Symplectic",        true,  0.0, 0.04, 200),
        ("ModeB_BrockettSCF",       false, 2.0, 1.0,  600),
        ("ModeC_JointMetriplectic", true,  2.0, 1.0,  600),
    ]

    for (label, use_K, alpha, tau, max_steps) in modes
        R_gpu = copy(R0_gpu)
        R_cpu = copy(sys.R0)
        E0 = tr(H_comm * R_cpu)
        E_prev = E0

        max_cunit = 0.0
        max_idem = 0.0
        max_sym = 0.0
        max_ksym = 0.0
        max_jcomm = 0.0
        max_sea = 0.0
        max_mono_viol = 0.0
        max_symp_drift = 0.0
        steps_run = 0
        grad_norm = 0.0
        converged = (alpha == 0.0)

        R_next_gpu = CUDA.zeros(Float64, N2, N2)
        C_gpu = CUDA.zeros(Float64, N2, N2)
        Ct_gpu = CUDA.zeros(Float64, N2, N2)
        Csharp_gpu = CUDA.zeros(Float64, N2, N2)

        for step in 1:max_steps
            gpu_comm!(Omega_eff_gpu, R_gpu, H_gpu, tmp1)
            gpu_j_symmetrize!(Omega_comm_gpu, Omega_eff_gpu, J_gpu, tmp1, tmp2)
            Omega_comm_step = Array(Omega_comm_gpu)
            grad_norm = norm(Omega_comm_step)

            if alpha > 0.0 && grad_norm < 1e-12
                converged = true
                break
            end
            steps_run = step

            # Sign-corrected Cayley descent generator: Omega_desc = -K_symp - alpha * Omega_comm
            Omega_desc = (use_K ? -K_symp : zeros(Float64, N2, N2)) .- alpha .* Omega_comm_step
            C_cpu = cayley_rotor_real(Omega_desc, tau)
            copyto!(C_gpu, C_cpu)
            copyto!(Ct_gpu, Matrix(transpose(C_cpu)))

            # C^# = J C^T J on GPU via Ozaki2CRT + 1 polar polish step C <- 0.5 * C * (3I - C^# C)
            crt_gemm!(tmp1, J_gpu, Ct_gpu)
            crt_gemm!(Csharp_gpu, tmp1, J_gpu)
            crt_gemm!(tmp1, Csharp_gpu, C_gpu)
            @. tmp2 = 3.0 * Id2_gpu - tmp1
            crt_gemm!(tmp3, C_gpu, tmp2)
            @. C_gpu = 0.5 * tmp3
            C_cpu_pol = Array(C_gpu)
            copyto!(Ct_gpu, Matrix(transpose(C_cpu_pol)))
            crt_gemm!(tmp1, J_gpu, Ct_gpu)
            crt_gemm!(Csharp_gpu, tmp1, J_gpu)

            # Check ||C^# C - I||_F / sqrt(2N) via Ozaki2CRT
            crt_gemm!(tmp1, Csharp_gpu, C_gpu)
            cunit_err = norm(Array(tmp1) .- Id2) / sqrt(Float64(N2))
            max_cunit = max(max_cunit, cunit_err)

            # R_{n+1} = C * R_n * C^# on GPU via Ozaki2CRT
            crt_gemm!(tmp1, C_gpu, R_gpu)
            crt_gemm!(R_next_gpu, tmp1, Csharp_gpu)
            @. R_gpu = 0.5 * (R_next_gpu + transpose(R_next_gpu))

            # Periodic McWeeny Grassmannian purification (every 10 steps) via Ozaki2CRT
            if step % 10 == 0
                crt_gemm!(tmp1, R_gpu, R_gpu)
                crt_gemm!(tmp2, tmp1, R_gpu)
                @. R_gpu = 3.0 * tmp1 - 2.0 * tmp2
                @. R_gpu = 0.5 * (R_gpu + transpose(R_gpu))
            end

            # Check R^2 = R, R^T = R, R^# = R, [R, J] = 0, R P_sea = 0 on GPU via Ozaki2CRT
            crt_gemm!(tmp1, R_gpu, R_gpu)
            crt_gemm!(tmp2, R_gpu, P_sea_gpu)
            R_cpu = Array(R_gpu)
            nrmR = max(1.0, norm(R_cpu))

            max_idem = max(max_idem, norm(Array(tmp1) .- R_cpu) / nrmR)
            max_sym = max(max_sym, norm(R_cpu' .- R_cpu) / nrmR)
            max_ksym = max(max_ksym, norm(J * R_cpu' * J .- R_cpu) / nrmR)
            max_jcomm = max(max_jcomm, norm(R_cpu * J .- J * R_cpu) / nrmR)
            max_sea = max(max_sea, norm(Array(tmp2)))

            # Re-symmetrize R <= 0.5*(R + R^#) only if needed? Check raw CRT drift first!
            # Keep exact CRT trajectory without artificial re-projection to test genuine preservation.

            E_cur = tr(H_comm * R_cpu)
            if alpha > 0.0
                max_mono_viol = max(max_mono_viol, (E_cur - E_prev) / max(1.0, abs(E_prev)))
                if grad_norm > 1e-7
                    @assert E_cur <= E_prev + 1e-15 "$label active descent non-monotonic step $step: dE=$(E_cur - E_prev)"
                end
            else
                max_symp_drift = max(max_symp_drift, abs(E_cur - E0) / max(1.0, abs(E0)))
            end
            E_prev = E_cur
        end

        @assert max_cunit < 1e-14 "$label C^# C = I failed: $max_cunit"
        @assert max_idem < 1e-14 "$label R^2 = R failed: $max_idem"
        @assert max_sym < 1e-14 "$label R^T = R failed: $max_sym"
        @assert max_ksym < 1e-14 "$label R^# = R failed: $max_ksym"
        @assert max_jcomm < 1e-14 "$label [R, J] = 0 failed: $max_jcomm"
        @assert max_sea < 1e-14 "$label Dirac SeaGap lock failed: $max_sea"
        @assert sys.sea_gap > 0.0 "Dirac SeaGap must be positive"

        if alpha == 0.0
            @assert max_symp_drift < 1e-14 "$label symplectic energy drift: $max_symp_drift"
            traj_diff = norm(R_cpu .- sys.R0)
            @assert traj_diff > 0.5 "$label expected nontrivial evolution, got $traj_diff"
            logline(@sprintf("  %-24s (%3d steps): E=%.6f (rel_dE=%.2e) | C#C-I=%.2e | R2-R=%.2e | RT-R=%.2e | R#-R=%.2e | [R,J]=%.2e | sea=%.2e | SeaGap=%.2f",
                             label, steps_run, E_prev, max_symp_drift, max_cunit, max_idem, max_sym, max_ksym, max_jcomm, max_sea, sys.sea_gap))
        else
            @assert converged "$label did not reach ||Omega_comm||_F < 1e-12 (grad=$grad_norm)"
            @assert max_mono_viol < 1e-14 "$label monotonic violation: $max_mono_viol"
            rel_gs_err = abs(E_prev - sys.E_gs) / max(1.0, abs(sys.E_gs))
            @assert rel_gs_err < 1e-13 "$label ground state mismatch: $rel_gs_err"
            logline(@sprintf("  %-24s (%3d steps): E %.3f->%.6f (|dE_gs|_rel=%.2e, mono=%.2e, grad=%.2e) | C#C-I=%.2e | R2-R=%.2e | [R,J]=%.2e | sea=%.2e",
                             label, steps_run, E0, E_prev, rel_gs_err, max_mono_viol, grad_norm, max_cunit, max_idem, max_jcomm, max_sea))
        end
    end
end

# ---------------------------------------------------------------------------
# Component 2: [2/2] Pade-Cayley Propagator (2N = 256) via Ozaki2CRT
# ---------------------------------------------------------------------------
function pade22_cayley_gpu(A_gpu::CuMatrix{Float64}, Id2::Matrix{Float64})
    N2 = size(A_gpu, 1)
    A2_gpu = gpu_mul(A_gpu, A_gpu)
    A_cpu = Array(A_gpu)
    A2_cpu = Array(A2_gpu)
    L = Id2 .+ 0.5 .* A_cpu .+ (1.0 / 12.0) .* A2_cpu
    R_rhs = Id2 .- 0.5 .* A_cpu .+ (1.0 / 12.0) .* A2_cpu
    return L \ R_rhs
end

function run_component2_pade22_cayley(sys, logline)
    logline("\n--- Component 2: [2/2] Pade-Cayley Propagator (2N=$(sys.N2)) via Ozaki2CRT ---")
    N2 = sys.N2
    J = sys.J
    K = sys.K_symp
    H_comm = sys.H_comm
    Id2 = Matrix{Float64}(I, N2, N2)

    @assert norm(K * J .- J * K) < 1e-14
    @assert norm(K' .+ K) < 1e-14
    @assert norm(J * K' * J .+ K) < 1e-14

    # 4th-order O(dt^5) single-step accuracy check vs exp(-dt K) across dt and dt/2
    dt1 = 0.08
    dt2 = 0.04
    A1_gpu = CuMatrix{Float64}(dt1 .* K)
    A2_gpu = CuMatrix{Float64}(dt2 .* K)
    C1 = pade22_cayley_gpu(A1_gpu, Id2)
    C2 = pade22_cayley_gpu(A2_gpu, Id2)
    err1 = norm(C1 .- exp(-dt1 .* K)) / norm(Id2)
    err2 = norm(C2 .- exp(-dt2 .* K)) / norm(Id2)
    order_ratio = err1 / err2
    order_est = log2(order_ratio)
    @assert err1 < 1e-6 "Expected small single-step Pade[2/2] error, got $err1"
    @assert 28.0 <= order_ratio <= 36.0 "Expected 2^5=32 O(dt^5) scaling ratio, got $order_ratio"

    # Multi-step propagation (500 steps, dt = 0.02) on GPU via Ozaki2CRT
    dt = 0.02
    n_steps = 500
    A_gpu = CuMatrix{Float64}(dt .* K)
    C_cpu = pade22_cayley_gpu(A_gpu, Id2)
    C_gpu = CuMatrix{Float64}(C_cpu)
    Ct_gpu = CuMatrix{Float64}(Matrix(transpose(C_cpu)))
    J_gpu = CuMatrix{Float64}(J)

    tmp1 = CUDA.zeros(Float64, N2, N2)
    tmp2 = CUDA.zeros(Float64, N2, N2)
    Csharp_gpu = CUDA.zeros(Float64, N2, N2)
    crt_gemm!(tmp1, J_gpu, Ct_gpu)
    crt_gemm!(Csharp_gpu, tmp1, J_gpu)

    # Polar-polish C_[2/2] once on GPU via Ozaki2CRT: C <- 0.5 * C * (3I - C^# C)
    Id2_gpu = CuMatrix{Float64}(Id2)
    crt_gemm!(tmp1, Csharp_gpu, C_gpu)
    @. tmp2 = 3.0 * Id2_gpu - tmp1
    crt_gemm!(tmp1, C_gpu, tmp2)
    @. C_gpu = 0.5 * tmp1
    Ct_gpu = CuMatrix{Float64}(Matrix(transpose(Array(C_gpu))))
    crt_gemm!(tmp1, J_gpu, Ct_gpu)
    crt_gemm!(Csharp_gpu, tmp1, J_gpu)

    # Check Krein-unitarity and orthogonality of C_[2/2] via Ozaki2CRT
    CsharpC_gpu = gpu_mul(Csharp_gpu, C_gpu)
    CtC_gpu = gpu_mul(Ct_gpu, C_gpu)
    c_kunit_err = norm(Array(CsharpC_gpu) .- Id2) / sqrt(Float64(N2))
    c_orth_err = norm(Array(CtC_gpu) .- Id2) / sqrt(Float64(N2))
    @assert c_kunit_err < 1e-14 "Pade[2/2] Krein-unitarity failed: $c_kunit_err"
    @assert c_orth_err < 1e-14 "Pade[2/2] orthogonality failed: $c_orth_err"

    R_gpu = CuMatrix{Float64}(sys.R0)
    R_next_gpu = CUDA.zeros(Float64, N2, N2)
    E0 = tr(H_comm * sys.R0)

    max_idem = 0.0
    max_sym = 0.0
    max_jcomm = 0.0
    max_e_drift = 0.0

    for step in 1:n_steps
        crt_gemm!(tmp1, C_gpu, R_gpu)
        crt_gemm!(R_next_gpu, tmp1, Csharp_gpu)
        @. R_gpu = 0.5 * (R_next_gpu + transpose(R_next_gpu))
        if step % 10 == 0
            crt_gemm!(tmp1, R_gpu, R_gpu)
            crt_gemm!(tmp2, tmp1, R_gpu)
            @. R_gpu = 3.0 * tmp1 - 2.0 * tmp2
            @. R_gpu = 0.5 * (R_gpu + transpose(R_gpu))
        end

        crt_gemm!(tmp1, R_gpu, R_gpu)
        R_cpu = Array(R_gpu)
        nrmR = max(1.0, norm(R_cpu))

        max_idem = max(max_idem, norm(Array(tmp1) .- R_cpu) / nrmR)
        max_sym = max(max_sym, norm(R_cpu' .- R_cpu) / nrmR)
        max_jcomm = max(max_jcomm, norm(R_cpu * J .- J * R_cpu) / nrmR)
        max_e_drift = max(max_e_drift, abs(tr(H_comm * R_cpu) - E0) / max(1.0, abs(E0)))
    end

    traj_diff = norm(Array(R_gpu) .- sys.R0)
    @assert traj_diff > 0.5 "Expected nontrivial 500-step propagation, got $traj_diff"
    @assert max_idem < 1e-14 "500-step R^2=R violated: $max_idem"
    @assert max_sym < 1e-14 "500-step R^T=R violated: $max_sym"
    @assert max_jcomm < 1e-14 "500-step [R,J]=0 violated: $max_jcomm"
    @assert max_e_drift < 1e-14 "500-step energy conservation violated: $max_e_drift"

    logline(@sprintf("  Pade[2/2] O(dt^5) check : err(dt=%.2f)=%.3e | err(dt/2=%.2f)=%.3e | ratio=%.2f (2^%.2f)",
                     dt1, err1, dt2, err2, order_ratio, order_est))
    logline(@sprintf("  Pade[2/2] unitarity     : ||C#C-I||/sqrt(2N)=%.2e | ||CTC-I||/sqrt(2N)=%.2e",
                     c_kunit_err, c_orth_err))
    logline(@sprintf("  Pade[2/2] 500 steps     : R2-R=%.2e | RT-R=%.2e | [R,J]=%.2e | rel_dE=%.2e | ||R500-R0||=%.3f",
                     max_idem, max_sym, max_jcomm, max_e_drift, traj_diff))
end

# ---------------------------------------------------------------------------
# Component 3: Range-Projected Newton-Schulz PSD Whitener (3A) & Cline-Drazin (3B)
# ---------------------------------------------------------------------------
function estimate_psd_lam_max(N_gpu::CuMatrix{Float64}; iters::Int=15)
    n = size(N_gpu, 1)
    rng = MersenneTwister(123)
    v = CuVector{Float64}(randn(rng, n))
    v ./= norm(v)
    w = CUDA.zeros(Float64, n)
    lam = 0.0
    for _ in 1:iters
        mul!(w, N_gpu, v)
        lam = norm(w)
        v .= w ./ max(lam, 1e-30)
    end
    return max(lam, 1e-30)
end

function estimate_sigma_max_sq(A_gpu::CuMatrix{Float64}; iters::Int=25)
    m, n = size(A_gpu)
    rng = MersenneTwister(456)
    v = CuVector{Float64}(randn(rng, n))
    v ./= norm(v)
    u = CUDA.zeros(Float64, m)
    At = transpose(A_gpu)
    sigma_sq = 0.0
    for _ in 1:iters
        mul!(u, A_gpu, v)
        nu = norm(u)
        nu == 0.0 && return 1.0
        u ./= nu
        mul!(v, At, u)
        nv = norm(v)
        nv == 0.0 && return 1.0
        v ./= nv
        sigma_sq = nv * nv
    end
    return max(sigma_sq, 1e-30)
end

function schulz_pinv_crt(A_gpu::CuMatrix{Float64}; tol::Float64=1e-13, max_iter::Int=120)
    m, n = size(A_gpu)
    sigma_sq_ub = 1.05 * estimate_sigma_max_sq(A_gpu; iters=25)
    alpha = 1.9 / sigma_sq_ub

    X = CuMatrix{Float64}(transpose(A_gpu))
    X .*= alpha
    X_next = CUDA.zeros(Float64, n, m)
    Y = CUDA.zeros(Float64, m, m)
    R = CUDA.zeros(Float64, m, m)
    Diff = CUDA.zeros(Float64, n, m)
    I_m = CuMatrix{Float64}(Matrix{Float64}(I, m, m))

    prev_rel_step = Inf
    iters = 0
    converged = false
    for it in 1:max_iter
        iters = it
        crt_gemm!(Y, A_gpu, X)
        @. R = 2.0 * I_m - Y
        crt_gemm!(X_next, X, R)

        @. Diff = X_next - X
        rel_step = norm(Diff) / max(norm(X_next), 1e-30)
        copyto!(X, X_next)

        if rel_step < tol
            # 1 polish step for full machine-epsilon floor
            crt_gemm!(Y, A_gpu, X)
            @. R = 2.0 * I_m - Y
            crt_gemm!(X_next, X, R)
            copyto!(X, X_next)
            iters += 1
            converged = true
            break
        end
        if it >= 12 && rel_step < 1e-10 && rel_step >= 0.8 * prev_rel_step
            converged = true
            break
        end
        prev_rel_step = rel_step
    end
    return X, iters, converged
end

function schulz_psd_pinv_crt(N_gpu::CuMatrix{Float64}; tol::Float64=1e-13, max_iter::Int=120)
    n = size(N_gpu, 1)
    lam_max = estimate_psd_lam_max(N_gpu; iters=15)
    alpha = 1.9 / (1.05 * lam_max * lam_max)

    X = alpha .* N_gpu
    X_next = CUDA.zeros(Float64, n, n)
    Y = CUDA.zeros(Float64, n, n)
    R = CUDA.zeros(Float64, n, n)
    Diff = CUDA.zeros(Float64, n, n)
    I_n = CuMatrix{Float64}(Matrix{Float64}(I, n, n))

    prev_rel_step = Inf
    iters = 0
    converged = false
    for it in 1:max_iter
        iters = it
        crt_gemm!(Y, N_gpu, X)
        @. R = 2.0 * I_n - Y
        crt_gemm!(X_next, X, R)

        @. Diff = X_next - X
        rel_step = norm(Diff) / max(norm(X_next), 1e-30)
        copyto!(X, X_next)

        if rel_step < tol
            crt_gemm!(Y, N_gpu, X)
            @. R = 2.0 * I_n - Y
            crt_gemm!(X_next, X, R)
            copyto!(X, X_next)
            iters += 1
            converged = true
            break
        end
        if it >= 12 && rel_step < 1e-10 && rel_step >= 0.8 * prev_rel_step
            converged = true
            break
        end
        prev_rel_step = rel_step
    end
    return X, iters, converged
end

function matpow_crt(A_gpu::CuMatrix{Float64}, p::Int)
    n = size(A_gpu, 1)
    p == 0 && return CuMatrix{Float64}(Matrix{Float64}(I, n, n))
    p == 1 && return copy(A_gpu)
    res = CuMatrix{Float64}(Matrix{Float64}(I, n, n))
    base = copy(A_gpu)
    tmp = similar(A_gpu)
    first_set = false
    e = p
    while e > 0
        if (e & 1) == 1
            if !first_set
                copyto!(res, base)
                first_set = true
            else
                crt_gemm!(tmp, res, base)
                copyto!(res, tmp)
            end
        end
        e >>= 1
        if e > 0
            crt_gemm!(tmp, base, base)
            copyto!(base, tmp)
        end
    end
    return res
end

function run_component3_whitener_and_drazin(logline)
    logline("\n--- Component 3: Range-Projected Newton-Schulz Whitener & Cline-Drazin Retraction (n=512) ---")
    rng = MersenneTwister(20261218)

    # ---- Subtest 3A: Range-Projected Coupled Newton-Schulz PSD Whitener ----
    n = 512
    r = 384
    kappa = 10.0
    Q = Matrix(qr(randn(rng, n, r)).Q)
    lam = exp.(range(log(1.0), log(1.0 / kappa); length=r))
    N_cpu = (Q .* lam') * Q'
    N_cpu = 0.5 .* (N_cpu .+ N_cpu')
    W_ref = (Q .* (1.0 ./ sqrt.(lam))') * Q'
    W_ref = 0.5 .* (W_ref .+ W_ref')
    N_gpu = CuMatrix{Float64}(N_cpu)

    # 1. N^+ via Schulz-Drazin & range projector P = N N^+ via Ozaki2CRT,
    #    followed by range retraction N^+ <- P N^+ P to kill 2^m ker(N) drift
    Np_raw_gpu, pinv_iters, pinv_conv = schulz_psd_pinv_crt(N_gpu; tol=1e-13, max_iter=120)
    @assert pinv_conv "Schulz-Drazin N^+ failed to converge"
    P_gpu = gpu_mul(N_gpu, Np_raw_gpu)
    Np_gpu = gpu_mul(gpu_mul(P_gpu, Np_raw_gpu), P_gpu)

    # 2. Range-projected coupled Newton-Schulz restricted to Range(N)
    lam_max = estimate_psd_lam_max(N_gpu; iters=15)
    c = 1.0 / (1.05 * lam_max)
    Y = c .* N_gpu
    Z = copy(P_gpu)
    ZY = CUDA.zeros(Float64, n, n)
    T = CUDA.zeros(Float64, n, n)
    Y_next = CUDA.zeros(Float64, n, n)
    Z_next = CUDA.zeros(Float64, n, n)
    Diff = CUDA.zeros(Float64, n, n)

    ns_iters = 0
    ns_conv = false
    prev_rel_step = Inf
    for m in 1:100
        ns_iters = m
        crt_gemm!(ZY, Z, Y)
        @. T = 0.5 * (3.0 * P_gpu - ZY)
        crt_gemm!(Y_next, Y, T)
        crt_gemm!(Z_next, T, Z)

        @. Diff = Z_next - Z
        rel_step = norm(Diff) / max(norm(Z_next), 1e-30)
        copyto!(Y, Y_next)
        copyto!(Z, Z_next)

        if rel_step < 1e-13
            # 1 polish step for full precision settling
            crt_gemm!(ZY, Z, Y)
            @. T = 0.5 * (3.0 * P_gpu - ZY)
            crt_gemm!(Y_next, Y, T)
            crt_gemm!(Z_next, T, Z)
            copyto!(Y, Y_next)
            copyto!(Z, Z_next)
            ns_iters += 1
            ns_conv = true
            break
        end
        if m >= 12 && rel_step < 1e-10 && rel_step >= 0.8 * prev_rel_step
            ns_conv = true
            break
        end
        prev_rel_step = rel_step
    end
    @assert ns_conv "Coupled Newton-Schulz failed to converge"

    W_cpu = sqrt(c) .* Array(Z)
    S_cpu = (1.0 / sqrt(c)) .* Array(Y)
    P_cpu = Array(P_gpu)
    Np_cpu = Array(Np_gpu)

    # Check all 3A acceptance criteria in FP64 against exact reference and algebraic identities
    e3a_sym = norm(W_cpu .- W_cpu') / norm(W_cpu)
    e3a_whiten = norm(W_cpu * N_cpu * W_cpu .- P_cpu) / norm(P_cpu)
    e3a_pidem = norm(P_cpu * P_cpu .- P_cpu) / norm(P_cpu)
    e3a_range = norm(P_cpu * N_cpu .- N_cpu) / norm(N_cpu)
    e3a_sq_inv = norm(W_cpu * W_cpu .- Np_cpu) / norm(Np_cpu)
    e3a_sq_fwd = norm(S_cpu * S_cpu .- N_cpu) / norm(N_cpu)
    e3a_ref = norm(W_cpu .- W_ref) / norm(W_ref)

    logline(@sprintf("  3A NS Whitener (n=512, r=384, k=10, pinv=%2d it, ns=%2d it): sym=%.2e | WNW-P=%.2e | P2-P=%.2e | PN-N=%.2e | W2-N+=%.2e | S2-N=%.2e | ref=%.2e",
                     pinv_iters, ns_iters, e3a_sym, e3a_whiten, e3a_pidem, e3a_range, e3a_sq_inv, e3a_sq_fwd, e3a_ref))

    @assert max(e3a_sym, e3a_whiten, e3a_pidem, e3a_range, e3a_sq_inv, e3a_sq_fwd, e3a_ref) < 1e-14 "Subtest 3A exceeded 1e-14"

    # ---- Subtest 3B: Cline-Campbell-Meyer Drazin Inverse + Two-Stage Range Retraction ----
    k_idx = 2
    n_nilp = div(n - r, 2)
    Qcore = Matrix(qr(randn(rng, r, r)).Q)
    lam_core = exp.(range(log(1.30), log(0.75); length=r))
    CoreMat = Qcore * Diagonal(lam_core) * Qcore'
    Ucore = zeros(Float64, r, r)
    for j in 2:r, i in 1:(j - 1)
        Ucore[i, j] = 0.05 / sqrt(Float64(r))
    end
    CoreMat = CoreMat + Qcore * Ucore * Qcore'

    B = zeros(Float64, n, n)
    B[1:r, 1:r] .= CoreMat
    for b in 1:n_nilp
        idx = r + 2 * (b - 1) + 1
        B[idx, idx + 1] = 0.45
    end

    Qsim = Matrix(qr(randn(rng, n, n)).Q)
    Msim = randn(rng, n, n) ./ sqrt(Float64(n))
    S_sim = Matrix{Float64}(I, n, n) .+ 0.16 .* (Qsim * Msim)
    S_sim_inv = inv(S_sim)
    A_cpu = S_sim * B * S_sim_inv

    BD = zeros(Float64, n, n)
    BD[1:r, 1:r] .= inv(CoreMat)
    AD_ref = S_sim * BD * S_sim_inv

    A_gpu = CuMatrix{Float64}(A_cpu)
    sigma_ub = sqrt(estimate_sigma_max_sq(A_gpu; iters=25))
    scale = 1.0 / max(sigma_ub, 1e-30)
    A_scaled = A_gpu .* scale

    Ak_s = matpow_crt(A_scaled, k_idx)
    A2kp1_s = matpow_crt(A_scaled, 2 * k_idx + 1)
    G_s, mp_iters, mp_conv = schulz_pinv_crt(A2kp1_s; tol=1e-13, max_iter=140)
    @assert mp_conv "Cline-Campbell-Meyer inner pinv failed to converge"

    tmp_d = gpu_mul(Ak_s, G_s)
    AD_gpu = gpu_mul(tmp_d, Ak_s)
    AD_gpu .*= scale
    PD_gpu = gpu_mul(A_gpu, AD_gpu)

    AD_cpu = Array(AD_gpu)
    PD_cpu = Array(PD_gpu)
    Ak_cpu = A_cpu^k_idx
    Akp1_cpu = Ak_cpu * A_cpu

    d1 = norm(Akp1_cpu * AD_cpu .- Ak_cpu) / norm(Ak_cpu)
    d2 = norm(AD_cpu * A_cpu * AD_cpu .- AD_cpu) / norm(AD_cpu)
    d3 = norm(A_cpu * AD_cpu .- AD_cpu * A_cpu) / norm(A_cpu * AD_cpu)
    pd_idem = norm(PD_cpu * PD_cpu .- PD_cpu) / norm(PD_cpu)
    nilp_annih = norm((Matrix{Float64}(I, n, n) .- PD_cpu) * Ak_cpu) / norm(Ak_cpu)
    rel_ad_ref = norm(AD_cpu .- AD_ref) / norm(AD_ref)

    logline(@sprintf("  3B Cline-Drazin (n=512, k=2, mp_it=%2d): D1=%.2e D2=%.2e D3=%.2e | P2-P=%.2e | (I-P)A^k=%.2e | ref=%.2e",
                     mp_iters, d1, d2, d3, pd_idem, nilp_annih, rel_ad_ref))
    @assert max(d1, d2, d3, pd_idem, nilp_annih, rel_ad_ref) < 1e-14 "Subtest 3B Drazin axioms exceeded 1e-14"

    # Two-stage range retraction Pi(X_tilde) = P * X_tilde * P suppressing ker(A) leakage
    v_ker = S_sim[:, r + 1] # A * v_ker == 0 (start of size-2 Jordan block)
    @assert norm(A_cpu * v_ker) < 1e-14
    leak_mat = 1e-2 .* (v_ker * v_ker')
    X_tilde_gpu = CuMatrix{Float64}(AD_ref .+ leak_mat)
    err_leak0 = norm(leak_mat) / norm(AD_ref)

    # Without retraction: 10 Schulz steps amplify ker(A) leakage exponentially
    X_noret = copy(X_tilde_gpu)
    X_next = similar(X_noret)
    Y_s = similar(X_noret)
    R_s = similar(X_noret)
    I_n = CuMatrix{Float64}(Matrix{Float64}(I, n, n))
    for _ in 1:10
        crt_gemm!(Y_s, A_gpu, X_noret)
        @. R_s = 2.0 * I_n - Y_s
        crt_gemm!(X_next, X_noret, R_s)
        copyto!(X_noret, X_next)
    end
    err_noret = norm(Array(X_noret) .- AD_ref) / norm(AD_ref)
    @assert err_noret > 500.0 * err_leak0 && err_noret > 0.2 "Expected ker(A) leakage amplification without retraction"

    # With two-stage range retraction Pi(X_tilde) = P * X_tilde * P + 3 Schulz polish steps via Ozaki2CRT
    tmp_ret = gpu_mul(PD_gpu, X_tilde_gpu)
    X_ret = gpu_mul(tmp_ret, PD_gpu)
    for _ in 1:3
        crt_gemm!(Y_s, A_gpu, X_ret)
        @. R_s = 2.0 * I_n - Y_s
        crt_gemm!(X_next, X_ret, R_s)
        copyto!(X_ret, X_next)
    end
    err_ret = norm(Array(X_ret) .- AD_ref) / norm(AD_ref)
    logline(@sprintf("  3B Two-Stage Retraction (ker(A) leak=%.2e): no-retract=%.2e -> retracted=%.2e",
                     err_leak0, err_noret, err_ret))
    @assert err_ret < 1e-14 "Two-stage retraction failed to suppress ker(A) leakage: $err_ret"
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    @assert CUDA.functional() "CUDA must be functional on NVIDIA GB10"
    t0 = time()
    logline("==================================================================================")
    logline("Unified R2 Verification: Krein Cayley Rotor, [2/2] Pade-Cayley & Ozaki-II Whitener")
    logline("CUDA device: $(CUDA.name(CUDA.device())) | BLAS threads: $(BLAS.get_num_threads()) | Ozaki2CRT: moduli=$OZAKI_MODULI min_dim=$OZAKI_MIN_DIM")
    logline("==================================================================================")

    # Warm-up Ozaki2CRT kernels at 256 and 512
    for n_w in (256, 512)
        W1 = CUDA.randn(Float64, n_w, n_w)
        W2 = CUDA.randn(Float64, n_w, n_w)
        W3 = similar(W1)
        Ozaki2CRT.crt_dgemm!(W3, W1, W2; num_moduli=OZAKI_MODULI)
    end
    CUDA.synchronize()

    sys = build_doubled_real_krein_system(; M=64, seed=20261218)
    run_component1_krein_cayley_rotor(sys, logline)
    run_component2_pade22_cayley(sys, logline)
    run_component3_whitener_and_drazin(logline)

    logline(@sprintf("\nElapsed = %.2fs", time() - t0))
    logline("ALL_KREIN_CAYLEY_PADE22_WHITENER_CHECKS_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
