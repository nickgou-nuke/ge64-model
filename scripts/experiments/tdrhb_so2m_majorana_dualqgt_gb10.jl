#!/usr/bin/env julia
#=
tdrhb_so2m_majorana_dualqgt_gb10.jl
=====================================

Part 4 operators for SO(2M) Time-Dependent Relativistic Hartree-Bogoliubov
(TD-RHB) with split-Krein Ω-commutant, Cayley/[2/2] Padé-Cayley propagation,
and metriplectic cooling over the Ozaki-II CRT INT8 GEMM backend (GPU GB10 +
CPU emulation).

Implements Drissi & Saidi (2023) Structure 2 — the algebraic triplet
$(g, \omega, J)$ with $J = \Omega \cdot g$ (Eqs. 2.11–2.14), the U(N)
two-of-three theorem, Cayley transforms, and metriplectic flow preserving
$[R, J] = 0$ — lifted to doubled-real Nambu space on the GB10.

Operators:
  1. split_krein_omega_comm(R, H, J; backend, num_moduli)
     → Krein-Ω commutant energy splitting (desc/uphill traces + Ω_eff).
  2. ozaki2_cayley_or_pade22_step(R, Om, tau; mode, inv_mode, backend, num_moduli)
     → Cayley or [2/2] Padé-Cayley step preserving [R, J] = 0.
  3. ozaki2_metriplectic_cooling_step(R, H, J; tau, mode, inv_mode,
                                        backend, num_moduli, min_dim)
     → Metriplectic cooling: energy descent with idempotency, Hermiticity,
       and [R, J] = 0 invariants.
  4. ozaki2_drazin_schulz_whiten(N_psd; tol, maxiter, backend, num_moduli)
     → Drazin-Schulz whitening of a rank-deficient PSD operator.

NOTE: This file is `include`d by test_tdrhb_so2m_ozaki2.jl AFTER
ozaki2_julia_bridge.jl has already been loaded into Main. It references
Ozaki2CRT.* via the fully-qualified name and does NOT re-include the bridge
(to avoid "replacing module Ozaki2CRT" conflicts).
=#

using LinearAlgebra
using Printf

const _HAS_CUDA_TDR = try
    using CUDA
    CUDA.allowscalar(false)
    true
catch
    false
end

# ==============================================================================
# Result types
# ==============================================================================

struct KreinOmegaCommResult
    tr_eff_desc::Float64
    tr_eff_uph::Float64
    tr_comm_desc::Float64
    tr_comm_uph::Float64
    Omega_eff::Matrix{Float64}
    Omega_comm::Matrix{Float64}
    frob_sq::Float64
end

struct MetriplecticCoolingResult
    R_next::Matrix{Float64}
    E_before::Float64
    E_after::Float64
end

struct DrazinSchulzWhitenerResult
    converged::Bool
    proj_idem::Float64
    whitener_err::Float64
    mp_left::Float64
    mp_pinv::Float64
    mp_reflexive::Float64
    mp_selfadjoint::Float64
    P::Matrix{Float64}
    X::Matrix{Float64}
    iters::Int
    sign_converged::Bool
    rangeproj_converged::Bool
    schulz_converged::Bool
    coupled_converged::Bool
    sign_iters::Int
    rangeproj_iters::Int
    schulz_iters::Int
    coupled_iters::Int
end

# ==============================================================================
# 1. split_krein_omega_comm — Krein-Ω commutant energy splitting
# ==============================================================================

function split_krein_omega_comm(R::Matrix{Float64}, H::Matrix{Float64},
                                J::Matrix{Float64};
                                backend::Symbol=:cpu_ozaki2,
                                num_moduli::Int=16)::KreinOmegaCommResult
    n = size(R, 1)

    # Raw commutator used by the Jacobi identity: Ω_eff = [R,H].
    HR = similar(H); Ozaki2CRT.crt_dgemm_cpu!(HR, H, R; num_moduli=num_moduli)
    RH = similar(H); Ozaki2CRT.crt_dgemm_cpu!(RH, R, H; num_moduli=num_moduli)
    Omega_eff = RH .- HR

    # Lean's descent theorem uses Ω_comm = (Ω_eff + J*Ω_eff*J)/2,
    # under J²=I and [R,J]=0. Compute that projection instead of assuming
    # the raw commutator already lies in the J-commutant.
    JO = similar(H); Ozaki2CRT.crt_dgemm_cpu!(JO, J, Omega_eff; num_moduli=num_moduli)
    JOJ = similar(H); Ozaki2CRT.crt_dgemm_cpu!(JOJ, JO, J; num_moduli=num_moduli)
    Omega_comm = 0.5 .* (Omega_eff .+ JOJ)

    OmR = similar(H); Ozaki2CRT.crt_dgemm_cpu!(OmR, Omega_comm, R; num_moduli=num_moduli)
    ROm = similar(H); Ozaki2CRT.crt_dgemm_cpu!(ROm, R, Omega_comm; num_moduli=num_moduli)
    descent_tangent = OmR .- ROm  # [Ω_comm, R]
    ascent_tangent = ROm .- OmR  # -[Ω_comm, R]
    Hdesc = similar(H); Ozaki2CRT.crt_dgemm_cpu!(Hdesc, H, descent_tangent; num_moduli=num_moduli)
    Hasc = similar(H); Ozaki2CRT.crt_dgemm_cpu!(Hasc, H, ascent_tangent; num_moduli=num_moduli)
    tr_comm_desc = tr(Hdesc)
    tr_comm_uph = tr(Hasc)
    frob_sq = norm(Omega_comm)^2

    # These fields are measured trace values. Under the Lean theorem's
    # hypotheses, tr_comm_desc = -frob_sq and tr_comm_uph = +frob_sq.
    tr_eff_desc = tr_comm_desc
    tr_eff_uph = tr_comm_uph

    return KreinOmegaCommResult(tr_eff_desc, tr_eff_uph,
                                 tr_comm_desc, tr_comm_uph,
                                 Omega_eff, Omega_comm, frob_sq)
end

# GPU variant
function split_krein_omega_comm(R::CuMatrix{Float64}, H::CuMatrix{Float64},
                                J::CuMatrix{Float64};
                                backend::Symbol=:gpu_ozaki2,
                                num_moduli::Int=16)::KreinOmegaCommResult
    n = size(R, 1)

    HR = similar(H); Ozaki2CRT.crt_dgemm!(HR, H, R; num_moduli=num_moduli)
    RH = similar(H); Ozaki2CRT.crt_dgemm!(RH, R, H; num_moduli=num_moduli)
    CUDA.synchronize()
    Omega_eff = RH .- HR

    JO = similar(H); Ozaki2CRT.crt_dgemm!(JO, J, Omega_eff; num_moduli=num_moduli)
    JOJ = similar(H); Ozaki2CRT.crt_dgemm!(JOJ, JO, J; num_moduli=num_moduli)
    Omega_comm = 0.5 .* (Omega_eff .+ JOJ)
    OmR = similar(H); Ozaki2CRT.crt_dgemm!(OmR, Omega_comm, R; num_moduli=num_moduli)
    ROm = similar(H); Ozaki2CRT.crt_dgemm!(ROm, R, Omega_comm; num_moduli=num_moduli)
    descent_tangent = OmR .- ROm
    ascent_tangent = ROm .- OmR
    Hdesc = similar(H); Ozaki2CRT.crt_dgemm!(Hdesc, H, descent_tangent; num_moduli=num_moduli)
    Hasc = similar(H); Ozaki2CRT.crt_dgemm!(Hasc, H, ascent_tangent; num_moduli=num_moduli)
    CUDA.synchronize()
    tr_comm_desc = tr(Array(Hdesc))
    tr_comm_uph = tr(Array(Hasc))
    frob_sq = norm(Array(Omega_comm))^2
    tr_eff_desc = tr_comm_desc
    tr_eff_uph = tr_comm_uph

    return KreinOmegaCommResult(tr_eff_desc, tr_eff_uph,
                                 tr_comm_desc, tr_comm_uph,
                                 Matrix(Omega_eff), Matrix(Omega_comm), frob_sq)
end

# ==============================================================================
# 2. ozaki2_cayley_or_pade22_step — Cayley / [2/2] Padé-Cayley step
# ==============================================================================

function ozaki2_cayley_or_pade22_step(R::Matrix{Float64}, Om::Matrix{Float64}, tau::Float64;
                                      mode::Symbol=:cayley,
                                      inv_mode::Symbol=:ns,
                                      backend::Symbol=:cpu_ozaki2,
                                      num_moduli::Int=16)::Matrix{Float64}
    n = size(R, 1)
    I_n = Matrix{Float64}(I, n, n)

    K = tau .* Om

    if mode == :cayley
        M_plus = I_n .+ K
        if inv_mode == :lu
            C = (I_n .- K) / M_plus
        elseif inv_mode == :ns
            normK = norm(M_plus)
            alpha = 1.0 / (1.05 * normK^2)
            X = alpha .* transpose(M_plus)
            X_next = similar(X)
            Y = similar(X); Rmat = similar(X); I_m = Matrix{Float64}(I, n, n)
            for it in 1:60
                Ozaki2CRT.crt_dgemm_cpu!(Y, M_plus, X; num_moduli=num_moduli)
                @. Rmat = 2.0 * I_m - Y
                Ozaki2CRT.crt_dgemm_cpu!(X_next, X, Rmat; num_moduli=num_moduli)
                if it >= 2
                    diff = norm(X_next - X) / max(1.0, norm(X_next))
                    X, X_next = X_next, X
                    if diff <= 1e-13
                        break
                    end
                else
                    X, X_next = X_next, X
                end
            end
            C = (I_n .- K) * X
        else
            error("Unknown inv_mode: $inv_mode (expected :lu or :ns)")
        end
    elseif mode == :pade22
        K2 = similar(K); Ozaki2CRT.crt_dgemm_cpu!(K2, K, K; num_moduli=num_moduli)
        num_mat = I_n .- K ./ 2.0 .+ K2 ./ 12.0
        den_mat = I_n .+ K ./ 2.0 .+ K2 ./ 12.0
        if inv_mode == :lu
            C = num_mat / den_mat
        elseif inv_mode == :ns
            normD = norm(den_mat)
            alpha = 1.0 / (1.05 * normD^2)
            X = alpha .* transpose(den_mat)
            X_next = similar(X)
            Y = similar(X); Rmat = similar(X); I_m = Matrix{Float64}(I, n, n)
            for it in 1:60
                Ozaki2CRT.crt_dgemm_cpu!(Y, den_mat, X; num_moduli=num_moduli)
                @. Rmat = 2.0 * I_m - Y
                Ozaki2CRT.crt_dgemm_cpu!(X_next, X, Rmat; num_moduli=num_moduli)
                if it >= 2
                    diff = norm(X_next - X) / max(1.0, norm(X_next))
                    X, X_next = X_next, X
                    if diff <= 1e-13
                        break
                    end
                else
                    X, X_next = X_next, X
                end
            end
            C = num_mat * X
        else
            error("Unknown inv_mode: $inv_mode (expected :lu or :ns)")
        end
    else
        error("Unknown mode: $mode (expected :cayley or :pade22)")
    end

    # R_next = C * R * C'  (congruence preserves idempotency + [R,J]=0)
    CR = similar(C); Ozaki2CRT.crt_dgemm_cpu!(CR, C, R; num_moduli=num_moduli)
    Ct = transpose(C)
    R_next = similar(C); Ozaki2CRT.crt_dgemm_cpu!(R_next, CR, Ct; num_moduli=num_moduli)
    return R_next
end

# GPU variant
function ozaki2_cayley_or_pade22_step(R::CuMatrix{Float64}, Om::CuMatrix{Float64}, tau::Float64;
                                      mode::Symbol=:cayley,
                                      inv_mode::Symbol=:ns,
                                      backend::Symbol=:gpu_ozaki2,
                                      num_moduli::Int=16)::CuMatrix{Float64}
    n = size(R, 1)
    I_n = CuMatrix{Float64}(I, n, n)

    K = tau .* Om

    if mode == :cayley
        M_plus = I_n .+ K
        if inv_mode == :lu
            C = (I_n .- K) / M_plus
        elseif inv_mode == :ns
            normK = norm(M_plus)
            alpha = 1.0 / (1.05 * normK^2)
            X = alpha .* CuMatrix{Float64}(CUDA.transpose(M_plus))
            X_next = similar(X)
            Y = CUDA.zeros(Float64, n, n)
            Rmat = CUDA.zeros(Float64, n, n)
            for it in 1:60
                Ozaki2CRT.crt_dgemm!(Y, M_plus, X; num_moduli=num_moduli)
                @. Rmat = 2.0 * I_n - Y
                Ozaki2CRT.crt_dgemm!(X_next, X, Rmat; num_moduli=num_moduli)
                CUDA.synchronize()
                if it >= 2
                    diff = norm(X_next - X) / max(1.0, norm(X_next))
                    X, X_next = X_next, X
                    if diff <= 1e-13
                        break
                    end
                else
                    X, X_next = X_next, X
                end
            end
            C = (I_n .- K) * X
        end
    elseif mode == :pade22
        K2 = CUDA.zeros(Float64, n, n)
        Ozaki2CRT.crt_dgemm!(K2, K, K; num_moduli=num_moduli)
        CUDA.synchronize()
        num_mat = I_n .- K ./ 2.0 .+ K2 ./ 12.0
        den_mat = I_n .+ K ./ 2.0 .+ K2 ./ 12.0
        if inv_mode == :lu
            C = num_mat / den_mat
        elseif inv_mode == :ns
            normD = norm(den_mat)
            alpha = 1.0 / (1.05 * normD^2)
            X = alpha .* CuMatrix{Float64}(CUDA.transpose(den_mat))
            X_next = similar(X)
            Y = CUDA.zeros(Float64, n, n)
            Rmat = CUDA.zeros(Float64, n, n)
            for it in 1:60
                Ozaki2CRT.crt_dgemm!(Y, den_mat, X; num_moduli=num_moduli)
                @. Rmat = 2.0 * I_n - Y
                Ozaki2CRT.crt_dgemm!(X_next, X, Rmat; num_moduli=num_moduli)
                CUDA.synchronize()
                if it >= 2
                    diff = norm(X_next - X) / max(1.0, norm(X_next))
                    X, X_next = X_next, X
                    if diff <= 1e-13
                        break
                    end
                else
                    X, X_next = X_next, X
                end
            end
            C = num_mat * X
        end
    end

    CR = similar(C); Ozaki2CRT.crt_dgemm!(CR, C, R; num_moduli=num_moduli)
    Ct = CuMatrix{Float64}(CUDA.transpose(C))
    R_next = CUDA.zeros(Float64, n, n)
    Ozaki2CRT.crt_dgemm!(R_next, CR, Ct; num_moduli=num_moduli)
    CUDA.synchronize()
    return R_next
end

# ==============================================================================
# 3. ozaki2_metriplectic_cooling_step — metriplectic cooling with [R,J]=0
# ==============================================================================

function _tdrhb_cooling_generator(R::Matrix{Float64}, H::Matrix{Float64},
                                  J::Matrix{Float64}, Jd::Matrix{Float64};
                                  sigma::Union{Nothing,Matrix{Float64}}=nothing,
                                  num_moduli::Int=16)
    n = size(R, 1)
    I_n = Matrix{Float64}(I, n, n)
    scale = max(1.0, norm(R), norm(H), norm(J), norm(Jd))
    tol = 1e-9 * scale

    size(R) == size(H) == size(J) == size(Jd) ||
        throw(DimensionMismatch("R, H, J, and Jd must have equal dimensions"))
    iseven(n) || throw(ArgumentError("doubled-real carrier dimension must be even"))
    norm(J * J - I_n) <= tol ||
        throw(ArgumentError("this cooling owner requires a fundamental symmetry J² = I"))
    norm(transpose(J) - J) <= tol ||
        throw(ArgumentError("fundamental symmetry J must be self-adjoint"))
    norm(Jd * Jd + I_n) <= tol ||
        throw(ArgumentError("canonical doubled-real structure must satisfy Jd² = -I"))
    norm(transpose(Jd) + Jd) <= tol ||
        throw(ArgumentError("canonical doubled-real structure Jd must be skew-adjoint"))
    norm(J * Jd - Jd * J) <= tol ||
        throw(ArgumentError("J and Jd must commute for simultaneous symmetry preservation"))
    norm(R * R - R) <= tol || throw(ArgumentError("input R must be idempotent"))
    norm(transpose(R) - R) <= tol || throw(ArgumentError("input R must be self-adjoint"))
    norm(R * J - J * R) <= tol || throw(ArgumentError("input R must commute with J"))
    norm(R * Jd - Jd * R) <= tol || throw(ArgumentError("input R must commute with Jd"))
    norm(H * Jd - Jd * H) <= tol ||
        throw(ArgumentError("doubled-real Hamiltonian H must commute with Jd"))
    norm(J * transpose(H) * J - H) <= tol * max(1.0, norm(H)) ||
        throw(ArgumentError("H must be Krein-self-adjoint for J"))
    if sigma !== nothing
        size(sigma) == size(R) || throw(DimensionMismatch("sigma must match R"))
        norm(sigma * sigma - I_n) <= tol ||
            throw(ArgumentError("particle-hole symmetry sigma must be an involution"))
        norm(transpose(sigma) - sigma) <= tol ||
            throw(ArgumentError("particle-hole symmetry sigma must be self-adjoint"))
        min(norm(sigma * J - J * sigma), norm(sigma * J + J * sigma)) <= tol ||
            throw(ArgumentError("sigma must commute or anticommute with J"))
        norm(sigma * R * sigma - (I_n - R)) <= tol ||
            throw(ArgumentError("input R must satisfy sigma R sigma = I - R"))
        norm(sigma * H * sigma + H) <= tol * max(1.0, norm(H)) ||
            throw(ArgumentError("input H must be odd under particle-hole symmetry sigma"))
    end

    # This is the Lean owner’s even Hamiltonian (H + J H J)/2. Under the
    # checked hypotheses it is self-adjoint and commutes with J. Since J and
    # Jd commute, and H and R commute with Jd, it also remains in the Jd
    # commutant. The descent rotor is -[R,H_even] = [H_even,R], matching the
    # sign of C=(I-K)(I+K)⁻¹ used by ozaki2_cayley_or_pade22_step.
    JH = similar(H)
    Ozaki2CRT.crt_dgemm_cpu!(JH, J, H; num_moduli=num_moduli)
    JHJ = similar(H)
    Ozaki2CRT.crt_dgemm_cpu!(JHJ, JH, J; num_moduli=num_moduli)
    H_even = 0.5 .* (H .+ JHJ)
    norm(transpose(H_even) - H_even) <= tol * max(1.0, norm(H_even)) ||
        throw(ArgumentError("evenized Hamiltonian must be self-adjoint"))

    HeR = similar(H)
    Ozaki2CRT.crt_dgemm_cpu!(HeR, H_even, R; num_moduli=num_moduli)
    # Since H_even and R are self-adjoint, [H_even,R] = H_even*R - (H_even*R)^T.
    # This is exactly the Lean descent rotor -[R,H_even] and is skew by construction.
    Omega = HeR .- transpose(HeR)
    norm(Omega * J - J * Omega) <= tol * max(1.0, norm(Omega)) ||
        throw(ArgumentError("cooling generator failed to commute with J"))
    norm(Omega * Jd - Jd * Omega) <= tol * max(1.0, norm(Omega)) ||
        throw(ArgumentError("cooling generator failed to commute with Jd"))
    if sigma !== nothing
        norm(Omega * sigma - sigma * Omega) <= tol * max(1.0, norm(Omega)) ||
            throw(ArgumentError("cooling generator failed to commute with sigma"))
    end
    return Omega
end

function ozaki2_metriplectic_cooling_step(R::Matrix{Float64}, H::Matrix{Float64},
                                          J::Matrix{Float64};
                                          tau::Float64=0.05,
                                          mode::Symbol=:cayley,
                                          inv_mode::Symbol=:ns,
                                          backend::Symbol=:cpu_ozaki2,
                                          num_moduli::Int=16,
                                          min_dim::Int=256,
                                          sigma::Union{Nothing,Matrix{Float64}}=nothing)::MetriplecticCoolingResult
    n = size(R, 1)
    m2 = n ÷ 2
    I_m2 = Matrix{Float64}(I, m2, m2)
    Jd = [zeros(Float64, m2, m2) -I_m2; I_m2 zeros(Float64, m2, m2)]
    Omega = _tdrhb_cooling_generator(R, H, J, Jd; sigma=sigma, num_moduli=num_moduli)
    E_before = tr(H * R)
    R_next = copy(R)
    E_after = E_before
    # `:cayley` consumes K directly, while `:pade22` internally uses a=K/2.
    # Thus these are respectively the Lean scales (τ/2)•(-Ω_comm) and the
    # Padé parameter a=(τ/2)•(-Ω_comm), with Omega=-Ω_comm for descent.
    scale = mode == :pade22 ? tau : tau / 2

    # Monotone-decrease backtracking changes only the scalar step size. Every trial
    # remains a Cayley conjugation, so idempotency and both commutants are
    # preserved throughout; no repair is applied to R.
    for _ in 1:16
        candidate = ozaki2_cayley_or_pade22_step(R, Omega, scale;
                                                   mode=mode, inv_mode=inv_mode,
                                                   backend=backend, num_moduli=num_moduli)
        candidate_energy = tr(H * candidate)
        if candidate_energy < E_before
            R_next = candidate
            E_after = candidate_energy
            break
        end
        scale *= 0.5
    end
    return MetriplecticCoolingResult(R_next, E_before, E_after)
end

# GPU variant
function ozaki2_metriplectic_cooling_step(R::CuMatrix{Float64}, H::CuMatrix{Float64},
                                          J::CuMatrix{Float64};
                                          tau::Float64=0.05,
                                          mode::Symbol=:cayley,
                                          inv_mode::Symbol=:ns,
                                          backend::Symbol=:gpu_ozaki2,
                                          num_moduli::Int=16,
                                          min_dim::Int=256,
                                          sigma::Union{Nothing,CuMatrix{Float64}}=nothing)::MetriplecticCoolingResult
    n = size(R, 1)
    m2 = n ÷ 2
    I_n = CuMatrix{Float64}(I, n, n)
    I_m2 = Matrix{Float64}(I, m2, m2)
    Jd_cpu = [zeros(Float64, m2, m2) -I_m2; I_m2 zeros(Float64, m2, m2)]
    Jd = CuMatrix{Float64}(Jd_cpu)
    scale0 = max(1.0, norm(R), norm(H), norm(J), norm(Jd))
    tol = 1e-9 * scale0

    norm(J * J - I_n) <= tol ||
        throw(ArgumentError("this cooling owner requires a fundamental symmetry J² = I"))
    norm(CUDA.transpose(J) - J) <= tol ||
        throw(ArgumentError("fundamental symmetry J must be self-adjoint"))
    norm(Jd * Jd + I_n) <= tol ||
        throw(ArgumentError("canonical doubled-real structure must satisfy Jd² = -I"))
    norm(J * Jd - Jd * J) <= tol ||
        throw(ArgumentError("J and Jd must commute for simultaneous symmetry preservation"))
    norm(R * R - R) <= tol || throw(ArgumentError("input R must be idempotent"))
    norm(CUDA.transpose(R) - R) <= tol || throw(ArgumentError("input R must be self-adjoint"))
    norm(R * J - J * R) <= tol || throw(ArgumentError("input R must commute with J"))
    norm(R * Jd - Jd * R) <= tol || throw(ArgumentError("input R must commute with Jd"))
    norm(H * Jd - Jd * H) <= tol ||
        throw(ArgumentError("doubled-real Hamiltonian H must commute with Jd"))
    norm(J * CUDA.transpose(H) * J - H) <= tol * max(1.0, norm(H)) ||
        throw(ArgumentError("H must be Krein-self-adjoint for J"))
    if sigma !== nothing
        norm(sigma * sigma - I_n) <= tol ||
            throw(ArgumentError("particle-hole symmetry sigma must be an involution"))
        norm(CUDA.transpose(sigma) - sigma) <= tol ||
            throw(ArgumentError("particle-hole symmetry sigma must be self-adjoint"))
        min(norm(sigma * J - J * sigma), norm(sigma * J + J * sigma)) <= tol ||
            throw(ArgumentError("sigma must commute or anticommute with J"))
        norm(sigma * R * sigma - (I_n - R)) <= tol ||
            throw(ArgumentError("input R must satisfy sigma R sigma = I - R"))
        norm(sigma * H * sigma + H) <= tol * max(1.0, norm(H)) ||
            throw(ArgumentError("input H must be odd under particle-hole symmetry sigma"))
    end

    JH = similar(H)
    Ozaki2CRT.crt_dgemm!(JH, J, H; num_moduli=num_moduli)
    JHJ = similar(H)
    Ozaki2CRT.crt_dgemm!(JHJ, JH, J; num_moduli=num_moduli)
    H_even = 0.5 .* (H .+ JHJ)
    norm(CUDA.transpose(H_even) - H_even) <= tol * max(1.0, norm(H_even)) ||
        throw(ArgumentError("evenized Hamiltonian must be self-adjoint"))

    HeR = similar(H)
    Ozaki2CRT.crt_dgemm!(HeR, H_even, R; num_moduli=num_moduli)
    # Since H_even and R are self-adjoint, [H_even,R] = H_even*R - (H_even*R)^T.
    # This is exactly the Lean descent rotor -[R,H_even] and is skew by construction.
    Omega = HeR .- CUDA.transpose(HeR)
    norm(Omega * J - J * Omega) <= tol * max(1.0, norm(Omega)) ||
        throw(ArgumentError("cooling generator failed to commute with J"))
    norm(Omega * Jd - Jd * Omega) <= tol * max(1.0, norm(Omega)) ||
        throw(ArgumentError("cooling generator failed to commute with Jd"))
    if sigma !== nothing
        norm(Omega * sigma - sigma * Omega) <= tol * max(1.0, norm(Omega)) ||
            throw(ArgumentError("cooling generator failed to commute with sigma"))
    end
    CUDA.synchronize()

    E_before = tr(H * R)
    R_next = copy(Array(R))
    E_after = Float64(E_before)
    scale = mode == :pade22 ? tau : tau / 2
    for _ in 1:16
        candidate_gpu = ozaki2_cayley_or_pade22_step(R, Omega, scale;
                                                       mode=mode, inv_mode=inv_mode,
                                                       backend=backend, num_moduli=num_moduli)
        candidate = Array(candidate_gpu)
        candidate_energy = tr(Array(H) * candidate)
        if candidate_energy < E_before
            R_next = candidate
            E_after = candidate_energy
            break
        end
        scale *= 0.5
    end
    return MetriplecticCoolingResult(R_next, Float64(E_before), Float64(E_after))
end

# CPU Newton-Schulz pinv following the same inductive Schulz recurrence as
# Ozaki2DrazinPinv.ozaki_pinv (X_{k+1} = X_k(2I - A X_k)), using regular Julia
# matmul for CPU arrays. Reuses the tested Schulz step; no spectral fallback.
function _cpu_ozaki_pinv(A::Matrix{Float64};
                         tol::Float64=1e-12,
                         maxiter::Int=80,
                         order::Int=2,
                         polish_iters::Int=2)::Tuple{Matrix{Float64},NamedTuple}
    n = size(A, 1)
    normA = norm(A)
    normA == 0.0 && return zeros(Float64, n, n), (iters=0, converged=true, rel_diff=0.0)

    sigma2 = normA^2
    alpha = 1.0 / (1.05 * sigma2)

    X = alpha .* transpose(A)
    X_next = similar(X)
    Y = similar(X)
    Rmat = similar(X)
    I_n = Matrix{Float64}(I, n, n)

    converged = false
    iters = 0
    rel_diff = Inf
    best_rel_diff = Inf

    for it in 1:maxiter
        iters = it
        Y = A * X
        Rmat = 2.0 * I_n - Y
        X_next = X * Rmat

        if it >= 2
            diff = norm(X_next - X) / max(1.0, norm(X_next))
            X, X_next = X_next, X
            if best_rel_diff < 1e-8 && diff > 1.5 * best_rel_diff
                converged = true
                break
            end
            if diff < best_rel_diff
                best_rel_diff = diff
            end
            if diff <= tol
                converged = true
                break
            end
        else
            X, X_next = X_next, X
        end
    end

    # Native FP64 residual-form Newton-Schulz polish (R = I - A*X, X <- X + X*R)
    for _ in 1:polish_iters
        Rmat = I_n - A * X
        X_next = X + X * Rmat
        copyto!(X, X_next)
        iters += 1
    end

    return X, (iters=iters, converged=converged, rel_diff=rel_diff)
end

# ==============================================================================
# 4. ozaki2_drazin_schulz_whiten — homogeneous Weyl gauge + iterative whitening
# ==============================================================================

function _ozaki2_whitener_gemm!(C::Matrix{Float64}, A::Matrix{Float64}, B::Matrix{Float64}; num_moduli::Int)
    Ozaki2CRT.crt_dgemm_cpu!(C, A, B; num_moduli=num_moduli)
    return C
end

function _ozaki2_whitener_gemm!(C::CuMatrix{Float64}, A::CuMatrix{Float64}, B::CuMatrix{Float64}; num_moduli::Int)
    Ozaki2CRT.crt_dgemm!(C, A, B; num_moduli=num_moduli)
    return C
end

function _ozaki2_drazin_schulz_whiten(N::AbstractMatrix{Float64};
                                       tol::Float64, maxiter::Int,
                                       num_moduli::Int)
    n, m = size(N)
    n == m || throw(ArgumentError("Drazin whitening requires square N, got ($n, $m)"))
    tol > 0 || throw(ArgumentError("tol must be positive"))
    maxiter > 0 || throw(ArgumentError("maxiter must be positive"))

    I_n = N isa Matrix{Float64} ? Matrix{Float64}(I, n, n) : CuMatrix{Float64}(I, n, n)
    gemm!(C, A, B) = _ozaki2_whitener_gemm!(C, A, B; num_moduli=num_moduli)
    nrm = norm(N)
    symmetry_err = norm(N .- transpose(N)) / max(1.0, nrm)
    symmetry_err <= max(tol, 1e-14) || throw(ArgumentError("N must be symmetric; relative defect=$symmetry_err"))

    if nrm == 0.0
        Z = zeros(Float64, n, n)
        return DrazinSchulzWhitenerResult(true, 0.0, 0.0, 0.0, 0.0,
                                           0.0, 0.0, Z, Z, 0,
                                           true, true, true, true, 0, 0, 0, 0)
    end

    # Weyl gauge on homogeneous frames: Y -> sqrt(c) Y leaves [Y] unchanged
    # and sends its Gram operator N=Y'Y to N_s=cN. The Frobenius norm bounds
    # the spectral norm without an eigensolver; for PSD N this gives
    # 0 < c*lambda <= 1/1.05 on Range(N). The Drazin range projector is
    # unchanged, while N_s^+ = c^-1 N^+ and N_s^(+1/2)=c^-1/2 N^(+1/2).
    c = 1.0 / (1.05 * nrm)
    N_s = c .* N
    tau = c * tol

    # Reuse the repository's fifth-order Newton-Schulz sign recurrence to
    # suppress numerical null modes below the caller's rank tolerance.
    S = N_s .- tau .* I_n
    S2 = similar(N); S4 = similar(N); Poly = similar(N); S_next = similar(N)
    sign_converged = false
    sign_iters = 0
    for it in 1:95
        sign_iters = it
        gemm!(S2, S, S)
        gemm!(S4, S2, S2)
        @. Poly = 15.0 * I_n - 10.0 * S2 + 3.0 * S4
        gemm!(S_next, S, Poly)
        @. S_next = 0.125 * S_next
        # Preserve the self-adjoint carrier at every sign-iteration step,
        # matching the repository's established CPU/GPU range-filter owner.
        @. S_next = 0.5 * (S_next + transpose(S_next))
        rel = norm(S_next .- S) / max(1.0, norm(S_next))
        S, S_next = S_next, S
        if it >= 10 && rel <= max(tol, 1e-15)
            sign_converged = true
            break
        end
    end
    P_cut = 0.5 .* (I_n .+ S)
    P2 = similar(N)
    rangeproj_converged = false
    rangeproj_iters = 0
    # McWeeny polynomial retraction P ↦ 3P² - 2P³, stopped by the
    # idempotency residual rather than an arbitrary fixed polish count.
    for it in 1:maxiter
        rangeproj_iters = it
        gemm!(P2, P_cut, P_cut)
        @. Poly = 3.0 * I_n - 2.0 * P_cut
        gemm!(S_next, P2, Poly)
        @. S_next = 0.5 * (S_next + transpose(S_next))
        P_cut, S_next = S_next, P_cut
        gemm!(P2, P_cut, P_cut)
        rel = norm(P2 .- P_cut) / max(1.0, norm(P_cut))
        if rel <= tol
            rangeproj_converged = true
            break
        end
    end

    # Compress to the retained range before the index-one Schulz-Drazin solve.
    T = similar(N); N_kept = similar(N)
    gemm!(T, P_cut, N)
    gemm!(N_kept, T, P_cut)
    N_scaled = c .* N_kept
    N2 = similar(N); gemm!(N2, N_scaled, N_scaled)
    scale2 = norm(N2)
    if scale2 == 0.0
        Z = zeros(Float64, n, n)
        return DrazinSchulzWhitenerResult(true, 0.0, 0.0, 0.0, 0.0,
                                           0.0, 0.0, Z, Z, sign_iters,
                                           sign_converged, rangeproj_converged,
                                           true, true, sign_iters, rangeproj_iters, 0, 0)
    end

    # Inductive Schulz-Drazin recurrence X_{j+1}=X_j(2I-N_scaled*X_j),
    # with the range-aligned seed alpha*N_scaled from the Lean owner.
    alpha = 1.0 / (1.05 * scale2)
    Xs = alpha .* N_scaled
    X_next = similar(N); NX = similar(N); R = similar(N)
    schulz_converged = false
    schulz_iters = 0
    for it in 1:maxiter
        schulz_iters = it
        gemm!(NX, N_scaled, Xs)
        # `P_cut` is the identity of the retained Peirce corner. Using the
        # ambient identity here would amplify roundoff in the discarded kernel.
        @. R = 2.0 * P_cut - NX
        gemm!(X_next, Xs, R)
        @. X_next = 0.5 * (X_next + transpose(X_next))
        Xs, X_next = X_next, Xs
        # Convergence is certified by the Drazin support equation N_s X = P_cut,
        # the invariant used by the Lean outer-inverse theorem; iterate-step size
        # alone can hide an unresolved small active eigenvalue.
        gemm!(NX, N_scaled, Xs)
        rel = norm(P_cut .- NX) / max(1.0, norm(P_cut))
        if rel <= tol
            schulz_converged = true
            break
        end
    end

    # The Drazin product must agree with the constructed range idempotent.
    # Use that idempotent itself as the corner identity for coupled Newton–Schulz;
    # this is the exact seed contract in CoupledInvSqrtNormedConvergence.
    gemm!(P2, N_scaled, Xs)
    drazin_proj_err = norm(P_cut .- P2) / max(1.0, norm(P_cut))
    P = copy(P_cut)
    Y = copy(N_scaled); Z = copy(P)
    Y_next = similar(N); Z_next = similar(N); ZY = similar(N); Cstep = similar(N)
    coupled_converged = false
    coupled_iters = 0
    for it in 1:maxiter
        coupled_iters = it
        gemm!(ZY, Z, Y)
        err = norm(P .- ZY) / max(1.0, norm(P))
        @. Cstep = 1.5 * P - 0.5 * ZY
        gemm!(Y_next, Y, Cstep)
        gemm!(Z_next, Cstep, Z)
        # The PSD coupled sequence is self-adjoint at each exact iterate;
        # retain that involution in finite-precision Ozaki products.
        @. Y_next = 0.5 * (Y_next + transpose(Y_next))
        @. Z_next = 0.5 * (Z_next + transpose(Z_next))
        Y, Y_next = Y_next, Y
        Z, Z_next = Z_next, Z
        if err <= tol
            coupled_converged = true
            break
        end
    end

    # Whitener is constructed from the Schulz-Drazin range-aligned inverse,
    # not from the coupled NS product Z*Z (which gives (N_scaled^+)^2, not N_scaled^+).
    X = c .* Xs
    # Check the four Moore-Penrose equations and both support identities.
    # Return P_cut, the range idempotent used as the corner identity; separately
    # check the Drazin product above rather than substituting NX for that owner.
    gemm!(P2, N_kept, X)                  # P_X = N X
    gemm!(NX, P2, N_kept)                 # N X N
    mp_reflexive = norm(NX .- N_kept) / max(1.0, norm(N_kept))
    gemm!(T, X, N_kept)                   # X N
    gemm!(R, T, X)                        # X N X
    whitener_err = norm(R .- X) / max(1.0, norm(X))
    gemm!(R, P_cut, P_cut)
    proj_idem = norm(R .- P_cut) / max(1.0, norm(P_cut))
    gemm!(T, P_cut, N_kept)
    mp_left = norm(T .- N_kept) / max(1.0, norm(N_kept))
    gemm!(T, N_kept, P_cut)
    mp_pinv = norm(T .- N_kept) / max(1.0, norm(N_kept))
    # P_X and XN must be self-adjoint for the Moore-Penrose equations.
    gemm!(T, X, N_kept)
    mp_selfadjoint = max(norm(P2 .- transpose(P2)), norm(T .- transpose(T))) / max(1.0, norm(P2))

residual_ok = maximum((proj_idem, whitener_err, mp_left, mp_pinv,
                            mp_reflexive, mp_selfadjoint)) <= max(10.0 * tol, 1e-12)
    converged = sign_converged && rangeproj_converged && schulz_converged &&
                drazin_proj_err <= tol && residual_ok
    X_out = Array(X)
    P_out = Array(P_cut)
    return DrazinSchulzWhitenerResult(converged, proj_idem, whitener_err,
                                       mp_left, mp_pinv, mp_reflexive,
                                       mp_selfadjoint, P_out, X_out,
                                       sign_iters + schulz_iters + coupled_iters,
                                       sign_converged, rangeproj_converged,
                                       schulz_converged, coupled_converged,
                                       sign_iters, rangeproj_iters,
                                       schulz_iters, coupled_iters)
end

function ozaki2_drazin_schulz_whiten(N_psd::Matrix{Float64};
                                     tol::Float64=1e-13,
                                     maxiter::Int=80,
                                     backend::Symbol=:cpu_ozaki2,
                                     num_moduli::Int=16)::DrazinSchulzWhitenerResult
    return _ozaki2_drazin_schulz_whiten(N_psd; tol=tol, maxiter=maxiter,
                                         num_moduli=num_moduli)
end

function ozaki2_drazin_schulz_whiten(N_psd::CuMatrix{Float64};
                                     tol::Float64=1e-13,
                                     maxiter::Int=80,
                                     backend::Symbol=:gpu_ozaki2,
                                     num_moduli::Int=16)::DrazinSchulzWhitenerResult
    return _ozaki2_drazin_schulz_whiten(N_psd; tol=tol, maxiter=maxiter,
                                         num_moduli=num_moduli)
end
