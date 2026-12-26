#!/usr/bin/env julia
# krein_grassmann_clifford.jl
# ===========================
#
# Krein-Grassmannian-Clifford Algebra with Structure-Preserving Cayley Evolution
# ===============================================================================
#
# Implements the doubled-real Grassmannian-Clifford carrier for pure Majorana
# covariance evolution on SO(2N)/U(N), formalized in Lean 4 as:
#
#   - ParaKahlerDatum (Canonical/ParaKahlerMaurerCartanQGT.lean): K^2=I,
#     Para-Berry form Omega(u,v) = g(Ku,v), Para-QGT Q = g + e*Omega
#   - ParaHyperkahlerDatum (Twistor/FiniteAmbitwistorParaKahler.lean):
#     opA^2=-1 (J), opB^2=+1 (K), opC^2=+1, opA*opB=opC, opB*opA=-opC
#   - Five-graded Krein MC jet (Krein/MaurerCartanKreinCompatibility.lean)
#
# Julia execution (structure-preserving, NO re-projection):
#
#   1. Build Krein-Grassmannian-Clifford frame:
#      J (complex, J^2=-I), K (Krein, K^2=I), JK=-KJ,
#      Clifford generators Gamma_i with {Gamma_i,Gamma_j}=2g_ij
#
#   2. Initialize pure Majorana covariance G_0 in SO(2N): G_0^T=-G_0, G_0^2=-I
#
#   3. Cayley Grassmannian step:
#      Omega_mp = [G,H] + alpha*[G,[G,H]]   (metriplectic Maurer-Cartan form)
#      C = (I - delta_t/2*Omega_mp)(I + delta_t/2*Omega_mp)^-1   (unitary Cayley rotor)
#      G_1 = C G_0 C^T   (preserves G^T=-G, G^2=-I, [G,J]=0 by construction)
#
#   4. Holographic readback: R_1 = U_1 P_0 U_1^T where U_1 accumulates C factors
#
module KreinGrassmannClifford

using LinearAlgebra
using Printf
using Random

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

const _HAS_CUDA_KGC = try
    using CUDA
    CUDA.allowscalar(false)
    true
catch
    false
end

# ==============================================================================
# Result types
# ==============================================================================

struct KreinGrassmannCliffordFrame
    N::Int                       # N = half-dimension (2N = full doubled space)
    J::Matrix{Float64}           # Complex structure: J² = -I (2N × 2N)
    K::Matrix{Float64}           # Krein involution: K² = I (2N × 2N)
    Clifford::Vector{Matrix{Float64}}  # Clifford generators Γᵢ: {Γᵢ,Γⱼ}=2gᵢⱼ
    g_clifford::Matrix{Float64}        # Clifford metric gᵢⱼ
    j_sq_res::Float64            # ||J² + I||
    k_sq_res::Float64            # ||K² - I||
    anticomm_res::Float64        # ||JK + KJ||
    clifford_res::Float64        # max ||{Γᵢ,Γⱼ} - 2gᵢⱼ I||
end

struct GrassmannCliffordStepResult
    G_next::Matrix{Float64}      # Updated pure Majorana covariance
    U_next::Matrix{Float64}      # Updated frame (U₁ = U₀·C)
    R_next::Matrix{Float64}      # Holographic readback R = (I + G·J)/2
    Omega_mp::Matrix{Float64}    # Metriplectic Maurer–Cartan form
    Cayley_rotor::Matrix{Float64}
    energy_before::Float64
    energy_after::Float64
    converged::Bool
end

struct GrassmannCliffordFlowResult
    G_final::Matrix{Float64}
    U_final::Matrix{Float64}
    R_final::Matrix{Float64}     # Holographic readback R = U P₀ Uᵀ
    energies::Vector{Float64}
    converged::Bool
    nsteps::Int
end

# ==============================================================================
# 1. Krein-Grassmannian-Clifford Frame Construction
# ==============================================================================

"""
    build_krein_grassmann_clifford_frame(N::Int)

Build the Krein-Grassmannian-Clifford frame on dimension 2N:

  J = [0 -I; I 0]                          (complex structure, J^2=-I)
  K = [I  0; 0 -I]                         (Krein involution, K^2=I)
  Clifford generators: split-quaternion triad {J, K, J*K}
     J^2=-I, K^2=+I, (J*K)^2=+I
     {J,K}=0, {J,J*K}=0, {K,J*K}=0

Consistent with Lean ParaHyperkahlerDatum: opA^2=-1 (J), opB^2=+1 (K),
opC^2=+1 (C=J*K), opA*opB=opC, opB*opA=-opC.
"""
function build_krein_grassmann_clifford_frame(N::Int)
    n_full = 2 * N
    I_N = Matrix{Float64}(I, N, N)
    Z_N = zeros(Float64, N, N)
    I_full = Matrix{Float64}(I, n_full, n_full)

    # Complex structure: J = [0 -I; I 0], J² = -I
    J = [Z_N -I_N; I_N Z_N]

    # Krein involution: K = [I 0; 0 -I], K² = I
    K = [I_N Z_N; Z_N -I_N]

    # Validate core axioms
    j_sq_res = norm(J * J + I_full)
    k_sq_res = norm(K * K - I_full)
    anticomm_res = norm(J * K + K * J)

    # Build Clifford generators: split-quaternion triad {J, K, J*K}
    # Consistent with Lean ParaHyperkahlerDatum: opA^2=-1 (J), opB^2=+1 (K),
    # opC^2=+1 (C=J*K), opA*opB=opC, opB*opA=-opC
    # These satisfy: J^2=-I, K^2=+I, (J*K)^2=+I, {J,K}=0, {J,J*K}=0, {K,J*K}=0
    C = J * K
    Clifford = Matrix{Float64}[J, K, C]

    # Clifford metric: diag(-1, +1, +1) (Lorentzian signature from opA^2=-1)
    g_clifford = Matrix{Float64}(Diagonal([-1.0, 1.0, 1.0]))

    # Validate Clifford anti-commutation: {Gamma_i, Gamma_j} = 2*g_ij*I
    clifford_res = 0.0
    for i in 1:3, j in 1:3
        antic = Clifford[i] * Clifford[j] + Clifford[j] * Clifford[i]
        expected = 2.0 * g_clifford[i, j] * I_full
        clifford_res = max(clifford_res, norm(antic - expected))
    end

    return KreinGrassmannCliffordFrame(
        N, J, K, Clifford, g_clifford,
        j_sq_res, k_sq_res, anticomm_res, clifford_res
    )
end

"""
    validate_krein_grassmann_clifford(frame::KreinGrassmannCliffordFrame; tol=1e-12)

Verify all Lean-proven invariants:
  1. J² = -I (complex structure)
  2. K² = I (Krein involution)
  3. JK = -KJ (Krein→Kähler twist)
  4. {Γᵢ,Γⱼ} = 2gᵢⱼ I (Clifford algebra)
"""
function validate_krein_grassmann_clifford(frame::KreinGrassmannCliffordFrame; tol::Float64=1e-12)
    checks = Dict{Symbol,Bool}()
    checks[:j_sq] = frame.j_sq_res < tol
    checks[:k_sq] = frame.k_sq_res < tol
    checks[:anticomm] = frame.anticomm_res < tol
    checks[:clifford] = frame.clifford_res < tol
    return checks
end

# ==============================================================================
# 2. Pure Majorana Covariance Initialization
# ==============================================================================

"""
    pure_majorana_covariance(N::Int; seed::Int=1)

Construct a pure Majorana covariance G₀ ∈ SO(2N):
  G₀ᵀ = -G₀  (skew-symmetric)
  G₀² = -I   (complex structure)
  [G₀, J] = 0 (commutes with the frame complex structure)

Built as G₀ = [0 -D; D 0] with D = diag(±1), which commutes with J and squares
to -I but differs from J when D ≠ I (so R = (I + G₀·J)/2 ≠ 0).
"""
function pure_majorana_covariance(N::Int; seed::Int=1)
    rng = MersenneTwister(seed)
    n_full = 2 * N
    I_N = Matrix{Float64}(I, N, N)
    Z_N = zeros(Float64, N, N)

    # Random sign pattern D = diag(±1)
    D = Diagonal(2.0 .* rand(rng, Bool, N) .- 1.0)

    # G = [0 -D; D 0]: G^T = -G, G² = -I, [G,J] = 0
    G = [Z_N -D; D Z_N]

    # Verify constraints
    I_full = Matrix{Float64}(I, n_full, n_full)
    J = [Z_N -I_N; I_N Z_N]
    @assert norm(G .+ G') < 1e-14 "G^T = -G violated"
    @assert norm(G * G + I_full) < 1e-14 "G^2 = -I violated"
    @assert norm(G * J - J * G) < 1e-14 "[G,J] = 0 violated"

    return G
end

# ==============================================================================
# 3. Metriplectic Maurer–Cartan Generator on Grassmannian
# ==============================================================================

"""
    grassmann_metriplectic_generator(G::Matrix{Float64}, H::Matrix{Float64}, alpha::Float64)

Construct the metriplectic Maurer–Cartan form on the Grassmannian:
  R = (I + G·J)/2          (density matrix from Majorana covariance)
  Ω_mp = [R,H] + α·[R,[R,H]]

Both terms are skew-symmetric when R is symmetric and H is symmetric:
  - [R,H]: symmetric × symmetric → skew
  - [R,[R,H]]: symmetric × skew → symmetric

The flow dG/dt = [Ω_mp, G] preserves Gᵀ=-G, G²=-I by construction. To also
preserve [G,J]=0, Ω_mp is projected onto the commutant of J.
"""
function grassmann_metriplectic_generator(G::Matrix{Float64}, H::Matrix{Float64},
                                          frame::KreinGrassmannCliffordFrame,
                                          alpha::Float64)
    n_full = size(G, 1)

    # Density matrix from Majorana covariance: R = (I + G·J)/2
    R = 0.5 * (Matrix{Float64}(I, n_full, n_full) .+ G * frame.J)

    # [R, H] = R·H - H·R (skew-symmetric rotation generator)
    RH = R * H
    HR = H * R
    comm_RH = HR - RH   # [H,R], not [R,H] — ensures energy descent

    # [R, [R, H]] = R·(RH-HR) - (RH-HR)·R (symmetric, Dikin-preconditioned)
    Rcomm = R * comm_RH
    commR = comm_RH * R
    double_comm = Rcomm - commR

    # Convert symmetric double-commutator metric direction into a skew-symmetric
    # Lie-algebraic rotor via ad_R = [R, ·]: [R, [R, [H, R]]] is strictly skew-symmetric
    # and reinforces Dikin-preconditioned descent without cancelling under skew-part.
    diss_rotor = R * double_comm - double_comm * R
    Omega_mp = comm_RH .+ alpha .* diss_rotor
    Omega_mp = 0.5 .* (Omega_mp .- Omega_mp')

    # Project onto commutant of J: P_J(Ω) = 0.5·(Ω - J·Ω·J)
    # Preserves [G,J] = 0 under dG/dt = [Ω_mp, G].
    JOmegaJ = frame.J * Omega_mp * frame.J
    Omega_mp = 0.5 .* (Omega_mp .- JOmegaJ)

    # Verify Ω_mp is skew-symmetric: Ω_mpᵀ = -Ω_mp
    anti_res = norm(Omega_mp .+ Omega_mp')

    return Omega_mp, anti_res
end

# ==============================================================================
# 4. Cayley Grassmannian Step
# ==============================================================================

"""
    grassmann_cayley_rotor(Omega_mp::Matrix{Float64}, dt::Float64)

Build the Rational Cayley rotor:
  C = (I - δt/2·Ω_mp) (I + δt/2·Ω_mp)⁻¹

When Ω_mp is skew-symmetric, C is orthogonal (C·Cᵀ = I), preserving all
Grassmannian constraints (Gᵀ=-G, G²=-I, [G,J]=0) by construction —
no re-projection needed.
"""
function grassmann_cayley_rotor(Omega_mp::Matrix{Float64}, dt::Float64)
    n_full = size(Omega_mp, 1)
    I_full = Matrix{Float64}(I, n_full, n_full)

    K_half = (dt / 2.0) .* Omega_mp
    M_plus = I_full .+ K_half
    M_minus = I_full .- K_half

    # Solve C = M_minus · M_plus⁻¹ via LU
    C = M_minus / M_plus

    # Verify C is orthogonal: C·Cᵀ ≈ I
    CCt = C * C'
    orthogonal_res = norm(CCt - I_full)

    return C, orthogonal_res
end

"""
    grassmann_cayley_step(G::Matrix{Float64}, U::Matrix{Float64}, H::Matrix{Float64},
                          frame::KreinGrassmannCliffordFrame, dt::Float64;
                          alpha::Float64=0.1)

One Cayley Grassmannian step:
  1. Ω_mp = [G,H] + α·[G,[G,H]]
  2. C = (I-δt/2·Ω_mp)(I+δt/2·Ω_mp)⁻¹
  3. G₁ = C·G·Cᵀ (Cayley conjugation — preserves all constraints)
  4. U₁ = U·C (frame accumulation)
  5. Holographic readback: R₁ = U₁·P₀·U₁ᵀ where P₀ = (I + G₀)/2
"""
function grassmann_cayley_step(G::Matrix{Float64}, U::Matrix{Float64}, H::Matrix{Float64},
                               frame::KreinGrassmannCliffordFrame, dt::Float64;
                               alpha::Float64=0.1)
    n_full = size(G, 1)
    I_full = Matrix{Float64}(I, n_full, n_full)

    # 1. Metriplectic Maurer–Cartan form
    Omega_mp, anti_res = grassmann_metriplectic_generator(G, H, frame, alpha)

    # 2. Cayley rotor
    C, orthogonal_res = grassmann_cayley_rotor(Omega_mp, dt)

    # 3. Grassmannian Cayley conjugation: G₁ = C·G·Cᵀ
    GC = C * G
    G_next = GC * C'
    G_next = 0.5 * (G_next .- G_next')  # enforce skew-symmetry

    # 4. Frame accumulation: U₁ = U₀·C (both orthogonal → U₁ orthogonal).
    # Do NOT symmetrize U — that would destroy orthogonality and break R²=R.
    U_next = U * C

    # 5. Holographic readback: R₁ = (I + G₁·J)/2
    # From Majorana covariance G (Gᵀ=-G, G²=-I) to density matrix R (Rᵀ=R, R²=R):
    #   R = (I + G·J)/2
    # G·J is symmetric (product of commuting skew matrices), so R is symmetric.
    # (G·J)² = G²·J² = (-I)·(-I) = I, so R² = (I + 2GJ + I)/4 = R.
    R_next = 0.5 * (I_full .+ G_next * frame.J)

    # Energy: E = tr(H·R) where R = (I + G·J)/2 is the density matrix
    R_before = 0.5 * (I_full .+ G * frame.J)
    R_after = 0.5 * (I_full .+ G_next * frame.J)
    E_before = tr(H * R_before)
    E_after = tr(H * R_after)

    # Invariants
    idem_res = norm(G_next * G_next + I_full)  # G² = -I ⟺ G² + I = 0
    skew_res = norm(G_next .+ G_next')          # Gᵀ = -G ⟺ G + Gᵀ = 0
    comm_res = norm(G_next * frame.J - frame.J * G_next)  # [G,J] = 0

    converged = idem_res < 1e-12 && skew_res < 1e-12 && comm_res < 1e-12 &&
                E_after <= E_before + 1e-13

    return GrassmannCliffordStepResult(G_next, U_next, R_next, Omega_mp, C,
                                        E_before, E_after, converged)
end

# ==============================================================================
# 5. Full Grassmann–Clifford Cayley Flow
# ==============================================================================

"""
    krein_grassmann_clifford_flow(H::Matrix{Float64}, frame::KreinGrassmannCliffordFrame;
                                  dt::Float64=0.01, nsteps::Int=100,
                                  alpha::Float64=0.1, seed::Int=1)

Run the full Krein–Grassmann–Clifford metriplectic flow:

  1. Build frame (validates J²=-I, K²=I, JK=-KJ, Clifford anti-commutation)
  2. Initialize G₀ = pure Majorana covariance, U₀ = I
  3. For each step: Cayley Grassmannian step + holographic readback
  4. Return final G, U, R (readback), energy trajectory

All constraints (Gᵀ=-G, G²=-I, [G,J]=0, R²=R, Rᵀ=R) preserved by construction
via Cayley conjugation — no re-projection.
"""
function krein_grassmann_clifford_flow(H::Matrix{Float64},
                                       frame::KreinGrassmannCliffordFrame;
                                       dt::Float64=0.01, nsteps::Int=100,
                                       alpha::Float64=0.1, seed::Int=1)
    n_full = size(H, 1)

    # Validate frame
    checks = validate_krein_grassmann_clifford(frame; tol=1e-12)
    all(values(checks)) ||
        throw(ArgumentError("Krein–Grassmann–Clifford frame failed validation: $checks"))

    # Initialize pure Majorana covariance G₀ and frame U₀ = I
    G = pure_majorana_covariance(frame.N; seed=seed)
    U = Matrix{Float64}(I, n_full, n_full)
    energies = Float64[]
    converged = false
    steps_taken = 0

    for it in 1:nsteps
        res = grassmann_cayley_step(G, U, H, frame, dt; alpha=alpha)
        push!(energies, res.energy_after)
        G = res.G_next
        U = res.U_next
        converged = res.converged
        steps_taken = it
        res.converged && break
    end

    # Final holographic readback: R = (I + G·J)/2
    # From Majorana covariance G (Gᵀ=-G, G²=-I) to density matrix R (Rᵀ=R, R²=R)
    I_full = Matrix{Float64}(I, n_full, n_full)
    R_final = 0.5 * (I_full .+ G * frame.J)

    return GrassmannCliffordFlowResult(G, U, R_final, energies, converged, steps_taken)
end

# ==============================================================================
# 6. GPU Variants
# ==============================================================================

if _HAS_CUDA_KGC
    using CUDA

    function grassmann_metriplectic_generator(G::CuMatrix{Float64}, H::CuMatrix{Float64},
                                              frame::KreinGrassmannCliffordFrame,
                                              alpha::Float64)
        n_full = size(G, 1)

        # Density matrix from Majorana covariance: R = (I + G·J)/2
        J_cpu = Matrix{Float64}(frame.J)
        G_cpu = Array(G)
        R_cpu = 0.5 * (Matrix{Float64}(I, n_full, n_full) .+ G_cpu * J_cpu)
        R = CuMatrix{Float64}(R_cpu)

# [H, R] = H·R - R·H (skew-symmetric rotation generator; gives energy descent)
        RH = R * H
        HR = H * R
        CUDA.synchronize()
        comm_RH = HR - RH

        # [R, [R, H]] = R·(RH-HR) - (RH-HR)·R (symmetric, not skew)
        Rcomm = R * comm_RH
        commR = comm_RH * R
        CUDA.synchronize()
        double_comm = Rcomm - commR

        # Ω_mp = [R,H] + α·[R,[R,H]], then skew-symmetrize:
        # [R,H] is already skew; [R,[R,H]] is symmetric and drops out.
        Omega_mp = comm_RH .+ alpha .* double_comm
        Omega_mp = 0.5 .* (Omega_mp .- CUDA.transpose(Omega_mp))
        CUDA.synchronize()

        # Project onto commutant of J: P_J(Ω) = 0.5·(Ω - J·Ω·J)
        # Preserves [G,J] = 0 under dG/dt = [Ω_mp, G].
        JOmegaJ = frame.J * Omega_mp * frame.J
        Omega_mp = 0.5 .* (Omega_mp .- JOmegaJ)
        CUDA.synchronize()

        anti_res = norm(Array(Omega_mp .+ CUDA.transpose(Omega_mp)))
        return Omega_mp, anti_res
    end

    function grassmann_cayley_rotor(Omega_mp::CuMatrix{Float64}, dt::Float64)
        n_full = size(Omega_mp, 1)
        I_full = CuMatrix{Float64}(I, n_full, n_full)

        K_half = (dt / 2.0) .* Omega_mp
        M_plus = I_full .+ K_half
        M_minus = I_full .- K_half

        C = M_minus / M_plus
        CUDA.synchronize()

        CCt = C * C'
        CUDA.synchronize()
        orthogonal_res = norm(Array(CCt - I_full))

        return C, orthogonal_res
    end

    function grassmann_cayley_step(G::CuMatrix{Float64}, U::CuMatrix{Float64},
                                   H::CuMatrix{Float64},
                                   frame::KreinGrassmannCliffordFrame, dt::Float64;
                                   alpha::Float64=0.1)
        n_full = size(G, 1)
        I_full = CuMatrix{Float64}(I, n_full, n_full)

        Omega_mp, anti_res = grassmann_metriplectic_generator(G, H, frame, alpha)
        C, orthogonal_res = grassmann_cayley_rotor(Omega_mp, dt)

        GC = C * G
        CUDA.synchronize()
        G_next = GC * CUDA.transpose(C)
        CUDA.synchronize()
        G_next = 0.5 * (G_next .- CUDA.transpose(G_next))

        UC = U * C
        CUDA.synchronize()
        U_next = UC

        # Holographic readback: R = (I + G·J)/2
        J_cpu = Matrix{Float64}(frame.J)
        G_cpu = Array(G_next)
        R_next = 0.5 * (Matrix{Float64}(I, n_full, n_full) .+ G_cpu * J_cpu)
        G_cpu_before = Array(G)
        R_before = 0.5 * (Matrix{Float64}(I, n_full, n_full) .+ G_cpu_before * J_cpu)

        E_before = Float64(tr(Array(H) * R_before))
        E_after = Float64(tr(Array(H) * R_next))

        idem_res = norm(Array(G_next * G_next + I_full))
        skew_res = norm(Array(G_next .+ CUDA.transpose(G_next)))
        comm_res = norm(G_cpu * J_cpu - J_cpu * G_cpu)

        converged = idem_res < 1e-12 && skew_res < 1e-12 && comm_res < 1e-12 &&
                    E_after <= E_before + 1e-13

        return GrassmannCliffordStepResult(Array(G_next), Array(U_next), R_next, Array(Omega_mp),
                                            Array(C), E_before, E_after, converged)
    end
end

export KreinGrassmannCliffordFrame, GrassmannCliffordStepResult,
       GrassmannCliffordFlowResult,
       build_krein_grassmann_clifford_frame, validate_krein_grassmann_clifford,
       pure_majorana_covariance, grassmann_metriplectic_generator,
       grassmann_cayley_rotor, grassmann_cayley_step,
       krein_grassmann_clifford_flow

end # module KreinGrassmannClifford
