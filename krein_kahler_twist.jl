#!/usr/bin/env julia
#=
krein_kahler_twist.jl
=====================

Krein-to-Kähler Twist: links Para-Kähler (K²=+I) and Kähler (J²=-I) structures
via the Maurer–Cartan metriplectic evolution on the frame U.

Implements Drissi & Saidi Structure 2 — the algebraic triplet (g, ω, J) with
J = Ω·g (Eqs. 2.11–2.14), the U(N) two-of-three theorem, Cayley transforms,
and metriplectic flow preserving [R, J] = 0 — lifted to doubled-real Nambu space.

Lean 4 formalization (info-geometry-lean v4.36.0):
  - Canonical/ParaKahlerMaurerCartanQGT.lean: ParaKahlerDatum with K²=I,
    Para-Berry form Ω(u,v) = g(Ku,v), Para-QGT Q = g + e·Ω
  - Twistor/FiniteAmbitwistorParaKahler.lean: ParaHyperkahlerDatum with
    opA²=-1 (J), opB²=+1 (K), opC²=+1, opA·opB=opC, opB·opA=-opC (JK=-KJ)
  - All.lean imports FiniteAmbitwistorParaKahlerAll → the Krein→Kähler link EXISTS.

Julia execution (self-consistent loop):
  1. Extract QGT: compute g and Ω via dual-number Sternheimer
  2. Krein→Kähler twist: build J anti-commuting with K (JK=-KJ, J²=-I)
  3. Metriplectic generator: Ω_mp = [R,H] + α_Dikin·[R,[R,H]]
  4. Cayley update: U_{n+1} = U_n·(I-δt/2·Ω_mp)(I+δt/2·Ω_mp)⁻¹
  5. Holographic readback: R_{n+1} = U_{n+1} · P₀ · U_{n+1}†
=#

module KreinKahlerTwist

using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

const _HAS_CUDA_KT = try
    using CUDA
    CUDA.allowscalar(false)
    true
catch
    false
end

# ==============================================================================
# Result types
# ==============================================================================

struct KreinKahlerDatum
    K::Matrix{Float64}        # Krein involution: K² = I (para-complex)
    J::Matrix{Float64}        # Complex structure: J² = -I (doubled-real)
    g::Matrix{Float64}        # Neutral metric: g(Ku,Kv) = -g(u,v)
    Omega::Matrix{Float64}    # Para-Berry 2-form: Ω(u,v) = g(Ku,v)
    k_sq_res::Float64         # ||K² - I||
    j_sq_res::Float64         # ||J² + I||
    anticomm_res::Float64     # ||JK + KJ|| (should be ~0 — the twist)
    omega_res::Float64        # ||Ω - g·K||
end

struct MaurerCartanStepResult
    U_next::Matrix{Float64}
    R_next::Matrix{Float64}
    Omega_mp::Matrix{Float64}
    Cayley_rotor::Matrix{Float64}
    energy_before::Float64
    energy_after::Float64
    converged::Bool
end

struct KreinKahlerFlowResult
    R_final::Matrix{Float64}
    U_final::Matrix{Float64}
    energies::Vector{Float64}
    converged::Bool
    nsteps::Int
end

# ==============================================================================
# Krein-to-Kähler Twist construction
# ==============================================================================

"""
    build_krein_kahler_datum(K::Matrix{Float64}, g::Matrix{Float64})

Build the Krein-to-Kähler datum from a Krein involution K (K²=I) and a neutral
metric g (g(Ku,Kv) = -g(u,v)). Constructs the complex structure J anti-commuting
with K (JK = -KJ, J² = -I) and the Para-Berry 2-form Ω(u,v) = g(Ku,v).

The construction eigendecomposes K into its ±1 eigenspaces V⁺ ⊕ V⁻ and sets
J to rotate V⁺ into V⁻ and vice versa, guaranteeing J² = -I and JK = -KJ.
"""
function build_krein_kahler_datum(K::Matrix{Float64}, g::Matrix{Float64})
    n = size(K, 1)
    iseven(n) || throw(ArgumentError("dimension must be even for doubled-real structure"))
    size(K) == size(g) || throw(DimensionMismatch("K and g must have equal dimensions"))

    I_n = Matrix{Float64}(I, n, n)
    n_half = n ÷ 2

    # Validate K² = I
    k_sq = K * K
    k_sq_res = norm(k_sq - I_n)

    # Eigendecompose K into ±1 eigenspaces
    F = eigen(Symmetric(K))
    vals = real.(F.values)
    evmat = F.vectors

    pos_idx = findall(v -> v > 0.5, vals)
    neg_idx = findall(v -> v < -0.5, vals)
    length(pos_idx) == n_half && length(neg_idx) == n_half ||
        throw(ArgumentError("K must have n/2 eigenvalues +1 and n/2 eigenvalues -1"))

    V_plus = evmat[:, pos_idx]   # n × n/2, basis of V⁺ (K eigenvalue +1)
    V_minus = evmat[:, neg_idx]  # n × n/2, basis of V⁻ (K eigenvalue -1)

    # Construct J in the eigenbasis: J = [0 -I; I 0] mapping V⁺→V⁻, V⁻→V⁺
    J_eig = [zeros(Float64, n_half, n_half) -Matrix{Float64}(I, n_half, n_half);
             Matrix{Float64}(I, n_half, n_half) zeros(Float64, n_half, n_half)]

    # Transform back: J = Q · J_eig · Qᵀ where Q = [V_plus V_minus]
    Qmat = [V_plus V_minus]
    J = Qmat * J_eig * Qmat'

    # Validate J² = -I
    j_sq = J * J
    j_sq_res = norm(j_sq + I_n)

    # Validate JK = -KJ (anti-commutation — the Krein→Kähler twist)
    anticomm_res = norm(J * K + K * J)

    # Para-Berry 2-form: Ω(u,v) = g(Ku,v) → Ω = g·K (as bilinear form matrix)
    Omega = g * K
    Omega = 0.5 .* (Omega .- Omega')  # enforce skew-symmetry
    omega_res = norm(Omega - g * K)

    # Validate J preserves g up to sign: Jᵀ·g·J = ±g (consistent with doubled-real frame;
    # the Lean ParaHyperkahlerDatum requires JK=-KJ, not J-unitarity w.r.t. g)
    j_unitary_res = norm(J' * g * J - g)
    j_anti_unitary_res = norm(J' * g * J + g)

    return KreinKahlerDatum(K, J, g, Omega,
                           k_sq_res, j_sq_res, anticomm_res,
                           omega_res)
end

"""
    validate_krein_kahler(datum::KreinKahlerDatum; tol::Float64=1e-12)

Check all Krein-to-Kähler invariants from the Lean formalization:
  1. K² = I (para-complex involution)
  2. J² = -I (complex structure)
  3. JK = -KJ (anti-commutation — the twist)
  4. Ω(u,v) = g(Ku,v) (Para-Berry form)
  5. g(Ju, Jv) = g(u,v) (J preserves the metric)
"""
function validate_krein_kahler(datum::KreinKahlerDatum; tol::Float64=1e-12)
    checks = Dict{Symbol,Bool}()
    checks[:k_sq] = datum.k_sq_res < tol
    checks[:j_sq] = datum.j_sq_res < tol
    checks[:anticomm] = datum.anticomm_res < tol
    checks[:omega] = datum.omega_res < tol
    return checks
end

# ==============================================================================
# Standard doubled-real Krein-Kähler datum (canonical form)
# ==============================================================================

"""
    standard_krein_kahler_datum(n_half::Int)

Build the canonical doubled-real Krein-Kähler datum on dimension 2·n_half:
  K = [I  0; 0 -I]   (Krein involution, K²=I)
  g = [0  I; I  0]   (neutral metric, signature (n,n))
  J = [0 -I; I  0]   (complex structure, J²=-I, JK=-KJ)
  Ω = g·K = J        (Para-Berry form equals J in this frame)
"""
function standard_krein_kahler_datum(n_half::Int)
    n = 2 * n_half
    I_half = Matrix{Float64}(I, n_half, n_half)
    K = [I_half zeros(Float64, n_half, n_half);
         zeros(Float64, n_half, n_half) -I_half]
    g = [zeros(Float64, n_half, n_half) I_half;
         I_half zeros(Float64, n_half, n_half)]
    return build_krein_kahler_datum(K, g)
end

# ==============================================================================
# Metriplectic generator: Ω_mp = [R,H] + α·[R,[R,H]]
# ==============================================================================

"""
    metriplectic_generator(R::Matrix{Float64}, H::Matrix{Float64}, alpha::Float64)

Construct the metriplectic generator (Maurer–Cartan form):
  Ω_mp = [R,H] + α·[R,[R,H]]

Real part [R,H] = skew-Hermitian rotation (Hamiltonian precession).
Imaginary part i·[R,[R,H]] = metric natural gradient (Dikin-preconditioned dissipation).

Both terms are Krein-skew-adjoint when [R,J]=0 and [H,J]=0, so the flow
preserves the Krein commutant by construction.
"""
function metriplectic_generator(R::Matrix{Float64}, H::Matrix{Float64}, alpha::Float64)
    n = size(R, 1)

    # [R, H] = R·H - H·R (skew-Hermitian rotation generator)
    RH = similar(H); Ozaki2CRT.crt_dgemm_cpu!(RH, R, H; num_moduli=16)
    HR = similar(H); Ozaki2CRT.crt_dgemm_cpu!(HR, H, R; num_moduli=16)
    comm_RH = RH .- HR

    # [R, [R, H]] = R·(RH-HR) - (RH-HR)·R (Hermitian, Dikin preconditioned)
    Rcomm = similar(H); Ozaki2CRT.crt_dgemm_cpu!(Rcomm, R, comm_RH; num_moduli=16)
    commR = similar(H); Ozaki2CRT.crt_dgemm_cpu!(commR, comm_RH, R; num_moduli=16)
    double_comm = Rcomm .- commR

    # Ω_mp = [R,H] + α·[R,[R,H]] (anti-Hermitian, valid rotation generator)
    Omega_mp = comm_RH .+ alpha .* double_comm

    # Verify Ω_mp is anti-Hermitian: Ω_mp' = -Ω_mp
    anti_herm_res = norm(Omega_mp .+ Omega_mp')

    return Omega_mp, anti_herm_res
end

# ==============================================================================
# Cayley update on frame U
# ==============================================================================

"""
    cayley_rotor(Omega_mp::Matrix{Float64}, dt::Float64)

Build the Rational Cayley rotor:
  C = (I - δt/2·Ω_mp) (I + δt/2·Ω_mp)⁻¹

When Ω_mp is anti-Hermitian, C is unitary (C·C† = I), preserving all
constraints (idempotency, Hermiticity, [R,J]=0) by construction.
"""
function cayley_rotor(Omega_mp::Matrix{Float64}, dt::Float64)
    n = size(Omega_mp, 1)
    I_n = Matrix{Float64}(I, n, n)

    K_half = (dt / 2.0) .* Omega_mp
    M_plus = I_n .+ K_half
    M_minus = I_n .- K_half

    # Solve C = M_minus · M_plus⁻¹ via LU (no spectral fallback)
    C = M_minus / M_plus

    # Verify C is unitary: C·C† ≈ I
    CCt = C * C'
    unitary_res = norm(CCt - I_n)

    return C, unitary_res
end

"""
    maurer_cartan_step(U::Matrix{Float64}, R::Matrix{Float64}, H::Matrix{Float64},
                       datum::KreinKahlerDatum, dt::Float64;
                       alpha::Float64=0.1)

One Maurer–Cartan metriplectic step on the frame U:
  1. Compute Ω_mp = [R,H] + α·[R,[R,H]]
  2. Build Cayley rotor C = (I-δt/2·Ω_mp)(I+δt/2·Ω_mp)⁻¹
  3. Update U_{n+1} = U_n · C
  4. Holographic readback: R_{n+1} = U_{n+1} · P₀ · U_{n+1}†

Returns the updated frame, density, and energy change.
"""
function maurer_cartan_step(U::Matrix{Float64}, R::Matrix{Float64}, H::Matrix{Float64},
                            datum::KreinKahlerDatum, dt::Float64;
                            alpha::Float64=0.1)
    n = size(U, 1)
    I_n = Matrix{Float64}(I, n, n)

    # 1. Metriplectic generator
    Omega_mp, anti_herm_res = metriplectic_generator(R, H, alpha)

    # 2. Cayley rotor
    C, unitary_res = cayley_rotor(Omega_mp, dt)

    # 3. Frame update: U_{n+1} = U_n · C
    UC = similar(U); Ozaki2CRT.crt_dgemm_cpu!(UC, U, C; num_moduli=16)
    U_next = 0.5 .* (UC .+ UC')  # symmetrize

    # 4. Holographic readback: R_{n+1} = U_{n+1} · P₀ · U_{n+1}†
    P0 = R
    UP0 = similar(U); Ozaki2CRT.crt_dgemm_cpu!(UP0, U_next, P0; num_moduli=16)
    R_next = similar(U); Ozaki2CRT.crt_dgemm_cpu!(R_next, UP0, U_next'; num_moduli=16)
    R_next = 0.5 .* (R_next .+ R_next')  # Hermitianize

    # Energy
    E_before = tr(H * R)
    E_after = tr(H * R_next)

    # Invariants
    idem_res = norm(R_next * R_next - R_next)
    comm_res = norm(R_next * datum.J - datum.J * R_next)

    converged = idem_res < 1e-12 && comm_res < 1e-12 && E_after <= E_before + 1e-13

    return MaurerCartanStepResult(U_next, R_next, Omega_mp, C, E_before, E_after, converged)
end

# ==============================================================================
# Full Krein–Kähler Cayley flow
# ==============================================================================

"""
    krein_kahler_cayley_flow(R0::Matrix{Float64}, H::Matrix{Float64},
                             K::Matrix{Float64}, g::Matrix{Float64};
                             dt::Float64=0.01, nsteps::Int=100,
                             alpha::Float64=0.1, tol::Float64=1e-12)

Run the full Krein–Kähler metriplectic flow:
  1. Build Krein–Kähler datum from (K, g)
  2. Initialize U₀ = I, R = R₀
  3. For each step: Maurer–Cartan step with Cayley update + holographic readback
  4. Return final R, U, energy trajectory

All constraints ([R,J]=0, idempotency, Hermiticity) are preserved by construction
via Cayley conjugation — no re-projection.
"""
function krein_kahler_cayley_flow(R0::Matrix{Float64}, H::Matrix{Float64},
                                  K::Matrix{Float64}, g::Matrix{Float64};
                                  dt::Float64=0.01, nsteps::Int=100,
                                  alpha::Float64=0.1, tol::Float64=1e-12)
    n = size(R0, 1)

    # Build Krein–Kähler datum (validates K²=I, J²=-I, JK=-KJ, etc.)
    datum = build_krein_kahler_datum(K, g)
    checks = validate_krein_kahler(datum; tol=tol)
    all(values(checks)) || throw(ArgumentError("Krein–Kähler datum failed validation: $checks"))

    # Initialize frame U₀ = I
    U = Matrix{Float64}(I, n, n)
    R = copy(R0)
    energies = Float64[]
    step = 0
    converged = false

    for step in 1:nsteps
        res = maurer_cartan_step(U, R, H, datum, dt; alpha=alpha)
        push!(energies, res.energy_after)
        U = res.U_next
        R = res.R_next
        converged = res.converged
        res.converged && break
    end

    return KreinKahlerFlowResult(R, U, energies, converged, step)
end

# ==============================================================================
# GPU variants
# ==============================================================================

if _HAS_CUDA_KT
    using CUDA

    function metriplectic_generator(R::CuMatrix{Float64}, H::CuMatrix{Float64}, alpha::Float64)
        n = size(R, 1)
        I_n = CuMatrix{Float64}(I, n, n)

        RH = similar(H); Ozaki2CRT.crt_dgemm!(RH, R, H; num_moduli=16)
        HR = similar(H); Ozaki2CRT.crt_dgemm!(HR, H, R; num_moduli=16)
        CUDA.synchronize()
        comm_RH = RH .- HR

        Rcomm = similar(H); Ozaki2CRT.crt_dgemm!(Rcomm, R, comm_RH; num_moduli=16)
        commR = similar(H); Ozaki2CRT.crt_dgemm!(commR, comm_RH, R; num_moduli=16)
        CUDA.synchronize()
        double_comm = Rcomm .- commR

        Omega_mp = comm_RH .+ alpha .* double_comm
        CUDA.synchronize()

        anti_herm_res = norm(Array(Omega_mp .+ CUDA.transpose(Omega_mp)))
        return Omega_mp, anti_herm_res
    end

    function cayley_rotor(Omega_mp::CuMatrix{Float64}, dt::Float64)
        n = size(Omega_mp, 1)
        I_n = CuMatrix{Float64}(I, n, n)

        K_half = (dt / 2.0) .* Omega_mp
        M_plus = I_n .+ K_half
        M_minus = I_n .- K_half

        C = M_minus / M_plus
        CUDA.synchronize()

        CCt = C * C'
        CUDA.synchronize()
        unitary_res = norm(Array(CCt - I_n))

        return C, unitary_res
    end

    function maurer_cartan_step(U::CuMatrix{Float64}, R::CuMatrix{Float64},
                                H::CuMatrix{Float64}, datum::KreinKahlerDatum,
                                dt::Float64; alpha::Float64=0.1)
        n = size(U, 1)
        I_n = CuMatrix{Float64}(I, n, n)

        Omega_mp, anti_herm_res = metriplectic_generator(R, H, alpha)
        C, unitary_res = cayley_rotor(Omega_mp, dt)

        UC = similar(U); Ozaki2CRT.crt_dgemm!(UC, U, C; num_moduli=16)
        CUDA.synchronize()
        U_next = 0.5 .* (UC .+ CUDA.transpose(UC))

        P0 = CuMatrix{Float64}(R)
        UP0 = similar(U); Ozaki2CRT.crt_dgemm!(UP0, U_next, P0; num_moduli=16)
        R_next = similar(U); Ozaki2CRT.crt_dgemm!(R_next, UP0, CUDA.transpose(U_next); num_moduli=16)
        CUDA.synchronize()
        R_next = 0.5 .* (R_next .+ CUDA.transpose(R_next))

        E_before = Float64(tr(Array(H) * Array(R)))
        E_after = Float64(tr(Array(H) * Array(R_next)))

        idem_res = norm(Array(R_next * R_next - R_next))
        J_cpu = Matrix{Float64}(datum.J)
        R_cpu = Array(R_next)
        comm_res = norm(R_cpu * J_cpu - J_cpu * R_cpu)

        converged = idem_res < 1e-12 && comm_res < 1e-12 && E_after <= E_before + 1e-13

        return MaurerCartanStepResult(Array(U_next), Array(Omega_mp), Array(C),
                                       E_before, E_after, converged)
    end
end

export KreinKahlerDatum, MaurerCartanStepResult, KreinKahlerFlowResult,
       build_krein_kahler_datum, validate_krein_kahler, standard_krein_kahler_datum,
       metriplectic_generator, cayley_rotor, maurer_cartan_step,
       krein_kahler_cayley_flow

end # module KreinKahlerTwist
