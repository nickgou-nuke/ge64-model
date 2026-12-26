# SPDX-License-Identifier: Apache-2.0
"""
    ClosedLoopMetriplectic

Clean-room pure-Julia implementation of the 4-step Closed-Loop Metriplectic
Evolution Engine matching `InfoGeometry.OperatorAlgebra.ClosedLoopMetriplecticEngine`:
1. Maurer–Cartan 1-form `A_μ = R * dR_μ` & QGT split `Q_μν = Tr(A_μ A_ν) = g_μν + i ω_μν`.
2. Metric-to-rotor conversion `Ω_rot = [R, Δ_metric]` (Krein parity flip).
3. Dirac-sea `K`-commutant projection `Ω_safe = 0.5 * (Ω_rot + K * Ω_rot * K)`.
4. Dikin-damped rational Cayley step `τ = τ₀ / (1 + λ_dual)`, `R_{k+1} = C(τ Ω_safe) R_k C(τ Ω_safe)#`.
"""
module ClosedLoopMetriplectic

using LinearAlgebra

export krein_adjoint,
       maurer_cartan_qgt,
       omega_rot,
       omega_safe,
       dikin_step_scale,
       cayley_rotor,
       closed_loop_cayley_step,
       run_closed_loop_metriplectic,
       evolve_twin_celestial_stars,
       cpt_conjugate_op,
       cpt_residual,
       cpt_hamiltonian_check,
       antipodal_star_duality_residual,
       time_reversal_spin_op,
       evolve_cpt_reduced_sheet

@inline krein_adjoint(K::AbstractMatrix, X::AbstractMatrix) = K * X' * K

"""
    maurer_cartan_qgt(R, dR_list) -> (A_forms, Q, g_metric, omega_berry)

Computes the Maurer–Cartan 1-forms `A_μ = R * dR_μ` and the Quantum Geometric
Tensor `Q_μν = Tr(A_μ' * A_ν) = g_μν + i ω_μν` (symmetric Riemannian metric `g`
and antisymmetric Berry curvature `ω`).
"""
function maurer_cartan_qgt(R::AbstractMatrix{<:Number}, dR_list::AbstractVector{<:AbstractMatrix})
    m = length(dR_list)
    A_forms = [ComplexF64.(R * dR) for dR in dR_list]
    Q = zeros(ComplexF64, m, m)
    for mu in 1:m, nu in 1:m
        Q[mu, nu] = tr(A_forms[mu]' * A_forms[nu])
    end
    g_metric = 0.5 .* (real.(Q) .+ transpose(real.(Q)))
    omega_berry = 0.5 .* (imag.(Q) .- transpose(imag.(Q)))
    return (A_forms=A_forms, Q=Q, g_metric=g_metric, omega_berry=omega_berry)
end

"""
    omega_rot(R, Delta_metric)

Step 2: Metric-to-rotor conversion `Ω_rot = [R, Δ_metric] = R * Δ_metric - Δ_metric * R`.
Flips Krein-self-adjoint `Δ# = +Δ` to Krein-skew `Ω_rot# = -Ω_rot`.
"""
@inline omega_rot(R::AbstractMatrix, Delta_metric::AbstractMatrix) =
    R * Delta_metric - Delta_metric * R

"""
    omega_safe(K, Omega_rot)

Step 3: Projects `Ω_rot` into the `K`-commutant `Ω_safe = 0.5 * (Ω_rot + K * Ω_rot * K)`,
guaranteeing `[Ω_safe, K] = 0` (zero Dirac-sea leakage).
"""
@inline omega_safe(K::AbstractMatrix, Omega_rot::AbstractMatrix) =
    0.5 .* (Omega_rot .+ K * Omega_rot * K)

"""
    dikin_step_scale(tau0, lam_dual) -> Float64

Step 4a: Adaptive Dikin damping `τ = τ₀ / (1 + λ_dual)` (`0 < τ ≤ τ₀`).
"""
@inline dikin_step_scale(tau0::Real, lam_dual::Real) = Float64(tau0) / (1.0 + max(0.0, Float64(lam_dual)))

"""
    cayley_rotor(G)

Rational Cayley transform `C(G) = (I - G) * (I + G)⁻¹`.
"""
function cayley_rotor(G::AbstractMatrix{<:Number})
    n = size(G, 1)
    I_n = Matrix{ComplexF64}(I, n, n)
    return (I_n .- G) * inv(I_n .+ G)
end

"""
    closed_loop_cayley_step(R, Delta_metric, K; tau0=0.4)

Executes one complete 4-step Krein–Cayley–Dikin metriplectic step:
- `Ω_rot = [R, Δ_metric]`
- `Ω_safe = 0.5 * (Ω_rot + K * Ω_rot * K)`
- `λ_dual = opnorm(Ω_safe)` (dual Dikin bound)
- `τ = τ₀ / (1 + λ_dual)`
- `C = cayley_rotor(τ * Ω_safe)`
- `R_next = C * R * krein_adjoint(K, C)`
"""
function closed_loop_cayley_step(
    R::AbstractMatrix{<:Number},
    Delta_metric::AbstractMatrix{<:Number},
    K::AbstractMatrix{<:Number};
    K_sea::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
    tau0::Real=0.4,
)
    Or = omega_rot(R, Delta_metric)
    # Only project out K_sea-odd terms when a separate Dirac-sea involution K_sea is given;
    # never project out the valence particle-hole pairing/mass coupling P_+ M P_-!
    Os = K_sea === nothing ? Or : omega_safe(K_sea, Or)
    lam_dual = opnorm(Matrix{ComplexF64}(Os), 2)
    tau = dikin_step_scale(tau0, lam_dual)
    G = (0.5 * tau) .* Os
    C = cayley_rotor(G)
    R_next = C * R * krein_adjoint(K, C)
    R_next = 0.5 .* (R_next .+ krein_adjoint(K, R_next))
    return (
        R_next = R_next,
        Omega_rot = Or,
        Omega_safe = Os,
        lam_dual = lam_dual,
        tau = tau,
        C = C,
    )
end

"""
    run_closed_loop_metriplectic(R0, H_target, K; K_sea=nothing, tau0=0.4, max_iter=80, tol=1e-10)

Minimizes `E(R) = real(tr(H_target * R))` over the Krein-self-adjoint idempotent
manifold `R^2 = R` using the 4-step Dikin-damped Krein–Cayley loop.
If `K_sea` is provided, enforces `[R, K_sea] = 0` (Dirac-sea protection) while
preserving all off-diagonal valence `P_+ M P_-` mass/pairing couplings.
"""
function run_closed_loop_metriplectic(
    R0::AbstractMatrix{<:Number},
    H_target::AbstractMatrix{<:Number},
    K::AbstractMatrix{<:Number};
    K_sea::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
    tau0::Real=0.4,
    max_iter::Int=80,
    tol::Real=1e-10,
)
    R = Matrix{ComplexF64}(R0)
    H_k = 0.5 .* (Matrix{ComplexF64}(H_target) .+ krein_adjoint(K, Matrix{ComplexF64}(H_target)))
    energies = Float64[real(tr(H_k * R))]
    converged = false
    iters = 0
    max_idem_err = 0.0
    max_sea_err = 0.0

    tau_eff = min(Float64(tau0), 0.5 / max(1.0, opnorm(H_k, 2)))

    for it in 1:max_iter
        iters = it
        # Steepest Krein-metric descent direction Δ_metric = -∇E = -H_k
        step = closed_loop_cayley_step(R, -H_k, K; K_sea=K_sea, tau0=tau_eff)
        R = step.R_next
        E_cur = real(tr(H_k * R))
        push!(energies, E_cur)
        max_idem_err = max(max_idem_err, norm(R * R - R))
        if K_sea !== nothing
            max_sea_err = max(max_sea_err, norm(R * K_sea - K_sea * R))
        end
        if norm(step.Omega_safe) < tol
            converged = true
            break
        end
    end

    return (
        R = R,
        energies = energies,
        converged = converged,
        iters = iters,
        max_idem_err = max_idem_err,
        max_sea_err = max_sea_err,
    )
end

"""
    evolve_twin_celestial_stars(I_spin, psi_plus0, psi_minus0, H_twin, majorana_stars_fn;
                                tau0=0.3, n_steps=20, dt_unitary=0.15)

Symmetry-preserving metriplectic + Zitterbewegung evolution on the twin-sheeted
celestial spheres `ℂℙ¹₊ ⊔ ℂℙ¹₋`:
- Evolves the coupled forward/backward spin-`I` wavepacket `Ψ = (ψ₊, ψ₋)` and
  projector `R = Ψ Ψ†` (`R² = R`) under `C_diss(τ Ω_rot)` (`Ω_rot = [R, -H]`,
  preserving off-diagonal `P₊ M P₋` mass/pairing) composed with the unitary
  Zitterbewegung rotor `C_unit(i dt H_twin)`.
- Projects each step onto `P₊` (forward sheet) and `P₋` (backward sheet) and
  extracts the `2I` Majorana stars on `ℂℙ¹₊` and `ℂℙ¹₋` via `majorana_stars_fn`.
"""
function evolve_twin_celestial_stars(
    I_spin::Real,
    psi_plus0::AbstractVector{<:Number},
    psi_minus0::AbstractVector{<:Number},
    H_twin::AbstractMatrix{<:Number},
    majorana_stars_fn::Function;
    K_sea::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
    tau0::Real=0.3,
    n_steps::Int=20,
    dt_unitary::Real=0.15,
)
    d = Int(round(2 * Float64(I_spin))) + 1
    length(psi_plus0) == d && length(psi_minus0) == d ||
        throw(DimensionMismatch("Expected vectors of length 2I+1=$d"))
    N = 2 * d
    size(H_twin) == (N, N) || throw(DimensionMismatch("H_twin must be $(N)×$(N)"))

    H = 0.5 .* (Matrix{ComplexF64}(H_twin) .+ Matrix{ComplexF64}(H_twin)')
    Psi = vcat(ComplexF64.(psi_plus0), ComplexF64.(psi_minus0))
    Psi ./= norm(Psi)
    R = Psi * Psi'
    K_euclid = Matrix{ComplexF64}(I, N, N)
    tau_eff = min(Float64(tau0), 0.5 / max(1.0, opnorm(H, 2)))

    stars_plus = Vector{Any}(undef, n_steps + 1)
    stars_minus = Vector{Any}(undef, n_steps + 1)
    sheet_pops = Vector{Tuple{Float64,Float64}}(undef, n_steps + 1)
    zitter_mixing = Vector{Float64}(undef, n_steps + 1)
    energies = Vector{Float64}(undef, n_steps + 1)
    max_idem_err = norm(R * R - R)

    function _record!(idx::Int)
        vp = Psi[1:d]
        vm = Psi[(d + 1):N]
        np = real(dot(vp, vp))
        nm = real(dot(vm, vm))
        sheet_pops[idx] = (np, nm)
        zitter_mixing[idx] = norm(R[1:d, (d + 1):N])
        energies[idx] = real(tr(H * R))
        stars_plus[idx] = np > 1e-12 ? majorana_stars_fn(I_spin, vp) : nothing
        stars_minus[idx] = nm > 1e-12 ? majorana_stars_fn(I_spin, vm) : nothing
    end

    _record!(1)
    C_unit = dt_unitary != 0.0 ? cayley_rotor((0.5im * dt_unitary) .* H) : Matrix{ComplexF64}(I, N, N)

    for step_idx in 1:n_steps
        step = closed_loop_cayley_step(R, -H, K_euclid; K_sea=K_sea, tau0=tau_eff)
        C_tot = C_unit * step.C
        Psi = C_tot * Psi
        Psi ./= norm(Psi)
        R = Psi * Psi'
        max_idem_err = max(max_idem_err, norm(R * R - R))
        _record!(step_idx + 1)
    end

    return (
        Psi = Psi,
        R = R,
        stars_plus = stars_plus,
        stars_minus = stars_minus,
        sheet_pops = sheet_pops,
        zitter_mixing = zitter_mixing,
        energies = energies,
        max_idem_err = max_idem_err,
    )
end

"""
    cpt_conjugate_op(X, K_sheet, T_unitary)

Apply the anti-unitary CPT involution `Θ_CPT(X) = K_sheet * T * conj(X) * T' * K_sheet`
on a twin-sheeted operator `X` where `K_sheet = diag(I_d, -I_d)` and
`T_unitary` is the block-diagonal Kramers/time-reversal unitary `diag(T, T)` (or `2d × 2d`).
"""
function cpt_conjugate_op(
    X::AbstractMatrix,
    K_sheet::AbstractMatrix,
    T_unitary::AbstractMatrix,
)
    return K_sheet * T_unitary * conj(X) * T_unitary' * K_sheet
end

"""
    cpt_residual(X, K_sheet, T_unitary) -> Float64

Frobenius norm `||X - Θ_CPT(X)||_F`. Zero to machine precision for CPT-invariant
projectors `R(τ)` and Hamiltonians.
"""
function cpt_residual(
    X::AbstractMatrix,
    K_sheet::AbstractMatrix,
    T_unitary::AbstractMatrix,
)
    return norm(X - cpt_conjugate_op(X, K_sheet, T_unitary))
end

"""
    cpt_hamiltonian_check(H_twin, T_unitary)

Check the BdG/twin-sheet CPT structure for `H_twin = [H_+ M; M' H_-]`:
`H_- = -T * conj(H_+) * T'` and `M_T_err = norm(transpose(M) + M)` (exact antisymmetry
in the time-reversal paired basis when `T = I`, or `norm(transpose(M) + T * M * T')` in general).
"""
function cpt_hamiltonian_check(H_twin::AbstractMatrix, T_unitary::AbstractMatrix)
    N = size(H_twin, 1)
    @assert iseven(N) && size(H_twin, 2) == N
    d = div(N, 2)
    @assert size(T_unitary) == (d, d)
    Hp = H_twin[1:d, 1:d]
    Hm = H_twin[(d + 1):N, (d + 1):N]
    M = H_twin[1:d, (d + 1):N]
    h_sheet_err = norm(Hm + T_unitary * conj(Hp) * T_unitary')
    m_antisym_err = norm(transpose(M) + T_unitary * M * T_unitary')
    return (
        h_sheet_err = h_sheet_err,
        m_antisym_err = m_antisym_err,
        total_err = max(h_sheet_err, m_antisym_err),
    )
end

"""
    antipodal_star_duality_residual(stars_plus, stars_minus) -> Float64

Measures how far the backward-sphere Majorana stars `{z_m^-}` on `ℂℙ_-^1`
deviate from the exact antipodal conjugates `{-1 / conj(z_m^+)}` of `{z_m^+}`
on `ℂℙ_+^1` (computed on `S^2` Bloch vectors `n_m^- ↔ -n_m^+` to avoid `0 ↔ ∞` poles).
Returns `0.0` for `T`-invariant states and a positive geometric order parameter
when time-reversal symmetry is broken.
"""
function antipodal_star_duality_residual(stars_plus, stars_minus)::Float64
    (stars_plus === nothing || stars_minus === nothing) && return NaN
    v_plus = stars_plus.stars_S2
    v_minus = stars_minus.stars_S2
    length(v_plus) == length(v_minus) || return Inf
    isempty(v_plus) && return 0.0
    max_err = 0.0
    for vp in v_plus
        anti_vp = (-vp[1], -vp[2], -vp[3])
        d_min = minimum(
            sqrt((vm[1] - anti_vp[1])^2 + (vm[2] - anti_vp[2])^2 + (vm[3] - anti_vp[3])^2)
            for vm in v_minus
        )
        max_err = max(max_err, d_min)
    end
    for vm in v_minus
        anti_vm = (-vm[1], -vm[2], -vm[3])
        d_min = minimum(
            sqrt((vp[1] - anti_vm[1])^2 + (vp[2] - anti_vm[2])^2 + (vp[3] - anti_vm[3])^2)
            for vp in v_plus
        )
        max_err = max(max_err, d_min)
    end
    return max_err
end

"""
    time_reversal_spin_op(I_spin::Real) -> Matrix{ComplexF64}

Constructs the `(2I+1)×(2I+1)` Kramers time-reversal matrix `T` in the `m = -I : +I`
basis: `T |I, m⟩ = (-1)^{I - m} |I, -m⟩`, satisfying `T * conj(T) = (-1)^{2I} I`.
"""
function time_reversal_spin_op(I_spin::Real)::Matrix{ComplexF64}
    twoI = Int(round(2 * Float64(I_spin)))
    d = twoI + 1
    T = zeros(ComplexF64, d, d)
    for k in 0:twoI
        sgn = isodd(twoI - k) ? -1.0 : 1.0
        T[twoI - k + 1, k + 1] = ComplexF64(sgn, 0.0)
    end
    return T
end

"""
    evolve_cpt_reduced_sheet(I_spin, psi_plus0, H_plus, T_op, majorana_stars_fn;
                             tau0=0.3, n_steps=20, dt_unitary=0.15)

2× block-size reduction in CPT-symmetric equilibrium sectors: evolves only the
`(2I+1)×(2I+1)` forward sheet `ψ₊(τ)` under `H₊`, and algebraically reconstructs
the backward sheet `ψ₋(τ) = T_op * conj(ψ₊(τ))` and its antipodal Majorana stars
on `ℂℙ¹₋` without extra `2d×2d` matrix multiplications.
"""
function evolve_cpt_reduced_sheet(
    I_spin::Real,
    psi_plus0::AbstractVector{<:Number},
    H_plus::AbstractMatrix{<:Number},
    T_op::AbstractMatrix{<:Number},
    majorana_stars_fn::Function;
    tau0::Real=0.3,
    n_steps::Int=20,
    dt_unitary::Real=0.15,
)
    d = Int(round(2 * Float64(I_spin))) + 1
    length(psi_plus0) == d || throw(DimensionMismatch("Expected vector of length $d"))
    Hp = 0.5 .* (Matrix{ComplexF64}(H_plus) .+ Matrix{ComplexF64}(H_plus)')
    psi_p = ComplexF64.(psi_plus0); psi_p ./= norm(psi_p)
    R_p = psi_p * psi_p'
    I_d = Matrix{ComplexF64}(I, d, d)
    tau_eff = min(Float64(tau0), 0.5 / max(1.0, opnorm(Hp, 2)))
    C_unit = dt_unitary != 0.0 ? cayley_rotor((0.5im * dt_unitary) .* Hp) : I_d

    stars_plus = Vector{Any}(undef, n_steps + 1)
    stars_minus = Vector{Any}(undef, n_steps + 1)
    duality_res = Vector{Float64}(undef, n_steps + 1)
    max_idem_err = norm(R_p * R_p - R_p)

    for k in 0:n_steps
        if k > 0
            step = closed_loop_cayley_step(R_p, -Hp, I_d; K_sea=nothing, tau0=tau_eff)
            psi_p = C_unit * step.C * psi_p
            psi_p ./= norm(psi_p)
            R_p = psi_p * psi_p'
            max_idem_err = max(max_idem_err, norm(R_p * R_p - R_p))
        end
        psi_m = T_op * conj.(psi_p)
        sp = majorana_stars_fn(I_spin, psi_p)
        sm = majorana_stars_fn(I_spin, psi_m)
        stars_plus[k + 1] = sp
        stars_minus[k + 1] = sm
        duality_res[k + 1] = antipodal_star_duality_residual(sp, sm)
    end

    return (
        psi_plus = psi_p,
        psi_minus = T_op * conj.(psi_p),
        R_plus = R_p,
        stars_plus = stars_plus,
        stars_minus = stars_minus,
        duality_res = duality_res,
        max_idem_err = max_idem_err,
    )
end

end # module ClosedLoopMetriplectic
