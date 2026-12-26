# SPDX-License-Identifier: Apache-2.0
if !isdefined(Main, :MajoranaQGTDiagnostics)
    include(joinpath(@__DIR__, "..", "..", "MajoranaQGTDiagnostics.jl"))
end

module TwinSheetCelestialEvolution

using LinearAlgebra
import ..MajoranaQGTDiagnostics: majorana_stars

if !isdefined(@__MODULE__, :DrazinCoreNilpotentSchur)
    include(joinpath(@__DIR__, "..", "Algebra", "DrazinCoreNilpotentSchur.jl"))
end
import .DrazinCoreNilpotentSchur

if !isdefined(@__MODULE__, :ClosedLoopMetriplecticEngine)
    include(joinpath(@__DIR__, "ClosedLoopMetriplecticEngine.jl"))
end
using .ClosedLoopMetriplecticEngine: generator_damping_scale, ozaki2_complex_mul, cayley_rotor_complex_ozaki2

export twin_sheet_projectors, twin_sheet_hamiltonian, extract_twin_sheet_stars,
       twin_sheet_cayley_step, evolve_twin_sheet_celestial,
       nonequilibrium_metriplectic_step, evolve_nonequilibrium_excited_twin_sheets,
       newton_schulz_drazin, drazin_schur_newton_schulz

"""
    twin_sheet_projectors(d::Int)

Build complementary Peirce projectors `(P_plus, P_minus, K_sheet)` on `ℂ^d ⊕ ℂ^d`:
`P_plus + P_minus = I`, `P_plus * P_minus = 0`, `K_sheet = P_plus - P_minus` (`K_sheet^2 = I`).
"""
function twin_sheet_projectors(d::Int)
    N = 2 * d
    P_plus = zeros(ComplexF64, N, N)
    P_minus = zeros(ComplexF64, N, N)
    for i in 1:d
        P_plus[i, i] = 1.0 + 0.0im
        P_minus[d + i, d + i] = 1.0 + 0.0im
    end
    K_sheet = P_plus - P_minus
    return (P_plus=P_plus, P_minus=P_minus, K_sheet=K_sheet)
end

"""
    twin_sheet_hamiltonian(H_plus, H_minus, M_coupling)

Construct the two-sheeted Hamiltonian `H = [H_plus M_coupling'; M_coupling H_minus]`.
When `M_coupling == 0`, the forward (`P_+`) and backward (`P_-`) sheets are uncoupled;
when `M_coupling != 0`, off-diagonal mass/pairing induces Zitterbewegung sheet mixing.
"""
function twin_sheet_hamiltonian(
    H_plus::AbstractMatrix,
    H_minus::AbstractMatrix,
    M_coupling::AbstractMatrix,
)
    d = size(H_plus, 1)
    @assert size(H_plus) == (d, d)
    @assert size(H_minus) == (d, d)
    @assert size(M_coupling) == (d, d)
    isapprox(H_plus, H_plus'; atol=1e-12, rtol=1e-12) ||
        throw(ArgumentError("H_plus must be Hermitian"))
    isapprox(H_minus, H_minus'; atol=1e-12, rtol=1e-12) ||
        throw(ArgumentError("H_minus must be Hermitian"))
    H = zeros(ComplexF64, 2 * d, 2 * d)
    H[1:d, 1:d] .= ComplexF64.(H_plus)
    H[(d + 1):(2 * d), (d + 1):(2 * d)] .= ComplexF64.(H_minus)
    H[1:d, (d + 1):(2 * d)] .= ComplexF64.(M_coupling')
    H[(d + 1):(2 * d), 1:d] .= ComplexF64.(M_coupling)
    return H
end

"""
    extract_twin_sheet_stars(J::Real, psi::AbstractVector{<:Number}; tol=1e-12)

Project a two-sheeted spinor `psi ∈ ℂ^{2J+1} ⊕ ℂ^{2J+1}` onto the forward (`CP^1_+`)
and backward (`CP^1_-`) celestial spheres and extract Majorana stars via
`MajoranaQGTDiagnostics.majorana_stars`.
"""
function extract_twin_sheet_stars(J::Real, psi::AbstractVector{<:Number}; tol::Float64=1e-12)
    twoJ = Int(round(2 * Float64(J)))
    d = twoJ + 1
    @assert length(psi) == 2 * d "Expected length $(2 * d), got $(length(psi))"
    psi_c = ComplexF64.(psi) ./ norm(psi)
    psi_plus = psi_c[1:d]
    psi_minus = psi_c[(d + 1):(2 * d)]
    w_plus = real(dot(psi_plus, psi_plus))
    w_minus = real(dot(psi_minus, psi_minus))
    stars_plus = w_plus > tol ? majorana_stars(J, psi_plus; tol=tol) : nothing
    stars_minus = w_minus > tol ? majorana_stars(J, psi_minus; tol=tol) : nothing
    return (
        stars_plus=stars_plus,
        stars_minus=stars_minus,
        w_plus=w_plus,
        w_minus=w_minus,
        psi_plus=psi_plus,
        psi_minus=psi_minus,
    )
end

"""
    twin_sheet_cayley_step(R, delta_metric; K_sea=nothing, tau0=0.15)

Symmetry-preserving Dikin-damped Cayley step on the twin-sheeted projector `R`:
- Computes `Omega_rot = R * delta_metric - delta_metric * R` (skew-Hermitian).
- If `K_sea !== nothing` (an internal sea-parity involution distinct from `K_sheet`),
  projects `Omega` onto `[Omega, K_sea] = 0` while preserving `P_+ <-> P_-`
  Zitterbewegung coupling.
- Scales step size by the dual Dikin norm `tau = tau0 / (1 + lambda_dual)`.
- Applies unitary Cayley rotor `C = (I - tau * Omega) / (I + tau * Omega)`.
"""
function twin_sheet_cayley_step(
    R::AbstractMatrix,
    delta_metric::AbstractMatrix;
    K_sea::Union{Nothing,AbstractMatrix}=nothing,
    K_sheet::Union{Nothing,AbstractMatrix}=nothing,
    tau0::Float64=0.15,
    symmetry_tol::Float64=1e-10,
)
    n = size(R, 1)
    size(R) == (n, n) && size(delta_metric) == (n, n) ||
        throw(DimensionMismatch("R and delta_metric must be square matrices of equal size"))
    Rc, Dc = ComplexF64.(R), ComplexF64.(delta_metric)
    isapprox(Rc, Rc'; atol=symmetry_tol, rtol=symmetry_tol) ||
        throw(ArgumentError("R must be Hermitian"))
    isapprox(Dc, Dc'; atol=symmetry_tol, rtol=symmetry_tol) ||
        throw(ArgumentError("delta_metric must be Hermitian"))
    if K_sea !== nothing
        Ks = ComplexF64.(K_sea)
        size(Ks) == (n, n) || throw(DimensionMismatch("K_sea has incompatible size"))
        I_n = Matrix{ComplexF64}(I, n, n)
        isapprox(Ks, Ks'; atol=symmetry_tol, rtol=symmetry_tol) ||
            throw(ArgumentError("K_sea must be Hermitian"))
        isapprox(Ks * Ks, I_n; atol=symmetry_tol, rtol=symmetry_tol) ||
            throw(ArgumentError("K_sea must be an involution"))
        isapprox(Ks * Rc, Rc * Ks; atol=symmetry_tol, rtol=symmetry_tol) ||
            throw(ArgumentError("R must commute with K_sea"))
        isapprox(Ks * Dc, Dc * Ks; atol=symmetry_tol, rtol=symmetry_tol) ||
            throw(ArgumentError("generator data must commute with K_sea"))
        if K_sheet !== nothing
            Ksh = ComplexF64.(K_sheet)
            size(Ksh) == (n, n) || throw(DimensionMismatch("K_sheet has incompatible size"))
            isapprox(Ks * Ksh, Ksh * Ks; atol=symmetry_tol, rtol=symmetry_tol) ||
                throw(ArgumentError("K_sea must commute with K_sheet to retain sheet transitions"))
        end
    end
    # [R, delta_metric] is already skew-Hermitian. Do not project against K_sheet.
    omega = Rc * Dc - Dc * Rc
    isapprox(omega', -omega; atol=10symmetry_tol, rtol=10symmetry_tol) ||
        throw(ErrorException("commutator generator lost skew-Hermiticity"))
    tau = generator_damping_scale(omega; tau0=tau0)
    C = cayley_rotor_complex_ozaki2((tau / 2) .* omega; use_ozaki2=true)
    R_next = ozaki2_complex_mul(ozaki2_complex_mul(C, Rc; use_ozaki2=true), C'; use_ozaki2=true)
    return (R_next=R_next, C=C, omega=omega, tau=tau,
            generator_norm=norm(omega),
            cayley_unitarity_residual=norm(C' * C - Matrix{ComplexF64}(I, n, n)),
            projector_residual=norm(R_next * R_next - R_next))
end

"""
    evolve_twin_sheet_celestial(J, psi0, H_plus, H_minus, M_coupling;
                                n_steps=30, tau0=0.15, K_sea=nothing)

Evolve a twin-sheeted spin-`J` state `psi0` and projector `R0 = psi0 * psi0'`
under the closed-loop Dikin-Cayley flow generated by `H = [H_plus M'; M H_minus]`,
tracking forward (`CP^1_+`) and backward (`CP^1_-`) Majorana stars at every step.
"""
function evolve_twin_sheet_celestial(
    J::Real,
    psi0::AbstractVector{<:Number},
    H_plus::AbstractMatrix,
    H_minus::AbstractMatrix,
    M_coupling::AbstractMatrix;
    n_steps::Int=30,
    tau0::Float64=0.15,
    K_sea::Union{Nothing,AbstractMatrix}=nothing,
)
    twoJ = Int(round(2 * Float64(J)))
    d = twoJ + 1
    psi = ComplexF64.(psi0) ./ norm(psi0)
    R = psi * psi'
    H = twin_sheet_hamiltonian(H_plus, H_minus, M_coupling)
    proj = twin_sheet_projectors(d)

    energies = Float64[]
    w_plus_traj = Float64[]
    w_minus_traj = Float64[]
    stars_plus_traj = Any[]
    stars_minus_traj = Any[]
    idem_errs = Float64[]
    unit_errs = Float64[]
    sea_errs = Float64[]

    tw0 = extract_twin_sheet_stars(J, psi)
    push!(energies, real(tr(H * R)))
    push!(w_plus_traj, tw0.w_plus)
    push!(w_minus_traj, tw0.w_minus)
    push!(stars_plus_traj, tw0.stars_plus)
    push!(stars_minus_traj, tw0.stars_minus)

    I_n = Matrix{ComplexF64}(I, 2 * d, 2 * d)
    for _ in 1:n_steps
        step = twin_sheet_cayley_step(R, -H; K_sea=K_sea, K_sheet=proj.K_sheet, tau0=tau0)
        R = step.R_next
        psi = step.C * psi

        push!(energies, real(tr(H * R)))
        push!(idem_errs, norm(R * R - R))
        push!(unit_errs, norm(step.C' * step.C - I_n))
        if K_sea !== nothing
            push!(sea_errs, norm(R * K_sea - K_sea * R))
        end

        tw = extract_twin_sheet_stars(J, psi)
        push!(w_plus_traj, tw.w_plus)
        push!(w_minus_traj, tw.w_minus)
        push!(stars_plus_traj, tw.stars_plus)
        push!(stars_minus_traj, tw.stars_minus)
    end

    return (
        psi=psi,
        R=R,
        H=H,
        projectors=proj,
        energies=energies,
        w_plus=w_plus_traj,
        w_minus=w_minus_traj,
        stars_plus=stars_plus_traj,
        stars_minus=stars_minus_traj,
        max_idem_err=maximum(idem_errs),
        max_unit_err=maximum(unit_errs),
        max_sea_err=isempty(sea_errs) ? 0.0 : maximum(sea_errs),
    )
end

"""
    nonequilibrium_metriplectic_step(R, H; gamma=0.2, K_sea=nothing, tau0=0.1)

True nonequilibrium metriplectic step combining:
- Coherent symplectic Hamiltonian rotation `-im * H` (driving off-diagonal
  excited-state / Zitterbewegung oscillations), and
- Dissipative metric relaxation `gamma * (R * (-H) - (-H) * R)`.
Both terms are skew-Hermitian, so `C = (I - tau * Omega) / (I + tau * Omega)`
is unitary and preserves `R^2 = R` identically.
"""
function nonequilibrium_metriplectic_step(
    R::AbstractMatrix,
    H::AbstractMatrix;
    gamma::Float64=0.2,
    K_sea::Union{Nothing,AbstractMatrix}=nothing,
    K_sheet::Union{Nothing,AbstractMatrix}=nothing,
    tau0::Float64=0.1,
    symmetry_tol::Float64=1e-10,
)
    n = size(R, 1)
    size(R) == (n, n) && size(H) == (n, n) ||
        throw(DimensionMismatch("R and H must be square matrices of equal size"))
    Rc, Hc = ComplexF64.(R), ComplexF64.(H)
    isapprox(Rc, Rc'; atol=symmetry_tol, rtol=symmetry_tol) ||
        throw(ArgumentError("R must be Hermitian"))
    isapprox(Hc, Hc'; atol=symmetry_tol, rtol=symmetry_tol) ||
        throw(ArgumentError("H must be Hermitian"))
    if K_sea !== nothing
        Ks = ComplexF64.(K_sea)
        size(Ks) == (n, n) || throw(DimensionMismatch("K_sea has incompatible size"))
        I_n = Matrix{ComplexF64}(I, n, n)
        isapprox(Ks, Ks'; atol=symmetry_tol, rtol=symmetry_tol) ||
            throw(ArgumentError("K_sea must be Hermitian"))
        isapprox(Ks * Ks, I_n; atol=symmetry_tol, rtol=symmetry_tol) ||
            throw(ArgumentError("K_sea must be an involution"))
        isapprox(Ks * Rc, Rc * Ks; atol=symmetry_tol, rtol=symmetry_tol) ||
            throw(ArgumentError("R must commute with K_sea"))
        isapprox(Ks * Hc, Hc * Ks; atol=symmetry_tol, rtol=symmetry_tol) ||
            throw(ArgumentError("H must commute with K_sea for sea-preserving evolution"))
        if K_sheet !== nothing
            Ksh = ComplexF64.(K_sheet)
            size(Ksh) == (n, n) || throw(DimensionMismatch("K_sheet has incompatible size"))
            isapprox(Ks * Ksh, Ksh * Ks; atol=symmetry_tol, rtol=symmetry_tol) ||
                throw(ArgumentError("K_sea must commute with K_sheet to retain sheet transitions"))
        end
    end
    # Both terms are skew-Hermitian; K_sheet is deliberately not imposed as a symmetry.
    omega_symp = -1.0im .* Hc
    omega_metric = gamma .* (Rc * (-Hc) - (-Hc) * Rc)
    omega = omega_symp + omega_metric
    isapprox(omega', -omega; atol=10symmetry_tol, rtol=10symmetry_tol) ||
        throw(ErrorException("combined generator lost skew-Hermiticity"))
    tau = generator_damping_scale(omega; tau0=tau0)
    C = cayley_rotor_complex_ozaki2((tau / 2) .* omega; use_ozaki2=true)
    R_next = ozaki2_complex_mul(ozaki2_complex_mul(C, Rc; use_ozaki2=true), C'; use_ozaki2=true)
    return (R_next=R_next, C=C, omega=omega, tau=tau,
            generator_norm=norm(omega),
            cayley_unitarity_residual=norm(C' * C - Matrix{ComplexF64}(I, n, n)),
            projector_residual=norm(R_next * R_next - R_next))
end

"""
    evolve_nonequilibrium_excited_twin_sheets(J, psi0, H_plus, H_minus, M_coupling;
                                              n_steps=40, tau0=0.1, gamma=0.15, K_sea=nothing)

Evolve a nonequilibrium excited twin-sheeted state under combined coherent
(`-im * H`) and dissipative (`gamma * [R, -H]`) Cayley dynamics, tracking
off-diagonal coherence `||P_+ R P_-||_F`, sheet weights `(w_+, w_-)`, and
forward/backward Majorana stars on `CP^1_+ ⊔ CP^1_-`.
"""
function evolve_nonequilibrium_excited_twin_sheets(
    J::Real,
    psi0::AbstractVector{<:Number},
    H_plus::AbstractMatrix,
    H_minus::AbstractMatrix,
    M_coupling::AbstractMatrix;
    n_steps::Int=40,
    tau0::Float64=0.1,
    gamma::Float64=0.15,
    K_sea::Union{Nothing,AbstractMatrix}=nothing,
)
    twoJ = Int(round(2 * Float64(J)))
    d = twoJ + 1
    psi = ComplexF64.(psi0) ./ norm(psi0)
    R = psi * psi'
    H = twin_sheet_hamiltonian(H_plus, H_minus, M_coupling)
    proj = twin_sheet_projectors(d)

    energies = Float64[]
    offdiag_coherence = Float64[]
    w_plus_traj = Float64[]
    w_minus_traj = Float64[]
    stars_plus_traj = Any[]
    stars_minus_traj = Any[]
    idem_errs = Float64[]
    unit_errs = Float64[]

    tw0 = extract_twin_sheet_stars(J, psi)
    push!(energies, real(tr(H * R)))
    push!(offdiag_coherence, norm(proj.P_plus * R * proj.P_minus))
    push!(w_plus_traj, tw0.w_plus)
    push!(w_minus_traj, tw0.w_minus)
    push!(stars_plus_traj, tw0.stars_plus)
    push!(stars_minus_traj, tw0.stars_minus)

    I_n = Matrix{ComplexF64}(I, 2 * d, 2 * d)
    for _ in 1:n_steps
        step = nonequilibrium_metriplectic_step(R, H; gamma=gamma, K_sea=K_sea, K_sheet=proj.K_sheet, tau0=tau0)
        R = step.R_next
        psi = step.C * psi

        push!(energies, real(tr(H * R)))
        push!(offdiag_coherence, norm(proj.P_plus * R * proj.P_minus))
        push!(idem_errs, norm(R * R - R))
        push!(unit_errs, norm(step.C' * step.C - I_n))

        tw = extract_twin_sheet_stars(J, psi)
        push!(w_plus_traj, tw.w_plus)
        push!(w_minus_traj, tw.w_minus)
        push!(stars_plus_traj, tw.stars_plus)
        push!(stars_minus_traj, tw.stars_minus)
    end

    return (
        psi=psi,
        R=R,
        H=H,
        energies=energies,
        offdiag_coherence=offdiag_coherence,
        w_plus=w_plus_traj,
        w_minus=w_minus_traj,
        stars_plus=stars_plus_traj,
        stars_minus=stars_minus_traj,
        max_idem_err=maximum(idem_errs),
        max_unit_err=maximum(unit_errs),
    )
end

"""
    newton_schulz_drazin(A, index_k::Int=1; max_iter=60, tol=1e-13)

SVD-free pure-GEMM Newton-Schulz iteration for the Drazin inverse `A_D` of
index `index_k >= 1`:
- Forms `A_l = A^l` (`l = index_k` if odd, `index_k + 1` if even) by binary powers.
- Estimates spectral norm bound of `A^{l+1}` by 12 power iterations.
- Seeds `X_0 = alpha * A^l` and iterates `X_{t+1} = X_t * (2I - A * X_t)`.
"""
function _ozaki_power(A::AbstractMatrix{ComplexF64}, exponent::Int)
    exponent >= 0 || throw(ArgumentError("exponent must be nonnegative"))
    n = size(A, 1)
    result = Matrix{ComplexF64}(I, n, n)
    base = Matrix{ComplexF64}(A)
    k = exponent
    while k > 0
        isodd(k) && (result = ozaki2_complex_mul(result, base; use_ozaki2=true))
        k ÷= 2
        k > 0 && (base = ozaki2_complex_mul(base, base; use_ozaki2=true))
    end
    return result
end

function newton_schulz_drazin(
    A::AbstractMatrix,
    index_k::Int=1;
    max_iter::Int=60,
    tol::Float64=1e-13,
)
    result = DrazinCoreNilpotentSchur.ns_drazin(A, index_k; maxiter=max_iter, tol=tol)
    return result.A_D
end

"""
    drazin_schur_newton_schulz(A, B, C, D; index_k=1)

Compute the SVD-free Drazin-regularized Schur complement `S_A = D - C * A_D * B`
via `newton_schulz_drazin` and return `(S_A, A_D, ldu_residual, drazin_residual)`.
"""
function drazin_schur_newton_schulz(
    A::AbstractMatrix,
    B::AbstractMatrix,
    C::AbstractMatrix,
    D::AbstractMatrix;
    index_k::Int=1,
    tol::Float64=1e-12,
    max_iter::Int=100,
)
    result = DrazinCoreNilpotentSchur.drazin_schur_newton_schulz(
        A, B, C, D, index_k; tol=tol, maxiter=max_iter
    )
    return (
        S_A=result.S_A,
        A_D=result.A_D,
        ldu_residual=result.ldu_err,
        drazin_residual=result.drazin_err,
        drazin_relative_err=result.drazin_relative_err,
        converged=result.converged,
    )
end


end
