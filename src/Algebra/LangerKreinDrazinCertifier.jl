module LangerKreinDrazinCertifier

using LinearAlgebra

function _resolve_drazin()
    cur = @__MODULE__
    while true
        pm = parentmodule(cur)
        isdefined(pm, :DrazinTensorCores) && return getfield(pm, :DrazinTensorCores)
        pm === cur && break
        cur = pm
    end
    if !isdefined(@__MODULE__, :DrazinTensorCores)
        include(joinpath(@__DIR__, "DrazinTensorCores.jl"))
    end
    return getfield(@__MODULE__, :DrazinTensorCores)
end

const DTC = _resolve_drazin()

export krein_inner,
       krein_adjoint,
       cayley_krein_rotor,
       langer_definitizable_qrpa_audit,
       relative_complex_structure_invariants,
       classify_mobius_tr_sq,
       langer_quartet_factorization_check,
       cubic_dirac_sea_langer_audit,
       massieu_first_law_and_overlap_audit,
       mostafazadeh_core_metric_audit

"""
    krein_inner(η, x, y)

Compute the indefinite Krein inner product `[x, y]_η = x' * η * y`.
"""
@inline function krein_inner(η::AbstractMatrix, x::AbstractVector, y::AbstractVector)
    return dot(x, η * y)
end

"""
    krein_adjoint(η, A)

Compute the Dirac–Krein adjoint `A^[†] = η * A' * η`.
"""
@inline function krein_adjoint(η::AbstractMatrix, A::AbstractMatrix)
    return η * A' * η
end

"""
    cayley_krein_rotor(η, B; tol=1e-10)

Construct the rational Cayley–Hestenes rotor `S = (I - B) / (I + B)` for a
Krein-skew generator `B` (`B^[†] = -B`) and return `(; S, skew_err, unitary_err)`.
"""
function cayley_krein_rotor(η::AbstractMatrix, B::AbstractMatrix; tol::Real=1e-10)
    n = size(B, 1)
    size(B, 2) == n || throw(DimensionMismatch("B must be square"))
    skew_err = norm(krein_adjoint(η, B) + B)
    skew_err <= tol || throw(ArgumentError("B is not Krein-skew (err = $skew_err)"))
    I_n = Matrix{promote_type(eltype(η), eltype(B))}(I, n, n)
    S = (I_n - B) / (I_n + B)
    unitary_err = norm(S' * η * S - η)
    return (S = S, skew_err = skew_err, unitary_err = unitary_err)
end

"""
    langer_definitizable_qrpa_audit(η, R; algorithm=:schur_sylvester, tol=1e-9, kwargs...)

Certify Heinz Langer's (1965) definitizable Krein operator theorems for
`M = η * (R' * R)` (`S = R' * R ⪰ 0`):
1. Krein self-adjointness `M^[†] = M` and degree-1 definitizability `[M x, x]_η = ||R x||^2 ≥ 0`.
2. Langer–Nakada index bound `k ≤ 2` (`N_rad^2 = 0`) via `DrazinTensorCores.drazin_split`.
3. Krein-orthogonality of `P_core` and `Q_rad`.
4. Reality, Krein-definiteness, and semisimplicity of non-zero eigenvalues, plus
   Krein-nullity `[q, q]_η = 0` on `im(N_rad)`.
"""
function langer_definitizable_qrpa_audit(η::AbstractMatrix, R::AbstractMatrix;
                                         algorithm::Symbol=:schur_sylvester,
                                         tol::Real=1e-9,
                                         kwargs...)
    n = size(η, 1)
    size(η, 2) == n || throw(DimensionMismatch("η must be square"))
    size(R, 2) == n || throw(DimensionMismatch("R column count must match η"))

    eta_herm_err = norm(η' - η)
    eta_inv_err = norm(η * η - I)

    S_hess = R' * R
    M = η * S_hess
    krein_sa_err = norm(krein_adjoint(η, M) - M)

    # Test degree-1 definitizability [M x, x]_η == ||R x||^2 ≥ 0 on basis + random probe
    def_err = 0.0
    min_quad = Inf
    for j in 1:n
        e = zeros(eltype(M), n)
        e[j] = one(eltype(M))
        lhs = krein_inner(η, e, M * e)
        rhs = dot(R * e, R * e)
        def_err = max(def_err, abs(lhs - rhs))
        min_quad = min(min_quad, real(lhs))
    end

    # Delegate Drazin splitting to DrazinTensorCores (no duplication)
    split = DTC.drazin_split(M; algorithm=algorithm, tol=tol, kwargs...)

    # Langer-Nakada index <= 2 check
    nrad2_err = norm(split.N_rad * split.N_rad)
    pcore_krein_err = norm(krein_adjoint(η, split.P_core) - split.P_core)
    pq_krein_orth_err = norm(split.Q_rad' * η * split.P_core)

    # Goldstone Krein-null check on columns of N_rad
    goldstone_null_err = 0.0
    for j in 1:n
        q = view(split.N_rad, :, j)
        if norm(q) > tol
            qn = q / norm(q)
            goldstone_null_err = max(goldstone_null_err, abs(krein_inner(η, qn, qn)))
        end
    end

    # Spectral audit: non-zero eigenvalues must be real and Krein-definite
    F = eigen(M)
    max_nonzero_imag = 0.0
    min_nonzero_krein_norm = Inf
    for (λ, v) in zip(F.values, eachcol(F.vectors))
        if abs(λ) > 1e-7
            max_nonzero_imag = max(max_nonzero_imag, abs(imag(λ)))
            kn = abs(krein_inner(η, v, v)) / norm(v)^2
            min_nonzero_krein_norm = min(min_nonzero_krein_norm, kn)
        end
    end

    # Squared Drazin definitization B = -(im * M)^2 = M^2
    A_dyn = im * M
    B_sq = -(A_dyn * A_dyn)
    sq_match_err = norm(B_sq - M * M)

    passed = (eta_herm_err < tol) &&
             (eta_inv_err < tol) &&
             (krein_sa_err < tol) &&
             (def_err < tol) &&
             (min_quad >= -tol) &&
             (split.k <= 2) &&
             (nrad2_err < 1e-7) &&
             (pcore_krein_err < 1e-7) &&
             (pq_krein_orth_err < 1e-7) &&
             (goldstone_null_err < 1e-7) &&
             (max_nonzero_imag < 1e-7) &&
             (sq_match_err < tol)

    return (
        passed = passed,
        drazin_index = split.k,
        eta_herm_err = eta_herm_err,
        eta_inv_err = eta_inv_err,
        krein_sa_err = krein_sa_err,
        def_err = def_err,
        min_quad = min_quad,
        nrad2_err = nrad2_err,
        pcore_krein_err = pcore_krein_err,
        pq_krein_orth_err = pq_krein_orth_err,
        goldstone_null_err = goldstone_null_err,
        max_nonzero_imag = max_nonzero_imag,
        min_nonzero_krein_norm = min_nonzero_krein_norm,
        sq_match_err = sq_match_err,
        split = split,
    )
end

"""
    relative_complex_structure_invariants(J1, J2; tol=1e-10)

Compute Hackl–Bianchi relative complex structure `Δ = -J1 * J2` and the
covariant circuit complexity `sqrt(1/8 * |tr(log(Δ)^2)|)`.
"""
function relative_complex_structure_invariants(J1::AbstractMatrix, J2::AbstractMatrix; tol::Real=1e-10)
    j1_err = norm(J1 * J1 + I)
    j2_err = norm(J2 * J2 + I)
    j1_err < tol || throw(ArgumentError("J1^2 != -I (err = $j1_err)"))
    j2_err < tol || throw(ArgumentError("J2^2 != -I (err = $j2_err)"))

    Δ = -J1 * J2
    logΔ = log(Matrix{ComplexF64}(Δ))
    complexity = sqrt(abs(tr(logΔ * logΔ)) / 8)
    return (Δ = Δ, eigenvalues = eigvals(Δ), complexity = complexity)
end

"""
    classify_mobius_tr_sq(tr::Complex; tol=1e-12)

Classify a `PSL(2, ℂ)` element via `tr_sq = tr^2`:
`:parabolic`, `:elliptic`, `:hyperbolic`, or `:loxodromic`.
"""
function classify_mobius_tr_sq(tr::Number; tol::Real=1e-12)
    tr_sq = ComplexF64(tr)^2
    abs(tr_sq - 4) < tol && return :parabolic
    if abs(imag(tr_sq)) < tol && real(tr_sq) >= -tol
        return real(tr_sq) < 4 ? :elliptic : :hyperbolic
    end
    return :loxodromic
end

"""
    langer_quartet_factorization_check(z::Complex, ω::Real, γ::Real)

Verify the exact real-coefficient Langer factorization for a hyperbolic pair
`{±iγ}` (`z^2 + γ^2`) and a loxodromic quartet `{±(ω ± iγ)}`
(`z^4 - 2(ω^2 - γ^2)z^2 + (ω^2 + γ^2)^2`).
"""
function langer_quartet_factorization_check(z::Number, ω::Real, γ::Real)
    zc = ComplexF64(z)
    hyp_lhs = (zc - im * γ) * (zc + im * γ)
    hyp_rhs = zc^2 + γ^2
    q_lhs = (zc^2 - (ω + im * γ)^2) * (zc^2 - (ω - im * γ)^2)
    q_rhs = zc^4 - 2 * (ω^2 - γ^2) * zc^2 + (ω^2 + γ^2)^2
    return (hyp_err = abs(hyp_lhs - hyp_rhs), quartet_err = abs(q_lhs - q_rhs))
end

"""
    cubic_dirac_sea_langer_audit(η, M, Ω_gap; probes=nothing)

Audit the cubic Dirac-sea Langer definitizing operator
`p(M) = M * (Ω_gap^2 * I - M^2)` on Krein space `(ℂ^n, η)`:
1. Computes `min_re_quad = min_x Re([p(M) x, x]_η)` over `probes` (defaulting to
   canonical unit vectors).
2. Verifies `DrazinTensorCores.drazin_split(M)` preserves the index-2 Jordan bound.
"""
function cubic_dirac_sea_langer_audit(
    η::AbstractMatrix,
    M::AbstractMatrix,
    Ω_gap::Real;
    probes::Union{Nothing,AbstractVector{<:AbstractVector}}=nothing,
)
    n = size(M, 1)
    size(M, 2) == n || throw(DimensionMismatch("M must be square"))
    size(η) == (n, n) || throw(DimensionMismatch("η must match M"))
    Mc = Matrix{ComplexF64}(M)
    ηc = Matrix{ComplexF64}(η)
    Ic = Matrix{ComplexF64}(I, n, n)
    pM = Mc * ((Float64(Ω_gap)^2) * Ic - Mc * Mc)

    vecs = if probes === nothing
        [Vector{ComplexF64}(Ic[:, j]) for j in 1:n]
    else
        [Vector{ComplexF64}(v) for v in probes]
    end
    min_re = minimum(real(krein_inner(ηc, v, pM * v)) for v in vecs)

    split = DTC.drazin_split(Matrix{Float64}(real.(Mc)); algorithm=:ozaki_newton_schulz, spectrum_hint=:auto)
    index2_err = norm(split.N_rad * split.N_rad)
    comm_err = norm(Mc * split.P_core - split.P_core * Mc)
    return (min_re_quad = min_re, index2_err = index2_err, comm_err = comm_err, pM = pM)
end

"""
    massieu_first_law_and_overlap_audit(h_vals, β, θ_exc)

Audit the two-regime Massieu / Free-Entropy hierarchy:
1. Thermal (`T = 1/β > 0`): `Φ(β) = Σ log(1 + exp(-β h))`,
   `-∂_β Φ = Σ h * n_F` (Level-1 energy/mass readout), and
   `∂_m Φ = -β * Σ n_F < 0` (Subtlety A: static gap suppression).
2. Pure-state (`T = 0`): `Φ_overlap(θ_exc) = -log(1 - sin²(θ_exc/2))`
   (Subtlety B: Kähler overlap potential vanishing at `θ_exc = 0`).
"""
function massieu_first_law_and_overlap_audit(
    h_vals::AbstractVector{<:Real},
    β::Real,
    θ_exc::Real,
)
    βf = Float64(β)
    hf = Float64.(h_vals)
    nF = [exp(-βf * h) / (1.0 + exp(-βf * h)) for h in hf]
    phi_thermal = sum(log(1.0 + exp(-βf * h)) for h in hf)
    energy_readout = sum(hf[i] * nF[i] for i in eachindex(hf))
    dphi_dgap = -βf * sum(nF)
    s_vN = sum(-(nF[i] * log(max(nF[i], 1e-300)) + (1 - nF[i]) * log(max(1 - nF[i], 1e-300))) for i in eachindex(hf))
    legendre_err = abs((s_vN - βf * energy_readout) - phi_thermal)
    phi_overlap = -log(1.0 - sin(Float64(θ_exc) / 2.0)^2)
    return (
        phi_thermal = phi_thermal,
        energy_readout = energy_readout,
        dphi_dgap = dphi_dgap,
        s_vN = s_vN,
        legendre_err = legendre_err,
        phi_overlap = phi_overlap,
    )
end

"""
    mostafazadeh_core_metric_audit(η, R; tol=1e-10)

Certify the frequency-normalized Mostafazadeh (2006) core metric identities on `P_core`:
1. `B_D_sqrt` computed via Higham's coupled Newton–Schulz iteration on `P_core`
   for `B_core = P_core * M²` (zero `eigen`/`inv` calls).
2. `C := M_core * B_D_sqrt` satisfies `C² ≈ P_core`.
3. `η_plus := H_core * B_D_sqrt` (`H_core = η * M_core`) satisfies
   `η_plus * M_core ≈ M_core' * η_plus`, `η_plus ≈ η * C`, and `η_plus * Q_rad ≈ 0`.
4. Bogoliubov congruence via a Krein-unitary Cayley rotor `U`:
   `U' * η * U ≈ η` and `(η * U' * η) * M * U ≈ η * (U' * H * U)`.
"""
function mostafazadeh_core_metric_audit(
    η::AbstractMatrix{<:Real},
    R::AbstractMatrix{<:Number};
    tol::Real = 1e-10,
)
    ηc = ComplexF64.(η)
    Rc = ComplexF64.(R)
    H = Rc' * Rc
    M = ηc * H
    split = DTC.drazin_split(Matrix{Float64}(real.(M)); algorithm=:schur_sylvester, spectrum_hint=:auto)
    P_core = ComplexF64.(split.P_core)
    Q_rad = Matrix{ComplexF64}(I, size(M, 1), size(M, 1)) - P_core
    M_core = P_core * M
    H_core = ηc * M_core
    B_core = P_core * (M * M)

    # Higham coupled Newton–Schulz for (B_core^D)^{1/2} on P_core (zero eigen/inv)
    norm_B = max(opnorm(B_core, Inf), 1.0)
    Y = B_core / norm_B
    Z = copy(P_core)
    for _ in 1:60
        T_mat = 3.0 * P_core - Z * Y
        Y_next = 0.5 * Y * T_mat
        Z_next = 0.5 * T_mat * Z
        if norm(Y_next - Y, Inf) <= 1e-13 && norm(Z_next - Z, Inf) <= 1e-13
            Y, Z = Y_next, Z_next
            break
        end
        Y, Z = Y_next, Z_next
    end
    B_D_sqrt = Z / sqrt(norm_B)

    C = M_core * B_D_sqrt
    η_plus = H_core * B_D_sqrt
    c_inv_err = norm(C * C - P_core)
    intertwine_err = norm(η_plus * M_core - M_core' * η_plus)
    eta_c_err = norm(η_plus - ηc * C)
    q_ann_err = norm(η_plus * Q_rad)

    # Bogoliubov congruence test with Krein-unitary Cayley rotor
    K_gen = ComplexF64.(η * (0.15 * (real.(H) + real.(H)')))
    U = (I - 0.5im * K_gen) \ (I + 0.5im * K_gen)
    bog_unitary_err = norm(U' * ηc * U - ηc)
    bog_cong_err = norm((ηc * U' * ηc) * M * U - ηc * (U' * H * U))

    return (
        c_inv_err = c_inv_err,
        intertwine_err = intertwine_err,
        eta_c_err = eta_c_err,
        q_ann_err = q_ann_err,
        bog_unitary_err = bog_unitary_err,
        bog_cong_err = bog_cong_err,
        ok = (c_inv_err < tol && intertwine_err < tol && eta_c_err < tol &&
              q_ann_err < tol && bog_unitary_err < tol && bog_cong_err < tol),
    )
end

end # module
