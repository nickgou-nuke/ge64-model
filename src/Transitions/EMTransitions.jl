# SPDX-License-Identifier: Apache-2.0
"""
    EMTransitions

Canonical electromagnetic transition utilities: Weisskopf single-particle estimates,
electric/magnetic transition rates (`rate_E`, `rate_M`), partial/total lifetimes,
unit conversions (`W.u.` <-> `e^2 fm^{2λ}` / `μ_N^2 fm^{2λ-2}`), exact Racah
Clebsch-Gordan coefficients, and Alaga intensity ratio factors.
"""
module EMTransitions

export weisskopf_E,
       weisskopf_M,
       double_factorial,
       rate_E,
       rate_M,
       transition_rate_E,
       transition_rate_M,
       lifetime_from_branches,
       wu_to_be,
       be_to_wu,
       clebsch_gordan,
       alaga_factor

"""
    weisskopf_E(lambda::Int, A::Int) -> Float64

Weisskopf single-particle unit for electric multipole Eλ in `e^2 fm^{2λ}`:
`B_W(Eλ) = (1.2^{2λ} / (4π)) * (3 / (λ + 3))^2 * A^{2λ/3}`.
"""
function weisskopf_E(lambda::Int, A::Int)::Float64
    lambda >= 1 || throw(ArgumentError("Multipole order lambda must be >= 1"))
    A >= 1 || throw(ArgumentError("Mass number A must be >= 1"))
    return (1.2^(2 * lambda) / (4.0 * pi)) * (3.0 / (lambda + 3.0))^2 * Float64(A)^(2.0 * lambda / 3.0)
end

"""
    weisskopf_M(lambda::Int, A::Int) -> Float64

Weisskopf single-particle unit for magnetic multipole Mλ in `μ_N^2 fm^{2λ-2}`:
`B_W(Mλ) = (10 / π) * 1.2^{2λ-2} * (3 / (λ + 3))^2 * A^{(2λ-2)/3}`.
"""
function weisskopf_M(lambda::Int, A::Int)::Float64
    lambda >= 1 || throw(ArgumentError("Multipole order lambda must be >= 1"))
    A >= 1 || throw(ArgumentError("Mass number A must be >= 1"))
    return (10.0 / pi) * (1.2^(2 * lambda - 2)) * (3.0 / (lambda + 3.0))^2 * Float64(A)^(2.0 * (lambda - 1.0) / 3.0)
end

wu_to_be(lambda::Int, A::Int, b_wu::Real) = Float64(b_wu) * weisskopf_E(lambda, A)
be_to_wu(lambda::Int, A::Int, b_e2fm2l::Real) = Float64(b_e2fm2l) / weisskopf_E(lambda, A)

"""
    double_factorial(n::Int) -> Float64

Double factorial `n!!` returning `1.0` for `n <= 1`.
"""
double_factorial(n::Int)::Float64 = n <= 1 ? 1.0 : Float64(n) * double_factorial(n - 2)

const _RATE_COEFF_E = Dict(
    1 => 1.587e15,   # s^-1 MeV^-3 e^-2 fm^-2
    2 => 1.223e9,    # s^-1 MeV^-5 e^-2 fm^-4
    3 => 5.698e2,    # s^-1 MeV^-7 e^-2 fm^-6
    4 => 1.694e-4,   # s^-1 MeV^-9 e^-2 fm^-8
)

const _RATE_COEFF_M = Dict(
    1 => 1.779e13,   # s^-1 MeV^-3 μ_N^-2
    2 => 1.371e7,    # s^-1 MeV^-5 μ_N^-2 fm^-2
    3 => 6.387e0,    # s^-1 MeV^-7 μ_N^-2 fm^-4
)

"""
    rate_E(lambda::Int, E_gamma_MeV::Real, B_E::Real) -> Float64

Electric transition probability `λ(Eλ)` in `s^-1` for `E_gamma_MeV > 0` and `B_E` in `e^2 fm^{2λ}`.
"""
function rate_E(lambda::Int, E_gamma_MeV::Real, B_E::Real)::Float64
    haskey(_RATE_COEFF_E, lambda) || throw(ArgumentError("Unsupported Eλ multipolarity lambda=$lambda"))
    eg = Float64(E_gamma_MeV)
    eg > 0.0 || return 0.0
    return _RATE_COEFF_E[lambda] * (eg^(2 * lambda + 1)) * max(0.0, Float64(B_E))
end

"""
    rate_M(lambda::Int, E_gamma_MeV::Real, B_M::Real) -> Float64

Magnetic transition probability `λ(Mλ)` in `s^-1` for `E_gamma_MeV > 0` and `B_M` in `μ_N^2 fm^{2λ-2}`.
"""
function rate_M(lambda::Int, E_gamma_MeV::Real, B_M::Real)::Float64
    haskey(_RATE_COEFF_M, lambda) || throw(ArgumentError("Unsupported Mλ multipolarity lambda=$lambda"))
    eg = Float64(E_gamma_MeV)
    eg > 0.0 || return 0.0
    return _RATE_COEFF_M[lambda] * (eg^(2 * lambda + 1)) * max(0.0, Float64(B_M))
end

"""
    transition_rate_E(lambda::Int, Eg_MeV::Real, B_E::Real) -> Float64

Convenience alias for `rate_E(lambda, Eg_MeV, B_E)` in `s^-1`.
"""
transition_rate_E(lambda::Int, Eg_MeV::Real, B_E::Real)::Float64 = rate_E(lambda, Eg_MeV, B_E)

"""
    transition_rate_M(lambda::Int, Eg_MeV::Real, B_M::Real) -> Float64

Convenience alias for `rate_M(lambda, Eg_MeV, B_M)` in `s^-1`.
"""
transition_rate_M(lambda::Int, Eg_MeV::Real, B_M::Real)::Float64 = rate_M(lambda, Eg_MeV, B_M)

"""
    lifetime_from_branches(partial_rates_s_inv::AbstractVector{<:Real}) -> Float64

Mean lifetime `τ = 1 / ∑ λ_i` in seconds (`Inf` if total rate is zero).
"""
function lifetime_from_branches(partial_rates_s_inv::AbstractVector{<:Real})::Float64
    tot = sum(Float64(r) for r in partial_rates_s_inv; init=0.0)
    return tot > 0.0 ? (1.0 / tot) : Inf
end

function _log_fact(n::Int)::Float64
    s = 0.0
    @inbounds for k in 2:n
        s += log(Float64(k))
    end
    return s
end

"""
    clebsch_gordan(j1_2::Int, m1_2::Int, j2_2::Int, m2_2::Int, J2::Int, M2::Int) -> Float64

Exact Racah-formula Clebsch-Gordan coefficient `<j1 m1 j2 m2 | J M>` using doubled
integer arguments (`2j`, `2m`).
"""
function clebsch_gordan(j1_2::Int, m1_2::Int, j2_2::Int, m2_2::Int, J2::Int, M2::Int)::Float64
    (m1_2 + m2_2 == M2) || return 0.0
    (abs(m1_2) <= j1_2 && abs(m2_2) <= j2_2 && abs(M2) <= J2) || return 0.0
    (iseven(j1_2 - m1_2) && iseven(j2_2 - m2_2) && iseven(J2 - M2)) || return 0.0
    (abs(j1_2 - j2_2) <= J2 <= j1_2 + j2_2) || return 0.0
    iseven(j1_2 + j2_2 + J2) || return 0.0

    a = div(j1_2 + j2_2 - J2, 2)
    b = div(j1_2 - m1_2, 2)
    c = div(j2_2 + m2_2, 2)
    d = div(J2 - j2_2 + m1_2, 2)
    e = div(J2 - j1_2 - m2_2, 2)

    kmin = max(0, -d, -e)
    kmax = min(a, b, c)
    kmin <= kmax || return 0.0

    log_pre = 0.5 * (
        log(Float64(J2 + 1)) +
        _log_fact(a) +
        _log_fact(div(j1_2 - j2_2 + J2, 2)) +
        _log_fact(div(-j1_2 + j2_2 + J2, 2)) -
        _log_fact(div(j1_2 + j2_2 + J2, 2) + 1) +
        _log_fact(div(j1_2 + m1_2, 2)) + _log_fact(b) +
        _log_fact(c) + _log_fact(div(j2_2 - m2_2, 2)) +
        _log_fact(div(J2 + M2, 2)) + _log_fact(div(J2 - M2, 2))
    )

    s = 0.0
    for k in kmin:kmax
        sgn = iseven(k) ? 1.0 : -1.0
        log_den = _log_fact(k) + _log_fact(a - k) + _log_fact(b - k) +
                  _log_fact(c - k) + _log_fact(d + k) + _log_fact(e + k)
        s += sgn * exp(log_pre - log_den)
    end
    return s
end

"""
    alaga_factor(Ji::Real, Ki::Real, lambda::Int, Jf::Real, Kf::Real) -> Float64

Alaga geometric intensity factor `<Ji Ki λ (Kf-Ki) | Jf Kf>^2`.
"""
function alaga_factor(Ji::Real, Ki::Real, lambda::Int, Jf::Real, Kf::Real)::Float64
    cg = clebsch_gordan(
        round(Int, 2 * Ji), round(Int, 2 * Ki),
        2 * lambda, round(Int, 2 * (Kf - Ki)),
        round(Int, 2 * Jf), round(Int, 2 * Kf)
    )
    return cg * cg
end

end # module EMTransitions
