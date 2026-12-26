# SPDX-License-Identifier: Apache-2.0
"""
    CoreNumerics

Canonical physical constants, Golub-Welsch Gauss-Legendre quadrature on `[-1, 1]`,
and exact Racah Clebsch-Gordan coefficients shared across `NuclearV2`.
"""
module CoreNumerics

using LinearAlgebra

export HBARC_MEV_FM,
       ALPHA_EM,
       E2_MEV_FM,
       M_NUCLEON_MEV,
       M_PI_MEV,
       gauss_legendre_unit,
       clebsch_gordan,
       wigner3j_2j,
       wigner6j_2j,
       wigner9j_2j,
       wigner3j,
       wigner6j,
       wigner9j

const HBARC_MEV_FM = 197.3269804
const ALPHA_EM = 1.0 / 137.035999084
const E2_MEV_FM = HBARC_MEV_FM * ALPHA_EM
const M_NUCLEON_MEV = 938.9187543
const M_PI_MEV = 138.039

"""
    gauss_legendre_unit(n::Int) -> (Vector{Float64}, Vector{Float64})

Golub-Welsch Gauss-Legendre nodes and weights on `[-1, 1]` of order `n >= 1`.
"""
function gauss_legendre_unit(n::Int)::Tuple{Vector{Float64},Vector{Float64}}
    n >= 1 || throw(ArgumentError("Gauss-Legendre order n must be >= 1"))
    if n == 1
        return Float64[0.0], Float64[2.0]
    end
    beta = Float64[k / sqrt(4.0 * k * k - 1.0) for k in 1:(n - 1)]
    J = SymTridiagonal(zeros(Float64, n), beta)
    F = eigen(J)
    x = F.values
    w = 2.0 .* (F.vectors[1, :] .^ 2)
    return x, w
end

const _LOG_FACT_LIMIT = 512
const _LOG_FACT_CACHE = let arr = zeros(Float64, _LOG_FACT_LIMIT + 1)
    acc = 0.0
    for k in 1:_LOG_FACT_LIMIT
        acc += log(Float64(k))
        arr[k + 1] = acc
    end
    arr
end

@inline function _log_fact(n::Int)::Float64
    if 0 <= n <= _LOG_FACT_LIMIT
        return @inbounds _LOG_FACT_CACHE[n + 1]
    end
    s = _LOG_FACT_CACHE[_LOG_FACT_LIMIT + 1]
    @inbounds for k in (_LOG_FACT_LIMIT + 1):n
        s += log(Float64(k))
    end
    return s
end

@inline function _to_2j(x::Real)::Int
    if x isa Integer
        return 2 * Int(x)
    elseif x isa Rational
        x2 = 2 * x
        denominator(x2) == 1 || throw(ArgumentError("Spin/projection must be integer or half-integer, got $x"))
        return Int(numerator(x2))
    else
        xf = Float64(x)
        isfinite(xf) || throw(ArgumentError("Spin/projection must be finite, got $x"))
        x2 = round(Int, 2.0 * xf)
        abs(2.0 * xf - Float64(x2)) < 1e-10 || throw(ArgumentError("Spin/projection must be integer or half-integer, got $x"))
        return x2
    end
end

@inline function _tri_ok_2j(a2::Int, b2::Int, c2::Int)::Bool
    return a2 >= 0 && b2 >= 0 && c2 >= 0 &&
           iseven(a2 + b2 + c2) &&
           abs(a2 - b2) <= c2 <= a2 + b2
end

function _big_facts(nmax::Int)::Vector{BigInt}
    facts = Vector{BigInt}(undef, nmax + 1)
    facts[1] = big(1)
    for k in 1:nmax
        facts[k + 1] = facts[k] * big(k)
    end
    return facts
end

function _clebsch_gordan_big(j1_2::Int, m1_2::Int, j2_2::Int, m2_2::Int, J2::Int, M2::Int)::Float64
    a = div(j1_2 + j2_2 - J2, 2)
    b = div(j1_2 - m1_2, 2)
    c = div(j2_2 + m2_2, 2)
    d = div(J2 - j2_2 + m1_2, 2)
    e = div(J2 - j1_2 - m2_2, 2)
    kmin = max(0, -d, -e)
    kmax = min(a, b, c)
    kmin <= kmax || return 0.0

    nmax = div(j1_2 + j2_2 + J2, 2) + 1
    prec = max(256, 8 * nmax + 64)
    return setprecision(BigFloat, prec) do
        facts = _big_facts(nmax)
        F(n::Int) = facts[n + 1]
        pre_sq = BigInt(J2 + 1) *
                 F(a) * F(div(j1_2 - j2_2 + J2, 2)) * F(div(-j1_2 + j2_2 + J2, 2)) *
                 F(div(j1_2 + m1_2, 2)) * F(b) *
                 F(c) * F(div(j2_2 - m2_2, 2)) *
                 F(div(J2 + M2, 2)) * F(div(J2 - M2, 2))
        pre_num = sqrt(BigFloat(pre_sq) / BigFloat(F(nmax)))
        s = BigFloat(0)
        for k in kmin:kmax
            den = F(k) * F(a - k) * F(b - k) * F(c - k) * F(d + k) * F(e + k)
            term = pre_num / BigFloat(den)
            s += iseven(k) ? term : -term
        end
        return Float64(s)
    end
end

"""
    clebsch_gordan(j1_2::Int, m1_2::Int, j2_2::Int, m2_2::Int, J2::Int, M2::Int) -> Float64

Exact Racah-formula Clebsch-Gordan coefficient `<j1 m1 j2 m2 | J M>` using doubled
integer arguments (`2j`, `2m`). Automatically guards against overflow/cancellation
at high `j` via arbitrary-precision `BigFloat` evaluation.
"""
function clebsch_gordan(j1_2::Int, m1_2::Int, j2_2::Int, m2_2::Int, J2::Int, M2::Int)::Float64
    (j1_2 >= 0 && j2_2 >= 0 && J2 >= 0) || return 0.0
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

    nmax = div(j1_2 + j2_2 + J2, 2) + 1
    if nmax > 24
        return _clebsch_gordan_big(j1_2, m1_2, j2_2, m2_2, J2, M2)
    end

    log_pre = 0.5 * (
        log(Float64(J2 + 1)) +
        _log_fact(a) +
        _log_fact(div(j1_2 - j2_2 + J2, 2)) +
        _log_fact(div(-j1_2 + j2_2 + J2, 2)) -
        _log_fact(nmax) +
        _log_fact(div(j1_2 + m1_2, 2)) + _log_fact(b) +
        _log_fact(c) + _log_fact(div(j2_2 - m2_2, 2)) +
        _log_fact(div(J2 + M2, 2)) + _log_fact(div(J2 - M2, 2))
    )

    s = 0.0
    max_term = 0.0
    for k in kmin:kmax
        sgn = iseven(k) ? 1.0 : -1.0
        log_den = _log_fact(k) + _log_fact(a - k) + _log_fact(b - k) +
                  _log_fact(c - k) + _log_fact(d + k) + _log_fact(e + k)
        val = exp(log_pre - log_den)
        if val > max_term
            max_term = val
        end
        s += sgn * val
    end
    if kmax > kmin && max_term > 4.0
        return _clebsch_gordan_big(j1_2, m1_2, j2_2, m2_2, J2, M2)
    end
    return s
end

"""
    wigner3j_2j(j1_2::Int, j2_2::Int, j3_2::Int, m1_2::Int, m2_2::Int, m3_2::Int) -> Float64

Exact Wigner 3-j symbol using doubled integer arguments (`2j`, `2m`).
"""
function wigner3j_2j(j1_2::Int, j2_2::Int, j3_2::Int, m1_2::Int, m2_2::Int, m3_2::Int)::Float64
    (j1_2 >= 0 && j2_2 >= 0 && j3_2 >= 0) || return 0.0
    (m1_2 + m2_2 + m3_2 == 0) || return 0.0
    (abs(m1_2) <= j1_2 && abs(m2_2) <= j2_2 && abs(m3_2) <= j3_2) || return 0.0
    (iseven(j1_2 - m1_2) && iseven(j2_2 - m2_2) && iseven(j3_2 - m3_2)) || return 0.0
    _tri_ok_2j(j1_2, j2_2, j3_2) || return 0.0

    cg = clebsch_gordan(j1_2, m1_2, j2_2, m2_2, j3_2, -m3_2)
    cg == 0.0 && return 0.0
    phase_exp = div(j1_2 - j2_2 - m3_2, 2)
    sgn = iseven(phase_exp) ? 1.0 : -1.0
    return sgn * cg / sqrt(Float64(j3_2 + 1))
end

@inline function _log_tri_2j(a2::Int, b2::Int, c2::Int)::Float64
    return 0.5 * (
        _log_fact(div(a2 + b2 - c2, 2)) +
        _log_fact(div(a2 - b2 + c2, 2)) +
        _log_fact(div(-a2 + b2 + c2, 2)) -
        _log_fact(div(a2 + b2 + c2, 2) + 1)
    )
end

function _wigner6j_2j_big_val(j1_2::Int, j2_2::Int, j3_2::Int,
                              j4_2::Int, j5_2::Int, j6_2::Int)::BigFloat
    s1 = div(j1_2 + j2_2 + j3_2, 2)
    s2 = div(j1_2 + j5_2 + j6_2, 2)
    s3 = div(j4_2 + j2_2 + j6_2, 2)
    s4 = div(j4_2 + j5_2 + j3_2, 2)
    u1 = div(j1_2 + j2_2 + j4_2 + j5_2, 2)
    u2 = div(j2_2 + j3_2 + j5_2 + j6_2, 2)
    u3 = div(j1_2 + j3_2 + j4_2 + j6_2, 2)
    tmin = max(s1, s2, s3, s4)
    tmax = min(u1, u2, u3)
    tmin <= tmax || return BigFloat(0)

    nmax = max(tmax + 1, s1 + 1, s2 + 1, s3 + 1, s4 + 1)
    facts = _big_facts(nmax)
    F(n::Int) = facts[n + 1]
    tri_num(a2::Int, b2::Int, c2::Int) = F(div(a2 + b2 - c2, 2)) * F(div(a2 - b2 + c2, 2)) * F(div(-a2 + b2 + c2, 2))
    tri_den(a2::Int, b2::Int, c2::Int) = F(div(a2 + b2 + c2, 2) + 1)

    num_sq = tri_num(j1_2, j2_2, j3_2) * tri_num(j1_2, j5_2, j6_2) *
             tri_num(j4_2, j2_2, j6_2) * tri_num(j4_2, j5_2, j3_2)
    den_sq = tri_den(j1_2, j2_2, j3_2) * tri_den(j1_2, j5_2, j6_2) *
             tri_den(j4_2, j2_2, j6_2) * tri_den(j4_2, j5_2, j3_2)
    pre = sqrt(BigFloat(num_sq) / BigFloat(den_sq))

    acc = BigFloat(0)
    for t in tmin:tmax
        num_t = F(t + 1)
        den_t = F(t - s1) * F(t - s2) * F(t - s3) * F(t - s4) *
                F(u1 - t) * F(u2 - t) * F(u3 - t)
        term = BigFloat(num_t) / BigFloat(den_t)
        acc += iseven(t) ? term : -term
    end
    return pre * acc
end

function _wigner6j_2j_big(j1_2::Int, j2_2::Int, j3_2::Int,
                          j4_2::Int, j5_2::Int, j6_2::Int)::Float64
    tmax = min(div(j1_2 + j2_2 + j4_2 + j5_2, 2),
               div(j2_2 + j3_2 + j5_2 + j6_2, 2),
               div(j1_2 + j3_2 + j4_2 + j6_2, 2))
    prec = max(256, 8 * (tmax + 2) + 64)
    return setprecision(BigFloat, prec) do
        Float64(_wigner6j_2j_big_val(j1_2, j2_2, j3_2, j4_2, j5_2, j6_2))
    end
end

"""
    wigner6j_2j(j1_2::Int, j2_2::Int, j3_2::Int, j4_2::Int, j5_2::Int, j6_2::Int) -> Float64

Exact Racah Wigner 6-j symbol `{j1 j2 j3; j4 j5 j6}` using doubled integer arguments (`2j`).
"""
function wigner6j_2j(j1_2::Int, j2_2::Int, j3_2::Int,
                     j4_2::Int, j5_2::Int, j6_2::Int)::Float64
    (_tri_ok_2j(j1_2, j2_2, j3_2) &&
     _tri_ok_2j(j1_2, j5_2, j6_2) &&
     _tri_ok_2j(j4_2, j2_2, j6_2) &&
     _tri_ok_2j(j4_2, j5_2, j3_2)) || return 0.0

    s1 = div(j1_2 + j2_2 + j3_2, 2)
    s2 = div(j1_2 + j5_2 + j6_2, 2)
    s3 = div(j4_2 + j2_2 + j6_2, 2)
    s4 = div(j4_2 + j5_2 + j3_2, 2)
    u1 = div(j1_2 + j2_2 + j4_2 + j5_2, 2)
    u2 = div(j2_2 + j3_2 + j5_2 + j6_2, 2)
    u3 = div(j1_2 + j3_2 + j4_2 + j6_2, 2)

    tmin = max(s1, s2, s3, s4)
    tmax = min(u1, u2, u3)
    tmin <= tmax || return 0.0

    nmax = max(tmax + 1, s1 + 1, s2 + 1, s3 + 1, s4 + 1)
    if nmax > 24
        return _wigner6j_2j_big(j1_2, j2_2, j3_2, j4_2, j5_2, j6_2)
    end

    log_pre = _log_tri_2j(j1_2, j2_2, j3_2) + _log_tri_2j(j1_2, j5_2, j6_2) +
              _log_tri_2j(j4_2, j2_2, j6_2) + _log_tri_2j(j4_2, j5_2, j3_2)

    s = 0.0
    max_term = 0.0
    for t in tmin:tmax
        sgn = iseven(t) ? 1.0 : -1.0
        log_term = log_pre + _log_fact(t + 1) -
                   _log_fact(t - s1) - _log_fact(t - s2) - _log_fact(t - s3) - _log_fact(t - s4) -
                   _log_fact(u1 - t) - _log_fact(u2 - t) - _log_fact(u3 - t)
        val = exp(log_term)
        if val > max_term
            max_term = val
        end
        s += sgn * val
    end
    if tmax > tmin && max_term > 4.0
        return _wigner6j_2j_big(j1_2, j2_2, j3_2, j4_2, j5_2, j6_2)
    end
    return s
end

function _wigner9j_2j_big(j1_2::Int, j2_2::Int, j3_2::Int,
                          j4_2::Int, j5_2::Int, j6_2::Int,
                          j7_2::Int, j8_2::Int, j9_2::Int)::Float64
    x2_min = max(abs(j1_2 - j9_2), abs(j4_2 - j8_2), abs(j2_2 - j6_2))
    x2_max = min(j1_2 + j9_2, j4_2 + j8_2, j2_2 + j6_2)
    x2_min <= x2_max || return 0.0
    nmax = max(j1_2 + j2_2 + j3_2, j4_2 + j5_2 + j6_2, j7_2 + j8_2 + j9_2,
               j1_2 + j4_2 + j7_2, j2_2 + j5_2 + j8_2, j3_2 + j6_2 + j9_2, x2_max) + 2
    prec = max(256, 8 * nmax + 64)
    return setprecision(BigFloat, prec) do
        acc = BigFloat(0)
        for x2 in x2_min:2:x2_max
            w1 = _wigner6j_2j_big_val(j1_2, j2_2, j3_2, j6_2, j9_2, x2)
            w2 = _wigner6j_2j_big_val(j4_2, j5_2, j6_2, j2_2, x2, j8_2)
            w3 = _wigner6j_2j_big_val(j7_2, j8_2, j9_2, x2, j1_2, j4_2)
            term = BigFloat(x2 + 1) * w1 * w2 * w3
            acc += iseven(x2) ? term : -term
        end
        return Float64(acc)
    end
end

"""
    wigner9j_2j(j1_2, j2_2, j3_2, j4_2, j5_2, j6_2, j7_2, j8_2, j9_2) -> Float64

Exact Wigner 9-j symbol using doubled integer arguments (`2j`).
"""
function wigner9j_2j(j1_2::Int, j2_2::Int, j3_2::Int,
                     j4_2::Int, j5_2::Int, j6_2::Int,
                     j7_2::Int, j8_2::Int, j9_2::Int)::Float64
    (_tri_ok_2j(j1_2, j2_2, j3_2) &&
     _tri_ok_2j(j4_2, j5_2, j6_2) &&
     _tri_ok_2j(j7_2, j8_2, j9_2) &&
     _tri_ok_2j(j1_2, j4_2, j7_2) &&
     _tri_ok_2j(j2_2, j5_2, j8_2) &&
     _tri_ok_2j(j3_2, j6_2, j9_2)) || return 0.0

    x2_min = max(abs(j1_2 - j9_2), abs(j4_2 - j8_2), abs(j2_2 - j6_2))
    x2_max = min(j1_2 + j9_2, j4_2 + j8_2, j2_2 + j6_2)
    x2_min <= x2_max || return 0.0

    if x2_max > 24 || j1_2 + j2_2 + j3_2 > 40 || j4_2 + j5_2 + j6_2 > 40 || j7_2 + j8_2 + j9_2 > 40
        return _wigner9j_2j_big(j1_2, j2_2, j3_2, j4_2, j5_2, j6_2, j7_2, j8_2, j9_2)
    end

    s = 0.0
    max_term = 0.0
    for x2 in x2_min:2:x2_max
        sgn = iseven(x2) ? 1.0 : -1.0
        val = Float64(x2 + 1) *
              wigner6j_2j(j1_2, j2_2, j3_2, j6_2, j9_2, x2) *
              wigner6j_2j(j4_2, j5_2, j6_2, j2_2, x2, j8_2) *
              wigner6j_2j(j7_2, j8_2, j9_2, x2, j1_2, j4_2)
        av = abs(val)
        if av > max_term
            max_term = av
        end
        s += sgn * val
    end
    if x2_max > x2_min && max_term > 4.0
        return _wigner9j_2j_big(j1_2, j2_2, j3_2, j4_2, j5_2, j6_2, j7_2, j8_2, j9_2)
    end
    return s
end

"""
    wigner3j(j1::Real, j2::Real, j3::Real, m1::Real, m2::Real, m3::Real) -> Float64

Physical-spin Wigner 3-j symbol accepting integer or half-integer `Real` / `Rational` arguments.
"""
function wigner3j(j1::Real, j2::Real, j3::Real, m1::Real, m2::Real, m3::Real)::Float64
    return wigner3j_2j(_to_2j(j1), _to_2j(j2), _to_2j(j3),
                       _to_2j(m1), _to_2j(m2), _to_2j(m3))
end

"""
    wigner6j(j1::Real, j2::Real, j3::Real, j4::Real, j5::Real, j6::Real) -> Float64

Physical-spin Wigner 6-j symbol accepting integer or half-integer `Real` / `Rational` arguments.
"""
function wigner6j(j1::Real, j2::Real, j3::Real, j4::Real, j5::Real, j6::Real)::Float64
    return wigner6j_2j(_to_2j(j1), _to_2j(j2), _to_2j(j3),
                       _to_2j(j4), _to_2j(j5), _to_2j(j6))
end

"""
    wigner9j(j1::Real, j2::Real, j3::Real, j4::Real, j5::Real, j6::Real,
             j7::Real, j8::Real, j9::Real) -> Float64

Physical-spin Wigner 9-j symbol accepting integer or half-integer `Real` / `Rational` arguments.
"""
function wigner9j(j1::Real, j2::Real, j3::Real,
                  j4::Real, j5::Real, j6::Real,
                  j7::Real, j8::Real, j9::Real)::Float64
    return wigner9j_2j(_to_2j(j1), _to_2j(j2), _to_2j(j3),
                       _to_2j(j4), _to_2j(j5), _to_2j(j6),
                       _to_2j(j7), _to_2j(j8), _to_2j(j9))
end

end # module CoreNumerics
