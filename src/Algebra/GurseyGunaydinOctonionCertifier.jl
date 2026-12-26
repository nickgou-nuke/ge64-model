module GurseyGunaydinOctonionCertifier

using LinearAlgebra

export coct_mul, coct_conj, gursey_gammaH, gursey_split_basis,
       verify_gursey_1974_and_1973, parafermion_order3_check

const _TRIPLETS = (
    (1, 2, 3), (2, 4, 6), (4, 3, 5), (3, 6, 7),
    (6, 5, 1), (5, 7, 2), (7, 1, 4)
)

function _build_fano_table()
    tbl = Matrix{Tuple{Int, Int}}(undef, 8, 8)
    for i in 1:8, j in 1:8
        tbl[i, j] = (0, 0)
    end
    for k in 1:8
        tbl[1, k] = (1, k)
        tbl[k, 1] = (1, k)
    end
    for i in 2:8
        tbl[i, i] = (-1, 1)
    end
    for (a, b, c) in _TRIPLETS
        ia, ib, ic = a + 1, b + 1, c + 1
        tbl[ia, ib] = (1, ic);  tbl[ib, ic] = (1, ia);  tbl[ic, ia] = (1, ib)
        tbl[ib, ia] = (-1, ic); tbl[ic, ib] = (-1, ia); tbl[ia, ic] = (-1, ib)
    end
    return tbl
end

const _FANO = _build_fano_table()

"""
    coct_mul(x, y)

Multiply two `ℂ ⊗ 𝕆` vectors (length-8 `Vector{ComplexF64}`) using Gürsey's
cycle `(1243657)`.
"""
function coct_mul(x::AbstractVector, y::AbstractVector)
    length(x) == 8 && length(y) == 8 || throw(DimensionMismatch("Expected length 8"))
    out = zeros(ComplexF64, 8)
    @inbounds for i in 1:8, j in 1:8
        s, k = _FANO[i, j]
        if s != 0
            out[k] += s * x[i] * y[j]
        end
    end
    return out
end

"""
    coct_conj(x)

Octonion conjugation `w ↦ w₀ - ∑ e_A w_A` (fixes `ℂ` scalars, negates `e₁..e₇`).
"""
function coct_conj(x::AbstractVector)
    out = ComplexF64.(x)
    out[2:8] .*= -1
    return out
end

function _basis(idx0::Int)
    v = zeros(ComplexF64, 8)
    v[idx0 + 1] = 1.0 + 0im
    return v
end

"""
    gursey_gammaH(x)

Gürsey (1974) Eq. (2.16) / (3.16) triple-product involution `-e₁(e₂(e₃ x))`.
"""
function gursey_gammaH(x::AbstractVector)
    e1, e2, e3 = _basis(1), _basis(2), _basis(3)
    return -coct_mul(e1, coct_mul(e2, coct_mul(e3, x)))
end

"""
    gursey_split_basis()

Return `(; u0, u0s, u, us)` for Gürsey–Günaydin's split basis (1973 Eq. 2, 1974 Eq. 2.9).
"""
function gursey_split_basis()
    e0 = _basis(0)
    e = [_basis(k) for k in 1:7]
    u0  = 0.5 * (e0 + im * e[7])
    u0s = 0.5 * (e0 - im * e[7])
    u  = [0.5 * (e[n] + im * e[n + 3]) for n in 1:3]
    us = [0.5 * (e[n] - im * e[n + 3]) for n in 1:3]
    return (u0 = u0, u0s = u0s, u = u, us = us)
end

function _og_mul(A::Matrix{ComplexF64}, B::Matrix{ComplexF64})
    out = zeros(ComplexF64, 8, 8)
    @inbounds for i1 in 1:8, j1 in 1:8
        s1, ko = _FANO[i1, j1]
        s1 == 0 && continue
        for i2 in 0:7, j2 in 0:7
            (i2 & j2) == 0 || continue
            kg = (i2 | j2) + 1
            swaps = ((i2 & 4) != 0 && (j2 & 2) != 0 ? 1 : 0) +
                    ((i2 & 4) != 0 && (j2 & 1) != 0 ? 1 : 0) +
                    ((i2 & 2) != 0 && (j2 & 1) != 0 ? 1 : 0)
            sgn = s1 * ((swaps % 2 == 0) ? 1 : -1)
            out[ko, kg] += sgn * A[i1, i2 + 1] * B[j1, j2 + 1]
        end
    end
    return out
end

"""
    parafermion_order3_check()

Construct `q = u₁⊗a₁ + u₂⊗a₂ + u₃⊗a₃` in `ℂ ⊗ 𝕆 ⊗ Λ(ℂ³)` and verify
Gürsey (1974) Eq. (6.4): `q³ ≠ 0` and `q⁴ = 0`.
"""
function parafermion_order3_check()
    sb = gursey_split_basis()
    q = zeros(ComplexF64, 8, 8)
    q[:, 1 + 1] .+= sb.u[1]
    q[:, 2 + 1] .+= sb.u[2]
    q[:, 4 + 1] .+= sb.u[3]
    q2 = _og_mul(q, q)
    q3 = _og_mul(q2, q)
    q4 = _og_mul(q3, q)
    return (q2_norm = norm(q2), q3_norm = norm(q3), q4_norm = norm(q4))
end

"""
    verify_gursey_1974_and_1973(β=0.73)

Verify all equations from Günaydin & Gürsey (1973) and Gürsey (1974).
"""
function verify_gursey_1974_and_1973(β::Real=0.73)
    sb = gursey_split_basis()
    e0, e1, e2, e4, e5, e7 = _basis(0), _basis(1), _basis(2), _basis(4), _basis(5), _basis(7)

    # 1. Eq. (2.10a-c)
    idem_err = max(
        norm(coct_mul(sb.u0, sb.u0) - sb.u0),
        norm(coct_mul(sb.u0s, sb.u0s) - sb.u0s),
        norm(coct_mul(sb.u0, sb.u0s)),
        norm(coct_mul(sb.u0s, sb.u0)),
        norm(sb.u0 + sb.u0s - e0)
    )
    cross_err = max(
        norm(coct_mul(sb.u[1], sb.u[2]) - sb.us[3]),
        norm(coct_mul(sb.u[2], sb.u[3]) - sb.us[1]),
        norm(coct_mul(sb.u[3], sb.u[1]) - sb.us[2]),
        norm(coct_mul(sb.u[1], sb.u[1]))
    )
    car_err = max(
        norm(coct_mul(sb.u[1], sb.us[1]) + sb.u0),
        norm(coct_mul(sb.us[1], sb.u[1]) + sb.u0s),
        norm(coct_mul(sb.u[1], sb.us[2]))
    )

    # 2. Eq. (2.16) & (3.16)
    gammaH_err = max(
        norm(gursey_gammaH(sb.u0) - sb.u0s),
        [norm(gursey_gammaH(sb.u[n]) - sb.us[n]) for n in 1:3]...
    )

    # 3. Eq. (4.16a-b): Left-without-right unitarity
    U = Matrix{Vector{ComplexF64}}(undef, 2, 2)
    U[1, 1] = e1 / sqrt(2); U[1, 2] = e2 / sqrt(2)
    U[2, 1] = e4 / sqrt(2); U[2, 2] = e5 / sqrt(2)
    UdU_err = maximum(
        norm(sum(coct_mul(coct_conj(U[k, i]), U[k, j]) for k in 1:2) - (i == j ? e0 : zeros(ComplexF64, 8)))
        for i in 1:2, j in 1:2
    )
    UUd_01 = sum(coct_mul(U[1, k], coct_conj(U[2, k])) for k in 1:2)
    UUd_01_err = norm(UUd_01 - (-e7))

    # 4. 1973 Eq. (29a-b): U(1) baryon number rotation
    c = cos(β / 2) * e0 + sin(β / 2) * e7
    u1_lepton_err = norm(coct_mul(coct_mul(c, sb.u0), coct_conj(c)) - sb.u0)
    u1_quark_err = maximum(
        norm(coct_mul(coct_mul(c, sb.u[n]), coct_conj(c)) - exp(-im * β) * sb.u[n])
        for n in 1:3
    )

    # 5. Eq. (6.4): Order-3 parafermions
    pf = parafermion_order3_check()

    return (
        idem_err = idem_err,
        cross_err = cross_err,
        car_err = car_err,
        gammaH_err = gammaH_err,
        UdU_err = UdU_err,
        UUd_01_err = UUd_01_err,
        u1_lepton_err = u1_lepton_err,
        u1_quark_err = u1_quark_err,
        q3_norm = pf.q3_norm,
        q4_norm = pf.q4_norm,
    )
end

end # module
