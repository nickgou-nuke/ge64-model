module KirillovSouriauChernCharacter

export su2_character,
    su2_character_weyl,
    weyl_jacobian_sqrt,
    kirillov_orbit_integral,
    cohom_mul,
    chern_character_line,
    todd_class_cp1,
    hrr_dim_cp1,
    souriau_partition_Z,
    massieu_potential,
    souriau_energy,
    souriau_heat_capacity,
    souriau_entropy

"""
    su2_character(n::Int, β::Float64) -> Float64

Exact weight-space character sum `∑_{k=0}^n exp((k - n/2) * β)` for highest weight `n`.
"""
function su2_character(n::Int, β::Float64)::Float64
    @assert n >= 0
    return sum(exp((k - n / 2.0) * β) for k in 0:n)
end

"""
    su2_character_weyl(n::Int, β::Float64) -> Float64

Closed-form Weyl character formula `sinh(((n+1)/2) * β) / sinh(β/2)` (with limit `n+1` at `β=0`).
"""
function su2_character_weyl(n::Int, β::Float64)::Float64
    @assert n >= 0
    if abs(β) < 1e-12
        return Float64(n + 1)
    end
    return sinh(((n + 1) / 2.0) * β) / sinh(β / 2.0)
end

"""
    weyl_jacobian_sqrt(β::Float64) -> Float64

Square root of the Weyl Jacobian factor `sinh(β/2) / (β/2)` (1 at `β=0`).
"""
function weyl_jacobian_sqrt(β::Float64)::Float64
    if abs(β) < 1e-12
        return 1.0
    end
    return sinh(β / 2.0) / (β / 2.0)
end

# 32-point Gauss-Legendre rule on [-1, 1] computed via Golub-Welsch tridiagonal Jacobi matrix.
function _gauss_legendre_32()
    N = 32
    # Standard symmetric tridiagonal Jacobi matrix for Legendre polynomials
    β_sub = [k / sqrt(4.0 * k^2 - 1.0) for k in 1:(N - 1)]
    # Power/QR via LinearAlgebra.SymTridiagonal
    return _sym_tridiag_gl(β_sub)
end

using LinearAlgebra

function _sym_tridiag_gl(β_sub::Vector{Float64})
    T = SymTridiagonal(zeros(length(β_sub) + 1), β_sub)
    F = eigen(T)
    nodes = F.values
    weights = 2.0 .* (F.vectors[1, :] .^ 2)
    return nodes, weights
end

const _GL32_NODES, _GL32_WEIGHTS = _gauss_legendre_32()

"""
    kirillov_orbit_integral(r::Float64, β::Float64) -> Float64

High-precision 32-node Gauss–Legendre evaluation of `∫_{-r}^r exp(z * β) dz`.
"""
function kirillov_orbit_integral(r::Float64, β::Float64)::Float64
    return r * sum(_GL32_WEIGHTS[i] * exp((r * _GL32_NODES[i]) * β) for i in eachindex(_GL32_NODES))
end

# Truncated cohomology ring ℝ[h]/(h²) represented as (c0, c1) tuples.
cohom_mul(x::Tuple{Float64,Float64}, y::Tuple{Float64,Float64}) =
    (x[1] * y[1], x[1] * y[2] + x[2] * y[1])

chern_character_line(n::Int) = (1.0, Float64(n))
todd_class_cp1() = (1.0, 1.0)
hrr_dim_cp1(n::Int) = cohom_mul(chern_character_line(n), todd_class_cp1())[2]

"""
    souriau_partition_Z(mults, weights, β) -> Float64

Character-decomposed partition function `Z(β) = ∑_i m_i χ_{n_i}(β)`.
"""
function souriau_partition_Z(mults::Vector{Float64}, weights::Vector{Int}, β::Float64)::Float64
    @assert length(mults) == length(weights)
    return sum(mults[i] * su2_character(weights[i], β) for i in eachindex(mults))
end

massieu_potential(mults::Vector{Float64}, weights::Vector{Int}, β::Float64)::Float64 =
    log(souriau_partition_Z(mults, weights, β))

"""
    souriau_energy(mults, weights, β) -> Float64

Analytic Souriau energy `E(β) = -Φ'(β) = -⟨Q⟩_β`.
"""
function souriau_energy(mults::Vector{Float64}, weights::Vector{Int}, β::Float64)::Float64
    Z = souriau_partition_Z(mults, weights, β)
    dZ = 0.0
    for i in eachindex(mults)
        n = weights[i]
        m = mults[i]
        for k in 0:n
            e = k - n / 2.0
            dZ += m * e * exp(e * β)
        end
    end
    return -(dZ / Z)
end

"""
    souriau_heat_capacity(mults, weights, β) -> Float64

Analytic Fisher variance / heat capacity `C(β) = Φ''(β) = ⟨Q²⟩_β - ⟨Q⟩_β² ≥ 0`.
"""
function souriau_heat_capacity(mults::Vector{Float64}, weights::Vector{Int}, β::Float64)::Float64
    Z = souriau_partition_Z(mults, weights, β)
    dZ = 0.0
    d2Z = 0.0
    for i in eachindex(mults)
        n = weights[i]
        m = mults[i]
        for k in 0:n
            e = k - n / 2.0
            w = m * exp(e * β)
            dZ += w * e
            d2Z += w * e^2
        end
    end
    return (d2Z / Z) - (dZ / Z)^2
end

"""
    souriau_entropy(mults, weights, β) -> Float64

Thermodynamic entropy `S(β) = Φ(β) + β * E(β)` satisfying Legendre duality.
"""
function souriau_entropy(mults::Vector{Float64}, weights::Vector{Int}, β::Float64)::Float64
    return massieu_potential(mults, weights, β) + β * souriau_energy(mults, weights, β)
end

end
