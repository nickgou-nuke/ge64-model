module DualNumbers

export Dual64, value, epsilon

"""
    Dual64 <: Number

Nilpotent dual number `a + b*ε` with `ε^2 = 0` for first-order forward-mode
automatic differentiation. `val` holds the primal value, `eps` the derivative
component.
"""
struct Dual64 <: Number
    val::Float64
    eps::Float64
end

value(d::Dual64) = d.val
epsilon(d::Dual64) = d.eps

Base.zero(::Type{Dual64}) = Dual64(0.0, 0.0)
Base.one(::Type{Dual64}) = Dual64(1.0, 0.0)

Base.:+(a::Dual64, b::Dual64) = Dual64(a.val + b.val, a.eps + b.eps)
Base.:-(a::Dual64, b::Dual64) = Dual64(a.val - b.val, a.eps - b.eps)
Base.:-(a::Dual64) = Dual64(-a.val, -a.eps)
Base.:*(a::Dual64, b::Dual64) = Dual64(a.val * b.val, a.val * b.eps + a.eps * b.val)
Base.:*(c::Real, a::Dual64) = Dual64(Float64(c) * a.val, Float64(c) * a.eps)
Base.:*(a::Dual64, c::Real) = Dual64(a.val * Float64(c), a.eps * Float64(c))

function Base.:/(a::Dual64, b::Dual64)
    denom = b.val * b.val
    return Dual64(a.val / b.val, (a.eps * b.val - a.val * b.eps) / denom)
end
Base.:/(a::Dual64, c::Real) = Dual64(a.val / Float64(c), a.eps / Float64(c))

function Base.:^(a::Dual64, n::Integer)
    n < 0 && error("Dual64 negative integer powers not supported")
    r = one(Dual64)
    b = a
    while n > 0
        if isodd(n)
            r = r * b
        end
        n >>= 1
        n > 0 && (b = b * b)
    end
    return r
end

Base.:(==)(a::Dual64, b::Dual64) = a.val == b.val && a.eps == b.eps
Base.iszero(d::Dual64) = iszero(d.val) && iszero(d.eps)
Base.promote_rule(::Type{Dual64}, ::Type{<:Real}) = Dual64
Base.convert(::Type{Dual64}, x::Real) = Dual64(Float64(x), 0.0)
Base.convert(::Type{Dual64}, d::Dual64) = d
Base.float(::Type{Dual64}) = Dual64
Base.show(io::IO, d::Dual64) = print(io, "Dual64(", d.val, " + ", d.eps, "ε)")

# Elementary functions (d(f(a+bε)) = f'(a) b ε)
Base.exp(d::Dual64) = Dual64(exp(d.val), exp(d.val) * d.eps)
Base.log(d::Dual64) = Dual64(log(d.val), d.eps / d.val)
Base.sin(d::Dual64) = Dual64(sin(d.val), cos(d.val) * d.eps)
Base.cos(d::Dual64) = Dual64(cos(d.val), -sin(d.val) * d.eps)

end # module
