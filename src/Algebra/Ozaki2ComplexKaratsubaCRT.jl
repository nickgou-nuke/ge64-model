module Ozaki2ComplexKaratsubaCRT

using LinearAlgebra

function _resolve_ozaki()
    cur = @__MODULE__
    while true
        pm = parentmodule(cur)
        isdefined(pm, :OzakiIterativeDrazin) && return getfield(pm, :OzakiIterativeDrazin)
        pm === cur && break
        cur = pm
    end
    if !isdefined(@__MODULE__, :OzakiIterativeDrazin)
        include(joinpath(@__DIR__, "OzakiIterativeDrazin.jl"))
    end
    return getfield(@__MODULE__, :OzakiIterativeDrazin)
end

const Ozaki = _resolve_ozaki()

export ozaki2_zgemm_crt,
       cayley_dickson_conj,
       cayley_dickson_mul

function ozaki2_zgemm_crt(A::AbstractMatrix{<:Complex}, B::AbstractMatrix{<:Complex};
                          method::Symbol=:karatsuba,
                          ozaki_backend::Symbol=:cpu_ozaki2,
                          num_moduli::Int=16)
    Ar = Float64.(real(A))
    Ai = Float64.(imag(A))
    Br = Float64.(real(B))
    Bi = Float64.(imag(B))

    if method == :four_gemm
        Cr = Ozaki.ozaki_matmul(Ar, Br; backend=ozaki_backend, num_moduli=num_moduli) -
             Ozaki.ozaki_matmul(Ai, Bi; backend=ozaki_backend, num_moduli=num_moduli)
        Ci = Ozaki.ozaki_matmul(Ar, Bi; backend=ozaki_backend, num_moduli=num_moduli) +
             Ozaki.ozaki_matmul(Ai, Br; backend=ozaki_backend, num_moduli=num_moduli)
        return complex.(Cr, Ci)
    elseif method == :karatsuba
        P1 = Ozaki.ozaki_matmul(Ar, Br; backend=ozaki_backend, num_moduli=num_moduli)
        P2 = Ozaki.ozaki_matmul(Ai, Bi; backend=ozaki_backend, num_moduli=num_moduli)
        P3 = Ozaki.ozaki_matmul(Ar + Ai, Br + Bi; backend=ozaki_backend, num_moduli=num_moduli)
        return complex.(P1 - P2, P3 - P1 - P2)
    elseif method == :block2x2
        A_hat = [Ar -Ai; Ai Ar]
        B_hat = [Br -Bi; Bi Br]
        C_hat = Ozaki.ozaki_matmul(A_hat, B_hat; backend=ozaki_backend, num_moduli=num_moduli)
        m = size(A, 1)
        n = size(B, 2)
        return complex.(C_hat[1:m, 1:n], C_hat[(m + 1):(2m), 1:n])
    else
        throw(ArgumentError("Unknown method: $method (use :karatsuba, :four_gemm, or :block2x2)"))
    end
end

function cayley_dickson_conj(x::AbstractVector)
    out = copy(x)
    if length(out) > 1
        out[2:end] .= -out[2:end]
    end
    return out
end

function cayley_dickson_mul(x::AbstractVector{T}, y::AbstractVector{T}, γ::Real=-1) where {T<:Number}
    n = length(x)
    n == length(y) || throw(DimensionMismatch("Vectors must have equal length"))
    n == 1 && return T[x[1] * y[1]]
    ispow2(n) || throw(ArgumentError("Length must be a power of 2"))
    h = n ÷ 2
    a, b = view(x, 1:h), view(x, (h + 1):n)
    c, d = view(y, 1:h), view(y, (h + 1):n)
    lo = cayley_dickson_mul(a, c, γ) .+ T(γ) .* cayley_dickson_mul(cayley_dickson_conj(d), b, γ)
    hi = cayley_dickson_mul(d, a, γ) .+ cayley_dickson_mul(b, cayley_dickson_conj(c), γ)
    return vcat(lo, hi)
end

end # module
