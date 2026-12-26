module CayleyTensorCoreCompiler

using LinearAlgebra

function _resolve_sibling(sym::Symbol, relpath::String)
    cur = @__MODULE__
    while true
        pm = parentmodule(cur)
        isdefined(pm, sym) && return getfield(pm, sym)
        pm === cur && break
        cur = pm
    end
    if !isdefined(@__MODULE__, sym)
        include(relpath)
    end
    return getfield(@__MODULE__, sym)
end

const Ozaki = _resolve_sibling(:OzakiIterativeDrazin, joinpath(@__DIR__, "OzakiIterativeDrazin.jl"))
const Oct = _resolve_sibling(:HypercomplexKreinAndSMHypercharge, joinpath(@__DIR__, "HypercomplexKreinAndSMHypercharge.jl"))

export unroll_complex,
       unroll_split,
       unroll_nambu_rhb,
       unroll_to_tensor_core,
       associator_defect,
       compile_and_ozaki_mul

"""
    unroll_complex(A_real, A_imag)

Cayley–Dickson `γ = -1`: maps `A_real + i A_imag` to the real `2×2` block matrix
`[A_real -A_imag; A_imag A_real]`.
"""
function unroll_complex(A_real::AbstractMatrix{T}, A_imag::AbstractMatrix{T}) where {T<:Real}
    size(A_real) == size(A_imag) || throw(DimensionMismatch("Real and imag parts must match"))
    return [A_real -A_imag; A_imag A_real]
end

"""
    unroll_split(A_diag, A_off)

Cayley–Dickson `γ = +1`: maps split-complex `A_diag + j A_off` (`j² = +1`) to
`[A_diag A_off; A_off A_diag]`.
"""
function unroll_split(A_diag::AbstractMatrix{T}, A_off::AbstractMatrix{T}) where {T<:Real}
    size(A_diag) == size(A_off) || throw(DimensionMismatch("Diag and off-diag parts must match"))
    return [A_diag A_off; A_off A_diag]
end

"""
    unroll_to_tensor_core(H_sp, Δ)

Unroll `(H_sp, Δ)` through `unroll_complex` (`γ = -1`) and `unroll_split` (`γ = +1`).
"""
function unroll_to_tensor_core(H_sp::AbstractMatrix{<:Complex}, Δ::AbstractMatrix{<:Complex})
    H_real_block = unroll_complex(Float64.(real(H_sp)), Float64.(imag(H_sp)))
    Δ_real_block = unroll_complex(Float64.(real(Δ)), Float64.(imag(Δ)))
    return unroll_split(H_real_block, Δ_real_block)
end

"""
    unroll_nambu_rhb(H_sp, Δ)

Exact real `4n × 4n` Nambu–Bogoliubov unrolling of
`H_RHB = [H_sp Δ; -conj(Δ) -conj(H_sp)]` preserving Krein/Hermitian structure.
"""
function unroll_nambu_rhb(H_sp::AbstractMatrix{<:Complex}, Δ::AbstractMatrix{<:Complex})
    H_RHB = [H_sp Δ; -conj(Δ) -conj(H_sp)]
    return unroll_complex(Float64.(real(H_RHB)), Float64.(imag(H_RHB)))
end

"""
    associator_defect(x, y)

Compute the `8 × 8` associative operator defect `L_x L_y - L_{x·y}` on split octonions `𝕆'`.
"""
function associator_defect(x::AbstractVector{Int}, y::AbstractVector{Int})
    length(x) == 8 && length(y) == 8 || throw(DimensionMismatch("Expected length 8 split octonions"))
    Lx = sum(x[i] * Oct.left_mul_operator(i) for i in 1:8)
    Ly = sum(y[i] * Oct.left_mul_operator(i) for i in 1:8)
    xy = Oct.split_oct_mul(x, y)
    Lxy = sum(xy[i] * Oct.left_mul_operator(i) for i in 1:8)
    return Lx * Ly - Lxy
end

"""
    compile_and_ozaki_mul(A, B; backend=:cpu_ozaki2, num_moduli=16)

Compile complex matrices `A, B` via `unroll_complex` and multiply in real arithmetic
using `OzakiIterativeDrazin.ozaki_matmul`.
"""
function compile_and_ozaki_mul(A::AbstractMatrix{<:Complex}, B::AbstractMatrix{<:Complex};
                               backend::Symbol=:cpu_ozaki2, num_moduli::Int=16)
    A_u = unroll_complex(Float64.(real(A)), Float64.(imag(A)))
    B_u = unroll_complex(Float64.(real(B)), Float64.(imag(B)))
    C_u = Ozaki.ozaki_matmul(A_u, B_u; backend=backend, num_moduli=num_moduli)
    m, n = size(A, 1), size(B, 2)
    return complex.(C_u[1:m, 1:n], C_u[(m + 1):(2m), 1:n])
end

end # module
