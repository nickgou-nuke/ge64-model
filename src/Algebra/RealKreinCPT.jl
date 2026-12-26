# SPDX-License-Identifier: Apache-2.0
module RealKreinCPT

using LinearAlgebra

export doubled_real_embed, doubled_real_J, real_cpt_operator,
       real_cpt_residual, real_antipodal_star_check, real_cayley_cpt_step

"""
    doubled_real_embed(Z::AbstractMatrix{<:Number}) -> Matrix{Float64}

Embed an `n × n` complex matrix `Z = A + i B` into the `2n × 2n` doubled-real
matrix `[A -B; B A]`, replacing scalar `i` with `J = [0 -I; I 0]`.
"""
function doubled_real_embed(Z::AbstractMatrix{<:Number})::Matrix{Float64}
    n = size(Z, 1)
    @assert size(Z, 2) == n
    A = Float64.(real.(Z))
    B = Float64.(imag.(Z))
    M = zeros(Float64, 2 * n, 2 * n)
    M[1:n, 1:n] .= A
    M[1:n, (n + 1):(2 * n)] .= -B
    M[(n + 1):(2 * n), 1:n] .= B
    M[(n + 1):(2 * n), (n + 1):(2 * n)] .= A
    return M
end

"""
    doubled_real_J(n::Int) -> Matrix{Float64}

Return the `2n × 2n` real geometric complex structure `J = [0 -I_n; I_n 0]` (`J^2 = -I`).
"""
function doubled_real_J(n::Int)::Matrix{Float64}
    I_n = Matrix{Float64}(I, n, n)
    J = zeros(Float64, 2 * n, 2 * n)
    J[1:n, (n + 1):(2 * n)] .= -I_n
    J[(n + 1):(2 * n), 1:n] .= I_n
    return J
end

"""
    real_cpt_operator(n::Int, K_sheet::AbstractMatrix{Float64}) -> Matrix{Float64}

Build the `2n × 2n` real orthogonal CPT involution `Θ = diag(K_sheet, -K_sheet)`
in the doubled-real space `(Re, Im)` (`n` = full twin-sheet dimension `2d`),
satisfying `Θ^2 = I` and `Θ * J = -J * Θ`.
"""
function real_cpt_operator(n::Int, K_sheet::AbstractMatrix{Float64})::Matrix{Float64}
    @assert size(K_sheet) == (n, n)
    T = zeros(Float64, 2 * n, 2 * n)
    T[1:n, 1:n] .= K_sheet
    T[(n + 1):(2 * n), (n + 1):(2 * n)] .= -K_sheet
    return T
end

"""
    real_cpt_residual(X_real::AbstractMatrix{Float64}, Theta::AbstractMatrix{Float64}) -> Float64

Bit-exact real commutator residual `||Theta * X_real - X_real * Theta||_F`.
"""
function real_cpt_residual(X_real::AbstractMatrix{Float64}, Theta::AbstractMatrix{Float64})::Float64
    return norm(Theta * X_real - X_real * Theta)
end

"""
    real_antipodal_star_check(xy_plus, xy_minus) -> Float64

Pure real-space `(x, y)` antipodal duality check for Majorana stars:
maps each forward star `(x, y)` to `(-x / (x^2 + y^2), -y / (x^2 + y^2))`
(stereographic `-1 / conj(z)` without complex numbers) and measures the
symmetric Hausdorff matching error against `xy_minus`.
"""
function real_antipodal_star_check(
    xy_plus::AbstractVector{<:Tuple{Real,Real}},
    xy_minus::AbstractVector{<:Tuple{Real,Real}},
)::Float64
    length(xy_plus) == length(xy_minus) || return Inf
    isempty(xy_plus) && return 0.0
    _anti(p) = let r2 = Float64(p[1])^2 + Float64(p[2])^2
        r2 > 0.0 ? (-Float64(p[1]) / r2, -Float64(p[2]) / r2) : (Inf, Inf)
    end
    max_err = 0.0
    for p in xy_plus
        ap = _anti(p)
        d_min = minimum(hypot(Float64(q[1]) - ap[1], Float64(q[2]) - ap[2]) for q in xy_minus)
        max_err = max(max_err, d_min)
    end
    for q in xy_minus
        aq = _anti(q)
        d_min = minimum(hypot(Float64(p[1]) - aq[1], Float64(p[2]) - aq[2]) for p in xy_plus)
        max_err = max(max_err, d_min)
    end
    return max_err
end

"""
    real_cayley_cpt_step(R_real, H_real, Theta; K_sea_real=nothing, tau0=0.1)

Pure `Float64` doubled-real rational Cayley step:
`Omega = R_real * (-H_real) - (-H_real) * R_real` (projected onto `K_sea_real` if given),
`C = (I - tau * Omega) / (I + tau * Omega)`, `R_next = C * R_real * C'`.
"""
function real_cayley_cpt_step(
    R_real::AbstractMatrix{Float64},
    H_real::AbstractMatrix{Float64},
    Theta::AbstractMatrix{Float64};
    K_sea_real::Union{Nothing,AbstractMatrix{Float64}}=nothing,
    tau0::Float64=0.1,
)
    omega = R_real * (-H_real) - (-H_real) * R_real
    if K_sea_real !== nothing
        omega = 0.5 .* (omega + K_sea_real * omega * K_sea_real)
    end
    omega = 0.5 .* (omega - omega')
    tau = tau0 / (1.0 + norm(omega))
    G = tau .* omega
    n = size(R_real, 1)
    I_n = Matrix{Float64}(I, n, n)
    C = (I_n - G) / (I_n + G)
    R_next = C * R_real * C'
    return (
        R_next=R_next,
        C=C,
        omega=omega,
        tau=tau,
        cpt_err=real_cpt_residual(R_next, Theta),
        idem_err=norm(R_next * R_next - R_next),
    )
end

end
