module HeteroDispatchGB10

using LinearAlgebra
using CUDA

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

export LIBX925, x925_fp64!, hetero_dgemm!, hetero_dgemm_resident!, cayley_tdhf_step_hetero!, dikin_cayley_step_hetero!

const LIBX925 = joinpath(@__DIR__, "libx925_ozaki_gemm.so")

@inline function x925_fp64!(C::Matrix{Float64}, A::Matrix{Float64}, B::Matrix{Float64})
    ccall(
        (:x925_dgemm_fp64, LIBX925), Cvoid,
        (Cint, Cint, Cint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
        size(A, 1), size(B, 2), size(A, 2), A, B, C
    )
    return C
end

"""
    hetero_dgemm!(C, A, B; crossover=256, num_moduli=16) -> Symbol

Dispatches dense DGEMM across the Grace Cortex-X925 CPU (`<= crossover`) and
GB10 Blackwell Tensor Cores via Ozaki-II INT8 CRT (`> crossover`), returning
`:x925_fp64` or `:gb10_ozaki2`.
"""
function hetero_dgemm!(
    C::Matrix{Float64},
    A::Matrix{Float64},
    B::Matrix{Float64};
    crossover::Int = 256,
    num_moduli::Int = 16,
)::Symbol
    nmax = max(size(A, 1), size(B, 2), size(A, 2))
    if nmax <= crossover || !Ozaki2CRT.has_gb10_ozaki2()
        x925_fp64!(C, A, B)
        return :x925_fp64
    else
        dA = CuMatrix{Float64}(A)
        dB = CuMatrix{Float64}(B)
        dC = CUDA.zeros(Float64, size(A, 1), size(B, 2))
        Ozaki2CRT.crt_dgemm!(dC, dA, dB; num_moduli = num_moduli)
        CUDA.synchronize()
        copyto!(C, dC)
        return :gb10_ozaki2
    end
end

"""
    hetero_dgemm_resident!(dC, dA, dB, C, A, B; crossover=256, num_moduli=16) -> Symbol

Zero-copy persistent-resident dispatcher: keeps `N <= crossover` on host
`X925_FP64` and `N > crossover` resident on GB10 GPU `Ozaki2CRT`.
"""
function hetero_dgemm_resident!(
    dC::Union{Nothing, CuMatrix{Float64}},
    dA::Union{Nothing, CuMatrix{Float64}},
    dB::Union{Nothing, CuMatrix{Float64}},
    C::Matrix{Float64},
    A::Matrix{Float64},
    B::Matrix{Float64};
    crossover::Int = 256,
    num_moduli::Int = 16,
)::Symbol
    nmax = max(size(A, 1), size(B, 2), size(A, 2))
    if nmax <= crossover || dC === nothing || !Ozaki2CRT.has_gb10_ozaki2()
        x925_fp64!(C, A, B)
        return :x925_fp64
    else
        Ozaki2CRT.crt_dgemm!(dC, dA, dB; num_moduli = num_moduli)
        return :gb10_ozaki2
    end
end

"""
    cayley_tdhf_step_hetero!(R_next, R, H_dbl, J_dbl, dt; backend=:hetero, crossover=256, ws=nothing)

Executes a 4th-order `[2/2]` Pade-Cayley unitary TDHF step on a doubled-real
Krein space (`n = 2M`): `A = dt * (J_dbl * H_dbl)` (`A' = -A`),
`U = (I - A/2 + A^2/12) * inv(I + A/2 + A^2/12)`, `R_next = U * R * U'`.
"""
function cayley_tdhf_step_hetero!(
    R_next::Matrix{Float64},
    R::Matrix{Float64},
    H_dbl::Matrix{Float64},
    J_dbl::Matrix{Float64},
    dt::Float64;
    backend::Symbol = :hetero,
    crossover::Int = 256,
    ws = nothing,
)
    n = size(R, 1)
    use_backend = if backend == :hetero
        (n <= crossover || !Ozaki2CRT.has_gb10_ozaki2()) ? :x925_fp64 : :gb10_ozaki2
    else
        backend
    end

    if ws === nothing
        ws = (
            HR = Matrix{Float64}(undef, n, n),
            RH = Matrix{Float64}(undef, n, n),
            A  = Matrix{Float64}(undef, n, n),
            A2 = Matrix{Float64}(undef, n, n),
            Np = Matrix{Float64}(undef, n, n),
            Dp = Matrix{Float64}(undef, n, n),
            U  = Matrix{Float64}(undef, n, n),
            UR = Matrix{Float64}(undef, n, n),
        )
    end

    gemm_fn! = if use_backend == :openblas
        (C, A, B) -> mul!(C, A, B)
    elseif use_backend == :x925_fp64
        (C, A, B) -> x925_fp64!(C, A, B)
    elseif use_backend == :gb10_ozaki2
        if hasproperty(ws, :dA)
            (C, A, B) -> begin
                copyto!(ws.dA, A); copyto!(ws.dB, B)
                Ozaki2CRT.crt_dgemm!(ws.dC, ws.dA, ws.dB; num_moduli = 16)
                CUDA.synchronize()
                copyto!(C, ws.dC)
            end
        else
            (C, A, B) -> hetero_dgemm!(C, A, B; crossover = 0, num_moduli = 16)
        end
    else
        error("Unknown backend: $backend")
    end

    gemm_fn!(ws.HR, J_dbl, H_dbl)
    @. ws.A = 0.5 * dt * (ws.HR - transpose(ws.HR))
    gemm_fn!(ws.A2, ws.A, ws.A)

    @inbounds for j in 1:n, i in 1:n
        a = ws.A[i, j]
        a2 = ws.A2[i, j]
        d = (i == j ? 1.0 : 0.0)
        ws.Np[i, j] = d - 0.5 * a + (1.0 / 12.0) * a2
        ws.Dp[i, j] = d + 0.5 * a + (1.0 / 12.0) * a2
    end

    Ut = lu!(transpose(ws.Dp)) \ transpose(ws.Np)
    @. ws.U = transpose(Ut)

    gemm_fn!(ws.UR, ws.U, R)
    gemm_fn!(R_next, ws.UR, collect(transpose(ws.U)))
    @. R_next = 0.5 * (R_next + transpose(R_next))
    return use_backend
end

"""
    dikin_cayley_step_hetero!(R_next, R, H, eta; backend=:hetero, crossover=256, ws=nothing)

Executes a Krein-unitary Cayley double-bracket step `A = eta * [H, R]` (`A' = -A`)
for dissipative SCF energy descent preserving `R^2 = R`.
"""
function dikin_cayley_step_hetero!(
    R_next::Matrix{Float64},
    R::Matrix{Float64},
    H::Matrix{Float64},
    eta::Float64;
    backend::Symbol = :hetero,
    crossover::Int = 256,
    ws = nothing,
)
    n = size(R, 1)
    use_backend = if backend == :hetero
        (n <= crossover || !Ozaki2CRT.has_gb10_ozaki2()) ? :x925_fp64 : :gb10_ozaki2
    else
        backend
    end

    if ws === nothing
        ws = (
            HR = Matrix{Float64}(undef, n, n),
            RH = Matrix{Float64}(undef, n, n),
            A  = Matrix{Float64}(undef, n, n),
            A2 = Matrix{Float64}(undef, n, n),
            Np = Matrix{Float64}(undef, n, n),
            Dp = Matrix{Float64}(undef, n, n),
            U  = Matrix{Float64}(undef, n, n),
            UR = Matrix{Float64}(undef, n, n),
        )
    end

    gemm_fn! = if use_backend == :openblas
        (C, A, B) -> mul!(C, A, B)
    elseif use_backend == :x925_fp64
        (C, A, B) -> x925_fp64!(C, A, B)
    elseif use_backend == :gb10_ozaki2
        if hasproperty(ws, :dA)
            (C, A, B) -> begin
                copyto!(ws.dA, A); copyto!(ws.dB, B)
                Ozaki2CRT.crt_dgemm!(ws.dC, ws.dA, ws.dB; num_moduli = 16)
                CUDA.synchronize()
                copyto!(C, ws.dC)
            end
        else
            (C, A, B) -> hetero_dgemm!(C, A, B; crossover = 0, num_moduli = 16)
        end
    else
        error("Unknown backend: $backend")
    end

    gemm_fn!(ws.HR, H, R)
    gemm_fn!(ws.RH, R, H)
    @. ws.A = -eta * (ws.HR - ws.RH)
    gemm_fn!(ws.A2, ws.A, ws.A)

    @inbounds for j in 1:n, i in 1:n
        a = ws.A[i, j]
        a2 = ws.A2[i, j]
        d = (i == j ? 1.0 : 0.0)
        ws.Np[i, j] = d - 0.5 * a + (1.0 / 12.0) * a2
        ws.Dp[i, j] = d + 0.5 * a + (1.0 / 12.0) * a2
    end

    Ut = lu!(transpose(ws.Dp)) \ transpose(ws.Np)
    @. ws.U = transpose(Ut)

    gemm_fn!(ws.UR, ws.U, R)
    gemm_fn!(R_next, ws.UR, collect(transpose(ws.U)))
    @. R_next = 0.5 * (R_next + transpose(R_next))
    return use_backend
end

end # module
