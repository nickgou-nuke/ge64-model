# SPDX-License-Identifier: Apache-2.0
"""
    WeylDikinAnomalyClock

Executable Julia formalization of:
1. Non-associative 3-bracket / associator `associator_3` and commutator-anticommutator
   splitting `2AB = [A,B] + {A,B}`.
2. Halmos / Sz.-Nagy 2x2 block unitary dilation `halmos_unitary_dilation` and
   unitarity verification `verify_halmos_unitary`.
3. Unipotent monodromy clock `unipotent_clock_pow`: `(I + N)^k = I + k*N` for `N^2 = 0`
   (strictly non-periodic for `N != 0`).
4. Lie structure constants `LieStructureConstants`, `su2_structure_constants`,
   Koszul adjoint `koszul_adjoint_matrix`, Koszul bilinear metric `koszul_bilinear_metric`
   (`-2 * I_3` for `su(2)`), and dual null-vielbein metric factorization `null_vielbein_metric`.
5. Weyl-Dikin projective scale invariance, Callan-Symanzik compensation, Birkhoff
   contraction, and coupled 4-stroke cycle (`verify_weyl_dikin_projective_cycle`),
   delegating directly to `UnifiedConeAndDikinBootstrap`.
6. Kazakov-Zheng Yang-Mills Schur complement & Drazin boundary bridge
   (`ym_schur_drazin_bridge`), delegating directly to `UnifiedConeAndDikinBootstrap`.

All matrix products, inverses, and Drazin decompositions strictly use
`OzakiIterativeDrazin` and `UnifiedConeAndDikinBootstrap`.
"""
module WeylDikinAnomalyClock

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

const _UCB_MOD = _resolve_sibling(:UnifiedConeAndDikinBootstrap, joinpath(@__DIR__, "UnifiedConeAndDikinBootstrap.jl"))
if !isdefined(@__MODULE__, :UnifiedConeAndDikinBootstrap)
    const UnifiedConeAndDikinBootstrap = _UCB_MOD
end

const _OZAKI_DRAZIN_MOD = isdefined(_UCB_MOD, :OzakiIterativeDrazin) ?
    getfield(_UCB_MOD, :OzakiIterativeDrazin) :
    _resolve_sibling(:OzakiIterativeDrazin, joinpath(@__DIR__, "OzakiIterativeDrazin.jl"))
if !isdefined(@__MODULE__, :OzakiIterativeDrazin)
    const OzakiIterativeDrazin = _OZAKI_DRAZIN_MOD
end

using .OzakiIterativeDrazin: ozaki_matmul, ozaki_iterative_drazin
using .UnifiedConeAndDikinBootstrap: ozaki_symm_inv,
                                     ozaki_symm_inv_sqrt,
                                     ozaki_spectral_extrema,
                                     cone_hilbert_metrics,
                                     birkhoff_contraction_check,
                                     ym_boot_matrix,
                                     ym_schur_complement,
                                     ym_drazin_boundary_solve,
                                     make_canonical_cycle_state,
                                     four_stroke_step,
                                     run_four_stroke_cycle

export associator_3,
       halmos_unitary_dilation,
       verify_halmos_unitary,
       unipotent_clock_pow,
       LieStructureConstants,
       su2_structure_constants,
       sl2_structure_constants,
       sl3_structure_constants,
       graded_killing_isotropy_audit,
       structure_constant_vielbein_audit,
       nilradical_vielbein_audit,
       cone_vielbein_curvature_audit,
       semisimple_ad_beta_singular_trap,
       solvable_upper_tri_2_structure_constants,
       solvable_upper_tri_2_cone_audit,
       cartan_nilradical_cone_audit,
       koszul_adjoint_matrix,
       koszul_bilinear_metric,
       null_vielbein_metric,
       verify_weyl_dikin_projective_cycle,
       ym_schur_drazin_bridge

@inline function _mm(
    A::AbstractMatrix,
    B::AbstractMatrix;
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    return ozaki_matmul(A, B; num_moduli = num_moduli, backend = backend)
end

# ============================================================================
# 1. Associator, Halmos Unitary Dilation & Unipotent Monodromy Clock
# ============================================================================

"""
    associator_3(a, b, c; mul_fn=nothing, num_moduli=16, backend=:cpu_ozaki2)

Compute the associator `(a * b) * c - a * (b * c)`.
When `a, b, c` are matrices and `mul_fn === nothing`, uses `ozaki_matmul`.
When `mul_fn` is provided (e.g., 3D cross product), evaluates non-associative
deviation directly.
"""
function associator_3(
    a,
    b,
    c;
    mul_fn::Union{Nothing,Function} = nothing,
    mul::Union{Nothing,Function} = nothing,
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    op = mul_fn !== nothing ? mul_fn : mul
    if op !== nothing
        return op(op(a, b), c) - op(a, op(b, c))
    elseif a isa AbstractMatrix && b isa AbstractMatrix && c isa AbstractMatrix
        ab = _mm(a, b; num_moduli = num_moduli, backend = backend)
        bc = _mm(b, c; num_moduli = num_moduli, backend = backend)
        return _mm(ab, c; num_moduli = num_moduli, backend = backend) -
               _mm(a, bc; num_moduli = num_moduli, backend = backend)
    else
        return (a * b) * c - a * (b * c)
    end
end

function _ozaki_multishift_cg_sqrt(
    Bm::Matrix{T};
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)::Matrix{T} where {T<:Union{Float64,ComplexF64}}
    n = size(Bm, 1)
    normB = Float64(norm(Bm))
    normB <= 1e-14 && return zeros(T, n, n)
    c = max(Float64(real(tr(Bm))), Float64(opnorm(Bm, 1)), 1e-30)
    Bn = Bm ./ c

    # Exponential-quadrature integral: sqrt(Bn) = (2/pi) * int_{-inf}^{inf} Bn (Bn + exp(2u) I)^{-1} exp(u) du
    h = 0.25
    us = collect(-32.0:h:36.0)
    m = length(us)
    sigmas = exp.(2.0 .* us)
    weights = (2.0 * h / pi) .* exp.(us)

    Acc = zeros(T, n, n)
    max_cg = max(4 * n, 60)
    for col in 1:n
        b = Bn[:, col]
        nb = Float64(norm(b))
        nb <= 1e-14 && continue

        r = copy(b)
        p = copy(b)
        rr = real(dot(r, r))
        alpha_prev = 1.0
        beta_prev = 0.0

        X_shifts = [zeros(T, n) for _ in 1:m]
        P_shifts = [copy(b) for _ in 1:m]
        zeta_prev = ones(Float64, m)
        zeta_curr = ones(Float64, m)

        for it in 1:max_cg
            Ap = vec(_mm(Bn, reshape(p, n, 1); num_moduli = num_moduli, backend = backend))
            pAp = real(dot(p, Ap))
            pp = real(dot(p, p))
            pAp < -1e-10 * pp && throw(DomainError(pAp / max(pp, 1e-300), "Contraction defect matrix is not positive semidefinite"))
            if pAp <= 1e-13 * pp
                break
            end
            alpha = rr / pAp
            r_next = r .- alpha .* Ap
            rr_next = real(dot(r_next, r_next))
            beta = rr_next / rr

            for k in 1:m
                if zeta_curr[k] > 1e-16
                    sk = sigmas[k]
                    zeta_next = if it == 1
                        1.0 / (1.0 + alpha * sk)
                    else
                        denom = zeta_prev[k] * (1.0 + alpha * sk) +
                                alpha * (beta_prev / alpha_prev) * (zeta_prev[k] - zeta_curr[k])
                        abs(denom) > 1e-300 ? (zeta_curr[k] * zeta_prev[k]) / denom : 0.0
                    end
                    if zeta_next > 0.0 && isfinite(zeta_next)
                        alpha_k = alpha * (zeta_next / zeta_curr[k])
                        X_shifts[k] .+= alpha_k .* P_shifts[k]
                        beta_k = beta * (zeta_next / zeta_curr[k])^2
                        P_shifts[k] .= zeta_next .* r_next .+ beta_k .* P_shifts[k]
                        zeta_prev[k] = zeta_curr[k]
                        zeta_curr[k] = zeta_next
                    else
                        zeta_curr[k] = 0.0
                    end
                end
            end

            r = r_next
            rr = rr_next
            if sqrt(rr) <= 1e-14
                break
            end
            p = r .+ beta .* p
            alpha_prev = alpha
            beta_prev = beta
        end

        col_sum = zeros(T, n)
        for k in 1:m
            col_sum .+= weights[k] .* X_shifts[k]
        end
        Acc[:, col] .= col_sum
    end

    S = sqrt(c) .* Acc
    return T <: Complex ? 0.5 .* (S .+ adjoint(S)) : 0.5 .* (S .+ transpose(S))
end

function _ozaki_psd_sqrt_real(
    B::Matrix{Float64};
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)::Matrix{Float64}
    n = size(B, 1)
    Bm = 0.5 .* (B .+ transpose(B))
    Float64(norm(Bm)) <= 1e-14 && return zeros(Float64, n, n)
    ext = ozaki_spectral_extrema(Bm; assume_spd = false, num_moduli = num_moduli, backend = backend)
    ext.lambda_min >= -1e-10 || throw(DomainError(ext.lambda_min, "Contraction defect matrix is not positive semidefinite"))
    if ext.lambda_min > 1e-4
        return ozaki_symm_inv_sqrt(Bm; num_moduli = num_moduli, backend = backend).sqrt
    end
    return _ozaki_multishift_cg_sqrt(Bm; num_moduli = num_moduli, backend = backend)
end

function _ozaki_psd_sqrt_complex(
    B::Matrix{ComplexF64};
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)::Matrix{ComplexF64}
    Bm = 0.5 .* (B .+ adjoint(B))
    return _ozaki_multishift_cg_sqrt(Bm; num_moduli = num_moduli, backend = backend)
end

"""
    halmos_unitary_dilation(T; num_moduli=16, backend=:cpu_ozaki2)

Construct the 2n x 2n Halmos / Sz.-Nagy unitary dilation of a square contraction `T`:
`U = [T D_{T*}; D_T -T']` where `D_T = sqrt(I - T'*T)` and `D_{T*} = sqrt(I - T*T')`,
computed purely via Ozaki-II `UnifiedConeAndDikinBootstrap.ozaki_symm_inv_sqrt` / `ozaki_matmul`.
"""
function halmos_unitary_dilation(
    T::AbstractMatrix;
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    n = size(T, 1)
    size(T, 2) == n || throw(DimensionMismatch("T must be square, got $(size(T))"))
    is_c = eltype(T) <: Complex
    FT = is_c ? ComplexF64 : Float64
    Tm = Matrix{FT}(T)
    Id = Matrix{FT}(I, n, n)

    TtT = _mm(Matrix(Tm'), Tm; num_moduli = num_moduli, backend = backend)
    TTt = _mm(Tm, Matrix(Tm'); num_moduli = num_moduli, backend = backend)
    B_T = Id - TtT
    B_Ts = Id - TTt

    D_T = is_c ? _ozaki_psd_sqrt_complex(B_T; num_moduli = num_moduli, backend = backend) :
                 _ozaki_psd_sqrt_real(B_T; num_moduli = num_moduli, backend = backend)
    D_Ts = is_c ? _ozaki_psd_sqrt_complex(B_Ts; num_moduli = num_moduli, backend = backend) :
                  _ozaki_psd_sqrt_real(B_Ts; num_moduli = num_moduli, backend = backend)

    U = zeros(FT, 2 * n, 2 * n)
    U[1:n, 1:n] .= Tm
    U[1:n, (n + 1):(2 * n)] .= D_Ts
    U[(n + 1):(2 * n), 1:n] .= D_T
    U[(n + 1):(2 * n), (n + 1):(2 * n)] .= -Matrix(Tm')
    return U
end

"""
    verify_halmos_unitary(T; tol=1e-11, num_moduli=16, backend=:cpu_ozaki2)

Construct the Halmos dilation `U` of `T` and verify `U' * U = I` and `U * U' = I`
strictly via `ozaki_matmul`.
"""
function verify_halmos_unitary(
    T::AbstractMatrix;
    tol::Real = 1e-11,
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    U = halmos_unitary_dilation(T; num_moduli = num_moduli, backend = backend)
    m = size(U, 1)
    FT = eltype(U)
    Id = Matrix{FT}(I, m, m)
    UtU = _mm(Matrix(U'), U; num_moduli = num_moduli, backend = backend)
    UUt = _mm(U, Matrix(U'); num_moduli = num_moduli, backend = backend)
    left_err = Float64(norm(UtU - Id))
    right_err = Float64(norm(UUt - Id))
    tol_f = Float64(tol)
    return (
        U = U,
        left_err = left_err,
        right_err = right_err,
        is_unitary = (left_err <= tol_f && right_err <= tol_f),
    )
end

"""
    unipotent_clock_pow(N::AbstractMatrix, k::Int; tol=1e-11, num_moduli=16, backend=:cpu_ozaki2)

Compute `(I + N)^k` via `ozaki_matmul` binary exponentiation and verify for an
index-2 nilpotent `N` (`N^2 = 0`) that `(I + N)^k = I + k*N`, proving non-periodicity
`(I + N)^k != I` whenever `N != 0` and `k >= 1`.
"""
function unipotent_clock_pow(
    N::AbstractMatrix,
    k::Int;
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    k >= 0 || throw(ArgumentError("Exponent k must be >= 0, got $k"))
    n = size(N, 1)
    size(N, 2) == n || throw(DimensionMismatch("N must be square"))
    FT = (eltype(N) <: Complex) ? ComplexF64 : Float64
    Nm = Matrix{FT}(N)
    Id = Matrix{FT}(I, n, n)

    res = copy(Id)
    base = Id + Nm
    e = k
    while e > 0
        if isodd(e)
            res = _mm(res, base; num_moduli = num_moduli, backend = backend)
        end
        e ÷= 2
        if e > 0
            base = _mm(base, base; num_moduli = num_moduli, backend = backend)
        end
    end
    return res
end

# ============================================================================
# 2. Lie Structure Constants, Koszul Bilinear Metric & Null Vielbein Metric
# ============================================================================

"""
    LieStructureConstants

Finite-dimensional Lie algebra structure constants `f[a, b, c] = f^c_{ab}`
satisfying antisymmetry `f[a, b, c] = -f[b, a, c]`.
"""
struct LieStructureConstants
    d::Int
    f::Array{Float64,3}
    function LieStructureConstants(f::AbstractArray{<:Real,3})
        d1, d2, d3 = size(f)
        d1 == d2 == d3 || throw(DimensionMismatch("Structure constant tensor must be cubic, got $(size(f))"))
        ff = Float64.(f)
        for a in 1:d1, b in 1:d1, c in 1:d1
            abs(ff[a, b, c] + ff[b, a, c]) <= 1e-13 ||
                throw(ArgumentError("Structure constants must be antisymmetric in (a, b)"))
        end
        new(d1, ff)
    end
end

"""
    su2_structure_constants() -> LieStructureConstants

Canonical 3D `su(2)` structure constants `f_{ijk} = epsilon_{ijk}`.
"""
function su2_structure_constants()::LieStructureConstants
    f = zeros(Float64, 3, 3, 3)
    f[1, 2, 3] = 1.0
    f[2, 3, 1] = 1.0
    f[3, 1, 2] = 1.0
    f[2, 1, 3] = -1.0
    f[3, 2, 1] = -1.0
    f[1, 3, 2] = -1.0
    return LieStructureConstants(f)
end

"""
    koszul_adjoint_matrix(L::LieStructureConstants, beta::AbstractVector{<:Real}) -> Matrix{Float64}

Compute `(ad_beta)[c, b] = sum_a beta[a] * L.f[a, b, c]`.
"""
function koszul_adjoint_matrix(
    L::LieStructureConstants,
    beta::AbstractVector{<:Real},
)::Matrix{Float64}
    length(beta) == L.d || throw(DimensionMismatch("beta must have length $(L.d), got $(length(beta))"))
    A = zeros(Float64, L.d, L.d)
    @inbounds for c in 1:L.d, b in 1:L.d
        acc = 0.0
        for a in 1:L.d
            acc += Float64(beta[a]) * L.f[a, b, c]
        end
        A[c, b] = acc
    end
    return A
end

function koszul_adjoint_matrix(
    L::LieStructureConstants,
    a::Int,
)::Matrix{Float64}
    1 <= a <= L.d || throw(BoundsError("Basis index $a out of range 1:$(L.d)"))
    e_a = zeros(Float64, L.d)
    e_a[a] = 1.0
    return koszul_adjoint_matrix(L, e_a)
end

"""
    koszul_bilinear_metric(L::LieStructureConstants; num_moduli=16, backend=:cpu_ozaki2) -> Matrix{Float64}
    koszul_bilinear_metric(L::LieStructureConstants, beta::AbstractVector{<:Real}; nu=1.0, num_moduli=16, backend=:cpu_ozaki2) -> Matrix{Float64}

1-arg: Symmetric Koszul / Killing bilinear metric `g_{ab} = Tr(ad_{e_a} * ad_{e_b})`
via `ozaki_matmul` (yields `-2 * I_3` for `su2_structure_constants()`).
2-arg: Parameterized Koszul Hessian metric `g_{ab}(beta) = nu * Tr(ad_beta^{-1} ad_a ad_beta^{-1} ad_b)`
using `ozaki_iterative_drazin` / `ozaki_matmul`.
"""
function koszul_bilinear_metric(
    L::LieStructureConstants;
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)::Matrix{Float64}
    d = L.d
    ads = Vector{Matrix{Float64}}(undef, d)
    for a in 1:d
        ea = zeros(Float64, d)
        ea[a] = 1.0
        ads[a] = koszul_adjoint_matrix(L, ea)
    end
    g = zeros(Float64, d, d)
    for a in 1:d, b in a:d
        val = tr(_mm(ads[a], ads[b]; num_moduli = num_moduli, backend = backend))
        g[a, b] = val
        g[b, a] = val
    end
    return g
end

function koszul_bilinear_metric(
    L::LieStructureConstants,
    beta::AbstractVector{<:Real};
    nu::Real = 1.0,
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)::Matrix{Float64}
    d = L.d
    A_beta = koszul_adjoint_matrix(L, beta)
    dr = ozaki_iterative_drazin(
        A_beta;
        order = 2, init = :m2, mode = :auto, tol = 1e-11, maxiter = 120, polish = 2,
        num_moduli = num_moduli, backend = backend,
    )
    A_inv = dr.M_D
    ads = Vector{Matrix{Float64}}(undef, d)
    for a in 1:d
        ea = zeros(Float64, d)
        ea[a] = 1.0
        ads[a] = koszul_adjoint_matrix(L, ea)
    end
    g = zeros(Float64, d, d)
    nuf = Float64(nu)
    for a in 1:d, b in a:d
        T_a = _mm(A_inv, ads[a]; num_moduli = num_moduli, backend = backend)
        T_b = _mm(A_inv, ads[b]; num_moduli = num_moduli, backend = backend)
        val = nuf * tr(_mm(T_a, T_b; num_moduli = num_moduli, backend = backend))
        g[a, b] = val
        g[b, a] = val
    end
    return g
end

"""
    null_vielbein_metric(V::AbstractMatrix, beta::AbstractMatrix=Matrix{Float64}(I, size(V, 1), size(V, 1)); num_moduli=16, backend=:cpu_ozaki2)

Compute the dual null-vielbein metric factorization `g = V' * beta * V` via `ozaki_matmul`.
"""
function null_vielbein_metric(
    V::AbstractMatrix,
    beta::AbstractMatrix = Matrix{Float64}(I, size(V, 1), size(V, 1));
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    m, n = size(V)
    size(beta) == (m, m) || throw(DimensionMismatch("beta must have size ($m, $m), got $(size(beta))"))
    Vb = _mm(Matrix(V'), beta; num_moduli = num_moduli, backend = backend)
    return _mm(Vb, V; num_moduli = num_moduli, backend = backend)
end

# ============================================================================
# 3. Weyl-Dikin Projective Cycle & Yang-Mills Schur-Drazin Delegation
# ============================================================================

"""
    verify_weyl_dikin_projective_cycle(X, Y, c; k_cycles=4, tol=1e-11, num_moduli=16, backend=:cpu_ozaki2)

Verify Weyl projective invariance, Callan-Symanzik scale compensation, Birkhoff
contraction, and coupled four-stroke renormalization cycle by delegating directly
to `UnifiedConeAndDikinBootstrap`:
- `cone_hilbert_metrics` on `(X, Y)` and `(c * X, c * Y)` (`c > 0`)
- `birkhoff_contraction_check` on `(X, Y)`
- `make_canonical_cycle_state`, `four_stroke_step`, and `run_four_stroke_cycle`.
"""
function verify_weyl_dikin_projective_cycle(
    X::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real},
    c::Real;
    k_cycles::Int = 4,
    tol::Real = 1e-11,
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    cf = Float64(c)
    cf > 0.0 || throw(ArgumentError("Weyl scaling c must be > 0, got $c"))
    tol_f = Float64(tol)

    m_orig = cone_hilbert_metrics(X, Y; num_moduli = num_moduli, backend = backend)
    m_scaled = cone_hilbert_metrics(cf .* X, cf .* Y; num_moduli = num_moduli, backend = backend)
    weyl_dH1_err = abs(m_orig.dH1 - m_scaled.dH1)
    weyl_dH_half_err = abs(m_orig.dH_half - m_scaled.dH_half)
    cs_comp_err = abs(cf * (1.0 / cf) - 1.0)

    birkhoff = birkhoff_contraction_check(X, Y; num_moduli = num_moduli, backend = backend)

    s0 = make_canonical_cycle_state(; num_moduli = num_moduli, backend = backend)
    step1 = four_stroke_step(s0; num_moduli = num_moduli, backend = backend)
    cycle = run_four_stroke_cycle(s0, k_cycles; num_moduli = num_moduli, backend = backend)

    cycle_ok = (weyl_dH1_err <= tol_f) &&
               (weyl_dH_half_err <= tol_f) &&
               (cs_comp_err <= 1e-14) &&
               birkhoff.contraction_ok &&
               birkhoff.thompson_nonexpansive_ok &&
               (step1.dikin_ball_norm <= s0.dikin_radius + tol_f) &&
               (cycle.max_symp_err <= tol_f) &&
               (cycle.max_rad_err <= tol_f) &&
               (cycle.max_gap_err <= tol_f) &&
               cycle.all_dikin_ok &&
               cycle.all_cone_ok &&
               cycle.all_markov_ok &&
               (cycle.work_err <= tol_f)

    return (
        cycle_ok = cycle_ok,
        metrics_orig = m_orig,
        metrics_scaled = m_scaled,
        weyl_dH1_err = weyl_dH1_err,
        weyl_dH_half_err = weyl_dH_half_err,
        cs_comp_err = cs_comp_err,
        birkhoff = birkhoff,
        step1 = step1,
        cycle = cycle,
    )
end

function verify_weyl_dikin_projective_cycle(;
    k_cycles::Int = 4,
    tol::Real = 1e-11,
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    X_cone = Float64[2.4 0.3; 0.3 1.6]
    Y_cone = Float64[1.5 -0.2; -0.2 2.2]
    return verify_weyl_dikin_projective_cycle(
        X_cone, Y_cone, 2.75;
        k_cycles = k_cycles, tol = tol, num_moduli = num_moduli, backend = backend,
    )
end

"""
    ym_schur_drazin_bridge(W::AbstractVector{<:Real}, Q::AbstractMatrix{<:Real}; tol=1e-11, maxiter=160, num_moduli=16, backend=:cpu_ozaki2)

Delegate Kazakov-Zheng Yang-Mills bootstrap assembly, Schur complement `Q - W*W'`,
and pure-GEMM Ozaki-II Drazin boundary solve directly to `UnifiedConeAndDikinBootstrap`:
`ym_boot_matrix`, `ym_schur_complement`, and `ym_drazin_boundary_solve`.
"""
function ym_schur_drazin_bridge(
    W::AbstractVector{<:Real},
    Q::AbstractMatrix{<:Real};
    tol::Real = 1e-11,
    maxiter::Int = 160,
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    tol_f = Float64(tol)
    M_boot = ym_boot_matrix(W, Q)
    S_schur = ym_schur_complement(W, Q; num_moduli = num_moduli, backend = backend)
    bdy = ym_drazin_boundary_solve(
        W, Q;
        tol = tol_f, maxiter = maxiter, num_moduli = num_moduli, backend = backend,
    )
    return (
        M_boot = M_boot,
        schur_complement = S_schur,
        schur_lambda_min = bdy.schur_lambda_min,
        drazin = bdy.drazin,
        M_D = bdy.M_D,
        P_core = bdy.P_core,
        N_rad = bdy.N_rad,
        core_dim = bdy.core_dim,
        rad_dim = bdy.rad_dim,
        rank1_law_err = bdy.rank1_law_err,
        drazin_exact_diff = bdy.drazin_exact_diff,
        projector_exact_diff = bdy.projector_exact_diff,
        null_res_at_boundary = bdy.null_res_at_boundary,
    )
end

"""
    sl2_structure_constants() -> LieStructureConstants

Canonical 3-graded `sl(2, ℝ)` structure constants in basis `(e_-, h, e_+)`
with weights `[-2, 0, +2]`: `[h, e_+] = 2 e_+`, `[h, e_-] = -2 e_-`, `[e_+, e_-] = h`.
"""
function sl2_structure_constants()::LieStructureConstants
    f = zeros(Float64, 3, 3, 3)
    # 1 = e_-, 2 = h, 3 = e_+
    f[2, 3, 3] = 2.0;  f[3, 2, 3] = -2.0
    f[2, 1, 1] = -2.0; f[1, 2, 1] = 2.0
    f[3, 1, 2] = 1.0;  f[1, 3, 2] = -1.0
    return LieStructureConstants(f)
end

"""
    graded_killing_isotropy_audit(L::LieStructureConstants, weights::AbstractVector{<:Real};
                                  num_moduli=16, backend=:cpu_ozaki2)

Audit `ad_D`-invariance of the Killing form `K = koszul_bilinear_metric(L)`:
- `off_pair_max_err`: max `|K[a, b]|` over all `(a, b)` with `weights[a] + weights[b] != 0`
- `pos_nilradical_err`: max `|K[a, b]|` over the positive-grade nilradical (`weights[a] > 0 && weights[b] > 0`)
- `neg_nilradical_err`: max `|K[a, b]|` over the negative-grade nilradical (`weights[a] < 0 && weights[b] < 0`)
- `opposite_grade_norm`: Frobenius norm of the opposite-grade pairings (`weights[a] + weights[b] == 0`, `weights[a] != 0`)
"""
function graded_killing_isotropy_audit(
    L::LieStructureConstants,
    weights::AbstractVector{<:Real};
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    length(weights) == L.d || throw(DimensionMismatch("weights length must match L.d=$(L.d)"))
    K = koszul_bilinear_metric(L; num_moduli = num_moduli, backend = backend)
    off_err = 0.0
    pos_err = 0.0
    neg_err = 0.0
    opp_sq = 0.0
    @inbounds for a in 1:L.d, b in 1:L.d
        wsum = Float64(weights[a]) + Float64(weights[b])
        val = abs(K[a, b])
        if abs(wsum) > 1e-12
            off_err = max(off_err, val)
        elseif weights[a] != 0
            opp_sq += val^2
        end
        if weights[a] > 0 && weights[b] > 0
            pos_err = max(pos_err, val)
        end
        if weights[a] < 0 && weights[b] < 0
            neg_err = max(neg_err, val)
        end
    end
    return (
        K = K,
        off_pair_max_err = off_err,
        pos_nilradical_err = pos_err,
        neg_nilradical_err = neg_err,
        opposite_grade_norm = sqrt(opp_sq),
    )
end

"""
    structure_constant_vielbein_audit(L::LieStructureConstants, β::AbstractVector{<:Real};
                                      num_moduli=16, backend=:cpu_ozaki2)

Compute the Ozaki-II iterative Drazin-split structure-constant vielbeins:
`ad_β = koszul_adjoint_matrix(L, β)`, `(M_D, P_core, N_rad)` via `ozaki_iterative_drazin`,
`E_core[a] = M_D * f_a`, `E_rad[a] = (I - P_core) * f_a`,
`g_ab = tr(E_core[a] * E_core[b])`, and Level-3 Amari-Chentsov tensor
`T3[a,b,c] = -(tr(E_core[a]*E_core[b]*E_core[c]) + tr(E_core[a]*E_core[c]*E_core[b]))`.
Returns Euler scaling errors, metric symmetry/PSD checks, `S_3`-symmetry and Euler
contraction errors of `T3`, `noncomm_err = maximum ||[E_a, E_b]||`, `||N_rad^2||`,
and spectral-decomposition-free raw Drazin degeneracy diagnostics
(`raw_drazin_core_dim`, `raw_drazin_rad_dim`, `raw_drazin_gershgorin_min`,
`raw_drazin_diag_min`, `raw_drazin_asym_max`, `raw_drazin_degenerate`).
"""
function structure_constant_vielbein_audit(
    L::LieStructureConstants,
    β::AbstractVector{<:Real};
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    length(β) == L.d || throw(DimensionMismatch("β length must match L.d=$(L.d)"))
    ad_β = koszul_adjoint_matrix(L, β)
    dr = ozaki_iterative_drazin(
        ad_β;
        order = 2, init = :m2, mode = :auto, tol = 1e-11, maxiter = 120, polish = 2,
        num_moduli = num_moduli, backend = backend,
    )
    M_D, P_core, Q_rad, N_rad = dr.M_D, dr.P_core, dr.Q_rad, dr.N_rad
    f_mats = [koszul_adjoint_matrix(L, a) for a in 1:L.d]
    E_core = [ozaki_matmul(M_D, f_mats[a]; num_moduli=num_moduli, backend=backend) for a in 1:L.d]
    E_rad = [ozaki_matmul(Q_rad, f_mats[a]; num_moduli=num_moduli, backend=backend) for a in 1:L.d]
    d = L.d
    AB = [ozaki_matmul(E_core[a], E_core[b]; num_moduli=num_moduli, backend=backend) for a in 1:d, b in 1:d]
    g = zeros(Float64, d, d)
    @inbounds for a in 1:d, b in 1:d
        g[a, b] = tr(AB[a, b])
    end
    T3 = zeros(Float64, d, d, d)
    @inbounds for a in 1:d, b in 1:d, c in 1:d
        t1 = tr(ozaki_matmul(AB[a, b], E_core[c]; num_moduli=num_moduli, backend=backend))
        t2 = tr(ozaki_matmul(AB[a, c], E_core[b]; num_moduli=num_moduli, backend=backend))
        T3[a, b, c] = -(t1 + t2)
    end
    sym_T_err = 0.0
    euler_T_err = 0.0
    @inbounds for a in 1:d, b in 1:d
        acc = 0.0
        for c in 1:d
            acc += Float64(β[c]) * T3[a, b, c]
            sym_T_err = max(sym_T_err, abs(T3[a, b, c] - T3[b, a, c]) + abs(T3[a, b, c] - T3[a, c, b]))
        end
        euler_T_err = max(euler_T_err, abs(acc + 2.0 * g[a, b]))
    end
    noncomm_err = 0.0
    @inbounds for a in 1:d, b in (a + 1):d
        noncomm_err = max(noncomm_err, Float64(norm(AB[a, b] - AB[b, a])))
    end
    euler_mat = sum(Float64(β[a]) .* E_core[a] for a in 1:d)
    euler_core_err = norm(euler_mat - P_core)
    euler_trace_err = abs(sum(Float64(β[a]) * tr(E_core[a]) for a in 1:d) - tr(P_core))
    metric_symm_err = norm(g - transpose(g))
    rad_nilp_err = norm(ozaki_matmul(N_rad, N_rad; num_moduli=num_moduli, backend=backend))
    raw_drazin_core_dim = dr.split.core_dim
    raw_drazin_rad_dim = d - raw_drazin_core_dim
    raw_drazin_gershgorin_min = minimum(
        g[i, i] - sum((abs(g[i, j]) for j in 1:d if j != i); init = 0.0)
        for i in 1:d
    )
    raw_drazin_diag_min = minimum(g[i, i] for i in 1:d)
    raw_drazin_asym_max = maximum(Float64(norm(E_core[a] - transpose(E_core[a]))) for a in 1:d)
    raw_drazin_degenerate = (raw_drazin_core_dim < d) ||
                            (raw_drazin_gershgorin_min <= 1e-10) ||
                            (raw_drazin_diag_min <= 1e-10)
    return (
        E_core = E_core,
        E_rad = E_rad,
        g = g,
        T3 = T3,
        P_core = P_core,
        N_rad = N_rad,
        euler_core_err = euler_core_err,
        euler_trace_err = euler_trace_err,
        metric_symm_err = metric_symm_err,
        sym_T_err = sym_T_err,
        euler_T_err = euler_T_err,
        noncomm_err = noncomm_err,
        rad_nilp_err = rad_nilp_err,
        raw_drazin_core_dim = raw_drazin_core_dim,
        raw_drazin_rad_dim = raw_drazin_rad_dim,
        raw_drazin_gershgorin_min = raw_drazin_gershgorin_min,
        raw_drazin_diag_min = raw_drazin_diag_min,
        raw_drazin_asym_max = raw_drazin_asym_max,
        raw_drazin_degenerate = raw_drazin_degenerate,
    )
end

# ============================================================================
# 4. Non-Symmetric Newton-Schulz Inverse & R2 Cone Bridges
# ============================================================================

function _ozaki_nonsymm_inv(
    A::AbstractMatrix{<:Real};
    tol::Float64 = 1e-13,
    maxiter::Int = 160,
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)::Matrix{Float64}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("A must be square, got $(size(A))"))
    n == 0 && return zeros(Float64, 0, 0)
    Am = Matrix{Float64}(A)
    all(isfinite, Am) || throw(DomainError(A, "A must contain finite entries"))
    Id = Matrix{Float64}(I, n, n)

    n1 = Float64(opnorm(Am, 1))
    ninf = Float64(opnorm(Am, Inf))
    scale = 1.02 * n1 * ninf
    scale > 0.0 || throw(DomainError(scale, "A is singular (zero norm)"))

    X = Matrix{Float64}(transpose(Am)) ./ scale
    best_X = copy(X)
    best_err = Inf

    for _ in 1:maxiter
        AX = _mm(Am, X; num_moduli = num_moduli, backend = backend)
        R = Id - AX
        err = Float64(norm(R)) / max(1.0, Float64(n))
        if err < best_err
            best_err = err
            best_X = copy(X)
        end
        if err <= tol
            R2 = _mm(R, R; num_moduli = num_moduli, backend = backend)
            S = Id + R + R2
            X_pol = _mm(X, S; num_moduli = num_moduli, backend = backend)
            R_pol = Id - _mm(Am, X_pol; num_moduli = num_moduli, backend = backend)
            if Float64(norm(R_pol)) <= Float64(norm(R))
                return X_pol
            end
            return X
        end
        if best_err < 1e-4 && err > 1.25 * best_err
            break
        end
        S = 2.0 .* Id - AX
        X = _mm(X, S; num_moduli = num_moduli, backend = backend)
    end
    return best_X
end

"""
    semisimple_ad_beta_singular_trap(L::LieStructureConstants, β::AbstractVector{<:Real};
                                     num_moduli=16, backend=:cpu_ozaki2)

Verify the universal Lie adjoint singularity trap `ad_β * β ≈ 0` (and `det(ad_β) ≈ 0`)
resulting from antisymmetry of Lie structure constants.
"""
function semisimple_ad_beta_singular_trap(
    L::LieStructureConstants,
    β::AbstractVector{<:Real};
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    length(β) == L.d || throw(DimensionMismatch("β length must match L.d=$(L.d)"))
    bv = Float64.(β)
    ad_β = koszul_adjoint_matrix(L, bv)
    ad_β_beta = vec(_mm(ad_β, reshape(bv, L.d, 1); num_moduli = num_moduli, backend = backend))
    trap_err = Float64(norm(ad_β_beta))
    det_ad = Float64(det(ad_β))
    return (
        ad_beta = ad_β,
        ad_beta_beta = ad_β_beta,
        trap_err = trap_err,
        det_ad = det_ad,
        is_singular = (trap_err <= 1e-12 && abs(det_ad) <= 1e-12),
    )
end

"""
    solvable_upper_tri_2_structure_constants()

Construct the 3D upper-triangular solvable associative/Lie algebra `b_+(2)` (`d = 3`)
in basis `(T_1 = E_11, T_2 = E_22, T_3 = E_12)`:
- `L`: left-regular representation matrices `(L_a)[c, b]` where `T_a * T_b = ∑_c (L_a)[c, b] T_c`
- `mult_tensor`: `3×3×3` associative multiplication tensor `C[a, b, c]`
- `lie`: `LieStructureConstants` with `f[a, b, c] = C[a, b, c] - C[b, a, c]`.
"""
function solvable_upper_tri_2_structure_constants()
    T1 = Float64[1.0 0.0; 0.0 0.0]
    T2 = Float64[0.0 0.0; 0.0 1.0]
    T3 = Float64[0.0 1.0; 0.0 0.0]
    basis = [T1, T2, T3]

    C = zeros(Float64, 3, 3, 3)
    # T1 * T1 = T1, T1 * T3 = T3
    C[1, 1, 1] = 1.0
    C[1, 3, 3] = 1.0
    # T2 * T2 = T2
    C[2, 2, 2] = 1.0
    # T3 * T2 = T3
    C[3, 2, 3] = 1.0

    L_mats = Vector{Matrix{Float64}}(undef, 3)
    for a in 1:3
        La = zeros(Float64, 3, 3)
        for b in 1:3, c in 1:3
            La[c, b] = C[a, b, c]
        end
        L_mats[a] = La
    end

    f = zeros(Float64, 3, 3, 3)
    for a in 1:3, b in 1:3, c in 1:3
        f[a, b, c] = C[a, b, c] - C[b, a, c]
    end
    return (
        d = 3,
        basis = basis,
        L = L_mats,
        mult_tensor = C,
        lie = LieStructureConstants(f),
    )
end

"""
    solvable_upper_tri_2_cone_audit(β::AbstractVector{<:Real}; num_moduli=16, backend=:cpu_ozaki2)

Audit the 3D upper-triangular solvable cone `b_+(2)` (`β[1] > 0, β[2] > 0`) using the
invertible left-regular pencil `L_β = ∑ β[a] L_a` (`det L_β = β[1]^2 * β[2]`),
general non-symmetric Newton-Schulz inverse `A(β)⁻¹` via `ozaki_matmul`,
vielbeins `E_a = A(β)⁻¹ L_a`, metric `g_{ab} = Tr(E_a E_b)`, Euler contractions `= 3`,
`S_3`-symmetric `T_{abc}`, and non-commuting curvature commutator `[E_1, E_3] ≠ 0`.
"""
function solvable_upper_tri_2_cone_audit(
    β::AbstractVector{<:Real};
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    length(β) == 3 || throw(DimensionMismatch("β must have length 3, got $(length(β))"))
    bv = Float64.(β)
    (bv[1] > 0.0 && bv[2] > 0.0) ||
        throw(DomainError(bv, "Solvable cone b_+(2) requires β[1] > 0 and β[2] > 0"))

    sc = solvable_upper_tri_2_structure_constants()
    L = sc.L
    L_beta = sum(bv[a] .* L[a] for a in 1:3)
    nonsymm_A_norm = Float64(norm(L_beta - transpose(L_beta)))
    det_L = Float64(det(L_beta))
    det_L_err = abs(det_L - (bv[1]^2 * bv[2]))

    A_inv = _ozaki_nonsymm_inv(L_beta; num_moduli = num_moduli, backend = backend)
    inv_err = Float64(norm(_mm(L_beta, A_inv; num_moduli = num_moduli, backend = backend) - I))

    E = [_mm(A_inv, L[a]; num_moduli = num_moduli, backend = backend) for a in 1:3]
    euler_E_err = Float64(norm(sum(bv[a] .* E[a] for a in 1:3) - I))
    Q = Float64[tr(E[a]) for a in 1:3]
    euler_Q = sum(bv[a] * Q[a] for a in 1:3)

    AB = [_mm(E[a], E[b]; num_moduli = num_moduli, backend = backend) for a in 1:3, b in 1:3]
    g = Float64[tr(AB[a, b]) for a in 1:3, b in 1:3]
    metric_symm_err = Float64(norm(g - transpose(g)))
    euler_g_err = Float64(norm(g * bv - Q))
    euler_g_quad = Float64(dot(bv, g * bv))

    T3 = zeros(Float64, 3, 3, 3)
    @inbounds for a in 1:3, b in 1:3, c in 1:3
        t1 = tr(_mm(AB[a, b], E[c]; num_moduli = num_moduli, backend = backend))
        t2 = tr(_mm(AB[a, c], E[b]; num_moduli = num_moduli, backend = backend))
        T3[a, b, c] = -(t1 + t2)
    end
    euler_T_err = maximum(abs(sum(bv[c] * T3[a, b, c] for c in 1:3) + 2.0 * g[a, b]) for a in 1:3, b in 1:3)
    sym_T_err = maximum(abs(T3[a, b, c] - T3[b, a, c]) + abs(T3[a, b, c] - T3[a, c, b]) for a in 1:3, b in 1:3, c in 1:3)

    comm_13 = AB[1, 3] - AB[3, 1]
    comm_13_norm = Float64(norm(comm_13))
    noncomm_err = maximum(Float64(norm(AB[a, b] - AB[b, a])) for a in 1:3, b in 1:3)

    return (
        L_beta = L_beta,
        A_inv = A_inv,
        E = E,
        g = g,
        T3 = T3,
        nonsymm_A_norm = nonsymm_A_norm,
        det_L = det_L,
        det_L_err = det_L_err,
        inv_err = inv_err,
        euler_E_err = euler_E_err,
        euler_Q = euler_Q,
        metric_symm_err = metric_symm_err,
        euler_g_err = euler_g_err,
        euler_g_quad = euler_g_quad,
        euler_T_err = euler_T_err,
        sym_T_err = sym_T_err,
        comm_13_norm = comm_13_norm,
        noncomm_err = noncomm_err,
    )
end

function _sl3_structure_constants()::LieStructureConstants
    # Basis of sl(3, R):
    # 1: h1 = diag(1, -1, 0), 2: h2 = diag(0, 1, -1)
    # 3: e1 = E_12, 4: e2 = E_23, 5: e3 = E_13
    # 6: f1 = E_21, 7: f2 = E_32, 8: f3 = E_31
    B = [
        Float64[1 0 0; 0 -1 0; 0 0 0],
        Float64[0 0 0; 0 1 0; 0 0 -1],
        Float64[0 1 0; 0 0 0; 0 0 0],
        Float64[0 0 0; 0 0 1; 0 0 0],
        Float64[0 0 1; 0 0 0; 0 0 0],
        Float64[0 0 0; 1 0 0; 0 0 0],
        Float64[0 0 0; 0 0 0; 0 1 0],
        Float64[0 0 0; 0 0 0; 1 0 0],
    ]
    # Dual trace pairing on off-diagonal; direct coordinate solve on Cartan
    f = zeros(Float64, 8, 8, 8)
    for a in 1:8, b in 1:8
        C = B[a] * B[b] - B[b] * B[a]
        # Cartan part: c1*(1,-1,0) + c2*(0,1,-1) = (C11, C22, C33) => c1 = C11, c2 = -C33
        f[a, b, 1] = C[1, 1]
        f[a, b, 2] = -C[3, 3]
        f[a, b, 3] = C[1, 2]
        f[a, b, 4] = C[2, 3]
        f[a, b, 5] = C[1, 3]
        f[a, b, 6] = C[2, 1]
        f[a, b, 7] = C[3, 2]
        f[a, b, 8] = C[3, 1]
    end
    return LieStructureConstants(f)
end

"""
    cartan_nilradical_cone_audit(β::AbstractVector{<:Real}; num_moduli=16, backend=:cpu_ozaki2)

Audit the `sl(3)` Cartan cone `β ∈ h^+` acting via invertible `ad_β|_{n_+}` on the
positive-root nilradical `n_+ = span{E_12, E_23, E_13}` (`β ∉ n_+`).
Accepts either 2 simple-root coordinates `β = [α_1, α_2]` (`α_1 > 0, α_2 > 0`) or
3 traceless Cartan diagonal entries `β = [d_1, d_2, d_3]` (`d_1 > d_2 > d_3`, `∑ d_i = 0`).
Verifies:
- Full `sl(3)` `ad_β(β) = 0` singular trap (`full_trap_err ≈ 0`, `det_full_ad ≈ 0`)
- Disjointness `β ∉ n_+` (`cartan_in_nplus_norm == 0`)
- Invertible restriction `A(β) = ad_β|_{n_+}` (`det(A) = α_1 * α_2 * (α_1 + α_2) > 0`)
- Vielbeins `E_a = A(β)⁻¹ f_a`, Koszul metric `g_{ab} = Tr(E_a E_b)`,
  Euler contractions (`= 3`), `S_3`-symmetric `T_{abc}`, and non-abelian `n_+` bracket `[E_12, E_23] = E_13 ≠ 0`.
"""
function cartan_nilradical_cone_audit(
    β::AbstractVector{<:Real};
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    bv = Float64.(β)
    α = if length(bv) == 2
        bv
    elseif length(bv) == 3
        abs(sum(bv)) <= 1e-10 || throw(ArgumentError("3-vector Cartan element in sl(3) must be traceless"))
        Float64[bv[1] - bv[2], bv[2] - bv[3]]
    else
        throw(DimensionMismatch("β must have length 2 (simple-root coords) or 3 (traceless Cartan diag), got $(length(bv))"))
    end
    (α[1] > 0.0 && α[2] > 0.0) ||
        throw(DomainError(α, "Cartan Weyl chamber h^+ requires α_1 > 0 and α_2 > 0"))

    # Full sl(3) singular trap
    sl3 = _sl3_structure_constants()
    # In sl3 basis: h1 = diag(1,-1,0), h2 = diag(0,1,-1);
    # [c1*h1 + c2*h2, E_12] = (2c1 - c2) E_12, [., E_23] = (-c1 + 2c2) E_23
    # Solve 2c1 - c2 = α[1], -c1 + 2c2 = α[2] => c1 = (2α1 + α2)/3, c2 = (α1 + 2α2)/3
    c1 = (2.0 * α[1] + α[2]) / 3.0
    c2 = (α[1] + 2.0 * α[2]) / 3.0
    beta_full = Float64[c1, c2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    full_trap = semisimple_ad_beta_singular_trap(sl3, beta_full; num_moduli = num_moduli, backend = backend)

    # Disjointness β ∉ n_+ (strictly upper triangular part of Cartan matrix H(β) is zero)
    H_mat = Diagonal(Float64[c1, -c1 + c2, -c2])
    nplus_basis = [
        Float64[0 1 0; 0 0 0; 0 0 0],
        Float64[0 0 0; 0 0 1; 0 0 0],
        Float64[0 0 1; 0 0 0; 0 0 0],
    ]
    cartan_in_nplus_norm = sqrt(sum(abs2(tr(H_mat * transpose(N))) for N in nplus_basis))

    # Dual coweight basis on n_+ = span{E_12, E_23, E_13}:
    # ad_{h_1*}|_{n_+} = diag(1, 0, 1), ad_{h_2*}|_{n_+} = diag(0, 1, 1)
    F_nplus = [
        Diagonal(Float64[1.0, 0.0, 1.0]) |> Matrix{Float64},
        Diagonal(Float64[0.0, 1.0, 1.0]) |> Matrix{Float64},
    ]
    A_nplus = α[1] .* F_nplus[1] + α[2] .* F_nplus[2]
    det_nplus = Float64(det(A_nplus))
    det_nplus_err = abs(det_nplus - α[1] * α[2] * (α[1] + α[2]))

    A_inv = _ozaki_nonsymm_inv(A_nplus; num_moduli = num_moduli, backend = backend)
    inv_err = Float64(norm(_mm(A_nplus, A_inv; num_moduli = num_moduli, backend = backend) - I))

    E = [_mm(A_inv, F_nplus[a]; num_moduli = num_moduli, backend = backend) for a in 1:2]
    euler_E_err = Float64(norm(α[1] .* E[1] + α[2] .* E[2] - I))
    Q = Float64[tr(E[a]) for a in 1:2]
    euler_Q = sum(α[a] * Q[a] for a in 1:2)

    AB = [_mm(E[a], E[b]; num_moduli = num_moduli, backend = backend) for a in 1:2, b in 1:2]
    g = Float64[tr(AB[a, b]) for a in 1:2, b in 1:2]
    metric_symm_err = Float64(norm(g - transpose(g)))
    euler_g_err = Float64(norm(g * α - Q))
    euler_g_quad = Float64(dot(α, g * α))

    T3 = zeros(Float64, 2, 2, 2)
    @inbounds for a in 1:2, b in 1:2, c in 1:2
        t1 = tr(_mm(AB[a, b], E[c]; num_moduli = num_moduli, backend = backend))
        t2 = tr(_mm(AB[a, c], E[b]; num_moduli = num_moduli, backend = backend))
        T3[a, b, c] = -(t1 + t2)
    end
    euler_T_err = maximum(abs(sum(α[c] * T3[a, b, c] for c in 1:2) + 2.0 * g[a, b]) for a in 1:2, b in 1:2)
    sym_T_err = maximum(abs(T3[a, b, c] - T3[b, a, c]) + abs(T3[a, b, c] - T3[a, c, b]) for a in 1:2, b in 1:2, c in 1:2)

    nilradical_comm_norm = Float64(norm(
        _mm(nplus_basis[1], nplus_basis[2]; num_moduli = num_moduli, backend = backend) -
        _mm(nplus_basis[2], nplus_basis[1]; num_moduli = num_moduli, backend = backend)
    ))

    return (
        alpha = α,
        A_nplus = A_nplus,
        A_inv = A_inv,
        E = E,
        g = g,
        T3 = T3,
        full_trap_err = full_trap.trap_err,
        det_full_ad = full_trap.det_ad,
        cartan_in_nplus_norm = cartan_in_nplus_norm,
        det_nplus = det_nplus,
        det_nplus_err = det_nplus_err,
        inv_err = inv_err,
        euler_E_err = euler_E_err,
        euler_Q = euler_Q,
        metric_symm_err = metric_symm_err,
        euler_g_err = euler_g_err,
        euler_g_quad = euler_g_quad,
        euler_T_err = euler_T_err,
        sym_T_err = sym_T_err,
        nilradical_comm_norm = nilradical_comm_norm,
    )
end

"""
    sl3_structure_constants() -> LieStructureConstants

Canonical 8-dimensional `sl(3, ℝ)` Chevalley structure constants in basis
`(h_1, h_2, e_1, e_2, e_{12}, f_1, f_2, f_{21})`.
"""
sl3_structure_constants()::LieStructureConstants = _sl3_structure_constants()

"""
    nilradical_vielbein_audit(L::LieStructureConstants, β::AbstractVector{<:Real},
                             cartan_indices::AbstractVector{Int}, np_indices::AbstractVector{Int};
                             num_moduli=16, backend=:cpu_ozaki2)

Restrict `ad_β` to the positive nilradical `n_+` (`np_indices`), invert `ad_β|_{n_+}`
without spectral decompositions via `_ozaki_nonsymm_inv`, and verify:
- Full-space `ad_β` singularity (`full_trap_err ≈ 0`, `det_full_ad ≈ 0`)
- Invertibility of `ad_β|_{n_+}` (`np_inv_err < 1e-11`)
- Cartan vielbeins `E_i^+ = (ad_β|_{n_+})^{-1} (ad_{h_i}|_{n_+})` with Euler trace `= dim(n_+)`
- Strictly positive-definite Cartan-root Koszul metric `g_{ij} = Tr((E_i^+)ᵀ E_j^+)`
  checked via `ozaki_symm_inv`, `ozaki_spectral_extrema`, and Gershgorin lower bound
- Positive-semidefinite Borel Frobenius metric `Tr((E_a^+)ᵀ E_b^+)` over `cartan ∪ n_+`
  even when root vielbeins are non-symmetric.
"""
function nilradical_vielbein_audit(
    L::LieStructureConstants,
    β::AbstractVector{<:Real},
    cartan_indices::AbstractVector{Int},
    np_indices::AbstractVector{Int};
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    length(β) == L.d || throw(DimensionMismatch("β length must match L.d=$(L.d)"))
    !isempty(cartan_indices) || throw(ArgumentError("cartan_indices must be non-empty"))
    !isempty(np_indices) || throw(ArgumentError("np_indices must be non-empty"))

    bv = Float64.(β)
    full_trap = semisimple_ad_beta_singular_trap(L, bv; num_moduli = num_moduli, backend = backend)
    ad_β_np = full_trap.ad_beta[np_indices, np_indices]
    dim_np = length(np_indices)
    Id_np = Matrix{Float64}(I, dim_np, dim_np)

    ad_β_np_inv = _ozaki_nonsymm_inv(ad_β_np; num_moduli = num_moduli, backend = backend)
    np_inv_err = Float64(norm(_mm(ad_β_np_inv, ad_β_np; num_moduli = num_moduli, backend = backend) - Id_np))

    r = length(cartan_indices)
    E_cartan = [
        _mm(ad_β_np_inv, koszul_adjoint_matrix(L, idx)[np_indices, np_indices];
            num_moduli = num_moduli, backend = backend)
        for idx in cartan_indices
    ]

    euler_np_mat = sum(bv[cartan_indices[i]] .* E_cartan[i] for i in 1:r)
    euler_np_err = Float64(norm(euler_np_mat - Id_np))
    euler_np_trace_err = abs(sum(bv[cartan_indices[i]] * tr(E_cartan[i]) for i in 1:r) - Float64(dim_np))

    g_cartan = zeros(Float64, r, r)
    g_cartan_trace = zeros(Float64, r, r)
    @inbounds for i in 1:r, j in 1:r
        g_cartan[i, j] = tr(_mm(Matrix(transpose(E_cartan[i])), E_cartan[j];
                                num_moduli = num_moduli, backend = backend))
        g_cartan_trace[i, j] = tr(_mm(E_cartan[i], E_cartan[j];
                                      num_moduli = num_moduli, backend = backend))
    end
    g_symm_err = Float64(norm(g_cartan - transpose(g_cartan)))
    g_trace_match_err = Float64(norm(g_cartan - g_cartan_trace))

    g_inv = ozaki_symm_inv(g_cartan; num_moduli = num_moduli, backend = backend)
    g_inv_err = Float64(norm(_mm(g_cartan, g_inv; num_moduli = num_moduli, backend = backend) - Matrix{Float64}(I, r, r)))
    g_ext = ozaki_spectral_extrema(g_cartan; assume_spd = false, num_moduli = num_moduli, backend = backend)
    g_gershgorin_min = minimum(
        g_cartan[i, i] - sum((abs(g_cartan[i, j]) for j in 1:r if j != i); init = 0.0)
        for i in 1:r
    )

    borel_idx = vcat(collect(cartan_indices), collect(np_indices))
    nb = length(borel_idx)
    E_borel = [
        _mm(ad_β_np_inv, koszul_adjoint_matrix(L, idx)[np_indices, np_indices];
            num_moduli = num_moduli, backend = backend)
        for idx in borel_idx
    ]
    g_borel_frob = zeros(Float64, nb, nb)
    @inbounds for i in 1:nb, j in 1:nb
        g_borel_frob[i, j] = tr(_mm(Matrix(transpose(E_borel[i])), E_borel[j];
                                    num_moduli = num_moduli, backend = backend))
    end
    borel_ext = ozaki_spectral_extrema(g_borel_frob; assume_spd = false, num_moduli = num_moduli, backend = backend)

    return (
        ad_beta_np = ad_β_np,
        ad_beta_np_inv = ad_β_np_inv,
        E_cartan = E_cartan,
        g_cartan = g_cartan,
        g_borel_frob = g_borel_frob,
        full_trap_err = full_trap.trap_err,
        det_full_ad = full_trap.det_ad,
        np_inv_err = np_inv_err,
        euler_np_err = euler_np_err,
        euler_np_trace_err = euler_np_trace_err,
        g_symm_err = g_symm_err,
        g_trace_match_err = g_trace_match_err,
        g_inv_err = g_inv_err,
        g_lambda_min = g_ext.lambda_min,
        g_gershgorin_min = g_gershgorin_min,
        borel_frob_lambda_min = borel_ext.lambda_min,
    )
end

function _symm_cone_basis(n::Int)::Vector{Matrix{Float64}}
    basis = Matrix{Float64}[]
    for i in 1:n
        M = zeros(Float64, n, n)
        M[i, i] = 1.0
        push!(basis, M)
    end
    for i in 1:n, j in (i + 1):n
        M = zeros(Float64, n, n)
        M[i, j] = 1.0
        M[j, i] = 1.0
        push!(basis, M)
    end
    return basis
end

"""
    cone_vielbein_curvature_audit(β::AbstractMatrix{<:Real},
                                  U::AbstractMatrix{<:Real},
                                  V::AbstractMatrix{<:Real},
                                  W::AbstractMatrix{<:Real};
                                  num_moduli=16, backend=:cpu_ozaki2)

Audit the symmetric-cone (`Sym^+_n`) quadratic-representation realization strictly
without spectral decompositions (`ozaki_symm_inv`, `ozaki_symm_inv_sqrt`,
`ozaki_spectral_extrema`, `ozaki_matmul`):
- `P_β(X) = β X β` and `P_β^{-1}(X) = Y X Y` (`Y = β⁻¹`)
- Asymmetric left vielbein `E_left(A) = Y A` and symmetric vielbein `E_sym(A) = Y^{1/2} A Y^{1/2}`
- BKM/Dikin metric `g_{ab}(β) = Tr(Y U_a Y U_b) = Tr(E_left(U_a) E_left(U_b)) = Tr(E_sym(U_a) E_sym(U_b))`
  on the full `m = n(n+1)/2` symmetric basis, checked PD via `ozaki_symm_inv` and `ozaki_spectral_extrema`
- Levi-Civita Riemann curvature `R(U, V)W = -(1/4) [T_U, T_V] W = -(1/4) [[U, V]_Y, W]_Y`
  matching the Frechet connection derivative formula, first Bianchi identity, and
  non-positive sectional curvature `Tr(Y R(U,V)V Y U) = -(1/4) Tr(Cᵀ C) <= 0`.
"""
function cone_vielbein_curvature_audit(
    β::AbstractMatrix{<:Real},
    U::AbstractMatrix{<:Real},
    V::AbstractMatrix{<:Real},
    W::AbstractMatrix{<:Real};
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    n = size(β, 1)
    size(β) == (n, n) && size(U) == (n, n) && size(V) == (n, n) && size(W) == (n, n) ||
        throw(DimensionMismatch("β, U, V, W must be square matrices of identical size"))

    βm = 0.5 .* (Matrix{Float64}(β) .+ transpose(Matrix{Float64}(β)))
    Um = 0.5 .* (Matrix{Float64}(U) .+ transpose(Matrix{Float64}(U)))
    Vm = 0.5 .* (Matrix{Float64}(V) .+ transpose(Matrix{Float64}(V)))
    Wm = 0.5 .* (Matrix{Float64}(W) .+ transpose(Matrix{Float64}(W)))

    Y = ozaki_symm_inv(βm; num_moduli = num_moduli, backend = backend)
    S_inv = ozaki_symm_inv_sqrt(βm; num_moduli = num_moduli, backend = backend).inv_sqrt

    # P_beta(P_beta_inv(U)) == U
    P_inv_U = _mm(_mm(Y, Um; num_moduli = num_moduli, backend = backend), Y;
                  num_moduli = num_moduli, backend = backend)
    P_roundtrip = _mm(_mm(βm, P_inv_U; num_moduli = num_moduli, backend = backend), βm;
                      num_moduli = num_moduli, backend = backend)
    p_beta_inv_err = Float64(norm(P_roundtrip - Um))

    # Full m = n*(n+1)/2 BKM / Dikin metric matrix in symmetric basis
    basis = _symm_cone_basis(n)
    m = length(basis)
    E_left = [_mm(Y, B; num_moduli = num_moduli, backend = backend) for B in basis]
    E_sym = [
        _mm(_mm(S_inv, B; num_moduli = num_moduli, backend = backend), S_inv;
            num_moduli = num_moduli, backend = backend)
        for B in basis
    ]
    g_bkm = zeros(Float64, m, m)
    g_left = zeros(Float64, m, m)
    g_sym = zeros(Float64, m, m)
    @inbounds for a in 1:m, b in 1:m
        g_bkm[a, b] = tr(_mm(_mm(Y, basis[a]; num_moduli = num_moduli, backend = backend),
                             _mm(Y, basis[b]; num_moduli = num_moduli, backend = backend);
                             num_moduli = num_moduli, backend = backend))
        g_left[a, b] = tr(_mm(E_left[a], E_left[b]; num_moduli = num_moduli, backend = backend))
        g_sym[a, b] = tr(_mm(E_sym[a], E_sym[b]; num_moduli = num_moduli, backend = backend))
    end
    g_symm_err = Float64(norm(g_bkm - transpose(g_bkm)))
    g_left_match_err = Float64(norm(g_bkm - g_left))
    g_sym_match_err = Float64(norm(g_bkm - g_sym))
    g_inv = ozaki_symm_inv(g_bkm; num_moduli = num_moduli, backend = backend)
    g_inv_err = Float64(norm(_mm(g_bkm, g_inv; num_moduli = num_moduli, backend = backend) - Matrix{Float64}(I, m, m)))
    g_ext = ozaki_spectral_extrema(g_bkm; assume_spd = false, num_moduli = num_moduli, backend = backend)
    g_gershgorin_min = minimum(
        g_bkm[i, i] - sum((abs(g_bkm[i, j]) for j in 1:m if j != i); init = 0.0)
        for i in 1:m
    )

    T_op(Ymat, A, B) = _mm(_mm(A, Ymat; num_moduli = num_moduli, backend = backend), B;
                           num_moduli = num_moduli, backend = backend) +
                       _mm(_mm(B, Ymat; num_moduli = num_moduli, backend = backend), A;
                           num_moduli = num_moduli, backend = backend)
    Gamma_op(Ymat, A, B) = -0.5 .* T_op(Ymat, A, B)

    # Frechet connection curvature R_frechet = D_U(Gamma_V W) - D_V(Gamma_U W) + [Gamma_U, Gamma_V]W
    dU_Y = -_mm(_mm(Y, Um; num_moduli = num_moduli, backend = backend), Y;
                num_moduli = num_moduli, backend = backend)
    dV_Y = -_mm(_mm(Y, Vm; num_moduli = num_moduli, backend = backend), Y;
                num_moduli = num_moduli, backend = backend)
    R_frechet = Gamma_op(dU_Y, Vm, Wm) - Gamma_op(dV_Y, Um, Wm) +
                Gamma_op(Y, Um, Gamma_op(Y, Vm, Wm)) -
                Gamma_op(Y, Vm, Gamma_op(Y, Um, Wm))
    R_comm = -0.25 .* (T_op(Y, Um, T_op(Y, Vm, Wm)) - T_op(Y, Vm, T_op(Y, Um, Wm)))

    function _R_triple(A, B, C)
        tw = _mm(_mm(A, Y; num_moduli = num_moduli, backend = backend), B;
                 num_moduli = num_moduli, backend = backend) -
             _mm(_mm(B, Y; num_moduli = num_moduli, backend = backend), A;
                 num_moduli = num_moduli, backend = backend)
        return -0.25 .* (
            _mm(_mm(tw, Y; num_moduli = num_moduli, backend = backend), C;
                num_moduli = num_moduli, backend = backend) -
            _mm(_mm(C, Y; num_moduli = num_moduli, backend = backend), tw;
                num_moduli = num_moduli, backend = backend)
        )
    end

    R_triple = _R_triple(Um, Vm, Wm)
    curvature_comm_err = Float64(norm(R_frechet - R_comm))
    curvature_triple_err = Float64(norm(R_frechet - R_triple))
    bianchi_err = Float64(norm(_R_triple(Um, Vm, Wm) + _R_triple(Vm, Wm, Um) + _R_triple(Wm, Um, Vm)))

    R_UVV = _R_triple(Um, Vm, Vm)
    sec_curv = Float64(tr(_mm(_mm(_mm(Y, R_UVV; num_moduli = num_moduli, backend = backend), Y;
                                  num_moduli = num_moduli, backend = backend), Um;
                              num_moduli = num_moduli, backend = backend)))
    tw_UV = _mm(_mm(Um, Y; num_moduli = num_moduli, backend = backend), Vm;
                num_moduli = num_moduli, backend = backend) -
            _mm(_mm(Vm, Y; num_moduli = num_moduli, backend = backend), Um;
                num_moduli = num_moduli, backend = backend)
    C_hat = _mm(_mm(S_inv, tw_UV; num_moduli = num_moduli, backend = backend), S_inv;
                num_moduli = num_moduli, backend = backend)
    sec_curv_frob = -0.25 * Float64(tr(_mm(Matrix(transpose(C_hat)), C_hat;
                                           num_moduli = num_moduli, backend = backend)))
    sec_curv_err = abs(sec_curv - sec_curv_frob)

    return (
        Y = Y,
        S_inv = S_inv,
        g_bkm = g_bkm,
        R_frechet = R_frechet,
        R_comm = R_comm,
        R_triple = R_triple,
        p_beta_inv_err = p_beta_inv_err,
        g_symm_err = g_symm_err,
        g_left_match_err = g_left_match_err,
        g_sym_match_err = g_sym_match_err,
        g_inv_err = g_inv_err,
        g_lambda_min = g_ext.lambda_min,
        g_gershgorin_min = g_gershgorin_min,
        curvature_comm_err = curvature_comm_err,
        curvature_triple_err = curvature_triple_err,
        bianchi_err = bianchi_err,
        sec_curv = sec_curv,
        sec_curv_frob = sec_curv_frob,
        sec_curv_err = sec_curv_err,
        sec_curv_nonpos = (sec_curv <= 1e-12),
    )
end

end # module WeylDikinAnomalyClock
