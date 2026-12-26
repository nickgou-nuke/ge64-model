# SPDX-License-Identifier: Apache-2.0
#=
Herman Feshbach's Unified Theory of Nuclear Structure & Reactions (1958)
from the 5-Graded TripotentFrame:
  1. 5-Graded TripotentFrame <-> Feshbach P+Q=1 & Bruhat-Berezinian-Drazin Threshold Algebra
  2. 1N/2N Transfer Channels, gradeP1*gradeP1 = gradeP2 CRC/CCBA Coherence, & P12 Selection Rules
  3. Partial Decay Widths Gamma_{p/n}, gradeP2 Preformation, & TALYS/GEMINI++/AGATA Adapters
Zero external C/Fortran binaries (TALYS / GEMINI++ / CCFULL) required.
=#

module FeshbachTripotentUnified

using LinearAlgebra
using Printf

const _REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))

include(joinpath(@__DIR__, "five_graded_bohr_mottelson_transfer_gb10.jl"))
using .FiveGradedBMTransfer

include(joinpath(_REPO_ROOT, "five_graded_bohr_mottelson_simulator.jl"))

export MatrixTripotentFrame,
       make_tripotent_frame, gradeP2, gradeP1, grade0, gradeM1, gradeM2,
       five_grade_resolution_residual,
       feshbach_effective_H, block_hamiltonian_M, berezinian_M,
       drazin_inverse_index1, drazin_projectors, feshbach_effective_H_drazin,
       verify_4x4_rational_bruhat_drazin, verify_wigner_cusp,
       neutron_bessel_FG, coulomb_FG, penetrability_P,
       wigner_limit_gamma_sq, partial_decay_width,
       compute_crc_ccba_amplitude, compute_alpha_preformation,
       run_feshbach_tripotent_unified

const REPORT_PATH       = joinpath(_REPO_ROOT, "runs", "feshbach_tripotent_unified_report.txt")
const TALYS_ADAPTER     = joinpath(_REPO_ROOT, "runs", "feshbach_talys_adapter_64ge.inp")
const GEMINI_ADAPTER    = joinpath(_REPO_ROOT, "runs", "feshbach_gemini_adapter_64ge.json")
const AGATA_ADAPTER     = joinpath(_REPO_ROOT, "runs", "feshbach_agata_cascade_adapter_64ge.json")

# Physical constants (CODATA / matching ge64-model)
const ALPHA_EM      = 1.0 / 137.035999084
const HBARC_MEV_FM  = 197.3269804
const C_FM_PER_S    = 2.99792458e23
const AMU_MEV       = 931.4941024
const MP_MEV        = 938.27208816
const MN_MEV        = 939.56542052
const R0_FM         = 1.25

# ==============================================================================
# 0. Minimal Pure-Julia JSON Serializer (Zero External Package Dependencies)
# ==============================================================================

function _json_escape(s::AbstractString)::String
    io = IOBuffer()
    write(io, '"')
    for c in s
        if c == '"'
            write(io, "\\\"")
        elseif c == '\\'
            write(io, "\\\\")
        elseif c == '\n'
            write(io, "\\n")
        elseif c == '\r'
            write(io, "\\r")
        elseif c == '\t'
            write(io, "\\t")
        else
            write(io, c)
        end
    end
    write(io, '"')
    return String(take!(io))
end

function to_json(val; indent::Int=0)::String
    pad  = "  "^indent
    pad1 = "  "^(indent + 1)
    if val === nothing
        return "null"
    elseif val isa Bool
        return val ? "true" : "false"
    elseif val isa Integer
        return string(val)
    elseif val isa AbstractFloat
        isfinite(val) || error("Non-finite float in JSON output: $val")
        return @sprintf("%.10g", val)
    elseif val isa AbstractString || val isa Symbol
        return _json_escape(string(val))
    elseif val isa AbstractVector
        isempty(val) && return "[]"
        items = [pad1 * to_json(x; indent=indent + 1) for x in val]
        return "[\n" * join(items, ",\n") * "\n" * pad * "]"
    elseif val isa AbstractDict
        isempty(val) && return "{}"
        items = String[]
        for (k, v) in val
            push!(items, pad1 * _json_escape(string(k)) * ": " * to_json(v; indent=indent + 1))
        end
        return "{\n" * join(items, ",\n") * "\n" * pad * "}"
    elseif val isa NamedTuple
        ks = keys(val)
        isempty(ks) && return "{}"
        items = [pad1 * _json_escape(string(k)) * ": " * to_json(getfield(val, k); indent=indent + 1) for k in ks]
        return "{\n" * join(items, ",\n") * "\n" * pad * "}"
    else
        error("Unsupported JSON type: $(typeof(val))")
    end
end

# ==============================================================================
# 1. 5-Graded TripotentFrame <-> Feshbach P+Q=1 & Bruhat-Berezinian-Drazin
# ==============================================================================

struct MatrixTripotentFrame
    d_m::Int
    d_0::Int
    d_p::Int
    Pp::Matrix{Float64}
    Pm::Matrix{Float64}
    P0::Matrix{Float64}
    J::Matrix{Float64}
end

function make_tripotent_frame(d_m::Int, d_0::Int, d_p::Int)::MatrixTripotentFrame
    N = d_m + d_0 + d_p
    Pm = zeros(Float64, N, N)
    P0 = zeros(Float64, N, N)
    Pp = zeros(Float64, N, N)
    for i in 1:d_m
        Pm[i, i] = 1.0
    end
    for i in (d_m + 1):(d_m + d_0)
        P0[i, i] = 1.0
    end
    for i in (d_m + d_0 + 1):N
        Pp[i, i] = 1.0
    end
    J = Pp - Pm
    return MatrixTripotentFrame(d_m, d_0, d_p, Pp, Pm, P0, J)
end

gradeP2(F::MatrixTripotentFrame, X::AbstractMatrix) = F.Pp * X * F.Pm
gradeP1(F::MatrixTripotentFrame, X::AbstractMatrix) = F.Pp * X * F.P0 + F.P0 * X * F.Pm
grade0(F::MatrixTripotentFrame,  X::AbstractMatrix) = F.Pp * X * F.Pp + F.P0 * X * F.P0 + F.Pm * X * F.Pm
gradeM1(F::MatrixTripotentFrame, X::AbstractMatrix) = F.P0 * X * F.Pp + F.Pm * X * F.P0
gradeM2(F::MatrixTripotentFrame, X::AbstractMatrix) = F.Pm * X * F.Pp

function five_grade_resolution_residual(F::MatrixTripotentFrame, X::AbstractMatrix)::Float64
    recon = gradeP2(F, X) + gradeP1(F, X) + grade0(F, X) + gradeM1(F, X) + gradeM2(F, X)
    return norm(X - recon)
end

"""
Exact Feshbach effective Hamiltonian H_eff(E) = H_QQ - H_QP * inv(H_PP - E I_P) * H_PQ.
"""
function feshbach_effective_H(H_QQ::AbstractMatrix, H_QP::AbstractMatrix,
                              H_PQ::AbstractMatrix, H_PP::AbstractMatrix, E::Number)
    nP = size(H_PP, 1)
    IP = Matrix{typeof(float(E))}(I, nP, nP)
    D_PP = H_PP - E * IP
    return H_QQ - H_QP * (D_PP \ H_PQ)
end

"""
Feshbach effective Hamiltonian from split (Re, Im) continuum resolvent
R_P(E) = Delta_P(E) - (i/2) Gamma_P(E), yielding H_eff = H_QQ + Delta(E) - (i/2) Gamma(E).
"""
function feshbach_split_resolvent(H_QQ::AbstractMatrix{Float64}, H_QP::AbstractMatrix{Float64},
                                  H_PQ::AbstractMatrix{Float64},
                                  Delta_P::AbstractMatrix{Float64}, Gamma_P::AbstractMatrix{Float64})
    Delta = H_QP * Delta_P * H_PQ
    Gamma = H_QP * Gamma_P * H_PQ
    H_shift = H_QQ + Delta
    H_eff = ComplexF64.(H_shift) .- (0.5im) .* ComplexF64.(Gamma)
    return (; H_shift, Delta, Gamma, H_eff)
end

function block_hamiltonian_M(H_QQ::AbstractMatrix, H_QP::AbstractMatrix,
                             H_PQ::AbstractMatrix, H_PP::AbstractMatrix, E::Number)
    nQ = size(H_QQ, 1)
    nP = size(H_PP, 1)
    T = typeof(float(E))
    D_QQ = T.(H_QQ) - E * Matrix{T}(I, nQ, nQ)
    D_PP = T.(H_PP) - E * Matrix{T}(I, nP, nP)
    return [D_QQ T.(H_QP); T.(H_PQ) D_PP], D_QQ, D_PP
end

function berezinian_M(H_QQ::AbstractMatrix, H_QP::AbstractMatrix,
                      H_PQ::AbstractMatrix, H_PP::AbstractMatrix, E::Number)
    nQ = size(H_QQ, 1)
    nP = size(H_PP, 1)
    T = typeof(float(E))
    IQ = Matrix{T}(I, nQ, nQ)
    IP = Matrix{T}(I, nP, nP)
    D_PP = T.(H_PP) - E * IP
    H_eff = T.(H_QQ) - T.(H_QP) * (D_PP \ T.(H_PQ))
    return det(H_eff - E * IQ) / det(D_PP)
end

"""
Index-1 Drazin inverse via Schur/eigen-block splitting into invertible core + zero-eigenvalue kernel.
Works for general diagonalizable or index-1 singular matrices A.
"""
function drazin_inverse_index1(A::AbstractMatrix{Float64}; tol::Float64=1e-11)
    n = size(A, 1)
    @assert size(A, 2) == n
    if norm(A - A') <= tol * max(1.0, norm(A))
        F = eigen(Symmetric(0.5 .* (A + A')))
        inv_vals = [abs(v) > tol ? 1.0 / v : 0.0 for v in F.values]
        return F.vectors * Diagonal(inv_vals) * F.vectors'
    else
        # Complex Schur factorization A = Z * T * Z'
        S = schur(ComplexF64.(A))
        vals = diag(S.T)
        sel = abs.(vals) .> tol
        S_ord = ordschur(S, sel)
        k = count(sel)
        T_ord = S_ord.T
        Z = S_ord.Z
        if k == 0
            return zeros(Float64, n, n)
        elseif k == n
            return real.(inv(A))
        else
            T11 = T_ord[1:k, 1:k]
            T12 = T_ord[1:k, (k + 1):n]
            T22 = T_ord[(k + 1):n, (k + 1):n]
            @assert norm(T22) <= tol * max(1.0, norm(A)) "Matrix has Drazin index > 1"
            # Similarity transform block-diagonalizing T into diag(T11, 0): T11*X - X*T22 = -T12 => X = -T11 \ T12
            X = -(T11 \ T12)
            T11_inv = inv(T11)
            # In similarity basis [I X; 0 I]: T_D = [I X; 0 I] * [T11_inv 0; 0 0] * [I -X; 0 I]
            # Upper-right block of T_D is -T11_inv * X? Wait:
            # [I X; 0 I] * [A 0; 0 0] * [I -X; 0 I] = [A -A*X; 0 0]
            # Wait: check [I X; 0 I] * [T11 0; 0 0] * [I -X; 0 I] = [T11, -T11*X; 0, 0] = [T11, T12; 0, 0]!
            # So T11*X = -T12 -> -T11*X = T12! Thus T_D = [T11_inv, -T11_inv*X; 0, 0] = [T11_inv, T11_inv^2 * T12; 0, 0].
            T_D = zeros(ComplexF64, n, n)
            T_D[1:k, 1:k] = T11_inv
            T_D[1:k, (k + 1):n] = -T11_inv * X
            return real.(Z * T_D * Z')
        end
    end
end

function drazin_projectors(D_PP::AbstractMatrix{Float64}, D_PP_D::AbstractMatrix{Float64})
    nP = size(D_PP, 1)
    IP = Matrix{Float64}(I, nP, nP)
    Pi_open = D_PP * D_PP_D
    Pi_thr  = IP - Pi_open
    return Pi_open, Pi_thr
end

function feshbach_effective_H_drazin(H_QQ::AbstractMatrix{Float64}, H_QP::AbstractMatrix{Float64},
                                     H_PQ::AbstractMatrix{Float64}, H_PP::AbstractMatrix{Float64},
                                     E_thr::Float64; tol::Float64=1e-11)
    nP = size(H_PP, 1)
    D_PP = H_PP - E_thr * Matrix{Float64}(I, nP, nP)
    D_PP_D = drazin_inverse_index1(D_PP; tol=tol)
    Pi_open, Pi_thr = drazin_projectors(D_PP, D_PP_D)
    H_eff_drazin = H_QQ - H_QP * D_PP_D * H_PQ
    return (; D_PP, D_PP_D, Pi_open, Pi_thr, H_eff_drazin)
end

"""
Exact 4x4 rational benchmark matching Lean 4:
  H_QQ = [1 0; 0 3], H_QP = [1 0; 0 0.5], H_PQ = H_QP', H_PP = [2 0; 0 5], E_thr = 2.0.
"""
function verify_4x4_rational_bruhat_drazin()
    H_QQ = [1.0 0.0; 0.0 3.0]
    H_QP = [1.0 0.0; 0.0 0.5]
    H_PQ = Matrix(H_QP')
    H_PP = [2.0 0.0; 0.0 5.0]
    E_thr = 2.0

    # 1. Exact block determinant & Berezinian across non-threshold energies
    max_det_err = 0.0
    max_ber_err = 0.0
    for E in (-1.0, 0.5, 1.5, 1.99, 2.01, 2.5, 3.5)
        M_E, _, D_PP = block_hamiltonian_M(H_QQ, H_QP, H_PQ, H_PP, E)
        H_eff_E = feshbach_effective_H(H_QQ, H_QP, H_PQ, H_PP, E)
        det_M = det(M_E)
        det_fact = det(H_eff_E - E * I(2)) * det(D_PP)
        ber_E = berezinian_M(H_QQ, H_QP, H_PQ, H_PP, E)
        max_det_err = max(max_det_err, abs(det_M - det_fact))
        max_ber_err = max(max_ber_err, abs(ber_E * det(D_PP)^2 - det_M))
    end
    @assert max_det_err < 1e-13
    @assert max_ber_err < 1e-13

    # 2. Sign flip of det(D_PP) & det(H_eff - E I) vs no-flip double pole of Ber(M)
    delta_scan = [1e-2, 1e-3, 1e-4, 2.0^(-20)]
    ber_limit_exact = (-11.0 / 4.0) / 9.0  # det(M(2)) / (5-2)^2 = -11/36
    ber_pole_errs = Float64[]
    ber_sym_errs = Float64[]
    for d in delta_scan
        Em, Ep = E_thr - d, E_thr + d
        _, _, D_m = block_hamiltonian_M(H_QQ, H_QP, H_PQ, H_PP, Em)
        _, _, D_p = block_hamiltonian_M(H_QQ, H_QP, H_PQ, H_PP, Ep)
        H_m = feshbach_effective_H(H_QQ, H_QP, H_PQ, H_PP, Em)
        H_p = feshbach_effective_H(H_QQ, H_QP, H_PQ, H_PP, Ep)
        ber_m = berezinian_M(H_QQ, H_QP, H_PQ, H_PP, Em)
        ber_p = berezinian_M(H_QQ, H_QP, H_PQ, H_PP, Ep)

        @assert det(D_m) > 0.0 && det(D_p) < 0.0
        @assert det(H_m - Em * I(2)) < 0.0 && det(H_p - Ep * I(2)) > 0.0
        @assert ber_m < 0.0 && ber_p < 0.0  # NO sign flip of Berezinian
        push!(ber_pole_errs, max(abs(d^2 * ber_m - ber_limit_exact), abs(d^2 * ber_p - ber_limit_exact)))
        push!(ber_sym_errs, abs(0.5 * d^2 * (ber_m + ber_p) - ber_limit_exact))
    end
    @assert ber_pole_errs[end] < 1e-5
    @assert ber_sym_errs[end] < 1e-11

    # 3. Exact index-1 Drazin inverse & orthogonal projectors at E_thr = 2.0
    dz = feshbach_effective_H_drazin(H_QQ, H_QP, H_PQ, H_PP, E_thr)
    D = dz.D_PP
    Dd = dz.D_PP_D
    @assert abs(det(D)) < 1e-15
    @assert norm(Dd - [0.0 0.0; 0.0 1.0/3.0]) < 1e-14
    @assert norm(D * Dd - Dd * D) < 1e-14
    @assert norm(Dd * D * Dd - Dd) < 1e-14
    @assert norm(D * D * Dd - D) < 1e-14
    @assert norm(dz.Pi_open * dz.Pi_thr) < 1e-14
    @assert norm(dz.Pi_thr * dz.Pi_open) < 1e-14
    @assert norm(dz.Pi_open^2 - dz.Pi_open) < 1e-14
    @assert norm(dz.Pi_thr^2 - dz.Pi_thr) < 1e-14
    @assert norm(D * dz.Pi_thr) < 1e-14

    H_eff_expected = [1.0 0.0; 0.0 35.0 / 12.0]
    drazin_exact_err = norm(dz.H_eff_drazin - H_eff_expected)
    @assert drazin_exact_err < 1e-13

    # 4. Match symmetric principal value 0.5 * (H_eff(E_thr + delta) + H_eff(E_thr - delta))
    delta_pv = 2.0^(-20)
    H_pv = 0.5 .* (feshbach_effective_H(H_QQ, H_QP, H_PQ, H_PP, E_thr + delta_pv) +
                   feshbach_effective_H(H_QQ, H_QP, H_PQ, H_PP, E_thr - delta_pv))
    pv_match_err = norm(dz.H_eff_drazin - H_pv)
    @assert pv_match_err < 1e-13

    # 5. Rotated non-diagonal 4x4 congruence check (basis-invariant Schur/Drazin check)
    theta = 0.42
    U = [cos(theta) -sin(theta); sin(theta) cos(theta)]
    dz_rot = feshbach_effective_H_drazin(U * H_QQ * U', U * H_QP * U', U * H_PQ * U', U * H_PP * U', E_thr)
    rot_err = norm(dz_rot.H_eff_drazin - U * dz.H_eff_drazin * U')
    @assert rot_err < 1e-13

    return (; max_det_err, max_ber_err, ber_pole_err_last=ber_pole_errs[end],
              ber_sym_err_last=ber_sym_errs[end],
              drazin_exact_err, pv_match_err, rot_err,
              H_eff_drazin=dz.H_eff_drazin, D_PP_D=Dd,
              Pi_open=dz.Pi_open, Pi_thr=dz.Pi_thr)
end

"""
Wigner cusp sqrt(E - E_thr) slope discontinuity across an s-wave neutron threshold.
Evaluates Gamma_0(E), Delta_0(E), and single-channel reaction cross section sigma_reac(E)
below and above E_thr.
"""
function verify_wigner_cusp(; E_thr::Float64=2.0, A_core::Int=64, S_n::Float64=0.4531,
                              E_res::Float64=2.8, Gamma_bg::Float64=0.15)
    R_c = R0_FM * (A_core^(1/3) + 1.0)
    mu_MeV = (MN_MEV * (A_core * AMU_MEV)) / (MN_MEV + A_core * AMU_MEV)
    gw2 = wigner_limit_gamma_sq(mu_MeV, R_c)
    gamma_red = gw2 * S_n

    function observables_at(E::Float64)
        if E > E_thr
            k = sqrt(2.0 * mu_MeV * (E - E_thr)) / HBARC_MEV_FM
            x = k * R_c
            P0 = x  # exact l=0 neutron penetrability
            Gamma_n = 2.0 * P0 * gamma_red
            Delta_n = 0.0
            # Reaction cross section into background + threshold elastic cusp
            denom = (E - E_res - Delta_n)^2 + 0.25 * (Gamma_n + Gamma_bg)^2
            sigma_n = (pi / k^2) * (Gamma_n * Gamma_bg) / denom
            T_el = 1.0 - abs2(1.0 - im * Gamma_n / (E - E_res - Delta_n + 0.5im * (Gamma_n + Gamma_bg)))
            return (; k, Gamma_n, Delta_n, sigma_n, T_el)
        else
            kappa = sqrt(2.0 * mu_MeV * (E_thr - E)) / HBARC_MEV_FM
            # Analytic continuation k -> i*kappa gives real shift Delta_n = +gamma_red * kappa * R_c
            Delta_n = gamma_red * kappa * R_c
            return (; k=0.0, Gamma_n=0.0, Delta_n, sigma_n=0.0, T_el=0.0)
        end
    end

    eps_list = [2.0^(-7), 2.0^(-10), 2.0^(-13), 2.0^(-16)]
    ratios = Float64[]
    slope_jumps = Float64[]
    expected_coeff = 2.0 * gamma_red * R_c * sqrt(2.0 * mu_MeV) / HBARC_MEV_FM
    for eps in eps_list
        obs_m = observables_at(E_thr - eps)
        obs_p = observables_at(E_thr + eps)
        @assert obs_m.Gamma_n == 0.0
        @assert obs_p.Gamma_n > 0.0
        push!(ratios, obs_p.Gamma_n / sqrt(eps))
        # One-sided slope of Gamma_n at E_thr + eps vs 0 at E_thr - eps
        obs_p2 = observables_at(E_thr + 2.0 * eps)
        slope_right = (obs_p2.Gamma_n - obs_p.Gamma_n) / eps
        slope_left  = 0.0
        push!(slope_jumps, slope_right - slope_left)
    end
    cusp_rel_err = maximum(abs.(ratios .- expected_coeff)) / expected_coeff
    @assert cusp_rel_err < 1e-12
    # Slope diverges as eps -> 0+ (cusp!)
    @assert slope_jumps[end] > 10.0 * slope_jumps[1]

    return (; E_thr, R_c, gw2, expected_coeff, ratios, slope_jumps, cusp_rel_err)
end

# ==============================================================================
# 2. Pure-Julia Bessel/Neumann & Coulomb Wave Functions (Wronskian < 1e-11)
# ==============================================================================

"""
Exact pure-Julia spherical Bessel/Neumann Riccati functions F_l(0,x) = x j_l(x),
G_l(0,x) = -x y_l(x) and derivatives, verified against F' G - F G' = 1.
"""
function neutron_bessel_FG(ell::Int, x::Float64)
    @assert ell >= 0 && x > 0.0
    # Miller downward recurrence for j_l(x)
    l_max = ell + max(40, round(Int, 2.0 * x) + 20)
    j_next = 0.0
    j_curr = 1.0e-100
    j_vals = zeros(Float64, ell + 2)
    for l in l_max:-1:1
        j_prev = ((2.0 * l + 1.0) / x) * j_curr - j_next
        if l - 1 <= ell + 1
            j_vals[l] = j_prev
        end
        j_next = j_curr
        j_curr = j_prev
    end
    j0_exact = sin(x) / x
    scale = j0_exact / j_vals[1]
    j_l  = j_vals[ell + 1] * scale
    j_lp1 = j_vals[ell + 2] * scale

    # Upward recurrence for y_l(x)
    y0 = -cos(x) / x
    y1 = -cos(x) / (x * x) - sin(x) / x
    y_prev, y_curr = y0, y1
    if ell == 0
        y_l, y_lp1 = y0, y1
    else
        for l in 1:ell
            y_next = ((2.0 * l + 1.0) / x) * y_curr - y_prev
            y_prev, y_curr = y_curr, y_next
        end
        y_l, y_lp1 = y_prev, y_curr
    end

    F  = x * j_l
    Fp = (ell + 1.0) * j_l - x * j_lp1
    G  = -x * y_l
    Gp = -(ell + 1.0) * y_l + x * y_lp1
    return F, Fp, G, Gp
end

function _coulomb_cf1(ell::Int, eta::Float64, x::Float64; maxiter::Int=2500, eps::Float64=1e-15)
    tiny = 1e-300
    k = ell + 1
    S_prev = k / x + eta / k
    C = abs(S_prev) < tiny ? tiny : S_prev
    D = 0.0
    f = S_prev
    sgn = 1.0
    for _ in 1:maxiter
        k += 1
        S_cur = k / x + eta / k
        R_sq = 1.0 + (eta / (k - 1))^2
        a = -R_sq
        b = S_prev + S_cur
        D = b + a * D
        if abs(D) < tiny; D = tiny; end
        if D < 0.0; sgn = -sgn; end
        C = b + a / C
        if abs(C) < tiny; C = tiny; end
        D = 1.0 / D
        delta = C * D
        f *= delta
        S_prev = S_cur
        if abs(delta - 1.0) < eps
            return f, sgn
        end
    end
    return f, sgn
end

function _coulomb_cf2(ell::Int, eta::Float64, x::Float64; maxiter::Int=2500, eps::Float64=1e-15)
    pq = ComplexF64(0.0, 1.0 - eta / x)
    a1 = ComplexF64(1 + ell, eta) * ComplexF64(-ell, eta)
    b1 = ComplexF64(2.0 * (x - eta), 2.0)
    if a1 == 0
        return real(pq), imag(pq)
    end
    D = 1.0 / b1
    dH = a1 * D
    H = dH
    for k in 2:maxiter
        ak = ComplexF64(k + ell, eta) * ComplexF64(k - 1 - ell, eta)
        bk = ComplexF64(2.0 * (x - eta), 2.0 * k)
        D = 1.0 / (bk + ak * D)
        dH = dH * (bk * D - 1.0)
        H += dH
        if abs(dH) <= eps * abs(H)
            res = pq + (im / x) * H
            return real(res), imag(res)
        end
    end
    res = pq + (im / x) * H
    return real(res), imag(res)
end

function _coulomb_taylor_step(ell::Int, eta::Float64, r0::Float64, u0::Float64, up0::Float64, h::Float64; order::Int=24)
    L = Float64(ell * (ell + 1))
    v0 = L + 2.0 * eta * r0 - r0 * r0
    v1 = 2.0 * eta - 2.0 * r0
    v2 = -1.0
    inv_r02 = 1.0 / (r0 * r0)
    c = Vector{Float64}(undef, order + 1)
    c[1] = u0
    c[2] = up0
    for n in 0:(order - 2)
        rhs = (v0 - Float64(n * (n - 1))) * c[n + 1]
        if n >= 1
            rhs += v1 * c[n]
        end
        if n >= 2
            rhs += v2 * c[n - 1]
        end
        rhs -= 2.0 * r0 * Float64((n + 1) * n) * c[n + 2]
        c[n + 3] = rhs * inv_r02 / Float64((n + 2) * (n + 1))
    end
    u = c[order + 1]
    up = Float64(order) * c[order + 1]
    for m in (order - 1):-1:1
        u = u * h + c[m + 1]
        up = up * h + Float64(m) * c[m + 1]
    end
    u = u * h + c[1]
    return u, up
end

"""
Pure-Julia regular & irregular Coulomb wave functions F_l(eta, x), G_l(eta, x)
and derivatives F'_l, G'_l using Steed CF1/CF2 + 24th-order exact inward Taylor marching
inside the classical turning point. Satisfies |F' G - F G' - 1| < 1e-11.
"""
function coulomb_FG(ell::Int, eta::Float64, x::Float64)
    @assert ell >= 0 && eta >= 0.0 && x > 0.0
    if eta == 0.0
        return neutron_bessel_FG(ell, x)
    end
    x_tp = eta + sqrt(eta^2 + Float64(ell * (ell + 1)))
    x_match = max(x_tp + 2.0, 2.0)
    if x >= x_match
        f, sgn = _coulomb_cf1(ell, eta, x)
        p, q = _coulomb_cf2(ell, eta, x)
        gam = (f - p) / q
        F = sgn / sqrt(q * (1.0 + gam^2))
        Fp = f * F
        G = gam * F
        Gp = (p * gam - q) * F
        return F, Fp, G, Gp
    else
        f_m, sgn_m = _coulomb_cf1(ell, eta, x_match)
        p_m, q_m = _coulomb_cf2(ell, eta, x_match)
        gam_m = (f_m - p_m) / q_m
        F_m = sgn_m / sqrt(q_m * (1.0 + gam_m^2))
        G = gam_m * F_m
        Gp = (p_m * gam_m - q_m) * F_m
        r = x_match
        while r > x
            step = min(r - x, 0.2 * r)
            r_next = r - step
            G, Gp = _coulomb_taylor_step(ell, eta, r, G, Gp, -step)
            r = r_next
        end
        f, _ = _coulomb_cf1(ell, eta, x)
        F = 1.0 / (f * G - Gp)
        Fp = f * F
        return F, Fp, G, Gp
    end
end

function penetrability_P(ell::Int, eta::Float64, x::Float64)::Float64
    F, _, G, _ = coulomb_FG(ell, eta, x)
    return x / (F * F + G * G)
end

wigner_limit_gamma_sq(mu_MeV::Float64, R_c::Float64)::Float64 =
    3.0 * (HBARC_MEV_FM^2) / (2.0 * mu_MeV * R_c^2)

function partial_decay_width(E_cm_MeV::Float64, ell::Int, S_gradeP1::Float64;
                             Z1::Int=1, Z2::Int=32, A1::Int=1, A2::Int=64,
                             r0::Float64=R0_FM)
    @assert E_cm_MeV > 0.0
    m1 = (Z1 == 1 && A1 == 1) ? MP_MEV : (Z1 == 0 && A1 == 1 ? MN_MEV : Float64(A1) * AMU_MEV)
    m2 = Float64(A2) * AMU_MEV
    mu = (m1 * m2) / (m1 + m2)
    R_c = r0 * (Float64(A2)^(1/3) + Float64(A1)^(1/3))
    k = sqrt(2.0 * mu * E_cm_MeV) / HBARC_MEV_FM
    x = k * R_c
    eta = (Z1 * Z2 == 0) ? 0.0 : Float64(Z1 * Z2) * ALPHA_EM * mu / (HBARC_MEV_FM * k)
    F, Fp, G, Gp = coulomb_FG(ell, eta, x)
    wr_err = abs(Fp * G - F * Gp - 1.0)
    @assert wr_err < 1e-11 "Coulomb/Bessel Wronskian exceeded 1e-11: $wr_err"
    P_l = x / (F * F + G * G)
    gw2 = wigner_limit_gamma_sq(mu, R_c)
    Gamma = 2.0 * P_l * gw2 * S_gradeP1
    return (; Gamma_MeV=Gamma, P_l, gamma_W_sq=gw2, R_c, k, x, eta, wronskian_err=wr_err)
end

# ==============================================================================
# 3. CRC/CCBA Coherent Amplitude & gradeP2 Alpha Preformation
# ==============================================================================

function compute_crc_ccba_amplitude(A_direct::Float64, A_step1::AbstractVector{Float64},
                                    A_step2::AbstractVector{Float64},
                                    E_m::AbstractVector{Float64},
                                    Gamma_m::AbstractVector{Float64},
                                    E::Float64; w_CRC::Float64=1.0)
    G_int = [ComplexF64(w_CRC) / ComplexF64(E - E_m[m], 0.5 * Gamma_m[m]) for m in eachindex(E_m)]
    A_seq = sum(A_step2[m] * G_int[m] * A_step1[m] for m in eachindex(E_m))
    A_crc = ComplexF64(A_direct) + A_seq
    I_int = 2.0 * real(conj(ComplexF64(A_direct)) * A_seq)
    prob_direct = abs2(A_direct)
    prob_seq    = abs2(A_seq)
    prob_total  = abs2(A_crc)
    @assert abs(prob_total - (prob_direct + prob_seq + I_int)) < 1e-13
    return (; A_direct, A_seq, A_crc, I_int, prob_direct, prob_seq, prob_total)
end

"""
Alpha-cluster preformation P_alpha = P_pp(T=1) * P_nn(T=1) * O_shape^2 across
the triaxial path 64Ge(25.9 deg) -> 66Ge(30.0 deg) -> 68Se(54.0 deg).
Shape overlap O_shape is computed directly from triaxial 2+_1 / 0+ eigenstates.
"""
function compute_alpha_preformation(pGe::CorePatchParams, S_tp_phys::AbstractVector{Float64})
    # T=1 pp and nn pair preformation from the correlated low-lying P12=-1 (t,p) manifold (phys#1..4)
    P_nn_T1_full = sum(S_tp_phys)
    P_nn_T1_yrast = S_tp_phys[1]
    P_nn_T1 = sum(S_tp_phys[1:min(4, length(S_tp_phys))])
    P_pp_T1 = P_nn_T1  # N=Z=32 isospin symmetry on 64Ge core

    p64 = CorePatchParams("64Ge", pGe.A_core, pGe.J0_inv, 25.9, pGe.Q0_efm2, pGe.j_val,
                          pGe.kappa_def, pGe.g_np_align, pGe.g_pair_J0, pGe.gamma_alpha,
                          pGe.parity_split0, pGe.I_parity_scale)
    p66 = CorePatchParams("66Ge", pGe.A_core, pGe.J0_inv, 30.0, pGe.Q0_efm2, pGe.j_val,
                          pGe.kappa_def, pGe.g_np_align, pGe.g_pair_J0, pGe.gamma_alpha,
                          pGe.parity_split0, pGe.I_parity_scale)
    p68 = CorePatchParams("68Se", pGe.A_core, pGe.J0_inv, 54.0, pGe.Q0_efm2, pGe.j_val,
                          pGe.kappa_def, pGe.g_np_align, pGe.g_pair_J0, pGe.gamma_alpha,
                          pGe.parity_split0, pGe.I_parity_scale)

    # Collective 2+_1 triaxial core overlaps across 64Ge(25.9) -> 66Ge(30.0) -> 68Se(54.0)
    s2_64 = solve_grade_m2_core(2, p64)
    s2_66 = solve_grade_m2_core(2, p66)
    s2_68 = solve_grade_m2_core(2, p68)
    o_64_66 = abs(dot(s2_64.vecs[:, 1], s2_66.vecs[:, 1]))
    o_66_68 = abs(dot(s2_66.vecs[:, 1], s2_68.vecs[:, 1]))
    O_shape = o_64_66 * o_66_68
    O_shape_sq = O_shape^2
    P_alpha = P_pp_T1 * P_nn_T1 * O_shape_sq
    @assert 0.0 < P_alpha <= 1.0
    return (; P_pp_T1, P_nn_T1, P_nn_T1_yrast, P_nn_T1_full, o_64_66, o_66_68, O_shape, O_shape_sq, P_alpha)
end

# ==============================================================================
# 4. Structured Adapter Writers (Zero External Binaries)
# ==============================================================================

function write_talys_adapter(path::String, pGe::CorePatchParams,
                             ge65_levels, as66_levels, ge66_levels,
                             widths_p, widths_n, alpha_pref)
    lines = String[
        "# TALYS-compatible Feshbach Unified Input Deck (64Ge / 65Ge / 66As / 66Ge)",
        "# Generated natively by FeshbachTripotentUnified (zero external TALYS binary)",
        "projectile d",
        "element ge",
        "mass 64",
        "energy 10.0",
        "channels y",
        "outlevels y",
        "ejectiles p n d t h a",
        "preequilibrium y",
        "radialmodel 1",
        "ldmodel 1",
        "strength 1",
        "maxlevelstar 20",
        "maxlevelsbin 20",
        "#",
        "# --- Feshbach Optical & R-Matrix Parameters ---",
        @sprintf("# R_c_fm = %.4f (r0 = %.2f fm, A_core = %d)", widths_p[1].R_c, R0_FM, pGe.A_core),
        @sprintf("# gamma_W_sq_p_MeV = %.6f | gamma_W_sq_n_MeV = %.6f", widths_p[1].gamma_W_sq, widths_n[1].gamma_W_sq),
        @sprintf("# P_pp_T1 = %.6f | P_nn_T1 = %.6f | O_shape_sq = %.6f | P_alpha = %.6f",
                 alpha_pref.P_pp_T1, alpha_pref.P_nn_T1, alpha_pref.O_shape_sq, alpha_pref.P_alpha),
        "#",
        "# --- gradeP1 Discrete 64Ge(d,p)65Ge(9/2+_n) Spectroscopic Factors & Partial Widths ---",
    ]
    for k in eachindex(ge65_levels)
        lv = ge65_levels[k]
        push!(lines, @sprintf("# 65Ge 9/2+_%d: Ex=%.4f MeV | S_dp=%.4f | Gamma_p=%.6e MeV | Gamma_n=%.6e MeV",
                              k, lv.Ex_MeV, lv.S_dp, widths_p[k].Gamma_MeV, widths_n[k].Gamma_MeV))
    end
    push!(lines, "#")
    push!(lines, "# --- gradeP2 Discrete 64Ge(3He,p)66As(9+_n) & P12 Selection Rules ---")
    for lv in as66_levels
        push!(lines, @sprintf("# 66As 9+_%d: Ex=%.4f MeV | S_3Hep=%.4f | P12=%+.1f | T=%d",
                              lv.n, lv.Ex_MeV, lv.S_3Hep, lv.P12, lv.T))
    end
    push!(lines, "#")
    push!(lines, "# --- gradeP2 Discrete 64Ge(t,p)66Ge(0+_n) T=1 Cooper-Pair States ---")
    for lv in ge66_levels
        push!(lines, @sprintf("# 66Ge 0+_%d: Ex=%.4f MeV | S_tp=%.4f | P12=%+.1f",
                              lv.k, lv.Ex_MeV, lv.S_tp, lv.P12))
    end
    mkpath(dirname(path))
    write(path, join(lines, "\n") * "\n")
end

function write_gemini_adapter(path::String, pGe::CorePatchParams,
                              alpha_pref, hf_channels, cn_kin)
    payload = (
        schema = "gemini_feshbach_tripotent_adapter_v1",
        generated_by = "FeshbachTripotentUnified (pure Julia, zero external GEMINI++/CCFULL binaries)",
        compound_nucleus = (
            Z_cn = 36,
            A_cn = 72,
            symbol = "72Kr*",
            entrance_reaction = "32S + 40Ca",
            E_lab_MeV = cn_kin.E_lab_MeV,
            E_lab_mid_MeV = cn_kin.E_lab_mid_MeV,
            E_cm_MeV = cn_kin.E_cm_MeV,
            Q_fus_MeV = cn_kin.Q_fus_MeV,
            Ex_cn_MeV = cn_kin.Ex_cn_MeV,
        ),
        feshbach_parameters = (
            r0_fm = R0_FM,
            R_c_fm = hf_channels[1].R_c_fm,
            gamma_deg_64Ge = pGe.gamma_deg,
            gamma_alpha_68Se = pGe.gamma_alpha,
        ),
        preformation = (
            P_2N_T1 = alpha_pref.P_pp_T1,
            P_pp_T1 = alpha_pref.P_pp_T1,
            P_nn_T1 = alpha_pref.P_nn_T1,
            O_shape_64_66 = alpha_pref.o_64_66,
            O_shape_66_68 = alpha_pref.o_66_68,
            O_shape_sq = alpha_pref.O_shape_sq,
            P_alpha = alpha_pref.P_alpha,
        ),
        evaporation_channels = hf_channels,
        total_branching_sum = sum(c.branching_ratio for c in hf_channels),
    )
    mkpath(dirname(path))
    write(path, to_json(payload) * "\n")
end

function write_agata_adapter(path::String, pGe::CorePatchParams,
                             ge64_core, ge65_levels, as66_levels, ge66_levels, crc_summary)
    payload = (
        schema = "agata_feshbach_cascade_adapter_v1",
        generated_by = "FeshbachTripotentUnified (pure Julia, zero external binaries)",
        patch_name = pGe.name,
        gamma_deg = pGe.gamma_deg,
        ge64_core_levels = ge64_core,
        ge65_9half_plus_fragmentation = ge65_levels,
        as66_9plus_selection_levels = as66_levels,
        ge66_0plus_pair_levels = ge66_levels,
        crc_ccba_coherence = crc_summary,
    )
    mkpath(dirname(path))
    write(path, to_json(payload) * "\n")
end

# ==============================================================================
# 5. Master Unified Verification Suite
# ==============================================================================

function run_feshbach_tripotent_unified(; write_outputs::Bool=true)
    t0 = time()
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))

    logline("==========================================================================================")
    logline("Herman Feshbach Unified Nuclear Theory (1958) on 5-Graded TripotentFrame (64Ge Patch)")
    logline("==========================================================================================")

    # --- Parameters (matching FiveGradedBMTransfer & Lean certificates) ---
    pGe = CorePatchParams("64Ge_patch", 64, 0.0744, 25.9, 132.0, 4.5, 0.11, 0.25, 1.80, 54.0, 0.45, 3.5)

    # --- Solve 5-Graded Spectrum (using solve_grade_0_exact, NOT solve_grade_0_oddodd) ---
    s0_core = solve_grade_m2_core(0, pGe)
    s2_core = solve_grade_m2_core(2, pGe)
    s92_m1  = solve_grade_pm1_oddA(4.5, -1, pGe)
    s0_ge66 = solve_grade_0_exact(0, pGe; channel=:pair_T1)
    s9_as66 = solve_grade_0_exact(9, pGe; channel=:np_T0)
    se68_band = solve_grade_p2_alpha_doublet(6, pGe)

    # Core B(E2) via qualified FiveGradedBohrMottelson (never `using`)
    pGe_sim = FiveGradedBohrMottelson.CorePatchParams(
        pGe.name, pGe.A_core, pGe.J0_inv, pGe.gamma_deg, pGe.Q0_efm2, pGe.j_val,
        pGe.kappa_def, pGe.g_np_align, pGe.gamma_alpha, pGe.parity_split0, pGe.I_parity_scale
    )
    s0_sim = FiveGradedBohrMottelson.solve_grade_m2_core(0, pGe_sim)
    s2_sim = FiveGradedBohrMottelson.solve_grade_m2_core(2, pGe_sim)
    s3_sim = FiveGradedBohrMottelson.solve_grade_m2_core(3, pGe_sim)
    s4_sim = FiveGradedBohrMottelson.solve_grade_m2_core(4, pGe_sim)
    be2_21_01 = FiveGradedBohrMottelson.compute_core_BE2(s2_sim, 1, s0_sim, 1, pGe_sim)
    be2_22_21 = FiveGradedBohrMottelson.compute_core_BE2(s2_sim, 2, s2_sim, 1, pGe_sim)
    be2_22_01 = FiveGradedBohrMottelson.compute_core_BE2(s2_sim, 2, s0_sim, 1, pGe_sim)

    # --------------------------------------------------------------------------
    # PILLAR 1: TripotentFrame <-> Feshbach P+Q=1 & Bruhat-Berezinian-Drazin
    # --------------------------------------------------------------------------
    logline("\n[1] 5-Graded TripotentFrame <-> Feshbach P+Q=1 & Bruhat-Berezinian-Drazin:")
    # Transfer matrices from FiveGradedBMTransfer
    tr_dp        = transfer_gradeP1_m2_to_m1(s0_core, 1, s92_m1)
    tr_3Hed      = transfer_gradeP1_m1_to_0(s92_m1, s9_as66)
    tr_p2_as66   = transfer_gradeP2_direct(s0_core, 1, s9_as66, 9)
    tr_m1_ge66   = transfer_gradeP1_m1_to_0(s92_m1, s0_ge66)
    tr_p2_ge66   = transfer_gradeP2_direct(s0_core, 1, s0_ge66, 0)

    # Construct concrete 3-sector MatrixTripotentFrame:
    # Pm = 64Ge(0_1+) [dim 1], P0 = 65Ge(9/2+_n) [dim n1], Pp = 66As(9+_n) [dim n2]
    d_m = 1
    d_0 = length(s92_m1.energies)
    d_p = length(s9_as66.energies)
    F = make_tripotent_frame(d_m, d_0, d_p)
    @assert norm(F.Pp^2 - F.Pp) < 1e-15
    @assert norm(F.Pm^2 - F.Pm) < 1e-15
    @assert norm(F.P0^2 - F.P0) < 1e-15
    @assert norm(F.Pp * F.Pm) < 1e-15 && norm(F.Pm * F.Pp) < 1e-15
    @assert norm(F.J^3 - F.J) < 1e-15

    # Embed nuclear transfer operators X_1 (-2 -> -1) and Y_1 (-1 -> 0) into TripotentFrame
    N_tot = d_m + d_0 + d_p
    X_op = zeros(Float64, N_tot, N_tot)
    Y_op = zeros(Float64, N_tot, N_tot)
    X_op[(d_m + 1):(d_m + d_0), 1:d_m] .= reshape(tr_dp.amps, d_0, d_m)
    Y_op[(d_m + d_0 + 1):N_tot, (d_m + 1):(d_m + d_0)] .= tr_3Hed.amps

    H_diag = Diagonal(vcat(
        [0.0],
        s92_m1.energies .- s92_m1.energies[1] .+ 1.5,
        s9_as66.energies .- s9_as66.energies[1] .+ 3.0
    ))
    v_coup = 0.40
    H_trip = Matrix(H_diag) + v_coup .* (X_op + X_op' + Y_op + Y_op') +
             0.15 .* (F.Pp * (Y_op * F.P0 * X_op) * F.Pm + (F.Pp * (Y_op * F.P0 * X_op) * F.Pm)')
    res_5grade = five_grade_resolution_residual(F, H_trip)
    @assert res_5grade < 1e-14

    # Verify gradeP1(Y) * gradeP1(X) == gradeP2(Y * P0 * X) inside TripotentFrame
    gP1_prod_err = norm(gradeP1(F, Y_op) * gradeP1(F, X_op) - gradeP2(F, Y_op * F.P0 * X_op))
    @assert gP1_prod_err < 1e-14

    # Partition A: Q = P0 (doorway 65Ge), P = Pp + Pm
    idx_Q0 = (d_m + 1):(d_m + d_0)
    idx_PmPp = vcat(1:d_m, (d_m + d_0 + 1):N_tot)
    H_QQ_A = H_trip[idx_Q0, idx_Q0]
    H_QP_A = H_trip[idx_Q0, idx_PmPp]
    H_PQ_A = H_trip[idx_PmPp, idx_Q0]
    H_PP_A = H_trip[idx_PmPp, idx_PmPp]
    # Check H_QP_A lies strictly in gradeP1 + gradeM1
    H_off_A = F.P0 * H_trip * (F.Pp + F.Pm)
    @assert norm(H_off_A - (F.P0 * gradeP1(F, H_trip) * F.Pm + F.P0 * gradeM1(F, H_trip) * F.Pp)) < 1e-14

    # Split (Re, Im) Feshbach reduction at E = 3.2 + 0.30i
    E_test_c = 3.2 + 0.30im
    nP_A = length(idx_PmPp)
    R_P_plus = inv(E_test_c * Matrix{ComplexF64}(I, nP_A, nP_A) - H_PP_A)
    Delta_P_plus = real.(0.5 .* (R_P_plus + R_P_plus'))
    Gamma_P_plus = real.(1.0im .* (R_P_plus - R_P_plus'))
    Gamma_P_plus = 0.5 .* (Gamma_P_plus + Gamma_P_plus')
    split_A = feshbach_split_resolvent(H_QQ_A, H_QP_A, H_PQ_A, Delta_P_plus, Gamma_P_plus)
    H_eff_direct_A = feshbach_effective_H(H_QQ_A, H_QP_A, H_PQ_A, H_PP_A, E_test_c)
    split_err_A = norm(split_A.H_eff - H_eff_direct_A)
    gamma_eigs_A = eigvals(Symmetric(0.5 .* (split_A.Gamma + split_A.Gamma')))
    @assert split_err_A < 1e-13
    @assert minimum(gamma_eigs_A) >= -1e-13

    # Exact 4x4 Rational Bruhat-Berezinian-Drazin Benchmark
    b4 = verify_4x4_rational_bruhat_drazin()

    # Physical Partition B Drazin regularization at exact first threshold of 65Ge/66As P-space
    E_thr_phys = eigvals(Symmetric(H_PP_A))[1]
    dz_phys = feshbach_effective_H_drazin(H_QQ_A, H_QP_A, H_PQ_A, H_PP_A, E_thr_phys)
    @assert norm(dz_phys.D_PP * dz_phys.Pi_thr) < 1e-12 * max(1.0, norm(dz_phys.D_PP))
    @assert norm(dz_phys.Pi_open * dz_phys.Pi_thr) < 1e-10
    delta_phys_pv = 1e-3
    H_pv_phys = 0.5 .* (feshbach_effective_H(H_QQ_A, H_QP_A, H_PQ_A, H_PP_A, E_thr_phys + delta_phys_pv) +
                        feshbach_effective_H(H_QQ_A, H_QP_A, H_PQ_A, H_PP_A, E_thr_phys - delta_phys_pv))
    phys_pv_err = norm(dz_phys.H_eff_drazin - H_pv_phys)
    @assert phys_pv_err < 1e-7

    # Wigner cusp sqrt(E - E_thr) slope discontinuity
    cusp = verify_wigner_cusp(; E_thr=2.0, A_core=pGe.A_core, S_n=tr_dp.S_fac[1])

    logline(@sprintf("  TripotentFrame 5-grade resolution residual : %.2e | gradeP1*gradeP1=gradeP2: %.2e",
                     res_5grade, gP1_prod_err))
    logline(@sprintf("  Split (Re,Im) H_eff err: %.2e | min eig(Gamma)=%.3e >= 0",
                     split_err_A, minimum(gamma_eigs_A)))
    logline(@sprintf("  4x4 Bruhat-Berezinian-Drazin: det_err=%.2e, ber_err=%.2e, pole_err=%.2e, pv_err=%.2e",
                     b4.max_det_err, b4.max_ber_err, b4.ber_pole_err_last, b4.pv_match_err))
    logline(@sprintf("  Wigner cusp sqrt(E-E_thr) coeff=%.4f MeV^(1/2) (rel_err=%.2e, slope_jump_ratio=%.1fx)",
                     cusp.expected_coeff, cusp.cusp_rel_err, cusp.slope_jumps[end] / cusp.slope_jumps[1]))

    # --------------------------------------------------------------------------
    # PILLAR 2: 1N/2N Channels, Reciprocity, CRC/CCBA, & P12 Selection Rules
    # --------------------------------------------------------------------------
    logline("\n[2] 1N/2N Transfer, Detailed-Balance Reciprocity, CRC/CCBA, & P12=-1 Selection Rules:")

    # 1N Macfarlane-French sum rules
    sum_S_dp = sum(tr_dp.S_fac)
    sum_G_2p = 0.0
    for If in 2.5:1.0:6.5
        sol_f = solve_grade_pm1_oddA(If, -1, pGe)
        sum_G_2p += sum(transfer_gradeP1_m2_to_m1(s2_core, 1, sol_f).G_str)
    end
    @assert abs(sum_S_dp - 1.0) < 1e-13
    @assert abs(sum_G_2p - 10.0) < 1e-12

    # Pickup reciprocity: (2 I_i + 1) S_pick = (2 I_f + 1) S_str = G_str
    # (d,p) <-> (p,d): I_i = 0, I_f = 9/2
    Ii_dp, If_dp = 0.0, 4.5
    A_pick_pd = sqrt((2 * If_dp + 1) / (2 * Ii_dp + 1)) .* tr_dp.amps
    S_pick_pd = abs2.(A_pick_pd)
    recip_err_pd = maximum(abs, (2 * Ii_dp + 1) .* S_pick_pd .- (2 * If_dp + 1) .* tr_dp.S_fac)
    # (3He,d) <-> (d,3He): I_i = 9/2, I_f = 9
    Ii_3Hed, If_3Hed = 4.5, 9.0
    A_pick_d3He = sqrt((2 * If_3Hed + 1) / (2 * Ii_3Hed + 1)) .* tr_3Hed.amps[:, 1]
    S_pick_d3He = abs2.(A_pick_d3He)
    recip_err_d3He = maximum(abs, (2 * Ii_3Hed + 1) .* S_pick_d3He .- (2 * If_3Hed + 1) .* tr_3Hed.S_fac[:, 1])
    @assert recip_err_pd < 1e-13
    @assert recip_err_d3He < 1e-13

    # 2N (t,p) and (3He,p) + Lean rational certificate agreement (< 5e-5)
    ge65_Ex = s92_m1.energies .- s92_m1.energies[1]
    lean_S_65Ge = [4531/10000, 4/10000, 3525/10000, 208/10000]
    for n in 1:4
        @assert abs(tr_dp.S_fac[n] - lean_S_65Ge[n]) < 5e-5
    end

    ge66_phys_idx = [n for n in 1:length(s0_ge66.energies) if exchange_parity(s0_ge66, n) < -0.5]
    E0_ge66 = s0_ge66.energies[ge66_phys_idx[1]]
    lean_S_66Ge = [4614/10000, 3142/10000, 3/10000, 1241/10000]
    for k in 1:4
        n = ge66_phys_idx[k]
        @assert exchange_parity(s0_ge66, n) < -0.99
        @assert abs(tr_p2_ge66.S_fac[n] - lean_S_66Ge[k]) < 5e-5
    end

    as66_Ex = s9_as66.energies .- s9_as66.energies[1]
    as66_P12 = [exchange_parity(s9_as66, n) for n in 1:length(s9_as66.energies)]
    lean_S_66As = [3111/10000, 117/10000, 3405/10000, 0.0]
    for n in 1:4
        @assert abs(tr_p2_as66.S_fac[n] - lean_S_66As[n]) < 5e-5
    end
    # P12 = -1.00 on 66As(9+_4) at 5.669 MeV forces S(3He, p) = 0.0000
    @assert abs(as66_Ex[4] - 5669/1000) < 5e-4
    @assert as66_P12[4] < -0.999
    @assert tr_p2_as66.S_fac[4] < 1e-13

    # Coherent CRC/CCBA closure at G_int === 1: max |A_seq - A_direct| < 1e-13
    seq_ge66_closure = tr_m1_ge66.amps * tr_dp.amps
    seq_as66_closure = tr_3Hed.amps * tr_dp.amps
    crc_closure_tp   = maximum(abs, seq_ge66_closure .- tr_p2_ge66.amps)
    crc_closure_3hep = maximum(abs, seq_as66_closure .- tr_p2_as66.amps)
    @assert crc_closure_tp < 1e-13
    @assert crc_closure_3hep < 1e-13

    # Finite propagator CRC/CCBA scan on 66As(9+_1) and 66Ge(0+_1)
    Gamma_int = fill(0.35, length(ge65_Ex))
    crc_as66_res = compute_crc_ccba_amplitude(tr_p2_as66.amps[1], tr_dp.amps, tr_3Hed.amps[1, :],
                                              ge65_Ex, Gamma_int, 2.50; w_CRC=1.0)
    crc_as66_destructive = compute_crc_ccba_amplitude(tr_p2_as66.amps[1], tr_dp.amps, tr_3Hed.amps[1, :],
                                                      ge65_Ex, Gamma_int, -1.50; w_CRC=1.0)
    @assert crc_as66_res.I_int > 0.0
    @assert crc_as66_destructive.I_int < 0.0
    crc_ge66_res = compute_crc_ccba_amplitude(tr_p2_ge66.amps[ge66_phys_idx[1]], tr_dp.amps,
                                              tr_m1_ge66.amps[ge66_phys_idx[1], :],
                                              ge65_Ex, Gamma_int, 2.50; w_CRC=1.0)

    logline(@sprintf("  Macfarlane-French: sumS(0+->9/2+)=%.12f | sumG(2+->If)=%.12f", sum_S_dp, sum_G_2p))
    logline(@sprintf("  Pickup Reciprocity Err: (d,p)<->(p,d)=%.2e | (3He,d)<->(d,3He)=%.2e",
                     recip_err_pd, recip_err_d3He))
    logline(@sprintf("  CRC Closure (G_int=1): (t,p)=%.2e | (3He,p)=%.2e", crc_closure_tp, crc_closure_3hep))
    logline(@sprintf("  CRC Finite Prop (E=2.50 MeV, 66As 9+_1): |A_dir|^2=%.4f, |A_seq|^2=%.4f, I_int=%+.4f, |A_CRC|^2=%.4f",
                     crc_as66_res.prob_direct, crc_as66_res.prob_seq, crc_as66_res.I_int, crc_as66_res.prob_total))
    logline(@sprintf("  P12=-1 Selection on 66As(9+_4, Ex=%.3f MeV): P12=%+.4f -> S(3He,p)=%.2e (T=1)",
                     as66_Ex[4], as66_P12[4], tr_p2_as66.S_fac[4]))

    # --------------------------------------------------------------------------
    # PILLAR 3: Partial Widths, Coulomb Wronskian, Preformation, & Adapters
    # --------------------------------------------------------------------------
    logline("\n[3] Partial Decay Widths Gamma_{p/n}, Coulomb Wronskian, & gradeP2 Preformation:")

    # Test pure-Julia Bessel/Neumann & Coulomb Wronskian across l=0..4 & sub/above-barrier
    max_wr_err = 0.0
    for ell in (0, 1, 2, 4)
        for (eta, x) in ((0.0, 0.4), (0.0, 5.0), (1.8, 1.5), (3.5, 4.0), (6.0, 12.0), (10.0, 2.5))
            F, Fp, G, Gp = coulomb_FG(ell, eta, x)
            wr = abs(Fp * G - F * Gp - 1.0)
            max_wr_err = max(max_wr_err, wr)
        end
    end
    @assert max_wr_err < 1e-11

    # Partial widths for 65Ge(9/2+_{1..4}) at E_cm = 4.5 MeV (ell = 4 for 0g_{9/2})
    E_cm_decay = 4.5
    widths_p = [partial_decay_width(E_cm_decay, 4, tr_dp.S_fac[k]; Z1=1, Z2=32, A1=1, A2=64) for k in 1:4]
    widths_n = [partial_decay_width(E_cm_decay, 4, tr_dp.S_fac[k]; Z1=0, Z2=32, A1=1, A2=64) for k in 1:4]

    # Full Macfarlane-French width sum rule over all 9/2+ states: sum Gamma_n = 2 P_l gamma_W^2
    all_widths_n = [partial_decay_width(E_cm_decay, 4, s; Z1=0, Z2=32, A1=1, A2=64).Gamma_MeV for s in tr_dp.S_fac]
    all_widths_p = [partial_decay_width(E_cm_decay, 4, s; Z1=1, Z2=32, A1=1, A2=64).Gamma_MeV for s in tr_dp.S_fac]
    unit_n = partial_decay_width(E_cm_decay, 4, 1.0; Z1=0, Z2=32, A1=1, A2=64).Gamma_MeV
    unit_p = partial_decay_width(E_cm_decay, 4, 1.0; Z1=1, Z2=32, A1=1, A2=64).Gamma_MeV
    width_sum_err_n = abs(sum(all_widths_n) - unit_n)
    width_sum_err_p = abs(sum(all_widths_p) - unit_p)
    @assert width_sum_err_n < 1e-13
    @assert width_sum_err_p < 1e-13
    @assert all(w.Gamma_MeV >= 0.0 for w in widths_p)
    @assert all(w.Gamma_MeV >= 0.0 for w in widths_n)

    # gradeP2 Preformation (2N and alpha-cluster across 64Ge -> 66Ge -> 68Se)
    S_tp_phys_vals = [tr_p2_ge66.S_fac[n] for n in ge66_phys_idx]
    alpha_pref = compute_alpha_preformation(pGe, S_tp_phys_vals)
    P_2N_T0 = sum(tr_p2_as66.S_fac[n] for n in 1:4 if as66_P12[n] > 0.5)
    @assert 0.0 < alpha_pref.P_pp_T1 <= 1.0
    @assert 0.0 < P_2N_T0 <= 1.0
    @assert 0.0 < alpha_pref.P_alpha <= 1.0

    # Hauser-Feshbach evaporation channels for 32S + 40Ca -> 72Kr* at E_lab = 125 MeV
    dM_S32, dM_Ca40, dM_Kr72 = -26.0155, -34.8464, -53.9410
    Q_fus = (dM_S32 + dM_Ca40) - dM_Kr72
    E_lab = 125.0
    E_lab_mid = 119.0
    E_cm_cn = E_lab_mid * (40.0 / 72.0)
    Ex_cn = E_cm_cn + Q_fus
    cn_kin = (E_lab_MeV=E_lab, E_lab_mid_MeV=E_lab_mid, E_cm_MeV=E_cm_cn, Q_fus_MeV=Q_fus, Ex_cn_MeV=Ex_cn)

    # Compound exit channels: p, n, alpha (effective barrier-scaled transmissions)
    w_cn_p = partial_decay_width(8.5, 4, tr_dp.S_fac[1]; Z1=1, Z2=35, A1=1, A2=71)
    w_cn_n = partial_decay_width(8.5, 4, tr_dp.S_fac[1]; Z1=0, Z2=36, A1=1, A2=71)
    w_cn_a = partial_decay_width(14.0, 0, alpha_pref.P_alpha; Z1=2, Z2=34, A1=4, A2=68)
    # Optical / R-matrix transmission T_l = 4 P_l / (1 + P_l)^2 in (0, 1]
    T_vec = [4.0 * w_cn_p.P_l / (1.0 + w_cn_p.P_l)^2,
             4.0 * w_cn_n.P_l / (1.0 + w_cn_n.P_l)^2,
             (4.0 * w_cn_a.P_l / (1.0 + w_cn_a.P_l)^2) * alpha_pref.P_alpha]
    T_sum = sum(T_vec)
    hf_channels = [
        (name="p", Z_ej=1, A_ej=1, ell=4, E_cm_MeV=8.5, R_c_fm=w_cn_p.R_c,
         P_l=w_cn_p.P_l, Gamma_MeV=w_cn_p.Gamma_MeV, T_l=T_vec[1], branching_ratio=T_vec[1]/T_sum),
        (name="n", Z_ej=0, A_ej=1, ell=4, E_cm_MeV=8.5, R_c_fm=w_cn_n.R_c,
         P_l=w_cn_n.P_l, Gamma_MeV=w_cn_n.Gamma_MeV, T_l=T_vec[2], branching_ratio=T_vec[2]/T_sum),
        (name="alpha", Z_ej=2, A_ej=4, ell=0, E_cm_MeV=14.0, R_c_fm=w_cn_a.R_c,
         P_l=w_cn_a.P_l, Gamma_MeV=w_cn_a.Gamma_MeV, T_l=T_vec[3], branching_ratio=T_vec[3]/T_sum),
    ]
    @assert abs(sum(c.branching_ratio for c in hf_channels) - 1.0) < 1e-14

    logline(@sprintf("  Max Coulomb/Bessel Wronskian error : %.2e (< 1e-11)", max_wr_err))
    logline(@sprintf("  65Ge(9/2+_1) widths (E_cm=%.1f MeV, l=4): Gamma_p=%.4e MeV | Gamma_n=%.4e MeV",
                     E_cm_decay, widths_p[1].Gamma_MeV, widths_n[1].Gamma_MeV))
    logline(@sprintf("  Width Sum-Rule Err: Gamma_n=%.2e | Gamma_p=%.2e", width_sum_err_n, width_sum_err_p))
    logline(@sprintf("  Preformation: P_2N(T=1)=%.4f, P_2N(T=0)=%.4f, O_shape^2=%.4f -> P_alpha=%.4f",
                     alpha_pref.P_pp_T1, P_2N_T0, alpha_pref.O_shape_sq, alpha_pref.P_alpha))
    logline(@sprintf("  68Se(C+alpha) yrast E(2+)=%.3f MeV, E(4+)=%.3f MeV", se68_band[3].E, se68_band[5].E))

    # Build structured tables for adapters
    ge64_core_tbl = [
        (state="2+_1", Ex_MeV=s2_sim.energies[1], BE2_to_01_Wu=be2_21_01.BE2_Wu),
        (state="2+_2", Ex_MeV=s2_sim.energies[2], BE2_to_21_Wu=be2_22_21.BE2_Wu, BE2_to_01_Wu=be2_22_01.BE2_Wu),
        (state="3+_1", Ex_MeV=s3_sim.energies[1]),
        (state="4+_1", Ex_MeV=s4_sim.energies[1]),
        (state="5-_1_ref", Ex_MeV=3.717, tau_ps=16.8, M2_fraction=0.93, E1_fraction=0.07),
    ]
    ge65_levels = [
        (n=k, J_pi="9/2+", Ex_MeV=ge65_Ex[k], S_dp=tr_dp.S_fac[k], G_dp=tr_dp.G_str[k],
         Gamma_p_MeV=widths_p[k].Gamma_MeV, Gamma_n_MeV=widths_n[k].Gamma_MeV,
         dominant_gamma=(k == 1 ? "gs" : "E2/M1 -> 9/2+_1"))
        for k in 1:4
    ]
    as66_levels = [
        (n=n, J_pi="9+", Ex_MeV=as66_Ex[n], S_3Hep=tr_p2_as66.S_fac[n],
         S_3Hed_from_92_1=tr_3Hed.S_fac[n, 1], P12=as66_P12[n],
         T=(as66_P12[n] > 0.0 ? 0 : 1),
         selection_rule=(as66_P12[n] < 0.0 ? "P12=-1_forbidden_3Hep_allowed_isovector_M1_to_T0" : "P12=+1_allowed_3Hep_T0"))
        for n in 1:4
    ]
    ge66_levels = [
        (k=k, idx=ge66_phys_idx[k], J_pi="0+",
         Ex_MeV=s0_ge66.energies[ge66_phys_idx[k]] - E0_ge66,
         S_tp=tr_p2_ge66.S_fac[ge66_phys_idx[k]],
         P12=exchange_parity(s0_ge66, ge66_phys_idx[k]))
        for k in 1:4
    ]
    crc_summary = (
        closure_err_tp = crc_closure_tp,
        closure_err_3hep = crc_closure_3hep,
        E_eval_constructive_MeV = 2.50,
        prob_direct_as66_1 = crc_as66_res.prob_direct,
        prob_seq_as66_1 = crc_as66_res.prob_seq,
        interference_as66_1 = crc_as66_res.I_int,
        prob_crc_as66_1 = crc_as66_res.prob_total,
        E_eval_destructive_MeV = -1.50,
        interference_destructive_as66_1 = crc_as66_destructive.I_int,
        prob_crc_ge66_1 = crc_ge66_res.prob_total,
    )

    if write_outputs
        write_talys_adapter(TALYS_ADAPTER, pGe, ge65_levels, as66_levels, ge66_levels,
                            widths_p, widths_n, alpha_pref)
        write_gemini_adapter(GEMINI_ADAPTER, pGe, alpha_pref, hf_channels, cn_kin)
        write_agata_adapter(AGATA_ADAPTER, pGe, ge64_core_tbl, ge65_levels, as66_levels,
                            ge66_levels, crc_summary)
    end

    elapsed = time() - t0
    logline(@sprintf("\nRuntime: %.2f s", elapsed))
    logline("ALL_FESHBACH_TRIPOTENT_UNIFIED_CHECKS_PASSED")
    if write_outputs
        mkpath(dirname(REPORT_PATH))
        write(REPORT_PATH, join(lines, "\n") * "\n")
    end

    return (;
        F, res_5grade, gP1_prod_err, split_err_A, gamma_eigs_A,
        b4, phys_pv_err, cusp,
        sum_S_dp, sum_G_2p, recip_err_pd, recip_err_d3He,
        crc_closure_tp, crc_closure_3hep,
        crc_as66_res, crc_as66_destructive, crc_ge66_res,
        max_wr_err, widths_p, widths_n, width_sum_err_n, width_sum_err_p,
        alpha_pref, P_2N_T0, hf_channels,
        ge65_levels, as66_levels, ge66_levels,
        elapsed,
    )
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    FeshbachTripotentUnified.run_feshbach_tripotent_unified(; write_outputs=true)
end
