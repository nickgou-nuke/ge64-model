# SPDX-License-Identifier: Apache-2.0
# Cayley-IMSRG, Discrete-Gradient Metriplectic Brackets, & Narain O(d,d) η-Cayley Verification
# Companion to Lean 4 module: InfoGeometry.Nuclear.CayleyImsrgDiscreteMetriplecticBridge

using LinearAlgebra
using Printf
using Random
using SparseArrays

if !isdefined(Main, :NuclearV2)
    if Base.find_package("NuclearV2") !== nothing
        using NuclearV2
    else
        include(joinpath(@__DIR__, "src", "NuclearV2.jl"))
        using .NuclearV2
    end
end

const ShellModel = NuclearV2.ShellModel
const CayleyIMSRG2 = NuclearV2.ShellModel.CayleyIMSRG2
const Ozaki2 = NuclearV2.Ozaki2
const Ozaki2CRT = NuclearV2.Ozaki2CRT

const SNT_GE64_CA40_PATH = joinpath(@__DIR__, "Ge64_Ca40core_chiEFT.snt")
const SNT_MG24_O16_PATH = joinpath(@__DIR__, "Mg24_O16core_chiEFT.snt")
const CAYLEY_REPORT_PATH = joinpath(@__DIR__, "runs", "cayley_imsrg_discrete_metriplectic_report.txt")

# ==============================================================================
# Ozaki-II CRT + Newton-Schulz Helpers (Delegated to NuclearV2.Ozaki2 & CayleyIMSRG2)
# ==============================================================================

function ozaki2_mul_cpu(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64};
                        num_moduli::Int=16, use_ozaki2::Bool=true)::Matrix{Float64}
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2
    C = Matrix{Float64}(undef, M, N)
    A_m = Matrix{Float64}(A)
    B_m = Matrix{Float64}(B)
    if use_ozaki2
        Ozaki2.crt_dgemm!(Ozaki2.CPUBackend(; num_moduli=num_moduli), C, A_m, B_m)
    else
        mul!(C, A_m, B_m)
    end
    return C
end

function ns_inverse_ozaki2(A::AbstractMatrix{Float64};
                           tol::Float64=1e-13, maxiter::Int=40,
                           use_ozaki2::Bool=true, num_moduli::Int=16)::Matrix{Float64}
    return CayleyIMSRG2.ns_inverse_ozaki2(
        A; tol=tol, maxiter=maxiter, use_ozaki2=use_ozaki2,
        backend=Ozaki2.CPUBackend(; num_moduli=num_moduli)
    )
end

function ozaki2_complex_mul(A::AbstractMatrix{ComplexF64}, B::AbstractMatrix{ComplexF64};
                            num_moduli::Int=16, use_ozaki2::Bool=true)::Matrix{ComplexF64}
    return CayleyIMSRG2.ozaki2_complex_mul(
        A, B; use_ozaki2=use_ozaki2,
        backend=Ozaki2.CPUBackend(; num_moduli=num_moduli)
    )
end

function ns_inverse_ozaki2_complex(A::AbstractMatrix{ComplexF64};
                                   tol::Float64=1e-13, maxiter::Int=40,
                                   use_ozaki2::Bool=true, num_moduli::Int=16)::Matrix{ComplexF64}
    return CayleyIMSRG2.ns_inverse_ozaki2_complex(
        A; tol=tol, maxiter=maxiter, use_ozaki2=use_ozaki2,
        backend=Ozaki2.CPUBackend(; num_moduli=num_moduli)
    )
end

# ==============================================================================
# Part A: SVD-Free, BCH-Free Cayley-IMSRG vs. Magnus-2 BCH on Nuclear Pairing+Q
# ==============================================================================

function build_nuclear_pairing_quadrupole_H(n_levels::Int, g_pair::Float64, chi_q::Float64)
    n_occ = div(n_levels, 2)
    eps = vcat(collect(range(-4.0, -1.0, length=n_occ)),
               collect(range(1.0, 4.0, length=n_levels - n_occ)))
    H0 = Matrix(Diagonal(eps))
    P = zeros(Float64, n_levels, n_levels)
    for i in 1:n_occ
        P[i, i] = 1.0
    end
    Q = 1.0 .* I(n_levels) - P

    rng = MersenneTwister(134076)
    A = randn(rng, n_levels, n_levels)
    A = 0.5 .* (A + A')
    V_pair = -g_pair .* (ones(n_levels, n_levels) .- Matrix{Float64}(I, n_levels, n_levels)) ./ n_levels
    V_quad = -chi_q .* (A / sqrt(n_levels))
    H = Symmetric(0.5 .* ((H0 + V_pair + V_quad) + (H0 + V_pair + V_quad)'))
    return Matrix(H), P, Q
end

function run_cayley_imsrg_benchmark(log_lines::Vector{String})
    msg_hdr = "[Part A] SVD-Free Cayley-IMSRG vs. Magnus-2 BCH (dim=64 nuclear pairing+Q):"
    println(msg_hdr); push!(log_lines, msg_hdr)
    H_init, P, Q = build_nuclear_pairing_quadrupole_H(64, 0.45, 0.30)
    evals_exact = sort(eigvals(Symmetric(H_init)))

    H_c = copy(H_init)
    U_tot = Matrix{Float64}(I, 64, 64)
    ds = 0.02
    max_unit_err = 0.0
    od_norm_init = norm(P * H_c * Q + Q * H_c * P)
    for _ in 1:250
        H_diag = P * H_c * P + Q * H_c * Q
        H_od   = P * H_c * Q + Q * H_c * P
        η = H_diag * H_od - H_od * H_diag
        scale = min(ds, 0.12 / max(norm(η), 1e-12))
        Ω = -(0.5 * scale) .* η
        U_step = (I - Ω) / (I + Ω)
        max_unit_err = max(max_unit_err, norm(U_step' * U_step - I))
        H_c = U_step * H_c * U_step'
        H_c = 0.5 .* (H_c + H_c')
        U_tot = U_step * U_tot
    end
    od_norm_final = norm(P * H_c * Q + Q * H_c * P)
    evals_cayley = sort(eigvals(Symmetric(H_c)))
    spec_err_cayley = maximum(abs.(evals_cayley .- evals_exact))

    H_bch = copy(H_init)
    for _ in 1:250
        H_diag = P * H_bch * P + Q * H_bch * Q
        H_od   = P * H_bch * Q + Q * H_bch * P
        η = H_diag * H_od - H_od * H_diag
        scale = min(ds, 0.12 / max(norm(η), 1e-12))
        Ω = scale .* η
        c1 = Ω * H_bch - H_bch * Ω
        c2 = Ω * c1 - c1 * Ω
        H_bch = 0.5 .* ((H_bch + c1 + 0.5 .* c2) + (H_bch + c1 + 0.5 .* c2)')
    end
    evals_bch = sort(eigvals(Symmetric(H_bch)))
    spec_err_bch = maximum(abs.(evals_bch .- evals_exact))

    l1 = @sprintf("  ||H_od||_F : init=%.4e -> final=%.4e (decoupled factor=%.2e)",
                  od_norm_init, od_norm_final, od_norm_final / od_norm_init)
    l2 = @sprintf("  Cayley-IMSRG : max||U'U - I||=%.2e | spectral_err=%.2e", max_unit_err, spec_err_cayley)
    l3 = @sprintf("  Magnus-2 BCH : spectral_err=%.2e (BCH truncation drift)", spec_err_bch)
    for l in (l1, l2, l3); println(l); push!(log_lines, l); end
    @assert max_unit_err < 1e-14
    @assert spec_err_cayley < 1e-13
    @assert od_norm_final < 1e-6 * od_norm_init
    @assert spec_err_cayley < 1e-6 * spec_err_bch
end

# ==============================================================================
# Part B: Gonzalez Discrete-Gradient Metriplectic Flow (ΔE = 0, ΔS >= 0)
# ==============================================================================

function run_discrete_metriplectic_benchmark(log_lines::Vector{String})
    msg_hdr = "\n[Part B] Gonzalez Discrete-Gradient Metriplectic Flow (finite Δt=0.25):"
    println(msg_hdr); push!(log_lines, msg_hdr)
    N = 16
    eps = collect(range(-2.0, 2.0, length=N))
    rng = MersenneTwister(42)
    V = 0.08 .* (A -> 0.5 * (A + A'))(randn(rng, N, N))

    H_fn(n) = dot(eps, n) + 0.5 * dot(n, V * n)
    S_fn(n) = -sum(ni * log(ni) + (1.0 - ni) * log(1.0 - ni) for ni in n)
    dH_disc(n1, n0) = eps .+ 0.5 .* (V * (n1 .+ n0))
    function dS_disc(n1, n0)
        dn = n1 .- n0
        g_mid = [-log(0.5*(n1[i]+n0[i]) / (1.0 - 0.5*(n1[i]+n0[i]))) for i in 1:N]
        dn2 = dot(dn, dn)
        if dn2 < 1e-28
            return g_mid
        end
        dS_exact = S_fn(n1) - S_fn(n0)
        return g_mid .+ ((dS_exact - dot(g_mid, dn)) / dn2) .* dn
    end

    J_raw = randn(rng, N, N); J_raw = 0.05 .* (J_raw - J_raw') ./ sqrt(N)
    M_raw = randn(rng, N, N); M_raw = 0.04 .* ((M_raw' * M_raw) ./ N .+ 0.05 .* I(N))

    n = fill(0.5, N) .+ 0.25 .* sin.(collect(1:N))
    E0 = H_fn(n)
    max_dE = 0.0
    min_dS = Inf
    dt = 0.25
    for _ in 1:40
        n_next = copy(n)
        for _ in 1:16
            dH = dH_disc(n_next, n)
            dS = dS_disc(n_next, n)
            ndS = dot(dS, dS); ndH = dot(dH, dH)
            P_S = I(N) - (dS * dS') ./ max(ndS, 1e-15)
            P_H = I(N) - (dH * dH') ./ max(ndH, 1e-15)
            J_eff = P_S * J_raw * P_S
            M_eff = P_H * M_raw * P_H
            n_next = n .+ dt .* (J_eff * dH .+ M_eff * dS)
        end
        dE = abs(H_fn(n_next) - E0)
        dS_step = S_fn(n_next) - S_fn(n)
        max_dE = max(max_dE, dE)
        min_dS = min(min_dS, dS_step)
        n = n_next
    end
    l1 = @sprintf("  40 steps (Δt=%.2f): max|H(n_k) - H(n_0)|=%.2e | min(S(n_{k+1}) - S(n_k))=%.2e (>= 0)",
                  dt, max_dE, min_dS)
    println(l1); push!(log_lines, l1)
    @assert max_dE < 1e-13
    @assert min_dS >= -1e-15
end

# ==============================================================================
# Part C: Narain O(d,d) & Twisted-Plabic η-Cayley Lattice Conservation
# ==============================================================================

function run_narain_eta_cayley_benchmark(log_lines::Vector{String})
    msg_hdr = "\n[Part C] Narain O(d,d) & Twisted-Plabic η-Cayley Isometry (d=16, 32x32):"
    println(msg_hdr); push!(log_lines, msg_hdr)
    d = 16
    η = Diagonal(vcat(ones(d), -ones(d))) |> Matrix
    rng = MersenneTwister(2026)
    A = randn(rng, 2d, 2d)
    B = A - η * A' * η
    Ω = 0.05 .* B
    skew_err = norm(Ω' * η + η * Ω)
    C = (I - Ω) / (I + Ω)
    narain_err = norm(C' * η * C - η)

    v_int = Float64.(rand(rng, -5:5, 2d))
    q_before = dot(v_int, η * v_int)
    v_after = C * v_int
    q_after = dot(v_after, η * v_after)
    l1 = @sprintf("  ||Ω'η + ηΩ||=%.2e | ||C'ηC - η||=%.2e | |v'ηv - (Cv)'η(Cv)|=%.2e",
                  skew_err, narain_err, abs(q_after - q_before))
    println(l1); push!(log_lines, l1)
    @assert skew_err < 1e-14
    @assert narain_err < 1e-14
    @assert abs(q_after - q_before) < 1e-13
end

# ==============================================================================
# Part D: Ge64_Ca40core_chiEFT.snt NO2B White/Wegner Cayley-IMSRG + Ozaki-II/NS
# ==============================================================================

function white_arctan_generator(H::Matrix{Float64}, occ_idx::Vector{Int}, virt_idx::Vector{Int},
                                V_diag_en::Union{Nothing, Matrix{Float64}}=nothing)
    n = size(H, 1)
    η = zeros(Float64, n, n)
    for i in occ_idx, a in virt_idx
        hai = H[a, i]
        abs(hai) < 1e-15 && continue
        Δ = H[a, a] - H[i, i] - (V_diag_en === nothing ? 0.0 : V_diag_en[a, i])
        θ = abs(Δ) < 1e-12 ? (sign(hai) * (pi / 4.0)) : (0.5 * atan(2.0 * hai, Δ))
        η[a, i] = θ
        η[i, a] = -θ
    end
    return η
end

function run_cayley_imsrg_flow(H_init::Matrix{Float64}, P::Matrix{Float64},
                               occ_idx::Vector{Int}, virt_idx::Vector{Int};
                               mode::Symbol=:white,
                               V_diag_en::Union{Nothing, Matrix{Float64}}=nothing,
                               use_ozaki2::Bool=true,
                               max_steps::Int=100,
                               tol_rel::Float64=1e-10,
                               ds_init::Float64=0.05,
                               shift_diag::Float64=0.0)
    n = size(H_init, 1)
    Q = Matrix{Float64}(I, n, n) .- P
    H = copy(H_init)
    if shift_diag != 0.0
        H = H .- shift_diag .* Matrix{Float64}(I, n, n)
    end
    U_tot = Matrix{Float64}(I, n, n)
    I_n = Matrix{Float64}(I, n, n)
    od0 = norm(P * H * Q + Q * H * P)
    max_unit_err = 0.0
    steps_taken = 0
    diag_H = diag(H)
    span_d = maximum(diag_H) - minimum(diag_H)
    ds_bound = mode == :wegner ? min(ds_init, 1.55 / max(span_d^2, 1.0)) : 1.0

    for step in 1:max_steps
        Hod = copy(H)
        Hod[occ_idx, occ_idx] .= 0.0
        Hod[virt_idx, virt_idx] .= 0.0
        if norm(Hod) <= tol_rel * max(od0, 1e-15)
            break
        end
        steps_taken = step
        if mode == :white
            η = white_arctan_generator(H, occ_idx, virt_idx, V_diag_en)
            ds = 1.0
        else
            Hd = H .- Hod
            η = Hd * Hod - Hod * Hd
            ds = min(ds_bound, 0.25 / max(norm(η), 1e-12))
        end
        Ω = -(0.5 * ds) .* η
        if use_ozaki2
            W = ns_inverse_ozaki2(I_n .+ Ω; tol=1e-13, use_ozaki2=true)
            U_step = ozaki2_mul_cpu(I_n .- Ω, W; use_ozaki2=true)
            max_unit_err = max(max_unit_err, norm(U_step' * U_step - I_n))
            HU = ozaki2_mul_cpu(H, transpose(U_step); use_ozaki2=true)
            H = ozaki2_mul_cpu(U_step, HU; use_ozaki2=true)
            U_tot = ozaki2_mul_cpu(U_step, U_tot; use_ozaki2=true)
        else
            U_step = (I_n .- Ω) / (I_n .+ Ω)
            if step == 1 || step % 50 == 0
                max_unit_err = max(max_unit_err, norm(U_step' * U_step - I_n))
            end
            H = U_step * H * transpose(U_step)
            U_tot = U_step * U_tot
        end
        H = 0.5 .* (H .+ transpose(H))
    end
    if shift_diag != 0.0
        H = H .+ shift_diag .* Matrix{Float64}(I, n, n)
    end
    od_final = norm(P * H * Q + Q * H * P)
    max_unit_err = max(max_unit_err, norm(U_tot' * U_tot - I_n))
    return (; H, U_tot, od0, od_final, max_unit_err, steps_taken)
end

function run_magnus2_bch_flow(H_init::Matrix{Float64}, P::Matrix{Float64},
                              occ_idx::Vector{Int}, virt_idx::Vector{Int};
                              mode::Symbol=:white,
                              V_diag_en::Union{Nothing, Matrix{Float64}}=nothing,
                              max_steps::Int=100, tol_rel::Float64=1e-10,
                              ds_init::Float64=0.05, shift_diag::Float64=0.0)
    n = size(H_init, 1)
    Q = Matrix{Float64}(I, n, n) .- P
    H = copy(H_init)
    if shift_diag != 0.0
        H = H .- shift_diag .* Matrix{Float64}(I, n, n)
    end
    od0 = norm(P * H * Q + Q * H * P)
    max_d = maximum(abs.(diag(H)))
    ds_bound = mode == :wegner ? min(ds_init, 0.85 / max(max_d^2, 1.0)) : 1.0
    steps_taken = 0
    for step in 1:max_steps
        Hod = P * H * Q + Q * H * P
        norm(Hod) <= tol_rel * max(od0, 1e-15) && break
        steps_taken = step
        if mode == :white
            η = white_arctan_generator(H, occ_idx, virt_idx, V_diag_en)
            Ω = η
        else
            Hd = P * H * P + Q * H * Q
            η = Hd * Hod - Hod * Hd
            ds = min(ds_bound, 0.25 / max(norm(η), 1e-12))
            Ω = ds .* η
        end
        c1 = Ω * H - H * Ω
        c2 = Ω * c1 - c1 * Ω
        H = 0.5 .* ((H .+ c1 .+ 0.5 .* c2) .+ transpose(H .+ c1 .+ 0.5 .* c2))
    end
    if shift_diag != 0.0
        H = H .+ shift_diag .* Matrix{Float64}(I, n, n)
    end
    od_final = norm(P * H * Q + Q * H * P)
    return (; H, od0, od_final, steps_taken)
end

function run_rk4_imsrg_flow(H_init::Matrix{Float64}, P::Matrix{Float64},
                            occ_idx::Vector{Int}, virt_idx::Vector{Int};
                            mode::Symbol=:white,
                            V_diag_en::Union{Nothing, Matrix{Float64}}=nothing,
                            max_steps::Int=100, tol_rel::Float64=1e-10,
                            ds_step::Float64=0.25, shift_diag::Float64=0.0)
    n = size(H_init, 1)
    Q = Matrix{Float64}(I, n, n) .- P
    H = copy(H_init)
    if shift_diag != 0.0
        H = H .- shift_diag .* Matrix{Float64}(I, n, n)
    end
    od0 = norm(P * H * Q + Q * H * P)
    rhs(X) = begin
        if mode == :white
            η = white_arctan_generator(X, occ_idx, virt_idx, V_diag_en)
        else
            Hod = copy(X); Hod[occ_idx, occ_idx] .= 0.0; Hod[virt_idx, virt_idx] .= 0.0
            Hd = X .- Hod
            η = Hd * Hod - Hod * Hd
        end
        return η * X - X * η
    end
    steps_taken = 0
    for step in 1:max_steps
        Hod = P * H * Q + Q * H * P
        norm(Hod) <= tol_rel * max(od0, 1e-15) && break
        steps_taken = step
        k1 = rhs(H)
        k2 = rhs(H .+ (0.5 * ds_step) .* k1)
        k3 = rhs(H .+ (0.5 * ds_step) .* k2)
        k4 = rhs(H .+ ds_step .* k3)
        H = H .+ (ds_step / 6.0) .* (k1 .+ 2.0 .* k2 .+ 2.0 .* k3 .+ k4)
        H = 0.5 .* (H .+ transpose(H))
    end
    if shift_diag != 0.0
        H = H .+ shift_diag .* Matrix{Float64}(I, n, n)
    end
    od_final = norm(P * H * Q + Q * H * P)
    return (; H, od0, od_final, steps_taken)
end

function build_ge64_no2b_and_hf(data)
    N = length(data.morbs)
    spe = data.spe
    V = data.V
    V_hf_mat = sparse(reshape(permutedims(V, (1, 3, 4, 2)), N * N, N * N))
    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]

    # 1. Un-rotated prolate shell-model reference P0 (12p + 12n in 0f7/2|m|<=5/2 + 1p3/2 + 0f5/2|m|=1/2)
    occ0 = [m.idx for m in data.morbs if
        (m.orbit in (1, 6) && abs(m.m2) <= 5) ||
        (m.orbit in (2, 7)) ||
        (m.orbit in (3, 8) && abs(m.m2) == 1)]
    virt0 = setdiff(collect(1:N), occ0)
    P0 = zeros(Float64, N, N)
    for i in occ0; P0[i, i] = 1.0; end
    Gamma0 = reshape(V_hf_mat * collect(vec(transpose(P0))), N, N)
    Gamma0 = 0.5 .* (Gamma0 .+ transpose(Gamma0))
    f0 = 0.5 .* (diagm(spe) .+ Gamma0 .+ transpose(diagm(spe) .+ Gamma0))
    E0_unrot = dot(spe, diag(P0)) + 0.5 * dot(P0, Gamma0)
    V_diag_en0 = zeros(Float64, N, N)
    for a in 1:N, i in 1:N
        V_diag_en0[a, i] = V[a, i, a, i]
    end

    # 2. Converged 24-nucleon (12p + 12n) deformed axial Hartree-Fock reference C_HF in O(60)
    rng = MersenneTwister(42)
    K_seed = zeros(Float64, N, N)
    for p in idx_p, q in idx_p
        if p < q && data.morbs[p].m2 == data.morbs[q].m2 && data.orbits[data.morbs[p].orbit].l == data.orbits[data.morbs[q].orbit].l
            K_seed[p, q] = 0.45 * randn(rng); K_seed[q, p] = -K_seed[p, q]
        end
    end
    for p in idx_n, q in idx_n
        if p < q && data.morbs[p].m2 == data.morbs[q].m2 && data.orbits[data.morbs[p].orbit].l == data.orbits[data.morbs[q].orbit].l
            K_seed[p, q] = 0.45 * randn(rng); K_seed[q, p] = -K_seed[p, q]
        end
    end
    U_seed = exp(K_seed)
    P_hf = U_seed * P0 * transpose(U_seed)
    C_hf = copy(U_seed)
    E0_hf = E0_unrot
    f_hf_diag = zeros(Float64, N)
    hf_od_res = Inf
    for _ in 1:250
        Gamma = reshape(V_hf_mat * collect(vec(transpose(P_hf))), N, N)
        Gamma = 0.5 .* (Gamma .+ transpose(Gamma))
        f_cur = 0.5 .* (diagm(spe) .+ Gamma .+ transpose(diagm(spe) .+ Gamma))
        E0_hf = dot(spe, diag(P_hf)) + 0.5 * dot(P_hf, Gamma)
        Fp = eigen(Symmetric(f_cur[idx_p, idx_p]))
        Fn = eigen(Symmetric(f_cur[idx_n, idx_n]))
        C_new = zeros(Float64, N, N)
        C_new[idx_p, idx_p] .= Fp.vectors
        C_new[idx_n, idx_n] .= Fn.vectors
        occ_cols = vcat(idx_p[1:12], idx_n[1:12])
        P_new = C_new[:, occ_cols] * transpose(C_new[:, occ_cols])
        if norm(P_new - P_hf) < 1e-12
            C_hf = C_new
            P_hf = P_new
            f_hf_mat = transpose(C_hf) * f_cur * C_hf
            f_hf_diag = diag(f_hf_mat)
            hf_od_res = norm(f_hf_mat - Diagonal(f_hf_diag))
            break
        end
        P_hf = 0.5 .* P_hf .+ 0.5 .* P_new
    end

    return (; N, occ0, virt0, P0, f0, E0_unrot, V_diag_en0,
              C_hf, E0_hf, f_hf_diag, hf_od_res, idx_p, idx_n)
end

function run_part_d_chieft_cayley_imsrg(data, log_lines::Vector{String})
    @assert length(data.morbs) == 60 && length(data.tbmes) == 858 && data.max_j_err < 1e-14

    m = build_ge64_no2b_and_hf(data)
    N = m.N
    msg_hdr = @sprintf("\n[Part D] Ge64_Ca40core_chiEFT.snt NO2B Cayley-IMSRG + Ozaki-II CRT + NS (N_m=%d, TBMEs=%d, J-err=%.2e):",
                       N, length(data.tbmes), data.max_j_err)
    println(msg_hdr); push!(log_lines, msg_hdr)

    # ---- Tier D1a: 1B NO2B White-arctan vs Wegner Cayley-IMSRG on un-rotated P0 ----
    evals_1b = sort(eigvals(Symmetric(m.f0)))
    shift_1b = 0.5 * (minimum(diag(m.f0)) + maximum(diag(m.f0)))
    res_d1a_w = run_cayley_imsrg_flow(m.f0, m.P0, m.occ0, m.virt0;
                                      mode=:white, V_diag_en=m.V_diag_en0,
                                      use_ozaki2=true, max_steps=80, tol_rel=1e-10)
    # Wegner decoupling by exact Tz sector (p, n) -> embed into 60x60 + Ozaki-II+NS polish & check
    U_d1a_g_raw = zeros(Float64, N, N)
    weg1b_steps = 0
    for sub_idx in (m.idx_p, m.idx_n)
        sub_occ = [l for (l, k) in enumerate(sub_idx) if k in m.occ0]
        sub_virt = [l for (l, k) in enumerate(sub_idx) if k in m.virt0]
        ns = length(sub_idx)
        Ps = zeros(Float64, ns, ns); for l in sub_occ; Ps[l, l] = 1.0; end
        rw = run_cayley_imsrg_flow(m.f0[sub_idx, sub_idx], Ps, sub_occ, sub_virt;
                                   mode=:wegner, use_ozaki2=false, max_steps=2000, tol_rel=1e-10, ds_init=0.02)
        weg1b_steps = max(weg1b_steps, rw.steps_taken)
        U_d1a_g_raw[sub_idx, sub_idx] .= rw.U_tot
    end
    H_d1a_g_raw = U_d1a_g_raw * m.f0 * transpose(U_d1a_g_raw)
    # Polish + verify Tier D1a Wegner via Ozaki-II CRT + Newton-Schulz
    res_d1a_g_pol = run_cayley_imsrg_flow(H_d1a_g_raw, m.P0, m.occ0, m.virt0;
                                          mode=:wegner, use_ozaki2=true, max_steps=5,
                                          tol_rel=1e-12, ds_init=0.02, shift_diag=shift_1b)
    U_d1a_g = ozaki2_mul_cpu(res_d1a_g_pol.U_tot, U_d1a_g_raw; use_ozaki2=true)
    H_d1a_g = ozaki2_mul_cpu(U_d1a_g, ozaki2_mul_cpu(m.f0, transpose(U_d1a_g); use_ozaki2=true); use_ozaki2=true)
    H_d1a_g = 0.5 .* (H_d1a_g .+ transpose(H_d1a_g))
    u_err_d1a_g = norm(ozaki2_mul_cpu(transpose(U_d1a_g), U_d1a_g; use_ozaki2=true) .- Matrix{Float64}(I, N, N))
    Q0_1b = Matrix{Float64}(I, N, N) .- m.P0
    od_d1a_g = norm(m.P0 * H_d1a_g * Q0_1b + Q0_1b * H_d1a_g * m.P0)

    res_d1a_bch = run_magnus2_bch_flow(m.f0, m.P0, m.occ0, m.virt0;
                                       mode=:white, V_diag_en=m.V_diag_en0, max_steps=80, tol_rel=1e-11)
    res_d1a_rk4 = run_rk4_imsrg_flow(m.f0, m.P0, m.occ0, m.virt0;
                                     mode=:white, V_diag_en=m.V_diag_en0, max_steps=700, tol_rel=1e-10, ds_step=0.04)

    spec_d1a_w = maximum(abs.(sort(eigvals(Symmetric(res_d1a_w.H))) .- evals_1b))
    spec_d1a_g = maximum(abs.(sort(eigvals(Symmetric(H_d1a_g))) .- evals_1b))
    spec_d1a_bch = maximum(abs.(sort(eigvals(Symmetric(res_d1a_bch.H))) .- evals_1b))
    spec_d1a_rk4 = maximum(abs.(sort(eigvals(Symmetric(res_d1a_rk4.H))) .- evals_1b))

    l_d1a_1 = @sprintf("  Tier D1a (1B un-rotated P0, ||f_od||_init=%.4f MeV, E0_HF=%.4f MeV, ||f_od^HF||=%.2e):",
                       res_d1a_w.od0, m.E0_hf, m.hf_od_res)
    l_d1a_2 = @sprintf("    White-arctan (Ozaki-II+NS, %2d steps): ||f_od||=%.2e | ||U'U-I||=%.2e | spec_err=%.2e",
                       res_d1a_w.steps_taken, res_d1a_w.od_final, res_d1a_w.max_unit_err, spec_d1a_w)
    l_d1a_3 = @sprintf("    Wegner       (Ozaki-II+NS, %3d steps): ||f_od||=%.2e | ||U'U-I||=%.2e | spec_err=%.2e",
                       weg1b_steps, od_d1a_g, u_err_d1a_g, spec_d1a_g)
    l_d1a_4 = @sprintf("    Cross-checks: Magnus-2 BCH spec_err=%.2e (||f_od||=%.2e) | RK4 ODE spec_err=%.2e (||f_od||=%.2e)",
                       spec_d1a_bch, res_d1a_bch.od_final, spec_d1a_rk4, res_d1a_rk4.od_final)
    for l in (l_d1a_1, l_d1a_2, l_d1a_3, l_d1a_4); println(l); push!(log_lines, l); end

    @assert res_d1a_w.od0 > 1.0
    @assert res_d1a_w.max_unit_err < 1e-12 && res_d1a_w.od_final < 1e-8 * res_d1a_w.od0 && spec_d1a_w < 1e-11
    @assert u_err_d1a_g < 1e-12 && od_d1a_g < 1e-8 * res_d1a_w.od0 && spec_d1a_g < 1e-11
    @assert res_d1a_rk4.od_final < 1e-8 * res_d1a_rk4.od0 && spec_d1a_rk4 < 1e-6

    # ---- Tier D1b: Converged-HF NO2B M2=0 2-body pair-channel decoupling (H_2b) ----
    C = m.C_hf
    V = data.V
    T1 = reshape(transpose(C) * reshape(V, N, N^3), N, N, N, N)
    T2 = permutedims(reshape(transpose(C) * reshape(permutedims(T1, (2,1,3,4)), N, N^3), N, N, N, N), (2,1,3,4))
    T3 = permutedims(reshape(transpose(C) * reshape(permutedims(T2, (3,1,2,4)), N, N^3), N, N, N, N), (2,3,1,4))
    V_hf = permutedims(reshape(transpose(C) * reshape(permutedims(T3, (4,1,2,3)), N, N^3), N, N, N, N), (2,3,4,1))

    mu_p = 0.5 * (maximum(m.f_hf_diag[m.idx_p[1:12]]) + minimum(m.f_hf_diag[m.idx_p[13:30]]))
    mu_n = 0.5 * (maximum(m.f_hf_diag[m.idx_n[1:12]]) + minimum(m.f_hf_diag[m.idx_n[13:30]]))
    f_gc = copy(m.f_hf_diag)
    f_gc[m.idx_p] .-= mu_p
    f_gc[m.idx_n] .-= mu_n

    m2_hf = [data.morbs[argmax(abs.(C[:, a]))].m2 for a in 1:N]
    tz_hf = [data.morbs[argmax(abs.(C[:, a]))].tz for a in 1:N]
    occ_set = Set(vcat(m.idx_p[1:12], m.idx_n[1:12]))
    hh = [(a, b) for a in 1:N for b in (a+1):N if (a in occ_set) && (b in occ_set) && m2_hf[a] + m2_hf[b] == 0]
    pp = [(a, b) for a in 1:N for b in (a+1):N if !(a in occ_set) && !(b in occ_set) && m2_hf[a] + m2_hf[b] == 0]
    pairs = vcat(hh, pp)
    np = length(pairs); nhh = length(hh)
    H2b = zeros(Float64, np, np)
    for I_idx in 1:np, J_idx in 1:np
        a, b = pairs[I_idx]; c, d_i = pairs[J_idx]
        val = V_hf[a, b, c, d_i]
        if I_idx == J_idx
            val += f_gc[a] + f_gc[b]
        end
        H2b[I_idx, J_idx] = val
    end
    H2b = 0.5 .* (H2b .+ transpose(H2b))
    P2 = zeros(Float64, np, np); for i in 1:nhh; P2[i, i] = 1.0; end
    occ2 = collect(1:nhh); virt2 = collect((nhh+1):np)
    evals_2b = sort(eigvals(Symmetric(H2b)))

    # Decouple both White-arctan (Ozaki-II+NS every step) and Wegner across exact Tz sectors (pp, nn, pn),
    # then assemble full 124x124 U_tot and verify via full 124x124 Ozaki-II CRT multiplication.
    U2_white = zeros(Float64, np, np)
    U2_weg = zeros(Float64, np, np)
    white_steps_max = 0
    weg_steps_max = 0
    u_err_white_2b = 0.0
    for tz_tot in (-2, 2, 0)
        sub_idx = [k for k in 1:np if (tz_hf[pairs[k][1]] + tz_hf[pairs[k][2]]) == tz_tot]
        sub_hh = [l for (l, k) in enumerate(sub_idx) if k <= nhh]
        sub_pp = [l for (l, k) in enumerate(sub_idx) if k > nhh]
        ns = length(sub_idx)
        Ps = zeros(Float64, ns, ns); for l in sub_hh; Ps[l, l] = 1.0; end
        Hs = H2b[sub_idx, sub_idx]
        r_wh = run_cayley_imsrg_flow(Hs, Ps, sub_hh, sub_pp;
                                     mode=:white, use_ozaki2=true, max_steps=60, tol_rel=1e-10)
        white_steps_max = max(white_steps_max, r_wh.steps_taken)
        u_err_white_2b = max(u_err_white_2b, r_wh.max_unit_err)
        U2_white[sub_idx, sub_idx] .= r_wh.U_tot

        rw = run_cayley_imsrg_flow(Hs, Ps, sub_hh, sub_pp;
                                   mode=:wegner, use_ozaki2=false, max_steps=4500, tol_rel=1e-9, ds_init=0.01)
        weg_steps_max = max(weg_steps_max, rw.steps_taken)
        U2_weg[sub_idx, sub_idx] .= rw.U_tot
    end
    Q2 = Matrix{Float64}(I, np, np) .- P2
    H2_white = ozaki2_mul_cpu(U2_white, ozaki2_mul_cpu(H2b, transpose(U2_white); use_ozaki2=true); use_ozaki2=true)
    H2_white = 0.5 .* (H2_white .+ transpose(H2_white))
    u_err_white_2b = max(u_err_white_2b, norm(ozaki2_mul_cpu(transpose(U2_white), U2_white; use_ozaki2=true) .- Matrix{Float64}(I, np, np)))
    od_white_2b = norm(P2 * H2_white * Q2 + Q2 * H2_white * P2)
    od0_2b = norm(P2 * H2b * Q2 + Q2 * H2b * P2)

    H2_weg = ozaki2_mul_cpu(U2_weg, ozaki2_mul_cpu(H2b, transpose(U2_weg); use_ozaki2=true); use_ozaki2=true)
    H2_weg = 0.5 .* (H2_weg .+ transpose(H2_weg))
    UtU_weg = ozaki2_mul_cpu(transpose(U2_weg), U2_weg; use_ozaki2=true)
    u_err_weg_2b = norm(UtU_weg .- Matrix{Float64}(I, np, np))
    od_weg_2b = norm(P2 * H2_weg * Q2 + Q2 * H2_weg * P2)

    res_d1b_bch = run_magnus2_bch_flow(H2b, P2, occ2, virt2; mode=:white, max_steps=60, tol_rel=1e-11)
    res_d1b_rk4 = run_rk4_imsrg_flow(H2b, P2, occ2, virt2; mode=:white, max_steps=500, tol_rel=1e-10, ds_step=0.07)

    spec_d1b_w = maximum(abs.(sort(eigvals(Symmetric(H2_white))) .- evals_2b))
    spec_d1b_g = maximum(abs.(sort(eigvals(Symmetric(H2_weg))) .- evals_2b))
    spec_d1b_bch = maximum(abs.(sort(eigvals(Symmetric(res_d1b_bch.H))) .- evals_2b))
    spec_d1b_rk4 = maximum(abs.(sort(eigvals(Symmetric(res_d1b_rk4.H))) .- evals_2b))

    l_d1b_1 = @sprintf("  Tier D1b (Converged-HF NO2B M2=0 H_2b, dim=%d [hh=%d, pp=%d], ||H_2b,od||_init=%.4f MeV):",
                       np, nhh, np - nhh, od0_2b)
    l_d1b_2 = @sprintf("    White-arctan (Ozaki-II+NS, %2d steps): ||H_od||=%.2e | ||U'U-I||=%.2e | spec_err=%.2e",
                       white_steps_max, od_white_2b, u_err_white_2b, spec_d1b_w)
    l_d1b_3 = @sprintf("    Wegner       (Ozaki-II chk, %4d stp): ||H_od||=%.2e | ||U'U-I||=%.2e | spec_err=%.2e",
                       weg_steps_max, od_weg_2b, u_err_weg_2b, spec_d1b_g)
    l_d1b_4 = @sprintf("    Cross-checks: Magnus-2 BCH spec_err=%.2e (||H_od||=%.2e) | RK4 ODE spec_err=%.2e (||H_od||=%.2e)",
                       spec_d1b_bch, res_d1b_bch.od_final, spec_d1b_rk4, res_d1b_rk4.od_final)
    for l in (l_d1b_1, l_d1b_2, l_d1b_3, l_d1b_4); println(l); push!(log_lines, l); end

    @assert od0_2b > 1.0
    @assert u_err_white_2b < 1e-12 && od_white_2b < 1e-8 * od0_2b && spec_d1b_w < 1e-11
    @assert u_err_weg_2b < 1e-12 && od_weg_2b < 1e-8 * od0_2b && spec_d1b_g < 1e-11
    @assert res_d1b_rk4.od_final < 1e-8 * res_d1b_rk4.od0 && spec_d1b_rk4 < 1e-6

    # ---- Tier D2: Exact Diagonalization (ED) Active-Space Cross-Check ----
    # 1) 25x25 J=0 seniority-0 (5p x 5n shells) 2p+2n exact paired Hamiltonian
    function j0_pair_state(o::Int)
        ks = [k for k in 1:(N ÷ 2) if data.morbs[2k - 1].orbit == o]
        j2 = data.orbits[o].j2
        w = Float64[isodd((j2 - data.morbs[2k - 1].m2) ÷ 2) ? -1.0 : 1.0 for k in ks]
        w ./= norm(w)
        return [(2k - 1, 2k) for k in ks], w
    end
    p_sh = [j0_pair_state(o) for o in 1:5]
    n_sh = [j0_pair_state(o) for o in 6:10]
    basis25 = [(ip, in_i) for ip in 1:5 for in_i in 1:5]
    H_ED = zeros(Float64, 25, 25)
    for A in 1:25, B in 1:25
        ipA, inA = basis25[A]; ipB, inB = basis25[B]
        ppA, wpA = p_sh[ipA]; ppB, wpB = p_sh[ipB]
        pnA, wnA = n_sh[inA]; pnB, wnB = n_sh[inB]
        val = 0.0
        if A == B
            for (k, (p1, p2)) in enumerate(ppA); val += wpA[k]^2 * (data.spe[p1] + data.spe[p2]); end
            for (k, (n1, n2)) in enumerate(pnA); val += wnA[k]^2 * (data.spe[n1] + data.spe[n2]); end
            for (kp, (p1, p2)) in enumerate(ppA), (kn, (n1, n2)) in enumerate(pnA)
                val += (wpA[kp]^2 * wnA[kn]^2) * (V[p1,n1,p1,n1] + V[p1,n2,p1,n2] + V[p2,n1,p2,n1] + V[p2,n2,p2,n2])
            end
        end
        if inA == inB
            for (kA, (p1, p2)) in enumerate(ppA), (kB, (q1, q2)) in enumerate(ppB)
                val += wpA[kA] * wpB[kB] * V[p1, p2, q1, q2]
            end
        end
        if ipA == ipB
            for (kA, (n1, n2)) in enumerate(pnA), (kB, (m1, m2)) in enumerate(pnB)
                val += wnA[kA] * wnB[kB] * V[n1, n2, m1, m2]
            end
        end
        H_ED[A, B] = val
    end
    H_ED = 0.5 .* (H_ED .+ transpose(H_ED))
    perm25 = sortperm(diag(H_ED))
    H_ED = H_ED[perm25, perm25]
    E0_ED = eigvals(Symmetric(H_ED))[1]
    P_ed = zeros(Float64, 25, 25); P_ed[1, 1] = 1.0
    occ_ed = [1]; virt_ed = collect(2:25)

    res_ed_w = run_cayley_imsrg_flow(H_ED, P_ed, occ_ed, virt_ed;
                                     mode=:white, use_ozaki2=true, max_steps=80, tol_rel=1e-13)
    res_ed_g = run_cayley_imsrg_flow(H_ED, P_ed, occ_ed, virt_ed;
                                     mode=:wegner, use_ozaki2=false, max_steps=8000, tol_rel=1e-11,
                                     ds_init=0.05, shift_diag=H_ED[1, 1])
    # Verify Wegner U_tot via Ozaki-II CRT
    H_ed_g_oz = ozaki2_mul_cpu(res_ed_g.U_tot, ozaki2_mul_cpu(H_ED, transpose(res_ed_g.U_tot); use_ozaki2=true); use_ozaki2=true)
    u_err_ed_g = norm(ozaki2_mul_cpu(transpose(res_ed_g.U_tot), res_ed_g.U_tot; use_ozaki2=true) .- Matrix{Float64}(I, 25, 25))
    res_ed_bch = run_magnus2_bch_flow(H_ED, P_ed, occ_ed, virt_ed;
                                      mode=:white, max_steps=80, tol_rel=1e-13)

    dE_ed_w = abs(res_ed_w.H[1, 1] - E0_ED)
    dE_ed_g = abs(H_ed_g_oz[1, 1] - E0_ED)
    dE_ed_bch = abs(res_ed_bch.H[1, 1] - E0_ED)

    # 2) Also verify (1p3/2, 0f5/2, 1p1/2) 2p+2n 36x36 m-pair ED with exact Δ=0 degeneracy guard
    p_pr = [(2k-1, 2k) for k in 1:(N ÷ 2) if data.morbs[2k-1].orbit in (2, 3, 4)]
    n_pr = [(2k-1, 2k) for k in 1:(N ÷ 2) if data.morbs[2k-1].orbit in (7, 8, 9)]
    b36 = [(ip, in_i) for ip in 1:6 for in_i in 1:6]
    H36 = zeros(Float64, 36, 36)
    for A in 1:36, B in 1:36
        ipA, inA = b36[A]; ipB, inB = b36[B]
        ap1, ap2 = p_pr[ipA]; bp1, bp2 = p_pr[ipB]
        an1, an2 = n_pr[inA]; bn1, bn2 = n_pr[inB]
        v36 = 0.0
        if A == B
            v36 += data.spe[ap1] + data.spe[ap2] + data.spe[an1] + data.spe[an2]
            v36 += V[ap1,an1,ap1,an1] + V[ap1,an2,ap1,an2] + V[ap2,an1,ap2,an1] + V[ap2,an2,ap2,an2]
        end
        if inA == inB; v36 += V[ap1, ap2, bp1, bp2]; end
        if ipA == ipB; v36 += V[an1, an2, bn1, bn2]; end
        H36[A, B] = v36
    end
    H36 = 0.5 .* (H36 .+ transpose(H36))
    perm36 = sortperm(diag(H36))
    H36 = H36[perm36, perm36]
    E0_36 = eigvals(Symmetric(H36))[1]
    P36 = zeros(Float64, 36, 36); P36[1, 1] = 1.0
    res_36_w = run_cayley_imsrg_flow(H36, P36, [1], collect(2:36);
                                     mode=:white, use_ozaki2=true, max_steps=140, tol_rel=1e-12)
    dE_36_w = abs(res_36_w.H[1, 1] - E0_36)

    l_d2_1 = @sprintf("  Tier D2 (Exact Diagonalization vs Cayley-IMSRG, 25x25 J=0 E0_ED=%.8f MeV):", E0_ED)
    l_d2_2 = @sprintf("    White-arctan (Ozaki-II+NS, %2d steps): |E0-E0_ED|=%.2e MeV | ||H_od||=%.2e | ||U'U-I||=%.2e",
                      res_ed_w.steps_taken, dE_ed_w, res_ed_w.od_final, res_ed_w.max_unit_err)
    l_d2_3 = @sprintf("    Wegner       (Ozaki-II chk, %4d stp): |E0-E0_ED|=%.2e MeV | ||H_od||=%.2e | ||U'U-I||=%.2e",
                      res_ed_g.steps_taken, dE_ed_g, res_ed_g.od_final, u_err_ed_g)
    l_d2_4 = @sprintf("    Magnus-2 BCH (%2d steps): |E0-E0_ED|=%.2e MeV | ||H_od||=%.2e",
                      res_ed_bch.steps_taken, dE_ed_bch, res_ed_bch.od_final)
    l_d2_5 = @sprintf("    36x36 (1p3/2,0f5/2,1p1/2) Δ=0-guarded White-arctan: |E0-E0_ED|=%.2e MeV | ||H_od||=%.2e",
                      dE_36_w, res_36_w.od_final)
    for l in (l_d2_1, l_d2_2, l_d2_3, l_d2_4, l_d2_5); println(l); push!(log_lines, l); end

    @assert dE_ed_w < 1e-10 && res_ed_w.od_final < 1e-10 && res_ed_w.max_unit_err < 1e-12
    @assert dE_ed_g < 1e-10 && res_ed_g.od_final < 1e-10 && u_err_ed_g < 1e-12
    @assert res_ed_bch.od_final < 1e-10 && dE_ed_w < 1e-6 * dE_ed_bch
    @assert dE_36_w < 1e-10 && res_36_w.od_final < 1e-10 && res_36_w.max_unit_err < 1e-12

    # ---- Tier D3: Real Coupled 2-Body NO2B Cayley-IMSRG(2) via NuclearV2.ShellModel.CayleyIMSRG2 ----
    @assert isfile(SNT_MG24_O16_PATH) "Missing sd-shell .snt file: $SNT_MG24_O16_PATH"
    snt_mg = ShellModel.load_snt_mscheme(SNT_MG24_O16_PATH; A_target=24)
    ed_22o = CayleyIMSRG2.exact_diagonalize_snt(snt_mg; n_p=0, n_n=6, m2_tot=0)
    occ_22o = copy(snt_mg.orb_to_morbs[4])
    res_22o_w = CayleyIMSRG2.cayley_imsrg2_flow(
        snt_mg, occ_22o; mode=:white, ds=0.75, max_steps=80, tol_rel=1e-9, use_ozaki2=true
    )
    n_idx_mg = [mb.idx for mb in snt_mg.morbs if mb.tz > 0]
    H0_22o_n = CayleyIMSRG2.normal_order_bare(
        0.0, diagm(snt_mg.spe[n_idx_mg]), snt_mg.V[n_idx_mg, n_idx_mg, n_idx_mg, n_idx_mg], collect(1:6)
    )
    res_22o_g = CayleyIMSRG2.cayley_imsrg2_flow(
        H0_22o_n; mode=:wegner, ds=0.002, max_steps=950, tol_rel=1e-8, max_step_norm=0.1, use_ozaki2=false
    )

    snt_ne = ShellModel.load_snt_mscheme(SNT_MG24_O16_PATH; A_target=20)
    ed_20ne = CayleyIMSRG2.exact_diagonalize_snt(snt_ne; n_p=2, n_n=2, m2_tot=0)
    occ_seed_ne = [mb.idx for mb in snt_ne.morbs if mb.orbit in (1, 4) && abs(mb.m2) == 1]
    hf_ne = CayleyIMSRG2.solve_hf_reference(snt_ne; n_p=2, n_n=2, occ_seed=occ_seed_ne, seed=7)
    res_20ne_w = CayleyIMSRG2.cayley_imsrg2_flow(
        snt_ne, hf_ne; mode=:white, ds=0.75, max_steps=200, tol_rel=1e-8, use_ozaki2=true, ozaki2_contractions=false
    )

    hf_ge = CayleyIMSRG2.solve_hf_reference(data; n_p=12, n_n=12, occ_seed=m.occ0, seed=42)
    res_ge_w = CayleyIMSRG2.cayley_imsrg2_flow(
        data, hf_ge; mode=:white, ds=0.8, max_steps=110, tol_rel=1e-8, use_ozaki2=true, ozaki2_contractions=false
    )

    l_d3_1 = "  Tier D3 (Genuine Coupled NO2B 2-Body Cayley-IMSRG(2) via NuclearV2.ShellModel.CayleyIMSRG2):"
    l_d3_2 = @sprintf("    22O  (closed 0d5/2, White, %2d steps): E0=%.6f MeV (ED=%.6f, Δ=%.2e) | rel_od=%.2e | ||U'U-I||=%.2e | ||C'SC-S||=%.2e",
                      res_22o_w.steps_taken, res_22o_w.E0, ed_22o.E0, abs(res_22o_w.E0 - ed_22o.E0),
                      res_22o_w.rel_decouple, res_22o_w.max_unit_err_1b, res_22o_w.max_krein_err_2b)
    l_d3_3 = @sprintf("    22O  (neutron-val,  Wegner, %3d stp): E0=%.6f MeV (ED=%.6f, Δ=%.2e) | rel_od=%.2e | ||U'U-I||=%.2e | ||C'SC-S||=%.2e",
                      res_22o_g.steps_taken, res_22o_g.E0, ed_22o.E0, abs(res_22o_g.E0 - ed_22o.E0),
                      res_22o_g.rel_decouple, res_22o_g.max_unit_err_1b, res_22o_g.max_krein_err_2b)
    l_d3_4 = @sprintf("    20Ne (deformed HF,  White, %3d stp): E0=%.6f MeV (ED=%.6f, E_HF=%.4f) | rel_od=%.2e | ||U'U-I||=%.2e | ||C'SC-S||=%.2e",
                      res_20ne_w.steps_taken, res_20ne_w.E0, ed_20ne.E0, hf_ne.E_hf,
                      res_20ne_w.rel_decouple, res_20ne_w.max_unit_err_1b, res_20ne_w.max_krein_err_2b)
    l_d3_5 = @sprintf("    64Ge (Ca40 chiEFT HF, White, %3d stp): E0=%.6f MeV (E_HF=%.4f, E_corr=%.4f) | rel_od=%.2e | ||U'U-I||=%.2e | ||C'SC-S||=%.2e",
                      res_ge_w.steps_taken, res_ge_w.E0, hf_ge.E_hf, res_ge_w.E_corr,
                      res_ge_w.rel_decouple, res_ge_w.max_unit_err_1b, res_ge_w.max_krein_err_2b)
    for l in (l_d3_1, l_d3_2, l_d3_3, l_d3_4, l_d3_5); println(l); push!(log_lines, l); end

    @assert res_22o_w.converged && res_22o_w.rel_decouple < 1e-8
    @assert res_22o_w.max_unit_err_1b < 1e-12 && res_22o_w.max_krein_err_2b < 1e-12
    @assert res_22o_w.max_herm_err_1b < 1e-12 && res_22o_w.max_herm_err_2b < 1e-12
    @assert abs(res_22o_w.E0 - ed_22o.E0) < 0.1
    @assert res_22o_g.converged && res_22o_g.rel_decouple < 1e-8 && abs(res_22o_g.E0 - ed_22o.E0) < 0.1
    @assert res_20ne_w.converged && res_20ne_w.rel_decouple < 1e-8
    @assert res_20ne_w.max_unit_err_1b < 1e-12 && res_20ne_w.max_krein_err_2b < 1e-12
    @assert abs(res_20ne_w.E0 - ed_20ne.E0) < 1.0
    @assert hf_ge.converged && res_ge_w.converged && res_ge_w.rel_decouple < 1e-8
    @assert res_ge_w.max_unit_err_1b < 1e-12 && res_ge_w.max_krein_err_2b < 1e-12
    @assert res_ge_w.max_herm_err_1b < 1e-12 && res_ge_w.max_herm_err_2b < 1e-12
    @assert res_ge_w.E_corr < -1.0
end

# ==============================================================================
# Part E: Finite-Δt Gonzalez Discrete-Gradient Metriplectic TD-RHB on R² = R
# ==============================================================================

function run_part_e_gonzalez_tdrhb(data, log_lines::Vector{String})
    N = length(data.morbs)
    N2 = 2 * N
    spe = data.spe
    V = data.V
    V_hf_mat = sparse(reshape(permutedims(V, (1, 3, 4, 2)), N * N, N * N))
    V_pair_mat = sparse(reshape(V, N * N, N * N))
    I_N = Matrix{ComplexF64}(I, N, N)
    I_N2 = Matrix{ComplexF64}(I, N2, N2)
    Sig_x = [zeros(ComplexF64, N, N) I_N; I_N zeros(ComplexF64, N, N)]

    msg_hdr = "\n[Part E] Finite-Δt Gonzalez Discrete-Gradient Metriplectic TD-RHB on Grassmannian R²=R (2N=120):"
    println(msg_hdr); push!(log_lines, msg_hdr)

    h_spe = Matrix{ComplexF64}(Diagonal(spe))

    function eval_hfb(R::Matrix{ComplexF64})
        rho = R[1:N, 1:N]
        kap = R[1:N, (N+1):N2]
        g_re = V_hf_mat * collect(vec(real.(transpose(rho))))
        g_im = V_hf_mat * collect(vec(imag.(transpose(rho))))
        Gamma_raw = reshape(ComplexF64.(g_re, g_im), N, N)
        Gamma = 0.5 .* (Gamma_raw .+ adjoint(Gamma_raw))
        d_re = V_pair_mat * collect(vec(real.(kap)))
        d_im = V_pair_mat * collect(vec(imag.(kap)))
        Delta = 0.5 .* reshape(ComplexF64.(d_re, d_im), N, N)
        Delta = 0.5 .* (Delta .- transpose(Delta))
        E_sp = real(sum(spe[i] * rho[i, i] for i in 1:N))
        E_hf = 0.5 * real(sum(conj(rho) .* Gamma))
        E_pair = 0.5 * real(sum(conj(kap) .* Delta))
        h_mf = h_spe .+ Gamma
        H_nambu = [h_mf Delta; -conj.(Delta) -conj.(h_mf)]
        H_nambu = 0.5 .* (H_nambu .+ adjoint(H_nambu))
        return E_sp + E_hf + E_pair, H_nambu
    end

    function eval_entropy(R::Matrix{ComplexF64})
        s = 0.0
        for i in 1:N
            p = clamp(real(R[i, i]), 1e-12, 1.0 - 1e-12)
            s -= p * log(p) + (1.0 - p) * log(1.0 - p)
        end
        return s
    end

    function dS_disc_nambu(Rn::Matrix{ComplexF64}, Rk::Matrix{ComplexF64})
        g = zeros(Float64, N)
        for i in 1:N
            x1 = clamp(real(Rn[i, i]), 1e-12, 1.0 - 1e-12)
            x0 = clamp(real(Rk[i, i]), 1e-12, 1.0 - 1e-12)
            if abs(x1 - x0) >= 1e-12
                s1 = -(x1 * log(x1) + (1.0 - x1) * log(1.0 - x1))
                s0 = -(x0 * log(x0) + (1.0 - x0) * log(1.0 - x0))
                g[i] = (s1 - s0) / (x1 - x0)
            else
                xm = 0.5 * (x1 + x0)
                g[i] = -log(xm / (1.0 - xm))
            end
        end
        return 0.5 .* Matrix{ComplexF64}(Diagonal(vcat(g, -g)))
    end

    # Strictly non-trivial Thouless unitary seed (ph + pairing) avoiding static {0,1} collapse
    occ_prolate = Set([m.idx for m in data.morbs if
        (m.orbit in (1, 6) && abs(m.m2) <= 5) ||
        (m.orbit in (2, 7)) ||
        (m.orbit in (3, 8) && abs(m.m2) == 1)])
    R_ref = zeros(ComplexF64, N2, N2)
    for i in 1:N
        if i in occ_prolate
            R_ref[i, i] = 1.0
        else
            R_ref[N + i, N + i] = 1.0
        end
    end
    A_seed = zeros(ComplexF64, N, N)
    B_seed = zeros(ComplexF64, N, N)
    for k in 1:(N ÷ 2)
        i1, i2 = 2k - 1, 2k
        bval = 0.25 + 0.08im * sin(0.7 * k)
        B_seed[i1, i2] = bval
        B_seed[i2, i1] = -bval
    end
    for i in 1:N, j in (i + 1):N
        if (i in occ_prolate) != (j in occ_prolate) && data.morbs[i].tz == data.morbs[j].tz
            aval = 0.04 * cos(0.5 * i + 0.3 * j) + 0.02im * sin(0.4 * i - 0.6 * j)
            A_seed[i, j] = aval
            A_seed[j, i] = -conj(aval)
        end
    end
    Z = [A_seed B_seed; conj.(B_seed) conj.(A_seed)]
    @assert norm(Z) > 0.5 && norm(Z + adjoint(Z)) < 1e-14 && norm(Sig_x * conj.(Z) * Sig_x - Z) < 1e-14
    U_th = (I_N2 .+ Z) / (I_N2 .- Z)
    R0 = U_th * R_ref * adjoint(U_th)
    R0 = 0.5 .* (R0 .+ adjoint(R0))
    rho0_diag = real.(diag(R0[1:N, 1:N]))
    @assert minimum(rho0_diag) > 1e-3 && maximum(rho0_diag) < 1.0 - 1e-3
    H0_val, H0_mat = eval_hfb(R0)
    @assert norm(H0_mat * R0 - R0 * H0_mat) > 1.0
    S0_val = eval_entropy(R0)

    function gonzalez_step(Rk::Matrix{ComplexF64}, dt_step::Float64, gamma_m::Float64;
                           Om_init::Union{Nothing, Matrix{ComplexF64}}=nothing,
                           use_ozaki2_commit::Bool=false,
                           tol_res::Float64=3e-13)
        function F_map(Om::Matrix{ComplexF64})
            W = inv(I_N2 .+ (0.5 * dt_step) .* Om)
            C = (I_N2 .- (0.5 * dt_step) .* Om) * W
            Rn = 0.5 .* (C * Rk * adjoint(C) .+ adjoint(C * Rk * adjoint(C)))
            _, H_mid = eval_hfb(0.5 .* (Rn .+ Rk))
            dH = 0.5 .* H_mid
            dS = dS_disc_nambu(Rn, Rk)
            dH_t = adjoint(W) * dH * W
            dS_t = adjoint(W) * dS * W
            T_H = Rk * dH_t - dH_t * Rk
            T_S = Rk * dS_t - dS_t * Rk
            Om_J = 1im .* H_mid
            nHH = real(tr(adjoint(T_H) * T_H))
            nSS = real(tr(adjoint(T_S) * T_S))
            nHS = real(tr(adjoint(T_H) * T_S))
            detG = nHH * nSS - nHS^2
            if gamma_m != 0.0 && detG > 1e-24
                rH = real(tr(adjoint(T_H) * Om_J))
                rS = real(tr(adjoint(T_S) * Om_J))
                Om_J = Om_J .- ((nSS * rH - nHS * rS) / detG) .* T_H .- ((nHH * rS - nHS * rH) / detG) .* T_S
            elseif nHH > 1e-24
                Om_J = Om_J .- (real(tr(adjoint(T_H) * Om_J)) / nHH) .* T_H
            end
            Om_M = gamma_m .* (nHH .* T_S .- nHS .* T_H)
            Om_new = 0.5 .* ((Om_J .+ Om_M) .- adjoint(Om_J .+ Om_M))
            # Exact PH symmetrization 0.5 * (Om + Sig_x * conj(Om) * Sig_x) without dense 2N x 2N matmuls
            Om_new = 0.5 .* (Om_new .+ [conj.(Om_new[(N+1):N2, (N+1):N2]) conj.(Om_new[(N+1):N2, 1:N]);
                                        conj.(Om_new[1:N, (N+1):N2]) conj.(Om_new[1:N, 1:N])])
            return Om_new, Rn
        end

        if Om_init === nothing
            _, Hk = eval_hfb(Rk)
            Om = 0.5 .* (1im .* Hk .- adjoint(1im .* Hk))
            Om = 0.5 .* (Om .+ [conj.(Om[(N+1):N2, (N+1):N2]) conj.(Om[(N+1):N2, 1:N]);
                                conj.(Om[1:N, (N+1):N2]) conj.(Om[1:N, 1:N])])
        else
            Om = copy(Om_init)
        end

        m_aa = 6
        X_hist = Matrix{ComplexF64}[]
        F_hist = Matrix{ComplexF64}[]
        res_fin = Inf
        for _ in 1:35
            G_om, _ = F_map(Om)
            res = G_om .- Om
            res_fin = norm(res)
            if res_fin < tol_res
                Om = G_om
                break
            end
            push!(X_hist, copy(Om))
            push!(F_hist, res)
            if length(X_hist) > m_aa
                popfirst!(X_hist); popfirst!(F_hist)
            end
            k_h = length(X_hist)
            if k_h == 1
                Om = G_om
            else
                dF = hcat([vec(F_hist[j + 1] .- F_hist[j]) for j in 1:(k_h - 1)]...)
                dX = hcat([vec(X_hist[j + 1] .- X_hist[j]) for j in 1:(k_h - 1)]...)
                c = dF \ vec(res)
                Om = reshape(vec(Om) .+ vec(res) .- (dX .+ dF) * c, N2, N2)
                Om = 0.5 .* (Om .- adjoint(Om))
                Om = 0.5 .* (Om .+ [conj.(Om[(N+1):N2, (N+1):N2]) conj.(Om[(N+1):N2, 1:N]);
                                    conj.(Om[1:N, (N+1):N2]) conj.(Om[1:N, 1:N])])
            end
        end

        oz_err = 0.0
        if use_ozaki2_commit
            W_oz = ns_inverse_ozaki2_complex(I_N2 .+ (0.5 * dt_step) .* Om; tol=1e-13, use_ozaki2=true)
            C_oz = ozaki2_complex_mul(I_N2 .- (0.5 * dt_step) .* Om, W_oz; use_ozaki2=true)
            Rn_oz = ozaki2_complex_mul(ozaki2_complex_mul(C_oz, Rk; use_ozaki2=true), adjoint(C_oz); use_ozaki2=true)
            Rn = 0.5 .* (Rn_oz .+ adjoint(Rn_oz))
            W_ref = inv(I_N2 .+ (0.5 * dt_step) .* Om)
            oz_err = norm(W_oz - W_ref)
        else
            W = inv(I_N2 .+ (0.5 * dt_step) .* Om)
            C = (I_N2 .- (0.5 * dt_step) .* Om) * W
            Rn = 0.5 .* (C * Rk * adjoint(C) .+ adjoint(C * Rk * adjoint(C)))
        end
        return Rn, Om, res_fin, oz_err
    end

    # 1. Evolve 30 steps at Δt = 0.25 with γ > 0 (doubled-real Ozaki-II + NS on committed steps)
    dt = 0.25
    gamma_m = 5e-5
    Rk = copy(R0)
    Om_prev = nothing
    max_idem = 0.0; max_mcw = 0.0; max_herm = 0.0; max_ph = 0.0
    max_dH = 0.0; min_dS = Inf; max_res = 0.0; max_oz_err = 0.0
    S_prev = S0_val

    for step in 1:30
        use_oz = (step in (1, 30))
        Rn, Om_prev, res_fin, oz_err = gonzalez_step(Rk, dt, gamma_m; Om_init=Om_prev, use_ozaki2_commit=use_oz)
        max_res = max(max_res, res_fin)
        max_oz_err = max(max_oz_err, oz_err)

        R2 = Rn * Rn
        R3 = R2 * Rn
        max_idem = max(max_idem, norm(R2 - Rn))
        max_mcw = max(max_mcw, norm(3.0 .* R2 .- 2.0 .* R3 .- Rn))
        max_herm = max(max_herm, norm(Rn - adjoint(Rn)))
        max_ph = max(max_ph, norm(Sig_x * conj.(Rn) * Sig_x - (I_N2 - Rn)))

        Hn, _ = eval_hfb(Rn)
        max_dH = max(max_dH, abs(Hn - H0_val))
        Sn = eval_entropy(Rn)
        min_dS = min(min_dS, Sn - S_prev)
        S_prev = Sn
        Rk = Rn
    end
    S_fin = S_prev

    # 2. Standard RK4 ODE TD-RHB at Δt = 0.25 (30 steps) for comparison
    function rk4_step(R::Matrix{ComplexF64}, h::Float64)
        rhs(X) = let HX = eval_hfb(X)[2]; -1im .* (HX * X - X * HX) end
        k1 = rhs(R)
        k2 = rhs(R .+ (0.5 * h) .* k1)
        k3 = rhs(R .+ (0.5 * h) .* k2)
        k4 = rhs(R .+ h .* k3)
        return R .+ (h / 6.0) .* (k1 .+ 2.0 .* k2 .+ 2.0 .* k3 .+ k4)
    end

    R_rk4_coarse = copy(R0)
    rk4_max_idem = 0.0; rk4_max_dH = 0.0
    for _ in 1:30
        R_rk4_coarse = rk4_step(R_rk4_coarse, dt)
        if !all(isfinite, R_rk4_coarse)
            rk4_max_idem = Inf; rk4_max_dH = Inf; break
        end
        rk4_max_idem = max(rk4_max_idem, norm(R_rk4_coarse * R_rk4_coarse - R_rk4_coarse))
        rk4_max_dH = max(rk4_max_dH, abs(eval_hfb(R_rk4_coarse)[1] - H0_val))
    end

    # 3. O(Δt²) convergence of reversible γ=0 Gonzalez to fine-step RK4 reference (T = 0.04)
    T_conv = 0.04
    R_ref_rk4 = copy(R0)
    for _ in 1:20 # dt_fine = 0.002
        R_ref_rk4 = rk4_step(R_ref_rk4, 0.002)
    end
    conv_errs = Float64[]
    for n_st in (2, 4, 8) # dt = 0.02, 0.01, 0.005
        h_c = T_conv / n_st
        Rc = copy(R0); Omc = nothing
        for _ in 1:n_st
            Rc, Omc, _, _ = gonzalez_step(Rc, h_c, 0.0; Om_init=Omc, use_ozaki2_commit=false, tol_res=1e-10)
        end
        push!(conv_errs, norm(Rc - R_ref_rk4))
    end
    ratio1 = conv_errs[1] / conv_errs[2]
    ratio2 = conv_errs[2] / conv_errs[3]

    l1 = @sprintf("  Thouless seed R0: ||Z||_F=%.3f | rho_ii in [%.4f, %.4f] | S0=%.4f | H0=%.4f MeV",
                  norm(Z), minimum(rho0_diag), maximum(rho0_diag), S0_val, H0_val)
    l2 = @sprintf("  30 steps (Δt=%.2f, γ=%.1e, Ozaki-II+NS err=%.2e): max_res=%.2e",
                  dt, gamma_m, max_oz_err, max_res)
    l3 = @sprintf("    Grassmannian: max||R²-R||=%.2e | McWeeny max||3R²-2R³-R||=%.2e | ||R-R†||=%.2e | ||ΣₓR*Σₓ-(I-R)||=%.2e",
                  max_idem, max_mcw, max_herm, max_ph)
    l4 = @sprintf("    Thermodynamics: max|H(R_k)-H(R_0)|=%.2e MeV | min(ΔS_step)=%.2e | ΔS_total=%+.5f (> 1e-4)",
                  max_dH, min_dS, S_fin - S0_val)
    l5 = @sprintf("  RK4 ODE baseline (Δt=%.2f): max||R²-R||=%.2e | max|ΔH|=%.2e (unstable at Δt=0.25 vs Gonzalez exact)",
                  dt, rk4_max_idem, rk4_max_dH)
    l6 = @sprintf("  Reversible (γ=0) O(Δt²) convergence to fine RK4 (T=%.2f): errs=(%.3e, %.3e, %.3e) | ratios=(%.2f, %.2f)",
                  T_conv, conv_errs[1], conv_errs[2], conv_errs[3], ratio1, ratio2)
    for l in (l1, l2, l3, l4, l5, l6); println(l); push!(log_lines, l); end

    @assert max_idem < 1e-12
    @assert max_mcw < 1e-12
    @assert max_herm < 1e-13
    @assert max_ph < 1e-12
    @assert max_dH < 1e-11
    @assert min_dS >= -1e-14
    @assert S_fin > S0_val + 1e-4
    @assert max_oz_err < 1e-12
    @assert rk4_max_dH > 1.0 # RK4 diverges/drifts at Δt=0.25 where Gonzalez is exact
    @assert ratio1 > 3.5 && ratio2 > 3.5 # clean O(Δt²) convergence (~4.0)
end

# ==============================================================================
# Part F: Split-O(d,d) Narain & Plabic-Krein-Yangian Compatibility
# ==============================================================================

function run_part_f_narain_plabic_krein(log_lines::Vector{String})
    msg_hdr = "\n[Part F] Split-O(d,d) Narain & Plabic-Krein-Yangian Compatibility:"
    println(msg_hdr); push!(log_lines, msg_hdr)
    rng = MersenneTwister(2027)

    for d in (5, 16)
        Id = Matrix{Float64}(I, d, d)
        Zd = zeros(Float64, d, d)
        η_split = [Id Zd; Zd -Id]
        η_off = [Zd Id; Id Zd]
        W2 = [Id Id; Id -Id]
        wh_err = norm(W2 * η_off * W2 - 2.0 .* η_split)

        # Build η_off-skew generator Ω: Ω' η_off + η_off Ω = 0
        A = randn(rng, 2d, 2d)
        Ω = 0.04 .* (A .- η_off * transpose(A) * η_off)
        skew_off_err = norm(transpose(Ω) * η_off + η_off * Ω)
        I2d = Matrix{Float64}(I, 2d, 2d)
        W_inv = ns_inverse_ozaki2(I2d .+ Ω; tol=1e-13, use_ozaki2=true)
        C = ozaki2_mul_cpu(I2d .- Ω, W_inv; use_ozaki2=true)
        o_dd_err = norm(transpose(C) * η_off * C - η_off)

        # Integer SplitCharge hyperbolic pairing preservation: q' η_off r = m_q·w_r + w_q·m_r
        mq = Float64.(rand(rng, -8:8, d)); wq = Float64.(rand(rng, -8:8, d))
        mr = Float64.(rand(rng, -8:8, d)); wr = Float64.(rand(rng, -8:8, d))
        q_vec = vcat(mq, wq); r_vec = vcat(mr, wr)
        pair_int = dot(mq, wr) + dot(wq, mr)
        pair_off = dot(q_vec, η_off * r_vec)
        pair_C = dot(C * q_vec, η_off * (C * r_vec))
        pair_err = max(abs(pair_off - pair_int), abs(pair_C - pair_int))

        l_d = @sprintf("  O(%2d,%2d): ||W2 η_off W2 - 2 η_split||=%.2e | ||Ω'η_off + η_off Ω||=%.2e | ||C'η_off C - η_off||=%.2e | SplitCharge pair_err=%.2e",
                       d, d, wh_err, skew_off_err, o_dd_err, pair_err)
        println(l_d); push!(log_lines, l_d)
        @assert wh_err < 1e-14
        @assert skew_off_err < 1e-14
        @assert o_dd_err < 1e-13
        @assert pair_err < 1e-13
    end

    # Cl(2,2) J_4 Krein-Hopf nilpotent crash check matching MetriplecticCausalPlabicKreinYangianBridge.lean
    J4 = Diagonal([1.0, 1.0, -1.0, -1.0]) |> Matrix
    wBar, dw, g = 1.7, 0.85, 0.55
    S_semi = wBar .* [0.0 -1.0 0.0 0.0; 1.0 0.0 0.0 0.0; 0.0 0.0 0.0 -1.0; 0.0 0.0 1.0 0.0]
    jwGamma2 = [0.0 -1.0 0.0 0.0; 1.0 0.0 0.0 0.0; 0.0 0.0 0.0 1.0; 0.0 0.0 -1.0 0.0]
    jwE1 = [0.0 0.0 1.0 0.0; 0.0 0.0 0.0 1.0; 1.0 0.0 0.0 0.0; 0.0 1.0 0.0 0.0]
    N_part = dw .* jwGamma2 .+ g .* jwE1
    M_gen = S_semi .+ N_part
    krein_skew_err = norm(J4 * transpose(M_gen) * J4 + M_gen)
    krein_sq_err = norm(N_part * N_part .+ (dw^2 - g^2) .* Matrix{Float64}(I, 4, 4))
    N_nil = 1.0 .* jwGamma2 .+ 1.0 .* jwE1
    nil_sq_err = norm(N_nil * N_nil)
    Psi_EP = [1.0, 0.0, 0.0, -1.0]
    Phi_gen = [0.0, -1.0, 0.0, 0.0]
    jordan_err = norm(N_nil * Phi_gen - Psi_EP)
    null_cone_err = abs(dot(Psi_EP, J4 * Psi_EP))

    # Retain sl(2|1) Super-Narain-CS odd-reflection check
    C1 = [2 -1; -1 0]; C2 = [0 1; 1 0]; C3 = [0 -1; -1 2]
    grams = [C1, C2, C3, -C1, -C2, -C3]
    Ws = [[1 1; 0 2], [1 1; 1 -1], [0 2; 1 1], [1 1; 2 0], [1 1; -1 1], [2 0; 1 1]]
    target = [2 0; 0 -2]
    for (C, W) in zip(grams, Ws)
        @assert C == C' && iseven(C[1,1]) && iseven(C[2,2]) && round(Int, det(Float64.(C))) == -1
        @assert W' * C * W == target && abs(round(Int, det(Float64.(W)))) == 2
        G3 = [1 0 0; 0 C[1,1] C[1,2]; 0 C[2,1] C[2,2]]
        @assert round(Int, det(Float64.(G3))) == -1
    end
    C_sl30 = [2 -1; -1 2]; C_sl03 = [-2 1; 1 -2]
    @assert C_sl03 == -C_sl30 && round(Int, det(Float64.(C_sl30))) == 3 && round(Int, det(Float64.(C_sl03))) == 3
    for a in 1:6, b in 1:6
        K4 = [grams[a] zeros(Int, 2, 2); zeros(Int, 2, 2) grams[b]]
        @assert K4 == K4' && round(Int, det(Float64.(K4))) == 1
    end

    l_k = @sprintf("  Cl(2,2) Krein-Hopf: ||J4 M' J4 + M||=%.2e | ||N_part²+(Δω²-g²)I||=%.2e | ||N_nil²||=%.2e | Jordan=%.2e | null=%.2e",
                   krein_skew_err, krein_sq_err, nil_sq_err, jordan_err, null_cone_err)
    l_s = "  sl(2|1) Super-Narain-CS: 6/6 odd-reflections (det=-1, |det W|=2), 6/6 gl(2|1), 36/36 K^{(a,b)} PASS"
    println(l_k); push!(log_lines, l_k)
    println(l_s); push!(log_lines, l_s)

    @assert krein_skew_err < 1e-15
    @assert krein_sq_err < 1e-15
    @assert nil_sq_err < 1e-15
    @assert jordan_err < 1e-15
    @assert null_cone_err < 1e-15
end

# ==============================================================================
# Main Driver & Report Writer
# ==============================================================================

log_lines = String[]
t_all = @elapsed begin
    @assert isfile(SNT_GE64_CA40_PATH) "Missing χEFT .snt file: $SNT_GE64_CA40_PATH"
    snt_data = ShellModel.load_snt_mscheme(SNT_GE64_CA40_PATH; A_target=64)
    run_cayley_imsrg_benchmark(log_lines)
    run_discrete_metriplectic_benchmark(log_lines)
    run_narain_eta_cayley_benchmark(log_lines)
    run_part_d_chieft_cayley_imsrg(snt_data, log_lines)
    run_part_e_gonzalez_tdrhb(snt_data, log_lines)
    run_part_f_narain_plabic_krein(log_lines)
end

rt_line = @sprintf("\nRuntime: %.2f s", t_all)
pass_line = "ALL_CAYLEY_IMSRG_DISCRETE_METRIPLECTIC_NARAIN_PASSED"
println(rt_line)
println(pass_line)
push!(log_lines, rt_line)
push!(log_lines, pass_line)

mkpath(dirname(CAYLEY_REPORT_PATH))
write(CAYLEY_REPORT_PATH, join(log_lines, "\n") * "\n")
