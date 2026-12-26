#!/usr/bin/env julia
"""
Unified Multi-Nucleus Nuclear Structure & Formal-Operator Verification Framework
for DGX Spark GB10 (fp + 0g9/2 across 56Ni core N=44 and 40Ca core N=60).

Integrates ALL verified repairs and formal bridges into a single common pipeline:
  1. Startup Self-Test Gate (`full_quadrupole_tensor.jl`):
     Exact HO radial overlaps (<0f|r^2/b^2|1p> = -sqrt(14)), Hermiticity, tracelessness,
     SU(2) rank-2 tensor commutators, and SO(3) rotational invariance on both N=44 and N=60.
  2. 0-Indexed 3-Part Peirce 5-Grading Decomposition (`peirce_projectors.jl`):
     {P_{0f7/2}, P_{fp}, P_{0g9/2}} shell blocks (grade 0, grade +/-1 core-breaking
     ||P_{0f7/2} rho P_{fp}||_F, and parity-breaking ||P_{fp} rho P_{0g9/2}||_F), plus
     cranking-signature blocks {+i, -i}.
  3. Side-by-Side Subshell-Projected (c_{nlj}, exact on 0g9/2) vs. Full-HO (r^2 Y_{2mu})
     3x3 Cartesian Quadrupole Invariants (Q_tot, Bohr triaxiality gamma, eigenvalues).
  4. Fast Matrix-Multiply 2D-DFT Continuous-Phase Z_16 x Z_16 Onishi PNP:
     Exact sum rules sum P(Z',N') = 1 and sum P(Z',N') E(Z',N') = E_HFB, plus
     Z'=N' pn-pair condensate diagonal weight.
  5. Hermitian Kato Two-Projection Bruhat-Horizon Overlap Diagnostics:
     Upsilon = (R0 + R(omega) - I)^2 = I - (R0 - R(omega))^2, verifying exact Kato
     identity |lambda_min(Upsilon) - sigma_min(W0' W)^2| across cranking sweeps.
  6. Doubled-Real Krein Split-Quaternion & Plucker-Klein Quadric Check (`krein_real_tensor_bridge.jl`):
     Embedding Phi(R) in M_{4N}(R), complex-structure commutant ||[Phi(R), J_C]||_F,
     projector idempotency ||Phi(R)^2 - Phi(R)||_F, and Gr(2,4) Klein quadric incidence.
"""

using Dates
using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "full_quadrupole_tensor.jl"))
include(joinpath(@__DIR__, "peirce_projectors.jl"))
include(joinpath(@__DIR__, "krein_real_tensor_bridge.jl"))

struct SpaceContext
    snt_path::String
    A_target::Int
    core_label::String
    data::Any
    N::Int
    V_hf_mat::Matrix{Float64}
    V_pair_mat::Matrix{Float64}
    idx_p::Vector{Int}
    idx_n::Vector{Int}
    Jx_real::Matrix{Float64}
    PS::NuclearPeirceSystem
    Q_intra::Any
    Q_full::Any
end

function build_space_context(snt_path::String, A_target::Int, core_label::String)
    data = load_snt_mscheme(snt_path; A_target=A_target)
    N = length(data.morbs)
    V_hf_mat = reshape(permutedims(data.V, (1, 3, 4, 2)), N * N, N * N)
    V_pair_mat = reshape(data.V, N * N, N * N)
    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]
    Jx_real = build_Jx_matrix(data)
    PS = build_nuclear_peirce_system(data, Jx_real)
    Q_intra = build_full_quadrupole_tensors(data; intra_only=true)
    Q_full  = build_full_quadrupole_tensors(data; intra_only=false)
    return SpaceContext(snt_path, A_target, core_label, data, N, V_hf_mat, V_pair_mat,
                        idx_p, idx_n, Jx_real, PS, Q_intra, Q_full)
end

function occupied_nambu_basis(R::AbstractMatrix{<:Number})
    n2 = size(R, 1)
    n = n2 ÷ 2
    Rh = Hermitian(0.5 .* (Matrix{ComplexF64}(R) .+ Matrix{ComplexF64}(R)'))
    F = eigen(Rh)
    idx = sortperm(real.(F.values); rev=true)[1:n]
    return F.vectors[:, idx]
end

"""
    kato_projection_pair(RL, RR)

Finite-matrix Kato diagnostics for two same-size Nambu projections. `lambda_min_raw`
is the smallest eigenvalue of the Hermitian part of `(RL + RR - I)^2`; the clipped
`lambda_min` is useful for displaying roundoff near zero. `sigma_min` is the least
principal overlap of the occupied subspaces. The equality `lambda_min = sigma_min^2`
is expected when both inputs are exact orthogonal projections of equal rank.
"""
function kato_projection_pair(RL::AbstractMatrix{<:Number}, RR::AbstractMatrix{<:Number})
    size(RL) == size(RR) || throw(DimensionMismatch("Kato projections must have equal sizes"))
    size(RL, 1) == size(RL, 2) || throw(DimensionMismatch("Kato projections must be square"))
    size(RL, 1) % 2 == 0 || throw(DimensionMismatch("Nambu projection dimension must be even"))
    L = Matrix{ComplexF64}(RL)
    R = Matrix{ComplexF64}(RR)
    I2N = Matrix{ComplexF64}(I, size(L, 1), size(L, 1))
    B = L + R - I2N
    Ups = B * B
    lambda_raw = eigmin(Hermitian(0.5 .* (Ups .+ Ups')))
    WL = occupied_nambu_basis(L)
    WR = occupied_nambu_basis(R)
    sigma_min = minimum(svdvals(WL' * WR))
    return (
        Upsilon = Ups,
        lambda_min_raw = lambda_raw,
        lambda_min = max(0.0, lambda_raw),
        sigma_min = sigma_min,
        kato_identity_error = abs(max(0.0, lambda_raw) - sigma_min^2),
        left_idempotency_error = norm(L * L - L),
        right_idempotency_error = norm(R * R - R),
        left_hermiticity_error = norm(L - L'),
        right_hermiticity_error = norm(R - R'),
    )
end

"""
    realified_chiral_conjugate_pair(RL)

Use entrywise complex conjugation as the mirror map. In doubled-real coordinates this
is implemented by `eta_conj = diag(I, -I)`, so the returned `realification_error`
checks `eta_conj * Phi(RL) * eta_conj == Phi(conj(RL))` directly.
"""
function realified_chiral_conjugate_pair(RL::AbstractMatrix{<:Number})
    PhiL = to_doubled_real(RL)
    n = size(RL, 1)
    I_n = Matrix{Float64}(I, n, n)
    Z_n = zeros(Float64, n, n)
    eta_conj = [I_n Z_n; Z_n -I_n]
    PhiR = eta_conj * PhiL * eta_conj
    Phi_conj = to_doubled_real(conj.(RL))
    I2n = Matrix{Float64}(I, 2n, 2n)
    Ups = (PhiL + PhiR - I2n)^2
    lambda_raw = eigmin(Symmetric(0.5 .* (Ups .+ Ups')))
    return (
        lambda_min_raw = lambda_raw,
        lambda_min = max(0.0, lambda_raw),
        conjugation_commutator_norm = norm(PhiL * eta_conj - eta_conj * PhiL),
        realification_error = norm(PhiR - Phi_conj),
    )
end

"""
    fast_pnp_sum_rules(R, ctx; Z_val, N_val, M_p=16, M_n=16)

Vectorized 2D-DFT continuous-phase Z_{M_p} x Z_{M_n} Onishi PNP evaluation verifying
sum P(Z', N') = 1, sum P(Z', N') E(Z', N') = E_HFB, and the Z'=N' diagonal pn weight.
"""
function fast_pnp_sum_rules(R::AbstractMatrix{<:Number}, ctx::SpaceContext;
                            Z_val::Int, N_val::Int, M_p::Int=16, M_n::Int=16)
    N = ctx.N
    V_blk, U_blk = extract_bogoliubov_UV(R)
    V_hf_c = ComplexF64.(ctx.V_hf_mat)
    V_pair_c = ComplexF64.(ctx.V_pair_mat)
    spe_c = ComplexF64.(ctx.data.spe)

    rho0 = V_blk * V_blk'
    kappa0 = V_blk * U_blk'
    Gamma0 = reshape(V_hf_c * vec(transpose(rho0)), N, N)
    Delta0 = 0.5 .* reshape(V_pair_c * vec(kappa0), N, N)
    E_hfb0 = real(sum(spe_c[i] * rho0[i, i] for i in 1:N) +
                  0.5 * sum(conj.(rho0) .* Gamma0) +
                  0.5 * sum(conj.(kappa0) .* Delta0))

    Np_orb, Nn_orb = length(ctx.idx_p), length(ctx.idx_n)
    V_dag, U_dag = Matrix(V_blk'), Matrix(U_blk')
    ov_grid = zeros(ComplexF64, M_p, M_n)
    E_grid  = zeros(ComplexF64, M_p, M_n)

    for ip in 1:M_p, in_idx in 1:M_n
        phi_p = (2.0 * pi * (ip - 1)) / M_p
        phi_n = (2.0 * pi * (in_idx - 1)) / M_n
        zd = ones(ComplexF64, N)
        zd[ctx.idx_p] .= exp(1im * phi_p)
        zd[ctx.idx_n] .= exp(1im * phi_n)
        ZD = Diagonal(zd)
        M_tilde = V_dag * (ZD * V_blk) .+ U_dag * (conj(ZD) * U_blk)
        alpha = ((2 * Z_val - Np_orb) * phi_p + (2 * N_val - Nn_orb) * phi_n) / N
        ov_grid[ip, in_idx] = sqrt(det(exp(-1im * alpha) .* M_tilde))
        Minv = inv(M_tilde)
        rho_phi   = (ZD * V_blk) * (Minv * V_dag)
        kappa_RL  = (ZD * V_blk) * (Minv * U_dag)
        kappab_RL = -(conj(ZD) * U_blk) * (Minv * V_dag)
        Gamma_phi = reshape(V_hf_c * vec(transpose(rho_phi)), N, N)
        Delta_phi = 0.5 .* reshape(V_pair_c * vec(kappa_RL), N, N)
        E_grid[ip, in_idx] = sum(spe_c[i] * rho_phi[i, i] for i in 1:N) +
                             0.5 * sum(transpose(rho_phi) .* Gamma_phi) +
                             0.5 * sum(kappab_RL .* Delta_phi)
    end

    for ip in 2:M_p
        if real(ov_grid[ip, 1] * conj(ov_grid[ip - 1, 1])) < 0.0
            ov_grid[ip:end, 1] .*= -1.0
        end
    end
    for ip in 1:M_p, in_idx in 2:M_n
        if real(ov_grid[ip, in_idx] * conj(ov_grid[ip, in_idx - 1])) < 0.0
            ov_grid[ip, in_idx:end] .*= -1.0
        end
    end

    dZ_vals = collect((-div(M_p, 2)):(div(M_p, 2) - 1))
    dN_vals = collect((-div(M_n, 2)):(div(M_n, 2) - 1))
    Fp = [exp(-1im * dZ * (2.0 * pi * (ip - 1)) / M_p) for dZ in dZ_vals, ip in 1:M_p]
    Fn = [exp(-1im * dN * (2.0 * pi * (in_idx - 1)) / M_n) for dN in dN_vals, in_idx in 1:M_n]
    P_mat  = (Fp * ov_grid * transpose(Fn)) ./ (M_p * M_n)
    PE_mat = (Fp * (ov_grid .* E_grid) * transpose(Fn)) ./ (M_p * M_n)

    sum_P = real(sum(P_mat))
    sum_PE = real(sum(PE_mat))
    # Sum weights along Z' == N' (assuming Z_val == N_val for N=Z nuclei; general offset Z'-N'=Z_val-N_val)
    diag_weight = sum(real(P_mat[i, i]) for i in 1:min(M_p, M_n))
    center_p = findfirst(==(0), dZ_vals)
    center_n = findfirst(==(0), dN_vals)
    p_target = real(P_mat[center_p, center_n])
    e_pnp = abs(p_target) > 1e-12 ? real(PE_mat[center_p, center_n] / P_mat[center_p, center_n]) : NaN
    return (E_hfb=E_hfb0, E_pnp=e_pnp, P_target=p_target, sum_P=sum_P, sum_PE=sum_PE,
            sum_diff=abs(sum_PE - E_hfb0), diag_weight=diag_weight)
end

function load_or_solve_state(path::String, ctx::SpaceContext; solve_ge64::Bool=false)
    if isfile(path)
        obj = deserialize(path)
        if obj isa AbstractMatrix
            rho = Float64.(obj)
            if norm(rho * rho .- rho) < 1e-9
                R = pack_R(rho, zeros(Float64, ctx.N, ctx.N))
                @assert norm(R * R .- R) < 1e-9
                return (R=R, rho=rho, delta_norm=0.0, tag="raw_rho")
            else
                return (R=nothing, rho=rho, delta_norm=NaN, tag="raw_rho_paired")
            end
        else
            R = Matrix{Float64}(obj[:R])
            rho = Matrix{Float64}(obj[:rho])
            dnorm = haskey(obj, :Delta) ? norm(obj[:Delta]) : norm(R[1:ctx.N, (ctx.N+1):(2*ctx.N)])
            return (R=R, rho=rho, delta_norm=dnorm, tag=string(get(obj, :tag, basename(path))))
        end
    elseif solve_ge64
        println("  [Solve] Static 64Ge / 56Ni (SO(88)/U(44)) not cached; solving and caching to $path...")
        res = solve_hfb_grassmann(; max_iter=1500, tol=1e-7, break_parity=false, omega=0.0, verbose=false)
        rho = Matrix{Float64}(res.R[1:ctx.N, 1:ctx.N])
        kappa = Matrix{Float64}(res.R[1:ctx.N, (ctx.N+1):(2*ctx.N)])
        mkpath(dirname(path))
        serialize(path, Dict(
            :nucleus => "64Ge", :core => "56Ni", :tag => "static_gs",
            :omega => 0.0, :E_hfb => res.E_hfb, :E_pnp => res.E_hfb,
            :n_g92 => res.n_g92, :mu => res.mu, :R => res.R, :rho => rho, :kappa => kappa,
            :Delta => zeros(Float64, ctx.N, ctx.N)
        ))
        return (R=Matrix{Float64}(res.R), rho=rho, delta_norm=res.delta_norm, tag="static_gs")
    else
        return nothing
    end
end

function verify_krein_and_plucker(R::AbstractMatrix{<:Number}, ctx::SpaceContext)
    dim2 = size(R, 1)
    frame = build_krein_frame(dim2, 0)
    PhiR = to_doubled_real(ComplexF64.(R))
    idem_err = norm(krein_real_gemm(PhiR, PhiR; thresh=512) .- PhiR)
    comm_JC_err = norm(PhiR * frame.J .- frame.J * PhiR)
    # 2x2 Gr(2,4) graph-section Plucker-Klein check using top-left 2x2 density blocks
    X2 = ComplexF64.(R[1:2, 1:2])
    Y2 = ComplexF64.(R[3:4, 3:4])
    pk = plucker_klein_check(X2, Y2)
    return (dim_real=size(PhiR, 1), idem_err=idem_err, comm_JC_err=comm_JC_err,
            quadric_err=max(pk.quadric_X_err, pk.quadric_Y_err), incidence_err=pk.incidence_err)
end

"""
    chiral_twin_kato_pa(R, ctx)

Evaluates a finite-matrix Principal-Axis chiral-twin Kato diagnostic
  max_{k in 1..3} lambda_min(Upsilon_{chi_k}),
where {e_1, e_2, e_3} are eigenvectors of the Full-HO 3x3 Cartesian quadrupole tensor T,
chi_k = T exp(-i pi e_k . J), and Upsilon_{chi_k} = (R + chi_k R chi_k^{-1} - I)^2.
For exact orthogonal projections, a value below one records that the compared twin projection
differs from R. The maximum over three selected axes is a model diagnostic only: it does not by
itself certify physical chirality, suppressed tunneling, or chiral-doublet degeneracy. If T has
degenerate eigenvalues, the selected eigenbasis is not unique and needs separate treatment.
Also returns raw lab-frame lmin_lab (comparing R against conj(R)) for comparison.
"""
function chiral_twin_kato_pa(R::AbstractMatrix{<:Number}, ctx::SpaceContext)
    N = ctx.N
    Rc = ComplexF64.(R)
    rho = Rc[1:N, 1:N]
    T = zeros(Float64, 3, 3)
    for a in 1:3, b in 1:3
        T[a, b] = real(tr(ctx.Q_full.Q_cart[a, b] * rho))
    end
    T = 0.5 .* (T .+ T')
    F_T = eigen(Symmetric(T))
    J = build_J_operators(ctx.data)
    U_T = exp(-1im * pi * J.Jy)
    @assert norm(U_T' * U_T - I) < 1e-12
    @assert norm(U_T * conj(J.Jx) * U_T' + J.Jx) < 1e-12
    @assert norm(U_T * conj(J.Jy) * U_T' + J.Jy) < 1e-12
    @assert norm(U_T * conj(J.Jz) * U_T' + J.Jz) < 1e-12

    Z_N = zeros(ComplexF64, N, N)
    I2N = Matrix{ComplexF64}(I, 2N, 2N)
    lmins = Float64[]
    max_v_unit_err = 0.0
    for k in 1:3
        ek = F_T.vectors[:, k]
        Jk = ek[1] .* J.Jx .+ ek[2] .* J.Jy .+ ek[3] .* J.Jz
        V_k = U_T * conj(exp(-1im * pi * Jk))
        max_v_unit_err = max(max_v_unit_err, norm(V_k' * V_k - I))
        @assert norm(V_k' * V_k - I) < 1e-12 "Chiral twin operator V_k not unitary"
        W_k = [V_k Z_N; Z_N conj(V_k)]
        R_twin_k = W_k * conj(Rc) * W_k'
        Ups_k = (Rc .+ R_twin_k .- I2N)^2
        push!(lmins, max(0.0, eigmin(Hermitian(0.5 .* (Ups_k .+ Ups_k')))))
    end

    Ups_lab = (Rc .+ conj(Rc) .- I2N)^2
    lmin_lab = max(0.0, eigmin(Hermitian(0.5 .* (Ups_lab .+ Ups_lab'))))

    A = real.(Rc)
    B = imag.(Rc)
    I_real = Matrix{Float64}(I, 2N, 2N)
    Ups_rhs = I_real .- 4.0 .* (transpose(B) * B)
    id_block_err = norm((2.0 .* A .- I_real)^2 .- Ups_rhs)
    Phi_RL = to_doubled_real(Rc)
    Phi_RR = to_doubled_real(conj.(Rc))
    Phi_Ups = (Phi_RL .+ Phi_RR .- Matrix{Float64}(I, 4N, 4N))^2
    Phi_Ups_expected = [Ups_rhs zeros(Float64, 2N, 2N); zeros(Float64, 2N, 2N) Ups_rhs]
    phi_block_err = norm(Phi_Ups .- Phi_Ups_expected)
    smax_B = svdvals(B)[1]
    evals_A = eigvals(Symmetric(0.5 .* (A .+ transpose(A))))
    eig_link_err = max(
        abs(lmin_lab - (1.0 - 4.0 * smax_B^2)),
        abs(lmin_lab - minimum((2.0 .* evals_A .- 1.0) .^ 2))
    )

    return (lmin_axes=(lmins[1], lmins[2], lmins[3]),
            max_lmin_pa=maximum(lmins),
            lmin_lab=lmin_lab,
            v_unit_err=max_v_unit_err,
            id_block_err=max(id_block_err, phi_block_err),
            eig_link_err=eig_link_err,
            smax_B=smax_B)
end

function test_chiral_pa_single_rotation_covariance(ctx::SpaceContext, R_planar::AbstractMatrix{<:Number})
    N = ctx.N
    J = build_J_operators(ctx.data)
    res0 = chiral_twin_kato_pa(R_planar, ctx)
    U = exp(-1im * (0.73 * J.Jx .- 0.41 * J.Jy .+ 1.19 * J.Jz))
    Z_N = zeros(ComplexF64, N, N)
    U_nambu = [U Z_N; Z_N conj(U)]
    R_tilted = U_nambu * ComplexF64.(R_planar) * U_nambu'
    @assert norm(R_tilted * R_tilted .- R_tilted) < 1e-11
    res = chiral_twin_kato_pa(R_tilted, ctx)
    rotation_residual = norm(sort(collect(res0.lmin_axes)) .- sort(collect(res.lmin_axes)))
    @assert res.id_block_err < 1e-11 "Doubled-real 2-line identity error: $(res.id_block_err)"
    @assert res.eig_link_err < 1e-11 "Doubled-real eigenvalue/sigma link error: $(res.eig_link_err)"
    @assert rotation_residual < 1e-10 "PA chiral spectrum changed under the sampled rotation: $rotation_residual"
    @assert res.max_lmin_pa > 1.0 - 1e-10 "Planar 64Ge control lacks a fixed principal-axis twin: max_lmin_pa=$(res.max_lmin_pa)"
    @assert res.lmin_lab < 0.99 "Expected raw lab-frame conj(R) to report false-positive tilt breaking: lmin_lab=$(res.lmin_lab)"
    return (lmin_axes=res.lmin_axes, max_lmin_pa=res.max_lmin_pa, lmin_lab=res.lmin_lab,
            v_unit_err=res.v_unit_err, id_block_err=res.id_block_err, eig_link_err=res.eig_link_err,
            rotation_residual=rotation_residual, smax_B=res.smax_B)
end

function run_unified_framework()
    t0 = time()
    println("================================================================================================================")
    println("  UNIFIED NUCLEAR STRUCTURE & OPERATOR-ALGEBRA FRAMEWORK (56Ni N=44 & 40Ca N=60, 0-Indexed Notation)")
    println("================================================================================================================\n")

    # 1. Mandatory Startup Self-Test Gate
    run_self_tests()

    snt56 = "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt"
    snt40 = "/home/goutev/ge64-model/Ge64_Ca40core_chiEFT.snt"
    ctx_map = Dict{Tuple{String, Int}, SpaceContext}(
        ("56Ni", 64) => build_space_context(snt56, 64, "56Ni"),
        ("40Ca", 64) => build_space_context(snt40, 64, "40Ca"),
        ("56Ni", 68) => build_space_context(snt56, 68, "56Ni"),
        ("40Ca", 68) => build_space_context(snt40, 68, "40Ca"),
        ("56Ni", 72) => build_space_context(snt56, 72, "56Ni"),
        ("40Ca", 72) => build_space_context(snt40, 72, "40Ca"),
    )

    targets = [
        ("64Ge", "56Ni", 64,  4,  4, "Static g.s. (0g9/2^0)",     "/home/goutev/ge64-model/runs/64Ge/64Ge_56Ni_gs_w0.00.jls",              true),
        ("64Ge", "40Ca", 64, 12, 12, "Core-broken (h=1.538)",     "/home/goutev/ge64-model/runs/64Ge/hfb_ca40_rho.jls",                      false),
        ("64Ge", "40Ca", 64, 12, 12, "Parity-broken seed",        "/home/goutev/ge64-model/runs/64Ge/hfb_ca40_rho_pbreak.jls",               false),
        ("68Se", "56Ni", 68,  6,  6, "Oblate seed (triax min)",   "/home/goutev/ge64-model/runs/68Se/68Se_56Ni_oblate_pcons_w0.00.jls",        false),
        ("68Se", "56Ni", 68,  6,  6, "Prolate seed (triax min)",  "/home/goutev/ge64-model/runs/68Se/68Se_56Ni_prolate_pcons_w0.00.jls",       false),
        ("68Se", "40Ca", 68, 14, 14, "Spherical g.s.",            "/home/goutev/ge64-model/runs/68Se/68Se_40Ca_prolate_pcons_w0.00.jls",       false),
        ("68Se", "40Ca", 68, 14, 14, "Coexisting oblate",         "/home/goutev/ge64-model/runs/68Se/68Se_40Ca_oblate_pcons_w0.00.jls",        false),
        ("72Kr", "56Ni", 72,  8,  8, "Oblate g.s. (0g9/2^4)",     "/home/goutev/ge64-model/runs/72Kr/72Kr_56Ni_oblate_pcons_w0.00.jls",        false),
        ("72Kr", "56Ni", 72,  8,  8, "Paired min (0g9/2^6)",      "/home/goutev/ge64-model/runs/72Kr/72Kr_56Ni_prolate_pcons_w0.00.jls",       false),
        ("72Kr", "40Ca", 72, 16, 16, "Weak oblate (default)",     "/home/goutev/ge64-model/runs/72Kr/72Kr_40Ca_default_pbreak_w0.00.jls",      false),
    ]

    println("\n================================================================================================================")
    println("  PART 1: UNIFIED STATIC ANALYSIS (0f7/2 Peirce 5-Grading, Intra vs Full-HO Quadrupole, & Z_16xZ_16 PNP Sum Rules)")
    println("================================================================================================================")
    @printf("%-11s | %-23s | %9s %9s | %7s %5s | %7s %5s | %5s %5s | %8s | %8s | %6s\n",
            "Target", "State", "E_HFB", "E_PNP", "Q_int", "γ_in°", "Q_full", "γ_fu°", "h0f72", "P0f_fp", "|ΔPE|", "sumP", "P_diag")
    println("-"^136)

    md_rows = String[]
    for (nuc, core, A_t, Zv, Nv, label, path, can_solve) in targets
        ctx = ctx_map[(core, A_t)]
        st = load_or_solve_state(path, ctx; solve_ge64=can_solve)
        st === nothing && continue

        # 0-indexed 3-part Peirce 5-grading norms
        pn = peirce_block_norms(st.rho, ctx.PS)
        occ_0f72 = real(tr(ctx.PS.P_f72 * st.rho))
        holes_0f72 = core == "40Ca" ? (16.0 - occ_0f72) : 0.0
        n_0g92 = real(tr(ctx.PS.P_g92 * st.rho))

        # Intra-subshell vs Full-HO quadrupole invariants
        qi = quadrupole_tensor_invariants(st.rho, ctx.Q_intra)
        qf = quadrupole_tensor_invariants(st.rho, ctx.Q_full)

        # Exact Z_16 x Z_16 PNP sum rules when full Nambu R is available
        if st.R === nothing
            @printf("%-11s | %-23s | %9s %9s | %7.3f %5.2f | %7.3f %5.2f | %5.3f %6.3f | %8s | %8s | %6s\n",
                    "$nuc/$core", label, "rho-only", "n/a",
                    qi.Qtot, qi.gamma_deg, qf.Qtot, qf.gamma_deg,
                    holes_0f72, pn.f72_fp, "n/a", "n/a", "n/a")
            push!(md_rows, @sprintf("| %s / %s | %s | rho-only | n/a | %.4f (%.2f°) | %.4f (%.2f°) | %.4f | %.4f | %.4f | n/a | n/a |",
                    nuc, core, label, qi.Qtot, qi.gamma_deg, qf.Qtot, qf.gamma_deg,
                    holes_0f72, pn.f72_fp, n_0g92))
        else
            sr = fast_pnp_sum_rules(st.R, ctx; Z_val=Zv, N_val=Nv, M_p=16, M_n=16)
            @assert abs(sr.sum_P - 1.0) < 1e-8 "PNP sum P != 1 for $nuc/$core ($label): $(sr.sum_P)"
            @assert sr.sum_diff < 1e-7 "PNP sum P*E != E_HFB for $nuc/$core ($label): $(sr.sum_diff)"

            @printf("%-11s | %-23s | %9.4f %9.4f | %7.3f %5.2f | %7.3f %5.2f | %5.3f %6.3f | %8.1e | %8.6f | %6.4f\n",
                    "$nuc/$core", label, sr.E_hfb, sr.E_pnp,
                    qi.Qtot, qi.gamma_deg, qf.Qtot, qf.gamma_deg,
                    holes_0f72, pn.f72_fp, sr.sum_diff, sr.sum_P, sr.diag_weight)

            push!(md_rows, @sprintf("| %s / %s | %s | %.5f | %.5f | %.4f (%.2f°) | %.4f (%.2f°) | %.4f | %.4f | %.4f | %.2e | %.4f |",
                    nuc, core, label, sr.E_hfb, sr.E_pnp,
                    qi.Qtot, qi.gamma_deg, qf.Qtot, qf.gamma_deg,
                    holes_0f72, pn.f72_fp, n_0g92, sr.sum_diff, sr.diag_weight))
        end
    end

    # 2. Kato Two-Projection Bruhat-Horizon Diagnostics Across Saved Cranking Sweeps
    println("\n================================================================================================================")
    println("  PART 2: HERMITIAN KATO BRUHAT-HORIZON DIAGNOSTICS (Υ = (R0 + R - I)^2 = I - (R0 - R)^2)")
    println("================================================================================================================")
    series = [
        ("68Se / 56Ni (coexist_default_pcons)", "/home/goutev/ge64-model/runs/68Se/68Se_56Ni_coexist_default_pcons_w", "56Ni", 68),
        ("68Se / 40Ca (coexist_oblate_pbreak)",  "/home/goutev/ge64-model/runs/68Se/68Se_40Ca_coexist_oblate_pbreak_w",  "40Ca", 68),
        ("72Kr / 56Ni (coexist_prolate_pcons)", "/home/goutev/ge64-model/runs/72Kr/72Kr_56Ni_coexist_prolate_pcons_w", "56Ni", 72),
        ("72Kr / 56Ni (yrast_oblate_pcons)",    "/home/goutev/ge64-model/runs/72Kr/72Kr_56Ni_yrast_oblate_pcons_w",    "56Ni", 72),
    ]
    kato_rows = String[]
    max_kato_err = 0.0
    for (slabel, prefix, core, A_t) in series
        f0 = @sprintf("%s%.2f.jls", prefix, 0.0)
        isfile(f0) || continue
        ctx = ctx_map[(core, A_t)]
        o0 = deserialize(f0)
        R0 = ComplexF64.(o0[:R])
        W0 = occupied_nambu_basis(R0)
        I2N = Matrix{ComplexF64}(I, 2 * ctx.N, 2 * ctx.N)
        println("\n--- $slabel ---")
        for w in [0.00, 0.20, 0.40, 0.60, 0.80]
            fw = @sprintf("%s%.2f.jls", prefix, w)
            isfile(fw) || continue
            ow = deserialize(fw)
            Rw = ComplexF64.(ow[:R])
            Ww = occupied_nambu_basis(Rw)
            Ups = (R0 .+ Rw .- I2N)^2
            lmin = max(0.0, eigmin(Hermitian(0.5 .* (Ups .+ Ups'))))
            smin = last(svdvals(W0' * Ww))
            kerr = abs(lmin - smin^2)
            max_kato_err = max(max_kato_err, kerr)
            @assert kerr < 1e-11 "Kato identity mismatch: $kerr"
            qf = quadrupole_tensor_invariants(ow[:rho], ctx.Q_full)
            rdist = norm(Rw .- R0)
            @printf("  ħω=%.2f | Q_full=%7.3f γ_full=%5.2f° | λ_min(Υ)=%.4e σ_min=%.4e |λ-σ²|=%.2e | ||R-R0||_F=%.4f\n",
                    w, qf.Qtot, qf.gamma_deg, lmin, smin, kerr, rdist)
            push!(kato_rows, @sprintf("| %s | %.2f | %.3f (%.2f°) | %.4e | %.4e | %.2e | %.4f |",
                    slabel, w, qf.Qtot, qf.gamma_deg, lmin, smin, kerr, rdist))
        end
    end

    # 2b. 80Br chiral twins: exact conjugate and independently converged mirror states.
    # The saved states are produced by br80_3d_tac_chiral.jl. Its mirror operation is
    # entrywise conjugation in this basis; report the residual against the separately
    # converged right-handed state instead of assuming those two are identical.
    println("\n================================================================================================================")
    println("  PART 2b: 80Br CHIRAL-TWIN KATO ORDER PARAMETER (eta_conj REALIFICATION)")
    println("================================================================================================================")
    br80_twin_rows = String[]
    br80_prefix = joinpath(@__DIR__, "runs", "80Br", "br80_3d_tac_")
    for w in [0.00, 0.40, 0.80]
        twin_path = @sprintf("%sw%.2f.jls", br80_prefix, w)
        isfile(twin_path) || continue
        st = deserialize(twin_path)
        Rplus = ComplexF64.(st["R_plus"])
        Rminus = ComplexF64.(st["R_minus"])
        Rplanar = ComplexF64.(st["R_planar"])

        chi_pair = kato_projection_pair(Rplus, conj.(Rplus))
        solved_pair = kato_projection_pair(Rplus, Rminus)
        real_chi = realified_chiral_conjugate_pair(Rplus)
        # Keep the self-pair as an idempotence control; it is not the chiral-twin
        # comparison. The latter is the raw lab-frame conjugate and is reported
        # separately from the principal-axis scan in Part 4.
        planar_pair = kato_projection_pair(Rplanar, Rplanar)
        planar_lab_pair = kato_projection_pair(Rplanar, conj.(Rplanar))
        planar_real = realified_chiral_conjugate_pair(Rplanar)
        mirror_residual = norm(Rminus - conj.(Rplus))
        real_lambda_error = abs(chi_pair.lambda_min - real_chi.lambda_min)
        planar_real_lambda_error = abs(planar_lab_pair.lambda_min - planar_real.lambda_min)
        projection_error = maximum((chi_pair.left_idempotency_error,
                                    chi_pair.right_idempotency_error,
                                    chi_pair.left_hermiticity_error,
                                    chi_pair.right_hermiticity_error))
        max_kato_err = max(max_kato_err, chi_pair.kato_identity_error,
                           solved_pair.kato_identity_error, planar_lab_pair.kato_identity_error,
                           real_lambda_error, planar_real_lambda_error)

        @printf("  ħω=%.2f | λmin(Υχ)=%.4e (raw %.4e) | λmin(Υ±)=%.4e | σmin²=%.4e | Kato err=%.2e | proj err=%.2e | ||R−−conj(R+)||F=%.2e\n",
                w, chi_pair.lambda_min, chi_pair.lambda_min_raw, solved_pair.lambda_min,
                solved_pair.sigma_min^2, solved_pair.kato_identity_error, projection_error,
                mirror_residual)
        @printf("       planar self-pair λmin=%.4e (control) | planar lab-conjugate λmin=%.4e | ||[Φ(Rplanar),ηconj]||F=%.2e | realification λ err=%.2e\n",
                planar_pair.lambda_min, planar_lab_pair.lambda_min,
                planar_real.conjugation_commutator_norm, planar_real_lambda_error)
        push!(br80_twin_rows, @sprintf("| 80Br | %.2f | %.4e | %.4e | %.4e | %.2e | %.2e | %.2e | %.2e | %.4e | %.4e | %.2e | %.2e |",
                w, chi_pair.lambda_min, solved_pair.lambda_min, solved_pair.sigma_min^2,
                solved_pair.kato_identity_error, mirror_residual,
                projection_error, real_chi.conjugation_commutator_norm, planar_pair.lambda_min,
                planar_lab_pair.lambda_min, planar_real.conjugation_commutator_norm,
                real_chi.realification_error))
    end
    if isempty(br80_twin_rows)
        println("  [PENDING] No runs/80Br/br80_3d_tac_w*.jls states are available yet.")
    end

    # 3. Doubled-Real Krein Split-Quaternion & Plucker-Klein Verification
    println("\n================================================================================================================")
    println("  PART 3: DOUBLED-REAL KREIN SPLIT-QUATERNION & Gr(2,4) PLUCKER-KLEIN BRIDGE CHECK")
    println("================================================================================================================")
    kr_state = load_or_solve_state("/home/goutev/ge64-model/runs/72Kr/72Kr_56Ni_prolate_pcons_w0.00.jls", ctx_map[("56Ni", 72)])
    kr = verify_krein_and_plucker(kr_state.R, ctx_map[("56Ni", 72)])
    @printf("  [PASS] Phi(R) in M_%d(R): ||Phi(R)^2-Phi(R)||_F=%.2e  ||[Phi(R),J_C]||_F=%.2e  Q_K=%.2e  B_K=%.2e\n",
            kr.dim_real, kr.idem_err, kr.comm_JC_err, kr.quadric_err, kr.incidence_err)
    @assert kr.idem_err < 1e-11 && kr.comm_JC_err < 1e-13 && kr.quadric_err < 1e-13 && kr.incidence_err < 1e-13

    # 4. SO(3)-Invariant Principal-Axis Chiral-Twin Kato Order Parameter & 80Br Scan
    println("\n================================================================================================================")
    println("  PART 4: PRINCIPAL-AXIS CHIRAL-TWIN KATO DIAGNOSTIC (max_k λ_min(Υ_{χ_k})) & 80Br SCAN")
    println("================================================================================================================")
    ge_gs = load_or_solve_state("/home/goutev/ge64-model/runs/64Ge/64Ge_56Ni_gs_w0.00.jls", ctx_map[("56Ni", 64)])
    pa_test = test_chiral_pa_single_rotation_covariance(ctx_map[("56Ni", 64)], ge_gs.R)
    @printf("  [PASS] One sampled rotation check, planar 64Ge/56Ni: max_k λ_min(Υ_{χ_k}) = %.12f (lab conj comparator = %.6f)\n",
            pa_test.max_lmin_pa, pa_test.lmin_lab)
    @printf("         Doubled-real checks: Φ(Υ_χ) err=%.2e  λ-link err=%.2e  sampled-rotation residual=%.2e  σ_max(B)=%.6f\n",
            pa_test.id_block_err, pa_test.eig_link_err, pa_test.rotation_residual, pa_test.smax_B)

    br_dir = "/home/goutev/ge64-model/runs/80Br"
    br_files = isdir(br_dir) ? sort(filter(f -> endswith(f, ".jls"), readdir(br_dir; join=true))) : String[]
    br_rows = String[]
    ctx80 = nothing
    if isempty(br_files)
        println("  [INFO] No .jls files in $br_dir yet; 80Br PA chiral scan will run automatically once populated.")
    else
        for bf in br_files
            bo = deserialize(bf)
            if bo isa AbstractDict && haskey(bo, :R)
                c_lbl = string(get(bo, :core, "56Ni"))
                c_ctx = build_space_context(c_lbl == "40Ca" ? snt40 : snt56, 80, c_lbl)
                ch = chiral_twin_kato_pa(bo[:R], c_ctx)
                @printf("  %-36s | axes=(%.4f, %.4f, %.4f) | max_PA=%.6f | lab=%.6f\n",
                        basename(bf), ch.lmin_axes[1], ch.lmin_axes[2], ch.lmin_axes[3],
                        ch.max_lmin_pa, ch.lmin_lab)
                push!(br_rows, @sprintf("| %s | %.4f | %.4f | %.4f | %.6f | n/a | n/a | %.6f | n/a |",
                        basename(bf), ch.lmin_axes[1], ch.lmin_axes[2], ch.lmin_axes[3],
                        ch.max_lmin_pa, ch.lmin_lab))
            elseif bo isa AbstractDict && haskey(bo, "R_plus") && haskey(bo, "R_minus") && haskey(bo, "R_planar")
                ctx80 === nothing && (ctx80 = build_space_context(snt56, 80, "56Ni"))
                Rplus = ComplexF64.(bo["R_plus"])
                Rminus = ComplexF64.(bo["R_minus"])
                Rplanar = ComplexF64.(bo["R_planar"])
                ch_plus = chiral_twin_kato_pa(Rplus, ctx80)
                ch_minus = chiral_twin_kato_pa(Rminus, ctx80)
                ch_planar = chiral_twin_kato_pa(Rplanar, ctx80)
                mirror_residual = norm(Rminus - conj.(Rplus))
                @printf("  %-36s | axes+=(%.4f, %.4f, %.4f) | max_PA+=(%.6f) | max_PA−=%.6f | planar=%.6f | mirror err=%.2e\n",
                        basename(bf), ch_plus.lmin_axes[1], ch_plus.lmin_axes[2], ch_plus.lmin_axes[3],
                        ch_plus.max_lmin_pa, ch_minus.max_lmin_pa, ch_planar.max_lmin_pa, mirror_residual)
                push!(br_rows, @sprintf("| %s | %.4f | %.4f | %.4f | %.6f | %.6f | %.6f | %.6f | %.2e |",
                        basename(bf), ch_plus.lmin_axes[1], ch_plus.lmin_axes[2], ch_plus.lmin_axes[3],
                        ch_plus.max_lmin_pa, ch_minus.max_lmin_pa, ch_planar.max_lmin_pa,
                        ch_plus.lmin_lab, mirror_residual))
            end
        end
    end

    report_path = "/home/goutev/ge64-model/runs/unified_framework_report.md"
    open(report_path, "w") do io
        println(io, "# Unified Nuclear Structure & Operator-Algebra Verification Report")
        println(io, "- Generated: $(Dates.now())")
        println(io, "- Runtime: $(round(time() - t0; digits=2)) s")
        println(io, "- Convention: Uniform 0-indexed radial nodes (`0f7/2, 1p3/2, 0f5/2, 1p1/2, 0g9/2`)")
        println(io, "- Max Kato Bruhat identity error `|λ_min(Υ) - σ_min(W0'W)^2|`: `$(max_kato_err)`")
        println(io, "- Doubled-Real Krein check (`M_$(kr.dim_real)(R)`): `idem=$(kr.idem_err)`, `comm_JC=$(kr.comm_JC_err)`, `Q_K=$(kr.quadric_err)`, `B_K=$(kr.incidence_err)`")
        println(io, "- Tilted planar `64Ge/56Ni` sampled-rotation check: `max_k λ_min(Υ_{χ_k}) = $(pa_test.max_lmin_pa)` vs. lab `conj(R)` = `$(pa_test.lmin_lab)` (`Phi(Υ_χ)` err=`$(pa_test.id_block_err)`, `λ-link` err=`$(pa_test.eig_link_err)`, sampled-rotation residual=`$(pa_test.rotation_residual)`, `σ_max(B)=$(round(pa_test.smax_B; digits=6))`)\n")
        println(io, "## Part 1: Static Minima — Peirce 5-Grading, Intra vs Full-HO Quadrupole, & PNP Sum Rules\n")
        println(io, "| Target | State | E_HFB (MeV) | E_PNP (MeV) | Q_intra (γ°) | Q_full (γ°) | 0f7/2 holes | ||P_{0f7/2} ρ P_{fp}||_F | <n(0g9/2)> | |Σ P E - E_HFB| | P(Z'=N') |")
        println(io, "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in md_rows
            println(io, r)
        end
        println(io, "\n## Part 2: Hermitian Kato Bruhat-Horizon Diagnostics\n")
        println(io, "| Series | ħω (MeV) | Q_full (γ°) | λ_min(Υ) | σ_min(W0'W) | |λ - σ²| | ||R - R0||_F |")
        println(io, "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in kato_rows
            println(io, r)
        end
        println(io, "\n## 80Br Chiral-Twin Kato Order Parameter\n")
        println(io, "`Υχ` is evaluated for the exact entrywise-conjugate twin and the separately saved `R_minus`. The planar self-pair is only an idempotence control; the planar lab-conjugate value is frame-dependent and is not itself a chirality classification. Part 4 reports the principal-axis comparison. Residuals expose projection, mirror, and realification assumptions.\n")
        println(io, "| Nucleus | ħω (MeV) | λmin(Υχ) | λmin(Υ±) | σmin² | Kato error | mirror residual | projection error | ||[Φ(R+),ηconj]||F | planar self λmin | planar lab-conjugate λmin | planar commutator | realification error |")
        println(io, "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        if isempty(br80_twin_rows)
            println(io, "| 80Br | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |")
        else
            for r in br80_twin_rows
                println(io, r)
            end
        end
        println(io, "\n## Part 4: Principal-Axis Chiral-Twin Diagnostic (`80Br`)\n")
        println(io, "_This finite-matrix comparison is not by itself a certificate of physical chirality, tunneling suppression, or doublet degeneracy. The routine selects one eigenbasis of the quadrupole tensor; degenerate principal values require separate basis-independent treatment. The rotation check above tests one sampled rotation only._\n")
        if isempty(br_rows)
            println(io, "_Pending `.jls` files in `/home/goutev/ge64-model/runs/80Br/`._")
        else
            println(io, "| File | λ_min(χ₁) | λ_min(χ₂) | λ_min(χ₃) | max_PA(+) | max_PA(−) | planar max_PA | lab conj (+) | mirror residual |")
            println(io, "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for r in br_rows
                println(io, r)
            end
        end
    end
    println("\nUnified report written cleanly to $report_path (elapsed $(round(time() - t0; digits=2)) s).")
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_unified_framework()
end
