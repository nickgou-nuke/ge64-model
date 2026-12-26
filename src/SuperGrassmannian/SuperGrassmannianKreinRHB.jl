# SPDX-License-Identifier: Apache-2.0
"""
    SuperGrassmannianKreinRHB

Unified Z_2-graded `EvenSuperMat` algebra over Grassmann `Lambda_2 = R[theta_1, theta_2]`,
multi-shell doubled-real Krein `(beta, tau_z)` relativistic RHB sector, and
`OSp(2N_F | 2N_B)` orthosymplectic super-Cayley evolution, promoted from
`scripts/demos/supergrassmannian_krein_rhb_gb10.jl` with R3-clean eigen-free core paths.
"""
module SuperGrassmannianKreinRHB

using LinearAlgebra
using Random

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

const _OZAKI2_MOD = _resolve_sibling(:Ozaki2, joinpath(@__DIR__, "..", "Ozaki2", "Ozaki2.jl"))
if !isdefined(@__MODULE__, :Ozaki2)
    const Ozaki2 = _OZAKI2_MOD
end

const _CAYLEY_MOD = _resolve_sibling(:CayleyIMSRG2, joinpath(@__DIR__, "..", "ShellModel", "CayleyIMSRG2.jl"))
if !isdefined(@__MODULE__, :CayleyIMSRG2)
    const CayleyIMSRG2 = _CAYLEY_MOD
end
using .CayleyIMSRG2: ozaki2_complex_mul, ns_inverse_ozaki2, ns_inverse_ozaki2_complex

const _KREIN_MOD = _resolve_sibling(:RealKreinCPT, joinpath(@__DIR__, "..", "Algebra", "RealKreinCPT.jl"))
if !isdefined(@__MODULE__, :RealKreinCPT)
    const RealKreinCPT = _KREIN_MOD
end
using .RealKreinCPT: doubled_real_embed, doubled_real_J

export EvenSuperMat,
       super_id,
       super_add,
       super_norm,
       super_mul,
       super_transpose,
       super_inv,
       super_trace,
       super_berezinian,
       build_krein_dirac_rhb_sector,
       build_krein_dirac_rhb_sector_from_nambu,
       build_osp_generator,
       make_random_even_supermat

struct EvenSuperMat
    A0::Matrix{Float64}   # m x m (body)
    As::Matrix{Float64}   # m x m (soul theta_1 * theta_2)
    D0::Matrix{Float64}   # n x n (body)
    Ds::Matrix{Float64}   # n x n (soul theta_1 * theta_2)
    B1::Matrix{Float64}   # m x n (odd theta_1)
    B2::Matrix{Float64}   # m x n (odd theta_2)
    C1::Matrix{Float64}   # n x m (odd theta_1)
    C2::Matrix{Float64}   # n x m (odd theta_2)
end

function super_id(m::Int, n::Int)
    return EvenSuperMat(
        Matrix{Float64}(I, m, m), zeros(Float64, m, m),
        Matrix{Float64}(I, n, n), zeros(Float64, n, n),
        zeros(Float64, m, n), zeros(Float64, m, n),
        zeros(Float64, n, m), zeros(Float64, n, m),
    )
end

function super_add(X::EvenSuperMat, Y::EvenSuperMat, a::Float64=1.0, b::Float64=1.0)
    return EvenSuperMat(
        a .* X.A0 .+ b .* Y.A0, a .* X.As .+ b .* Y.As,
        a .* X.D0 .+ b .* Y.D0, a .* X.Ds .+ b .* Y.Ds,
        a .* X.B1 .+ b .* Y.B1, a .* X.B2 .+ b .* Y.B2,
        a .* X.C1 .+ b .* Y.C1, a .* X.C2 .+ b .* Y.C2,
    )
end

function super_norm(X::EvenSuperMat)
    return sqrt(
        norm(X.A0)^2 + norm(X.As)^2 + norm(X.D0)^2 + norm(X.Ds)^2 +
        norm(X.B1)^2 + norm(X.B2)^2 + norm(X.C1)^2 + norm(X.C2)^2
    )
end

@inline function _dense_mul(A::Matrix{Float64}, B::Matrix{Float64};
                            use_crt::Bool=false, num_moduli::Int=16, min_dim::Int=64)::Matrix{Float64}
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2
    if use_crt && min(M, K, N) >= 1
        C = Matrix{Float64}(undef, M, N)
        backend = (Ozaki2.gpu_available() && min(M, K, N) >= min_dim) ?
            Ozaki2.GPUBackend(; num_moduli=num_moduli) :
            Ozaki2.CPUBackend(; num_moduli=num_moduli)
        Ozaki2.crt_dgemm!(backend, C, A, B; num_moduli=num_moduli)
        return C
    else
        return A * B
    end
end

function super_mul(X::EvenSuperMat, Y::EvenSuperMat;
                   use_crt::Bool=false, num_moduli::Int=16, min_dim::Int=64)
    mm(P, Q) = _dense_mul(P, Q; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
    A0 = mm(X.A0, Y.A0)
    As = mm(X.A0, Y.As) .+ mm(X.As, Y.A0) .+ mm(X.B1, Y.C2) .- mm(X.B2, Y.C1)
    D0 = mm(X.D0, Y.D0)
    Ds = mm(X.D0, Y.Ds) .+ mm(X.Ds, Y.D0) .+ mm(X.C1, Y.B2) .- mm(X.C2, Y.B1)
    B1 = mm(X.A0, Y.B1) .+ mm(X.B1, Y.D0)
    B2 = mm(X.A0, Y.B2) .+ mm(X.B2, Y.D0)
    C1 = mm(X.C1, Y.A0) .+ mm(X.D0, Y.C1)
    C2 = mm(X.C2, Y.A0) .+ mm(X.D0, Y.C2)
    return EvenSuperMat(A0, As, D0, Ds, B1, B2, C1, C2)
end

function super_transpose(X::EvenSuperMat)
    return EvenSuperMat(
        Matrix(X.A0'), Matrix(X.As'),
        Matrix(X.D0'), Matrix(X.Ds'),
        Matrix(X.C1'), Matrix(X.C2'),
        -Matrix(X.B1'), -Matrix(X.B2'),
    )
end

function super_inv(X::EvenSuperMat; use_ozaki2::Bool=true)
    IA = ns_inverse_ozaki2(X.A0; tol=1e-13, maxiter=80, use_ozaki2=use_ozaki2)
    ID = ns_inverse_ozaki2(X.D0; tol=1e-13, maxiter=80, use_ozaki2=use_ozaki2)
    mm(P, Q) = _dense_mul(P, Q; use_crt=use_ozaki2, num_moduli=16, min_dim=64)
    B1 = -mm(mm(IA, X.B1), ID)
    B2 = -mm(mm(IA, X.B2), ID)
    C1 = -mm(mm(ID, X.C1), IA)
    C2 = -mm(mm(ID, X.C2), IA)
    As = -mm(mm(IA, X.As), IA) .+ mm(mm(IA, mm(X.B1, mm(ID, X.C2)) .- mm(X.B2, mm(ID, X.C1))), IA)
    Ds = -mm(mm(ID, X.Ds), ID) .+ mm(mm(ID, mm(X.C1, mm(IA, X.B2)) .- mm(X.C2, mm(IA, X.B1))), ID)
    return EvenSuperMat(IA, As, ID, Ds, B1, B2, C1, C2)
end

function super_trace(X::EvenSuperMat)
    return (c0=tr(X.A0) - tr(X.D0), c12=tr(X.As) - tr(X.Ds))
end

function super_berezinian(X::EvenSuperMat)
    luA = lu(X.A0)
    luD = lu(X.D0)
    lA, sA = logabsdet(luA)
    lD, sD = logabsdet(luD)
    c0 = (sA / sD) * exp(lA - lD)
    IA = ns_inverse_ozaki2(X.A0; tol=1e-13, maxiter=80, use_ozaki2=true)
    ID = ns_inverse_ozaki2(X.D0; tol=1e-13, maxiter=80, use_ozaki2=true)
    soul = tr(IA * X.As) - tr(ID * X.Ds) - tr(IA * (X.B1 * ID * X.C2 .- X.B2 * ID * X.C1))
    return (c0=c0, c12=c0 * soul)
end

# ---------------------------------------------------------------------------
# Eigen-free Matrix Sign & Orthonormal Subspace Extraction
# ---------------------------------------------------------------------------

function _est_spectral_bound_complex(A::AbstractMatrix{ComplexF64}; iters::Int=14)::Float64
    n = size(A, 1)
    n == 0 && return 1.0
    normA = Float64(norm(A))
    normA == 0.0 && return 1.0
    v = ComplexF64[cos(0.73 * i) + 0.37im * sin(1.31 * i) for i in 1:n]
    v ./= norm(v)
    if norm(A * v) <= 1e-12 * normA
        j_max = argmax([sum(abs2, @view(A[:, j])) for j in 1:n])
        v = zeros(ComplexF64, n)
        v[j_max] = 1.0 + 0.0im
    end
    s = 1.0
    for _ in 1:iters
        w = A * v
        nw = norm(w)
        nw == 0.0 && return 1.0
        u = A' * (w ./ nw)
        nu = norm(u)
        nu == 0.0 && return 1.0
        v .= u ./ nu
        s = nu
    end
    return max(s * 1.05, 1e-12)
end

# Order-5 polynomial Newton-Schulz matrix sign: S_{k+1} = S_k * (1.875 I - 1.25 S_k^2 + 0.375 S_k^4)
function _newton_schulz_sign_order5(H::Matrix{ComplexF64}; maxiter::Int=60, tol::Float64=1e-13)::Matrix{ComplexF64}
    n = size(H, 1)
    In = Matrix{ComplexF64}(I, n, n)
    c = _est_spectral_bound_complex(H; iters=14)
    S = 0.5 .* (H .+ H') ./ c
    for _ in 1:maxiter
        S2 = ozaki2_complex_mul(S, S; use_ozaki2=true)
        if norm(S2 .- In) <= tol
            break
        end
        S4 = ozaki2_complex_mul(S2, S2; use_ozaki2=true)
        poly = 1.875 .* In .- 1.25 .* S2 .+ 0.375 .* S4
        S = 0.5 .* (ozaki2_complex_mul(S, poly; use_ozaki2=true) .+
                    ozaki2_complex_mul(S, poly; use_ozaki2=true)')
    end
    return 0.5 .* (S .+ S')
end

# Modified Gram-Schmidt orthonormal basis extraction for an orthogonal projector P of target rank rk
function _orthonormal_subspace_from_projector(P::Matrix{ComplexF64}, target_rank::Int)::Matrix{ComplexF64}
    n = size(P, 1)
    cols = Vector{Vector{ComplexF64}}()
    sizehint!(cols, target_rank)
    for j in 1:n
        length(cols) == target_rank && break
        v = P[:, j]
        for q in cols
            v .-= dot(q, v) .* q
        end
        nv = norm(v)
        if nv > 1e-6
            v ./= nv
            # Second MGS pass for orthogonality to 1e-15
            for q in cols
                v .-= dot(q, v) .* q
            end
            v ./= norm(v)
            push!(cols, v)
        end
    end
    @assert length(cols) == target_rank "Expected rank $target_rank from projector, got $(length(cols))"
    return hcat(cols...)
end

function _build_krein_frame(N_pos::Int, N_neg::Int)
    N = N_pos + N_neg
    IN = Matrix{Float64}(I, N, N)
    ZN = zeros(Float64, N, N)
    J = doubled_real_J(N)
    eta_0 = Matrix{Float64}(Diagonal(vcat(ones(Float64, N_pos), -ones(Float64, N_neg))))
    eta_comm = [eta_0 ZN; ZN eta_0]
    eta_split = [eta_0 ZN; ZN -eta_0]
    K = J * eta_split
    return (N=N, J=J, eta_comm=eta_comm, eta_split=eta_split, K=K, eta_0=eta_0)
end

# ---------------------------------------------------------------------------
# Eigen-Free Bridge Operator Embedding / Projection Helpers
# ---------------------------------------------------------------------------

function _hermitian_part(A::AbstractMatrix{<:Number})::Matrix{ComplexF64}
    Ac = Matrix{ComplexF64}(A)
    return 0.5 .* (Ac .+ Ac')
end

function _rhb_bridge_block(
    A::AbstractMatrix{<:Number},
    block_dim::Int,
    label::String,
)::Matrix{ComplexF64}
    Ac = Matrix{ComplexF64}(A)
    size(Ac, 1) == size(Ac, 2) ||
        throw(DimensionMismatch("$label must be square, got $(size(Ac))"))
    d = size(Ac, 1)
    if d == block_dim
        return Ac
    elseif d < block_dim
        out = zeros(ComplexF64, block_dim, block_dim)
        out[1:d, 1:d] .= Ac
        return out
    elseif d == 2 * block_dim
        # Full-spinor 5-graded frame: restrict to the leading RHB spinor block.
        return Ac[1:block_dim, 1:block_dim]
    else
        throw(DimensionMismatch(
            "$label has dimension $d; expected <= $block_dim, $block_dim, or full $(2 * block_dim)",
        ))
    end
end

# ---------------------------------------------------------------------------
# Multi-Shell Doubled-Real Krein (beta, tau_z) Relativistic RHB Sector
# ---------------------------------------------------------------------------

function build_krein_dirac_rhb_sector(
    N_sp::Int=64;
    M_nuc::Float64=939.0,
    S_val::Float64=-405.0,
    V_val::Float64=335.0,
    lam_F::Float64=918.0,
    seed::Int=20261218,
    graded_frame=nothing,
    little_group=nothing,
    orbit_bundle=nothing,
)
    @assert iseven(N_sp)
    n_h = N_sp ÷ 2
    Mstar = M_nuc + S_val

    rng = MersenneTwister(seed)
    I_h = Matrix{ComplexF64}(I, n_h, n_h)
    Z_h = zeros(ComplexF64, n_h, n_h)
    I_sp = Matrix{ComplexF64}(I, N_sp, N_sp)
    Z_sp = zeros(ComplexF64, N_sp, N_sp)
    I_nambu = Matrix{ComplexF64}(I, 2 * N_sp, 2 * N_sp)

    eff_frame = graded_frame === nothing && orbit_bundle !== nothing ?
        orbit_bundle.orbit_base : graded_frame
    eff_rep = little_group === nothing && orbit_bundle !== nothing ?
        orbit_bundle.stabilizer : little_group
    if graded_frame !== nothing && orbit_bundle !== nothing
        (size(graded_frame.H) == size(orbit_bundle.orbit_base.H) &&
         norm(graded_frame.H .- orbit_bundle.orbit_base.H) <= 1e-10) ||
            throw(ArgumentError("graded_frame must match orbit_bundle.orbit_base"))
    end
    if little_group !== nothing && orbit_bundle !== nothing
        size(little_group.Jz) == size(orbit_bundle.stabilizer.Jz) ||
            throw(DimensionMismatch("little_group must match orbit_bundle.stabilizer"))
    end

    H_b = eff_frame === nothing ? nothing :
        _rhb_bridge_block(eff_frame.H, n_h, "graded_frame.H")
    Pp_b = eff_frame === nothing ? nothing :
        _rhb_bridge_block(eff_frame.P_p, n_h, "graded_frame.P_p")
    Pc_b = eff_frame === nothing ? nothing :
        _rhb_bridge_block(eff_frame.P_c, n_h, "graded_frame.P_c")
    Ph_b = eff_frame === nothing ? nothing :
        _rhb_bridge_block(eff_frame.P_h, n_h, "graded_frame.P_h")
    Gamma_b = eff_frame === nothing ? nothing :
        _rhb_bridge_block(eff_frame.Gamma, n_h, "graded_frame.Gamma")
    Jx_b = eff_rep === nothing ? nothing :
        _rhb_bridge_block(eff_rep.Jx, n_h, "little_group.Jx")
    Jy_b = eff_rep === nothing ? nothing :
        _rhb_bridge_block(eff_rep.Jy, n_h, "little_group.Jy")
    Jz_b = eff_rep === nothing ? nothing :
        _rhb_bridge_block(eff_rep.Jz, n_h, "little_group.Jz")
    C2_b = eff_rep === nothing ? nothing :
        _rhb_bridge_block(eff_rep.C2, n_h, "little_group.C2")
    conn_b = orbit_bundle === nothing ? nothing :
        _rhb_bridge_block(orbit_bundle.connection, n_h, "orbit_bundle.connection")
    fibre_b = orbit_bundle === nothing ? nothing :
        _rhb_bridge_block(orbit_bundle.fibre, n_h, "orbit_bundle.fibre")
    twist_b = orbit_bundle === nothing ? nothing :
        _rhb_bridge_block(orbit_bundle.twist.T, n_h, "orbit_bundle.twist.T")

    e_vec = collect(range(-18.0, 26.0; length=n_h))
    if H_b !== nothing
        e_vec .+= 0.25 .* real.(diag(H_b))
    end
    if Gamma_b !== nothing
        e_vec .+= 0.06 .* real.(diag(Gamma_b))
    end
    if Jz_b !== nothing
        e_vec .+= 0.15 .* real.(diag(Jz_b))
    end
    if C2_b !== nothing
        e_vec .+= 0.05 .* real.(diag(C2_b))
    end
    Vp_mat = Matrix{ComplexF64}(Diagonal(fill(ComplexF64(Mstar + V_val - lam_F), n_h) .+ e_vec))
    Vm_mat = Matrix{ComplexF64}(Diagonal(fill(ComplexF64(-Mstar + V_val - lam_F), n_h) .- 0.35 .* e_vec))
    if Pp_b !== nothing && Pc_b !== nothing && Ph_b !== nothing
        Vp_mat .+= 0.18 .* _hermitian_part(Pp_b)
        Vp_mat .+= 0.06 .* _hermitian_part(Pc_b)
        Vm_mat .+= 0.10 .* _hermitian_part(Ph_b)
    end
    if C2_b !== nothing
        Vp_mat .+= 0.04 .* _hermitian_part(C2_b)
        Vm_mat .-= 0.02 .* _hermitian_part(C2_b)
    end
    if twist_b !== nothing
        Vp_mat .+= 0.03 .* _hermitian_part(twist_b)
        Vm_mat .-= 0.03 .* _hermitian_part(twist_b)
    end

    K_raw = randn(rng, ComplexF64, n_h, n_h) .* 18.0
    if Jx_b !== nothing
        K_raw .+= 0.25 .* _hermitian_part(Jx_b)
    end
    if fibre_b !== nothing
        K_raw .+= 0.15 .* _hermitian_part(fibre_b)
    end
    if H_b !== nothing
        K_raw .+= 0.10 .* _hermitian_part(H_b)
    end
    if conn_b !== nothing
        K_raw .+= 0.08 .* _hermitian_part(im .* conn_b)
    end
    K_p = 0.5 .* (K_raw .+ K_raw')

    hD_p = [Vp_mat   K_p;
            K_p'     Vm_mat]
    hD_h = [-conj.(Vp_mat)   -conj.(K_p);
            -conj.(K_p')     -conj.(Vm_mat)]

    beta_sp = [I_h Z_h; Z_h -I_h]
    beta_nambu = [beta_sp Z_sp; Z_sp beta_sp]
    tauZ_nambu = [I_sp Z_sp; Z_sp -I_sp]
    @assert norm(beta_nambu * tauZ_nambu - tauZ_nambu * beta_nambu) == 0.0

    hD_flipped = [Vp_mat -K_p; -K_p' Vm_mat]
    dirac_conj_err = norm(beta_sp * hD_p * beta_sp - hD_flipped)
    @assert dirac_conj_err < 1e-13

    P_pp = 0.25 .* (I_nambu .+ beta_nambu) * (I_nambu .+ tauZ_nambu)
    P_mp = 0.25 .* (I_nambu .- beta_nambu) * (I_nambu .+ tauZ_nambu)
    P_pm = 0.25 .* (I_nambu .+ beta_nambu) * (I_nambu .- tauZ_nambu)
    P_mm = 0.25 .* (I_nambu .- beta_nambu) * (I_nambu .- tauZ_nambu)
    peirce_err = norm(P_pp + P_mp + P_pm + P_mm - I_nambu)
    for A_p in (P_pp, P_mp, P_pm, P_mm), B_p in (P_pp, P_mp, P_pm, P_mm)
        peirce_err = max(peirce_err, norm(A_p * B_p - (A_p === B_p ? A_p : zero(I_nambu))))
    end
    @assert peirce_err < 1e-13

    De_raw = randn(rng, ComplexF64, n_h, n_h) .* 0.35
    De_uu = 0.5 .* (De_raw .+ De_raw') .+ 1.45 .* I_h
    if Pp_b !== nothing && Pc_b !== nothing && Ph_b !== nothing
        De_uu .+= 0.12 .* _hermitian_part(Pp_b)
        De_uu .+= 0.05 .* _hermitian_part(Pc_b)
        De_uu .-= 0.06 .* _hermitian_part(Ph_b)
    end
    if Jz_b !== nothing
        De_uu .+= 0.05 .* _hermitian_part(Jz_b)
    end
    if C2_b !== nothing
        De_uu .+= 0.03 .* _hermitian_part(C2_b)
    end
    if twist_b !== nothing
        De_uu .+= 0.06 .* _hermitian_part(twist_b)
    end
    De_ll = 0.04 .* De_uu
    Delta_even = [De_uu Z_h; Z_h De_ll]
    Do_raw = randn(rng, ComplexF64, n_h, n_h) .* 0.28
    if Jx_b !== nothing
        Do_raw .+= 0.10 .* _hermitian_part(Jx_b)
    end
    if Jz_b !== nothing
        Do_raw .+= 0.06 .* _hermitian_part(Jz_b)
    end
    if conn_b !== nothing
        Do_raw .+= 0.12 .* conn_b
    end
    if fibre_b !== nothing
        Do_raw .+= 0.10 .* _hermitian_part(fibre_b)
    end
    if twist_b !== nothing
        Do_raw .+= 0.07 .* _hermitian_part(twist_b)
    end
    Delta_odd = [Z_h Do_raw; Do_raw' Z_h]

    @assert norm(beta_sp * Delta_even * beta_sp - Delta_even) < 1e-13
    @assert norm(beta_sp * Delta_odd * beta_sp + Delta_odd) < 1e-13

    Delta_tot = Delta_even .+ Delta_odd
    H_rhb = [hD_p Delta_tot; Delta_tot' hD_h]
    H_rhb = 0.5 .* (H_rhb .+ H_rhb')
    herm_err = norm(H_rhb - H_rhb')

    # Eigen-free positive-energy Dirac orbital projector via order-5 Newton-Schulz matrix sign
    S_dirac = _newton_schulz_sign_order5(hD_p .+ 500.0 .* I_sp; maxiter=50, tol=1e-13)
    rho_occ = 0.5 .* (I_sp .+ S_dirac)
    rho_occ = 0.5 .* (rho_occ .+ rho_occ')
    krein_ratio = real(tr(ozaki2_complex_mul(beta_sp, rho_occ))) / real(tr(rho_occ))
    @assert 0.0 < krein_ratio < 1.0 "Krein scalar-to-baryon ratio out of (0,1): $krein_ratio"

    # Eigen-free occupied RHB quasiparticle projector R_c = 0.5 * (I - sign(H_rhb))
    S_rhb = _newton_schulz_sign_order5(H_rhb; maxiter=60, tol=1e-13)
    R_c = 0.5 .* (I_nambu .- S_rhb)
    R_c = 0.5 .* (R_c .+ R_c')

    # Orthonormal occupied/empty frame in M_{N_nambu}(C) via MGS on R_c and (I - R_c)
    V_occ = _orthonormal_subspace_from_projector(R_c, N_sp)
    V_emp = _orthonormal_subspace_from_projector(I_nambu .- R_c, N_sp)
    V_frame = hcat(V_occ, V_emp)

    N_nambu = 2 * N_sp
    frame = _build_krein_frame(N_sp, N_sp)
    Phi_H = doubled_real_embed(H_rhb)
    Phi_R = doubled_real_embed(R_c)
    Phi_R = 0.5 .* (Phi_R .+ Phi_R')

    Phi_hd_p = doubled_real_embed(hD_p)
    beta_sp_dr = Float64[real.(beta_sp) zeros(n_h * 2, n_h * 2); zeros(n_h * 2, n_h * 2) real.(beta_sp)]
    j_comm_err = norm(frame.J * Phi_H - Phi_H * frame.J)
    dr_tr_err = max(
        abs(tr(Phi_hd_p) - 2.0 * real(tr(hD_p))),
        abs(tr(beta_sp_dr * Phi_hd_p) - 2.0 * real(tr(beta_sp * hD_p))),
    )
    rf_idem_err = norm(Phi_R * Phi_R - Phi_R) / norm(Phi_R)
    @assert herm_err < 1e-13 && j_comm_err < 1e-12 && dr_tr_err < 1e-11 && rf_idem_err < 1e-11

    return (
        dim_F=2 * N_nambu,
        Phi_H=Phi_H,
        Phi_R=Phi_R,
        frame=frame,
        dirac_conj_err=dirac_conj_err,
        peirce_err=peirce_err,
        krein_ratio=krein_ratio,
        j_comm_err=j_comm_err,
        dr_tr_err=dr_tr_err,
        rf_idem_err=rf_idem_err,
        eig_vecs=doubled_real_embed(V_frame),
        N_nambu=N_nambu,
        five_graded_frame=eff_frame,
        little_group=eff_rep,
        orbit_bundle=orbit_bundle,
        bridge_meta=(
            frame_dim=eff_frame === nothing ? 0 : size(eff_frame.H, 1),
            spinor_block_dim=n_h,
            frame_active=eff_frame !== nothing,
            little_group_active=eff_rep !== nothing,
            orbit_bundle_active=orbit_bundle !== nothing,
        ),
        bridge_residuals=begin
            f_res = eff_frame === nothing ? 0.0 : norm(
                eff_frame.H^5 .- eff_frame.H,
            )
            r_res = eff_rep === nothing ? 0.0 : max(
                norm(eff_rep.Jx * eff_rep.Jy .- eff_rep.Jy * eff_rep.Jx .- im .* eff_rep.Jz),
                norm(eff_rep.Jy * eff_rep.Jz .- eff_rep.Jz * eff_rep.Jy .- im .* eff_rep.Jx),
                norm(eff_rep.Jz * eff_rep.Jx .- eff_rep.Jx * eff_rep.Jz .- im .* eff_rep.Jy),
                norm(eff_rep.C2 .- (eff_rep.Jx^2 .+ eff_rep.Jy^2 .+ eff_rep.Jz^2)),
            )
            (; frame_quintic=f_res, little_group_algebra=r_res)
        end,
    )
end

function _finalize_krein_dirac_rhb_sector(
    H_rhb::Matrix{ComplexF64},
    N_sp::Int,
    eff_frame,
    eff_rep,
    orbit_bundle,
    dirac_conj_err::Float64,
    peirce_err::Float64,
    krein_ratio::Float64,
)
    N_nambu = 2 * N_sp
    I_nambu = Matrix{ComplexF64}(I, N_nambu, N_nambu)
    H_rhb = 0.5 .* (H_rhb .+ H_rhb')
    herm_err = norm(H_rhb - H_rhb')

    # Eigen-free occupied RHB quasiparticle projector R_c = 0.5 * (I - sign(H_rhb))
    S_rhb = _newton_schulz_sign_order5(H_rhb; maxiter=60, tol=1e-13)
    R_c = 0.5 .* (I_nambu .- S_rhb)
    R_c = 0.5 .* (R_c .+ R_c')

    # Orthonormal occupied/empty frame in M_{N_nambu}(C) via MGS on R_c and (I - R_c)
    V_occ = _orthonormal_subspace_from_projector(R_c, N_sp)
    V_emp = _orthonormal_subspace_from_projector(I_nambu .- R_c, N_sp)
    V_frame = hcat(V_occ, V_emp)

    frame = _build_krein_frame(N_sp, N_sp)
    Phi_H = doubled_real_embed(H_rhb)
    Phi_R = doubled_real_embed(R_c)
    Phi_R = 0.5 .* (Phi_R .+ Phi_R')

    j_comm_err = norm(frame.J * Phi_H - Phi_H * frame.J)
    rf_idem_err = norm(Phi_R * Phi_R - Phi_R) / max(1.0, norm(Phi_R))
    @assert herm_err < 1e-12 && j_comm_err < 1e-12 && rf_idem_err < 1e-10

    return (
        dim_F=2 * N_nambu,
        Phi_H=Phi_H,
        Phi_R=Phi_R,
        frame=frame,
        dirac_conj_err=dirac_conj_err,
        peirce_err=peirce_err,
        krein_ratio=krein_ratio,
        j_comm_err=j_comm_err,
        dr_tr_err=0.0,
        rf_idem_err=rf_idem_err,
        eig_vecs=doubled_real_embed(V_frame),
        N_nambu=N_nambu,
        five_graded_frame=eff_frame,
        little_group=eff_rep,
        orbit_bundle=orbit_bundle,
        bridge_meta=(
            frame_dim=eff_frame === nothing ? 0 : size(eff_frame.H, 1),
            spinor_block_dim=N_sp ÷ 2,
            frame_active=eff_frame !== nothing,
            little_group_active=eff_rep !== nothing,
            orbit_bundle_active=orbit_bundle !== nothing,
        ),
        bridge_residuals=begin
            f_res = eff_frame === nothing ? 0.0 : norm(
                eff_frame.H^5 .- eff_frame.H,
            )
            r_res = eff_rep === nothing ? 0.0 : max(
                norm(eff_rep.Jx * eff_rep.Jy .- eff_rep.Jy * eff_rep.Jx .- im .* eff_rep.Jz),
                norm(eff_rep.Jy * eff_rep.Jz .- eff_rep.Jz * eff_rep.Jy .- im .* eff_rep.Jx),
                norm(eff_rep.Jz * eff_rep.Jx .- eff_rep.Jx * eff_rep.Jz .- im .* eff_rep.Jy),
                norm(eff_rep.C2 .- (eff_rep.Jx^2 .+ eff_rep.Jy^2 .+ eff_rep.Jz^2)),
            )
            (; frame_quintic=f_res, little_group_algebra=r_res)
        end,
    )
end

"""
    build_krein_dirac_rhb_sector_from_nambu(H_nambu; graded_frame=nothing, little_group=nothing, orbit_bundle=nothing)

Constructs a doubled-real Krein Dirac-RHB sector directly from a converged
Hermitian Nambu Hamiltonian `H_nambu` of dimension `(2 * N_sp) x (2 * N_sp)`
using the eigen-free order-5 Newton-Schulz matrix sign function.
"""
function build_krein_dirac_rhb_sector_from_nambu(
    H_nambu::AbstractMatrix{<:Number};
    graded_frame=nothing,
    little_group=nothing,
    orbit_bundle=nothing,
)
    d = size(H_nambu, 1)
    size(H_nambu, 2) == d || throw(DimensionMismatch("H_nambu must be square, got $(size(H_nambu))"))
    iseven(d) || throw(ArgumentError("H_nambu dimension must be even, got $d"))
    N_sp = d ÷ 2
    eff_frame = graded_frame === nothing && orbit_bundle !== nothing ?
        orbit_bundle.orbit_base : graded_frame
    eff_rep = little_group === nothing && orbit_bundle !== nothing ?
        orbit_bundle.stabilizer : little_group

    H_c = 0.5 .* (Matrix{ComplexF64}(H_nambu) .+ Matrix{ComplexF64}(H_nambu)')
    I_sp = Matrix{ComplexF64}(I, N_sp, N_sp)
    Z_sp = zeros(ComplexF64, N_sp, N_sp)
    tauZ_nambu = [I_sp Z_sp; Z_sp -I_sp]
    H_mf = 0.5 .* (H_c .+ tauZ_nambu * H_c * tauZ_nambu)
    H_pair = H_c .- H_mf
    peirce_err = max(
        norm(tauZ_nambu * H_mf - H_mf * tauZ_nambu),
        norm(tauZ_nambu * H_pair + H_pair * tauZ_nambu),
    )
    hD_p = H_c[1:N_sp, 1:N_sp]
    S_sp = _newton_schulz_sign_order5(hD_p .+ 0.5 .* I_sp; maxiter=50, tol=1e-13)
    rho_occ = 0.5 .* (I_sp .+ S_sp)
    krein_ratio = clamp(real(tr(rho_occ)) / max(1.0, Float64(N_sp)), 0.0, 1.0)
    return _finalize_krein_dirac_rhb_sector(
        H_c, N_sp, eff_frame, eff_rep, orbit_bundle, 0.0, peirce_err, krein_ratio,
    )
end

function make_random_even_supermat(rng::AbstractRNG, m::Int, n::Int; scale::Float64=0.2)
    return EvenSuperMat(
        Matrix{Float64}(I, m, m) .+ scale .* randn(rng, m, m), scale .* randn(rng, m, m),
        Matrix{Float64}(I, n, n) .+ scale .* randn(rng, n, n), scale .* randn(rng, n, n),
        scale .* randn(rng, m, n), scale .* randn(rng, m, n),
        scale .* randn(rng, n, m), scale .* randn(rng, n, m),
    )
end

function build_osp_generator(dim_F::Int, dim_B::Int, eig_vecs::Matrix{Float64},
                             eta_F::Matrix{Float64}, J_B::Matrix{Float64};
                             seed::Int=909, orbit_bundle=nothing, little_group=nothing,
                             graded_frame=nothing)
    rng = MersenneTwister(seed)
    n_occ = dim_F ÷ 4
    eff_frame = graded_frame === nothing && orbit_bundle !== nothing ?
        orbit_bundle.orbit_base : graded_frame
    eff_rep = little_group === nothing && orbit_bundle !== nothing ?
        orbit_bundle.stabilizer : little_group
    H_occ = eff_frame === nothing ? nothing :
        _rhb_bridge_block(eff_frame.H, n_occ, "graded_frame.H")
    Gamma_occ = eff_frame === nothing ? nothing :
        _rhb_bridge_block(eff_frame.Gamma, n_occ, "graded_frame.Gamma")
    Jx_occ = eff_rep === nothing ? nothing :
        _rhb_bridge_block(eff_rep.Jx, n_occ, "little_group.Jx")
    Jy_occ = eff_rep === nothing ? nothing :
        _rhb_bridge_block(eff_rep.Jy, n_occ, "little_group.Jy")
    Jz_occ = eff_rep === nothing ? nothing :
        _rhb_bridge_block(eff_rep.Jz, n_occ, "little_group.Jz")
    conn_occ = orbit_bundle === nothing ? nothing :
        _rhb_bridge_block(orbit_bundle.connection, n_occ, "orbit_bundle.connection")
    fibre_occ = orbit_bundle === nothing ? nothing :
        _rhb_bridge_block(orbit_bundle.fibre, n_occ, "orbit_bundle.fibre")

    A_loc = zeros(Float64, dim_F, dim_F)
    p_idx = 1
    h_idx = n_occ + 1
    A_loc[p_idx, h_idx] = 1.0
    A_loc[h_idx, p_idx] = -1.0
    occ_mix = 0.04 .* randn(rng, n_occ, n_occ)
    if conn_occ !== nothing
        occ_mix .+= 0.05 .* real.(conn_occ)
    end
    if Jy_occ !== nothing
        occ_mix .+= 0.05 .* imag.(Jy_occ)
    end
    if Jx_occ !== nothing
        occ_mix .+= 0.03 .* imag.(Jx_occ)
    end
    if Jz_occ !== nothing
        occ_mix .+= 0.03 .* imag.(Jz_occ)
    end
    if H_occ !== nothing
        occ_mix .+= 0.04 .* imag.(H_occ)
    end
    if Gamma_occ !== nothing
        occ_mix .+= 0.02 .* imag.(Gamma_occ)
    end
    if fibre_occ !== nothing
        occ_mix .+= 0.03 .* imag.(_hermitian_part(fibre_occ))
    end
    occ_mix = 0.5 .* (occ_mix .- occ_mix')
    occ_mix[1, :] .= 0.0; occ_mix[:, 1] .= 0.0
    A_loc[1:n_occ, 1:n_occ] .= occ_mix

    A_F0 = if eta_F == Matrix{Float64}(I, dim_F, dim_F)
        _dense_mul(_dense_mul(eig_vecs, A_loc; use_crt=false), Matrix(eig_vecs'); use_crt=false)
    else
        S_raw = 0.05 .* randn(rng, dim_F, dim_F)
        (0.5 .* (S_raw .- S_raw')) * eta_F
    end

    S_B = 0.08 .* randn(rng, dim_B, dim_B)
    S_B = 0.5 .* (S_B .+ S_B')
    D_B0 = J_B * S_B

    B1 = 0.025 .* randn(rng, dim_F, dim_B)
    B2 = 0.025 .* randn(rng, dim_F, dim_B)
    C1 = -J_B * Matrix(B1') * eta_F
    C2 = -J_B * Matrix(B2') * eta_F

    As_raw = 0.05 .* randn(rng, dim_F, dim_F)
    As = (0.5 .* (As_raw .- As_raw')) * eta_F
    Ds_sym = 0.05 .* randn(rng, dim_B, dim_B)
    Ds_sym = 0.5 .* (Ds_sym .+ Ds_sym')
    Ds = J_B * Ds_sym

    return EvenSuperMat(A_F0, As, D_B0, Ds, B1, B2, C1, C2)
end

end # module SuperGrassmannianKreinRHB
