#!/usr/bin/env julia
"""
Loops the full 3x3 quadrupole tensor (Q_tot, gamma), Kato Bruhat-horizon overlap lambda_min(Upsilon(omega)),
and Z_16 x Z_16 PNP sum-rule / pn-condensate diagnostics back onto 64Ge (56Ni core, Ge64_Ni56core_fpg92.snt).
"""

using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "ge64_hfb_grassmann.jl"))
include(joinpath(@__DIR__, "peirce_projectors.jl"))

function build_cartesian_Q_tensors(data)
    N = length(data.morbs)
    Jx = zeros(ComplexF64, N, N)
    Jy = zeros(ComplexF64, N, N)
    Jz = zeros(ComplexF64, N, N)
    for p in 1:N
        mp = data.morbs[p]
        Jz[p, p] = 0.5 * mp.m2
        for q in 1:N
            mq = data.morbs[q]
            mp.orbit == mq.orbit || continue
            if mp.m2 == mq.m2 + 2
                val = 0.5 * sqrt(Float64(mq.j2 * (mq.j2 + 2) - mq.m2 * (mq.m2 + 2)))
                Jx[p, q] += 0.5 * val
                Jy[p, q] += -0.5im * val
            elseif mp.m2 + 2 == mq.m2
                val = 0.5 * sqrt(Float64(mp.j2 * (mp.j2 + 2) - mp.m2 * (mp.m2 + 2)))
                Jx[p, q] += 0.5 * val
                Jy[p, q] += 0.5im * val
            end
        end
    end
    @assert norm((Jx * Jy - Jy * Jx) - 1im * Jz) < 1e-13
    J = (Jx, Jy, Jz)

    Q = [zeros(ComplexF64, N, N) for _ in 1:3, _ in 1:3]
    orb_groups = Dict{Int, Vector{Int}}()
    for m in data.morbs
        push!(get!(orb_groups, m.orbit, Int[]), m.idx)
    end
    for (oid, idxs) in orb_groups
        orb = data.orbits[oid]
        j = 0.5 * orb.j2
        c_nlj = -(2.0 * orb.n + orb.l + 1.5) / (2.0 * j * (j + 1.0))
        J2_sub = j * (j + 1.0) * Matrix{ComplexF64}(I, length(idxs), length(idxs))
        for a in 1:3, b in 1:3
            Ja = J[a][idxs, idxs]
            Jb = J[b][idxs, idxs]
            blk = 1.5 * (Ja * Jb + Jb * Ja) - (a == b ? J2_sub : zeros(ComplexF64, length(idxs), length(idxs)))
            Q[a, b][idxs, idxs] .= c_nlj .* blk
        end
    end
    return Q
end

function quadrupole_invariants(rho::AbstractMatrix{<:Number}, Q)
    rho_c = ComplexF64.(rho)
    T = zeros(Float64, 3, 3)
    for a in 1:3, b in 1:3
        T[a, b] = real(tr(Q[a, b] * rho_c))
    end
    T = 0.5 .* (T .+ T')
    evals = sort(eigvals(Symmetric(T)); rev=true)
    Qtot = sqrt(max(0.0, (2.0 / 3.0) * sum(evals .^ 2)))
    gamma_deg = Qtot > 1e-10 ? rad2deg(acos(clamp(4.0 * prod(evals) / (Qtot^3), -1.0, 1.0)) / 3.0) : 0.0
    return (evals=evals, Qtot=Qtot, gamma_deg=gamma_deg, q20_z=T[3, 3])
end

function occupied_nambu_basis(R::AbstractMatrix{<:Number})
    n2 = size(R, 1)
    n = n2 ÷ 2
    Rh = Hermitian(0.5 .* (Matrix{ComplexF64}(R) .+ Matrix{ComplexF64}(R)'))
    F = eigen(Rh)
    idx = sortperm(real.(F.values); rev=true)[1:n]
    return F.vectors[:, idx]
end

function fast_pnp_sum_rules(R::AbstractMatrix{<:Number}, spe::Vector{Float64},
                            V_hf_mat::Matrix{Float64}, V_pair_mat::Matrix{Float64},
                            idx_p::Vector{Int}, idx_n::Vector{Int};
                            Z_target::Int=4, N_target::Int=4, M_p::Int=16, M_n::Int=16)
    N = length(spe)
    V_blk, U_blk = extract_bogoliubov_UV(R)
    V_hf_c = ComplexF64.(V_hf_mat)
    V_pair_c = ComplexF64.(V_pair_mat)
    spe_c = ComplexF64.(spe)

    rho0 = V_blk * V_blk'
    kappa0 = V_blk * U_blk'
    Gamma0 = reshape(V_hf_c * vec(transpose(rho0)), N, N)
    Delta0 = 0.5 .* reshape(V_pair_c * vec(kappa0), N, N)
    E_hfb0 = real(sum(spe_c[i] * rho0[i, i] for i in 1:N) +
                  0.5 * sum(conj.(rho0) .* Gamma0) +
                  0.5 * sum(conj.(kappa0) .* Delta0))

    Np_orb, Nn_orb = length(idx_p), length(idx_n)
    V_dag, U_dag = Matrix(V_blk'), Matrix(U_blk')
    ov_grid = zeros(ComplexF64, M_p, M_n)
    E_grid  = zeros(ComplexF64, M_p, M_n)

    for ip in 1:M_p, in_idx in 1:M_n
        phi_p = (2.0 * pi * (ip - 1)) / M_p
        phi_n = (2.0 * pi * (in_idx - 1)) / M_n
        zd = ones(ComplexF64, N)
        zd[idx_p] .= exp(1im * phi_p)
        zd[idx_n] .= exp(1im * phi_n)
        ZD = Diagonal(zd)
        M_tilde = V_dag * (ZD * V_blk) .+ U_dag * (conj(ZD) * U_blk)
        alpha = ((2 * Z_target - Np_orb) * phi_p + (2 * N_target - Nn_orb) * phi_n) / N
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
    diag_weight = sum(real(P_mat[i, i]) for i in 1:min(M_p, M_n)) # Z' == N' since Z_target == N_target
    items = Tuple{Int, Int, Float64, Float64}[]
    for a in 1:M_p, b in 1:M_n
        pab = real(P_mat[a, b])
        e_ab = abs(pab) > 1e-10 ? real(PE_mat[a, b] / P_mat[a, b]) : NaN
        push!(items, (Z_target + dZ_vals[a], N_target + dN_vals[b], pab, e_ab))
    end
    sort!(items; by = x -> -abs(x[3]))
    return (E_hfb=E_hfb0, sum_P=sum_P, sum_PE=sum_PE, diag_weight=diag_weight,
            E_pnp=real(sum(ov_grid .* E_grid) / sum(ov_grid)), items=items)
end

function run_ge64_loopback()
    data = load_snt_mscheme("/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt"; A_target=64)
    Q = build_cartesian_Q_tensors(data)
    N = length(data.morbs)
    V_hf_mat = reshape(permutedims(data.V, (1, 3, 4, 2)), N * N, N * N)
    V_pair_mat = reshape(data.V, N * N, N * N)
    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]

    omegas = [0.00, 0.20, 0.40, 0.60, 0.80, 1.00, 1.20]
    println("===========================================================================================================================")
    println("  64Ge (56Ni core, SO(88)/U(44)) Full 3x3 Quadrupole (Q_tot, gamma) & Kato Bruhat-Horizon Sweep")
    println("===========================================================================================================================")
    @printf("%5s | %10s | %7s | %8s | %7s | %7s | %7s | %6s | %11s | %11s | %9s\n",
            "ħω", "E_HFB", "<J_x>", "<n(g9)>", "||Δ||_F", "Q20(z)", "Q_tot", "γ°", "λ_min(Υ)", "σ_min(W0'W)", "||R-R0||_F")
    println("-"^123)

    R0 = zeros(Float64, 2N, 2N)
    W0 = zeros(ComplexF64, 2N, N)
    I2N = Matrix{ComplexF64}(I, 2N, 2N)
    prev_mu = (-3.0, -3.0)
    saved = Dict{Float64, Matrix{Float64}}()

    for w in omegas
        res = solve_hfb_grassmann(; max_iter=1500, tol=1e-7, break_parity=false,
                                  omega=w, init_R=nothing, mu_init=prev_mu, verbose=false)
        prev_mu = res.mu
        Rw = res.R
        saved[w] = Rw
        if w == 0.0
            R0 = Rw
            W0 = occupied_nambu_basis(R0)
        end
        rho = Rw[1:N, 1:N]
        invq = quadrupole_invariants(rho, Q)
        Ups = (ComplexF64.(R0) .+ ComplexF64.(Rw) .- I2N)^2
        lmin = max(0.0, eigmin(Hermitian(0.5 .* (Ups .+ Ups'))))
        Ww = occupied_nambu_basis(Rw)
        smin = last(svdvals(W0' * Ww))
        rdist = norm(Rw .- R0)
        @printf("%5.2f | %10.5f | %7.3f | %8.4f | %7.4f | %7.3f | %7.3f | %6.2f | %11.4e | %11.4e | %9.4f\n",
                w, res.E_hfb, res.jx_exp, res.n_g92, res.delta_norm,
                invq.q20_z, invq.Qtot, invq.gamma_deg, lmin, smin, rdist)
    end

    println("\n===========================================================================================================================")
    println("  64Ge (56Ni core) Z_16 x Z_16 PNP Sum Rules & (Z', N') Spectral Weights")
    println("===========================================================================================================================")
    for w in (0.00, 0.20)
        sr = fast_pnp_sum_rules(saved[w], data.spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                                Z_target=4, N_target=4, M_p=16, M_n=16)
        @printf("\n--- 64Ge at ħω = %.2f MeV ---\n", w)
        @printf("  E_HFB = %.5f MeV | E_PNP = %.5f MeV | Z'=N' diag weight = %.6f\n",
                sr.E_hfb, sr.E_pnp, sr.diag_weight)
        @printf("  Sum Rules: sum P = %.10f | sum P*E = %.6f (diff vs E_HFB = %.2e)\n",
                sr.sum_P, sr.sum_PE, abs(sr.sum_PE - sr.E_hfb))
        for (zp, np_, pab, eab) in sr.items[1:min(7, length(sr.items))]
            abs(pab) < 1e-6 && continue
            @printf("    (Z'=%2d, N'=%2d): P = %10.6f, E(Z',N') = %10.5f MeV\n", zp, np_, pab, eab)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_ge64_loopback()
end
