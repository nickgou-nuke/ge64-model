#!/usr/bin/env julia
"""
Urgent Referee Diagnostics on existing .jls HFB states:
1. Full 3x3 Cartesian quadrupole tensor Q_{alpha, beta} -> eigenvalues, Q_tot, Bohr triaxiality gamma
   for 68Se and 72Kr (56Ni and 40Ca cores) to test whether degenerate states are distinct axial minima
   or principal-axis permutations of a single triaxial minimum.
2. Exact Z_M x Z_M Fourier PNP sum rules (sum P(Z', N') == 1, sum P(Z', N') E(Z', N') == E_HFB)
   and quadrature refinement M = 16 -> 32 on paired 72Kr states where E_PNP > E_HFB.
"""

using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "snt_mscheme.jl"))
include(joinpath(@__DIR__, "peirce_projectors.jl"))

function build_J_and_Q_tensors(data)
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

    # Subshell-projected Cartesian Q_{ab} = c_{nlj} [ 3/2 (J_a J_b + J_b J_a) - delta_{ab} J^2 ]
    Q = [zeros(ComplexF64, N, N) for _ in 1:3, _ in 1:3]
    orb_groups = Dict{Int, Vector{Int}}()
    for m in data.morbs
        push!(get!(orb_groups, m.orbit, Int[]), m.idx)
    end
    for (oid, idxs) in orb_groups
        orb = data.orbits[oid]
        j = 0.5 * orb.j2
        r2_avg = 2.0 * orb.n + orb.l + 1.5
        c_nlj = -r2_avg / (2.0 * j * (j + 1.0))
        J2_sub = j * (j + 1.0) * Matrix{ComplexF64}(I, length(idxs), length(idxs))
        for a in 1:3, b in 1:3
            Ja = J[a][idxs, idxs]
            Jb = J[b][idxs, idxs]
            blk = 1.5 * (Ja * Jb + Jb * Ja) - (a == b ? J2_sub : zeros(ComplexF64, length(idxs), length(idxs)))
            Q[a, b][idxs, idxs] .= c_nlj .* blk
        end
    end

    # Cross-check Q[3,3] diagonal against build_Q20_diag formula
    for i in 1:N
        m = data.morbs[i]; orb = data.orbits[m.orbit]
        j = 0.5 * m.j2; mz = 0.5 * m.m2; r2 = 2.0 * orb.n + orb.l + 1.5
        q_expected = -r2 * (3.0 * mz^2 - j * (j + 1.0)) / (2.0 * j * (j + 1.0))
        @assert abs(real(Q[3, 3][i, i]) - q_expected) < 1e-13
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
    evals = sort(eigvals(Symmetric(T)); rev=true) # l1 >= l2 >= l3
    Qtot = sqrt(max(0.0, (2.0 / 3.0) * sum(evals .^ 2)))
    gamma_deg = if Qtot > 1e-10
        arg = clamp(4.0 * prod(evals) / (Qtot^3), -1.0, 1.0)
        rad2deg(acos(arg) / 3.0)
    else
        0.0
    end
    q20_z = T[3, 3]
    q22_xy = (T[1, 1] - T[2, 2]) / sqrt(2.0) # <x^2 - y^2> up to standard Bohr convention: Q22 = sqrt(2/3) * (l_x - l_y)? Keep both T_xx, T_yy, T_zz!
    return (T=T, evals=evals, Qtot=Qtot, gamma_deg=gamma_deg, q20_z=q20_z,
            q_asym=(T[1, 1] - T[2, 2]) / 2.0)
end

function check_diagnostic_1()
    println("======================================================================================================")
    println("  DIAGNOSTIC 1: Full 3x3 Quadrupole Tensor (Qtot, gamma) for 68Se and 72Kr Static (ω=0) Minima")
    println("======================================================================================================")
    snt56 = "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt"
    snt40 = "/home/goutev/ge64-model/Ge64_Ca40core_chiEFT.snt"
    d56_se = load_snt_mscheme(snt56; A_target=68)
    Q56_se = build_J_and_Q_tensors(d56_se)
    d56_kr = load_snt_mscheme(snt56; A_target=72)
    Q56_kr = build_J_and_Q_tensors(d56_kr)
    d40_se = load_snt_mscheme(snt40; A_target=68)
    Q40_se = build_J_and_Q_tensors(d40_se)
    d40_kr = load_snt_mscheme(snt40; A_target=72)
    Q40_kr = build_J_and_Q_tensors(d40_kr)

    files = [
        ("68Se / 56Ni", "/home/goutev/ge64-model/runs/68Se/68Se_56Ni_oblate_pcons_w0.00.jls",     Q56_se),
        ("68Se / 56Ni", "/home/goutev/ge64-model/runs/68Se/68Se_56Ni_prolate_pcons_w0.00.jls",    Q56_se),
        ("68Se / 56Ni", "/home/goutev/ge64-model/runs/68Se/68Se_56Ni_default_pcons_w0.00.jls",    Q56_se),
        ("68Se / 56Ni", "/home/goutev/ge64-model/runs/68Se/68Se_56Ni_g92_seeded_pcons_w0.00.jls", Q56_se),
        ("68Se / 40Ca", "/home/goutev/ge64-model/runs/68Se/68Se_40Ca_oblate_pcons_w0.00.jls",     Q40_se),
        ("68Se / 40Ca", "/home/goutev/ge64-model/runs/68Se/68Se_40Ca_prolate_pcons_w0.00.jls",    Q40_se),
        ("72Kr / 56Ni", "/home/goutev/ge64-model/runs/72Kr/72Kr_56Ni_oblate_pcons_w0.00.jls",     Q56_kr),
        ("72Kr / 56Ni", "/home/goutev/ge64-model/runs/72Kr/72Kr_56Ni_prolate_pcons_w0.00.jls",    Q56_kr),
        ("72Kr / 56Ni", "/home/goutev/ge64-model/runs/72Kr/72Kr_56Ni_default_pbreak_w0.00.jls",   Q56_kr),
        ("72Kr / 40Ca", "/home/goutev/ge64-model/runs/72Kr/72Kr_40Ca_default_pbreak_w0.00.jls",   Q40_kr),
    ]
    @printf("%-11s | %-34s | %10s | %7s | %8s | %7s | %6s | %s\n",
            "Target", "File", "E_HFB", "Q20(z)", "Qtot", "gamma°", "|T_xy|", "Eigenvalues (λ1, λ2, λ3)")
    println("-"^118)
    for (lbl, path, Q) in files
        d = deserialize(path)
        inv = quadrupole_invariants(d[:rho], Q)
        offdiag = sqrt(inv.T[1, 2]^2 + inv.T[1, 3]^2 + inv.T[2, 3]^2)
        @printf("%-11s | %-34s | %10.5f | %7.3f | %8.4f | %7.2f | %6.3f | (%.3f, %.3f, %.3f)\n",
                lbl, basename(path), d[:E_hfb], inv.q20_z, inv.Qtot, inv.gamma_deg, offdiag,
                inv.evals[1], inv.evals[2], inv.evals[3])
    end
end

function eval_pnp_distribution(R::AbstractMatrix{<:Number}, spe::Vector{Float64},
                               V_hf_mat::Matrix{Float64}, V_pair_mat::Matrix{Float64},
                               idx_p::Vector{Int}, idx_n::Vector{Int};
                               Z_target::Int, N_target::Int, M_p::Int, M_n::Int)
    N = length(spe)
    V_blk, U_blk = extract_bogoliubov_UV(R)
    V_hf_c   = ComplexF64.(V_hf_mat)
    V_pair_c = ComplexF64.(V_pair_mat)
    spe_c    = ComplexF64.(spe)

    rho0   = V_blk * V_blk'
    kappa0 = V_blk * U_blk'
    Gamma0 = reshape(V_hf_c * vec(transpose(rho0)), N, N)
    Delta0 = 0.5 .* reshape(V_pair_c * vec(kappa0), N, N)
    E_hfb0 = real(sum(spe_c[i] * rho0[i, i] for i in 1:N) +
                  0.5 * sum(conj.(rho0) .* Gamma0) +
                  0.5 * sum(conj.(kappa0) .* Delta0))

    Np_orb = length(idx_p)
    Nn_orb = length(idx_n)
    V_dag = Matrix(V_blk')
    U_dag = Matrix(U_blk')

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
        M_flat = exp(-1im * alpha) .* M_tilde
        s_ov = sqrt(det(M_flat))
        # Undo target shift so ov_raw(phi_p, phi_n) = <Phi | e^{i phi_p N_p} e^{i phi_n N_n} | Phi>
        # Wait: s_ov tracks exp(-i (Z_target phi_p + N_target phi_n)) * <Phi | e^{i phi_p N_p} e^{i phi_n N_n} | Phi>!
        ov_grid[ip, in_idx] = s_ov

        Minv = inv(M_tilde)
        rho_phi   = (ZD * V_blk) * (Minv * V_dag)
        kappa_RL  = (ZD * V_blk) * (Minv * U_dag)
        kappab_RL = -(conj(ZD) * U_blk) * (Minv * V_dag)
        Gamma_phi = reshape(V_hf_c * vec(transpose(rho_phi)), N, N)
        Delta_phi = 0.5 .* reshape(V_pair_c * vec(kappa_RL), N, N)
        E_1b = sum(spe_c[i] * rho_phi[i, i] for i in 1:N)
        E_2b_hf = 0.5 * sum(transpose(rho_phi) .* Gamma_phi)
        E_2b_pair = 0.5 * sum(kappab_RL .* Delta_phi)
        E_grid[ip, in_idx] = E_1b + E_2b_hf + E_2b_pair
    end

    # Continuous unwrap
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

    # Inspect shifted Fourier spectrum over dZ in -(M_p÷2):(M_p÷2 - 1), dN in -(M_n÷2):(M_n÷2 - 1)
    # where Z' = Z_target + dZ, N' = N_target + dN
    dist = Tuple{Int, Int, Float64, Float64}[]
    sum_P = 0.0
    sum_PE = 0.0
    for dZ in (-div(M_p, 2)):(div(M_p, 2) - 1), dN in (-div(M_n, 2)):(div(M_n, 2) - 1)
        Zp = Z_target + dZ
        Np = N_target + dN
        p_acc = 0.0 + 0.0im
        e_acc = 0.0 + 0.0im
        for ip in 1:M_p, in_idx in 1:M_n
            phi_p = (2.0 * pi * (ip - 1)) / M_p
            phi_n = (2.0 * pi * (in_idx - 1)) / M_n
            phase = exp(-1im * (dZ * phi_p + dN * phi_n))
            w = phase * ov_grid[ip, in_idx]
            p_acc += w
            e_acc += w * E_grid[ip, in_idx]
        end
        Pz = real(p_acc) / (M_p * M_n)
        Ez = abs(Pz) > 1e-10 ? real(e_acc / p_acc) : NaN
        sum_P += Pz
        if !isnan(Ez)
            sum_PE += Pz * Ez
        end
        push!(dist, (Zp, Np, Pz, Ez))
    end
    return (E_hfb=E_hfb0, sum_P=sum_P, sum_PE=sum_PE, dist=dist)
end

function check_diagnostic_2()
    println("\n======================================================================================================")
    println("  DIAGNOSTIC 2: 72Kr Paired PNP Sum Rules & Quadrature Convergence (M=16 vs M=32)")
    println("======================================================================================================")
    cases = [
        ("72Kr / 56Ni prolate_pcons", "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt",
         "/home/goutev/ge64-model/runs/72Kr/72Kr_56Ni_prolate_pcons_w0.00.jls", 8, 8),
        ("72Kr / 40Ca default_pbreak", "/home/goutev/ge64-model/Ge64_Ca40core_chiEFT.snt",
         "/home/goutev/ge64-model/runs/72Kr/72Kr_40Ca_default_pbreak_w0.00.jls", 16, 16),
    ]
    for (label, snt, jls, Zt, Nt) in cases
        data = load_snt_mscheme(snt; A_target=72)
        N = length(data.morbs)
        V_hf_mat   = reshape(permutedims(data.V, (1, 3, 4, 2)), N * N, N * N)
        V_pair_mat = reshape(data.V, N * N, N * N)
        idx_p = [m.idx for m in data.morbs if m.tz < 0]
        idx_n = [m.idx for m in data.morbs if m.tz > 0]
        d = deserialize(jls)
        R = d[:R]
        println("\n--- $label ($jls) ---")
        for M in (16, 32)
            pnp = peirce_pnp_energy(R, data.spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                                    Z_target=Zt, N_target=Nt, M_p=M, M_n=M)
            ev = eval_pnp_distribution(R, data.spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                                       Z_target=Zt, N_target=Nt, M_p=M, M_n=M)
            @printf("  M=%2d: E_HFB=%.5f  E_PNP=%.5f  norm=%.5f  Np_proj=%.4f  Nn_proj=%.4f  VarNp=%.4f  VarNn=%.4f\n",
                    M, pnp.E_hfb, pnp.E_pnp, pnp.norm_pnp, pnp.Np_proj, pnp.Nn_proj, pnp.var_Np, pnp.var_Nn)
            @printf("        Sum Rules: sum P(Z',N') = %.10f  |  sum P*E = %.6f (vs E_HFB = %.6f, diff = %.2e)\n",
                    ev.sum_P, ev.sum_PE, ev.E_hfb, abs(ev.sum_PE - ev.E_hfb))
            if M == 16
                top = sort(ev.dist; by = x -> -abs(x[3]))[1:min(9, length(ev.dist))]
                println("        Top (Z', N') weights & projected energies:")
                for (zp, np_, pz, ez) in top
                    @printf("          (Z'=%2d, N'=%2d): P = %10.6f, E(Z',N') = %11.5f MeV\n", zp, np_, pz, ez)
                end
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    check_diagnostic_1()
    check_diagnostic_2()
end
