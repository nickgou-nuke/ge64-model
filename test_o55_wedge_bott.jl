#!/usr/bin/env julia
"""
Active O(5,5) / Pin(5,5) Peirce Wedge Factorization & Bott Untwisting Verification
==================================================================================
Tests the exact theorems formalized in `CliffordWedgeBottPeriodicity.lean`:
  1. Bott untwisting isomorphism Cl(5,5) otimes_hat Cl(2,2) -> Cl(5,5) otimes Cl(2,2)
     on the 128-dim (N = 5 + 2) Fock space: omega * b commutes with every active
     generator while preserving b^2 and {b1, b2} = 0.
  2. Carving an exact 32-dim (16_+ + 16_-) O(5,5)/Pin(5,5) active wedge from the
     5 highest-entropy modes of 64Ge / 56Ni (from `ge64_fiedler_0p.jls`), folding
     the 39-orbital bath density into h_act^{eff}, and solving exact Fock-space ED.
"""

using Dates
using ITensors
using ITensorMPS
using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "ge64_dmrg_fiedler.jl"))

function build_jw_modes(Nmodes::Int)
    Z2 = [1.0 0.0; 0.0 -1.0]
    I2 = [1.0 0.0; 0.0 1.0]
    c_op = [0.0 1.0; 0.0 0.0]
    cd_op = [0.0 0.0; 1.0 0.0]
    cs = Matrix{Float64}[]
    cds = Matrix{Float64}[]
    for k in 1:Nmodes
        push!(cs, reduce(kron, [i < k ? Z2 : (i == k ? c_op : I2) for i in 1:Nmodes]))
        push!(cds, reduce(kron, [i < k ? Z2 : (i == k ? cd_op : I2) for i in 1:Nmodes]))
    end
    return cs, cds
end

function main()
    out_path = "/home/goutev/ge64-model/runs/o55_wedge_bott_test.txt"
    mkpath(dirname(out_path))
    buf = IOBuffer()
    function both(s::AbstractString)
        print(stdout, s)
        print(buf, s)
    end

    both(@sprintf("=== Active O(5,5) Peirce Wedge & Bott Untwisting Test (%s) ===\n\n",
                  Dates.format(now(), "yyyy-mm-dd HH:MM:SS")))

    # Part 1: Cl(5,5) otimes_hat Cl(2,2) Bott untwisting on 2^7 = 128-dim Fock space
    Nact = 5
    Nbath = 2
    Ntot = Nact + Nbath
    D7 = 2^Ntot
    I_7 = Matrix{Float64}(I, D7, D7)
    cs7, cds7 = build_jw_modes(Ntot)
    xs7 = [cs7[i] + cds7[i] for i in 1:Ntot]
    ys7 = [cs7[i] - cds7[i] for i in 1:Ntot]

    Gamma_act = reduce(*, [xs7[i] * ys7[i] for i in 1:Nact])
    @assert norm(Gamma_act^2 - I_7) < 1e-13

    # Untwist bath generators (6..7) using active volume parity omega = Gamma_act
    bx_untw = [Gamma_act * xs7[j] for j in (Nact+1):Ntot]
    by_untw = [Gamma_act * ys7[j] for j in (Nact+1):Ntot]

    comm_err = 0.0
    for i in 1:Nact, a in (xs7[i], ys7[i]), b in vcat(bx_untw, by_untw)
        comm_err = max(comm_err, norm(a * b - b * a))
    end
    sig_err = max(
        maximum(norm(b * b - I_7) for b in bx_untw),
        maximum(norm(b * b + I_7) for b in by_untw),
        norm(bx_untw[1] * bx_untw[2] + bx_untw[2] * bx_untw[1]),
        norm(by_untw[1] * by_untw[2] + by_untw[2] * by_untw[1]),
        norm(bx_untw[1] * by_untw[1] + by_untw[1] * bx_untw[1]),
    )
    @assert comm_err < 1e-13 && sig_err < 1e-13

    both("1. Bott Untwisting Cl(5,5) otimes_hat Cl(2,2) -> Cl(5,5) otimes Cl(2,2) (dim=128):\n")
    both(@sprintf("   max ||[a_act, omega * b_bath]||_F = %.3e\n", comm_err))
    both(@sprintf("   max signature/anticomm error      = %.3e\n\n", sig_err))

    # Part 2: Carve top-5 Fermi-surface/entangled modes of 64Ge / 56Ni into 32-dim Fock ED
    data = load_snt_mscheme("/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt"; A_target=64)
    N = length(data.morbs)
    E_f, psi_f, perm_f = deserialize("/home/goutev/ge64-model/ge64_fiedler_0p.jls")
    n_occ_perm = real.(expect(psi_f, "N"))
    gamma_perm = real.(correlation_matrix(psi_f, "Cdag", "C"))
    gamma = zeros(Float64, N, N)
    gamma[perm_f, perm_f] .= gamma_perm
    gamma .= 0.5 .* (gamma .+ transpose(gamma))
    n_occ = diag(gamma)
    s1 = [_bin_ent(clamp(n_occ[i], 0.0, 1.0)) + _bin_ent(clamp(1.0 - n_occ[i], 0.0, 1.0)) for i in 1:N]

    act_idx = sortperm(s1; rev=true)[1:5]
    bath_idx = setdiff(1:N, act_idx)
    P_act = zeros(Float64, N, N)
    for i in act_idx
        P_act[i, i] = 1.0
    end
    Q_bath = Matrix{Float64}(I, N, N) .- P_act
    @assert norm(P_act * Q_bath) < 1e-14 && norm(P_act^2 - P_act) < 1e-14 && norm(Q_bath^2 - Q_bath) < 1e-14

    orb_short = ["p1p3/2", "p0f5/2", "p1p1/2", "p0g9/2", "n1p3/2", "n0f5/2", "n1p1/2", "n0g9/2"]
    both("2. 64Ge / 56Ni Top-5 Active O(5,5) Wedge Modes (from 4-QN Fiedler DMRG):\n")
    for (r, idx) in enumerate(act_idx)
        m = data.morbs[idx]
        both(@sprintf("   act %d: orig %2d (%-6s m2=%+d) | n_occ=%.4f | s1=%.4f\n",
                      r, idx, orb_short[m.orbit], m.m2, n_occ[idx], s1[idx]))
    end

    # Fold bath 1-RDM gamma_bath into effective 1-body active Hamiltonian
    # h_eff[a,b] = spe[a]*delta_ab + sum_{r,s in bath} V_hf[a,b,r,s] * gamma[r,s]
    # Note data.V[p,q,r,s] matches Cdag_p Cdag_q C_s C_r -> HF contraction <p|V|r> = sum_{q,s} V[p,q,r,s] * gamma[q,s]
    h_eff = zeros(Float64, 5, 5)
    for ia in 1:5, ib in 1:5
        a = act_idx[ia]; b = act_idx[ib]
        val = (a == b ? data.spe[a] : 0.0)
        for r in bath_idx, s in bath_idx
            val += data.V[a, r, b, s] * gamma[r, s]
        end
        h_eff[ia, ib] = val
    end
    h_eff = 0.5 .* (h_eff .+ transpose(h_eff))
    V_act = data.V[act_idx, act_idx, act_idx, act_idx]

    # Exact 32-dim Fock-space Hamiltonian on Lambda*(R^5) = 16_+ + 16_-
    cs5, cds5 = build_jw_modes(5)
    Gamma5 = reduce(*, [(cs5[i] + cds5[i]) * (cs5[i] - cds5[i]) for i in 1:5])
    H_w = zeros(Float64, 32, 32)
    N_op = zeros(Float64, 32, 32)
    for a in 1:5
        N_op .+= cds5[a] * cs5[a]
        for b in 1:5
            if abs(h_eff[a, b]) > 1e-13
                H_w .+= h_eff[a, b] .* (cds5[a] * cs5[b])
            end
        end
    end
    for p in 1:5, q in (p+1):5, r in 1:5, s in (r+1):5
        val = V_act[p, q, r, s]
        if abs(val) > 1e-13
            H_w .+= val .* (cds5[p] * cds5[q] * cs5[s] * cs5[r])
        end
    end
    H_w = 0.5 .* (H_w .+ transpose(H_w))

    par_comm_err = norm(H_w * Gamma5 - Gamma5 * H_w)
    @assert par_comm_err < 1e-13

    # Diagonalize 16_+ and 16_- Weyl sectors independently + compare active-MF product energy
    F_gam = eigen(Symmetric(Gamma5))
    U_plus = F_gam.vectors[:, F_gam.values .> 0.5]
    U_minus = F_gam.vectors[:, F_gam.values .< -0.5]
    @assert size(U_plus, 2) == 16 && size(U_minus, 2) == 16

    E_plus = eigvals(Symmetric(transpose(U_plus) * H_w * U_plus))
    E_minus = eigvals(Symmetric(transpose(U_minus) * H_w * U_minus))
    # Mean-field expectation in active sector using gamma_act:
    E_act_mf = tr(h_eff * gamma[act_idx, act_idx]) +
               0.5 * sum(V_act[p, q, r, s] * (gamma[act_idx[p], act_idx[r]] * gamma[act_idx[q], act_idx[s]] -
                                              gamma[act_idx[p], act_idx[s]] * gamma[act_idx[q], act_idx[r]])
                         for p in 1:5, q in 1:5, r in 1:5, s in 1:5)
    both(@sprintf("   32-dim Fock parity block [H_w, Gamma5] = %.3e\n", par_comm_err))
    both(@sprintf("   16_+ (even) g.s. = %.5f MeV | 16_- (odd) g.s. = %.5f MeV | active-MF = %.5f MeV\n",
                  E_plus[1], E_minus[1], real(E_act_mf)))

    both("\nALL O(5,5) WEDGE & BOTT PERIODICITY SELF-TESTS PASSED.\n")
    write(out_path, String(take!(buf)))
    println("Saved report to ", out_path)
end

main()
