#!/usr/bin/env julia
# Supporting SO(88)/U(44) Preconditioned Grassmannian HFB + Full-HO r^2 Y_{2mu} + Z_16 x Z_16 Onishi PNP
# calculations for the co-populated 72Kr* evaporation exit channels in the
# 32S (136 MeV) + 40Ca AGATA+EUCLIDES+SAURON+Plunger experiment:
#   - 66Ge (alpha 2p, Z=4, N=6, T_z=+1)
#   - 68Ge (4p,       Z=4, N=8, T_z=+2)
#   - 70Se (2p,       Z=6, N=8, T_z=+1)

using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "full_quadrupole_tensor.jl"))
include(joinpath(@__DIR__, "peirce_projectors.jl"))
include(joinpath(@__DIR__, "nz_shape_coexistence_sweep.jl"))

function main()
    snt_path = joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt")
    out_dir = "/home/goutev/ge64-model/runs/72Kr_exit_channels"
    mkpath(out_dir)

    targets = [
        ("66Ge", "a2p", 4, 6, 66),
        ("68Ge", "4p",  4, 8, 68),
        ("70Se", "2p",  6, 8, 70),
    ]

    println("==================================================================================================================================")
    println("  72Kr* Exit-Channel Preconditioned SO(88)/U(44) HFB + Full-HO Quadrupole + Z_16xZ_16 Onishi PNP (56Ni core)")
    println("==================================================================================================================================")
    @printf("%-6s %-4s %-8s %3s | %10s %10s %6s | %8s %6s | %8s %6s | %7s | %17s | %8s | %8s\n",
            "Nucl", "Chan", "Seed", "Tz", "E_HFB", "E_PNP", "P_norm",
            "Q_full", "γ_full", "Q_int", "γ_int", "<n(g9)>",
            "||Δ||(pp/nn/pn)", "||[H,R]||", "||R²-R||")
    println("-"^136)

    saved = Dict{String, Any}()
    for (nuc, chan, Zv, Nv, A_t) in targets
        ham = NZShapeCoexistence.prepare_hamiltonian(snt_path, A_t)
        data = ham.data
        N = ham.N
        V_hf_mat   = reshape(permutedims(data.V, (1, 3, 4, 2)), N * N, N * N)
        V_pair_mat = reshape(data.V, N * N, N * N)
        idx_p = [m.idx for m in data.morbs if m.tz < 0]
        idx_n = [m.idx for m in data.morbs if m.tz > 0]
        g9p_idx = data.orb_to_morbs[4]
        g9n_idx = data.orb_to_morbs[8]
        Q_full  = build_full_quadrupole_tensors(data; intra_only=false)
        Q_intra = build_full_quadrupole_tensors(data; intra_only=true)

        seed_rows = Any[]
        for seed in (:default, :oblate, :prolate)
            res = NZShapeCoexistence.solve_hfb_precond(
                snt_path;
                A_target=A_t,
                Np_target=Float64(Zv),
                Nn_target=Float64(Nv),
                max_iter=3500,
                tol=1e-7,
                omega=0.0,
                break_parity=false,
                seed_mode=seed,
                use_precond=true,
                precomp=ham,
                verbose=false
            )
            @assert abs(res.Np - Zv) < 1e-5 "Proton number mismatch for $nuc ($seed): $(res.Np) vs $Zv"
            @assert abs(res.Nn - Nv) < 1e-5 "Neutron number mismatch for $nuc ($seed): $(res.Nn) vs $Nv"
            @assert res.gnorm < 1e-5 "Gradient norm too large for $nuc ($seed): $(res.gnorm)"

            d_pp = norm(res.Delta[idx_p, idx_p])
            d_nn = norm(res.Delta[idx_n, idx_n])
            d_pn = norm(res.Delta[idx_p, idx_n])
            n_g9p = tr(res.rho[g9p_idx, g9p_idx])
            n_g9n = tr(res.rho[g9n_idx, g9n_idx])
            n_g9  = n_g9p + n_g9n

            qf = quadrupole_tensor_invariants(res.rho, Q_full)
            qi = quadrupole_tensor_invariants(res.rho, Q_intra)
            pnp = peirce_pnp_energy(res.R, data.spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                                    Z_target=Zv, N_target=Nv, M_p=16, M_n=16)

            push!(seed_rows, Dict(
                :nucleus => nuc, :channel => chan, :seed => string(seed),
                :Z_val => Zv, :N_val => Nv, :A => A_t,
                :R => res.R, :rho => res.rho, :kappa => res.kappa,
                :E_hfb => res.E_hfb, :E_pnp => pnp.E_pnp, :norm_pnp => pnp.norm_pnp,
                :Q_full => qf.Qtot, :gamma_full => qf.gamma_deg,
                :Q_intra => qi.Qtot, :gamma_intra => qi.gamma_deg,
                :n_g92 => n_g9, :n_g92_p => n_g9p, :n_g92_n => n_g9n,
                :delta_tot => norm(res.Delta), :delta_pp => d_pp, :delta_nn => d_nn, :delta_pn => d_pn,
                :gnorm => res.gnorm, :idem_err => res.idem_err
            ))
        end

        sort!(seed_rows, by = x -> x[:E_hfb])
        best = seed_rows[1]
        to_print = [best]
        for row in seed_rows[2:end]
            if abs(row[:Q_full] - best[:Q_full]) > 1.5 || abs(row[:gamma_full] - best[:gamma_full]) > 5.0 ||
               abs(row[:E_hfb] - best[:E_hfb]) > 0.05
                # Deduplicate against already queued rows
                if all(r -> abs(r[:Q_full] - row[:Q_full]) > 0.5 || abs(r[:gamma_full] - row[:gamma_full]) > 2.0 ||
                            abs(r[:E_hfb] - row[:E_hfb]) > 0.02, to_print)
                    push!(to_print, row)
                end
            end
        end

        tz_str = @sprintf("+%g", 0.5 * (Nv - Zv))
        for (idx, row) in enumerate(to_print)
            tag_seed = idx == 1 ? "$(row[:seed])*" : row[:seed]
            delta_str = @sprintf("%.2f/%.2f/%.2f", row[:delta_pp], row[:delta_nn], row[:delta_pn])
            @printf("%-6s %-4s %-8s %3s | %10.5f %10.5f %6.4f | %8.4f %6.2f | %8.4f %6.2f | %7.4f | %17s | %8.2e | %8.2e\n",
                    row[:nucleus], row[:channel], tag_seed, tz_str, row[:E_hfb], row[:E_pnp], row[:norm_pnp],
                    row[:Q_full], row[:gamma_full], row[:Q_intra], row[:gamma_intra], row[:n_g92],
                    delta_str, row[:gnorm], row[:idem_err])
        end
        saved[nuc] = Dict(:best => best, :all_seeds => seed_rows)
    end

    out_path = joinpath(out_dir, "kr72_exit_hfb.jls")
    serialize(out_path, saved)
    println("\nSaved converged 72Kr* exit-channel states (* = lowest E_HFB minimum) to ", out_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
