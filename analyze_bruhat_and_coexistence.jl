#!/usr/bin/env julia
"""
Read-only analyzer for converged .jls HFB states under /home/goutev/ge64-model/runs/{68Se,72Kr,80Br}:
1. Summarizes static shape-coexistence minima (oblate vs prolate vs 0g9/2-seeded, 56Ni vs 40Ca cores).
2. Computes Kato's exact fermionic two-projection Bruhat-horizon overlap diagnostic along cranking sweeps:
     Upsilon(omega) = (R_0 + R(omega) - I)^2 = I - (R_0 - R(omega))^2,
   together with singular value overlap sigma_min(W_0' * W(omega)) of the occupied Nambu eigenspaces.
"""

using LinearAlgebra
using Printf
using Serialization

function occupied_nambu_basis(R::AbstractMatrix{<:Number})
    n2 = size(R, 1)
    n = n2 ÷ 2
    Rh = Hermitian(0.5 .* (Matrix{ComplexF64}(R) .+ Matrix{ComplexF64}(R)'))
    F = eigen(Rh)
    idx = sortperm(real.(F.values); rev=true)[1:n]
    return F.vectors[:, idx]
end

function safe_load_jls_dicts(dir::String)
    recs = Dict{Symbol, Any}[]
    !isdir(dir) && return recs
    for fn in sort(readdir(dir))
        endswith(fn, ".jls") || continue
        path = joinpath(dir, fn)
        try
            obj = deserialize(path)
            if obj isa AbstractDict && haskey(obj, :R) && haskey(obj, :E_hfb)
                d = Dict{Symbol, Any}(Symbol(k) => v for (k, v) in obj)
                d[:_file] = fn
                push!(recs, d)
            end
        catch
            # Gracefully skip in-progress or non-dict files
        end
    end
    return recs
end

function branch_base(fn::String)
    return replace(fn, r"_w[0-9]+\.[0-9]+\.jls$" => "")
end

function analyze_runs(runs_root::String="/home/goutev/ge64-model/runs")
    for nuc in ("68Se", "72Kr", "80Br")
        dir = joinpath(runs_root, nuc)
        recs = safe_load_jls_dicts(dir)
        println("\n=========================================================================================================")
        println("  NUCLEUS: $nuc ($dir — $(length(recs)) loaded .jls records)")
        println("=========================================================================================================")
        isempty(recs) && continue

        # Group by (core)
        cores = sort(unique(String(get(r, :core, "?")) for r in recs))
        for core in cores
            crecs = [r for r in recs if String(get(r, :core, "?")) == core]
            sort!(crecs; by = r -> (Float64(get(r, :omega, 0.0)), String(get(r, :tag, r[:_file]))))
            println("\n--- Core: $core ($(length(crecs)) records) ---")
            @printf("%-34s | %5s | %11s | %11s | %7s | %7s | %8s | %7s\n",
                    "Tag", "ħω", "E_HFB(MeV)", "E_PNP(MeV)", "<Q20>", "<ng9/2>", "||Δ||_F", "h_p+h_n")
            println("-"^105)
            for r in crecs
                tag = String(get(r, :tag, r[:_file]))
                w = Float64(get(r, :omega, 0.0))
                ehfb = Float64(r[:E_hfb])
                epnp = Float64(get(r, :E_pnp, NaN))
                q20 = Float64(get(r, :q20_diag, NaN))
                ng9 = Float64(get(r, :n_g92, NaN))
                dnorm = haskey(r, :Delta) ? norm(r[:Delta]) : NaN
                hp = Float64(get(r, :h_p, NaN))
                hn = Float64(get(r, :h_n, NaN))
                htot = (isnan(hp) || isnan(hn)) ? NaN : (hp + hn)
                @printf("%-34s | %5.2f | %11.5f | %11.5f | %7.3f | %7.4f | %8.4f | %7.4f\n",
                        tag, w, ehfb, epnp, q20, ng9, dnorm, htot)
            end

            # Static omega == 0 shape coexistence summary
            stat = [r for r in crecs if abs(Float64(get(r, :omega, 0.0))) < 1e-9]
            if !isempty(stat)
                obl = [r for r in stat if occursin("oblate", lowercase(String(r[:_file])))]
                pro = [r for r in stat if occursin("prolate", lowercase(String(r[:_file])))]
                g9s = [r for r in stat if occursin("g92_seeded", lowercase(String(r[:_file])))]
                best_all = stat[argmin([Float64(r[:E_hfb]) for r in stat])]
                println("\n  [Static ω=0 Summary for $nuc ($core)]:")
                @printf("    Lowest overall: %-36s E_HFB = %10.5f MeV, E_PNP = %10.5f MeV, Q20 = %7.3f, <n(g9/2)> = %.4f\n",
                        String(best_all[:_file]), best_all[:E_hfb], Float64(get(best_all, :E_pnp, NaN)),
                        Float64(get(best_all, :q20_diag, NaN)), Float64(get(best_all, :n_g92, NaN)))
                if !isempty(obl) && !isempty(pro)
                    bo = obl[argmin([Float64(r[:E_hfb]) for r in obl])]
                    bp = pro[argmin([Float64(r[:E_hfb]) for r in pro])]
                    de_hfb = Float64(bp[:E_hfb]) - Float64(bo[:E_hfb])
                    de_pnp = Float64(get(bp, :E_pnp, NaN)) - Float64(get(bo, :E_pnp, NaN))
                    @printf("    Lowest oblate-seed : %-32s E_HFB = %10.5f, E_PNP = %10.5f, Q20 = %7.3f, <n(g9/2)> = %.4f\n",
                            String(bo[:_file]), bo[:E_hfb], Float64(get(bo, :E_pnp, NaN)), Float64(get(bo, :q20_diag, NaN)), Float64(get(bo, :n_g92, NaN)))
                    @printf("    Lowest prolate-seed: %-32s E_HFB = %10.5f, E_PNP = %10.5f, Q20 = %7.3f, <n(g9/2)> = %.4f\n",
                            String(bp[:_file]), bp[:E_hfb], Float64(get(bp, :E_pnp, NaN)), Float64(get(bp, :q20_diag, NaN)), Float64(get(bp, :n_g92, NaN)))
                    @printf("    Splitting ΔE(prolate - oblate): ΔE_HFB = %+.5f MeV | ΔE_PNP = %+.5f MeV\n", de_hfb, de_pnp)
                end
                if !isempty(g9s)
                    bg = g9s[argmin([Float64(r[:E_hfb]) for r in g9s])]
                    @printf("    Lowest g9/2-seeded : %-32s E_HFB = %10.5f, E_PNP = %10.5f, Q20 = %7.3f, <n(g9/2)> = %.4f\n",
                            String(bg[:_file]), bg[:E_hfb], Float64(get(bg, :E_pnp, NaN)), Float64(get(bg, :q20_diag, NaN)), Float64(get(bg, :n_g92, NaN)))
                end
            end

            # Cranking sweeps & Kato Bruhat-horizon overlap Υ(ω) = (R0 + R(ω) - I)^2
            branches = Dict{String, Vector{Dict{Symbol, Any}}}()
            for r in crecs
                fn = String(r[:_file])
                if occursin(r"_w[0-9]+\.[0-9]+\.jls$", fn) && (occursin("_yrast_", fn) || occursin("_coexist_", fn))
                    b = branch_base(fn)
                    push!(get!(branches, b, Dict{Symbol, Any}[]), r)
                end
            end
            for b in sort(collect(keys(branches)))
                seq = sort(branches[b]; by = r -> Float64(r[:omega]))
                length(seq) < 2 && continue
                r0_rec = seq[1]
                abs(Float64(r0_rec[:omega])) > 1e-9 && continue
                R0 = Matrix{ComplexF64}(r0_rec[:R])
                W0 = occupied_nambu_basis(R0)
                I2N = Matrix{ComplexF64}(I, size(R0, 1), size(R0, 2))
                println("\n  [Kato Bruhat-Horizon Overlap along '$b' ($nuc / $core)]:")
                @printf("    %5s | %10s | %10s | %12s | %12s | %10s | %8s\n",
                        "ħω", "E_HFB", "<n(g9/2)>", "λ_min(Υ)", "σ_min(W0'W)", "||R-R0||_F", "|λ-σ^2|")
                for r in seq
                    Rw = Matrix{ComplexF64}(r[:R])
                    Ww = occupied_nambu_basis(Rw)
                    Ups = (R0 .+ Rw .- I2N)^2
                    lmin = max(0.0, eigmin(Hermitian(0.5 .* (Ups .+ Ups'))))
                    smin = last(svdvals(W0' * Ww))
                    rdist = norm(Rw .- R0)
                    @printf("    %5.2f | %10.5f | %10.4f | %12.5e | %12.5e | %10.5f | %8.2e\n",
                            Float64(r[:omega]), Float64(r[:E_hfb]), Float64(get(r, :n_g92, NaN)),
                            lmin, smin, rdist, abs(lmin - smin^2))
                end
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    analyze_runs()
end
