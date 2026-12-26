#!/usr/bin/env julia
"""
All 13 AI Studio Causal-Poset Mathematical Archetypes (A01..A13) + 23 Morphisms
Cross-Verified with NVIDIA GB10 Ozaki-II INT8 Tensor-Core CRT Bridge
===============================================================================

Bridges the standalone native Julia CausalPoset implementation
(`/home/goutev/teamwork_projects/ai_studio_causal_poset/julia/src/CausalPoset.jl`)
with the GB10 `Ozaki2CRT` engine (`ozaki2_julia_bridge.jl`) at `D = 512`:
  1. Verifies the 13-node / 18-cover / 23-morphism causal poset `(P, <=)` and
     all 13 archetype verification demos (`A01..A13`).
  2. Executes GPU Ozaki-II CRT (`num_moduli=15`) checks at `D=512` for:
     - A04 Para-Kahler / Krein doubled-real embedding homomorphism `phi(Z1*Z2) = phi(Z1)*phi(Z2)`,
     - A09 Cayley-Brockett metriplectic retraction `U * R * U'` (`R^2=R`, `[R, J]=0`),
     - A10 coupled Ozaki-CRT singular generalized inverse `X = A^+` (`||AXA-A||`, `||XAX-X||`).
"""

using CUDA
using LinearAlgebra
using Printf
using Random

CUDA.allowscalar(false)

include("/home/goutev/teamwork_projects/ai_studio_causal_poset/julia/src/CausalPoset.jl")
using .CausalPoset

if !isdefined(Main, :Ozaki2DrazinPinv)
    include(joinpath(@__DIR__, "ozaki2_drazin_pinv.jl"))
end
using .Ozaki2DrazinPinv
using .Ozaki2DrazinPinv.Ozaki2CRT

const AISTUDIO_REPORT_PATH = joinpath(@__DIR__, "runs", "ai_studio_13_archetypes_gb10_report.txt")

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("==================================================================================")
    logline("AI Studio 13-Archetype Causal Poset (A01..A13) + GB10 Ozaki-II CRT Audit")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    # Warm up Ozaki-II CRT engine
    W0 = CUDA.randn(Float64, 512, 512); C0 = similar(W0)
    Ozaki2CRT.crt_dgemm!(C0, W0, W0; num_moduli=15); CUDA.synchronize()

    res = CausalPoset.run_all_demos()
    p = res.poset
    @assert res.ok && p.ok
    logline(@sprintf("\n1. Causal Poset Audit: nodes=%d, covers=%d, morphisms=%d, refl=%s, antisym=%s, trans=%s, rank_strict=%s, hasse_irred=%s",
                     p.n_nodes, p.n_covers, p.n_morphisms,
                     string(p.reflexive), string(p.antisymmetric), string(p.transitive),
                     string(p.rank_strict), string(p.hasse_irreducible)))
    logline(@sprintf("   minimal=%s | maximal=%s", string(p.minimal_elements), string(p.maximal_elements)))

    logline("\n2. All 13 Archetype Suites (A01..A13):")
    for a in CausalPoset.ALL_ARCHETYPES
        sym = Symbol(string(CausalPoset.archetype_code(a)))
        v = getproperty(res.archetypes, sym)
        @assert v.ok "Archetype $(sym) failed!"
        rk = CausalPoset.archetype_rank(a)
        nm = CausalPoset.archetype_name(a)
        logline(@sprintf("   %-3s (rank %d) | %-38s | ok=%s", string(sym), rk, nm, string(v.ok)))
    end

    # Verify all 23 causal morphisms
    n_morph_ok = 0
    for m in CausalPoset.ALL_MORPHISMS
        CausalPoset.causal_le(m.source, m.target) || error("Morphisms reachability failure at #$(m.id)")
        n_morph_ok += 1
    end
    @assert n_morph_ok == 23
    logline(@sprintf("\n3. Causal Morphisms Check: %d/23 formal morphisms verified (18 Hasse covers + 5 composites).", n_morph_ok))

    # GB10 Ozaki-II CRT D=512 checks across A04, A09, A10
    rng = MersenneTwister(20261218)
    D = 512
    n_half = 256

    # A04: Doubled-real complex algebra embedding phi(Z1 * Z2) vs crt_dgemm(phi(Z1), phi(Z2))
    Z1 = (randn(rng, n_half, n_half) .+ 1.0im .* randn(rng, n_half, n_half)) ./ sqrt(Float64(n_half))
    Z2 = (randn(rng, n_half, n_half) .+ 1.0im .* randn(rng, n_half, n_half)) ./ sqrt(Float64(n_half))
    M1 = CausalPoset.A04_ParaKahlerKrein.doubled_real_embed(Z1)
    M2 = CausalPoset.A04_ParaKahlerKrein.doubled_real_embed(Z2)
    M12_ref = CausalPoset.A04_ParaKahlerKrein.doubled_real_embed(Z1 * Z2)
    g1 = CuMatrix{Float64}(M1); g2 = CuMatrix{Float64}(M2); g12 = CUDA.zeros(Float64, D, D)
    Ozaki2CRT.crt_dgemm!(g12, g1, g2; num_moduli=15); CUDA.synchronize()
    a04_crt_err = norm(Array(g12) - M12_ref) / norm(M12_ref)
    @assert a04_crt_err < 1e-13

    # A09: D=512 Cayley-Brockett metriplectic retraction U * R * U' on GB10 CRT
    Qp = Matrix(qr(randn(rng, n_half, n_half)).Q)
    Qm = Matrix(qr(randn(rng, n_half, n_half)).Q)
    R0 = zeros(Float64, D, D)
    R0[1:n_half, 1:n_half] .= Qp * Diagonal(vcat(ones(128), zeros(128))) * Qp'
    R0[(n_half + 1):D, (n_half + 1):D] .= Qm * Diagonal(vcat(ones(128), zeros(128))) * Qm'
    Hp = randn(rng, n_half, n_half); Hp = 0.5 .* (Hp .+ Hp') ./ sqrt(Float64(n_half))
    Hm = randn(rng, n_half, n_half); Hm = 0.5 .* (Hm .+ Hm') ./ sqrt(Float64(n_half))
    H0 = zeros(Float64, D, D)
    H0[1:n_half, 1:n_half] .= Hp; H0[(n_half + 1):D, (n_half + 1):D] .= Hm
    J0 = CausalPoset.A04_ParaKahlerKrein.doubled_real_J(n_half)
    K_gen = H0 * R0 - R0 * H0
    Id = Matrix{Float64}(I, D, D)
    U_cay = (Id .- 0.05 .* K_gen) / (Id .+ 0.05 .* K_gen)
    dU = CuMatrix{Float64}(U_cay); dUt = CuMatrix{Float64}(Matrix(U_cay')); dR = CuMatrix{Float64}(R0)
    dT = CUDA.zeros(Float64, D, D); dR1 = CUDA.zeros(Float64, D, D)
    Ozaki2CRT.crt_dgemm!(dT, dR, dUt; num_moduli=15)
    Ozaki2CRT.crt_dgemm!(dR1, dU, dT; num_moduli=15); CUDA.synchronize()
    R1_crt = Array(dR1)
    R1_cpu = U_cay * R0 * U_cay'
    a09_idem = norm(R1_crt * R1_crt - R1_crt) / norm(R1_crt)
    a09_comm = norm(R1_crt * J0 - J0 * R1_crt)
    a09_crt_rel = norm(R1_crt - R1_cpu) / norm(R1_cpu)
    @assert a09_idem < 1e-12 && a09_comm < 1e-12 && a09_crt_rel < 1e-13

    # A10: D=512 rank-384 singular Newton-Schulz Moore-Penrose via GB10 CRT
    Q_mp = Matrix(qr(randn(rng, D, 384)).Q)
    sv = exp.(range(log(1.0), log(0.1); length=384))
    A_sing = (Q_mp .* sv') * Q_mp'
    A_sing = 0.5 .* (A_sing .+ A_sing')
    gA = CuMatrix{Float64}(A_sing)
    gX, mp_info = Ozaki2DrazinPinv.ozaki_pinv(gA; tol=1e-12, maxiter=80, num_moduli=15, min_dim=256)
    X_crt = Array(gX)
    a10_axa = norm(A_sing * X_crt * A_sing - A_sing) / norm(A_sing)
    a10_xax = norm(X_crt * A_sing * X_crt - X_crt) / norm(X_crt)
    @assert mp_info.converged && a10_axa < 1e-12 && a10_xax < 1e-12

    logline(@sprintf("\n4. GB10 Ozaki-II CRT D=%d Archetype Verification:", D))
    logline(@sprintf("   A04 doubled-real mul rel_err=%.3e", a04_crt_err))
    logline(@sprintf("   A09 Cayley-Brockett ||R'^2-R'||/||R'||=%.3e | ||[R',J]||=%.3e | rel_diff=%.3e",
                     a09_idem, a09_comm, a09_crt_rel))
    logline(@sprintf("   A10 Newton-Schulz MP ||AXA-A||/||A||=%.3e | ||XAX-X||/||X||=%.3e",
                     a10_axa, a10_xax))

    logline("\nALL_13_AISTUDIO_ARCHETYPES_GB10_PASSED")
    mkpath(dirname(AISTUDIO_REPORT_PATH))
    write(AISTUDIO_REPORT_PATH, join(lines, "\n") * "\n")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
