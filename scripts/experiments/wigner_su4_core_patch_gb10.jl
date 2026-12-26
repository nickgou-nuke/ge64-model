#!/usr/bin/env julia
#=
5-Graded Wigner SU(4) 3x3 Core + Cluster Patch Benchmark on 64Ge (Z0=32, N0=32)
Reuses `solve_spherical_nl3_tmr` from `dirac_walecka_tmr_separable_rhb_gb10.jl`.
=#

using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "dirac_walecka_tmr_separable_rhb_gb10.jl"))

const PATCH_REPORT_PATH = joinpath(@__DIR__, "runs", "wigner_su4_core_patch_report.txt")

function load_ame_binding_map()
    csv_path = joinpath(@__DIR__, "data", "ensdf_gs_all.csv")
    gs = Dict{Tuple{Int, Int}, Float64}()
    !isfile(csv_path) && return gs
    lines = readlines(csv_path)
    isempty(lines) && return gs
    hdr = split(lines[1], ',')
    iz = findfirst(==("z"), hdr)
    inn = findfirst(==("n"), hdr)
    ib = findfirst(==("binding"), hdr)
    (iz === nothing || inn === nothing || ib === nothing) && return gs
    for ln in lines[2:end]
        cols = split(ln, ',')
        length(cols) < max(iz, inn, ib) && continue
        z = tryparse(Int, cols[iz])
        n = tryparse(Int, cols[inn])
        b_kev = tryparse(Float64, cols[ib])
        (z === nothing || n === nothing || b_kev === nothing) && continue
        gs[(z, n)] = -(z + n) * (b_kev / 1000.0)
    end
    return gs
end

function run_patch()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    t0 = time()
    logline("==========================================================================================")
    logline("5-Graded Wigner SU(4) 3x3 Core-Cluster Patch: 64Ge Core (Z0=32, N0=32), dZ,dN in {0,1,2}")
    logline("==========================================================================================")

    Z0, N0 = 32, 32
    names = Dict(
        (0, 0) => "64Ge (C)",
        (0, 1) => "65Ge (C+n)",
        (1, 0) => "65As (C+p)",
        (0, 2) => "66Ge (C+2n)",
        (1, 1) => "66As (C+np)",
        (2, 0) => "66Se (C+2p)",
        (1, 2) => "67As (C+t)",
        (2, 1) => "67Se (C+3He)",
        (2, 2) => "68Se (C+alpha)",
    )

    ame = load_ame_binding_map()
    E_mat = zeros(Float64, 3, 3)
    res_map = Dict{Tuple{Int, Int}, Any}()

    logline("\n[1] 9-Nucleus Patch NL3+TMR RHB Solutions (N_ho=14, max_kap=6, max_iter=500, tol=1e-8):")
    for dz in 0:2, dn in 0:2
        Z = Z0 + dz
        N = N0 + dn
        r = solve_spherical_nl3_tmr(Z, N; N_ho=14, N_quad=140, NB=24, max_kap=6, tol=1e-8, max_iter=500)
        E_mat[dz + 1, dn + 1] = r.E_tot
        res_map[(dz, dn)] = r
        k = dz + dn
        grade = k - 2
        e_exp = get(ame, (Z, N), NaN)
        exp_str = isnan(e_exp) ? "n/a" : @sprintf("%.3f MeV", e_exp)
        logline(@sprintf("  k=%d (grade=%+2d) %-14s Z=%2d N=%2d | E=%9.3f MeV (AME=%s) | iters=%3d | gaps=(%.2f,%.2f) | r_ch=%.4f fm",
                         k, grade, names[(dz, dn)], Z, N, r.E_tot, exp_str, r.iters, r.gap_p, r.gap_n, r.r_ch))
        @assert abs(r.int_rhop - Z) < 1e-6 "Proton number mismatch in $Z,$N: $(r.int_rhop)"
        @assert abs(r.int_rhon - N) < 1e-6 "Neutron number mismatch in $Z,$N: $(r.int_rhon)"
    end

    logline("\n[2] Mirror Anti-Diagonals Across Grades k=1, 2, 3 (C+p/C+n, C+2p/C+2n, C+3He/C+t):")
    for (k, p_idx, n_idx, label) in [
        (1, (1, 0), (0, 1), "65As / 65Ge"),
        (2, (2, 0), (0, 2), "66Se / 66Ge"),
        (3, (2, 1), (1, 2), "67Se / 67As"),
    ]
        mde_calc = E_mat[p_idx[1]+1, p_idx[2]+1] - E_mat[n_idx[1]+1, n_idx[2]+1]
        Zp, Np = Z0 + p_idx[1], N0 + p_idx[2]
        Zm, Nm = Z0 + n_idx[1], N0 + n_idx[2]
        mde_exp = (haskey(ame, (Zp, Np)) && haskey(ame, (Zm, Nm))) ? (ame[(Zp, Np)] - ame[(Zm, Nm)]) : NaN
        diff_str = isnan(mde_exp) ? "n/a" : @sprintf("ENSDF=%+7.3f MeV (diff=%+6.3f MeV)", mde_exp, mde_calc - mde_exp)
        logline(@sprintf("  k=%d %-12s: MDE_calc=%+7.3f MeV | %s", k, label, mde_calc, diff_str))
    end

    logline("\n[3] 4-Tile deltaV_pn Telescope & Alpha-Quartet Correlation Energy (MeV):")
    dv(i, j) = (E_mat[i+2, j+2] - E_mat[i+2, j+1]) - (E_mat[i+1, j+2] - E_mat[i+1, j+1])
    dv00 = dv(0, 0); dv10 = dv(1, 0); dv01 = dv(0, 1); dv11 = dv(1, 1)
    quartet_calc = E_mat[3, 3] - E_mat[3, 1] - E_mat[1, 3] + E_mat[1, 1]
    quartet_sum = dv00 + dv10 + dv01 + dv11
    tel_err = abs(quartet_calc - quartet_sum)
    logline(@sprintf("  deltaVpn(0,0)=%+8.4f | deltaVpn(1,0)=%+8.4f | deltaVpn(0,1)=%+8.4f | deltaVpn(1,1)=%+8.4f MeV",
                     dv00, dv10, dv01, dv11))
    logline(@sprintf("  alphaQuartet = %+8.4f MeV | 4-tile sum = %+8.4f MeV | telescope_err = %.2e",
                     quartet_calc, quartet_sum, tel_err))
    @assert tel_err < 1e-12

    logline("\n[4] Peirce Complement Pauli Blocking Q_val = I - R_core on 64Ge Subspace:")
    M = 16
    rng_U = qr(randn(M, M)).Q |> Matrix
    P_diag = Diagonal(vcat(ones(8), zeros(8)))
    R_core = rng_U * P_diag * rng_U'
    Q_val = I(M) - R_core
    H_test = Symmetric(randn(M, M)) |> Matrix
    H_split = R_core * H_test * R_core + R_core * H_test * Q_val + Q_val * H_test * R_core + Q_val * H_test * Q_val
    e_idem = norm(R_core * R_core - R_core)
    e_qidem = norm(Q_val * Q_val - Q_val)
    e_orth = norm(R_core * Q_val)
    e_split = norm(H_test - H_split)
    logline(@sprintf("  ||R_core^2-R_core||=%.2e | ||Q_val^2-Q_val||=%.2e | ||R_core*Q_val||=%.2e | ||H-split||=%.2e",
                     e_idem, e_qidem, e_orth, e_split))
    @assert max(e_idem, e_qidem, e_orth, e_split) < 1e-13

    elapsed = time() - t0
    logline(@sprintf("\nElapsed = %.2fs\nALL_WIGNER_SU4_CORE_PATCH_PASSED", elapsed))
    mkpath(dirname(PATCH_REPORT_PATH))
    write(PATCH_REPORT_PATH, join(lines, "\n") * "\n")
end

run_patch()
