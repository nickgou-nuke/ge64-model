#!/usr/bin/env julia
"""
Unified Multi-Nucleus Nuclear Structure Workbench CLI (DGX Spark GB10 + Ozaki-II CRT)
Supports any 56Ni-core nucleus: 60Zn, 62Ge, 64Ge, 66Ge, 68Se, 72Kr, or custom (--z-val, --n-val).

Usage:
  JULIA_CUDA_SOFT_MEMORY_LIMIT=4GiB JULIA_CUDA_MEMORY_POOL=none \
  julia --project=/home/goutev/ge64-model/dmrg_env /home/goutev/ge64-model/run_nuclear_workbench.jl \
    --nucleus 64Ge --pillars hfb,metriplectic,dmrg,kshell,vmi
"""

using Dates
using Printf

const NUCLEUS_PRESETS = Dict(
    "60Zn" => (Z=30, N=30, z_val=2, n_val=2, A=60, e2_exp=1004.0, e3_exp=3510.0),
    "62Ge" => (Z=32, N=30, z_val=4, n_val=2, A=62, e2_exp=964.0,  e3_exp=3250.0),
    "64Ge" => (Z=32, N=32, z_val=4, n_val=4, A=64, e2_exp=902.0,  e3_exp=2970.0),
    "66Ge" => (Z=32, N=34, z_val=4, n_val=6, A=66, e2_exp=957.0,  e3_exp=2726.0),
    "68Se" => (Z=34, N=34, z_val=6, n_val=6, A=68, e2_exp=854.0,  e3_exp=2630.0),
    "72Kr" => (Z=36, N=36, z_val=8, n_val=8, A=72, e2_exp=710.0,  e3_exp=2430.0),
)

function print_usage()
    println("""
Unified 56Ni-Core Nuclear Structure Workbench (GB10 Ozaki-II CRT)

Options:
  --nucleus <name>       Target preset (60Zn, 62Ge, 64Ge, 66Ge, 68Se, 72Kr) or 'custom' [default: 64Ge]
  --z-val <int>          Override valence protons outside 56Ni (Z - 28)
  --n-val <int>          Override valence neutrons outside 56Ni (N - 28)
  --snt <path>           Path to 56Ni-core .snt interaction file [default: Ge64_Ni56core_fpg92.snt]
  --pillars <list>       Comma-separated: hfb,metriplectic,dmrg,kshell,vmi,unified [default: hfb,metriplectic,dmrg,kshell,vmi]
  --chi-max <int>        Maximum bond dimension chi for 4-QN DMRG [default: 384]
  --ozaki-min-dim <int>  Minimum matrix dimension for Ozaki-II CRT dispatch [default: 256]
  --ozaki-moduli <int>   Number of coprime CRT moduli (15 or 16) [default: 15]
  --outdir <path>        Output directory for logs, caches, and benchmark_report.md
  -h, --help             Show this help message and exit""")
end

function parse_cli_args(argv::Vector{String})
    opts = Dict{String, Any}(
        "nucleus"       => "64Ge",
        "z-val"         => -1,
        "n-val"         => -1,
        "snt"           => joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt"),
        "pillars"       => "hfb,metriplectic,dmrg,kshell,vmi",
        "chi-max"       => 384,
        "ozaki-min-dim" => 256,
        "ozaki-moduli"  => 15,
        "outdir"        => joinpath(@__DIR__, "runs"),
    )
    i = 1
    while i <= length(argv)
        arg = argv[i]
        if arg == "-h" || arg == "--help"
            print_usage()
            exit(0)
        elseif arg in ("--nucleus", "--snt", "--pillars", "--outdir")
            i == length(argv) && error("Missing value for $arg")
            opts[arg[3:end]] = argv[i + 1]
            i += 2
        elseif arg in ("--z-val", "--n-val", "--chi-max", "--ozaki-min-dim", "--ozaki-moduli")
            i == length(argv) && error("Missing integer value for $arg")
            opts[arg[3:end]] = parse(Int, argv[i + 1])
            i += 2
        else
            error("Unknown option: $arg (use --help for usage)")
        end
    end
    return opts
end

function resolve_nucleus(args)
    nuc = args["nucleus"]
    if haskey(NUCLEUS_PRESETS, nuc)
        p = NUCLEUS_PRESETS[nuc]
        zv = args["z-val"] >= 0 ? args["z-val"] : p.z_val
        nv = args["n-val"] >= 0 ? args["n-val"] : p.n_val
        A_tot = 56 + zv + nv
        return (name=nuc, Z=28 + zv, N=28 + nv, z_val=zv, n_val=nv, A=A_tot,
                e2_exp=p.e2_exp, e3_exp=p.e3_exp)
    else
        @assert args["z-val"] >= 0 && args["n-val"] >= 0 "Must specify --z-val and --n-val for custom nucleus '$nuc'"
        zv, nv = args["z-val"], args["n-val"]
        A_tot = 56 + zv + nv
        return (name=nuc, Z=28 + zv, N=28 + nv, z_val=zv, n_val=nv, A=A_tot,
                e2_exp=NaN, e3_exp=NaN)
    end
end

function main(argv::Vector{String}=ARGS)
    args = parse_cli_args(argv)
    target = resolve_nucleus(args)
    pillars = Set(filter(!isempty, strip.(split(args["pillars"], ","))))

    ENV["OZAKI2_MIN_DIM"] = string(args["ozaki-min-dim"])
    ENV["OZAKI2_NUM_MODULI"] = string(args["ozaki-moduli"])

    run_dir = joinpath(args["outdir"], target.name)
    mkpath(run_dir)
    report_path = joinpath(run_dir, "benchmark_report.md")
    proj_dir = joinpath(@__DIR__, "dmrg_env")

    println("=========================================================================")
    println("  UNIFIED NUCLEAR STRUCTURE WORKBENCH — Target: $(target.name) (Z=$(target.Z), N=$(target.N))")
    println("  Valence Space : 56Ni core + $(target.z_val)p + $(target.n_val)n in (1p3/2, 0f5/2, 1p1/2, 0g9/2)")
    println("  Interaction   : $(args["snt"])")
    println("  GB10 CRTCfg   : OZAKI2_MIN_DIM=$(ENV["OZAKI2_MIN_DIM"]), MODULI=$(ENV["OZAKI2_NUM_MODULI"])")
    println("  Active Pillars: $(join(sort(collect(pillars)), ", "))")
    println("  Output Dir    : $run_dir")
    println("=========================================================================\n")

    results = Dict{String, String}()

    if "hfb" in pillars
        println(">>> [Pillar 1] Running Grassmannian HFB & Cranking Sweep for $(target.name)...")
        hfb_script = joinpath(@__DIR__, "ge64_hfb_grassmann.jl")
        if isfile(hfb_script)
            log_file = joinpath(run_dir, "hfb_grassmann.log")
            cmd = Cmd(`julia --project=$proj_dir $hfb_script`,
                      env=merge(ENV, Dict(
                          "TARGET_NUCLEUS" => target.name,
                          "TARGET_A"       => string(target.A),
                          "Z_VAL"          => string(target.z_val),
                          "N_VAL"          => string(target.n_val),
                          "SNT_PATH"       => args["snt"],
                          "OUT_DIR"        => run_dir,
                      )))
            run(pipeline(cmd, stdout=log_file, stderr=log_file))
            results["hfb"] = "Completed -> $log_file"
            println("    [OK] HFB Grassmannian + Cranking logged to $log_file")
        else
            results["hfb"] = "Skipped ($hfb_script not found)"
        end
    end

    if "metriplectic" in pillars
        println(">>> [Pillar 2] Running Super-Metriplectic Relaxation for $(target.name)...")
        met_script = joinpath(@__DIR__, "ge64_metriplectic_hfb.jl")
        if isfile(met_script)
            log_file = joinpath(run_dir, "metriplectic_hfb.log")
            cmd = Cmd(`julia --project=$proj_dir $met_script`,
                      env=merge(ENV, Dict(
                          "TARGET_NUCLEUS" => target.name,
                          "TARGET_A"       => string(target.A),
                          "Z_VAL"          => string(target.z_val),
                          "N_VAL"          => string(target.n_val),
                          "SNT_PATH"       => args["snt"],
                          "OUT_DIR"        => run_dir,
                      )))
            run(pipeline(cmd, stdout=log_file, stderr=log_file))
            results["metriplectic"] = "Completed -> $log_file"
            println("    [OK] Metriplectic HFB logged to $log_file")
        else
            results["metriplectic"] = "Skipped ($met_script not found)"
        end
    end

    if "dmrg" in pillars
        println(">>> [Pillar 3] Running 4-QN Fermionic DMRG (chi_max=$(args["chi-max"])) for $(target.name)...")
        dmrg_script = joinpath(@__DIR__, "ge64_dmrg_qn4.jl")
        if isfile(dmrg_script)
            log_file = joinpath(run_dir, "dmrg_qn4.log")
            cmd = Cmd(`julia --project=$proj_dir $dmrg_script`,
                      env=merge(ENV, Dict(
                          "TARGET_NUCLEUS" => target.name,
                          "TARGET_A"       => string(target.A),
                          "Z_VAL"          => string(target.z_val),
                          "N_VAL"          => string(target.n_val),
                          "SNT_PATH"       => args["snt"],
                          "CHI_MAX"        => string(args["chi-max"]),
                          "OUT_DIR"        => run_dir,
                      )))
            run(pipeline(cmd, stdout=log_file, stderr=log_file))
            results["dmrg"] = "Completed -> $log_file"
            println("    [OK] 4-QN DMRG & E3 amplitude logged to $log_file")
        else
            results["dmrg"] = "Skipped ($dmrg_script not found)"
        end
    end

    if "kshell" in pillars
        println(">>> [Pillar 4] Running KSHELL Lifetimes / Summary for $(target.name)...")
        life_py = joinpath(@__DIR__, "compute_lifetimes.py")
        if target.name == "64Ge" && isfile(life_py)
            log_file = joinpath(run_dir, "kshell_lifetimes.log")
            run(pipeline(Cmd(`python3 $life_py`, dir=@__DIR__), stdout=log_file, stderr=log_file))
            results["kshell"] = "Completed (64Ge) -> $log_file"
            println("    [OK] KSHELL lifetimes logged to $log_file")
        else
            results["kshell"] = "Skipped (compute_lifetimes.py is configured for 64Ge)"
        end
    end

    if "vmi" in pillars
        println(">>> [Pillar 5] Running VMI + Coriolis Coupled KSHELL for $(target.name)...")
        vmi_py = joinpath(@__DIR__, "couple_vmi_kshell.py")
        if target.name == "64Ge" && isfile(vmi_py)
            log_file = joinpath(run_dir, "vmi_coriolis_coupled.log")
            summary_txt = joinpath(@__DIR__, "Ge64_kshell_summary.txt")
            isfile(summary_txt) || error("Missing KSHELL summary file: $summary_txt")
            py_cmd = Cmd(`python3 $vmi_py $summary_txt`, dir=@__DIR__)
            run(pipeline(py_cmd, stdout=log_file, stderr=log_file))
            results["vmi"] = "Completed (64Ge) -> $log_file"
            println("    [OK] Coupled VMI + KSHELL logged to $log_file")
        else
            results["vmi"] = "Skipped (couple_vmi_kshell.py is configured for 64Ge)"
        end
    end

    if "unified" in pillars
        println(">>> [Pillar 6] Running Unified Framework Verification & Report...")
        uni_script = joinpath(@__DIR__, "unified_nuclear_framework.jl")
        if isfile(uni_script)
            log_file = joinpath(run_dir, "unified_framework.log")
            run(pipeline(Cmd(`julia --project=$proj_dir $uni_script`, env=copy(ENV)), stdout=log_file, stderr=log_file))
            results["unified"] = "Completed -> $log_file (report: $(joinpath(@__DIR__, "runs", "unified_framework_report.md")))"
            println("    [OK] Unified framework verified and logged to $log_file")
        else
            results["unified"] = "Skipped ($uni_script not found)"
        end
    end

    open(report_path, "w") do io
        println(io, "# Nuclear Structure Workbench Report: $(target.name)")
        println(io, "- Timestamp: $(Dates.now())")
        println(io, "- Nuclide: Z = $(target.Z), N = $(target.N), A = $(target.A) (56Ni core + $(target.z_val)p + $(target.n_val)n)")
        println(io, "- Interaction: $(args["snt"])")
        println(io, "- GB10 Tensor-Core Config: OZAKI2_MIN_DIM=$(ENV["OZAKI2_MIN_DIM"]), OZAKI2_NUM_MODULI=$(ENV["OZAKI2_NUM_MODULI"])")
        if !isnan(target.e2_exp)
            println(io, "- Experimental Reference: E(2⁺₁) = $(target.e2_exp) keV, E(3⁻₁) = $(target.e3_exp) keV")
        end
        println(io, "\n## Execution Summary\n")
        println(io, "| Pillar | Status & Output Log |")
        println(io, "| :--- | :--- |")
        for k in ["hfb", "metriplectic", "dmrg", "kshell", "vmi", "unified"]
            if haskey(results, k)
                println(io, "| $(uppercase(k)) | $(results[k]) |")
            end
        end
    end

    println("\n=========================================================================")
    println("  Workbench run finished. Master report written to:")
    println("  $report_path")
    println("=========================================================================")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
