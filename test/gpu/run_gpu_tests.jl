#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
test/gpu/run_gpu_tests.jl
=========================
Dedicated GB10 GPU test lane entrypoint (`--project=dmrg_env`).
Fails loudly if:
  - `JULIA_SMOKE_CPU_ONLY=1` is set
  - `CUDA.functional()` is false or primary context / device allocation fails
  - `libozaki2_crt.so` is absent
  - `NuclearV2.gpu_available()` is false
  - `NuclearTDualityAudit` GPU execution is inactive
  - Any test fails, errors, is broken, or is skipped (strict 0 broken / 0 skipped).

Usage:
  julia --project=dmrg_env test/gpu/run_gpu_tests.jl
=#

const ROOT_DIR = dirname(dirname(@__DIR__))
if !(ROOT_DIR in LOAD_PATH)
    push!(LOAD_PATH, ROOT_DIR)
end

if get(ENV, "JULIA_SMOKE_CPU_ONLY", "0") == "1"
    error("test/gpu/run_gpu_tests.jl cannot run with JULIA_SMOKE_CPU_ONLY=1")
end

using Test
using LinearAlgebra
using Random
using Printf
using CUDA
using NuclearV2

function _count_test_results(ts::Test.AbstractTestSet)
    pass = hasproperty(ts, :n_passed) ? Int(ts.n_passed) : 0
    fail = 0
    err = 0
    broken = 0
    skipped = 0
    for r in ts.results
        if r isa Test.Pass
            pass += 1
        elseif r isa Test.Fail
            fail += 1
        elseif r isa Test.Error
            err += 1
        elseif r isa Test.Broken
            if hasproperty(r, :test_type) && r.test_type === :skipped
                skipped += 1
            else
                broken += 1
            end
        elseif r isa Test.AbstractTestSet
            sub = _count_test_results(r)
            pass += sub.pass
            fail += sub.fail
            err += sub.err
            broken += sub.broken
            skipped += sub.skipped
        end
    end
    return (; pass, fail, err, broken, skipped)
end

const _GPU_SUBPROCESS_DRIVER = raw"""
using Test
using CUDA

try
    CUDA.CuContext(CUDA.CuDevice(0))
catch
end
CUDA.functional() || error("Subprocess CUDA.functional() == false")

function _count_test_results(ts::Test.AbstractTestSet)
    pass = hasproperty(ts, :n_passed) ? Int(ts.n_passed) : 0
    fail = 0
    err = 0
    broken = 0
    skipped = 0
    for r in ts.results
        if r isa Test.Pass
            pass += 1
        elseif r isa Test.Fail
            fail += 1
        elseif r isa Test.Error
            err += 1
        elseif r isa Test.Broken
            if hasproperty(r, :test_type) && r.test_type === :skipped
                skipped += 1
            else
                broken += 1
            end
        elseif r isa Test.AbstractTestSet
            sub = _count_test_results(r)
            pass += sub.pass
            fail += sub.fail
            err += sub.err
            broken += sub.broken
            skipped += sub.skipped
        end
    end
    return (; pass, fail, err, broken, skipped)
end

file = ARGS[1]
ts = @testset "GPU Subprocess: $(basename(file))" begin
    include(file)
end
c = _count_test_results(ts)
println("GPU_SUBTEST_SUMMARY|", basename(file), "|", c.pass, "|", c.fail, "|", c.err, "|", c.broken, "|", c.skipped)
if c.pass == 0 || c.fail > 0 || c.err > 0 || c.broken > 0 || c.skipped > 0
    error("Strict GPU gate failed for $(basename(file)): $c")
end
if basename(file) == "test_nuclear_tduality_audit.jl"
    (isdefined(Main, :_CUDA_AVAILABLE) && Main._CUDA_AVAILABLE === true) ||
        error("test_nuclear_tduality_audit.jl did not activate GPU path!")
elseif basename(file) == "test_pr134_chirality_invariants.jl"
    c.pass >= 320 || error("test_pr134_chirality_invariants.jl expected GPU tests (>= 320 pass), got $(c.pass)")
end
"""

function _run_gpu_subprocess(file::String)
    julia_exe = Base.julia_cmd().exec[1]
    dmrg_proj = joinpath(ROOT_DIR, "dmrg_env")
    load_path_val = "@:@v#.#:@stdlib:$ROOT_DIR"
    buf = IOBuffer()
    proc = withenv("JULIA_LOAD_PATH" => load_path_val) do
        cmd = Cmd(Cmd([julia_exe, "--startup-file=no", "--project=$dmrg_proj", "-e", _GPU_SUBPROCESS_DRIVER, file]); dir=ROOT_DIR)
        run(pipeline(cmd, stdout=buf, stderr=buf); wait=false)
    end
    wait(proc)
    out = String(take!(buf))
    print(out)
    success(proc) || error("GPU subprocess $(basename(file)) exited with $(proc.exitcode)")
    m = match(r"GPU_SUBTEST_SUMMARY\|([^|]+)\|(\d+)\|(\d+)\|(\d+)\|(\d+)\|(\d+)", out)
    m === nothing && error("Missing GPU_SUBTEST_SUMMARY from $(basename(file))")
    return (
        pass = parse(Int, m.captures[2]),
        fail = parse(Int, m.captures[3]),
        err = parse(Int, m.captures[4]),
        broken = parse(Int, m.captures[5]),
        skipped = parse(Int, m.captures[6]),
    )
end

function main()
    # Eagerly attach/create primary CUDA context cleanly (handles display-server hosts)
    try
        CUDA.CuContext(CUDA.CuDevice(0))
    catch
    end

    CUDA.functional() || error("GPU test lane requires CUDA.functional() == true")
    lib_ozaki2 = joinpath(ROOT_DIR, "libozaki2_crt.so")
    isfile(lib_ozaki2) || error("GPU test lane requires libozaki2_crt.so at $lib_ozaki2")
    CUDA.zeros(Float64, 2, 2)

    NuclearV2.gpu_available() ||
        error("NuclearV2.gpu_available() returned false even though CUDA.functional() is true!")
    NuclearV2.NuclearTDualityAudit.has_cuda() ||
        error("NuclearV2.NuclearTDualityAudit.has_cuda() returned false even though CUDA.functional() is true!")

    t0 = time()
    println("================================================================================")
    println("NuclearV2 Dedicated GPU Test Lane (--project=dmrg_env, $(CUDA.name(CUDA.device())))")
    println("================================================================================")

    inproc_ts = @testset "In-Process NuclearV2 + CUDA GPU Tests" begin
        include(joinpath(@__DIR__, "ozaki_gpu_tests.jl"))

        @testset "NuclearTDualityAudit GPU execution via NuclearV2" begin
            taus = 10.0 .^ range(-2, 2; length=5)
            b_gpu = NuclearV2.NuclearTDualityAudit.benchmark_modular_timescale_cayley_vs_exp(
                ; n=16, taus=taus, use_gpu=true
            )
            @test b_gpu.used_gpu === true
            @test all(r -> r.cayley_err < 1e-10, b_gpu.skew_results)
            @test all(r -> r.cayley_err < 1e-10, b_gpu.krein_results)
        end
    end

    inproc_counts = _count_test_results(inproc_ts)
    println("In-process GPU counts: ", inproc_counts)
    if inproc_counts.pass == 0 || inproc_counts.fail > 0 || inproc_counts.err > 0 ||
       inproc_counts.broken > 0 || inproc_counts.skipped > 0
        error("In-process GPU testset failed strict zero-broken/zero-skipped gate: $inproc_counts")
    end

    sub_suites = [
        joinpath(ROOT_DIR, "test", "run_algebraic_stress_tests.jl"),
        joinpath(ROOT_DIR, "tests", "test_pr134_chirality_invariants.jl"),
        joinpath(ROOT_DIR, "tests", "test_nuclear_tduality_audit.jl"),
    ]

    total_pass = inproc_counts.pass
    total_fail = inproc_counts.fail
    total_err = inproc_counts.err
    total_broken = inproc_counts.broken
    total_skipped = inproc_counts.skipped

    for suite in sub_suites
        println("\nRunning isolated GPU suite: ", relpath(suite, ROOT_DIR))
        c = _run_gpu_subprocess(suite)
        total_pass += c.pass
        total_fail += c.fail
        total_err += c.err
        total_broken += c.broken
        total_skipped += c.skipped
        @printf("  -> %-40s pass=%d fail=%d err=%d broken=%d skipped=%d\n",
                basename(suite), c.pass, c.fail, c.err, c.broken, c.skipped)
    end

    println("\n--------------------------------------------------------------------------------")
    @printf("GPU Lane Total: pass=%d fail=%d error=%d broken=%d skipped=%d (%.2fs)\n",
            total_pass, total_fail, total_err, total_broken, total_skipped, time() - t0)
    if total_pass == 0 || total_fail > 0 || total_err > 0 || total_broken > 0 || total_skipped > 0
        error("GPU test lane failed strict zero-broken/zero-skipped gate!")
    end
    println("ALL_GPU_TESTS_PASSED")
end

main()
