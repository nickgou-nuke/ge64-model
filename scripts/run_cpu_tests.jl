#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
scripts/run_cpu_tests.jl
========================
Strict CPU/stdlib-only test runner for `ge64-model` (`--project=.`):
  1. Runs `Pkg.test()` under `--project=.` with `JULIA_SMOKE_CPU_ONLY=1`
     (which already asserts zero fail/error/broken/skipped inside `test/runtests.jl`).
  2. Runs every CPU `tests/test_*.jl` suite in an isolated subprocess with
     `JULIA_SMOKE_CPU_ONLY=1` and `JULIA_LOAD_PATH="@:@stdlib"` (avoiding any
     `const ROOT_DIR`/`V2_DIR` collisions or implicit global `@v1.10` packages),
     and enforces `pass > 0 && fail == 0 && error == 0 && broken == 0 && skipped == 0`.

Usage:
  julia --project=. scripts/run_cpu_tests.jl
=#

using Printf

const ROOT_DIR = dirname(@__DIR__)

const _SUBTEST_RUNNER = raw"""
using Test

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
ts = @testset "CPU Suite: $(basename(file))" begin
    include(file)
end
c = _count_test_results(ts)
println("CPU_SUBTEST_SUMMARY|", basename(file), "|", c.pass, "|", c.fail, "|", c.err, "|", c.broken, "|", c.skipped)
if c.pass == 0 || c.fail > 0 || c.err > 0 || c.broken > 0 || c.skipped > 0
    error("Strict CPU gate failed for $(basename(file)): $c")
end
"""

function run_cpu_lane()
    t0 = time()
    julia_exe = Base.julia_cmd().exec[1]

    println("================================================================================")
    println("NuclearV2 CPU Test Lane (--project=., strictly stdlib-only, 0 broken / 0 skip)")
    println("================================================================================")

    # Guard against accidental re-inclusion of external-data SRIM tests in test/runtests.jl
    runtests_path = joinpath(ROOT_DIR, "test", "runtests.jl")
    for line in eachline(runtests_path)
        stripped = strip(line)
        startswith(stripped, "#") && continue
        if occursin("srim_tomography_tests.jl", stripped)
            error("test/runtests.jl must NOT include unit/srim_tomography_tests.jl (requires external SRIM .DAT tables): $line")
        end
    end

    # 1. Run Pkg.test() under --project=.
    println("\n[1/2] Running Pkg.test() under --project=. ...")
    withenv("JULIA_SMOKE_CPU_ONLY" => "1") do
        run(Cmd(Cmd([julia_exe, "--startup-file=no", "--project=$ROOT_DIR", "-e", "using Pkg; Pkg.test()"]); dir=ROOT_DIR))
    end

    # 2. Run every tests/test_*.jl suite in an isolated subprocess
    test_dir = joinpath(ROOT_DIR, "tests")
    suites = sort(filter(f -> startswith(basename(f), "test_") && endswith(f, ".jl"),
                         readdir(test_dir; join=true)))
    isempty(suites) && error("No tests/test_*.jl suites found under $test_dir")

    println("\n[2/2] Running $(length(suites)) isolated CPU tests/test_*.jl subprocesses ...")
    total_pass = 0
    total_fail = 0
    total_err = 0
    total_broken = 0
    total_skipped = 0

    withenv("JULIA_SMOKE_CPU_ONLY" => "1", "JULIA_LOAD_PATH" => "@:@stdlib") do
        for suite in suites
            t_s = time()
            cmd = Cmd(Cmd([julia_exe, "--startup-file=no", "--project=$ROOT_DIR", "-e", _SUBTEST_RUNNER, suite]); dir=ROOT_DIR)
            out = read(cmd, String)
            print(out)
            m = match(r"CPU_SUBTEST_SUMMARY\|([^|]+)\|(\d+)\|(\d+)\|(\d+)\|(\d+)\|(\d+)", out)
            m === nothing && error("Missing CPU_SUBTEST_SUMMARY line from $(basename(suite))")
            p = parse(Int, m.captures[2])
            f = parse(Int, m.captures[3])
            e = parse(Int, m.captures[4])
            b = parse(Int, m.captures[5])
            s = parse(Int, m.captures[6])
            total_pass += p
            total_fail += f
            total_err += e
            total_broken += b
            total_skipped += s
            @printf("  -> %-40s pass=%d fail=%d err=%d broken=%d skipped=%d (%.2fs)\n",
                    basename(suite), p, f, e, b, s, time() - t_s)
        end
    end

    println("\n--------------------------------------------------------------------------------")
    @printf("CPU Isolated Suites Total: pass=%d fail=%d error=%d broken=%d skipped=%d (%.2fs)\n",
            total_pass, total_fail, total_err, total_broken, total_skipped, time() - t0)
    if total_pass == 0 || total_fail > 0 || total_err > 0 || total_broken > 0 || total_skipped > 0
        error("CPU test lane failed strict zero-broken/zero-skipped gate!")
    end
    println("ALL_CPU_TESTS_PASSED")
end

run_cpu_lane()
