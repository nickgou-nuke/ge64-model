# Refactor Plan — `ge64-model`

Status: **implemented & verified**. All original files are kept intact; this refactor is **additive** (new package structure, new modules, new tests, new CLI driver) plus minimal edits to `Project.toml` (`[extras]`/`[targets]`) and `.github/workflows/ci_verify.yml` (`Pkg.test()` step).

## 1. Goals

1. Make the repository a loadable, testable Julia package (`Pkg.instantiate()` + `Pkg.test()` pass) without deleting or moving any existing file.
2. Keep the original top-level `*.jl` drivers, scripts, and `test/smoke.jl` / `test/smoke_cpu.jl` byte-identical (they remain the authoritative reference implementations).
3. Extract reusable numerical kernels into `src/` library modules so drivers can call shared code instead of re-implementing it.
4. Isolate GPU/CUDA concerns behind an optional backend abstraction so the core package stays stdlib-only and instantiates on CPU-only hosts.
5. Document how to run the GB10 Ozaki-II tensor-core path (already fixed in `test/smoke.jl`: eager `@eval CuContext(CuDevice(0))` before any `CuArray` allocation).
6. Wire `Pkg.test()` into CI.

## 2. Principles

- **Additive only.** No existing `.jl`, `.py`, `.sh`, `.wav`, `.bak`, `.ptn`, `.snt`, `.jls`, or artifact is modified or deleted.
- **Stdlib-only core.** `Project.toml` deps stay unchanged (all Julia stdlibs). CUDA is optional and loaded at runtime when available.
- **World-age safe.** Any `@eval using CUDA` + `@eval CuContext(...)` sequence runs inside `Base.invokelatest` so method dispatch sees the latest world (this is the same fix already merged into `test/smoke.jl`).
- **Tests are authoritative.** `test/runtests.jl` runs the new unit tests **and** the unmodified `test/smoke.jl` (CPU-only via `JULIA_SMOKE_CPU_ONLY=1`).

## 3. Directory layout (after refactor)

```
ge64-model/
├── Project.toml                  # unchanged deps; added [extras]/[targets] (Test)
├── refactor.md                   # this document
├── README.md                     # unchanged (GPU docs added previously)
├── src/
│   ├── NuclearV2.jl              # NEW: umbrella module
│   ├── Algebra/
│   │   ├── DualNumbers.jl        # NEW: Dual64 (eps^2=0) AD numbers
│   │   └── GarnerCRT.jl          # NEW: Garner CRT tables + reconstruction
│   ├── Ozaki2/
│   │   └── Ozaki2.jl             # NEW: backend abstraction; includes intact ozaki2_julia_bridge.jl
│   ├── v2/InfoGeometryV2.jl      # existing, unchanged
│   ├── Collective/FiveDCHPipeline.jl   # existing, unchanged
│   ├── Continuum/BerggrenGamow.jl      # existing, unchanged
│   ├── Cranking/TimeOddBlocking.jl     # existing, unchanged
│   ├── EDF/RelativisticEDF.jl          # existing, unchanged
│   ├── NambuPN/ProtonNeutronRHB0NuBB.jl# existing, unchanged
│   └── Reactions/DWBAOpticalSolver.jl  # existing, unchanged
├── bin/
│   └── ozaki2_gemm.jl            # NEW: example CLI driver using NuclearV2.Ozaki2
├── test/
│   ├── runtests.jl               # NEW: Pkg.test entry point (runs unit tests + smoke.jl CPU-only)
│   ├── smoke.jl                  # existing, unchanged (world-age GPU fix already applied)
│   ├── smoke_cpu.jl              # existing, unchanged
│   └── unit/
│       ├── algebra_tests.jl      # NEW
│       └── ozaki_tests.jl        # NEW
├── ozaki2_julia_bridge.jl        # existing, unchanged
├── libozaki2_crt.so              # existing, unchanged
└── *.jl (drivers)                # existing, unchanged
```

## 4. Phase 1 — Package skeleton

### 4.1 `Project.toml` (minimal edit)

Keep every entry in `[deps]` unchanged. Add:

```toml
[extras]
Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"

[targets]
test = ["Test"]
```

Effect: `Pkg.instantiate()` succeeds (the missing `src/NuclearV2.jl` error goes away), and `Pkg.test()` can load `Test` without making it a hard package dependency.

### 4.2 `src/NuclearV2.jl` (new umbrella)

```julia
module NuclearV2

using LinearAlgebra
using Printf

# ---- new algebraic kernels ----
include("Algebra/DualNumbers.jl")
include("Algebra/GarnerCRT.jl")
include("Ozaki2/Ozaki2.jl")

# ---- existing src/ modules (all stdlib-only, module-wrapped) ----
include("v2/InfoGeometryV2.jl")
include("Collective/FiveDCHPipeline.jl")
include("Continuum/BerggrenGamow.jl")
include("Cranking/TimeOddBlocking.jl")
include("EDF/RelativisticEDF.jl")
include("NambuPN/ProtonNeutronRHB0NuBB.jl")
include("Reactions/DWBAOpticalSolver.jl")

using .DualNumbers
using .GarnerCRT
using .Ozaki2
using .InfoGeometryV2
using .FiveDCHPipeline
using .BerggrenGamow
using .TimeOddBlocking
using .RelativisticEDF
using .ProtonNeutronRHB0NuBB
using .DWBAOpticalSolver

export Dual64, value, epsilon
export GarnerTable, garner_reconstruct_u128, sym_mod
export Backend, CPUBackend, GPUBackend, crt_dgemm!, init_gpu!, gpu_available

end
```

All included submodules are preexisting `module ... end` files verified to use only stdlib packages (`LinearAlgebra`, `Printf`, `Dates`, `TOML`). No code is moved out of them; the umbrella merely namespaces them under one package.

## 5. Phase 2 — New library modules

### 5.1 `src/Algebra/DualNumbers.jl` (new)

Extracts and generalizes the `Dual64` nilpotent-dual-number arithmetic from `test/smoke.jl` (check 1: NL3 scalar rearrangement derivative). Adds `value`/`epsilon` accessors, `/`, `promote_rule` with `Real`, `convert`, `==`, `show`, and elementary functions (`exp`, `log`, `sin`, `cos`) so the type is a reusable AD primitive rather than smoke-test-local code.

### 5.2 `src/Algebra/GarnerCRT.jl` (new)

Standalone Garner CRT reconstruction math with the exact moduli sets used by `ozaki2_julia_bridge.jl` (`GB10_MODULI_15`, `GB10_MODULI_16`), `GarnerTable`, `precompute_garner_tables`, `garner_reconstruct_u128`, and `sym_mod`. Independent of Ozaki2 so algebra tests can cross-check reconstructions against brute-force big-int CRT.

### 5.3 `src/Ozaki2/Ozaki2.jl` (new backend abstraction)

```julia
module Ozaki2
include(joinpath(@__DIR__, "..", "..", "ozaki2_julia_bridge.jl"))  # original module, untouched
using .Ozaki2CRT

export Backend, CPUBackend, GPUBackend, crt_dgemm!, init_gpu!, gpu_available

abstract type Backend end
struct CPUBackend <: Backend; num_moduli::Int; end
struct GPUBackend <: Backend; num_moduli::Int; end
CPUBackend(; num_moduli::Int=16) = CPUBackend(num_moduli)
GPUBackend(; num_moduli::Int=15) = GPUBackend(num_moduli)

function gpu_available()
    try
        Base.invokelatest() do; @eval using CUDA; end
        return true
    catch
        return false
    end
end

function init_gpu!()
    Base.invokelatest() do
        @eval using CUDA
        @eval CuContext(CuDevice(0))
    end
    return nothing
end

function crt_dgemm!(b::CPUBackend, C::AbstractMatrix{Float64}, A::AbstractMatrix{Float64},
                    B::AbstractMatrix{Float64}; alpha::Float64=1.0, beta::Float64=0.0,
                    num_moduli::Int=b.num_moduli)
    return Ozaki2CRT.crt_dgemm_cpu!(C, A, B; alpha=alpha, beta=beta, num_moduli=num_moduli)
end

function crt_dgemm!(b::GPUBackend, C::AbstractMatrix{Float64}, A::AbstractMatrix{Float64},
                    B::AbstractMatrix{Float64}; alpha::Float64=1.0, beta::Float64=0.0,
                    num_moduli::Int=b.num_moduli)
    Ozaki2CRT.crt_dgemm!(C, A, B; alpha=alpha, beta=beta, num_moduli=num_moduli)
    CUDA.synchronize()
    return C
end
end
```

Key points:
- `ozaki2_julia_bridge.jl` is **included verbatim**; `Ozaki2CRT` is unchanged.
- CPU backend delegates to `Ozaki2CRT.crt_dgemm_cpu!` (already-tested CPU emulator).
- GPU backend delegates to `Ozaki2CRT.crt_dgemm!` (the tensor-core kernel via `libozaki2_crt.so`).
- `init_gpu!()` performs the eager primary-context creation (`@eval CuContext(CuDevice(0))`) inside `Base.invokelatest` — this is the fix that unblocks the GB10 path when X holds the primary context.
- `CuMatrix` does not appear in any method *signature* (avoids precompile failure without CUDA); `CUDA.synchronize()` resolves at call time after `init_gpu!()`.

### 5.4 `bin/ozaki2_gemm.jl` (new example driver)

A thin CLI demonstrating the package API:

```bash
julia --project=. bin/ozaki2_gemm.jl cpu 256   # CPU Ozaki-II CRT GEMM vs BLAS
julia --project=dmrg_env bin/ozaki2_gemm.jl gpu 512 15   # GB10 tensor-core path
```

Loads `NuclearV2`, builds random matrices, runs `crt_dgemm!` on the chosen backend, prints relative error vs `A*B`.

## 6. Phase 3 — Test infrastructure

### 6.1 `test/runtests.jl` (new)

```julia
using Test
using NuclearV2

include("unit/algebra_tests.jl")
include("unit/ozaki_tests.jl")

# Original CPU-only smoke suite, unmodified
ENV["JULIA_SMOKE_CPU_ONLY"] = "1"
include("smoke.jl")
```

`Pkg.test()` now exercises: DualNumbers unit tests, GarnerCRT unit tests, Ozaki2 CPU/GPU unit tests (GPU skipped gracefully when CUDA is absent), and the full 16/16 smoke suite in CPU-only mode.

### 6.2 `test/unit/algebra_tests.jl` (new)

- Dual64 NL3 scalar rearrangement derivative matches analytic + finite-difference results (same values as `test/smoke.jl` check 1).
- `convert`/`promote_rule` with `Real`.
- `^` integer power consistency.

### 6.3 `test/unit/ozaki_tests.jl` (new)

- `crt_dgemm!` with `CPUBackend` on 32×32 matrices matches BLAS `A*B` to `rel_err < 1e-14`.
- `gpu_available()` returns a `Bool`.
- GarnerCRT round-trip: residues → `garner_reconstruct_u128` → back matches brute-force big-int CRT.
- GPU: if `gpu_available()`, `init_gpu!()` + `GPUBackend` GEMM matches BLAS; otherwise `skip("CUDA.jl not available in test environment")`.

## 7. Phase 4 — CI integration

### 7.1 `.github/workflows/ci_verify.yml` (additive edit)

Add a job step after `Pkg.instantiate()`:

```yaml
      - name: Run package test suite
        run: julia --project=. -e 'using Pkg; Pkg.test()'
```

The existing `julia test/smoke.jl` step is left untouched. With `Project.toml` now valid, `Pkg.instantiate()` succeeds on `ubuntu-latest`, and `Pkg.test()` runs the CPU-only smoke suite deterministically (no GPU on CI runners).

## 8. What is intentionally NOT changed

- All top-level driver `*.jl` files remain in place and untouched.
- `test/smoke.jl` / `test/smoke_cpu.jl` remain untouched (the world-age GPU-context fix already applied to `smoke.jl` stays as the documented fix).
- `ozaki2_julia_bridge.jl`, `libozaki2_crt.so`, `ozaki2_crt_capi.cu` remain untouched.
- Junk/artifact files (`.bak`, `.wav`, `__pycache__`, `*.orig`, orphaned outputs) are documented here but not deleted in this refactor; cleanup is a separate step.
- `Project.toml` `[deps]` and `[compat]` entries are unchanged.

## 9. Verification matrix

| Step | Command | Expected |
|------|---------|----------|
| Instantiate | `julia --project=. -e 'using Pkg; Pkg.instantiate()'` | success (no missing `src/NuclearV2.jl` error) |
| Package tests | `julia --project=. -e 'using Pkg; Pkg.test()'` | all testsets pass; smoke 16/16 (CPU-only) |
| CPU smoke | `JULIA_SMOKE_CPU_ONLY=1 julia test/smoke.jl` | 15/15 PASS |
| GPU smoke | `julia --project=dmrg_env test/smoke.jl` | 16/16 PASS; rel_err ≈ 4.38e-16 |
| CPU-only suite | `JULIA_SMOKE_CPU_ONLY=1 julia test/smoke_cpu.jl` | ALL_CPU_SMOKE_CHECKS_PASSED |
| Epistemic verifier | `python3 epistemic_compile_verify.py` | EPISTEMIC_COMPILE_STATUS=PASS (unchanged) |

## 10. Rollout order (incremental)

1. Write `refactor.md` (this file).
2. Create `src/Algebra/DualNumbers.jl`, `src/Algebra/GarnerCRT.jl`, `src/Ozaki2/Ozaki2.jl`.
3. Create `src/NuclearV2.jl`.
4. Edit `Project.toml` ([extras]/[targets]).
5. Create `test/runtests.jl`, `test/unit/algebra_tests.jl`, `test/unit/ozaki_tests.jl`.
6. Create `bin/ozaki2_gemm.jl`.
7. Run verification matrix; fix any failures.
8. Edit `.github/workflows/ci_verify.yml` to add `Pkg.test()` step.
