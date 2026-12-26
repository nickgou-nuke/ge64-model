#!/usr/bin/env bash
set -euo pipefail

# Single reproducible entry-point driver for the CPC manuscript
# (/home/goutev/ge64-model/paper/cpc_manuscript.pdf).

ROOT_DIR="/home/goutev/ge64-model"
JULIA_ENV="${ROOT_DIR}/dmrg_env"
PYTHON_BIN="/home/goutev/miniforge3/envs/sage/bin/python3"
PDFLATEX_BIN="/usr/bin/pdflatex"
DRY_RUN="${DRY_RUN:-0}"

for arg in "$@"; do
  case "${arg}" in
    --dry-run)
      DRY_RUN=1
      ;;
    -h|--help)
      echo "Usage: $0 [--dry-run]"
      echo "  --dry-run  Validate tools, scripts, .snt/.tex/.pdf assets, syntax checks, and staged non-destructive LaTeX build (or set DRY_RUN=1)."
      exit 0
      ;;
    *)
      echo "Unknown option: ${arg}" >&2
      echo "Usage: $0 [--dry-run]" >&2
      exit 1
      ;;
  esac
done

run_dry_run() {
  echo "=== DRY-RUN MODE (DRY_RUN=1): No repository outputs will be modified ==="

  echo "--- 1. Checking executables and Julia environment ---"
  [ -d "${JULIA_ENV}" ] || { echo "Missing JULIA_ENV: ${JULIA_ENV}" >&2; exit 1; }
  [ -f "${JULIA_ENV}/Project.toml" ] || { echo "Missing Project.toml in ${JULIA_ENV}" >&2; exit 1; }
  command -v julia >/dev/null 2>&1 || { echo "Missing julia executable in PATH" >&2; exit 1; }
  [ -x "${PYTHON_BIN}" ] || { echo "Missing or non-executable PYTHON_BIN: ${PYTHON_BIN}" >&2; exit 1; }
  [ -x "${PDFLATEX_BIN}" ] || { echo "Missing or non-executable pdflatex: ${PDFLATEX_BIN}" >&2; exit 1; }
  command -v pdfinfo >/dev/null 2>&1 || { echo "Missing pdfinfo executable in PATH" >&2; exit 1; }
  echo "OK: julia=$(command -v julia)"
  echo "OK: JULIA_ENV=${JULIA_ENV}"
  echo "OK: PYTHON_BIN=${PYTHON_BIN}"
  echo "OK: PDFLATEX_BIN=${PDFLATEX_BIN}"
  echo "OK: pdfinfo=$(command -v pdfinfo)"

  echo "--- 2. Checking referenced .jl, .py, .tex, figure PDF, and .snt files ---"
  local jl_drivers=(
    "${ROOT_DIR}/unified_nuclear_framework.jl"
    "${ROOT_DIR}/ge64_agata_loi_support.jl"
    "${ROOT_DIR}/kr72_exit_channels_support.jl"
    "${ROOT_DIR}/scripts/benchmarks/o16_core_benchmarks.jl"
    "${ROOT_DIR}/ge64_dmrg_canonical_hfb.jl"
  )
  local jl_helpers=(
    "${ROOT_DIR}/InfoGeometryGe64.jl"
    "${ROOT_DIR}/snt_mscheme.jl"
    "${ROOT_DIR}/full_quadrupole_tensor.jl"
    "${ROOT_DIR}/peirce_projectors.jl"
    "${ROOT_DIR}/krein_real_tensor_bridge.jl"
    "${ROOT_DIR}/nz_shape_coexistence_sweep.jl"
    "${ROOT_DIR}/ge64_dmrg_fiedler.jl"
  )
  local py_scripts=(
    "${ROOT_DIR}/paper/make_paper_figures.py"
    "${ROOT_DIR}/paper/make_cpc_fig4.py"
    "${ROOT_DIR}/paper/make_loi_rdds_bateman.py"
  )
  local tex_files=(
    "${ROOT_DIR}/paper/cpc_manuscript.tex"
    "${ROOT_DIR}/paper/Ge64_AGATA_LOI_Revised.tex"
  )
  local snt_files=(
    "${ROOT_DIR}/Ge64_Ni56core_fpg92.snt"
    "${ROOT_DIR}/Ge64_Ca40core_chiEFT.snt"
    "${ROOT_DIR}/Mg24_O16core_chiEFT.snt"
  )
  local fig_files=(
    "${ROOT_DIR}/paper/figures/fig1_gb10_ozaki_scaling.pdf"
    "${ROOT_DIR}/paper/figures/fig2_cranked_hfb_alignment.pdf"
    "${ROOT_DIR}/paper/figures/fig3_dmrg_correlation_anatomy.pdf"
    "${ROOT_DIR}/paper/figures/fig4_bruhat_horizon_and_phase.pdf"
    "${ROOT_DIR}/paper/fig3_dmrg_correlation_anatomy.pdf"
    "${ROOT_DIR}/paper/fig_loi_plunger_and_tz.pdf"
    "${ROOT_DIR}/paper/fig_loi_rdds_bateman.pdf"
  )

  for f in "${jl_drivers[@]}" "${jl_helpers[@]}" "${py_scripts[@]}" "${tex_files[@]}" "${snt_files[@]}" "${fig_files[@]}"; do
    [ -f "${f}" ] || { echo "Missing required file: ${f}" >&2; exit 1; }
    echo "OK: ${f}"
  done

  STAGING_DIR="$(mktemp -d)"
  trap 'rm -rf "${STAGING_DIR:-}"' EXIT

  echo "--- 3. Python py_compile syntax check (3 scripts) ---"
  "${PYTHON_BIN}" - "${STAGING_DIR}" "${py_scripts[@]}" <<'PYEOF'
import os
import py_compile
import sys

staging = sys.argv[1]
for idx, src in enumerate(sys.argv[2:]):
    cfile = os.path.join(staging, f"{idx}_{os.path.basename(src)}c")
    py_compile.compile(src, cfile=cfile, doraise=True)
    print(f"PY_COMPILE_OK: {src}")
PYEOF

  echo "--- 4. Julia Meta.parseall syntax check (6 Julia drivers/bundles) ---"
  OPENBLAS_NUM_THREADS=1 julia --project="${JULIA_ENV}" -e '
    for f in ARGS
      Meta.parseall(read(f, String); filename=f)
      println("JULIA_PARSE_OK: ", f)
    end
  ' "${ROOT_DIR}/InfoGeometryGe64.jl" "${jl_drivers[@]}"

  echo "--- 5. Non-destructive staged two-pass pdflatex + pdfinfo ---"
  mkdir -p "${STAGING_DIR}/paper/figures"
  cp "${ROOT_DIR}"/paper/*.tex "${STAGING_DIR}/paper/"
  cp "${ROOT_DIR}"/paper/fig*.pdf "${STAGING_DIR}/paper/"
  cp "${ROOT_DIR}"/paper/figures/*.pdf "${STAGING_DIR}/paper/figures/"

  cd "${STAGING_DIR}/paper"

  "${PDFLATEX_BIN}" -interaction=nonstopmode cpc_manuscript.tex >/dev/null
  "${PDFLATEX_BIN}" -interaction=nonstopmode cpc_manuscript.tex >/dev/null
  local cpc_overfull cpc_underfull_10000 cpc_underfull_any cpc_undef
  cpc_overfull="$(grep -c 'Overfull' cpc_manuscript.log || true)"
  cpc_underfull_10000="$(grep -c 'Underfull.*badness 10000' cpc_manuscript.log || true)"
  cpc_underfull_any="$(grep -c 'Underfull' cpc_manuscript.log || true)"
  cpc_undef="$(grep -Ec 'LaTeX Warning:.*(Reference|Citation).*undefined|There were undefined references' cpc_manuscript.log || true)"
  echo "cpc_manuscript.log: Overfull=${cpc_overfull}, Underfull(10000)=${cpc_underfull_10000}, Underfull(any)=${cpc_underfull_any}, UndefinedRefs=${cpc_undef}"
  pdfinfo cpc_manuscript.pdf | grep -E "Pages|File size"
  [ "${cpc_overfull}" -eq 0 ] || { echo "FAIL: cpc_manuscript.log has ${cpc_overfull} Overfull boxes" >&2; exit 1; }
  [ "${cpc_underfull_10000}" -eq 0 ] || { echo "FAIL: cpc_manuscript.log has ${cpc_underfull_10000} Underfull (10000) boxes" >&2; exit 1; }
  [ "${cpc_undef}" -eq 0 ] || { echo "FAIL: cpc_manuscript.log has ${cpc_undef} undefined references/citations" >&2; exit 1; }

  "${PDFLATEX_BIN}" -interaction=nonstopmode Ge64_AGATA_LOI_Revised.tex >/dev/null
  "${PDFLATEX_BIN}" -interaction=nonstopmode Ge64_AGATA_LOI_Revised.tex >/dev/null
  local loi_undef
  loi_undef="$(grep -Ec 'LaTeX Warning:.*(Reference|Citation).*undefined|There were undefined references' Ge64_AGATA_LOI_Revised.log || true)"
  echo "Ge64_AGATA_LOI_Revised.log: UndefinedRefs=${loi_undef}"
  pdfinfo Ge64_AGATA_LOI_Revised.pdf | grep -E "Pages|File size"
  [ "${loi_undef}" -eq 0 ] || { echo "FAIL: Ge64_AGATA_LOI_Revised.log has ${loi_undef} undefined references/citations" >&2; exit 1; }

  echo "=== REPRODUCE_CPC_TABLES_DRY_RUN_DONE ==="
}

if [ "${DRY_RUN}" = "1" ]; then
  run_dry_run
  exit 0
fi

echo "=== 0. Verify Self-Contained InfoGeometryGe64.jl Bundle ==="
julia --project="${JULIA_ENV}" -e 'include("'"${ROOT_DIR}/InfoGeometryGe64.jl"'"); using .InfoGeometryGe64; @assert InfoGeometryGe64.verify_bundle()'
if [ "${CHECK_BUNDLE_ONLY:-0}" = "1" ]; then
  echo "=== CHECK_BUNDLE_ONLY=1: Bundle Verification Complete ==="
  exit 0
fi

echo "=== 1. Unified Multi-Nucleus HFB, PNP, Peirce 5-Grading, Kato/Bruhat & 80Br Chiral Suite ==="
julia --project="${JULIA_ENV}" "${ROOT_DIR}/unified_nuclear_framework.jl"

echo "=== 2. 64Ge AGATA LOI Supporting E3/E2 Rates & 4-QN DMRG I_ij Readout ==="
julia --project="${JULIA_ENV}" "${ROOT_DIR}/ge64_agata_loi_support.jl"

echo "=== 3. 72Kr* Co-Populated Exit Channels (66Ge, 68Ge, 70Se) ==="
julia --project="${JULIA_ENV}" "${ROOT_DIR}/kr72_exit_channels_support.jl"

echo "=== 4. 16O-Core Mirror (20Ne) & Cranked (24Mg) HFB/PNP/Krein/Kato Benchmarks ==="
OPENBLAS_NUM_THREADS=4 julia --project="${JULIA_ENV}" "${ROOT_DIR}/scripts/benchmarks/o16_core_benchmarks.jl"

echo "=== 4b. Optional Long Run: Approach A Canonical-NO 4-QN DMRG (skipped unless RUN_CANONICAL_NO_DMRG=1; ~25 min MPO build) ==="
if [ "${RUN_CANONICAL_NO_DMRG:-0}" = "1" ]; then
  julia --project="${JULIA_ENV}" "${ROOT_DIR}/ge64_dmrg_canonical_hfb.jl"
fi

echo "=== 5. Render Vector Figures & Compile CPC & LOI PDFs ==="
"${PYTHON_BIN}" "${ROOT_DIR}/paper/make_paper_figures.py"
"${PYTHON_BIN}" "${ROOT_DIR}/paper/make_cpc_fig4.py"
"${PYTHON_BIN}" "${ROOT_DIR}/paper/make_loi_rdds_bateman.py"
cd "${ROOT_DIR}/paper"
"${PDFLATEX_BIN}" -interaction=nonstopmode cpc_manuscript.tex >/dev/null
"${PDFLATEX_BIN}" -interaction=nonstopmode cpc_manuscript.tex >/dev/null
"${PDFLATEX_BIN}" -interaction=nonstopmode Ge64_AGATA_LOI_Revised.tex >/dev/null
"${PDFLATEX_BIN}" -interaction=nonstopmode Ge64_AGATA_LOI_Revised.tex >/dev/null
pdfinfo cpc_manuscript.pdf | grep -E "Pages|File size"
pdfinfo Ge64_AGATA_LOI_Revised.pdf | grep -E "Pages|File size"
echo "=== REPRODUCE_CPC_TABLES_DONE ==="
