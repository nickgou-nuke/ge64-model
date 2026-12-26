#!/usr/bin/env bash
set -euo pipefail

# Build reproducible Apache-2.0 CPC release artifact bundle in dist/
# Strictly excludes external ~/tools/ (CCFULL/GEMINI++/TALYS) binaries.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p dist
OUT_TAR="dist/ge64_cpc_artifact_v1.0.0.tar.gz"
OUT_SHA="dist/ge64_cpc_artifact_v1.0.0.sha256"

# Collect verified Apache-2.0 deliverables relative to ge64-model/
mapfile -t FILES < <(
  {
    for f in \
      LICENSE \
      README.md \
      RELEASE_MANIFEST.md \
      .zenodo.json \
      GITHUB_RELEASE_v1.0.0.md \
      Project.toml \
      epistemic_compile_verify.py \
      package_cpc_artifact.sh \
      test/smoke.jl \
      .github/workflows/ci_verify.yml \
      paper/cpc_manuscript.tex \
      paper/cpc_manuscript.pdf \
      paper/ge64_agata_theory_addendum.tex \
      paper/ge64_agata_theory_addendum.pdf \
      paper/fig_agata_plunger_doppler.tex \
      paper/fig_agata_plunger_doppler.pdf \
      paper/figures/fig_agata_plunger_doppler.pdf \
      paper/figures/fig_agata_excitation_fom.pdf \
      paper/EMAIL_TO_TONEV_COLLABORATION.md \
      runs/ge64_agata_theory_support_note.md \
      runs/epistemic_compile_manifest.json; do
      [[ -e "$f" ]] && echo "$f"
    done
    ls -1 *.jl 2>/dev/null || true
    [[ -d src ]] && find src -maxdepth 3 -type f
    ls -1 runs/*_report.txt runs/*_summary.txt 2>/dev/null || true
  } | sort -u
)

if [[ ${#FILES[@]} -eq 0 ]]; then
  echo "ERROR: No deliverable files found." >&2
  exit 1
fi

tar -czf "$OUT_TAR" --transform 's,^,ge64-model-v1.0.0/,' "${FILES[@]}"
sha256sum "$OUT_TAR" > "$OUT_SHA"

echo "PACKAGED_FILES=${#FILES[@]}"
ls -lh "$OUT_TAR" "$OUT_SHA"
sha256sum -c "$OUT_SHA"
