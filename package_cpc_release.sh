#!/usr/bin/env bash
set -euo pipefail

cd /home/goutev

OUT="ge64-model/ge64_cpc_artifact_v1.0.tar.gz"
TMP_OUT="ge64-model/.ge64_cpc_artifact_v1.0.tar.gz.tmp"
rm -f "$TMP_OUT"

tar -czf "$TMP_OUT" \
  ge64-model/LICENSE \
  ge64-model/README.md \
  ge64-model/CITATION.cff \
  ge64-model/.zenodo.json \
  ge64-model/GITHUB_RELEASE_v1.0.0.md \
  ge64-model/ARCHITECTURE_AND_BENCHMARKS.md \
  ge64-model/RELEASE_MANIFEST.md \
  ge64-model/epistemic_compile_verify.py \
  ge64-model/reproduce_cpc_tables.sh \
  ge64-model/package_cpc_release.sh \
  ge64-model/.github \
  ge64-model/test \
  ge64-model/paper/cpc_manuscript.pdf \
  ge64-model/paper/cpc_manuscript.tex \
  ge64-model/paper/ge64_agata_theory_support_addendum.pdf \
  ge64-model/paper/ge64_agata_theory_support_addendum.tex \
  ge64-model/paper/EMAIL_TO_TONEV_COLLABORATION.md \
  ge64-model/paper/fig_agata_excitation_fom.tex \
  ge64-model/paper/fig_agata_4d_blaugrund_ddcm.tex \
  ge64-model/paper/figures \
  ge64-model/runs/ge64_agata_theory_support_note.md \
  ge64-model/runs/epistemic_compile_manifest.json \
  ge64-model/runs/*_report.txt \
  ge64-model/*.jl

mv "$TMP_OUT" "$OUT"
echo "PACKAGED: /home/goutev/$OUT ($(stat -c%s "$OUT") bytes)"
sha256sum "$OUT"
