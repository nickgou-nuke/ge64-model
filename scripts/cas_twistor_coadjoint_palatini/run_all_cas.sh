#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="/home/goutev/miniforge3/envs/sage/bin/python3"
SAGE="/home/goutev/miniforge3/envs/sage/bin/sage"
SING="/home/goutev/miniforge3/envs/sage/bin/Singular"

echo "=== SymPy 1.14.0 ==="
"$PY" "$DIR/verify_coadjoint_palatini_sympy.py"

echo "=== SageMath Q(i) ==="
"$PY" "$DIR/verify_coadjoint_palatini_sage.py"

echo "=== Singular ==="
"$SING" -q "$DIR/verify_coadjoint_palatini_singular.sing"

echo "ALL_3_CAS_BACKENDS_PASSED"
