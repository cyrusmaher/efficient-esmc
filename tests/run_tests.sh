#!/usr/bin/env bash
# Run the protein-LM test harness under BOTH conda envs, CPU-only.
#
#   * ml          (transformers 5.11, NO esm)        -> Gemma arms (2/3) + pure-data tests.
#   * protein-esm (esm 3.3.0 + pinned transformers)  -> ESMC-arch (arm 1) tests
#                                                       (ESMC tests importorskip('esm')).
#
# A 2B training job owns the GPU, so we run ONLY cpu-cheap tests: `-m "not slow and
# not gpu"` excludes anything needing CUDA (gpu) or the ~28GB E2B download (slow).
# (pytest.ini already defaults to this; we pass it explicitly here too so the intent
# is visible and survives even if the ini is not picked up.)
#
# Usage:  bash tests/run_tests.sh        # both envs
# Exit code is non-zero if EITHER env fails.
set -u

ML_PY=/home/cyrus/miniconda3/envs/ml/bin/python
ESM_PY=/home/cyrus/miniconda3/envs/protein-esm/bin/python

# Run from the repo root so testpaths=tests and src/ resolve regardless of CWD.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT" || exit 2

MARK='not slow and not gpu'
rc=0

echo "==================================================================="
echo "[1/2] ml env  (Gemma arms 2/3 + pure-data tests)"
echo "      $ML_PY"
echo "==================================================================="
"$ML_PY" -m pytest tests -m "$MARK" -q
rc_ml=$?
[ $rc_ml -ne 0 ] && [ $rc_ml -ne 5 ] && rc=1   # exit 5 = "no tests collected" (OK pre-tests)

echo
echo "==================================================================="
echo "[2/2] protein-esm env  (ESMC arm 1 tests)"
echo "      $ESM_PY"
echo "==================================================================="
"$ESM_PY" -m pytest tests -m "$MARK" -q
rc_esm=$?
[ $rc_esm -ne 0 ] && [ $rc_esm -ne 5 ] && rc=1

echo
echo "==================================================================="
echo "ml=$rc_ml  protein-esm=$rc_esm  (exit 5 = no tests collected yet, OK)"
[ $rc -eq 0 ] && echo "RESULT: OK" || echo "RESULT: FAIL"
echo "==================================================================="
exit $rc
