#!/usr/bin/env bash
# From a clean Phase44 worktree with a link to the existing artifacts directory.
set -euo pipefail
cd "$(dirname "$0")/.."
task="${1:-check}"
if (( $# )); then shift; fi
root="${PHASE44_ROOT:-artifacts/runs/phase44_multimode_v1}"
case "$task" in
    report) exec python -m scripts.report_phase44 "$root/winter" ;;
    check|pilot|winter|evaluate|all) ;;
    *) echo 'Usage: bash tools/run_phase44.sh {check|pilot|winter|all|evaluate|report}' >&2; exit 2 ;;
esac

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BILLIARDS_FASTFIZ_BUILD_DIR="${PHASE44_BUILD_DIR:-${TMPDIR:-/tmp}/billiards-phase44-${USER:-$(id -u)}}"
if [[ ! -f libs/fastfiz/FastFiz-0.2/FastFiz/FastFiz.cpp ]]; then
    echo 'Initialize libs/fastfiz with git submodule update --init libs/fastfiz.' >&2
    exit 1
fi
cmake -S . -B "$BILLIARDS_FASTFIZ_BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
    -DPYTHON_EXECUTABLE="$(command -v python)" -DPython_EXECUTABLE="$(command -v python)"
cmake --build "$BILLIARDS_FASTFIZ_BUILD_DIR" --parallel "${PHASE44_BUILD_JOBS:-2}"
if [[ "$task" == check || "$task" == all ]]; then
    python -m pytest -q --tb=short tests/integration/game/test_phase43_routes.py \
        tests/integration/game/test_phase44_refinement.py
    if [[ "$task" == check ]]; then exit 0; fi
fi

common=(--device "${PHASE44_DEVICE:-cpu}" --parent-root "${PHASE44_PARENT:-artifacts/runs/phase43_main_v1/proposal}")
if [[ -n "${PHASE44_WORKERS:-}" ]]; then common+=(--workers "$PHASE44_WORKERS"); fi
if [[ "$task" == pilot || "$task" == all ]]; then
    python -u -m scripts.phase44 pilot --out "$root/pilot" "${common[@]}"
    if [[ "$task" == pilot ]]; then exit 0; fi
fi
if [[ "$task" == evaluate ]]; then
    exec python -u -m scripts.phase44 evaluate "${common[@]}" "$@"
fi
python -u -m scripts.phase44 winter --out "$root/winter" "${common[@]}" "$@"
python -m scripts.report_phase44 "$root/winter"
