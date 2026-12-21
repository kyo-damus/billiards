#!/usr/bin/env bash
# Run from a Phase43 checkout. See docs/PHASE43.md for the experiment contract.
set -euo pipefail
cd "$(dirname "$0")/.."
stage="${1:-check}"
if (( $# > 0 )); then shift; fi
case "$stage" in
    check|smoke|proposal|chen|dev|test) ;;
    *) echo "Usage: bash tools/run_phase43.sh {check|smoke|proposal|chen|dev|test} [options]" >&2; exit 2 ;;
esac

# Use a dedicated native build so other checkouts can keep their existing ABI.
export BILLIARDS_FASTFIZ_BUILD_DIR="${PHASE43_BUILD_DIR:-${TMPDIR:-/tmp}/billiards-phase43-${USER:-$(id -u)}}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ ! -f libs/fastfiz/FastFiz-0.2/FastFiz/FastFiz.cpp ]]; then
    echo 'Run git submodule update --init libs/fastfiz first.' >&2
    exit 1
fi
cmake -S . -B "$BILLIARDS_FASTFIZ_BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
    -DPYTHON_EXECUTABLE="$(command -v python)" -DPython_EXECUTABLE="$(command -v python)"
cmake --build "$BILLIARDS_FASTFIZ_BUILD_DIR" --parallel "${PHASE43_BUILD_JOBS:-2}"
if [[ "$stage" == check || "$stage" == smoke ]]; then
    python -m pytest -q --tb=short \
        tests/integration/game/test_phase43_routes.py \
        tests/integration/game/test_nine_ball_native_session.py \
        tests/unit/game/test_nine_ball_{mcts_v3,physics_guard,comparison_baselines}.py \
        tests/unit/game/test_pickpocket_adapted_v0.py
    if [[ "$stage" == check ]]; then exit 0; fi
fi

root="${PHASE43_ROOT:-artifacts/runs/phase43_v1}"
args=(--out "$root/$stage" --device "${PHASE43_DEVICE:-cpu}" --workers "${PHASE43_WORKERS:-1}")
if [[ "$stage" == dev || "$stage" == test ]]; then
    proposal="${PHASE43_MODEL:-$root/proposal/proposal/round_003/model.pt}"
    chen="${PHASE43_CHEN:-$root/chen/chen/round_003/model.pt}"
    args+=(--proposal "$proposal" --chen "$chen" --partition "$stage"
           --modes greedy uniform direct unguarded assisted pickpocket chen)
    stage=evaluate
fi
exec python -u -m scripts.phase43 "$stage" "${args[@]}" "$@"
