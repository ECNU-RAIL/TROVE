#!/usr/bin/env bash
# check: file validation; infer: all student responses; judge: independent scoring.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE="${1:-infer}"
if [[ $# -gt 0 ]]; then shift; fi
PYTHON_BIN="${PYTHON_BIN:-python3}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_ROOT}/eval/results/TROVE}"
DATA_DIR="${DATA_DIR:-${PROJECT_ROOT}/eval}"
MODEL_ID="${MODEL_ID:-TROVE}"
API_BASE="${API_BASE:-http://127.0.0.1:8000/v1}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-8}"
JUDGE_WORKERS="${JUDGE_WORKERS:-8}"
JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-4096}"
BENCHMARKS="${BENCHMARKS:-vstar,zoombench,hrbench-4k,hrbench-8k,mme-realworld,mme-realworld-cn,mmvp,cv-bench,mmstar,pope}"
cd "$PROJECT_ROOT"
export PYTHONUNBUFFERED=1
ARGS=("$PYTHON_BIN" "${PROJECT_ROOT}/eval/run_all_evaluation.py"
  --data-dir "$DATA_DIR" --results-dir "$RESULTS_DIR" --model-id "$MODEL_ID"
  --api-base "$API_BASE" --max-tokens "$MAX_TOKENS"
  --parallel-workers "$PARALLEL_WORKERS" --benchmarks "$BENCHMARKS")
case "$STAGE" in
  check) ARGS+=(--check-only) ;;
  infer) ARGS+=(--stage infer) ;;
  judge|all)
    # Local gpt-oss-120b is served in a separate phase on port 8001.
    JUDGE_API_BASE="${JUDGE_API_BASE:-http://127.0.0.1:8001/v1}"
    JUDGE_MODEL="${JUDGE_MODEL:-gpt-oss-120b-judge}"
    ARGS+=(--stage "$STAGE"
      --judge-api-base "${JUDGE_API_BASE}"
      --judge-model "${JUDGE_MODEL}"
      --judge-workers "$JUDGE_WORKERS" --judge-max-tokens "$JUDGE_MAX_TOKENS"
      --judge-reasoning-effort "${JUDGE_REASONING_EFFORT:-low}")
    [[ "${JUDGE_DISABLE_THINKING:-0}" == 1 ]] && ARGS+=(--judge-disable-thinking)
    ;;
  *) echo "Usage: bash scripts/evaluate_all.sh [check|infer|judge|all] [extra runner arguments]" >&2; exit 2 ;;
esac
ARGS+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${ARGS[@]}"; printf '\n'
  exit 0
fi
mkdir -p "$RESULTS_DIR/logs"
"${ARGS[@]}" 2>&1 | tee "$RESULTS_DIR/logs/${STAGE}-$(date +%Y%m%d-%H%M%S).log"
