#!/usr/bin/env bash
# Standalone overnight benchmark, evaluation, and counterfactual pipeline (0 Antigravity quota).
# Usage:
#   ./scripts/run_overnight_eval.sh                     # Provider Chinese (gen-proxy-sol / gpt-6-sol)
#   PROFILE=gen-deepseek-free ./scripts/run_overnight_eval.sh  # 100milionseek.top (deepseek-v4.1-flash-free)
#   PROFILE=gen-groq-qwen ./scripts/run_overnight_eval.sh      # Groq frozen generator (when quota resets)
set -euo pipefail

cd "$(dirname "$0")/.."
export UV_NO_SYNC=1

PROFILE="${PROFILE:-gen-proxy-sol}"
JUDGE_PROFILE="${JUDGE_PROFILE:-gen-groq-qwen}"
TAG="${PROFILE#gen-}"
MODE="${MODE:-dense}"

DEV_LOG="artifacts/runs/dev_sweep_proxy.jsonl"
TEST_LOG="artifacts/runs/test_sweep_${TAG}_${MODE}.jsonl"
TEST_SUM="artifacts/tables/test_benchmark_summary_${TAG}_${MODE}.json"
CF_LOG="artifacts/runs/counterfactual_${TAG}_${MODE}.jsonl"
CF_SUM="artifacts/tables/counterfactual_summary_${TAG}_${MODE}.json"
JUDGE_LOG="artifacts/runs/llm_judge_${TAG}_${MODE}.jsonl"

echo "[1/4] Finishing & evaluating dev sweep (${DEV_LOG}) on ${PROFILE}..."
while pgrep -f "perspectivetrace.cli benchmark.*dev_sweep_proxy" >/dev/null 2>&1; do
  echo "  Waiting 30s for running dev_sweep_proxy process to finish..."
  sleep 30
done
uv run --no-sync python -u -m perspectivetrace.cli benchmark \
  --split dev --repeats 1 --mode hybrid --encoder bge \
  --profile gen-proxy-sol \
  --output "${DEV_LOG}" \
  --summary-out artifacts/tables/dev_benchmark_summary_proxy.json

uv run --no-sync python -u -m perspectivetrace.cli evaluate \
  --runs "${DEV_LOG}" \
  --prefix dev_proxy_ \
  --figures-dir artifacts/figures/dev_proxy \
  --mock-nli

echo "[2/4] Running 30-query held-out test sweep (repeat 0 = 180 runs) with --mode ${MODE} --profile ${PROFILE}..."
uv run --no-sync python -u -m perspectivetrace.cli benchmark \
  --split test --repeats 1 --mode "${MODE}" --encoder bge \
  --profile "${PROFILE}" \
  --output "${TEST_LOG}" \
  --summary-out "${TEST_SUM}"

echo "[3/4] Running bootstrap CIs, T3-T5 tables, figures F2/F3/F4/F6, and cross-vendor LLM judge (${JUDGE_PROFILE})..."
uv run --no-sync python -u -m perspectivetrace.cli evaluate \
  --runs "${TEST_LOG}" \
  --prefix "test_${TAG}_${MODE}_" \
  --figures-dir "artifacts/figures/test_${TAG}_${MODE}" \
  --llm-judge --judge-profile "${JUDGE_PROFILE}" \
  --judge-out "${JUDGE_LOG}" \
  --judge-limit 60

echo "[4/4] Running Wallat counterfactual faithfulness suite across all 30 held-out queries (b1, P, a2)..."
uv run --no-sync python -u -m perspectivetrace.cli perturb \
  --runs "${TEST_LOG}" \
  --systems b1_single_pool,perspectivetrace,a2_no_provenance \
  --profile "${PROFILE}" \
  --encoder bge \
  --output "${CF_LOG}" \
  --summary-out "${CF_SUM}"

echo "DONE! All tables in artifacts/tables/ and figures in artifacts/figures/."
