#!/usr/bin/env bash
# yev3: Qwen4-35B-A3B on the Stage 1c recipe and data, the yev2 run with only the base swapped. A 200-step smoke runs
# first and the chain stops there if it fails (out of memory, slow kernels); then the Stage 1 chain (train, calibrate,
# dev evals, position bias). Run from ~/yev after setup_yev3.sh. Every step skips if its output exists: re-run to resume.
# YEV3_VARIANT=fp8 (default) trains on Qwen4-35B-A3B-FP8: the bf16 base is 113.6 GB and does not fit the 96 GB GPU for
# training. YEV3_VARIANT=bf16 trains on the bf16 base (a GPU with more memory).
set -uo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/venv/bin:$PATH"
RUNS="$HOME/runs"
case "${YEV3_VARIANT:-fp8}" in
  fp8) NAME=yev3-qwen4-35b-a3b-fp8; BASE="$HOME/models/Qwen4-35B-A3B-FP8" ;;
  bf16) NAME=yev3-qwen4-35b-a3b; BASE="$HOME/models/Qwen4-35B-A3B" ;;
  *) echo "YEV3_VARIANT must be fp8 or bf16" >&2; exit 64 ;;
esac
mkdir -p "$RUNS"
exec >> "$RUNS/$NAME-chain.log" 2>&1
ts() { date +%H:%M:%S; }

if [ -e "$RUNS/$NAME-smoke/train_summary.json" ]; then echo "=== smoke skipped (done)"; else
  echo "=== smoke start $(ts)"
  yev train --config "configs/yev3/$NAME-smoke.json" > "$RUNS/$NAME-smoke.log" 2>&1 \
    || { echo "!!! smoke failed; tail:"; tail -20 "$RUNS/$NAME-smoke.log"; exit 1; }
  echo "=== smoke done $(ts): $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print({k: d[k] for k in d if k in ("tokens_per_s", "steps", "peak_mem_gb")})' "$RUNS/$NAME-smoke/train_summary.json")"
fi

echo "=== chain start $(ts)"
STAGE1_SKIP_SMOKE=1 STAGE1_CONFIG="configs/yev3/$NAME.json" STAGE1_NAME="$NAME" STAGE1_BASE="$BASE" STAGE1_MIX=stage1c \
  bash scripts/aws/stage1_chain.sh
grep -q STAGE1_DONE "$RUNS/$NAME/chain.log" || { echo "!!! chain did not finish"; exit 1; }
echo "=== chain done $(ts)"
echo YEV3_DONE
