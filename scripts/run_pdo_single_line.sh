#!/usr/bin/env bash
set -euo pipefail

# Portable PDO training launcher.
# Required env vars:
#   SFT_CHECKPOINT  : path to pdo_s2tt_sft.pt
#   TRAIN_MANIFEST  : path to FLEURS five-language train.jsonl
#   OUTPUT_DIR      : output directory for pdo_s2tt.pt, progress.json, and snapshots
# Optional env vars:
#   BASE_MODEL      : local Qwen3-ASR-1.7B path or HF repo id
#   NPROC_PER_NODE  : number of GPUs (default: 4; must be 4 for full recipe, 1 or 4 when SMOKE=1)
#   SMOKE           : set to 1 to pass --smoke (1 utterance per GPU, 1 update)
#   SEED            : training seed (default: 52)
#   SAVE_EVERY      : save snapshot every N rounds (default: 50)
#   MAX_ROUNDS      : optional cap on outer rounds

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

: "${SFT_CHECKPOINT:?SFT_CHECKPOINT is required}"
: "${TRAIN_MANIFEST:?TRAIN_MANIFEST is required}"
: "${OUTPUT_DIR:?OUTPUT_DIR is required}"

NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
SMOKE="${SMOKE:-0}"
SEED="${SEED:-52}"
SAVE_EVERY="${SAVE_EVERY:-50}"
MASTER_PORT="${MASTER_PORT:-29541}"

if [[ ! "$NPROC_PER_NODE" =~ ^[0-9]+$ ]]; then
  echo "ERROR: NPROC_PER_NODE must be an integer, got: $NPROC_PER_NODE" >&2
  exit 2
fi
if [[ "$SMOKE" == "1" ]]; then
  if [[ "$NPROC_PER_NODE" != "1" && "$NPROC_PER_NODE" != "4" ]]; then
    echo "ERROR: with SMOKE=1, NPROC_PER_NODE must be 1 or 4 (got $NPROC_PER_NODE)" >&2
    exit 2
  fi
else
  if [[ "$NPROC_PER_NODE" != "4" ]]; then
    echo "ERROR: the released full recipe requires exactly NPROC_PER_NODE=4 (got $NPROC_PER_NODE; set SMOKE=1 for single-GPU smoke test)" >&2
    exit 2
  fi
fi

CMD=(
  torchrun --nproc-per-node="$NPROC_PER_NODE" --master-port="$MASTER_PORT"
  scripts/train_pdo.py
  --manifest "$TRAIN_MANIFEST"
  --sft-checkpoint "$SFT_CHECKPOINT"
  --output "$OUTPUT_DIR"
  --seed "$SEED"
  --save-every-rounds "$SAVE_EVERY"
)
if [[ "$SMOKE" == "1" ]]; then
  CMD+=(--smoke)
fi
if [[ -n "${BASE_MODEL:-}" ]]; then
  CMD+=(--base-model "$BASE_MODEL")
fi
if [[ -n "${MAX_ROUNDS:-}" ]]; then
  CMD+=(--max-rounds "$MAX_ROUNDS")
fi

exec "${CMD[@]}"
