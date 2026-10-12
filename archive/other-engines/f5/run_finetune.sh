#!/bin/bash
# Detached-friendly F5-TTS fine-tune. Resumes automatically from runs/<name>/ckpts/model_last.pt.
# Usage: scripts/f5/run_finetune.sh <name> <data_dir> [--stop-at HH:MM] [train.py options...]
#   nohup scripts/f5/run_finetune.sh geoff1 data/f5_geoff --max-updates 3000 --stop-at 07:00 >/dev/null 2>&1 &
# Stop early: touch runs/<name>/STOP (saves model_last.pt, then exits). Log: runs/<name>/train.log
# Takes the GPU lock (.gpu.lock) for the whole run, so other agents' MPS jobs wait.
set -u
cd /Users/geoff/repos/duo-voice || exit 1
NAME=$1; DATA=$2; shift 2
mkdir -p "runs/$NAME"; rm -f "runs/$NAME/STOP"
until mkdir .gpu.lock 2>/dev/null; do sleep 10; done
trap 'rmdir .gpu.lock 2>/dev/null' EXIT
export PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
{ echo "=== $(date) start $NAME ($(ls runs/$NAME/ckpts/model_last.pt 2>/dev/null || echo fresh))"; } >> "runs/$NAME/train.log"
caffeinate -i .venv-f5/bin/python -I scripts/f5/train.py --name "$NAME" --data "$DATA" "$@" >> "runs/$NAME/train.log" 2>&1
echo "=== $(date) exit $?" >> "runs/$NAME/train.log"
