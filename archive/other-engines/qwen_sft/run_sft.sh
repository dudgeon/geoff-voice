#!/bin/bash
# Detached-friendly SFT runner.  nohup scripts/qwen_sft/run_sft.sh NAME [--stop-at 17:30] [--max-minutes N] [sft_12hz.py args...] &
# Writes runs/NAME/train.log (stdout/stderr) and runs/NAME/out/train.jsonl (JSON-lines metrics). Resumes from
# runs/NAME/out/latest automatically if it exists. Holds the GPU lock for the whole run.
# Env: MODEL (default models/hf/Qwen3-TTS-12Hz-1.7B-Base), DATA (default data/qwen_train_codes.jsonl).
set -u
ROOT=/Users/geoff/repos/duo-voice
cd "$ROOT" || exit 1
NAME=${1:?usage: run_sft.sh NAME [--stop-at HH:MM] [sft args]}; shift
MODEL=${MODEL:-models/hf/Qwen3-TTS-12Hz-1.7B-Base}
DATA=${DATA:-data/qwen_train_codes.jsonl}
RUN=runs/$NAME; mkdir -p "$RUN"
export PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 PYTHONPATH=$ROOT/scripts/qwen_sft HF_HUB_OFFLINE=1
{
  echo "=== $(date) start $NAME args: $*"
  [ -f "$RUN/out/latest/train_state.pt" ] && echo "resuming from $RUN/out/latest"
  caffeinate -i "$ROOT/scripts/qwen_sft/gpu_lock.sh" "$ROOT/.venv-torch/bin/python" -s -P "$ROOT/scripts/qwen_sft/sft_12hz.py" \
    --init_model_path "$MODEL" --output_model_path "$RUN/out" --train_jsonl "$DATA" \
    --speaker geoff --save_every_steps "${SAVE_EVERY:-40}" --resume "$@"
} >> "$RUN/train.log" 2>&1
