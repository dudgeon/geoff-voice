#!/bin/bash
# Detached-friendly VoxCPM2 LoRA runner (MPS). Resumes automatically from runs/<name>/ckpt/latest.
#   nohup train/run_lora.sh NAME [--manifest runs/NAME/data/train.jsonl] [--val F] [--iters N]
#         [--stop-at HH:MM] [--steps-this-run N] [--save-interval N] [--yaml F] [--no-gpu-lock] &
# Log: runs/NAME/train.log (append). Stop politely: kill -TERM <pid of python> (checkpoint is saved) or --stop-at.
# Holds the GPU lock ($GPU_LOCK, default .gpu.lock in the repo) for the whole run unless --no-gpu-lock: for a multi-hour
# run coordinate first! Base weights come from $GEOFF_VOICE_MODELS/VoxCPM2 (./setup.sh). See "Train a new version" in README.md.
set -u
ROOT="$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="${GEOFF_VOICE_MODELS:-$HOME/Library/Caches/geoff-voice/models}"
GPU_LOCK="${GPU_LOCK:-$ROOT/.gpu.lock}"
cd "$ROOT" || exit 1
NAME=${1:?run name}; shift
RUN=$ROOT/runs/$NAME; mkdir -p "$RUN"
MANIFEST=$RUN/data/train.jsonl; VAL=""; ITERS=""; STOP=""; STEPS=""; SAVE=""; LOCK=1; YAML=$ROOT/train/lora.yaml
while [ $# -gt 0 ]; do case $1 in
  --manifest) MANIFEST=$2; shift 2;; --val) VAL=$2; shift 2;; --iters) ITERS=$2; shift 2;;
  --stop-at) STOP=$2; shift 2;; --steps-this-run) STEPS=$2; shift 2;; --save-interval) SAVE=$2; shift 2;;
  --yaml) YAML=$2; shift 2;; --no-gpu-lock) LOCK=0; shift;; *) echo "unknown $1"; exit 2;; esac; done
[ -f "$MANIFEST" ] || { echo "no manifest $MANIFEST (run train/build_manifest.py)"; exit 2; }
[ -f "$MODELS/VoxCPM2/model.safetensors" ] || { echo "no VoxCPM2 in $MODELS (run ./setup.sh)"; exit 2; }
CFG=$RUN/config.yaml
"$ROOT/.venv/bin/python" -I - "$YAML" "$CFG" "$MANIFEST" "$VAL" "$RUN" "$ITERS" "$STOP" "$STEPS" "$SAVE" "$MODELS/VoxCPM2" <<'PY'
import sys, yaml
src, dst, man, val, run, iters, stop, steps, save, base = sys.argv[1:11]
c = yaml.safe_load(open(src))
c.update(pretrained_path=base, train_manifest=man, val_manifest=val or None, save_path=run + "/ckpt", tensorboard=run + "/tb")
if iters: c.update(num_iters=int(iters), max_steps=int(iters))
if stop: c["stop_at"] = stop
if steps: c["stop_after_steps"] = int(steps)
if save: c["save_interval"] = int(save)
yaml.safe_dump(c, open(dst, "w"))
PY
ARGS=(--config_path "$CFG")
if [ "$LOCK" = 1 ]; then
  until mkdir "$GPU_LOCK" 2>/dev/null; do sleep 10; done
  echo "geoff-voice train $$" > "$GPU_LOCK/owner"
  trap 'rm -f "$GPU_LOCK/owner"; rmdir "$GPU_LOCK" 2>/dev/null' EXIT
fi
echo "=== $(date) start $NAME resume_from=$( [ -d $RUN/ckpt/latest ] && cat $RUN/ckpt/latest/training_state.json || echo none ) args=${ARGS[*]}" >> "$RUN/train.log"
PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i "$ROOT/.venv/bin/python" -I "$ROOT/train/train_voxcpm_finetune.py" "${ARGS[@]}" >> "$RUN/train.log" 2>&1
RC=$?
echo "=== $(date) exit $RC" >> "$RUN/train.log"
exit $RC
