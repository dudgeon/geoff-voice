#!/bin/bash
# Detached-friendly VoxCPM2 LoRA runner (MPS). Resumes automatically from runs/<name>/ckpt/latest.
#   nohup scripts/voxcpm/run_lora.sh NAME [--manifest runs/NAME/data/train.jsonl] [--val F] [--iters N]
#         [--stop-at HH:MM] [--steps-this-run N] [--save-interval N] [--no-gpu-lock] &
# Log: runs/NAME/train.log (append). Stop politely: kill -TERM <pid of python> (checkpoint is saved) or --stop-at.
# Holds the shared GPU lock (.gpu.lock) for the whole run unless --no-gpu-lock: for a multi-hour run coordinate first!
set -u
ROOT=/Users/geoff/repos/duo-voice
cd "$ROOT" || exit 1
NAME=${1:?run name}; shift
RUN=$ROOT/runs/$NAME; mkdir -p "$RUN"
MANIFEST=$RUN/data/train.jsonl; VAL=""; ITERS=""; STOP=""; STEPS=""; SAVE=""; LOCK=1; YAML=$ROOT/scripts/voxcpm/voxcpm_lora.yaml
while [ $# -gt 0 ]; do case $1 in
  --manifest) MANIFEST=$2; shift 2;; --val) VAL=$2; shift 2;; --iters) ITERS=$2; shift 2;;
  --stop-at) STOP=$2; shift 2;; --steps-this-run) STEPS=$2; shift 2;; --save-interval) SAVE=$2; shift 2;;
  --yaml) YAML=$2; shift 2;; --no-gpu-lock) LOCK=0; shift;; *) echo "unknown $1"; exit 2;; esac; done
[ -f "$MANIFEST" ] || { echo "no manifest $MANIFEST (run build_manifest.py)"; exit 2; }
CFG=$RUN/config.yaml
"$ROOT/.venv-voxcpm/bin/python" -I - "$YAML" "$CFG" "$MANIFEST" "$VAL" "$RUN" "$ITERS" "$STOP" "$STEPS" "$SAVE" <<'PY'
import sys, yaml
src, dst, man, val, run, iters, stop, steps, save = sys.argv[1:10]
c = yaml.safe_load(open(src))
c.update(train_manifest=man, val_manifest=val or None, save_path=run + "/ckpt", tensorboard=run + "/tb")
if iters: c.update(num_iters=int(iters), max_steps=int(iters))
if stop: c["stop_at"] = stop
if steps: c["stop_after_steps"] = int(steps)
if save: c["save_interval"] = int(save)
yaml.safe_dump(c, open(dst, "w"))
PY
ARGS=(--config_path "$CFG")
if [ "$LOCK" = 1 ]; then
  until mkdir "$ROOT/.gpu.lock" 2>/dev/null; do sleep 10; done
  trap 'rmdir "$ROOT/.gpu.lock" 2>/dev/null' EXIT
fi
echo "=== $(date) start $NAME resume_from=$( [ -d $RUN/ckpt/latest ] && cat $RUN/ckpt/latest/training_state.json || echo none ) args=${ARGS[*]}" >> "$RUN/train.log"
PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i "$ROOT/.venv-voxcpm/bin/python" -I "$ROOT/scripts/voxcpm/train_voxcpm_finetune.py" "${ARGS[@]}" >> "$RUN/train.log" 2>&1
RC=$?
echo "=== $(date) exit $RC" >> "$RUN/train.log"
exit $RC
