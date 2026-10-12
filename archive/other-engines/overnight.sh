#!/bin/bash
# Historical: the 2026-10-11/12 overnight run (paths are the old duo-voice layout; see ../README.md). Not the narrator.
# Overnight fine-tunes, one after another, then speak + score + page. Each stage takes .gpu.lock itself.
#   nohup scripts/overnight.sh >/dev/null 2>&1 &      (log: runs/overnight.log)
# Waits for runs/GO (touch it on the director's "go") or START_AT (default 02:30), whichever first.
# Resumable: rerun it; finished stages are skipped (runs/<name>/DONE), trainers resume their own checkpoints.
set -u
ROOT=/Users/geoff/repos/duo-voice; cd "$ROOT" || exit 1
LOG=runs/overnight.log; mkdir -p runs
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
START_AT=${START_AT:-02:30}
REF=takes/seg/T00/T00_best.wav; REFTXT=$(cat takes/seg/T00/T00_best.txt)

log "waiting for runs/GO or $START_AT"
until [ -f runs/GO ] || [ "$(date +%H%M)" -ge "${START_AT/:/}" ] && [ "$(date +%H)" -lt 12 ]; do sleep 30; done
log "start ($( [ -f runs/GO ] && echo GO || echo time))"

stage() {  # name, then command
  local n=$1; shift
  if [ -f "runs/$n/DONE" ]; then log "$n already done"; return; fi
  log "$n start"; "$@"; local rc=$?
  log "$n exit $rc"; [ $rc = 0 ] && touch "runs/$n/DONE"
}

# 1. Qwen3-TTS 1.7B speaker SFT: 56 clips, 6 epochs, a checkpoint per epoch (~25 min)
SAVE_EVERY=0 stage qwen-sft1 scripts/qwen_sft/run_sft.sh qwen-sft1 --num_epochs 6 --stop-at 05:00
# 2. VoxCPM2 LoRA: 150 steps (eff. batch 16, ~40 passes over the data), save every 50
stage voxcpm-lora1 scripts/voxcpm/run_lora.sh voxcpm-lora1 --yaml scripts/voxcpm/voxcpm_lora_small.yaml --iters 150 --save-interval 50 --stop-at 06:30
# 3. F5-TTS full fine-tune: 800 updates, save every 200
stage f5-sft1 scripts/f5/run_finetune.sh f5-sft1 data/f5_geoff --batch-frames 1800 --lr 1e-5 --warmup 100 --max-updates 800 --save-every 200 --keep-last 4 --stop-at 07:30

# 4. Speak the 25 eval lines with each checkpoint (under the lock), then score and build the page
speak() {  # system name, then command; skip if done
  local s=$1; shift
  [ "$(ls eval/out/$s/*.wav 2>/dev/null | wc -l)" -ge 25 ] && return
  log "speak $s"; mkdir -p eval/out/$s
  scripts/run_locked.sh "$@" >> eval/speak.log 2>&1 || log "speak $s failed"
}
for d in runs/qwen-sft1/out/checkpoint-epoch-{1,3,5}; do
  [ -d "$d" ] && speak "qwen-sft-e$((${d##*-}+1))" env HF_HUB_OFFLINE=1 .venv/bin/python -I scripts/qwen_sft/infer_lines.py "$d" eval/lines.json "eval/out/qwen-sft-e$((${d##*-}+1))"
done
for d in runs/voxcpm-lora1/ckpt/step_*; do
  [ -d "$d" ] || continue; s=voxcpm2-lora-$(basename "$d" | sed 's/step_0*//'); raw=eval/raw/$s
  speak "$s" bash -c ".venv-voxcpm/bin/python -I scripts/voxcpm/zeroshot.py --lora '$d' --ref-wav $REF --ref-text \"\$1\" --lines eval/lines-text.json --out $raw && .venv-eval/bin/python -I scripts/eval/map_raw.py $raw eval/out/$s 'L{:02d}.wav'" _ "$REFTXT"
done
for c in runs/f5-sft1/ckpts/model_[0-9]*.pt; do
  [ -f "$c" ] || continue; s=f5-sft-$(basename "$c" .pt | sed 's/model_//')
  speak "$s" env HF_HUB_OFFLINE=1 .venv-f5/bin/python -I scripts/f5/infer.py --ckpt "$c" --ref-wav $REF --ref-text "$REFTXT" --lines eval/lines.json --out eval/out/$s
done
log "score"; scripts/run_locked.sh .venv-eval/bin/python -I scripts/eval/score.py > eval/score.log 2>&1 || log "score failed"
.venv-eval/bin/python -I scripts/eval/make_page.py >> eval/score.log 2>&1 || log "page failed"
log "all done"; touch runs/EVAL_READY
