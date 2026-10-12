#!/bin/bash
# Voice every eval line with one system, ready for score.py:
#   eval/speak_eval.sh <system name> [bin/speak options, e.g. --lora runs/v2/ckpt/step_0000100]
# Writes eval/raw/<name>/L01.wav… and maps them to eval/out/<name>/<line id>.wav (the order of eval/lines.json).
# Hold the GPU lock first if another job shares the Mac.
set -eu
root="$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
name="${1:?usage: eval/speak_eval.sh <system name> [speak options]}"; shift
"$root/bin/speak" --lines "$root/eval/lines-text.json" --out "$root/eval/raw/$name" "$@"
"$root/.venv-eval/bin/python" -I "$root/eval/map_raw.py" "$root/eval/raw/$name" "$root/eval/out/$name" 'L{:02d}.wav'
