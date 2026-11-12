#!/bin/bash
# Set up geoff-voice on this Mac and test it end to end: install, speak one phrase in Geoff's voice, check it, play it.
#   bash quickstart.sh                        the default phrase
#   bash quickstart.sh "Any phrase you like."
# Works from a ZIP download with no network at all: everything it needs is in vendor/ (Python, its packages, ffmpeg and
# the models). Nothing needs installing first, not even Homebrew. The first run unpacks and checks about 8 GB, which takes
# a few minutes; later runs skip what is already in place.
set -eu
root="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"
phrase="${1:-Here is a quick test of my voice, made on this Mac from start to finish.}"
voice="voices/geoff-voxcpm2-v2"
out="$root/out/quickstart"
for d in /opt/homebrew/bin /usr/local/bin; do [ -d "$d" ] && case ":$PATH:" in *":$d:"*) ;; *) PATH="$PATH:$d" ;; esac; done
export PATH
step() { echo; echo "== $*"; }
fail() { echo; echo "quickstart: $*" >&2; exit 1; }

step "1/4 Checking this Mac"
[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || fail "this needs an Apple-silicon Mac (M1 or later)."
mem=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))
echo "  memory: ${mem} GB"
[ "$mem" -eq 0 ] || [ "$mem" -ge 24 ] || fail "speaking needs about 13 GB of GPU memory, so a 24 GB or larger Mac (this one has ${mem} GB)."
free=$(df -g "$HOME" | awk 'NR==2 {print $4}')
echo "  free disk: ${free} GB"
[ "${free:-0}" -ge 14 ] || [ -f "$HOME/Library/Caches/geoff-voice/models/VoxCPM2/.geoff-voice-revision" ] || fail "needs about 14 GB free on this disk for the unpacked models and Python packages (you can delete the ZIP once it is unzipped)."
[ -f "$voice/lora_weights.safetensors" ] && [ -f vendor/manifest.json ] || fail "this copy is incomplete (no $voice or vendor/); download the whole repository again."
echo "  everything needed is in this folder"

step "2/4 Installing from this folder (no network: nothing is downloaded)"
bash setup.sh --eval

step "3/4 Speaking in Geoff's voice, offline"
rm -rf "$out"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
bash bin/speak --voice "$voice" --text "$phrase" --out "$out" 2>&1 | grep -vE 'it/s\]|s/it\]' || true
clip="$out/L01.wav"
[ -f "$clip" ] || fail "no audio was made; the lines above say why."
echo "  wrote $clip"

step "4/4 Checking it: did it say the words, and does it sound like you?"
set +e
.venv-eval/bin/python -I tools/quickstart_check.py "$clip" "$phrase"
result=$?
set -e
echo; echo "  Playing it now (afplay \"$clip\" to hear it again)."
afplay "$clip" || true
echo
if [ $result = 0 ]; then
  echo "quickstart: done. To speak anything:  bash bin/speak --voice $voice --text \"Your words.\" --out out/"
else
  echo "quickstart: the clip didn't pass the check (above). Try again with:  bash quickstart.sh  (each run is the same seed, so"
  echo "  change the phrase, or add --seed to bin/speak), and listen to it yourself."
fi
exit $result
