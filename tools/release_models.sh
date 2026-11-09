#!/bin/bash
# Maintainer step, run on the Mac that has the models: publish the pinned base models as assets of a release on this
# private repository, so setup.sh can fetch them from here and nothing has to come from Hugging Face.
#   tools/release_models.sh [--models DIR]
# Release assets must be under 2 GiB, so a larger file goes up as <model>__<file>.partNN; tools/fetch_models.py rejoins
# the parts and checks the result against the sha256 in models.lock.json. Safe to run again: assets already up are kept.
set -euo pipefail
root="$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
models="${GEOFF_VOICE_MODELS:-$HOME/Library/Caches/geoff-voice/models}"
[ "${1:-}" = --models ] && models="$2"
read -r repo tag < <(python3 -I -c 'import json,sys;r=json.load(open(sys.argv[1]))["release"];print(r["repo"],r["tag"])' "$root/models.lock.json")
work="$(mktemp -d -t geoff-voice-release)"; trap 'rm -rf "$work"' EXIT
chunk=$((1900 * 1024 * 1024))

gh release view "$tag" -R "$repo" >/dev/null 2>&1 || gh release create "$tag" -R "$repo" --latest=false --title "Base models ($tag)" \
  --notes "Base models the voice needs, at the revisions pinned in models.lock.json, so setup.sh doesn't need Hugging Face. VoxCPM2: Apache-2.0, OpenBMB. ECAPA-TDNN: Apache-2.0, SpeechBrain. Parakeet TDT 0.6B v3: CC-BY-4.0, NVIDIA (MLX conversion by mlx-community). Larger files are split into .partNN; tools/fetch_models.py rejoins them."
have="$(gh release view "$tag" -R "$repo" --json assets --jq '.assets[].name')"
up() { case "$(printf '%s\n' "$have")" in *"$(basename "$1")"*) echo "  in place: $(basename "$1")" ;; *) echo "  uploading: $(basename "$1")"; gh release upload "$tag" -R "$repo" "$1" ;; esac; }

python3 -I -c 'import json,sys
for m,s in json.load(open(sys.argv[1]))["models"].items():
    for f in s["files"]: print(m,f)' "$root/models.lock.json" | while read -r model file; do
  src="$models/$model/$file"; base="${model}__${file}"
  if [ "$(stat -f %z "$src")" -ge "$chunk" ]; then
    split -b "$chunk" -a 2 -d "$src" "$work/$base.part" 2>/dev/null || split -b "$chunk" -a 2 "$src" "$work/$base.part"
    for p in "$work/$base".part*; do up "$p"; rm -f "$p"; done
  else
    cp -c "$src" "$work/$base" 2>/dev/null || cp "$src" "$work/$base"
    up "$work/$base"; rm -f "$work/$base"
  fi
done
echo "release_models: done. Check it with: $root/tools/fetch_models.py --models <empty folder> --set all"
