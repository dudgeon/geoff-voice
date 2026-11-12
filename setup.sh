#!/bin/bash
# Set up geoff-voice on this Mac. Everything it needs is in this folder (vendor/): a standalone Python 3.12, every Python
# package as a wheel, ffmpeg, and the three base models. Setup puts them back together and checks each against the
# sha256 in vendor/manifest.json. It uses no network: no Hugging Face, no PyPI, no Homebrew, no GitHub.
#   ./setup.sh                 speak: Python, .venv, and VoxCPM2 in $GEOFF_VOICE_MODELS
#   ./setup.sh --eval          also the speech check and the scorer: .venv-eval, Parakeet ASR, the ECAPA speaker model
#   ./setup.sh --download      the old way instead: uv and pip from PyPI, models from a GitHub release (--hugging-face:
#                              from Hugging Face; --from DIR: clone models already on this Mac). Needs uv and the network.
# Idempotent: a finished step is skipped. Models go to ${GEOFF_VOICE_MODELS:-~/Library/Caches/geoff-voice/models}.
set -eu
root="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
models="${GEOFF_VOICE_MODELS:-$HOME/Library/Caches/geoff-voice/models}"
eval_too=0; download=0; hf=(); from="${GEOFF_VOICE_MODELS_FROM:-}"
while [ $# -gt 0 ]; do case $1 in
  --eval) eval_too=1; shift;;
  --download) download=1; shift;;
  --hugging-face) download=1; hf=(--hugging-face); shift;;
  --from) download=1; from="${2:?--from needs a folder}"; shift 2;;
  -h|--help) sed -n 2,9p "$0" | sed 's/^# \{0,1\}//'; exit 0;;
  *) echo "setup: unknown option $1 (see ./setup.sh --help)" >&2; exit 2;; esac; done
[ "$(uname -m)" = arm64 ] || echo "setup: warning: this is not Apple silicon; speak uses the MPS GPU and won't work here" >&2

if [ $download = 0 ]; then
  [ -f "$root/vendor/manifest.json" ] || { echo "setup: vendor/ is missing, so this copy can't set up offline. Download the whole repository again." >&2; exit 2; }
  py="$root/.python/bin/python3"

  # A ZIP unpacked by macOS marks every file as downloaded ("quarantined"); macOS then refuses to run the vendored Python
  # and ffmpeg, which aren't signed by a known developer. Clear that mark on this folder only.
  xattr -dr com.apple.quarantine "$root" 2>/dev/null || true

  # 1. Python: join its parts, check with shasum (no Python exists yet to read the manifest), unpack into .python/.
  archive="$(awk '{print $2}' "$root/vendor/python/SHA256SUMS")"
  want="$(awk '{print $1}' "$root/vendor/python/SHA256SUMS")"
  if [ "$(cat "$root/.python/.sha256" 2>/dev/null)" = "$want" ] && [ -x "$py" ]; then
    echo "python: in place ($("$py" -V))"
  else
    echo "python: unpacking $archive"
    tmp="$root/.python-unpack"; rm -rf "$tmp" "$root/.python"; mkdir -p "$tmp"
    if [ -f "$root/vendor/python/$archive" ]; then cp "$root/vendor/python/$archive" "$tmp/$archive"
    else cat "$root/vendor/python/$archive".part-* > "$tmp/$archive"; fi
    (cd "$tmp" && echo "$want  $archive" | shasum -a 256 -c -s) || { echo "setup: the vendored Python doesn't match its checksum; download the repository again." >&2; exit 2; }
    tar -xzf "$tmp/$archive" -C "$tmp"
    mv "$tmp/python" "$root/.python"; rm -rf "$tmp"
    xattr -dr com.apple.quarantine "$root/.python" 2>/dev/null || true
    echo "$want" > "$root/.python/.sha256"
    echo "python: ready ($("$py" -V))"
  fi

  # 2. Wheels, ffmpeg and models, each checked against vendor/manifest.json.
  "$py" -I "$root/tools/assemble.py" --models "$models"

  # 3. The Python environments, from the wheels only (pip --no-index: it never looks at PyPI).
  venv() {  # venv <dir> <requirements file>: (re)made when its requirements change or it was made from another Python
    local dir="$root/$1" req="$root/$2" want have=""
    want="$(shasum -a 256 "$req" | cut -d' ' -f1)-vendored"
    [ -f "$dir/.requirements.sha256" ] && have="$(cat "$dir/.requirements.sha256")"
    if [ "$want" = "$have" ] && [ -x "$dir/bin/python" ] && grep -q "^home = $root/.python/bin\$" "$dir/pyvenv.cfg" 2>/dev/null; then
      echo "$1: up to date"; return; fi
    echo "$1: installing from vendor/ (no network)"
    rm -rf "$dir"
    "$py" -m venv "$dir"
    PIP_DISABLE_PIP_VERSION_CHECK=1 "$dir/bin/python" -m pip install -q --no-index --find-links "$root/.vendor/wheels" -r "$req"
    echo "$want" > "$dir/.requirements.sha256"
    echo "$1: ready"
  }
  venv .venv requirements/voxcpm.txt
  [ "$eval_too" = 1 ] && venv .venv-eval requirements/eval.txt
  echo "setup: done, offline. Try: $root/bin/speak --text \"Hello, this is a test.\" --out /tmp/geoff-voice-test"
  exit 0
fi

# ---- --download: the network way (uv, PyPI, and a model release or Hugging Face) -------------------------------------------
for d in /opt/homebrew/bin /usr/local/bin; do [ -d "$d" ] && case ":$PATH:" in *":$d:"*) ;; *) PATH="$PATH:$d" ;; esac; done
export PATH
command -v uv >/dev/null || { echo "setup: uv isn't installed (brew install uv)" >&2; exit 2; }
command -v ffmpeg >/dev/null || [ -x /opt/homebrew/bin/ffmpeg ] || echo "setup: note: ffmpeg is missing (brew install ffmpeg); --tempo and the take checker need it" >&2

venv() {  # venv <dir> <requirements file>: make or refresh a venv only when its pinned requirements changed
  local dir="$root/$1" req="$root/$2" want have=""
  want="$(shasum -a 256 "$req" | cut -d' ' -f1)"
  [ -f "$dir/.requirements.sha256" ] && have="$(cat "$dir/.requirements.sha256")"
  if [ "$want" = "$have" ] && [ -x "$dir/bin/python" ]; then echo "$1: up to date"; return; fi
  [ -x "$dir/bin/python" ] || uv venv --python 3.12 "$dir"
  uv pip install --python "$dir/bin/python" -r "$req"
  echo "$want" > "$dir/.requirements.sha256"
  echo "$1: ready"
}

venv .venv requirements/voxcpm.txt
args=(--models "$models" ${hf[@]+"${hf[@]}"}); [ -n "$from" ] && args+=(--from "$from")
"$root/.venv/bin/python" -I "$root/tools/fetch_models.py" "${args[@]}" --set voxcpm2
if [ "$eval_too" = 1 ]; then
  venv .venv-eval requirements/eval.txt
  "$root/.venv/bin/python" -I "$root/tools/fetch_models.py" "${args[@]}" --set eval
fi
echo "setup: done. Try: $root/bin/speak --text \"Hello, this is a test.\" --out /tmp/geoff-voice-test"
