#!/bin/bash
# Zero-shot clones of Geoff from T00 for every eval line, one model at a time under the GPU lock.
cd "$(dirname "$0")/.." || exit 1
# Historical: the 2026-10-11 zero-shot comparison. voxcpm now runs through bin/speak; fish and higgs are in archive/other-engines/ (own venvs, not set up by setup.sh).
REF=takes/seg/T00/T00_best.wav; TXT=$(cat takes/seg/T00/T00_best.txt)
until mkdir .gpu.lock 2>/dev/null; do sleep 10; done
echo "voice-clone zeroshots $$ $(date)" > .gpu.lock/owner
trap 'rm -f .gpu.lock/owner; rmdir .gpu.lock' EXIT
for m in voxcpm fish higgs; do
  out=eval/raw/$m; mkdir -p $out
  case $m in
    voxcpm) bin/speak --lora none --ref-wav $REF --ref-text "$TXT" --lines eval/lines-text.json --out $out ;;
    fish)   .venv-fish/bin/python -I archive/other-engines/fish/zeroshot.py --no-lock --ref-wav $REF --ref-text "$TXT" --lines eval/lines-text.json --out $out --seed 12 ;;
    higgs)  .venv-higgs/bin/python -I archive/other-engines/higgs/zeroshot.py --no-lock --ref-wav $REF --ref-text "$TXT" --lines eval/lines-text.json --out $out --seed 12 ;;
  esac
  echo "== $m exit $? $(date)"
done
