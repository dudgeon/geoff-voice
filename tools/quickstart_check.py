#!/usr/bin/env python3
"""Check one generated clip the way the eval does: does it say the words, and does it sound like Geoff?
  .venv-eval/bin/python -I tools/quickstart_check.py <clip.wav> "<the text it should say>"
WER: Parakeet's transcript against the text. SIM: ECAPA speaker similarity to the centroid of Geoff's real held-out
recordings (takes/seg/H1, H2). The v2 voice scored SIM 0.60 to 0.75 per line in its eval (eval/RESULTS.md), and real
recordings 0.85. Exit 0 when WER <= 0.15 and SIM >= 0.55, else 1. Runs offline."""
import os, sys
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
ROOT = Path(__file__).resolve().parents[1]
os.environ["PATH"] = f"{ROOT / '.bin'}:" + os.environ.get("PATH", "")   # Parakeet shells out to ffmpeg: the vendored one
sys.path.insert(0, str(ROOT / "eval"))
import json
from score import embed, centroid, cos, wer, transcribe, real_clips   # the eval's own measures

clip, text = Path(sys.argv[1]), sys.argv[2]
heard = transcribe(clip)
w = wer(text, heard)
real, _ = real_clips(json.loads((ROOT / "eval/lines.json").read_text()))
sim = cos(embed(clip), centroid([embed(c["path"]) for c in real]))
ok = (w is not None and w <= 0.15) and sim >= 0.55
print(f"  said    : {text}")
print(f"  heard   : {heard}")
print(f"  WER     : {w:.0%}  (pass at 15% or less)")
print(f"  SIM     : {sim:.3f}  (pass at 0.55 or more; your real recordings score about 0.85, the v2 voice 0.60 to 0.75)")
print(f"  result  : {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
