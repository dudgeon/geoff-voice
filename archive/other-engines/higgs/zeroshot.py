#!/usr/bin/env python3
"""Higgs Audio v3 TTS 4B (bf16, via mlx-audio) zero-shot voice cloning. Run with .venv-higgs:
  .venv-higgs/bin/python -I scripts/higgs/zeroshot.py --ref-wav R.wav --ref-text "..." --lines lines.json --out DIR [--seed N]
Writes DIR/<nn>.wav (01, 02, ...) and DIR/timing.json. Takes .gpu.lock while the model runs.
Licence: Boson Higgs TTS 3 Research and Non-Commercial + Creator Use Grant; credit "Boson AI's Higgs Audio"; cloning needs the speaker's consent.
"""
import argparse, json, os, resource, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/hf/higgs-tts-3-4b"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-wav", required=True); ap.add_argument("--ref-text", required=True)
    ap.add_argument("--lines", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-lock", action="store_true", help="caller already holds .gpu.lock")
    a = ap.parse_args()
    lines = json.load(open(a.lines)); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lock = ROOT / ".gpu.lock"
    if not a.no_lock:
        while True:
            try: lock.mkdir(); break
            except FileExistsError: time.sleep(10)
    try:
        import numpy as np, soundfile as sf, mlx.core as mx
        from mlx_audio.tts.utils import load_model
        t0 = time.time(); model = load_model(str(MODEL), model_type="higgs_audio_v3"); load_s = time.time() - t0
        ref = a.ref_wav
        timing = dict(model=str(MODEL.name), load_s=round(load_s, 2), seed=a.seed, lines=[])
        for i, text in enumerate(lines, 1):
            mx.random.seed(a.seed + i)
            t = time.time()
            parts = [np.array(r.audio, dtype=np.float32) for r in
                     model.generate(text=text, ref_audio=ref, ref_text=a.ref_text, seed=a.seed + i)]
            audio = np.concatenate(parts); mx.eval(mx.array(0))
            el = time.time() - t; dur = len(audio) / model.sample_rate
            sf.write(out / f"{i:02d}.wav", audio, model.sample_rate, subtype="PCM_16")
            timing["lines"].append(dict(n=i, text=text, audio_s=round(dur, 2), synth_s=round(el, 2), rtf=round(el / max(dur, 1e-6), 3)))
            print(f"{i:02d}: {dur:.2f}s audio in {el:.1f}s (RTF {el/max(dur,1e-6):.2f})", file=sys.stderr)
        timing["peak_mlx_gb"] = round(mx.get_peak_memory() / 1e9, 2)
        timing["maxrss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2)
        json.dump(timing, open(out / "timing.json", "w"), indent=2)
    finally:
        if not a.no_lock:
            try: lock.rmdir()
            except OSError: pass

if __name__ == "__main__":
    main()
