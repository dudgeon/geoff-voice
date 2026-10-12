#!/usr/bin/env python3
"""F5-TTS v1 inference with a fine-tuned (or base) checkpoint on MPS.
Lines JSON: ["text", ...] or [{"id":"S1-1","text":"..."}, ...]. Writes <out>/<id>.wav (24 kHz).
Run (takes .gpu.lock yourself): .venv-f5/bin/python -I scripts/f5/infer.py --ckpt runs/x/ckpts/model_last.pt \
  --ref-wav ref.wav --ref-text "..." --lines lines.json --out out/ [--no-ema] [--seed 1] [--nfe 32]
--ckpt may be omitted for the pretrained base. Fine-tune .pt files hold both EMA and raw weights; --no-ema
picks the raw ones (better for early checkpoints, since the EMA lags).
"""
import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[2]
PRE = ROOT / "models/hf/F5TTS_v1_Base/F5TTS_v1_Base"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(PRE / "model_1250000.safetensors"))
    ap.add_argument("--ref-wav", required=True)
    ap.add_argument("--ref-text", required=True)
    ap.add_argument("--lines", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nfe", type=int, default=32)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    from f5_tts.api import F5TTS
    t0 = time.time()
    tts = F5TTS(model="F5TTS_v1_Base", ckpt_file=a.ckpt, vocab_file=str(PRE / "vocab.txt"),
                use_ema=not a.no_ema, vocoder_local_path=str(ROOT / "models/hf/vocos-mel-24khz"), device=a.device)
    print(f"loaded on {tts.device} in {time.time() - t0:.1f}s", file=sys.stderr)
    lines = json.load(open(a.lines))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, ln in enumerate(lines, 1):
        lid, text = (ln["id"], ln["text"]) if isinstance(ln, dict) else (f"line{i:02d}", ln)
        t = time.time()
        wav, sr, _ = tts.infer(a.ref_wav, a.ref_text, text, nfe_step=a.nfe, speed=a.speed, seed=a.seed,
                               file_wave=str(out / f"{lid}.wav"), show_info=lambda *_: None)
        print(f"{lid}: {len(wav) / sr:.2f}s audio in {time.time() - t:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
