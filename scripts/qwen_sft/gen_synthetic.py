"""Smoke-test data only: synthesize 12 clips with mlx-audio CustomVoice into data/synthetic/. Run with .venv python."""
import json, os, sys
from pathlib import Path
import numpy as np, soundfile as sf
from mlx_audio.tts.utils import load_model
import mlx.core as mx
root = Path("/Users/geoff/repos/duo-voice")
out = root / "data/synthetic"; out.mkdir(parents=True, exist_ok=True)
lines = json.load(open(root / "script/takes.json"))["T01"]["lines"]
extra = ["A large size in stockings is hard to sell.", "The boy was there when the sun rose.",
         "Wipe the grease off his dirty face.", "Four hours of steady work faced us.", "The sky that morning was clear and bright blue.",
         "Hi, I'm a synthetic test voice used only for smoke testing the pipeline."]
texts = (lines + extra)[:12]
m = load_model(os.path.expanduser("~/Library/Caches/duo-video/models/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"))
rows = []
for i, t in enumerate(texts):
    mx.random.seed(i)
    a = np.concatenate([np.array(r.audio, dtype=np.float32) for r in m.generate_custom_voice(text=t, speaker="ryan", language="english")])
    p = out / f"syn_{i:02d}.wav"; sf.write(p, a, m.sample_rate, subtype="PCM_16")
    rows.append({"audio": str(p), "text": t}); print(i, len(a) / m.sample_rate, m.sample_rate, flush=True)
json.dump(rows, open(out / "index.json", "w"), indent=1)
