"""Speak eval lines with an SFT checkpoint (mlx-audio custom_voice), run with .venv python -I:
infer_lines.py CKPT LINES.json OUT_DIR [speaker]
LINES is a list of {id, text}; writes OUT_DIR/<id>.wav. Max tokens are capped per line (12 Hz codec) so a
missed EOS can't run away."""
import sys, time, json, os
import numpy as np, soundfile as sf
import mlx.core as mx
from mlx_audio.tts.utils import load_model
ckpt, lines, out = sys.argv[1:4]; spk = sys.argv[4] if len(sys.argv) > 4 else "geoff"
os.makedirs(out, exist_ok=True)
m = load_model(ckpt)
for ln in json.load(open(lines)):
    mx.random.seed(0); t = time.time()
    cap = int(12 * (len(ln["text"].split()) / 1.5 + 3))
    a = np.concatenate([np.array(r.audio, dtype=np.float32) for r in
                        m.generate_custom_voice(text=ln["text"], speaker=spk, language="english", max_tokens=cap)])
    sf.write(os.path.join(out, ln["id"] + ".wav"), a, m.sample_rate)
    print(f"{ln['id']}: {len(a) / m.sample_rate:.2f}s audio in {time.time() - t:.1f}s", flush=True)
