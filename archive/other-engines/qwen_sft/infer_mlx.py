"""mlx-audio custom_voice inference from an SFT checkpoint (run with the .venv python):
infer_mlx.py CKPT "text" out.wav [speaker]"""
import sys, numpy as np, soundfile as sf
import mlx.core as mx
from mlx_audio.tts.utils import load_model
ckpt, text, out = sys.argv[1:4]; spk = sys.argv[4] if len(sys.argv) > 4 else "geoff"
m = load_model(ckpt); mx.random.seed(0)
a = np.concatenate([np.array(r.audio, dtype=np.float32) for r in m.generate_custom_voice(text=text, speaker=spk, language="english")])
sf.write(out, a, m.sample_rate); print("wrote", out, len(a) / m.sample_rate, "s")
