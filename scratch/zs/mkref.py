import sys, time, soundfile as sf, numpy as np
from pathlib import Path
import mlx.core as mx
from mlx_audio.tts.utils import load_model
m = load_model(str(Path.home()/"Library/Caches/duo-video/models/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"))
print(m.get_supported_speakers() if hasattr(m,"get_supported_speakers") else "")
text = "Duo keeps every Claude session in one place, so I can see which ones are working and which are waiting for me, and jump straight back into any of them."
mx.random.seed(3)
parts=[np.array(r.audio,dtype=np.float32) for r in m.generate(text=text,voice="ryan",lang_code="english")]
a=np.concatenate(parts); sf.write(sys.argv[1],a,m.sample_rate); print(len(a)/m.sample_rate)
open(sys.argv[1]+".txt","w").write(text)
