"""PyTorch inference from an SFT checkpoint (custom_voice): infer_pt.py CKPT "text" out.wav [--speaker geoff] [--dtype bf16]"""
import argparse, os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import soundfile as sf, torch
from qwen_tts import Qwen3TTSModel
ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("text"); ap.add_argument("out")
ap.add_argument("--speaker", default="geoff"); ap.add_argument("--dtype", default="bf16")
ap.add_argument("--device", default="mps"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.manual_seed(a.seed)
m = Qwen3TTSModel.from_pretrained(a.ckpt, device_map=a.device, dtype=torch.bfloat16 if a.dtype == "bf16" else torch.float32, attn_implementation="sdpa")
wavs, sr = m.generate_custom_voice(text=a.text, speaker=a.speaker, language="English")
sf.write(a.out, wavs[0], sr)
print("wrote", a.out, len(wavs[0]) / sr, "s", sr)
