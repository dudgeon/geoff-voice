import json, numpy as np, soundfile as sf, mlx.core as mx
from pathlib import Path
from mlx_audio.tts.utils import load_model
L = ["The birch canoe slid on the smooth planks.","Glue the sheet to the dark blue background.","It's easy to tell the depth of a well.","These days a chicken leg is a rare dish.","Rice is often served in round bowls.","The juice of lemons makes fine punch.","The box was thrown beside the parked truck.","Four hours of steady work faced us.","Duo keeps all of my Claude Code sessions in one window.","I can see what is running and what is waiting on me.","Every project has its own terminals, folders and notes.","Pick up right where you left off."]
m = load_model(str(Path.home()/"Library/Caches/duo-video/models/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"))
out = Path("data/synthetic_f5/seg/S01")
for i, t in enumerate(L, 1):
    mx.random.seed(i)
    a = np.concatenate([np.array(r.audio, dtype=np.float32) for r in m.generate(text=t, voice="ryan", lang_code="english")])
    sf.write(out/f"S01_{i:02d}.wav", a, m.sample_rate, subtype="PCM_16")
    json.dump({"text": t, "flag": None}, open(out/f"S01_{i:02d}.json", "w"))
    print(i, len(a)/m.sample_rate, flush=True)
