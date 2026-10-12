import sys, time, torch, os
sys.path.insert(0, "/Users/geoff/repos/duo-voice/scripts/qwen_sft")
from sft_12hz import SRAdamW
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
m = Qwen3TTSModel.from_pretrained("models/hf/Qwen3-TTS-12Hz-1.7B-Base", dtype=torch.bfloat16, attn_implementation="sdpa").model.to("mps")
ps = [p for n, p in m.named_parameters() if not n.startswith("speaker_encoder")]
print("params", sum(p.numel() for p in ps) / 1e9)
for name, mk in [("torch", lambda: torch.optim.AdamW(ps, lr=1e-5, foreach=True)), ("sr", lambda: SRAdamW(ps, 1e-5)), ("nosr", lambda: SRAdamW(ps, 1e-5, stochastic=False))]:
    for p in ps: p.grad = torch.randn_like(p) * 1e-3
    o = mk()
    for i in range(3):
        t = time.time(); o.step(); torch.mps.synchronize(); print(name, i, round(time.time() - t, 2), flush=True)
    for p in ps: p.grad = None
    del o; torch.mps.empty_cache()
