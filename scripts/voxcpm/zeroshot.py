#!/usr/bin/env python3
"""VoxCPM2 zero-shot cloning (and LoRA inference) on MPS. Local only; no denoiser.
Run: .venv-voxcpm/bin/python -I scripts/voxcpm/zeroshot.py --ref-wav R.wav --ref-text "..." \
       --lines lines.json|'["a","b"]' --out DIR [--lora runs/NAME/ckpt/latest] [--mode ultimate|reference]
Modes: ultimate = prompt audio+text continuation AND isolated reference (best similarity);
       reference = isolated reference only (ref text unused).
Acquire the GPU lock yourself (mkdir .gpu.lock) around this script.
Env: VOXCPM_MPS_DTYPE=float32|bfloat16|float16 overrides the fp32 default on MPS."""
import argparse, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/hf/VoxCPM2"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-wav", required=True)
    ap.add_argument("--ref-text", default="")
    ap.add_argument("--lines", required=True, help="JSON list, JSON file (list of str or {id,text}), or text file one per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["ultimate", "reference"], default="ultimate")
    ap.add_argument("--lora", default="", help="LoRA checkpoint dir (lora_weights.safetensors + lora_config.json)")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=10, help="diffusion timesteps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=1200)
    ap.add_argument("--compile", action="store_true", help="torch.compile (optimize=True); off by default")
    a = ap.parse_args()

    import numpy as np, soundfile as sf, torch
    from voxcpm import VoxCPM

    raw = a.lines
    if raw.lstrip().startswith("["): items = json.loads(raw)
    elif Path(raw).suffix == ".json": items = json.load(open(raw))
    else: items = [l.strip() for l in open(raw) if l.strip()]
    lines = [(it.get("id", f"L{i+1:02d}"), it["text"]) if isinstance(it, dict) else (f"L{i+1:02d}", it) for i, it in enumerate(items)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    kw = {}
    if a.lora:
        info = json.load(open(Path(a.lora) / "lora_config.json"))
        from voxcpm.model.voxcpm2 import LoRAConfig
        kw = dict(lora_config=LoRAConfig(**info["lora_config"]), lora_weights_path=str(a.lora))
    t = time.time()
    m = VoxCPM.from_pretrained(str(MODEL), load_denoiser=False, optimize=a.compile, device=a.device, local_files_only=True, **kw)
    load_s = time.time() - t
    sr = m.tts_model.sample_rate
    print(f"loaded in {load_s:.1f}s, out sr {sr}, dtype {m.tts_model.config.dtype}", file=sys.stderr)
    gen = dict(reference_wav_path=a.ref_wav, cfg_value=a.cfg, inference_timesteps=a.steps, max_len=a.max_len)
    if a.mode == "ultimate" and a.ref_text:
        gen.update(prompt_wav_path=a.ref_wav, prompt_text=a.ref_text)
    rows = []
    for i, (lid, text) in enumerate(lines):
        torch.manual_seed(a.seed + i)
        t = time.time()
        wav = m.generate(text=text, **gen)
        if a.device == "mps": torch.mps.synchronize()
        dt = time.time() - t
        dur = len(wav) / sr
        sf.write(out / f"{lid}.wav", np.asarray(wav, dtype=np.float32), sr, subtype="PCM_16")
        rows.append(dict(id=lid, text=text, duration_s=round(dur, 3), synth_s=round(dt, 2), rtf=round(dt / max(dur, 1e-6), 3)))
        print(f"{lid}: {dur:.2f}s audio in {dt:.1f}s (RTF {dt/max(dur,1e-6):.2f})", file=sys.stderr)
    peak = torch.mps.driver_allocated_memory() / 2**30 if a.device == "mps" else 0
    summary = dict(sr=sr, load_s=round(load_s, 1), dtype=m.tts_model.config.dtype, lora=a.lora or None, mode=a.mode,
                   mps_driver_gib=round(peak, 2), lines=rows)
    json.dump(summary, open(out / "timing.json", "w"), indent=2)

if __name__ == "__main__":
    main()
