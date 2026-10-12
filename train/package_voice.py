#!/usr/bin/env python3
"""Package a trained LoRA checkpoint as a voice folder bin/speak can use.
  .venv/bin/python -I train/package_voice.py runs/NAME/ckpt/step_0000100 --name geoff-voxcpm2-v2 [--version 2]
Copies lora_weights.safetensors and lora_config.json (not the optimizer), and the reference clip and its text from the
current voice (or --from-voice), and writes voice.json. Edit its "trained" and "eval" blocks by hand afterwards, and add a row
to CHANGELOG.md. The base_model path the trainer wrote into lora_config.json is replaced: it is machine-local."""
import argparse, json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "models.lock.json").read_text())["models"]["VoxCPM2"]

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--name", required=True)
ap.add_argument("--version", type=int, default=1)
ap.add_argument("--from-voice", default=str(ROOT / "voices/geoff-voxcpm2"), help="voice folder to take the reference clip from")
a = ap.parse_args()
ckpt, src = Path(a.ckpt), Path(a.from_voice)
dst = ROOT / "voices" / a.name
dst.mkdir(parents=True, exist_ok=False)
shutil.copy(ckpt / "lora_weights.safetensors", dst)
cfg = json.loads((ckpt / "lora_config.json").read_text())
cfg["base_model"] = f"{LOCK['hf_repo']}@{LOCK['revision']}"
cfg["_note"] = "base_model is informational: the base weights are found at run time in $GEOFF_VOICE_MODELS/VoxCPM2"
(dst / "lora_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
old = json.loads((src / "voice.json").read_text())
for f in (old["ref_wav"], old["ref_text_file"]):
    shutil.copy(src / f, dst / f)
card = {"name": a.name, "version": a.version, "engine": "voxcpm2", "description": "", "base": old["base"], "lora": ".",
        "ref_wav": old["ref_wav"], "ref_text_file": old["ref_text_file"], "seed": old.get("seed", 0), "tempo": old.get("tempo", 1),
        "trained": {"step": int(ckpt.name.split("_")[-1]) if "step_" in ckpt.name else None}, "eval": {}}
(dst / "voice.json").write_text(json.dumps(card, indent=2) + "\n")
print(f"wrote {dst}. Check lora_weights.safetensors is under 95 MB (GitHub's limit is 100), then fill in voice.json and CHANGELOG.md.")
