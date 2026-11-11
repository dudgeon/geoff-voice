# Archive: not the narrator

Experiments that came before, and lost to VoxCPM2 + LoRA (`eval/RESULTS.md`). **Nothing here is used by `bin/speak` or `train/`.**
Kept for the scripts and the notes; paths inside them still point at the old `duo-voice` layout (`scripts/`, `.venv-<engine>`,
`models/hf/...`) and need adapting to run. Their weights and the 58 GB of run output are not in this repo.

| Engine | Folder | Result | Weights licence |
|---|---|---|---|
| Qwen3-TTS 1.7B full SFT | removed from the tree (in git history) | output ran past the end / garbled; unusable as trained | Apache-2.0 |
| F5-TTS SFT | `other-engines/f5/` | lines rushed and truncated | **CC-BY-NC-4.0 (non-commercial)** |
| Fish Audio S2 Pro (zero-shot) | `other-engines/fish/` | SIM 0.658 | **Fish Audio Research License (non-commercial)** |
| Higgs Audio v3 (zero-shot) | `other-engines/higgs/` | SIM 0.671 | **Boson research / non-commercial licence** |

`other-engines/overnight.sh` is the 2026-10-11/12 run that trained and scored them all. `models.lock.full.json` pins every
model they used; `PROJECT-duo-voice.md` is the old project note. The research that led here is in `../research/`.
