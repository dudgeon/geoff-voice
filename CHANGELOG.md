# Versions of the voice

Each version is a folder under `voices/`. Numbers are on the 25-line evaluation set (13 held-out lines, 12 Duo video lines):
speaker similarity (SIM) is the cosine of the ECAPA speaker embedding to the centroid of Geoff's real clips (his real-vs-real
ceiling is 0.768); WER is Parakeet's word error rate. See `eval/RESULTS.md` for every system and checkpoint compared.

| Voice | Version | Date | What | SIM held-out | SIM video lines | WER | Words/s |
|---|---|---|---|---|---|---|---|
| `geoff-voxcpm2` | **1** | 2026-10-12 | VoxCPM2 (`openbmb/VoxCPM2` @ 32279eff) + LoRA r32, **step 100** of a 150-step run on takes T01–T03 (57 clips, 3.4 min); reference clip T00 | **0.800** | **0.834** | 1.8% | 2.97 |

Also trained in the same run and not kept (their LoRA weights are not in this repo; re-run `train/run_lora.sh` to make them): step 50 (0.760 / 0.814), step 150 (0.792 / 0.841).

Chosen over the zero-shot Qwen clone (SIM 0.747 / 0.770) and VoxCPM2 zero-shot (0.695 / 0.743). Locked in by Geoff on 2026-10-12 (duo-v2 DL-173). SIM above the real ceiling probably means the LoRA also learned the phone's room tone.

## Next

A retrain follows when Geoff records more takes (see "Train a new version" in `README.md`). Its row goes here.
