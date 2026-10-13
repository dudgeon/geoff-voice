# Overnight results (2026-10-12 04:00)

Data: T01–T03, 56–57 clips, 3.4 min. SIM = ECAPA cosine to the centroid of Geoff's training clips (no H1/H2 yet, so the
"ceiling" is leave-one-out real-vs-real, 0.768). WER = Parakeet. 25 lines: 13 held-out text + 12 video lines.

| system | SIM held | SIM video | WER | words/s |
|---|---|---|---|---|
| **voxcpm2-lora step 100** | **0.800** | **0.834** | 1.8% | 2.97 |
| voxcpm2-lora step 150 | 0.792 | 0.841 | 1.7% | 2.96 |
| voxcpm2-lora step 50 | 0.760 | 0.814 | 1.4% | 2.70 |
| qwen zero-shot (v7 voice) | 0.747 | 0.770 | 1.0% | 3.32 |
| voxcpm2 zero-shot | 0.695 | 0.743 | 1.1% | 3.08 |
| higgs3 zero-shot | 0.671 | 0.702 | 1.9% | 3.11 |
| fish s2 pro zero-shot | 0.658 | 0.703 | 2.2% | 3.45 |
| f5 sft 200/400/600 | 0.66–0.68 | 0.69–0.72 | ~48% | 4.91 |
| qwen sft e2/e4/e6 | 0.15–0.31 | 0.09–0.48 | 43–77% | 1.4–2.0 |
| real (ceiling) | 0.768 | – | 2.7% | 2.41 |

- Recommended: VoxCPM2 + LoRA step 100 (runs/voxcpm-lora1/ckpt/step_0000100), ref takes/seg/T00/T00_best.wav.
  SIM above the real ceiling likely means it also learned the iPhone/room tone; listen before switching.
- Qwen SFT: output runs on past EOS / garbles (e.g. 18 s for 8 words); unusable as trained (training or mlx load bug).
- F5 SFT: lines rushed and truncated (constant 4.9 words/s), likely the duration estimate from the ref text; unusable as run.
- VoxCPM2 LoRA at batch 2 x accum 8 swapped (28 GB, 46 s/step); batch 1 x accum 4 at 17.5 GB ran at 7 s/step.

**Decision (2026-10-12, DL-173):** Geoff locked in VoxCPM2 + LoRA step 100 for the video. Keep runs/voxcpm-lora1/ckpt/step_0000100. A retrain follows when he records more takes.

# v2 (2026-10-13)

Data: T01–T12, 153 clips, 10.5 min (`runs/v2/data`; T08_12 dropped, T10_03 too short). Recipe unchanged (train/lora.yaml), 400 steps,
7 s/step once the Mac had free memory (a leaking macOS service had filled swap; the first two attempts thrashed at 70–190 s/step).
SIM reference is now Geoff's real H1/H2 recordings (13 clips; leave-one-out ceiling 0.852), so these numbers are lower than
the v1 table above and only comparable within this table. Scores: `eval/scores-v2.json`.

| system | SIM held | SIM video | SIM same line | WER | words/s |
|---|---|---|---|---|---|
| v1 (step 100) | 0.649 | 0.685 | 0.619 | 1.8% | 2.97 |
| v2 step 150 | 0.659 | 0.686 | 0.626 | 1.6% | 2.86 |
| **v2 step 200** | **0.662** | 0.696 | **0.628** | **1.4%** | 2.93 |
| v2 step 250 | 0.640 | 0.699 | 0.616 | 2.0% | 2.98 |
| v2 step 300 | 0.657 | 0.697 | 0.620 | 1.7% | 2.87 |
| v2 step 400 | 0.641 | 0.706 | 0.609 | 1.7% | 2.86 |
| real (ceiling) | 0.852 | – | – | 0.0% | 2.96 |

- Picked: v2 step 200, packaged as `voices/geoff-voxcpm2-v2`. Best on held-out and same-line SIM and on WER; beats v1 on 17/25 lines. No line runs long or garbles.
- Later checkpoints drift toward the video-line style (SIM video rises to 0.706 at 400) while held-out SIM falls: more steps overfit.
- The gain over v1 is real but modest (+0.013 SIM held, −0.4 pt WER). The next lever is likely more varied data rather than more steps.

