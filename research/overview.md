# Voice clone: research and plan

2026-10-11 · ENH-69 · private (duo-voice only)

**Recommendation:** fine-tune Qwen3-TTS 1.7B-Base with Qwen's own speaker-SFT recipe, patched for PyTorch MPS, and judge it against two zero-shot baselines (Qwen3-TTS cloning, which is today's pipeline, and VoxCPM2). If time remains, run a VoxCPM2 LoRA as the second fine-tune. Everything is Apache-2.0, so a public video is fine. One caveat: Baseten's 2026-07 write-up found that a Qwen3-TTS fine-tune did not clearly beat zero-shot cloning. The evaluation decides that, not hope.

Details and sources: `research/qwen3-tts.md (removed from the tree; in git history)`, `research/survey-a.md`, `research/survey-b.md`. Hour estimates are guesses until the smoke test measures them.

## Candidates

| Model | Weights licence | Zero-shot quality (Seed-TTS EN) | Fine-tune on this Mac | Verdict |
| --- | --- | --- | --- | --- |
| **Qwen3-TTS 1.7B-Base** (our pipeline) | Apache-2.0 | WER 1.24, SIM 0.775 | Official full SFT (`finetuning/sft_12hz.py`), CUDA/flash-attn as written. It needs sdpa, MPS and fp32 patches. Memory for full FT is roughly 15–22 GB plus activations. 0.6B-Base is the fallback. Its output is a `custom_voice` checkpoint, the same shape mlx-audio's CustomVoice path loads. | **Run 1** (est. 2.5–7 h) |
| Qwen3-TTS LoRA via mlx-tune | Apache-2.0 (mlx-tune) | same | Community MLX LoRA, r16. Untested, and it's unclear how it holds the speaker or whether mlx-audio loads it. | Spare |
| **VoxCPM2** (OpenBMB, 2B) | Apache-2.0 | WER 1.84, SIM 0.753 | Official LoRA scripts. v2.0.3 adds MPS dtype fixes, but no MPS training run is documented. It claims 5–10 min of data is enough. | **Run 2** (est. 3–6 h), plus a zero-shot comparator |
| Orpheus 3B | Apache-2.0 | n/a (no zero-shot) | LoRA via mlx-tune. It wants about 300 clips and is slow at inference. | Skip |
| Chatterbox | MIT | Leaderboard Elo about 1020 (weak source) | No official fine-tune. It watermarks every output (PerTh). | Optional zero-shot comparator |
| IndexTTS2 | bilibili licence (commercial OK below 100M MAU) | — | CUDA only, no recipe | Skip |
| StyleTTS2 | MIT, with a disclosure or consent condition | older | Official fine-tune, but on MPS it's untested and slow (4 h on 4×A100) | Skip |
| F5-TTS, Fish/OpenAudio S1, XTTS-v2, Higgs Audio | Non-commercial | see research/survey-nc.md | being checked | Back in: Duo is free OSS (Geoff, 2026-10-11) |
| Kokoro, VibeVoice | Apache/MIT | — | No cloning (VibeVoice's TTS code was pulled) | Excluded |

## Data (tonight)

About 25 min in 15 takes: T00 is the reference clip, T01–T12 are training and H1–H2 are held out. The checker converts each take to 48 kHz/24-bit WAV and measures peak, clipping, noise floor and SNR. It runs Parakeet ASR, aligns the result to the script, flags misreads and cuts the take into one clip per line. For Qwen SFT the clips are resampled to 24 kHz and kept at 3–20 s each, about 200–250 clips in all.

## Tomorrow (Mon 10:00–18:00, unattended)

1. **10:00 Qwen3-TTS 1.7B SFT.** Batch 1–2 with gradient accumulation, lr 5e-6 to 1e-5 with warmup and cosine decay, up to 10 epochs. It saves a checkpoint and evaluates each epoch. The speaker embedding is averaged over many clips; the stock script uses one. If it runs out of memory or the loss goes NaN, the script falls back to 0.6B-Base.
2. **VoxCPM2 LoRA**, after Run 1 finishes, never alongside it. It is time-boxed to stop by 17:15.
3. **17:15–18:00:** final evaluation and the page.

Each run is a detached script under `caffeinate -i`, with logs, resumable checkpoints and a hard stop at 18:00.

## Evaluation

The held-out lines are H1 (the video's S4–S6 narration) and H2. For each system:
- **Speaker similarity:** cosine similarity to Geoff's real held-out takes, with a local speaker-embedding model (WavLM-base-plus-sv or ECAPA). Geoff's real-vs-real score is the ceiling.
- **Accuracy:** Parakeet WER.
- **Listening:** A/B players on a private HTML page (real voice, zero-shot Qwen, zero-shot VoxCPM2, each fine-tune checkpoint).

## Handoff to the video

The winning voice is delivered as a new `voice` mode in the video's job JSON. For a Qwen fine-tune it's a custom-voice model path outside the repo, plus a speaker name. For zero-shot, the existing `clone` mode gets `ref_wav`/`ref_text` pointing into duo-voice. The interface is agreed with duo-v2-16, and duo-v2-16 makes the code change.
