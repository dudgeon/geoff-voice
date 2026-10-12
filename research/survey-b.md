# Survey B: open-weights TTS to fine-tune on a Mac (M6 mini, 32 GB, MPS/MLX)

Compiled 2026-10-11. Use: one consenting speaker, public product video, so commercial use of outputs matters. Baseline: Qwen3-TTS 1.7B zero-shot.
Rule used below: "opened" means I fetched the page on 2026-10-11. Anything marked (search only) came from a search snippet and is unverified. Hour estimates are my extrapolations; no source gives timings for TTS LoRA on Mac.

## Per-model findings

**Orpheus TTS (Canopy Labs, 3B, Llama backbone, SNAC codec).** Weights and code Apache-2.0. Official recipe is `finetune/train.py` with HF Trainer, bf16 and flash_attention_2 (CUDA-oriented). README suggests LoRA works but gives no LoRA recipe. It says ~50 examples start to work and ~300 per speaker is best. README has no MLX/Mac mention, and the last dated news is May 2025. The 1B/400M/150M models are still unchecked in the checklist. Mac route: **mlx-tune** (ARahim3, Apache-2.0, 1.4k stars) has an Orpheus LoRA example. It loads `mlx-community/orpheus-3b-0.1-ft-bf16` with SNAC 24 kHz (`mlx-community/snac_24khz`). Settings: r=16, all attention and MLP projections, batch 1 x grad-accum 4, lr 2e-4, loss on audio tokens only. The example runs only 60 steps on 10 samples, and the repo gives no timings or memory figures. So yes, Orpheus can be LoRA'd on Mac, but via mlx-tune's wrapper and not stock mlx-lm. Cloning is not zero-shot; it is per-speaker finetune. Quality: a strong "emotive" model, but 3B autoregressive inference is slower than the others. Est. 20 min of data is about 200-400 clips. LoRA on 3B at batch 1 is roughly 2-5 h on M-series (unverified guess).

**Sesame CSM-1B.** Apache-2.0. The README says it is a base model not tuned to any voice, gives no finetune recipe, mentions MPS only as a device, and its last update is 2025-05-20 (Transformers support). mlx-tune and mlx-audio-train both list CSM (mlx-audio-train: "processor and loss implemented", so not finished). mlx-audio lists CSM/MisoTTS inference and cloning. Mid-tier quality; it needs context audio to keep a stable voice. I did not open csm-mlx itself.

**Microsoft VibeVoice.** MIT repo, but the VibeVoice-TTS code was removed on 2025-09-05 (opened README). Quick Try is disabled for TTS-1.5B. The surviving TTS is Realtime-0.5B (2025-12-03) with preset voices only; the README states no cloning and no TTS finetune. Fine-tune code exists only for ASR (`finetuning-asr`). **Not viable** for cloning or finetuning.

**Kokoro-82M.** Apache-2.0 (opened model card). No cloning. The card states training excluded custom voice clones, and the "voice cloning" Space is third-party. Fixed voicepacks only. It is a StyleTTS2 finetune, there is no official finetune recipe, and the card lists 59 community finetunes. mlx-audio-train lists Kokoro as "planned". Fast, but cannot reproduce a speaker. Rejected.

**Coqui XTTS-v2.** Licence is the Coqui Public Model License (confirmed on the HF card). I could not open coqui.ai/cpml (404), so the terms are from the search summary (search only): non-commercial. Treat as **not usable** for a public product video. Fine-tuning code exists in the idiap fork (opened; MPL-2.0 code, maintained). Excluded on licence.

**Qwen3-TTS (baseline context).** Apache-2.0. 1.7B-Base zero-shot: Seed-TTS EN WER 1.24, multilingual EN SIM 0.775 (opened HF card). Card gives no finetune recipe. Community LoRA exists: **mlx-audio-train** (akashicMarga; no licence stated in the repo, 77 commits, undated). It supports Qwen3-TTS 0.6B and 1.7B LoRA/QLoRA, with a "speaker cloning" recipe: rank 16, 3 epochs, effective batch 16, and a step that bakes the speaker embedding. mlx-tune also lists Qwen3-TTS. No timings given anywhere. Estimated 1-3 h for 20 min of data on 0.6B or 1.7B (guess). This is the lowest-risk fine-tune path because the base is the baseline we already use.

**VoxCPM2 (OpenBMB, 2B, MiniCPM-4 backbone).** Apache-2.0 for weights and code (opened). Seed-TTS-eval EN WER 1.84, SIM 75.3; Minimax-MLS EN SIM 85.4. It has official LoRA and full finetune scripts (`scripts/train_voxcpm_finetune.py`, `voxcpm_finetune_lora.yaml`, plus a WebUI) and claims 5-10 min of audio is enough. v2.0.3 (11 May) added `voxcpm validate`, ref_audio during finetune, and MPS dtype fixes: "promoting low-precision dtypes to float32" by default, and explicit `--device`. The README's install section lists CUDA >=12, and I found no documented tested LoRA run on MPS. mlx-audio has VoxCPM2 inference, but no MLX training. Risk: MPS training may hit op gaps or run slow in fp32. Estimated 3-6 h for LoRA at 20 min of data on MPS (guess). Best official recipe with a permissive licence.

**Higgs Audio v3 (Boson, 4B, 2026-06-04).** Research and non-commercial licence (search: HF card and README summaries; direct HF fetch 401). It has a "Creator Use Grant" for monetised videos with credit to Boson, but I did not read the grant text, and it bans cloning without consent. Excluded unless the grant is read and accepted. v2 weights are likewise reported non-commercial (search only).

**CosyVoice 3 (0.5B, Fun-CosyVoice3-0.5B-2512).** Apache-2.0 (opened). Seed-TTS-style: EN WER 2.24, SS 71.8; the RL variant has EN WER 1.68, SS 69.5. Training and inference scripts released December 2025 (`examples/libritts`). README is Linux/Conda oriented with no macOS mention, so MPS is untested. Moderate fit.

**MOSS-TTS (OpenMOSS).** Apache-2.0 (opened). Flagship is 8B; MossTTSLocal is 1.7B with EN SIM 73.28 and WER 1.93. Zero-shot cloning, including continuation cloning with prefix audio and transcript. No finetune recipe on the card. mlx-audio has MOSS-TTS inference. Useful as a zero-shot comparator, not a finetune target.

**Chatterbox (Resemble AI).** MIT (opened). Variants: Multilingual V3 0.5B, Turbo 350M, Nano 110M. Mac example in the repo. Every output carries a Perth watermark. Fine-tuning is not documented in the README (community tools exist, unchecked). Reported about 1020-1026 Elo on Artificial Analysis (search only, listicle from October 2026). Zero-shot only for our purposes.

**NeuTTS Air (Neuphonic).** Apache-2.0 (search only), GGML, 3-15 s reference, Perth watermark, no finetune info found. **Kani-TTS, Soprano, Dia2, Kyutai TTS, Fish S2, Step-Audio-EditX, Zonos, MegaTTS3, Llasa, Marvis:** not verified. Search returned nothing on the first four. Fish S2 Pro is reported non-commercial and Voxtral TTS CC BY-NC (search only). mlx-audio's README lists Dia, OuteTTS, Spark, Soprano, MOSS-TTS, Voxtral TTS, and Higgs v2/v3 as supported inference models.

## Apple-Silicon fine-tuning tooling (state)
- mlx-audio (Blaizzy): inference only. Training proposal #619 is an RFC with one comment, dated June 2026 (opened). Not integrated.
- mlx-tune: Orpheus, OuteTTS, Spark, CSM, Qwen3-TTS. API is Unsloth-style, batch size 1 for audio, and no TTS benchmarks (opened).
- mlx-audio-train: Qwen3-TTS (working), CSM (partial), Parler (per #619 comment). Early-stage, licence unstated.
- stock mlx-lm LoRA on Orpheus: not documented anywhere I found; the SNAC token pipeline and loss masking would need custom code, which is why mlx-tune exists.

## Ranked top 4 for our use (commercial output, Mac, 8 h window)

| Rank | Model | Licence | Quality evidence | Mac fine-tune path | Verdict |
|---|---|---|---|---|---|
| 1 | Qwen3-TTS 1.7B + LoRA speaker-bake (mlx-audio-train or mlx-tune) | Apache-2.0 | Seed EN WER 1.24, SIM 0.775 (already our baseline) | MLX LoRA exists, speaker recipe r16/3 epochs, no timings | Safest improvement over zero-shot; same codec and model family; est. 1-3 h |
| 2 | VoxCPM2 + official LoRA | Apache-2.0 | EN WER 1.84, SIM 75.3 (Seed); MLS EN SIM 85.4 | Official scripts, MPS dtype fixes in v2.0.3, but untested on MPS in docs | Best official recipe; worth a time-boxed MPS trial; est. 3-6 h |
| 3 | Orpheus 3B + LoRA via mlx-tune | Apache-2.0 | MOS ~4.4 in one blog (weak source) | mlx-tune example with SNAC; no timings | Expressive, but heavier and indirect; est. 2-5 h; needs ~300 clips |
| 4 | CosyVoice 3 0.5B (zero-shot, or train via its scripts) | Apache-2.0 | EN WER 2.24 / SS 71.8 (RL 1.68 / 69.5) | Linux/CUDA scripts, no Mac path | Zero-shot comparator only; MOSS-TTS 1.7B is a similar fallback |

Excluded for licence: XTTS-v2 (CPML), Higgs Audio v2/v3 (non-commercial, creator-grant caveat), Fish S2, Voxtral TTS. Excluded for capability: Kokoro (no cloning), VibeVoice-TTS (code pulled; no cloning/finetune). Chatterbox (MIT, watermarked) is a reasonable zero-shot extra but not a finetune target.

Recommended 8 h plan: run Qwen3-TTS LoRA first (short), then the VoxCPM2 LoRA trial, and score both against baseline zero-shot with the same held-out lines. Check the mlx-audio-train repo has no licence statement before relying on it.

## Sources opened (all 2026-10-11)
- https://github.com/canopyai/Orpheus-TTS
- https://github.com/canopyai/Orpheus-TTS/blob/main/finetune/train.py
- https://github.com/Blaizzy/mlx-audio
- https://github.com/Blaizzy/mlx-audio/discussions/619
- https://github.com/microsoft/VibeVoice
- https://github.com/SesameAILabs/csm
- https://github.com/idiap/coqui-ai-TTS
- https://huggingface.co/coqui/XTTS-v2
- https://huggingface.co/hexgrad/Kokoro-82M
- https://github.com/ARahim3/mlx-tune
- https://github.com/ARahim3/mlx-tune/blob/main/examples/12_orpheus_tts_finetuning.py
- https://github.com/akashicMarga/mlx-audio-train
- https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base
- https://github.com/OpenBMB/VoxCPM
- https://github.com/OpenBMB/VoxCPM/releases
- https://huggingface.co/OpenMOSS-Team/MOSS-TTS
- https://github.com/FunAudioLLM/CosyVoice
- https://github.com/resemble-ai/chatterbox
- https://presenc.ai/research/best-open-weight-text-to-speech-models-2026 (May 2026; MOS table only, old/blog data)
Failed to open: https://coqui.ai/cpml (404), https://huggingface.co/bosonai/higgs-audio-v3 (401).
Search-only (not opened): Higgs v3 licence summary (huggingface.co/bosonai/higgs-audio-v3-tts-4b, creativeainews.com), listicles on Chatterbox/Fish/Voxtral licences (e.g. localaimaster.com, pinggy.io), NeuTTS Air (replicate.com/lucataco/neutts-air).
