# Qwen3-TTS fine-tuning on a 32 GB Apple Silicon Mac (research, 2026-10-11)

Sources opened (all fetched 2026-10-11; page dates in brackets where shown):
- https://github.com/QwenLM/Qwen3-TTS (Apache-2.0; model list; points to finetuning/)
- https://github.com/QwenLM/Qwen3-TTS/tree/main/finetuning (README, dataset.py, prepare_data.py, sft_12hz.py)
- https://raw.githubusercontent.com/QwenLM/Qwen3-TTS/main/finetuning/sft_12hz.py
- https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base (licence apache-2.0; arXiv 2601.15621, Jan 2026)
- https://www.baseten.co/blog/fine-tuning-qwen3-tts-for-high-quality-voice-cloning/ [2026-07-31]
- https://github.com/sruckh/Qwen3-TTS-finetune (CUDA wrapper around the official recipe)
- https://github.com/ARahim3/mlx-tune and https://raw.githubusercontent.com/ARahim3/mlx-tune/main/examples/20_qwen3_tts_finetuning.py
- https://github.com/Blaizzy/mlx-audio (MIT), its issue search page https://github.com/Blaizzy/mlx-audio/issues?q=qwen3-tts+fine-tune+OR+finetune+OR+lora+OR+training, and https://raw.githubusercontent.com/Blaizzy/mlx-audio/main/mlx_audio/tts/models/qwen3_tts/qwen3_tts.py (only first ~100k chars read)
- Local: /Users/geoff/repos/duo-v2/video/voice/{tts.py,models.lock.json,requirements.txt}; config.json and README.md of the three cached models in ~/Library/Caches/duo-video/models/ (config only, no code run).
- Web-search result lists (not opened as pages): mintlify.com/QwenLM/Qwen3-TTS/advanced/fine-tuning, a CSDN post on OOM at batch 32 on 8 GB (CUDA), mybyways.com Qwen3-TTS-with-mlx-audio. Treat their claims as unverified.

## 1. Official recipe (QwenLM/Qwen3-TTS `finetuning/`)
- Files: `README.md`, `dataset.py`, `prepare_data.py`, `sft_12hz.py`. Single-speaker only (multi-speaker "planned"). No LoRA: it is full-parameter SFT.
- Starts from `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (README title also names 0.6B-Base); tokenizer `Qwen/Qwen3-TTS-Tokenizer-12Hz`. Install `pip install qwen-tts`.
- Data: JSONL, one object per line: `audio` (target wav), `text` (transcript), `ref_audio` (speaker reference wav). README: "strongly recommended" to use the SAME ref_audio for every row.
- Step 1 `prepare_data.py --device cuda:0 --tokenizer_model_path Qwen/Qwen3-TTS-Tokenizer-12Hz --input_jsonl train_raw.jsonl --output_jsonl train_with_codes.jsonl` adds `audio_codes` (16 codebooks at 12.5 Hz).
- Step 2 `sft_12hz.py --init_model_path Qwen/Qwen3-TTS-12Hz-1.7B-Base --output_model_path output --train_jsonl train_with_codes.jsonl --batch_size 32 --lr 2e-6 --num_epochs 10 --speaker_name speaker_test`. The one-click script uses batch 2, lr 2e-5, 3 epochs. Script defaults: AdamW, wd 0.01, no LR scheduler, grad accumulation 4, clip 1.0, bf16 mixed precision via Accelerate, `flash_attention_2`. Loss = talker codec-0 loss + 0.3 x sub-talker (code predictor) loss. Everything in the model is in the optimiser; speaker encoder output is detached (effectively frozen).
- Output: `output/checkpoint-epoch-N` = a full `custom_voice` checkpoint: the speaker embedding (from the first batch's ref audio) is written into row 3000 of `talker.model.codec_embedding.weight`, config gets `spk_id: {name: 3000}`, `tts_model_type: "custom_voice"`, speaker_encoder keys stripped. Inference: `Qwen3TTSModel.from_pretrained(..., attn_implementation="flash_attention_2")` then `generate_custom_voice(text, speaker=...)`.
- Hardware: README states none; examples assume `cuda:0`, bf16, flash-attn 2. Community wrapper says ~16 GB VRAM for the 1.7B.
- Data amount: no official figure. Wrapper: 10-100 clips of 5-30 s work. Baseten: 1.5 h (800 clips) of LJ Speech, 1 H100, ~1 h for 8 epochs; lr above 1e-5 "tends to degrade speaker quality on small datasets"; use warmup + cosine decay; use a centroid speaker embedding averaged over ~64 clips (the stock script uses just the first sample's embedding, a weakness). Their finding: FT did NOT clearly beat zero-shot ICL cloning on similarity/MOS; it gained naturalness/expressiveness and removes the need for a ref clip at inference, with gains growing past a few hours of data.

## 2. Running it on Apple Silicon (PyTorch MPS)
Not documented or supported by Qwen; nothing found claiming it works. Expected blockers (my analysis, untested):
- `flash_attention_2` is CUDA-only: use `attn_implementation="sdpa"` or "eager" (edit script; the wrapper repo falls back to eager the same way).
- Accelerate bf16 mixed precision: bf16 on MPS needs recent macOS/PyTorch (works on M-series, with patchy op coverage); set `PYTORCH_ENABLE_MPS_FALLBACK=1`. Hard-coded `cuda:0` in prepare_data.py/inference needs changing.
- Audio tokenizer encoder (12 Hz, Mimi-style conv/transformer) is used only in prepare_data (one pass, can run on CPU); decode isn't needed for training. Likely OK on CPU.
- `qwen-tts` pins (transformers 4.57.x per config) are fine on Mac; flash-attn/sox/WhisperX extras are not needed.
- Memory, full FT 1.7B (config: talker 28 layers, hidden 2048 + 5-layer code predictor; the bf16 checkpoint dir is 4.2 GB): weights ~3.5-4 GB + grads ~3.5-4 GB + AdamW states ~7 GB (bf16 moments) to ~14 GB (fp32) = roughly 15-22 GB before activations. Batch 1-2 with short clips and gradient checkpointing might squeeze in 32 GB (macOS + other apps take 4-6 GB); risky, and swap would make it crawl. LoRA would need only a few GB beyond weights.
- 0.6B exists: `Qwen3-TTS-12Hz-0.6B-Base` and `-CustomVoice` (no instruction control). Full FT of 0.6B ~6-8 GB total: comfortable on MPS. Quality is lower than 1.7B.

## 3. MLX side
- mlx-audio (Blaizzy, MIT): inference only. README documents no training/LoRA for TTS; issue search shows only #346 "Finetuning" (open, Dec 2025, 1 comment), unrelated training issues, an ACE-Step LoRA PR (#498) and a Mega-ASR LoRA-switching PR (#740, merged May 2026); a "SFT scaffold" PR (#800) was closed unmerged Jun 2026. No Qwen3-TTS training in mlx-audio.
- Community: **mlx-tune** (ARahim3, "Unsloth-compatible" on MLX, v0.6.0 seen) lists Qwen3-TTS TTS fine-tuning as stable, with `examples/20_qwen3_tts_finetuning.py`: loads `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16` (note: VoiceDesign, not Base), LoRA r=16/alpha=16 on q,k,v,o,gate,up,down of the 28-layer talker (code predictor unclear), lr 2e-4, batch 1 x grad-accum 4, 60 steps demo on 10 Elise clips at 24 kHz; saves adapters, `save_pretrained_merged()` for 16-bit merge. Audio training is batch-size-1 only; 16 GB+ recommended. Not verified by me; no evidence in what I read that the merged result loads in mlx-audio, nor how it handles speaker identity (it trains the talker on text->codes, no speaker-embedding row/custom_voice conversion described). No GitHub issues about Qwen3-TTS fine-tuning on Mac found.
- Related: mlx-audio's qwen3_tts.py builds `speaker_encoder` only for `tts_model_type == "base"`; no train code.

## 4. Licence
Qwen3-TTS repo and HF Base model card: Apache-2.0 (commercial use OK, keep notices). The mlx-community conversions carry apache-2.0 tags (local README confirms). mlx-audio is MIT, mlx-tune not checked. Not verified: per-checkpoint LICENSE files for VoiceDesign/CustomVoice (assume same). Voice-rights: we have Geoff's consent, so no issue.

## 5. Plugging a result back into mlx-audio
- mlx-audio `generate_custom_voice` requires `tts_model_type == "custom_voice"` and a speaker name in `config.talker_config.spk_id` (keys must be lowercase, lookup uses `.lower()`; a mixed-case key silently drops the speaker embedding). The speaker id is just an index into the talker codec embedding table, so the official recipe's output (row 3000 + spk_id config) is structurally what mlx-audio loads, but our cached CustomVoice config uses ids ~2861-3066 with 3072 vocab, so 3000 is in range (verify by reading the rest of qwen3_tts.py; I only read the first 100k chars, and did not read its weight `sanitize`).
- Path: PyTorch checkpoint -> convert with mlx-audio's convert script (`python -m mlx_audio.convert`, as used to make the mlx-community bf16 repos; version 0.3.0 per the local README) -> `load_model(local_dir)`; our tts.py would add a "custom" mode calling `generate_custom_voice`. Alternative with no conversion: keep the Base model and use many-clip ICL cloning, already working.
- A LoRA from mlx-tune would need merging into bf16 weights and a config edit; speaker conditioning unresolved.

## 6. Recommendation and estimate
Baseline first (cheap, today): ICL clone with Base-bf16 using 3-5 best clips as ref_audio/ref_text, A/B against the fine-tune; Baseten found FT only modestly better.
Plan for the 8 h window (10:00-18:00):
1. Prep (before the window, ~1 h): cut audio to 5-20 s clips, resample to 24 kHz (the model's rate; keep 48 kHz masters), transcripts; ~100-200 clips; pick one clean ref clip (or modify script to a centroid embedding over ~64 clips).
2. Primary: official recipe patched for MPS (sdpa/eager attention, device=mps, bf16 or fp32 fallback on op failures), starting from **1.7B-Base**, batch 1-2 + accumulation, lr 1e-5 (5e-6 safer) with warmup + cosine, 8-10 epochs, checkpoint every epoch. If 32 GB OOMs/swaps, fall back to the 0.6B-Base or freeze the code predictor/LoRA via PEFT.
3. Parallel fallback: mlx-tune LoRA on the 1.7B (MLX is native and memory-lean) but starting from Base is not what its example uses; treat as experimental.
4. Convert each epoch checkpoint, render the same 10 test lines used in /Users/geoff/repos/duo-v2/video/voice/ (asr_check.py for intelligibility), listen, choose.
Time (my estimates, no Mac benchmark exists): 20-30 min of audio is ~150-250 clips; H100 did 1.5 h x 8 epochs in ~1 h, so ours is ~1/4 the compute (~15 min on an H100). An M-series GPU at roughly 10-30x slower: ~2.5-7 h for 8-10 epochs on 1.7B full FT if it fits; 0.6B about 3x faster. Budget so one 1.7B attempt plus a short smoke test (run 20 steps today to measure s/step and peak memory) fits. Conversion + listening ~1 h.
Risks: MPS op gaps / bf16 numerics giving NaN loss (watch first 50 steps); memory pressure on 32 GB; overfitting small data (listen to early epochs; lr high degrades quality); stock script's single-sample speaker embedding; fine-tune may not beat ICL cloning; mlx-audio conversion/loading of the custom speaker row untested; any unattended run should log to file and checkpoint each epoch; keep machine from sleeping (caffeinate).
