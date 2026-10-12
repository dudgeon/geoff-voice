# Survey NC: non-commercial-licence TTS for a one-speaker YouTube video (2026-10-11)

Scope: free OSS app, no commercial plans, one consenting speaker (the Mac's owner). NC licences are acceptable; "monetisation" catches are noted. Opened = fetched 2026-10-11. WebFetch summaries are by a small model, so licence wording is second-hand; read the LICENSE before shipping. Hour estimates are mine and unsourced; no source gives TTS fine-tune timings on a Mac. Not repeated: Qwen3-TTS, VoxCPM2, Chatterbox, IndexTTS2 (see survey-a/b).

## Summary table
| Model | Licence (weights) | YouTube catch | Official fine-tune | Mac fine-tune evidence | Mac inference |
|---|---|---|---|---|---|
| F5-TTS v1 | CC-BY-NC-4.0 (code MIT) | Plain NC. Need credit. Monetisation untested; leave the video unmonetised or ask. | Yes: `accelerate launch`, `finetune_gradio.py` | Thin: MPS fallback env set by default (PR #448); issue #150 says it "ran smoothly at 24 GB and 12 GB", experimental | f5-tts-mlx: ~4 s per sample on M3 Max (README) |
| Fish S2 Pro (4B) / S1-mini | Fish Audio Research Licence; S1-mini CC-BY-NC-SA | "Research and non-commercial: fully free"; commercial needs a separate licence; page silent on YouTube monetisation | LoRA documented for S1-mini only (LLAMA part); advises against tuning RL-trained models, and S2 Pro is RL-aligned | A community MLX LoRA pipeline for S2 Pro exists (HF discussion, no timings, repo not found) | MLX conversions exist (fp16 10.2 GB, 4-bit ~2.4 GB); no RTF given |
| Higgs Audio v3 / "Higgs TTS 3" (4B) | Boson Research and Non-Commercial Licence + Creator Use Grant | Best terms for video: free, royalty-free monetisation of videos on your own channels if you credit "Boson AI's Higgs Audio". Excludes APIs, redistribution, products | No official recipe | None. Fine-tuning is allowed as a "Derivative Work" but you cannot distribute a lead-named derivative | MLX port (aufklarer): RTF 0.8-0.9, 9.3 GB bundle, own WER 0.0% roundtrip |
| XTTS-v2 | CPML, non-commercial | Coqui is defunct; no commercial licence is obtainable. Fine for NC | GPT trainer in idiap fork (recipes/ljspeech) | None found; one secondary source says XTTS hangs on MPS, so CPU only (unverified) | CPU only (same unverified claim) |
| Llasa 1B/3B/8B | CC-BY-NC-4.0 | Plain NC | Finetune guide in LLaSA_training repo (CUDA) | None | None found |
| MaskGCT | CC-BY-NC-4.0 | Plain NC | None | None | CUDA-only quickstart |
| Spark-TTS 0.5B | Code Apache-2.0; weights licence not seen | Unknown | Training code unreleased | None | none |
| Zonos, Dia | Apache-2.0 (so not NC cases) | None | None documented | Dia: GPU only; Zonos: macOS listed, no GPU path | |

## Licence detail that matters
- F5 (HF card and README): "The pre-trained models are licensed under the CC-BY-NC license", inherited from Emilia. Output use for a non-commercial video is the plain reading. CC-BY-NC needs attribution. f5-tts-mlx states no weights licence of its own.
- Fish: https://fish.audio/blog/what-we-mean-by-open-source-for-s2/ says research and non-commercial use is free and commercial use needs a licence from business@fish.audio. It does not define monetised YouTube.
- Higgs v3: the LICENSE file (HF, section II-A) grants Digital Creators a free licence to make and monetise Creator Content (podcasts, videos, audiobooks) on channels they own, with an acknowledgement in the audio or the description. Section IV(b)(ii) needs "explicit, verifiable consent" to clone a real person, and Boson may ask for consent records for public-facing use. Fine-tuned and LoRA models count as Derivative Works; outputs do not. Section IV(b)(i) bars using it to train or improve another foundation model (does not affect us).
- XTTS: https://coqui.ai/cpml 404'd earlier, and the exact "non-commercial purpose" definition was not retrieved. Search snippets say it covers the model "and its outputs" for non-commercial purposes only.

## Quality evidence
- F5-TTS (paper, arXiv 2410.06885 html v3, Seed-TTS test-en): WER 1.83-1.89, SIM-o 0.67. This is v0 Base; no v1 numbers found. Trained on ~95K h of Emilia. Compare Qwen3-TTS: WER 1.24, SIM 0.775 (survey-b), so F5 zero-shot trails the baseline on SIM.
- Fish S2 Pro (repo README): Seed-TTS-eval WER 0.99 EN / 0.54 ZH, best listed; SIM not given; best SIM in 17 of 24 MiniMax languages. Artificial Analysis lists it top open-weights (Elo ~1121, per a search summary of an undated page). S1-mini (survey-a): WER 0.011, speaker distance 0.380.
- Higgs v3 model card: WER 1.11 on one benchmark, Emergent TTS win rate 53.65%. No Seed SIM found. The MLX card's perfect roundtrip WER is the publisher's own single test.
- TTS Arena: nothing current for F5 or Higgs. Fish S2 Pro leads open weights (Breeze TTS 2, NC, may be higher as of Aug 2026).
- Fine-tuned quality: no published numbers for any model here. F5 community report (discussion #57): overtraining degrades pronunciation (clear at ~12.6k vs 126k steps); use low LR (1e-5), frequent checkpoints, and try `use_ema=False` for early checkpoints.

## Fine-tune on Apple Silicon: what is known
- F5: official path is `accelerate launch src/f5_tts/train/train.py` or the Gradio finetune UI; CSV `audio_file|text`. README assumes CUDA multi-GPU fp16. Mac signals: MPS merged Oct 2024 (PR #19), fallback env default (#448, typo fix #796); closed issues for unfold_backward missing op (#443), "Placeholder storage not allocated" (#570), "Finetune on MPS" (#150, PR #149). No firsthand timing. A clip-based dataset of 200 clips is far below community examples (12-80 h), and the best-known small-set advice is ~10 epochs, lr 5e-6 to 1e-5. Estimated 3-8 h for a few thousand steps on MPS with batch in frames ~ small; unverified. Risks: ops fallback to CPU, fp16 and EMA behaviour, MPS memory.
- Fish: LoRA r=8 alpha=16 via `fish_speech/train.py --config-name text2semantic_finetune`, with VQ-token extraction and dataset-build steps; docs target S1-mini and say nothing of Mac. The MLX route for S2 Pro (HF mlx-community discussion #4) claims it fixes the Fast-AR alignment, autotunes batch to memory, merges back into safetensors, and reports no speed. A 4B/5B model means ~10 GB weights plus activations: feasible on 32 GB but untested here.
- Higgs: no recipe, no Mac training. Skip.
- XTTS: trainer exists, no MPS evidence, probable CPU-only. Skip.

## Ranking for tomorrow
Add to the plan alongside Qwen3-TTS SFT and VoxCPM2 LoRA:
1. **F5-TTS v1 fine-tune** (time-box 3 h). Smallest model (~335M), most documented recipe, a real MPS fine-tune thread, lowest cost per failure. NC is fine here. Keep the model card's CC-BY-NC credit in the video description. Use the Gradio UI or the CLI with lr 1e-5, checkpoint every ~500 updates, and listen to checkpoints. Weak SIM zero-shot baseline, but a speaker-specific fine-tune is where F5 does well. Also use f5-tts-mlx zero-shot as a cheap comparator.
2. **Fish S2 Pro MLX LoRA only if the community repo is found and runs a smoke test within 30 min.** Highest reported quality (WER 0.99, Elo top open model) but unverified Mac training, heavy, RL-model fine-tuning warning, and monetisation is ambiguous under its licence (ask business@fish.audio if monetising). Otherwise use it as a zero-shot comparator via the mlx-community model.

Cheap zero-shot comparators (no training): Higgs v3 via the aufklarer MLX bf16 port (RTF 0.8-0.9, 9.3 GB; only one with an explicit creator-monetisation grant, so most defensible if the video is monetised; needs the acknowledgement line and consent record); Fish S2 Pro MLX 4-bit (2.4 GB); f5-tts-mlx. Skip XTTS-v2, Llasa, MaskGCT, Spark, Dia, Zonos for the plan.

Open items: Fish MLX training repo URL; F5 `finetune_gradio.py` MPS behaviour on current PyTorch; Higgs MLX licence mirrors the base (assumed).

## Sources opened (2026-10-11)
- https://github.com/SWivid/F5-TTS ; https://huggingface.co/SWivid/F5-TTS ; https://github.com/lucasnewman/f5-tts-mlx
- https://github.com/SWivid/F5-TTS/issues?q=mps ; /issues/150 ; /discussions/57 ; /blob/main/src/f5_tts/train/README.md
- https://arxiv.org/abs/2410.06885 ; https://arxiv.org/html/2410.06885v3
- https://github.com/fishaudio/fish-speech ; https://speech.fish.audio/finetune/ ; https://fish.audio/blog/what-we-mean-by-open-source-for-s2/
- https://huggingface.co/mlx-community/fish-audio-s2-pro-bf16/discussions/4 ; https://huggingface.co/aufklarer/Fish-Audio-S2-Pro-MLX-fp16
- https://huggingface.co/bosonai/higgs-audio-v3-tts-4b ; .../blob/main/LICENSE ; https://huggingface.co/aufklarer/Higgs-TTS-3-4B-MLX-bf16
- https://github.com/idiap/coqui-ai-TTS ; https://github.com/SparkAudio/Spark-TTS ; https://github.com/Zyphra/Zonos ; https://github.com/nari-labs/dia
- https://huggingface.co/HKUSTAudio/Llasa-3B ; https://huggingface.co/amphion/MaskGCT
Search only (not opened): offlinetts.com TTS Arena posts, artificialanalysis.ai leaderboard, orcarouter.ai Breeze TTS 2 post, Coqui CPML copies on HF (e.g. huggingface.co/Borcherding/XTTS-v2_CarliG LICENSE.txt), promptquorum.com best-local-tts-mac (XTTS MPS claim).

## Licence text read (2026-10-11, LICENSE files downloaded with the weights)
**Fish Audio Research License Agreement** (Last Updated March 7, 2026; majentik/fishaudio-s2-pro-MLX-4bit LICENSE.md, copy of upstream):
- II: royalty-free, revocable licence to use, reproduce, distribute and make Derivative Works "for any Research or Non-Commercial Purpose". Non-Commercial Purpose = "any purpose other than a Research Purpose that is not primarily intended for commercial advantage or monetary compensation to You or others, such as personal use (i.e., hobbyist) or evaluation and testing."
- III: Commercial Purpose = "primarily intended for or directed toward commercial advantage or monetary compensation ... (iii) any use in connection with a product or service for which You charge a fee or generate revenue, whether directly or indirectly." Needs a separate written licence (business@fish.audio). A monetised YouTube video is not named either way; leave it unmonetised or ask.
- IV(a): only if you distribute the Materials/Derivatives to a third party: include the agreement, keep the Notice text, and "prominently display 'Built with Fish Audio'" on a related site/blogpost/docs. Not triggered by publishing outputs alone, but add the credit anyway.
- IV(b): outputs must comply with the Acceptable Use Policy and law; no using outputs to create or improve a foundational generative AI model. IV(c)(iii): you own the outputs. Fine-tunes/LoRA are Derivative Works.
- Note: the quant we use is a third-party repack (its tags say licence "other"; LICENSE.md is the Fish text). The mlx-community/ekryski repos label themselves differently (ekryski says apache-2.0, which contradicts upstream; ignore it).

**Boson Higgs TTS 3 Research and Non-Commercial License Agreement** (bosonai/higgs-tts-3-4b LICENSE):
- II: royalty-free, revocable licence solely for a Research or Non-Commercial Purpose ("personal use (i.e., hobbyist projects)").
- II-A Creator Use Grant: Digital Creators may "create, reproduce, publish, distribute, and monetize Creator Content" (podcasts, videos, audiobooks, social posts) on channels they own or control, "including ad-supported ... or otherwise monetized". Single requirement: acknowledge Boson AI's Higgs Audio in the audio or in prominent text with the content (video description counts, not buried). Suggested string: "This audio was created with Boson AI's Higgs Audio — https://www.boson.ai/higgs-audio". Not covered: APIs/hosted use, redistributing the weights or Derivative Works, fine-tuning for resale/distribution.
- IV(b)(i): no using outputs to train or improve another speech/audio/language model. IV(b)(ii): cloning a real person needs "explicit, verifiable consent"; reference audio needs all rights and consents; for public-facing use keep consent records and produce them on Boson's request. IV(b)(vii): conspicuous AI-generated disclosure for public-facing synthetic audio where required by law or a reasonable listener would be misled. IV(b)(viii): do not strip watermarks/provenance signals the model emits. IV(c)(iii): you own outputs.
- Consent record for this project: the speaker is the Mac's owner and has consented; write that down somewhere dated before publishing.
