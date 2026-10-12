# Survey A: open-weights TTS for a one-speaker public-video voice (2026-10-11)

Method: web fetches/searches on 2026-10-11 only. Anything not found is marked "not verified". Mac fine-tune hours are my estimates, not sourced. The sources gave no leaderboard numbers (TTS Arena, Artificial Analysis) for these models, and none for fine-tuned quality.

## Summary on licences (the deciding factor)
| Model | Code | Weights | Commercial use of outputs |
|---|---|---|---|
| F5-TTS (v1 Base, F5 Base, E2) | MIT | CC-BY-NC-4.0 (Emilia training data) | Not clearly allowed. NC weights; counsel needed. Leave out unless you retrain on your own data from scratch (impractical). |
| Fish-Speech / OpenAudio S1-mini / S2-Pro | Fish Audio Research Licence | S1-mini: CC-BY-NC-SA-4.0, gated. Repo licence: research/non-commercial | The LICENSE says "No commercial rights are granted"; commercial purposes need a written licence from Fish Audio. You own outputs, but the product use is a commercial purpose. Excluded. |
| IndexTTS2 | bilibili Model Use License | Same licence | Appears allowed. Royalty-free, no "non-commercial" clause. A separate licence is needed only above 100M MAU or RMB 1bn revenue. Outputs are "Derivative Works"; you carry legal responsibility. Chinese text prevails, PRC law. |
| Chatterbox (Original, Multilingual V3, Turbo, Nano) | MIT | MIT (repo stated MIT; not separately checked on the HF cards) | Allowed. Built-in PerTh watermark on all outputs (imperceptible; survives MP3). |
| StyleTTS2 | MIT | Pretrained: no NC clause, but a condition: disclose the speech is synthesised unless the voice owner permits cloning | Allowed. Use your own voice with consent and you are fine. |

## F5-TTS
- Quality: strong zero-shot cloning, fast flow-matching DiT. v1 Base released 2025-03-12. No SIM/WER numbers or leaderboard rank found in the fetched pages.
- Fine-tuning: official recipe (`src/f5_tts/train`, Gradio `f5-tts_finetune-gradio`). Not documented for MPS; the README says only to install stable PyTorch on Apple Silicon. Expect `PYTORCH_ENABLE_MPS_FALLBACK=1`. My estimate: 20 min of data is feasible in 2-6 h, uncertain.
- Mac inference: f5-tts-mlx (649 stars, MIT code; ~4 s for a sample on an M3 Max; weights licence not stated on the page, inherits the base-weights question). Inference only, fine-tune not documented. Not in mlx-audio's model list.
- Maturity: 15.4k stars, no GitHub releases.
- Verdict: best-documented fine-tune path, but the NC weights block a public product video.

## Fish-Speech / OpenAudio S1
- S1-mini (0.5B) Seed-TTS-Eval English: WER 0.011, CER 0.005, speaker distance 0.380. S1 (4B, proprietary): WER 0.008, distance 0.332. The distance metric is not SIM and lower is presumably better (my inference).
- The repo's flagship is now S2-Pro (4B). It claims cloning without fine-tuning and documents no LoRA or Mac support. Repo: 33k stars, no releases.
- Excluded on licence. Only a paid licence from Fish Audio would allow commercial use.

## IndexTTS2
- Autoregressive zero-shot model with strong emotion and duration control. The README now headlines IndexTTS-2.5 (2026-08-10): CV3-Eval average WER 6.75, SS 73.18. No IndexTTS2 SIM/WER figures were on the pages I saw (paper: arXiv 2506.21619).
- Repo: 24.4k stars, no GitHub releases. README instructions are Linux/Windows and CUDA only. No fine-tune recipe and no MPS or MLX mention (not verified elsewhere). Speed was reported only on an RTX 4090 (RTF 0.33 fp16 for v2).
- Verdict: best licence/quality combination among the "big" models, but a Mac fine-tune would be a porting job. Zero-shot only is realistic.

## Chatterbox (Resemble)
- Variants: Original 500M (English, exaggeration/CFG), Turbo 350M (English, one-step decoder, tags like [laugh]), Nano 110M (CPU), Multilingual V3 0.5B (23+ languages, better speaker similarity). Turbo was compared with ElevenLabs Turbo v2.5, Cartesia Sonic 3 and VibeVoice 7B on Podonos preference tests; I did not get the scores.
- Mac: `"mps"` device in the README and `example_for_mac.py`. A community fork reports 2-3x faster inference on MPS. mlx-audio supports Chatterbox (v2/v3), so there is an MLX path.
- Fine-tuning: no official recipe. Community toolkits exist: gokhaneraslan/chatterbox-finetuning (Turbo too; a third-party listing calls it low-activity) and stlohrey/chatterbox-finetuning (WIP). LoRA examples were built for new languages (rank 32-128 on T3), not single speakers, and one ran on CPU. Nothing found about MPS training; expect fallback ops. My estimate: 3-8 h for a LoRA on 20 min, uncertain.
- Maturity: 26.9k stars, MIT, active.
- Verdict: top pick for a runnable plan on this Mac. The watermark is a possible concern for a video, but it is inaudible.

## StyleTTS2
- Not a cloner by design. Zero-shot cloning is weaker than the LLM and flow models, but single-speaker fine-tunes are very natural, and it is small and fast. No leaderboard figures were fetched.
- Official fine-tune: `train_finetune.py`. The default is about 1 h of LJSpeech, 50 epochs, ~4 h on 4x A100. A single-GPU `accelerate` script (fp16) exists. A Colab notebook is linked. The README does not mention MPS, and it has known CUDA-only paths such as fp16 and some ops (not verified). 20 min of data fits, but the compute estimate on MPS is highly uncertain: 4-12 h.
- Repo: 6.4k stars, last commit date not visible.
- Verdict: good fallback for a pure single-voice narrator, with licence conditions you meet by being the consenting speaker.

## Ranking for our use case
| Rank | Model | Why |
|---|---|---|
| 1 | Chatterbox (Multilingual V3 or Original) zero-shot via mlx-audio or MPS, optional community LoRA | MIT, Mac paths exist, active. Tune only if zero-shot falls short of the Qwen3-TTS baseline. |
| 2 | IndexTTS2 / 2.5 zero-shot | Permissive for us, strong quality. Needs a CUDA-to-MPS port, no fine-tune. |
| 3 | StyleTTS2 fine-tune | MIT, official recipe, but MPS is unproven and the overnight budget is uncertain. |
| X | F5-TTS | CC-BY-NC weights. Blocked for commercial use. |
| X | Fish-Speech / OpenAudio | Research-only licence, paid licence required. Blocked. |

Open questions: Chatterbox weights licence on HF cards (README says MIT); whether Qwen3-TTS beats Chatterbox on cloning (needs a listening test); IndexTTS2 MPS viability.

## Sources opened (all 2026-10-11)
- https://github.com/SWivid/F5-TTS
- https://huggingface.co/SWivid/F5-TTS
- https://github.com/lucasnewman/f5-tts-mlx
- https://huggingface.co/fishaudio/openaudio-s1-mini
- https://github.com/fishaudio/fish-speech
- https://raw.githubusercontent.com/fishaudio/fish-speech/main/LICENSE
- https://github.com/index-tts/index-tts
- https://raw.githubusercontent.com/index-tts/index-tts/main/LICENSE
- https://huggingface.co/IndexTeam/IndexTTS-2
- https://github.com/resemble-ai/chatterbox
- https://github.com/yl4579/StyleTTS2
- https://github.com/Blaizzy/mlx-audio
- Search results only (not opened): https://github.com/stlohrey/chatterbox-finetuning, https://huggingface.co/spaces/Jimmi42/chatterbox-tts-apple-silicon/blob/main/APPLE_SILICON_ADAPTATION_SUMMARY.md, https://huggingface.co/UAzimov/Uzbek-tts-chatterbox
