# geoff-voice

Geoff's voice as a tool: text in, WAVs out. A fine-tuned VoxCPM2 text-to-speech model that runs locally on an Apple-silicon Mac, no network once it is set up. It is not part of any one project; Duo's intro video uses it, and anything else of Geoff's can.

**Private.** This repository holds Geoff's voice weights, his reference clip and his recordings. Keep it private; see `CONSENT.md`.

```
bin/speak                      text -> Geoff's voice (the one entry point)
voices/geoff-voxcpm2/          the voice: LoRA weights, reference clip, voice.json
setup.sh                       venv + base model, pinned and checked
train/                         make a new version from new takes
takes/ script/                 his recordings, the reading script, a manifest
tools/                         take checker, repo check
eval/                          speaker similarity + ASR scorer, results
research/ archive/             how we got here; other engines (not the narrator)
```

## Install

Needs an Apple-silicon Mac (the model runs on the MPS GPU), 32 GB of memory for comfort (speaking uses about 13 GB of GPU memory; training peaks near 18 GB), [uv](https://docs.astral.sh/uv/) (`brew install uv`), and ffmpeg for `--tempo` (`brew install ffmpeg`). About 5 GB of disk for the base model plus 3 GB for the venv.

```sh
git clone git@github.com:dudgeon/geoff-voice.git ~/repos/geoff-voice   # private: needs your GitHub login
cd ~/repos/geoff-voice
./setup.sh
```

`setup.sh` makes `.venv` (Python 3.12, `requirements/voxcpm.txt`, every version pinned) and fetches `openbmb/VoxCPM2` at the pinned revision into `${GEOFF_VOICE_MODELS:-~/Library/Caches/geoff-voice/models}/VoxCPM2`, checking each file's sha256 against `models.lock.json`. It is idempotent, and once it has finished it never touches the network. The first fetch downloads 4.6 GB.

- On a Mac that already has VoxCPM2 somewhere: `./setup.sh --from <folder containing VoxCPM2>` clones it with `cp -c` (APFS copy-on-write: no download, no extra disk).
- For the take checker and the scorer too: `./setup.sh --eval` (a second venv, plus the Parakeet ASR and ECAPA models).

## Speak

```sh
bin/speak --text "Hello, I'm Geoff." --out out/
bin/speak --lines lines.json --out out/ --seed 12 --tempo 1.1 --said '{"Markdown": "Mark-down"}'
```

Each line becomes `out/<id>.wav` (48 kHz mono, 16-bit) and `out/timing.json` records the durations and speed.

| Option | Meaning |
|---|---|
| `--text "…"` or `--lines X` | one line, or a JSON list (`'["a","b"]'`), a `.json` file of strings or `{"id","text"}`, or a text file with a line per row |
| `--out DIR` | where the WAVs go |
| `--seed N` | line *i* is seeded `N+i`; the same lines, seed and voice give the same audio. Default: the voice's (0) |
| `--tempo F` | speed up/slow down with ffmpeg `atempo`, pitch unchanged; the untouched take stays as `<id>.raw.wav` |
| `--said JSON\|FILE` | `{"written": "spelling the voice should say"}` for words it gets wrong. It belongs to the caller, not the voice |
| `--voice DIR` | another voice folder (default `voices/geoff-voxcpm2`, or `$GEOFF_VOICE`) |
| `--ref-wav`, `--ref-text`, `--lora` | override the voice's reference clip, its text and its LoRA folder; `--lora none` is zero-shot cloning |
| `--model-dir` | VoxCPM2 weights folder (default `$GEOFF_VOICE_MODELS/VoxCPM2`) |
| `--mode`, `--cfg`, `--steps` | `ultimate` (default) or `reference`; guidance 2.0; 10 diffusion steps |

It takes about 10 s to load the model and runs about 1.4× real time. Output is meant to be checked, not trusted: a voice this small can rush a short line or misread a name, so run a speech check (as Duo's video build does) and re-roll with the next seed.

## Use it from another project

Don't copy the weights; point at the checkout. Keep the path out of the project's repo (an environment variable, or a machine-local config file):

```sh
export GEOFF_VOICE_DIR=~/repos/geoff-voice
"$GEOFF_VOICE_DIR/bin/speak" --lines lines.json --out build/voice --seed 12
```

- It prints progress on stderr and exits non-zero with a one-line reason if the voice, the base model or the reference clip is missing; `bin/speak` works from any directory and through a symlink.
- From Python or Node, spawn it and read `timing.json`. Nothing needs importing, and the venv is the repo's own.
- The GPU is shared: if other jobs use it, take their lock around the call. `tools/` and `train/` honour `$GPU_LOCK` (a lock directory, `mkdir` to take it); `bin/speak` leaves locking to the caller.
- **Public repos must not contain the voice**, not the audio or weights nor the reference clip or voiced lines. Never add this repo as a submodule of a public repo: a public clone or CI cannot fetch it. Duo's video build reads `GEOFF_VOICE_DIR` (see `video/README.md` there).

## Train a new version

Geoff records more takes; a new LoRA learns from all of them. Steps (on the Mac, with `./setup.sh --eval` done):

1. **Record** the next takes from `script/reading-script.md` as Voice Memos (set **Lossless**), and put them in the shared iCloud folder or any folder. Take ids are `T04`…`T12` (train) and `H1`, `H2` (held out); `script/takes.json` lists each take's lines.
2. **Check each take:** `.venv-eval/bin/python -I tools/check_take.py ~/Downloads/T04.m4a`. It converts to `takes/wav/T04.wav`, measures level, noise and SNR, transcribes with Parakeet, aligns to the script, cuts one clip per line into `takes/seg/T04/`, and says PASS, REDO or REDO LINES. Fix a misread line's text (or drop it) in `script/overrides.json` and run `tools/apply_overrides.py`. Copy the accepted `.m4a` to `takes/raw/` and run `tools/takes_manifest.py`. (`tools/watch_takes.sh` does the check automatically for every file that lands in the iCloud folder.)
3. **Build the training manifest:** `.venv/bin/python -I train/build_manifest.py --out runs/v2/data --ref-wav voices/geoff-voxcpm2/reference.wav` (all takes marked `train`; flagged clips skipped).
4. **Train:** `train/run_lora.sh v2 --iters 150 --save-interval 50` (resumable; `--stop-at HH:MM` to bound it). The recipe is `train/lora.yaml` (rank 32, batch 1 × accumulation 4, lr 1e-4); v1 ran 7 s/step on a 32 GB Mac mini, 18 GB. Checkpoints land in `runs/v2/ckpt/step_*/`. More data may want more steps: score several checkpoints.
5. **Evaluate:** voice every eval line with each checkpoint (`eval/speak_eval.sh v2-100 --lora runs/v2/ckpt/step_0000100`; add `--seed 0` as the overnight run did, and `--lora none` for the zero-shot baseline), then `.venv-eval/bin/python -I eval/score.py` and `eval/make_page.py` for a listening page. **Listen.** Compare with the table in `eval/RESULTS.md`.
6. **Package:** `.venv/bin/python -I train/package_voice.py runs/v2/ckpt/step_0000100 --name geoff-voxcpm2-v2 --version 2`. It makes `voices/geoff-voxcpm2-v2/` (LoRA 72 MB: under GitHub's 100 MB limit, so plain git, no LFS). Fill in `voice.json`'s `trained` and `eval`, add a row to `CHANGELOG.md`, run `tools/check_repo.sh`, commit. Keep the old version folder so projects can pin it.

## Evaluate

`eval/score.py` scores systems whose WAVs are in `eval/out/<system>/<line id>.wav`: **speaker similarity** (ECAPA cosine to the centroid of Geoff's real clips, with his real-vs-real score as ceiling) and **ASR error** (Parakeet WER). `eval/RESULTS.md` has the overnight comparison that picked v1; `eval/scores.json` has every line. Similarity above the ceiling is not proof of a better voice: it can mean the model also copied the phone's room tone. Listen.

## Requirements and cost

- Apple silicon, macOS with MPS; Python 3.12 via uv; torch 2.14.1, `voxcpm` 2.0.3 (pinned).
- Disk: 4.6 GB base model, ~3 GB venv, ~2.5 GB more for `--eval` (Parakeet 2.5 GB). The repo itself is ~150 MB.
- Time: first setup ~10 minutes on a good connection; speaking ~1.4× real time; training ~7 s/step (150 steps ≈ 18 minutes).
- Memory: speaking ~13 GB, training ~18 GB (batch 1 × accumulation 4 at 4096 tokens; batch 2 swapped at 28 GB).

## Licences

- **VoxCPM2** weights and code (OpenBMB): Apache-2.0. `train/train_voxcpm_finetune.py` is OpenBMB's training script with small patches (MPS, stop-at); same licence.
- The LoRA and the reference clip are derived from Geoff's recordings and are his. Do not publish them.
- ECAPA (`speechbrain/spkrec-ecapa-voxceleb`): Apache-2.0. Parakeet (`mlx-community/parakeet-tdt-0.6b-v3`): CC-BY-4.0.
- **The experiment models under `archive/` are not used by the narrator, and some are non-commercial:** F5-TTS weights CC-BY-NC-4.0; Fish Audio S2 Pro (Fish Audio Research License); Higgs Audio v3 (Boson research and non-commercial licence). Qwen3-TTS is Apache-2.0. Their weights are not in this repo.

## Layout notes

- `models.lock.json` pins every downloaded model (revision + sha256). `requirements/*.txt` pin the venvs.
- `eval/lines.json` mixes 13 held-out sentences with 12 lines from Duo's intro video script, used only for scoring.
- `tools/check_repo.sh` fails if a tracked file is over 95 MB, if training state or a token is tracked. Run it before pushing.
- `research/` is the 2026-10-11 survey that chose the candidates; `research/overview.md` is its summary.
