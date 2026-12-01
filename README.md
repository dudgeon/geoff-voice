# geoff-voice

Geoff's voice as a tool: text in, WAVs out. A fine-tuned VoxCPM2 text-to-speech model that runs locally on an Apple-silicon Mac, no network once it is set up. It is not part of any one project; Duo's intro video uses it, and anything else of Geoff's can.

**Public since 2026-12-01 (see `CONSENT.md`).** This repository holds Geoff's voice weights, his reference clip and his recordings, in its files and its history. Anyone can read them. Do not add new voice material to it without Geoff's say-so, and do not put this repo's files into another project.

**New to this repo (human or agent)?** Read `AGENTS.md` first: the rules, the one command to speak, and a map of the folders.

## Quickstart: a new Mac, from a ZIP

Everything this needs is in the repository itself (`vendor/`): a standalone Python, every Python package, `ffmpeg`, and the three models. So the ZIP is all you download. After that it uses **no network at all**: no Hugging Face, no PyPI, no Homebrew, no GitHub releases. Nothing needs installing first.

On the repository's GitHub page click **Code**, then **Download ZIP** (about 8 GB). Unzip it (double-click), open Terminal and run:

```sh
cd ~/Downloads/geoff-voice-main
bash quickstart.sh
```

To hear a phrase of your own: `bash quickstart.sh "Any phrase you like."`

It does four things, and says what it is doing at each step:

1. **Checks the Mac**: Apple silicon, 24 GB of memory or more (speaking uses about 13 GB of GPU memory), and about 14 GB of free disk. Once it is unzipped you can delete the ZIP.
2. **Installs from this folder**: joins the split files in `vendor/` and checks each against the sha256 in `vendor/manifest.json`; unpacks Python into `.python/`; makes the two Python environments from the bundled wheels (`pip --no-index`, so it never looks online); puts the models in `~/Library/Caches/geoff-voice/models`. It also clears macOS's "downloaded from the internet" mark on this folder, or macOS would refuse to run the bundled Python and `ffmpeg`. About two minutes; later runs skip what is in place.
3. **Speaks one phrase** in Geoff's voice (`voices/geoff-voxcpm2-v2`).
4. **Checks the clip** the way the eval does: Parakeet's transcript against the phrase (word error rate), and ECAPA speaker similarity to Geoff's real held-out recordings. Then it plays the clip.

| Model | What it does here | Size |
|---|---|---|
| VoxCPM2 (OpenBMB) | generates the speech; the LoRA in `voices/` makes it Geoff | 4.96 GB |
| Parakeet TDT 0.6B v3 (NVIDIA) | speech check: what the clip actually says | 2.51 GB |
| ECAPA-TDNN (SpeechBrain) | how close the clip sounds to Geoff's real recordings | 0.08 GB |

No Qwen model is in this repository. `vendor/README.md` lists every bundled piece, its source and its licence. `./setup.sh --download` is the old network install (uv, PyPI and a model release), for a Mac where that is easier.

## What's here

```
AGENTS.md                       start here: rules, commands, map
quickstart.sh                  set up and test end to end, offline (above)
vendor/                        everything it needs to run: Python, wheels, ffmpeg, models
bin/speak                      text -> Geoff's voice (the one entry point)
voices/geoff-voxcpm2-v2/       the current voice: LoRA weights, reference clip, voice.json
voices/geoff-voxcpm2/          voice v1 (kept so projects can pin it)
setup.sh                       venv + base model, pinned and checked
train/                         make a new version from new takes
takes/ script/                 his recordings, the reading script, a manifest
tools/                         take checker, repo check
eval/                          speaker similarity + ASR scorer, results
research/ archive/             how we got here; notes on other engines (not the narrator)
```

## Install

Needs an Apple-silicon Mac (the model runs on the MPS GPU) and 32 GB of memory for comfort (speaking uses about 13 GB of GPU memory; training peaks near 18 GB). Nothing else: no uv, no Homebrew, no network. About 12 GB of disk once set up.

```sh
git clone git@github.com:dudgeon/geoff-voice.git ~/repos/geoff-voice   # or Download ZIP (see Quickstart)
cd ~/repos/geoff-voice
./setup.sh            # add --eval for the take checker and the scorer
```

`setup.sh` builds everything from `vendor/`, offline: Python 3.12 into `.python/`, `.venv` (and with `--eval`, `.venv-eval`) from the bundled wheels with every version pinned, `ffmpeg` into `.bin/`, and the models into `${GEOFF_VOICE_MODELS:-~/Library/Caches/geoff-voice/models}`, checking every file's sha256 against `vendor/manifest.json`. It is idempotent.

- `./setup.sh --download` is the old network install: uv and PyPI for the packages, models from this repository's `models-v1` release (`--hugging-face` for Hugging Face, `--from <folder>` to clone models already on this Mac).
- Maintainers: after changing `requirements/` or `models.lock.json`, rebuild `vendor/` with `tools/vendor_all.py` (its docstring has the steps) and commit it.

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
- The GPU is shared: if other jobs use it, take their lock around the call (see "The GPU lock" below).
- **Don't put the voice in another public repo**: not the audio or weights, nor the reference clip or voiced lines. Never add this repo as a submodule of a public repo. Duo's video build reads `GEOFF_VOICE_DIR` (see `video/README.md` there).

## Narrate a video from another project

For an agent building a video (or any narration) in a project that is not Duo. Nothing here depends on Duo.

**1. Check you have access.** The repo is public now, but the voice is Geoff's: use it only for his projects and as he has said. If the repo can't be read, you don't use it.

```sh
gh repo view dudgeon/geoff-voice --json visibility,viewerPermission   # exits 0 and prints PUBLIC (or PRIVATE, if Geoff has locked it again) + your permission
```

If it fails (not found, no login), don't ask for the weights or look for copies: narrate with your project's own house voice (any open TTS you are licensed to use) and say so.

**2. Clone and set up**, once per Mac:

```sh
gh repo clone dudgeon/geoff-voice ~/repos/geoff-voice
~/repos/geoff-voice/setup.sh          # ~10 min the first time: venv + 4.6 GB base model, checked; instant afterwards
```

It is set up when `~/repos/geoff-voice/.venv/bin/python` exists and `${GEOFF_VOICE_MODELS:-~/Library/Caches/geoff-voice/models}/VoxCPM2/.geoff-voice-revision` exists. Apple silicon only; a Mac without it can't speak (see Requirements).

**3. Point your pipeline at it, from outside your repo.** Your repo gets no path to Geoff's checkout and none of his files. Resolve the checkout in this order and fail loudly if it isn't there; never fall back to another narrator silently, because a different voice changes every line's length and so the whole cut:

1. `GEOFF_VOICE_DIR` (environment), else
2. a machine-local card, a small JSON file kept outside your repo (for example `~/Library/Caches/<your-project>/geoff-voice.json`): `{"root": "/Users/<you>/repos/geoff-voice", "voice": "voices/geoff-voxcpm2"}`, plus your project's own choices if any: `"seed"`, `"tempo"`, `"said"`.

The voice itself is the folder `voices/<name>/` (its `voice.json` names the reference clip and text, the LoRA and the base model; all paths relative to the folder). Use the newest version unless your project pins one (`CHANGELOG.md` lists them).

**4. Speak.** Write the lines as a JSON list, one object per line, and run `bin/speak`:

```json
[{"id": "S1-1", "text": "Here's a project I've been working on."}, {"id": "S1-2", "text": "It finished overnight."}]
```

```sh
"$GEOFF_VOICE_DIR/bin/speak" --lines lines.json --out build/voice --seed 12 [--tempo 1.1] [--said '{"Markdown":"Mark-down"}']
```

Output: `build/voice/S1-1.wav` … (48 kHz mono) and `build/voice/timing.json` (duration, synthesis time per line; `lora`, `seed`, `tempo`, `voice_version` used). Ids may be omitted (`["a","b"]` gets `L01`, `L02`). Flags are listed under "Speak"; the ones a pipeline uses are `--lines`, `--out`, `--seed`, `--tempo` and `--said`, and `--ref-wav`/`--ref-text`/`--lora` only to run a copy of the voice kept elsewhere. `--said` spells a word the way the voice should say it ("Mark-down" for "Markdown"); it is yours to set per project and is never part of the voice. Say numbers, units and symbols in words if you hear them misread.

**5. Check and cache; seeds are deterministic but positional.** The model can rush a line, drop a word or misread a name, so transcribe each WAV with an ASR model and compare with the text you meant (`tools/check_take.py`'s `norm` and the scorer's WER are examples; Duo's build uses Parakeet). Re-voice a line that fails with the next seed.
- Line *i* of a call is seeded `--seed + i`, so the same voice, the same list and the same seed give the **same audio, bit for bit** (checked against the Duo film's cached lines on 2026-10-12). Line *i* alone is not the same as line *i* inside a longer list: its seed differs.
- So cache the WAVs you accept, keyed by what makes them (the text as said, the seed, the line's position when it was voiced, and the sha256 of `voices/<name>/lora_weights.safetensors`, `reference.wav`, `reference.txt` and `geoff_voice/speak.py`), never by file paths: moving the checkout must not re-voice the film. Voice only the lines whose key is new, in one call (a call loads the model, ~10 s, and runs ~1.4× real time).
- Retraining or a new voice version changes the LoRA's sha, and so every key, by design.

**6. The GPU lock** (optional). Heavy jobs share one Mac's GPU. If your environment has a lock, put its directory in `$GPU_LOCK` and run your voicing under it: `GPU_LOCK=<dir> bin/with-gpu-lock <your name> bin/speak …`. The protocol is a `mkdir` mutex whose directory holds `owner` (`"<name> <pid>"`); a live owner is waited for and a dead one is cleared. With `GPU_LOCK` unset, `with-gpu-lock` just runs the command. `bin/speak` itself never locks (the caller may already hold the lock for a longer job). Don't remove a lock someone else holds.

**7. What not to do.** Don't commit the WAVs you voiced with it to a public repo if the project is public and he hasn't said that's fine for this video (voiced lines are his voice); never copy `voices/` out of the checkout; never push to `dudgeon/geoff-voice` unless asked. This repo is public, so a copy anyone clones is out of your hands.

## The GPU lock

**On a machine shared with other projects, set `GPU_LOCK` to that machine's shared lock** (on the Mac mini: `/Users/geoff/repos/duo-voice/.gpu.lock`), in your shell profile or per command. Without it, `check_take` and `run_lora.sh` lock `.gpu.lock` inside this repo, which no other project looks at, so they can run on top of someone else's render.

`bin/with-gpu-lock <name> <command…>` implements the convention in step 6. `tools/check_take.py` (while its ASR model runs) and `train/run_lora.sh` (for the whole run) take the lock named by `$GPU_LOCK` (default `.gpu.lock` in this repo) themselves; `bin/speak` and `eval/score.py` do not, so wrap them.

## Same voice

After moving this repo, re-cloning it, or changing the setup, check the voice is unchanged: speak the same lines with the same seed from both and `cmp` the WAVs (`cmp a/L01.wav b/L01.wav`). Identical files are the proof; if not, score both with `eval/score.py` (speaker similarity and ASR) and compare with `eval/RESULTS.md`.

## Train a new version

Geoff records more takes; a new LoRA learns from all of them. Steps (on the Mac, with `./setup.sh --eval` done):

1. **Record** the next takes from `script/reading-script.md` as Voice Memos (set **Lossless**), and put them in the shared iCloud folder or any folder. Take ids are `T04`…`T12` (train) and `H1`, `H2` (held out); `script/takes.json` lists each take's lines.
2. **Check each take:** `.venv-eval/bin/python -I tools/check_take.py ~/Downloads/T04.m4a`. It converts to `takes/wav/T04.wav`, measures level, noise and SNR, transcribes with Parakeet, aligns to the script, cuts one clip per line into `takes/seg/T04/`, and says PASS, REDO or REDO LINES. Fix a misread line's text (or drop it) in `script/overrides.json` and run `tools/apply_overrides.py`. Copy the accepted `.m4a` to `takes/raw/` and run `tools/takes_manifest.py`. (`tools/watch_takes.sh` does the check automatically for every file that lands in the iCloud folder; on a Mac whose GPU is shared, set `GPU_LOCK_RUN` to a command that runs its arguments under a *shared* hold, so checks don't wait behind long exclusive jobs.)
3. **Build the training manifest:** `.venv/bin/python -I train/build_manifest.py --out runs/v2/data --ref-wav voices/geoff-voxcpm2/reference.wav` (all takes marked `train`; flagged clips skipped).
4. **Train:** `train/run_lora.sh v2 --iters 150 --save-interval 50` (resumable; `--stop-at HH:MM` to bound it). The recipe is `train/lora.yaml` (rank 32, batch 1 × accumulation 4, lr 1e-4); v1 ran 7 s/step on a 32 GB Mac mini, 18 GB. Checkpoints land in `runs/v2/ckpt/step_*/`. More data may want more steps: score several checkpoints.
5. **Evaluate:** voice every eval line with each checkpoint (`eval/speak_eval.sh v2-100 --lora runs/v2/ckpt/step_0000100`; add `--seed 0` as the overnight run did, and `--lora none` for the zero-shot baseline), then `.venv-eval/bin/python -I eval/score.py --out eval/scores-v2.json` (without `--out` it overwrites `eval/scores.json`, the v1 numbers) and `.venv-eval/bin/python -I eval/make_page.py eval/scores-v2.json` for a listening page. Score the v1 systems again in the same run if you want them in the table: their clips are in `eval/out/` only if you regenerate them. **Listen.** Compare with the table in `eval/RESULTS.md`.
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
