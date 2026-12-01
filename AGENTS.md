# AGENTS.md: start here

This repo is Geoff's voice as a tool: text in, WAV files out. It runs offline on an Apple-silicon Mac, and it is set up to run from the committed files alone (`vendor/` holds Python, the packages, ffmpeg and the models).

## Rules that override everything else

1. **The repo is public (since 2026-12-01), and the voice is still Geoff's.** It holds his voice weights, reference clip and recordings, in its files and history. `CONSENT.md` records his decision. Don't add new voice material to it, don't make it private or public again without his say-so, don't add it as a submodule of another repo, and don't copy `voices/` or the takes anywhere else.
2. **Voiced audio in a public project is a decision for Geoff.** Ask before committing WAVs made with this voice to any public repo.
3. **Never push to this repo unless asked.**
4. Run `tools/check_repo.sh` before any commit or push.

## Speak (the one entry point)

```sh
bin/speak --text "Hello." --out out/                                  # one line
bin/speak --lines lines.json --out build/voice --seed 12              # many lines, deterministic
```

- `--voice voices/geoff-voxcpm2-v2` is the current voice. Use it explicitly: the built-in default in `geoff_voice/speak.py` (`DEFAULT_VOICE`) is still `voices/geoff-voxcpm2` (v1), so don't rely on the default.
- Output: `<id>.wav` (48 kHz mono) and `timing.json` in the `--out` folder.
- Same voice, same lines, same seed = same audio, bit for bit. Line *i* is seeded `--seed + i`.
- Check every clip; the voice can rush a line or misread a name. Re-voice a bad line with a new seed.

## Set up (once per Mac)

```sh
bash quickstart.sh     # set up from vendor/ and speak one phrase, checked (about 5 minutes the first time)
./setup.sh --eval      # setup only, with the take checker and scorer
```

`setup.sh` makes `.python/`, `.venv`, `.venv-eval` and `.bin/`, and puts the models in `~/Library/Caches/geoff-voice/models`. It is idempotent. It works offline. `./setup.sh --download` is the old network install and is only for a Mac where the vendored copy fails.

## Where things are

| Path | What it is |
|---|---|
| `bin/speak` | the entry point; wraps `geoff_voice/speak.py` |
| `voices/<name>/` | one voice: LoRA weights, reference clip, `voice.json`. `geoff-voxcpm2-v2` is current |
| `CHANGELOG.md` | the list of voice versions |
| `eval/RESULTS.md`, `eval/scores*.json` | how voices were scored and why v2 was chosen |
| `train/` | make a new voice from new takes (`README.md`, "Train a new version") |
| `takes/`, `script/` | Geoff's recordings, the reading script and its manifest |
| `tools/` | take checker, manifest builders, `check_repo.sh` |
| `vendor/` | offline copies of Python, packages, ffmpeg and models, with `manifest.json` |
| `models.lock.json` | pinned model revisions |
| `archive/` | experiments that lost; not used by `bin/speak` (some are non-commercial) |
| `README.md` | the full manual: options, using it from another project, training |

## Things an agent gets wrong

- Don't regenerate `vendor/` casually. Its contents are checked by sha256 in `vendor/manifest.json`; rebuild it only with `tools/vendor_all.py` after changing `requirements/` or `models.lock.json`.
- The GPU is shared. Wrap long jobs with `bin/with-gpu-lock`.
- `--said` spellings belong to the caller's project, not to the voice.
- Don't use `--download` or Hugging Face when the vendored copy works; the point is that nothing needs the network.
