# vendor/

Everything geoff-voice needs to run, committed so a ZIP of this repository works with no network at all. `setup.sh`
(run by `quickstart.sh`) joins each file's parts, checks it against the sha256 in `manifest.json`, and puts it in place;
`tools/vendor_all.py` made this folder. Files over 45 MiB are split into `.part-NNN` files to stay under GitHub's limits.

| Folder | What | From | Licence |
|---|---|---|---|
| `python/` | standalone CPython 3.12.15 for Apple silicon | [python-build-standalone](https://github.com/astral-sh/python-build-standalone) (install_only_stripped) | PSF-2.0 |
| `bin/` | `ffmpeg` 7.1, self-contained (links only macOS frameworks) | the [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) 0.7.0 wheel | GPL/LGPL, see imageio-ffmpeg |
| `wheels/` | every package in `requirements/voxcpm.txt` and `requirements/eval.txt` | PyPI, or built from PyPI sources | each package's own |
| `models/VoxCPM2/` | the text-to-speech model the voice is a LoRA of | [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) at the revision in `models.lock.json` | Apache-2.0 |
| `models/parakeet-tdt-0.6b-v3/` | speech recognition for the speech check | NVIDIA Parakeet TDT 0.6B v3, MLX conversion by [mlx-community](https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3) | CC-BY-4.0 |
| `models/spkrec-ecapa-voxceleb/` | speaker similarity for the check | [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | Apache-2.0 |

All are unmodified copies; the models are at the exact revisions pinned in `models.lock.json`.
