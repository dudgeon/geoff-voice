#!/usr/bin/env python3
"""Maintainer tool: put everything geoff-voice needs to run into vendor/, so a ZIP of the repository works on a Mac with
no network: no Hugging Face, no PyPI, no Homebrew, no GitHub release. Users never run this; its output is committed.
tools/assemble.py puts the pieces back together on the user's Mac (setup.sh runs it).

  python3 tools/vendor_all.py --python <cpython install_only tar.gz> --wheels <dir of .whl> --ffmpeg <ffmpeg binary> \
      [--models DIR]

What goes in, each checked again on the user's Mac against the sha256 recorded in vendor/manifest.json:
- python/  a standalone CPython 3.12 (python-build-standalone, install_only_stripped, aarch64-apple-darwin)
- bin/     ffmpeg, a self-contained macOS arm64 build (from the imageio-ffmpeg wheel; it links only system frameworks)
- wheels/  every package in requirements/voxcpm.txt and requirements/eval.txt, plus builds of mlx, mlx-metal and orjson
           for macOS 14 and 15. Build them with the standalone Python itself, one requirements file at a time (the two
           pin different versions of a few packages), and MACOSX_DEPLOYMENT_TARGET=14.0 for anything built from source:
             python3 -m pip wheel -r requirements/voxcpm.txt -w WHEELS; python3 -m pip wheel -r requirements/eval.txt -w WHEELS
             python3 -m pip download --no-deps --only-binary=:all: --platform macosx_14_0_arm64 --python-version 3.12 \
                 --implementation cp --abi cp312 mlx==... mlx-metal==... orjson==... -d WHEELS   (and macosx_15_0_arm64)
- models/  the files models.lock.json names, from --models (default ~/Library/Caches/geoff-voice/models), checked against
           the lock's sha256s first.

GitHub rejects files over 100 MiB and warns above 50 MiB, so a file over PART bytes is split into <name>.part-NNN.
Rerunning replaces vendor/ entirely. Standard library only."""
import argparse, hashlib, json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor"
PART = 45 * 1024 * 1024   # under GitHub's 50 MiB warning


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def put(src, rel, entries):
    """Copy src to vendor/rel, split into parts if large, and record it."""
    src, dest = Path(src), VENDOR / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    size, parts = src.stat().st_size, []
    if size <= PART:
        shutil.copyfile(src, dest)
        parts.append(rel)
    else:
        with open(src, "rb") as f:
            i = 0
            while chunk := f.read(PART):
                name = f"{rel}.part-{i:03d}"
                (VENDOR / name).write_bytes(chunk)
                parts.append(name)
                i += 1
    entries.append({"path": rel, "size": size, "sha256": sha256(src), "parts": parts})
    print(f"  {rel}: {size / 1e6:.1f} MB in {len(parts)} part(s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", required=True)
    ap.add_argument("--wheels", required=True)
    ap.add_argument("--ffmpeg", required=True)
    ap.add_argument("--models", default=str(Path.home() / "Library/Caches/geoff-voice/models"))
    a = ap.parse_args()
    lock = json.loads((ROOT / "models.lock.json").read_text())["models"]
    models = Path(a.models).expanduser()
    for name, spec in lock.items():   # refuse to vendor a model that isn't exactly the pinned one
        bad = [f for f, want in spec["files"].items() if sha256(models / name / f) != want]
        if bad:
            sys.exit(f"vendor_all: {name}: {', '.join(bad)} don't match models.lock.json")

    if VENDOR.exists():
        for p in VENDOR.iterdir():
            if p.name not in ("README.md", "licenses"):
                shutil.rmtree(p) if p.is_dir() else p.unlink()
    entries = []
    print("python"); put(a.python, "python/" + Path(a.python).name, entries)
    # setup.sh checks the Python archive with shasum before any Python exists to read the manifest
    py = entries[-1]
    (VENDOR / "python" / "SHA256SUMS").write_text(f"{py['sha256']}  {Path(py['path']).name}\n")
    print("ffmpeg"); put(a.ffmpeg, "bin/ffmpeg", entries)
    print("wheels")
    for w in sorted(Path(a.wheels).glob("*.whl")):
        put(w, "wheels/" + w.name, entries)
    print("models")
    for name, spec in lock.items():
        for f in spec["files"]:
            put(models / name / f, f"models/{name}/{f}", entries)
    manifest = {
        "_note": "Every file geoff-voice needs offline. tools/assemble.py joins each file's parts in order and checks the "
                 "result against sha256 before using it. Made by tools/vendor_all.py.",
        "part_size": PART,
        "python": next(e["path"] for e in entries if e["path"].startswith("python/")),
        "models": {name: spec["revision"] for name, spec in lock.items()},
        "files": entries,
    }
    (VENDOR / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    total = sum(e["size"] for e in entries)
    print(f"vendor_all: {len(entries)} files, {total / 1e9:.2f} GB, in {sum(len(e['parts']) for e in entries)} committed files")


if __name__ == "__main__":
    main()
