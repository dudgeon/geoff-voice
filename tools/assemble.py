#!/usr/bin/env python3
"""Put vendor/ back together on this Mac: join each file's parts, check it against the sha256 in vendor/manifest.json,
and place it. No network. setup.sh runs it with the vendored Python once that is unpacked.

  .python/bin/python3 -I tools/assemble.py [--models DIR]

- wheels -> .vendor/wheels/   (setup.sh installs the two Python environments from here, with pip --no-index)
- ffmpeg -> .bin/ffmpeg       (bin/speak and the speech check put .bin first on PATH)
- models -> DIR/<model>/      (default $GEOFF_VOICE_MODELS, else ~/Library/Caches/geoff-voice/models), stamped with the
                              revision once every file matches, the same stamp tools/fetch_models.py writes
A file already in place with the recorded sha256 is skipped, so a rerun is quick. Standard library only."""
import argparse, hashlib, json, os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor"
DONE = ROOT / ".vendor" / "assembled.json"   # path -> sha256 of what was last placed there and checked


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def place(entry, dest, done):
    key = str(dest)
    if dest.is_file() and dest.stat().st_size == entry["size"] and done.get(key) == entry["sha256"]:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".assembling")
    with open(tmp, "wb") as out:
        for part in entry["parts"]:
            p = VENDOR / part
            if not p.is_file():
                sys.exit(f"assemble: {p.relative_to(ROOT)} is missing. This copy of the repository is incomplete: download it again.")
            with open(p, "rb") as f:
                shutil.copyfileobj(f, out, 1 << 24)
    got = sha256(tmp)
    if got != entry["sha256"]:
        tmp.unlink()
        sys.exit(f"assemble: {entry['path']} doesn't match vendor/manifest.json (got {got[:12]}, want {entry['sha256'][:12]}). "
                 "This copy of the repository is damaged: download it again.")
    tmp.replace(dest)
    done[key] = entry["sha256"]
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.environ.get("GEOFF_VOICE_MODELS", str(Path.home() / "Library/Caches/geoff-voice/models")))
    a = ap.parse_args()
    m = json.loads((VENDOR / "manifest.json").read_text())
    models = Path(a.models).expanduser()
    done = json.loads(DONE.read_text()) if DONE.is_file() else {}
    placed = skipped = 0

    def save():
        DONE.parent.mkdir(parents=True, exist_ok=True)
        DONE.write_text(json.dumps(done, indent=1))

    revisions = m["models"]
    stamped = {n for n, rev in revisions.items()
               if (models / n / ".geoff-voice-revision").is_file() and (models / n / ".geoff-voice-revision").read_text().strip() == rev}
    for e in m["files"]:
        kind, _, rest = e["path"].partition("/")
        if kind == "python":
            continue   # setup.sh unpacks the Python itself, before this script can run
        if kind == "wheels":
            dest = ROOT / ".vendor" / e["path"]
        elif kind == "bin":
            dest = ROOT / ".bin" / rest
        elif kind == "models":
            name, _, f = rest.partition("/")
            if name in stamped:
                skipped += 1
                continue
            dest = models / name / f
        else:
            sys.exit(f"assemble: unknown entry {e['path']}")
        if place(e, dest, done):
            placed += 1
            print(f"  {e['path']}: ok", flush=True)
            save()
        else:
            skipped += 1
        if kind == "bin":
            dest.chmod(0o755)
    for name, rev in revisions.items():   # every file of the model now checked: stamp it as fetch_models.py would
        (models / name / ".geoff-voice-revision").write_text(rev + "\n")
    save()
    print(f"assemble: {placed} placed and checked, {skipped} already in place; models in {models}")


if __name__ == "__main__":
    main()
