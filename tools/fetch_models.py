#!/usr/bin/env python3
"""Fetch the base models geoff-voice needs, at the revisions pinned in models.lock.json, and check every file's sha256.
They come from this repository's own release (models.lock.json "release"; tools/release_models.sh publishes it), so
Hugging Face is never needed. Without a GitHub login (a ZIP download, say) they come from the public release in
models.lock.json "public_release" instead: the same files at the same revisions, which needs no login; only the models
listed here are fetched from it. Called by setup.sh; idempotent, and silent on the network once a model is in place.
Needs only the standard library and curl, which uses the Mac's own certificates and proxy settings.

  fetch_models.py --models DIR [--set voxcpm2|eval|all] [--from DIR] [--source auto|private|public|hugging-face]

--from DIR: a folder that already holds the models (DIR/VoxCPM2, ...); they are cloned with `cp -c` (APFS copy-on-write, no
extra disk) instead of downloaded. A clone is still checked against the lock, so a stale copy is refused, not trusted.
--source: auto (the default) uses this repository's private release when a GitHub login is found, else the public one;
hugging-face downloads from Hugging Face. $GEOFF_VOICE_SOURCE sets it too. The private release signs in as you: $GH_TOKEN
or $GITHUB_TOKEN, else `gh auth token`, else the login git already stored for github.com."""
import argparse, hashlib, json, os, shutil, subprocess, sys, tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETS = {"voxcpm2": ["VoxCPM2"], "eval": ["spkrec-ecapa-voxceleb", "parakeet-tdt-0.6b-v3"]}
SETS["all"] = SETS["voxcpm2"] + SETS["eval"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(d, spec):
    bad = [n for n, want in spec["files"].items() if not (d / n).is_file() or sha256(d / n) != want]
    return bad


def github_token(required=True):
    for v in ("GH_TOKEN", "GITHUB_TOKEN"):
        if os.environ.get(v):
            return os.environ[v]
    for cmd, stdin in ((["gh", "auth", "token"], None), (["git", "credential", "fill"], "protocol=https\nhost=github.com\n\n")):
        try:
            r = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=20,
                               env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
        except (OSError, subprocess.TimeoutExpired):
            continue
        if r.returncode == 0:
            out = r.stdout.strip()
            if cmd[0] == "gh" and out:
                return out
            for line in out.splitlines():
                if line.startswith("password="):
                    return line[len("password="):]
    if not required:
        return None
    sys.exit("fetch_models: no GitHub login found, and the models are in a private release. Run `gh auth login`, or set "
             "GH_TOKEN to a token that can read this repository, then run setup again.")


def curl(token, *args):
    """curl with the token passed on stdin, so it isn't in the process list. curl drops it on the redirect to storage."""
    cfg = f'header = "Authorization: Bearer {token}"\nheader = "X-GitHub-Api-Version: 2022-11-28"\n'
    return subprocess.run(["curl", "-fsSL", "--retry", "3", "--retry-connrefused", "-K", "-", *args], input=cfg, text=True, capture_output=False,
                          stdout=subprocess.PIPE if "-o" not in args else None)


class Release:
    def __init__(self):
        r = json.loads((ROOT / "models.lock.json").read_text())["release"]
        self.tag, self.repo, self.token = r["tag"], r["repo"], github_token()
        url = f"https://api.github.com/repos/{self.repo}/releases/tags/{self.tag}"
        got = curl(self.token, "-H", "Accept: application/vnd.github+json", url)
        if got.returncode:
            sys.exit(f"fetch_models: couldn't read release {self.tag} of {self.repo} (curl exit {got.returncode}: 22 means GitHub refused, "
                     "usually a login without access to this private repository; 6, 7 or 28 mean api.github.com can't be reached from this network).")
        self.assets = sorted(json.loads(got.stdout)["assets"], key=lambda x: x["size"])  # smallest first: a blocked network shows at once

    def get(self, name, spec, d):
        d.mkdir(parents=True, exist_ok=True)
        for file in sorted(spec["files"], key=lambda f: sum(a["size"] for a in self.parts(name, f))):
            dest = d / file
            if dest.is_file() and sha256(dest) == spec["files"][file]:
                continue
            parts, done = self.parts(name, file), []
            if not parts:
                sys.exit(f"fetch_models: release {self.tag} has no {name}__{file}. Run tools/release_models.sh on the Mac that has the models.")
            for a in parts:
                part = d / (a["name"] + ".download")
                print(f"  {a['name']}: {a['size'] / 1e9:.2f} GB", flush=True)
                if not (part.is_file() and part.stat().st_size == a["size"]):
                    url = f"https://api.github.com/repos/{self.repo}/releases/assets/{a['id']}"
                    got = curl(self.token, "-H", "Accept: application/octet-stream", "-C", "-", "--progress-bar", "-o", str(part), url)
                    if got.returncode or part.stat().st_size != a["size"]:
                        sys.exit(f"fetch_models: downloading {a['name']} failed (curl exit {got.returncode}). If this network blocks GitHub's "
                                 "release storage, ask to allow it, or copy the models over by hand and use setup.sh --from. Running setup again resumes.")
                done.append(part)
            if len(done) == 1:
                done[0].replace(dest)
            else:
                with open(dest.with_suffix(dest.suffix + ".joining"), "wb") as out:
                    for p in done:
                        with open(p, "rb") as f:
                            shutil.copyfileobj(f, out, 1 << 24)
                dest.with_suffix(dest.suffix + ".joining").replace(dest)
                for p in done:
                    p.unlink()

    def parts(self, name, file):
        base = f"{name}__{file}"
        return sorted((a for a in self.assets if a["name"] == base or a["name"].startswith(base + ".part")), key=lambda a: a["name"])


class PublicRelease:
    """A public release that holds each model as an uncompressed tar of its folder, split into parts, with a manifest
    (models-manifest.json: per part a sha256, per tar a sha256). No login. Only the models asked for are downloaded."""
    def __init__(self):
        r = json.loads((ROOT / "models.lock.json").read_text())["public_release"]
        self.base = f"https://github.com/{r['repo']}/releases/download/{r['tag']}"
        self.tag = f"{r['repo']} {r['tag']}"
        got = subprocess.run(["curl", "-fsSL", "--retry", "3", f"{self.base}/models-manifest.json"], capture_output=True, text=True)
        if got.returncode:
            sys.exit(f"fetch_models: couldn't read {self.base}/models-manifest.json (curl exit {got.returncode}: 6, 7 or 28 mean "
                     "github.com can't be reached from this network; 22 means it refused).")
        self.manifest = json.loads(got.stdout)["models"]

    def get(self, name, spec, d):
        m = self.manifest.get(name)
        if not m or m["revision"] != spec["revision"]:
            sys.exit(f"fetch_models: the public release has no {name} at {spec['revision'][:10]}")
        work = d.parent / f".{name}.download"
        work.mkdir(parents=True, exist_ok=True)
        tar = work / m["archive"]
        if not (tar.is_file() and tar.stat().st_size == m["tar_size"]):
            parts = []
            for p in m["parts"]:
                f = work / p["name"]
                print(f"  {p['name']}: {p['size'] / 1e9:.2f} GB", flush=True)
                if not (f.is_file() and f.stat().st_size == p["size"] and sha256(f) == p["sha256"]):
                    got = subprocess.run(["curl", "-fL", "--retry", "3", "-C", "-", "--progress-bar", "-o", str(f), f"{self.base}/{p['name']}"])
                    if got.returncode or sha256(f) != p["sha256"]:
                        f.unlink(missing_ok=True)
                        sys.exit(f"fetch_models: downloading {p['name']} failed (curl exit {got.returncode}). If this network blocks "
                                 "GitHub's release storage, ask to allow it. Running setup again resumes.")
                parts.append(f)
            with open(tar.with_suffix(".joining"), "wb") as out:
                for f in parts:
                    with open(f, "rb") as i:
                        shutil.copyfileobj(i, out, 1 << 24)
            tar.with_suffix(".joining").replace(tar)
            for f in parts:
                f.unlink()
        if sha256(tar) != m["tar_sha256"]:
            tar.unlink()
            sys.exit(f"fetch_models: {m['archive']} doesn't match the release's manifest; run setup again to download it afresh")
        with tarfile.open(tar) as t:
            for f in spec["files"]:   # only the files the lock names, each checked against the lock afterwards
                member = t.getmember(f"{name}/{f}")
                src = t.extractfile(member)
                with open(d / f, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 24)
        shutil.rmtree(work)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--set", choices=list(SETS), default="voxcpm2")
    ap.add_argument("--from", dest="src", default="")
    ap.add_argument("--source", choices=["auto", "private", "public", "hugging-face"], default=os.environ.get("GEOFF_VOICE_SOURCE", "auto"))
    ap.add_argument("--hugging-face", action="store_true", help="same as --source hugging-face")
    a = ap.parse_args()
    lock = json.loads((ROOT / "models.lock.json").read_text())["models"]
    models = Path(a.models).expanduser()
    models.mkdir(parents=True, exist_ok=True)
    release = None
    source = "hugging-face" if a.hugging_face else a.source
    if source == "auto":
        source = "private" if github_token(required=False) else "public"
    for name in SETS[a.set]:
        spec, d = lock[name], models / name
        stamp = d / ".geoff-voice-revision"
        if stamp.is_file() and stamp.read_text().strip() == spec["revision"]:
            print(f"{name}: in place at {spec['revision'][:8]}")
            continue
        if a.src and (Path(a.src).expanduser() / name).is_dir():
            if d.exists():
                shutil.rmtree(d)
            print(f"{name}: cloning from {a.src} (cp -c, no extra disk)")
            subprocess.run(["cp", "-cR", str(Path(a.src).expanduser() / name), str(d)], check=True)
        elif source in ("private", "public"):
            release = release or (Release() if source == "private" else PublicRelease())
            print(f"{name}: downloading from release {release.tag} @ {spec['revision'][:8]}", flush=True)
            d.mkdir(parents=True, exist_ok=True)
            release.get(name, spec, d)
        else:
            from huggingface_hub import snapshot_download
            print(f"{name}: downloading {spec['hf_repo']} @ {spec['revision'][:8]}")
            snapshot_download(spec["hf_repo"], revision=spec["revision"], local_dir=str(d), allow_patterns=list(spec["files"]))
        print(f"{name}: checking sha256 ...")
        bad = verify(d, spec)
        if bad:
            sys.exit(f"{name}: {', '.join(bad)} do not match models.lock.json; delete {d} and run setup.sh again")
        stamp.write_text(spec["revision"] + "\n")
        print(f"{name}: ok")


if __name__ == "__main__":
    main()
