#!/usr/bin/env python3
"""Collect take segments -> 24 kHz clips in data/qwen24k/ + data/qwen_train.jsonl (Qwen3-TTS SFT raw format).

Segments: takes/seg/<TAKE>/<TAKE>_<nn>.wav (48 kHz mono) + .json {"text":..., "flag": bool}.
Takes: every take with split == "train" in script/takes.json, or --takes T01 T02.
Smoke tests: --index data/synthetic/index.json (list of {"audio","text"}) instead of takes.
Output rows: {"audio","text","ref_audio"}; ref_audio is the same fixed clip for every row (resampled to 24 kHz too).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, soundfile as sf, soxr

ROOT = Path(__file__).resolve().parents[2]
SR = 24000


def to24(src: Path, dst: Path):
    a, sr = sf.read(src, dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    if sr != SR:
        a = soxr.resample(a, sr, SR, quality="VHQ")
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, a, SR, subtype="PCM_16")
    return len(a) / SR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--takes", nargs="*", help="take ids (default: split==train in --takes-json)")
    ap.add_argument("--takes-json", default=str(ROOT / "script/takes.json"))
    ap.add_argument("--seg-dir", default=str(ROOT / "takes/seg"))
    ap.add_argument("--index", help="json list of {audio,text}: use instead of takes (smoke tests)")
    ap.add_argument("--ref", default=str(ROOT / "takes/seg/T00/T00_best.wav"))
    ap.add_argument("--out-dir", default=str(ROOT / "data/qwen24k"))
    ap.add_argument("--out", default=str(ROOT / "data/qwen_train.jsonl"))
    ap.add_argument("--min-s", type=float, default=1.0)
    ap.add_argument("--max-s", type=float, default=20.0)
    ap.add_argument("--language", default=None, help="optional language field, e.g. English (default: Auto)")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)

    items = []  # (src wav, text, name)
    if a.index:
        for i, r in enumerate(json.load(open(a.index))):
            items.append((Path(r["audio"]), r["text"], Path(r["audio"]).stem))
    else:
        takes = a.takes
        if not takes:
            tj = json.load(open(a.takes_json))
            takes = sorted(k for k, v in tj.items() if v.get("split") == "train")
        for t in takes:
            for j in sorted((Path(a.seg_dir) / t).glob(f"{t}_[0-9][0-9]*.json")):
                m = json.load(open(j))
                if m.get("flag"):
                    print(f"skip flagged {j.name}", file=sys.stderr); continue
                w = j.with_suffix(".wav")
                if not w.exists():
                    print(f"skip missing wav {w.name}", file=sys.stderr); continue
                items.append((w, m["text"], w.stem))
    ref_src = Path(a.ref)
    if not ref_src.exists():
        sys.exit(f"reference clip not found: {ref_src}")
    ref24 = out_dir / "_ref" / (ref_src.stem + ".wav")
    to24(ref_src, ref24)

    rows, total = [], 0.0
    for src, text, name in items:
        d = to24(src, out_dir / f"{name}.wav")
        if not (a.min_s <= d <= a.max_s):
            print(f"drop {name}: {d:.1f}s outside [{a.min_s},{a.max_s}]", file=sys.stderr)
            (out_dir / f"{name}.wav").unlink(); continue
        r = {"audio": str(out_dir / f"{name}.wav"), "text": text.strip(), "ref_audio": str(ref24)}
        if a.language: r["language"] = a.language
        rows.append(r); total += d
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} clips, {total/60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
