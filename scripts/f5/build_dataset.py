#!/usr/bin/env python3
"""Segments -> F5-TTS fine-tune dataset.

Reads takes/seg/<TAKE>/<TAKE>_<nn>.wav + .json {"text","flag"}; takes whose split is "train" in
script/takes.json (or --takes T01 T02); skips flagged clips. Writes 24 kHz mono wavs + metadata.csv
(audio_file|text), then builds raw.arrow + duration.json + vocab.txt (pretrained vocab) via F5's
prepare_csv_wavs. Run: .venv-f5/bin/python -I scripts/f5/build_dataset.py [--out data/f5_geoff]
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default=str(ROOT / "takes/seg"))
    ap.add_argument("--takes", nargs="*")
    ap.add_argument("--script", default=str(ROOT / "script/takes.json"))
    ap.add_argument("--out", default=str(ROOT / "data/f5_geoff"))
    a = ap.parse_args()
    import soundfile as sf, torch, torchaudio, csv

    seg, out = Path(a.seg), Path(a.out)
    takes = a.takes or [k for k, v in json.load(open(a.script)).items() if v.get("split") == "train"]
    wavs = out / "wavs"
    wavs.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], 0
    for t in takes:
        for js in sorted((seg / t).glob(f"{t}_*.json")):
            meta = json.load(open(js))
            wav = js.with_suffix(".wav")
            if meta.get("flag") or not wav.exists() or not meta.get("text", "").strip():
                skipped += 1
                continue
            x, sr = sf.read(wav, dtype="float32", always_2d=True)
            x = torch.from_numpy(x.mean(axis=1))[None]
            if sr != 24000:
                x = torchaudio.functional.resample(x, sr, 24000)
            dst = (wavs / wav.name).resolve()
            sf.write(dst, x[0].numpy(), 24000, subtype="PCM_16")
            rows.append((dst.as_posix(), " ".join(meta["text"].split())))
    if not rows:
        sys.exit(f"no usable clips in takes {takes} under {seg}")
    csv_path = out / "metadata.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="|")
        w.writerow(["audio_file", "text"])
        w.writerows(rows)
    print(f"{len(rows)} clips ({skipped} skipped) from {len(takes)} takes -> {csv_path}")
    from prepare_csv_wavs import prepare_and_save_set
    prepare_and_save_set(csv_path.as_posix(), out.as_posix(), is_finetune=True)


if __name__ == "__main__":
    main()
