"""Print the Parakeet transcript of each audio file given (identify takes)."""
import os, sys, subprocess, tempfile
from pathlib import Path
os.environ["PATH"] = "/opt/homebrew/bin:" + os.environ.get("PATH", "")
from parakeet_mlx import from_pretrained
m = from_pretrained(str(Path(os.environ.get("GEOFF_VOICE_MODELS", Path.home() / "Library/Caches/geoff-voice/models")) / "parakeet-tdt-0.6b-v3"))
for f in sys.argv[1:]:
    with tempfile.TemporaryDirectory() as d:
        w = Path(d) / "a.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-ac", "1", "-ar", "16000", str(w)], check=True)
        r = m.transcribe(str(w))
        print("==", Path(f).name, "\n", r.text.strip(), "\n", flush=True)
