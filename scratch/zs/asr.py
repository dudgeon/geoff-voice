import mlx.core as mx; mx.set_default_device(mx.cpu)
import json, re, sys, time
from pathlib import Path
from parakeet_mlx import from_pretrained
M = Path.home()/"Library/Caches/duo-video/models/parakeet-tdt-0.6b-v3"
lines = json.load(open("scratch/zs/lines.json")); m = from_pretrained(str(M))
def tok(t): return re.sub(r"[^a-z' ]"," ",t.lower().replace("-"," ")).replace("'","").split()
def wer(r,h):
    d=list(range(len(h)+1))
    for i,a in enumerate(r,1):
        p=d[:]; d[0]=i
        for j,b in enumerate(h,1): d[j]=min(p[j]+1,d[j-1]+1,p[j-1]+(a!=b))
    return d[-1]/len(r)
for name in sys.argv[1:]:
    for i,t in enumerate(lines,1):
        r = m.transcribe(f"scratch/zs/{name}/{i:02d}.wav")
        print(name,i,f"WER {wer(tok(t),tok(r.text)):.2f}","|",r.text)
