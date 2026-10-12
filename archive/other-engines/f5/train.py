#!/usr/bin/env python3
"""F5-TTS v1 fine-tune on Apple Silicon (MPS). Based on f5_tts/train/finetune_cli.py (1.1.22), but:
 - checkpoints/logs under runs/<name>/ (not site-packages), pretrained weights from models/hf
 - fp32 (mixed precision off), MPS fallback env, num_workers arg, EMA beta arg (F5's 0.9999 never
   moves in a few thousand updates), warmup/decay sized to --max-updates
 - clean stop: after --max-updates, at --stop-at HH:MM (next occurrence), SIGTERM/SIGINT, or when
   runs/<name>/STOP exists: saves model_last.pt first. Resumes from model_last.pt if present.
Run: PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-f5/bin/python -I scripts/f5/train.py --name x --data data/f5_geoff ...
"""
import argparse, datetime, math, os, resource, signal, sys, time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
ROOT = Path(__file__).resolve().parents[2]
PRE = ROOT / "models/hf/F5TTS_v1_Base/F5TTS_v1_Base"


class Stop(Exception):
    pass


def deadline(hhmm):
    h, m = map(int, hhmm.split(":"))
    now = datetime.datetime.now()
    t = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if t <= now:
        t += datetime.timedelta(days=1)
    return t.timestamp()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", required=True, help="dir with raw.arrow, duration.json (build_dataset.py)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-frames", type=int, default=19200, help="frames per batch (24k/256 hop = 93.75 fps)")
    ap.add_argument("--max-samples", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--max-updates", type=int, default=3000)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--last-every", type=int, default=250)
    ap.add_argument("--keep-last", type=int, default=3)
    ap.add_argument("--ema-beta", type=float, default=0.99)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--stop-at", help="HH:MM local; stop cleanly (after saving last) at the first update past it")
    ap.add_argument("--log-samples", action="store_true")
    a = ap.parse_args()

    run = ROOT / "runs" / a.name
    ck = run / "ckpts"
    ck.mkdir(parents=True, exist_ok=True)
    dst = ck / "pretrained_model_1250000.safetensors"
    if not dst.exists():
        os.symlink(PRE / "model_1250000.safetensors", dst)
    stop_t = deadline(a.stop_at) if a.stop_at else None
    stop_file = run / "STOP"
    sig = {"stop": False}
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: sig.update(stop=True))

    import torch
    from datasets import Dataset as HFArrow
    from f5_tts.model import CFM, DiT, Trainer
    from f5_tts.model.dataset import CustomDataset, DynamicBatchSampler
    from f5_tts.model.utils import get_tokenizer
    import json
    from torch.utils.data import SequentialSampler

    mel = dict(n_fft=1024, hop_length=256, win_length=1024, n_mel_channels=100, target_sample_rate=24000, mel_spec_type="vocos")
    vocab_map, vocab_size = get_tokenizer(str(PRE / "vocab.txt"), "custom")
    model = CFM(
        transformer=DiT(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4,
                        text_num_embeds=vocab_size, mel_dim=100),
        mel_spec_kwargs=mel, vocab_char_map=vocab_map)
    data = Path(a.data)
    ds = CustomDataset(HFArrow.from_file(str(data / "raw.arrow")),
                       durations=json.load(open(data / "duration.json"))["duration"], **mel)
    n_batches = len(DynamicBatchSampler(SequentialSampler(ds), a.batch_frames, max_samples=a.max_samples,
                                        random_seed=666, drop_residual=False))
    epochs = math.ceil(a.max_updates * a.grad_accum / n_batches) + 1
    print(f"clips={len(ds)} batches/epoch={n_batches} epochs={epochs} max_updates={a.max_updates}", flush=True)

    trainer = Trainer(
        model, epochs, a.lr, num_warmup_updates=a.warmup, save_per_updates=a.save_every,
        keep_last_n_checkpoints=a.keep_last, checkpoint_path=str(ck), batch_size_per_gpu=a.batch_frames,
        batch_size_type="frame", max_samples=a.max_samples, grad_accumulation_steps=a.grad_accum,
        max_grad_norm=1.0, logger=None, log_samples=a.log_samples, last_per_updates=a.last_every,
        accelerate_kwargs=dict(mixed_precision="no"), ema_kwargs=dict(beta=a.ema_beta),
        mel_spec_type="vocos", is_local_vocoder=True,
        local_vocoder_path=str(ROOT / "models/hf/vocos-mel-24khz"))
    print("device:", trainer.accelerator.device, "mixed_precision:", trainer.accelerator.mixed_precision, flush=True)

    t0 = time.time()
    state = {"last": t0, "n": 0}
    orig_log = trainer.accelerator.log

    def log(values, step=None, **kw):
        now = time.time()
        state["n"] += 1
        if step is not None and (state["n"] <= 5 or step % 10 == 0):
            mem = torch.mps.driver_allocated_memory() / 2**30 if torch.backends.mps.is_available() else 0
            print(f"[upd {step}] loss={values['loss']:.4f} lr={values['lr']:.2e} "
                  f"{now - state['last']:.2f}s/upd(last) avg={(now - t0) / state['n']:.2f}s mps_driver={mem:.1f}GB "
                  f"rss_peak={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30:.1f}GB", flush=True)
        state["last"] = now
        why = None
        if step is not None:
            if step >= a.max_updates: why = "max-updates"
            elif sig["stop"]: why = "signal"
            elif stop_file.exists(): why = "STOP file"
            elif stop_t and now >= stop_t: why = "stop-at"
        if why:
            print(f"stopping ({why}) at update {step}: saving model_last.pt", flush=True)
            trainer.save_checkpoint(step, last=True)
            raise Stop(why)

    trainer.accelerator.log = log
    try:
        trainer.train(ds, num_workers=a.num_workers, resumable_with_seed=666)
    except Stop as e:
        print("clean stop:", e, flush=True)
        os._exit(0)  # dataloader workers are persistent; skip their teardown


if __name__ == "__main__":
    main()
