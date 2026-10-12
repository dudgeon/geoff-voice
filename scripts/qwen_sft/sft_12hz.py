# Based on QwenLM/Qwen3-TTS finetuning/sft_12hz.py (Apache-2.0, Alibaba Qwen team).
# Patched for Apple Silicon (PyTorch MPS), no Accelerate. See notes in the project report.
import argparse
import datetime
import json
import math
import os
import random
import shutil
import signal
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import librosa
import torch
from dataset import TTSDataset
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
from safetensors.torch import load_file, save_file
from transformers import AutoConfig

SPK_ROW = 3000


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def mem_gb(dev):
    if dev.type == "mps":
        return (torch.mps.current_allocated_memory() / 2**30, torch.mps.driver_allocated_memory() / 2**30)
    return (0.0, 0.0)


class SRAdamW:
    """AdamW for bf16 params: moments kept in the param dtype (bf16), update computed in fp32 and
    written back with stochastic rounding (plain bf16 rounding swallows lr~1e-5 updates)."""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, stochastic=True):
        self.params = [p for p in params if p.requires_grad]
        self.lr, self.betas, self.eps, self.wd, self.sr = lr, betas, eps, weight_decay, stochastic
        self.t = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None

    CHUNK = 1 << 24  # elements per fp32 working chunk; whole-tensor fp32 temporaries thrash the MPS allocator

    @torch.no_grad()
    def step(self):
        self.t += 1
        b1, b2 = self.betas
        bc1, bc2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            pf, gf, mf, vf = p.view(-1), p.grad.view(-1), m.view(-1), v.view(-1)
            for s0 in range(0, pf.numel(), self.CHUNK):
                sl = slice(s0, s0 + self.CHUNK)
                g = gf[sl].float()
                m32 = mf[sl].float().mul_(b1).add_(g, alpha=1 - b1)
                v32 = vf[sl].float().mul_(b2).addcmul_(g, g, value=1 - b2)
                mf[sl] = m32
                vf[sl] = v32
                upd = (m32 / bc1).div_((v32 / bc2).sqrt_().add_(self.eps))
                new = pf[sl].float().mul_(1 - self.lr * self.wd).sub_(upd, alpha=self.lr)
                if p.dtype == torch.bfloat16 and self.sr:
                    x = new.view(torch.int32)
                    x = (x + torch.randint(0, 65536, x.shape, dtype=torch.int32, device=x.device)) & -65536
                    new = x.view(torch.float32)
                pf[sl] = new.to(p.dtype)

    def state_dict(self):
        return {"t": self.t, "m": [t.cpu() for t in self.m], "v": [t.cpu() for t in self.v]}

    def load_state_dict(self, sd):
        self.t = sd["t"]
        for a, b in zip(self.m, sd["m"]):
            a.copy_(b)
        for a, b in zip(self.v, sd["v"]):
            a.copy_(b)


def lr_at(step, base, warmup, total, min_ratio=0.1):
    if step < warmup:
        return base * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))


def parse_stop_at(s):
    h, m = map(int, s.split(":"))
    now = datetime.datetime.now()
    t = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if t <= now:
        t += datetime.timedelta(days=1)
    return t.timestamp()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_model_path", default="models/hf/Qwen3-TTS-12Hz-1.7B-Base")
    ap.add_argument("--output_model_path", default="output")
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup_steps", type=int, default=10, help="optimizer steps")
    ap.add_argument("--num_epochs", type=int, default=8)
    ap.add_argument("--speaker", "--speaker_name", dest="speaker", default="geoff")
    ap.add_argument("--spk_clips", type=int, default=64, help="speaker embedding = mean over up to N training clips")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--optimizer", default="sr", choices=["sr", "torch"], help="sr: stochastic-rounding AdamW (bf16); torch: torch AdamW")
    ap.add_argument("--save_every_steps", type=int, default=0, help="K optimizer steps; 0 = epoch checkpoints only")
    ap.add_argument("--max_steps", type=int, default=0, help="stop after this many optimizer steps (smoke tests)")
    ap.add_argument("--max-minutes", dest="max_minutes", type=float, default=0)
    ap.add_argument("--stop-at", dest="stop_at", default="", help="HH:MM wall clock (next occurrence)")
    ap.add_argument("--resume", action="store_true", help="continue from <output>/latest if it exists")
    ap.add_argument("--text_proj", default="auto", choices=["auto", "on", "off"], help="auto: apply talker.text_projection only if dims differ (0.6B); stock = off")
    ap.add_argument("--log", default="")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t_start = time.time()
    deadline = None
    if args.max_minutes:
        deadline = t_start + args.max_minutes * 60
    if args.stop_at:
        sa = parse_stop_at(args.stop_at)
        deadline = min(deadline, sa) if deadline else sa

    dev = pick_device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    out_root = args.output_model_path
    os.makedirs(out_root, exist_ok=True)
    log_f = open(args.log or os.path.join(out_root, "train.jsonl"), "a")

    def log(**kw):
        kw["t"] = round(time.time() - t_start, 1)
        log_f.write(json.dumps(kw) + "\n")
        log_f.flush()
        print(json.dumps(kw), flush=True)

    MODEL_PATH = args.init_model_path
    qwen3tts = Qwen3TTSModel.from_pretrained(MODEL_PATH, dtype=dtype, attn_implementation=args.attn)
    config = AutoConfig.from_pretrained(MODEL_PATH)
    model = qwen3tts.model

    latest = os.path.join(out_root, "latest")
    state = None
    if args.resume and os.path.exists(os.path.join(latest, "train_state.pt")):
        sd = load_file(os.path.join(latest, "model.safetensors"))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
        assert all(k.startswith("speaker_encoder") for k in missing), missing[:5]
        state = torch.load(os.path.join(latest, "train_state.pt"), map_location="cpu")
        log(event="resume", step=state["step"])
    tcfg = config.talker_config
    use_text_proj = args.text_proj == "on" or (args.text_proj == "auto" and tcfg.text_hidden_size != tcfg.hidden_size)
    model.to(dev)
    model.train()
    if args.grad_ckpt:
        model.talker.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        log(event="grad_ckpt", talker_model=bool(model.talker.model.gradient_checkpointing),
            code_predictor=bool(getattr(model.talker.code_predictor.model, "gradient_checkpointing", False)))

    rows = [json.loads(l) for l in open(args.train_jsonl)]
    dataset = TTSDataset(rows, qwen3tts.processor, config)
    n = len(dataset)

    # speaker embedding: centroid over up to N training clips (stock: first sample only)
    if state is not None:
        spk = state["spk"].to(dev, dtype)
    else:
        idx = sorted(random.Random(args.seed).sample(range(n), min(args.spk_clips, n)))
        embs = []
        with torch.no_grad():
            for i in idx:
                wav, sr = librosa.load(rows[i]["audio"], sr=None, mono=True)
                mel = dataset.extract_mels(audio=wav, sr=int(sr)).to(dev, dtype)
                embs.append(model.speaker_encoder(mel).float())
        spk = torch.cat(embs).mean(0, keepdim=True).to(dtype)  # (1, hidden)
        log(event="speaker_embedding", clips=len(idx), norm=float(spk.float().norm()),
            first_vs_mean_cos=float(torch.nn.functional.cosine_similarity(embs[0], spk.float()).item()))

    for n_, p in model.named_parameters():
        if n_.startswith("speaker_encoder"):
            p.requires_grad_(False)
    params = [p for n_, p in model.named_parameters() if p.requires_grad]
    if args.optimizer == "sr":
        opt = SRAdamW(params, lr=args.lr, weight_decay=0.01, stochastic=(dtype == torch.bfloat16))
    else:
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    step = 0
    if state is not None:
        step = state["step"]
        opt.load_state_dict(state["opt"])

    mb_per_epoch = math.ceil(n / args.batch_size)
    spe = math.ceil(mb_per_epoch / args.grad_accum)  # optimizer steps per epoch
    total = spe * args.num_epochs
    log(event="start", clips=n, steps_per_epoch=spe, total_steps=total, device=str(dev), dtype=args.dtype,
        attn=args.attn, optimizer=type(opt).__name__, step=step)

    def epoch_batches(ep):
        perm = list(range(n))
        random.Random(args.seed * 1000 + ep).shuffle(perm)
        return [perm[i:i + args.batch_size] for i in range(0, n, args.batch_size)]

    def save(dirpath, with_state):
        tmp = dirpath + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        for f in os.listdir(MODEL_PATH):
            src = os.path.join(MODEL_PATH, f)
            if f in ("model.safetensors", "config.json") or f.startswith("."):
                continue
            if os.path.isdir(src):
                shutil.copytree(src, os.path.join(tmp, f))
            else:
                shutil.copy2(src, os.path.join(tmp, f))
        cfg = json.load(open(os.path.join(MODEL_PATH, "config.json"), encoding="utf-8"))
        cfg["tts_model_type"] = "custom_voice"
        tc = cfg.get("talker_config", {})
        tc["spk_id"] = {args.speaker.lower(): SPK_ROW}  # lowercase: mlx-audio looks up .lower()
        tc["spk_is_dialect"] = {args.speaker.lower(): False}
        cfg["talker_config"] = tc
        json.dump(cfg, open(os.path.join(tmp, "config.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        sdict = {k: v.detach().to("cpu").contiguous() for k, v in model.state_dict().items()
                 if not k.startswith("speaker_encoder")}
        w = sdict["talker.model.codec_embedding.weight"]
        w[SPK_ROW] = spk[0].detach().to("cpu").to(w.dtype)
        save_file(sdict, os.path.join(tmp, "model.safetensors"), metadata={"format": "pt"})
        if with_state:
            torch.save({"step": step, "opt": opt.state_dict(), "spk": spk.cpu()}, os.path.join(tmp, "train_state.pt"))
        shutil.rmtree(dirpath, ignore_errors=True)
        os.rename(tmp, dirpath)

    stop = {"why": None}

    def on_term(signum, frame):
        stop["why"] = "signal"
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    end_of_epoch = False
    while step < total and not stop["why"]:
        ep, off = divmod(step, spe)
        batches = epoch_batches(ep)[off * args.grad_accum * args.batch_size // args.batch_size:]
        for g0 in range(0, len(batches), args.grad_accum):
            group = batches[g0:g0 + args.grad_accum]
            t0 = time.time()
            lr = lr_at(step, args.lr, args.warmup_steps, total)
            if isinstance(opt, SRAdamW):
                opt.lr = lr
            else:
                for pg in opt.param_groups:
                    pg["lr"] = lr
            tot_loss, ntok, t_bwd = 0.0, 0, 0.0
            for ids in group:
                batch = dataset.collate_fn([dataset[i] for i in ids])
                batch = {k: v.to(dev) for k, v in batch.items()}
                input_ids = batch["input_ids"]
                codec_ids = batch["codec_ids"]
                text_embedding_mask = batch["text_embedding_mask"]
                codec_embedding_mask = batch["codec_embedding_mask"]
                attention_mask = batch["attention_mask"]
                codec_0_labels = batch["codec_0_labels"]
                codec_mask = batch["codec_mask"]

                speaker_embedding = spk.expand(input_ids.shape[0], -1)
                input_text_ids = input_ids[:, :, 0]
                input_codec_ids = input_ids[:, :, 1]
                te = model.talker.model.text_embedding(input_text_ids)
                if use_text_proj:
                    # needed only when text hidden != talker hidden (0.6B: 2048 vs 1024; stock crashes there).
                    # On 1.7B projecting (matching inference) trained worse in the smoke test: runaway generation
                    te = model.talker.text_projection(te)
                input_text_embedding = te * text_embedding_mask
                input_codec_embedding = model.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
                input_codec_embedding[:, 6, :] = speaker_embedding
                input_embeddings = input_text_embedding + input_codec_embedding
                for i in range(1, 16):
                    ce = model.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
                    input_embeddings = input_embeddings + ce * codec_mask.unsqueeze(-1)

                outputs = model.talker(
                    inputs_embeds=input_embeddings[:, :-1, :],
                    attention_mask=attention_mask[:, :-1],
                    labels=codec_0_labels[:, 1:],
                    output_hidden_states=True,
                    use_cache=False,
                )
                hidden_states = outputs.hidden_states[0][-1]
                talker_hidden_states = hidden_states[codec_mask[:, :-1]]
                talker_codec_ids = codec_ids[codec_mask]
                _, sub_loss = model.talker.forward_sub_talker_finetune(talker_codec_ids, talker_hidden_states)
                loss = outputs.loss + 0.3 * sub_loss
                tf = time.time()
                (loss / len(group)).backward()
                if dev.type == "mps":
                    torch.mps.synchronize()
                t_bwd = time.time() - tf
                tot_loss += float(loss.detach()) / len(group)
                ntok += int(codec_mask.sum())
                del outputs, loss, sub_loss, hidden_states, talker_hidden_states
            to = time.time()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if dev.type == "mps":
                torch.mps.synchronize()
            t_opt = time.time() - to
            if dev.type == "mps":
                torch.mps.empty_cache()  # keep the allocator from hoarding (driver mem grew to 26 GB)
            step += 1
            cur, drv = mem_gb(dev)
            finite = math.isfinite(tot_loss) and math.isfinite(float(gn))
            log(step=step, epoch=ep, loss=round(tot_loss, 4), lr=lr, grad_norm=round(float(gn), 3),
                sec_step=round(time.time() - t0, 2), sec_bwd_last=round(t_bwd, 2), sec_opt=round(t_opt, 2), frames=ntok, mps_alloc_gb=round(cur, 2),
                mps_driver_gb=round(drv, 2), finite=finite)
            if not finite:
                stop["why"] = "non_finite"
                break
            end_of_epoch = (step % spe == 0)
            if end_of_epoch:
                save(os.path.join(out_root, f"checkpoint-epoch-{step // spe - 1}"), False)
                log(event="epoch_checkpoint", epoch=step // spe - 1, step=step)
            elif args.save_every_steps and step % args.save_every_steps == 0:
                save(latest, True)
                log(event="step_checkpoint", step=step)
            if args.max_steps and step >= args.max_steps:
                stop["why"] = "max_steps"
            elif deadline and time.time() >= deadline:
                stop["why"] = "deadline"
            if stop["why"] or step >= total:
                break
    if stop["why"] == "non_finite":
        log(event="stop", why="non_finite", step=step)
        sys.exit(3)
    t0 = time.time()
    save(latest, True)
    log(event="stop", why=stop["why"] or "done", step=step, save_s=round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
