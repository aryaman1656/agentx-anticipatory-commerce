"""Fine-tune the MiniLM cross-encoder chooser (cross-encoder/ms-marco-MiniLM-L-6-v2):
(request, product) -> one relevance score. Trained on near-miss pairs (the right product next
to products that differ in one or two details).

    python training/train_crossencoder.py [--base cross-encoder/ms-marco-MiniLM-L-6-v2] [--out name]

Saves models/<out>/ and reports top-1 accuracy: how often the right product scores highest
among its near misses (the job it does in the end ladder).
"""
import argparse
import json
import os
import random
import time
from collections import defaultdict

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]


@torch.no_grad()
def top1(model, tok, rows, device, bs=128):
    model.eval()
    scores = []
    for i in range(0, len(rows), bs):
        b = rows[i:i + bs]
        enc = tok([r["query"] for r in b], [r["product"] for r in b], return_tensors="pt",
                  padding=True, truncation=True, max_length=160).to(device)
        scores += model(**enc).logits.view(-1).tolist()
    groups = defaultdict(list)
    for r, s in zip(rows, scores):
        groups[r["query"]].append((s, r["label"]))
    ok = sum(max(g)[1] == 1 for g in groups.values() if any(l for _, l in g))
    model.train()
    return ok / max(1, sum(1 for g in groups.values() if any(l for _, l in g)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--out", default="minilm_chooser")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-train", type=int, default=80000)
    args = ap.parse_args()
    out = os.path.join(ROOT, "models", args.out)
    rng = random.Random(0)
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(args.base, num_labels=1).to(device)
    train = load("chooser_train.jsonl")[:args.max_train]
    val = load("chooser_val.jsonl")
    print(f"device {device}  train {len(train)}  val {len(val)}  before: top1 {top1(model, tok, val, device):.4f}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * (len(train) // args.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 300) * max(0.0, 1 - s / steps))
    lossf = torch.nn.BCEWithLogitsLoss()
    step, t0, best = 0, time.time(), -1
    model.train()
    for ep in range(args.epochs):
        rng.shuffle(train)
        for i in range(0, len(train) - args.batch + 1, args.batch):
            b = train[i:i + args.batch]
            enc = tok([r["query"] for r in b], [r["product"] for r in b], return_tensors="pt",
                      padding=True, truncation=True, max_length=160).to(device)
            y = torch.tensor([float(r["label"]) for r in b], device=device)
            loss = lossf(model(**enc).logits.view(-1), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 300 == 0:
                print(f"ep {ep} step {step}/{steps} loss {loss.item():.4f}  {time.time() - t0:.0f}s", flush=True)
        acc = top1(model, tok, val, device)
        print(f"== epoch {ep}: chooser top-1 {acc:.4f}", flush=True)
        if acc > best:
            best = acc
            os.makedirs(out, exist_ok=True)
            model.save_pretrained(out)
            tok.save_pretrained(out)
            with open(os.path.join(out, "val_metrics.json"), "w") as fh:
                json.dump({"epoch": ep, "top1": acc}, fh)
    print("saved", out)


if __name__ == "__main__":
    main()
