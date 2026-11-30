"""Fine-tune Flan-T5-small for two jobs at once (multitask, the job is named in the input):

  translate: <words so far> [<unknown word>] <words after>   ->  a word the rules know, or "none"
  choose: <request> | product: <product text>                ->  "yes" / "no"

    python training/train_t5.py [--epochs 3] [--batch 32]

fp32 on purpose: T5 overflows in fp16, and the GTX 1650 has no bf16.
Saves models/flan_t5_agentx/ (Hugging Face format; export_onnx.py turns it into ONNX).
"""
import argparse
import json
import os
import random
import time

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "models", "flan_t5_agentx")


def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]


def choose_src(query, product):
    return f"choose: {query} | product: {product}"


def build(split, n_choose, rng):
    rows = [(r["src"], r["tgt"]) for r in load(f"translator_{split}.jsonl")]
    ch = load(f"chooser_{split}.jsonl")
    rng.shuffle(ch)
    rows += [(choose_src(r["query"], r["product"]), "yes" if r["label"] else "no") for r in ch[:n_choose]]
    rng.shuffle(rows)
    return rows


@torch.no_grad()
def evaluate(model, tok, rows, device, bs=64):
    model.eval()
    ok_t = n_t = ok_c = n_c = 0
    ok_none = n_none = 0
    for i in range(0, len(rows), bs):
        batch = rows[i:i + bs]
        enc = tok([s for s, _ in batch], return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        out = model.generate(**enc, max_new_tokens=8, num_beams=1)
        preds = tok.batch_decode(out, skip_special_tokens=True)
        for (s, t), p in zip(batch, preds):
            if s.startswith("translate:"):
                n_t += 1
                ok_t += p.strip() == t
                if t == "none":
                    n_none += 1
                    ok_none += p.strip() == "none"
            else:
                n_c += 1
                ok_c += p.strip() == t
    model.train()
    return ok_t / max(n_t, 1), ok_none / max(n_none, 1), ok_c / max(n_c, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--n-choose", type=int, default=40000)
    ap.add_argument("--base", default="google/flan-t5-small")
    args = ap.parse_args()
    rng = random.Random(0)
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

    tok = AutoTokenizer.from_pretrained(args.base)
    model = T5ForConditionalGeneration.from_pretrained(args.base).to(device)
    train = build("train", args.n_choose, rng)
    val = build("val", 2000, rng)[:3000]
    print(f"train {len(train)}  val {len(val)}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * (len(train) // args.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 300) * max(0.0, 1 - s / steps))
    model.train()
    step, t0 = 0, time.time()
    best = -1
    for ep in range(args.epochs):
        rng.shuffle(train)
        # bucket by length for speed
        order = sorted(range(len(train)), key=lambda i: len(train[i][0]))
        batches = [order[i:i + args.batch] for i in range(0, len(order), args.batch)]
        rng.shuffle(batches)
        for b in batches:
            src = [train[i][0] for i in b]
            tgt = [train[i][1] for i in b]
            enc = tok(src, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            lab = tok(tgt, return_tensors="pt", padding=True, truncation=True, max_length=12).input_ids.to(device)
            lab[lab == tok.pad_token_id] = -100
            loss = model(**enc, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 200 == 0:
                print(f"ep {ep} step {step}/{steps} loss {loss.item():.4f}  {time.time() - t0:.0f}s", flush=True)
        acc_t, acc_none, acc_c = evaluate(model, tok, val, device)
        print(f"== epoch {ep}: translate acc {acc_t:.4f} (none {acc_none:.4f})  choose acc {acc_c:.4f}", flush=True)
        score = acc_t + acc_c
        if score > best:
            best = score
            os.makedirs(OUT, exist_ok=True)
            model.save_pretrained(OUT)
            tok.save_pretrained(OUT)
            with open(os.path.join(OUT, "val_metrics.json"), "w") as fh:
                json.dump({"epoch": ep, "translate_acc": acc_t, "none_acc": acc_none, "choose_acc": acc_c}, fh)
    print("saved", OUT)


if __name__ == "__main__":
    main()
