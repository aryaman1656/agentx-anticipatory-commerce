"""Fine-tune the v2 span tagger: MiniLM (6 layers) + a token-classification head.

    python training/train_tagger.py [--epochs 4] [--batch 64]

Each word of the request so far gets one label: <keep> (the rules read it), none (filler), or the
canonical word(s) the rules should read instead. The label sits on the word's first sub-word.
Saves the best model (by accuracy on words that need translating) to models/tagger.
"""
import argparse
import json
import math
import os
import random
import time

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "models", "tagger")
MAXLEN = 64


def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]


def encode(tok, rows, lab2id):
    enc = tok([r["words"] for r in rows], is_split_into_words=True, truncation=True,
              max_length=MAXLEN, padding=True, return_tensors="pt")
    labels = torch.full(enc.input_ids.shape, -100, dtype=torch.long)
    for b, r in enumerate(rows):
        seen = set()
        for t, w in enumerate(enc.word_ids(b)):
            if w is not None and w not in seen:
                seen.add(w)
                labels[b, t] = lab2id[r["labels"][w]]
    enc["labels"] = labels
    return enc


def evaluate(model, tok, rows, lab2id, dev, bs=128):
    model.eval()
    keep, none = lab2id["<keep>"], lab2id["none"]
    tot = ok = tr_tot = tr_ok = no_tot = no_ok = 0
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            e = encode(tok, rows[i:i + bs], lab2id).to(dev)
            pred = model(input_ids=e["input_ids"], attention_mask=e["attention_mask"]).logits.argmax(-1)
            m = e.labels != -100
            y, p = e.labels[m], pred[m]
            tot += m.sum().item(); ok += (y == p).sum().item()
            t = (y != keep) & (y != none)
            tr_tot += t.sum().item(); tr_ok += ((y == p) & t).sum().item()
            n = y == none
            no_tot += n.sum().item(); no_ok += ((y == p) & n).sum().item()
    model.train()
    return {"word_acc": ok / tot, "translate_acc": tr_ok / max(tr_tot, 1), "none_acc": no_ok / max(no_tot, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--out", default="tagger")
    ap.add_argument("--data", default="tagger", help="data/<name>_train.jsonl, _val.jsonl, _labels.json")
    a = ap.parse_args()
    global OUT
    OUT = os.path.join(ROOT, "models", a.out)
    random.seed(0); torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    labels = json.load(open(os.path.join(DATA, f"{a.data}_labels.json"), encoding="utf-8"))
    lab2id = {l: i for i, l in enumerate(labels)}
    train, val = load(f"{a.data}_train.jsonl"), load(f"{a.data}_val.jsonl")
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForTokenClassification.from_pretrained(
        a.base, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=lab2id,
        ignore_mismatched_sizes=True).to(dev)
    head = [p for n, p in model.named_parameters() if n.startswith("classifier")]
    body = [p for n, p in model.named_parameters() if not n.startswith("classifier")]
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr}, {"params": head, "lr": a.lr * 10}], weight_decay=0.01)
    steps = a.epochs * math.ceil(len(train) / a.batch)
    warm = int(0.06 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * max(0.0, (steps - s) / steps))
    best = -1
    step = 0
    t0 = time.time()
    for ep in range(a.epochs):
        train.sort(key=lambda r: len(r["words"]) + random.random() * 4)     # length buckets
        batches = [train[i:i + a.batch] for i in range(0, len(train), a.batch)]
        random.shuffle(batches)
        for bt in batches:
            e = encode(tok, bt, lab2id).to(dev)
            loss = model(input_ids=e["input_ids"], attention_mask=e["attention_mask"], labels=e["labels"]).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 200 == 0:
                print(f"step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
        m = evaluate(model, tok, val, lab2id, dev)
        print(f"epoch {ep + 1}: {m}", flush=True)
        if m["translate_acc"] > best:
            best = m["translate_acc"]
            model.save_pretrained(OUT); tok.save_pretrained(OUT)
            with open(os.path.join(OUT, "val_metrics.json"), "w") as fh:
                json.dump(dict(m, epoch=ep + 1), fh)
    print("best translate_acc", best)


if __name__ == "__main__":
    main()
