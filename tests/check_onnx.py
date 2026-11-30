"""Check that the shipped int8 ONNX translator gives the same answers as the trained model.

    python tests/check_onnx.py [N]

Compares, on N validation examples, the PyTorch checkpoint (models/flan_t5_agentx) against
models/onnx/ as the agent runs it, and prints both accuracies, their agreement and speed.
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "agent"))
sys.stdout.reconfigure(encoding="utf-8")

import models  # noqa: E402


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "translator_val.jsonl"), encoding="utf-8")][:n]
    tr = models.Translator()
    t0 = time.perf_counter()
    onnx_out = [tr.generate(r["src"]) for r in rows]
    ms = 1000 * (time.perf_counter() - t0) / len(rows)
    ok_onnx = sum(o == r["tgt"] for o, r in zip(onnx_out, rows))
    line = f"ONNX int8: {ok_onnx}/{len(rows)} correct ({ok_onnx / len(rows):.1%}), {ms:.1f} ms per translation"
    try:
        import torch
        from transformers import AutoTokenizer, T5ForConditionalGeneration
        d = os.path.join(ROOT, "models", "flan_t5_agentx")
        tok = AutoTokenizer.from_pretrained(d)
        m = T5ForConditionalGeneration.from_pretrained(d).eval()
        ref = []
        with torch.no_grad():
            for i in range(0, len(rows), 64):
                b = rows[i:i + 64]
                enc = tok([r["src"] for r in b], return_tensors="pt", padding=True)
                ref += [s.strip() for s in tok.batch_decode(m.generate(**enc, max_new_tokens=8), skip_special_tokens=True)]
        ok_ref = sum(o == r["tgt"] for o, r in zip(ref, rows))
        agree = sum(a == b for a, b in zip(ref, onnx_out))
        line += (f"\nPyTorch fp32: {ok_ref}/{len(rows)} correct ({ok_ref / len(rows):.1%})"
                 f"\nagreement ONNX vs PyTorch: {agree / len(rows):.1%}")
    except ImportError:
        pass
    print(line)
    bad = [(r["src"], r["tgt"], o) for o, r in zip(onnx_out, rows) if o != r["tgt"]][:10]
    for b in bad:
        print("  miss:", b)


if __name__ == "__main__":
    main()
