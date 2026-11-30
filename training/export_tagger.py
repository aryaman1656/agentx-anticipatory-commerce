"""Export the v2 span tagger to ONNX (int8) for the CPU.

    python training/export_tagger.py

Writes models/onnx/tagger.onnx, tagger_tokenizer.json, tagger_labels.json.
"""
import json
import os
import shutil

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForTokenClassification, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "models", "tagger")
OUT = os.path.join(ROOT, "models", "onnx")


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.m(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits


class Wrap2(torch.nn.Module):              # T5 encoder taggers take no token types
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask).logits


def main():
    import sys
    global SRC
    if len(sys.argv) > 1:
        SRC = os.path.join(ROOT, "models", sys.argv[1])
    tok = AutoTokenizer.from_pretrained(SRC)
    m = AutoModelForTokenClassification.from_pretrained(SRC).eval()
    e = tok([["black", "Pacevo", "hoody"]], is_split_into_words=True, return_tensors="pt")
    t5 = m.config.model_type == "t5"
    tmp = os.path.join(OUT, "tagger.fp32.onnx")
    if t5:
        mod, args, names = Wrap2(m), (e.input_ids, e.attention_mask), ["input_ids", "attention_mask"]
    else:
        tt = e.get("token_type_ids", torch.zeros_like(e.input_ids))
        mod, args, names = Wrap(m), (e.input_ids, e.attention_mask, tt), ["input_ids", "attention_mask", "token_type_ids"]
    with torch.no_grad():
        torch.onnx.export(mod, args, tmp, input_names=names, output_names=["logits"],
                          dynamic_axes={k: {0: "b", 1: "s"} for k in names + ["logits"]},
                          opset_version=17, dynamo=False)
    kw = {}
    if t5:   # same lesson as v1's translator: keep T5's outlier-heavy "wo" layers in fp32
        import onnx
        g = onnx.load(tmp)
        kw["nodes_to_exclude"] = [n.name for n in g.graph.node if n.op_type == "MatMul" and "/wo/" in n.name]
    quantize_dynamic(tmp, os.path.join(OUT, "tagger.onnx"), weight_type=QuantType.QInt8, per_channel=True, **kw)
    os.remove(tmp)
    tok.save_pretrained(os.path.join(OUT, "_tmp_tok"))
    shutil.copy(os.path.join(OUT, "_tmp_tok", "tokenizer.json"), os.path.join(OUT, "tagger_tokenizer.json"))
    shutil.rmtree(os.path.join(OUT, "_tmp_tok"))
    labels = [m.config.id2label[i] for i in range(len(m.config.id2label))]
    with open(os.path.join(OUT, "tagger_labels.json"), "w", encoding="utf-8") as fh:
        json.dump(labels, fh, ensure_ascii=False)
    print(f"tagger.onnx: {os.path.getsize(os.path.join(OUT, 'tagger.onnx')) / 1e6:.1f} MB, {len(labels)} labels")


if __name__ == "__main__":
    main()
