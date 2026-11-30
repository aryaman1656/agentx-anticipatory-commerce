"""Export the fine-tuned models to ONNX and shrink them to int8.

    python training/export_onnx.py [--chooser minilm_chooser]

Writes models/onnx/: t5_encoder.onnx, t5_decoder.onnx, t5_tokenizer.json, chooser.onnx,
chooser_tokenizer.json. At run time only onnxruntime + tokenizers + numpy are needed.
"""
import argparse
import os
import shutil

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer, T5ForConditionalGeneration

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "models", "onnx")
QUANT = True
QUANT_KW = {}


class Enc(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m.encoder

    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


class Dec(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.dec, self.head, self.scale = m.decoder, m.lm_head, m.config.d_model ** -0.5
        self.tied = m.config.tie_word_embeddings

    def forward(self, decoder_input_ids, encoder_hidden_states, encoder_attention_mask):
        h = self.dec(input_ids=decoder_input_ids, encoder_hidden_states=encoder_hidden_states,
                     encoder_attention_mask=encoder_attention_mask, use_cache=False).last_hidden_state
        if self.tied:
            h = h * self.scale
        return self.head(h)


class Cross(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.m(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits


def export(module, args, names, outs, axes, path):
    tmp = path.replace(".onnx", ".fp32.onnx")
    with torch.no_grad():
        torch.onnx.export(module, args, tmp, input_names=names, output_names=outs,
                          dynamic_axes=axes, opset_version=17, dynamo=False)
    if QUANT:
        kw = {}
        if "t5_" in os.path.basename(path):
            # T5's feed-forward output layers ("wo") hold outlier weights that int8 ruins:
            # keep them in fp32, quantise everything else per channel
            import onnx
            g = onnx.load(tmp)
            kw = {"per_channel": True,
                  "nodes_to_exclude": [n.name for n in g.graph.node if n.op_type == "MatMul" and "/wo/" in n.name]}
        quantize_dynamic(tmp, path, weight_type=QuantType.QInt8, **kw)
        os.remove(tmp)
    else:
        os.replace(tmp, path)
    print(f"{os.path.basename(path)}: {os.path.getsize(path) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t5", default="flan_t5_agentx")
    ap.add_argument("--chooser", default="minilm_chooser")
    ap.add_argument("--no-quant", action="store_true")
    a = ap.parse_args()
    global QUANT
    QUANT = not a.no_quant
    os.makedirs(OUT, exist_ok=True)

    t5dir = os.path.join(ROOT, "models", a.t5)
    if os.path.isdir(t5dir):
        tok = AutoTokenizer.from_pretrained(t5dir)
        m = T5ForConditionalGeneration.from_pretrained(t5dir).eval()
        ids = tok(["translate: hello [maroonish] hoodie"], return_tensors="pt")
        export(Enc(m), (ids.input_ids, ids.attention_mask), ["input_ids", "attention_mask"],
               ["hidden"], {"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"},
                            "hidden": {0: "b", 1: "s"}}, os.path.join(OUT, "t5_encoder.onnx"))
        hid = m.encoder(input_ids=ids.input_ids, attention_mask=ids.attention_mask).last_hidden_state
        dec_ids = torch.zeros((1, 2), dtype=torch.long)
        D = Dec(m)
        with torch.no_grad():   # match the library's own forward (output scaling differs by version)
            ref = m(encoder_outputs=(hid,), attention_mask=ids.attention_mask, decoder_input_ids=dec_ids).logits
            if (D(dec_ids, hid, ids.attention_mask) - ref).abs().max() > 1e-3:
                D.tied = not D.tied
            assert (D(dec_ids, hid, ids.attention_mask) - ref).abs().max() < 1e-3
        export(D, (dec_ids, hid, ids.attention_mask),
               ["decoder_input_ids", "encoder_hidden_states", "encoder_attention_mask"], ["logits"],
               {"decoder_input_ids": {0: "b", 1: "t"}, "encoder_hidden_states": {0: "b", 1: "s"},
                "encoder_attention_mask": {0: "b", 1: "s"}, "logits": {0: "b", 1: "t"}},
               os.path.join(OUT, "t5_decoder.onnx"))
        shutil.copy(os.path.join(t5dir, "tokenizer.json"), os.path.join(OUT, "t5_tokenizer.json"))

    cdir = os.path.join(ROOT, "models", a.chooser)
    if os.path.isdir(cdir):
        tok = AutoTokenizer.from_pretrained(cdir)
        m = AutoModelForSequenceClassification.from_pretrained(cdir).eval()
        e = tok(["black hoodie"], ["Urbanyx hoodie black"], return_tensors="pt")
        tt = e.get("token_type_ids", torch.zeros_like(e.input_ids))
        export(Cross(m), (e.input_ids, e.attention_mask, tt),
               ["input_ids", "attention_mask", "token_type_ids"], ["score"],
               {"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"},
                "token_type_ids": {0: "b", 1: "s"}, "score": {0: "b"}},
               os.path.join(OUT, "chooser.onnx"))
        tok.save_pretrained(os.path.join(OUT, "_tmp_tok"))
        shutil.copy(os.path.join(OUT, "_tmp_tok", "tokenizer.json"), os.path.join(OUT, "chooser_tokenizer.json"))
        shutil.rmtree(os.path.join(OUT, "_tmp_tok"))
        import json
        with open(os.path.join(OUT, "chooser_config.json"), "w") as fh:
            # chooser v2 was trained with colour words in the product text
            json.dump({"model": a.chooser, "colour_words": a.chooser.endswith("_v2")}, fh)


if __name__ == "__main__":
    main()
