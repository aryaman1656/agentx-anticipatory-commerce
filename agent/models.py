"""The two small models, run with ONNX Runtime on the CPU and loaded lazily.

  Translator  Flan-T5-small, fine-tuned. Turns a word the rules don't know into one they do
              ("maroonish" -> "maroon", "joggrs" -> "track pants", "scrap" -> "no wait"), or "none".
              The same model can also score products ("choose: ...") as a backup chooser.
  Chooser     MiniLM-L6 cross-encoder, fine-tuned. Scores (request, product) pairs; used only at
              the end of a request when the rules leave several products.

Nothing here is loaded until it is first needed (the first unknown word, or the first time the
end ladder has to choose). If onnxruntime or the model files are missing, `available()` is
False and the agent runs on rules alone.

Runtime dependencies: onnxruntime, tokenizers, numpy.
"""
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("AGENTX_MODEL_DIR", os.path.join(os.path.dirname(HERE), "models", "onnx"))

STATS = {"translator_loaded": False, "chooser_loaded": False, "translator_calls": 0,
         "translator_cache_hits": 0, "chooser_calls": 0, "load_seconds": 0.0}


def _ort():
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(os.environ.get("AGENTX_THREADS", "4"))
    so.log_severity_level = 3
    return ort, so


def translator_input(left, word, right=""):
    """Same format the model was trained on (training/generate.py)."""
    word = word.strip(",.!?;:\"'()")
    return f"translate: {left} [{word}] {right}".strip()


# general colour words and Hindi names shown to the chooser next to each product's colour,
# so a request saying "burgundy" or "kaala" has something to match
COLOUR_WORDS = {
    "black": "black dark jet kaala kali", "white": "white off-white snow safed",
    "grey": "grey gray charcoal ash slate", "navy": "navy navy-blue dark-blue midnight",
    "blue": "blue sky-blue royal-blue neela", "red": "red crimson scarlet laal",
    "maroon": "maroon burgundy wine dark-red mehroon", "green": "green emerald hara",
    "olive": "olive olive-green army-green khaki-green", "yellow": "yellow mustard lemon peela",
    "pink": "pink rose blush gulabi", "brown": "brown chocolate coffee bhura",
    "beige": "beige cream nude sand khaki", "tan": "tan camel caramel light-brown",
    "gold": "gold golden sunehra", "silver": "silver metallic chrome chandi",
}


def product_text(p, colour_words=False):
    size = f"size {p['size']}" if p["size"] else "one size"
    colour = COLOUR_WORDS.get(p["colour"], p["colour"]) if colour_words else p["colour"]
    return (f"{p['title']}. brand {p['brand']}. {p['category']}. colour {colour}. {size}. "
            f"price {p['price']} rupees")


def _files_present(*names):
    return all(os.path.exists(os.path.join(MODEL_DIR, n)) for n in names)


def available():
    if os.environ.get("AGENTX_MODELS", "1") == "0":
        return False
    try:
        import onnxruntime  # noqa: F401
        import tokenizers   # noqa: F401
        import numpy        # noqa: F401
    except ImportError:
        return False
    return _files_present("t5_encoder.onnx", "t5_decoder.onnx", "t5_tokenizer.json")


def chooser_available():
    return available() and _files_present("chooser.onnx", "chooser_tokenizer.json")


class Translator:
    MAX_NEW = 8

    def __init__(self):
        self._enc = self._dec = self._tok = None
        self.cache = {}

    def _load(self):
        if self._enc is not None:
            return
        t0 = time.perf_counter()
        import numpy as np
        from tokenizers import Tokenizer
        ort, so = _ort()
        self.np = np
        self._tok = Tokenizer.from_file(os.path.join(MODEL_DIR, "t5_tokenizer.json"))
        self._enc = ort.InferenceSession(os.path.join(MODEL_DIR, "t5_encoder.onnx"), so,
                                         providers=["CPUExecutionProvider"])
        self._dec = ort.InferenceSession(os.path.join(MODEL_DIR, "t5_decoder.onnx"), so,
                                         providers=["CPUExecutionProvider"])
        self.yes_id = self._tok.encode("yes", add_special_tokens=False).ids[0]
        self.no_id = self._tok.encode("no", add_special_tokens=False).ids[0]
        STATS["translator_loaded"] = True
        STATS["load_seconds"] += time.perf_counter() - t0

    def _encode(self, texts):
        np = self.np
        encs = [self._tok.encode(t).ids[:128] for t in texts]
        L = max(len(e) for e in encs)
        ids = np.zeros((len(encs), L), dtype=np.int64)
        mask = np.zeros((len(encs), L), dtype=np.int64)
        for i, e in enumerate(encs):
            ids[i, :len(e)] = e
            mask[i, :len(e)] = 1
        hidden = self._enc.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        return hidden, mask

    def generate(self, text):
        self._load()
        np = self.np
        hidden, mask = self._encode([text])
        out = [0]                                   # T5 starts decoding from the pad token
        for _ in range(self.MAX_NEW):
            logits = self._dec.run(None, {"decoder_input_ids": np.array([out], dtype=np.int64),
                                          "encoder_hidden_states": hidden,
                                          "encoder_attention_mask": mask})[0]
            nxt = int(logits[0, -1].argmax())
            if nxt == 1:                            # </s>
                break
            out.append(nxt)
        return self._tok.decode(out[1:], skip_special_tokens=True).strip()

    def translate(self, left, word, right=""):
        key = (left, word.lower(), right)
        if key in self.cache:
            STATS["translator_cache_hits"] += 1
            return self.cache[key]
        STATS["translator_calls"] += 1
        res = self.generate(translator_input(left, word, right))
        self.cache[key] = res
        return res

    def choose_scores(self, query, products):
        """Backup chooser: log-odds of "yes" vs "no" for each product."""
        self._load()
        np = self.np
        texts = [f"choose: {query} | product: {product_text(p)}" for p in products]
        hidden, mask = self._encode(texts)
        start = np.zeros((len(texts), 1), dtype=np.int64)
        logits = self._dec.run(None, {"decoder_input_ids": start, "encoder_hidden_states": hidden,
                                      "encoder_attention_mask": mask})[0][:, 0, :]
        return list(logits[:, self.yes_id] - logits[:, self.no_id])


class CrossChooser:
    def __init__(self):
        self._sess = self._tok = None

    def _load(self):
        if self._sess is not None:
            return
        t0 = time.perf_counter()
        import numpy as np
        from tokenizers import Tokenizer
        ort, so = _ort()
        self.np = np
        self._tok = Tokenizer.from_file(os.path.join(MODEL_DIR, "chooser_tokenizer.json"))
        self._tok.enable_truncation(160)
        self._sess = ort.InferenceSession(os.path.join(MODEL_DIR, "chooser.onnx"), so,
                                          providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._sess.get_inputs()}
        cfg = os.path.join(MODEL_DIR, "chooser_config.json")
        self.colour_words = False
        if os.path.exists(cfg):
            import json
            with open(cfg) as fh:
                self.colour_words = json.load(fh).get("colour_words", False)
        STATS["chooser_loaded"] = True
        STATS["load_seconds"] += time.perf_counter() - t0

    def scores(self, query, products):
        self._load()
        np = self.np
        STATS["chooser_calls"] += 1
        encs = [self._tok.encode(query, product_text(p, self.colour_words)) for p in products]
        L = max(len(e.ids) for e in encs)
        ids = np.zeros((len(encs), L), dtype=np.int64)
        mask = np.zeros_like(ids)
        types = np.zeros_like(ids)
        for i, e in enumerate(encs):
            ids[i, :len(e.ids)] = e.ids
            mask[i, :len(e.ids)] = 1
            types[i, :len(e.ids)] = e.type_ids
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = types
        return list(self._sess.run(None, feed)[0].reshape(-1))


class SpanTagger:
    """v2 translator: MiniLM token classifier over the whole request so far. One forward pass
    labels every word at once (<keep> / none / the canonical word(s) for the rules), with a
    probability, so context decides and the agent knows how sure each translation is."""

    def __init__(self):
        self._sess = self._tok = None
        self.cache = {}

    def _load(self):
        if self._sess is not None:
            return
        t0 = time.perf_counter()
        import json
        import numpy as np
        from tokenizers import Tokenizer
        ort, so = _ort()
        self.np = np
        self._tok = Tokenizer.from_file(os.path.join(MODEL_DIR, "tagger_tokenizer.json"))
        self._tok.no_padding()
        self._tok.no_truncation()
        self._sess = ort.InferenceSession(os.path.join(MODEL_DIR, "tagger.onnx"), so,
                                          providers=["CPUExecutionProvider"])
        with open(os.path.join(MODEL_DIR, "tagger_labels.json"), encoding="utf-8") as fh:
            self.labels = json.load(fh)
        self._inputs = {i.name for i in self._sess.get_inputs()}
        STATS["tagger_loaded"] = True
        STATS["load_seconds"] += time.perf_counter() - t0

    def tag(self, words):
        """[(label, probability)] for each word."""
        key = tuple(words)
        if key in self.cache:
            return self.cache[key]
        self._load()
        np = self.np
        STATS["tagger_calls"] = STATS.get("tagger_calls", 0) + 1
        enc = self._tok.encode(list(words), is_pretokenized=True)
        ids, wid = enc.ids[:126], enc.word_ids[:126]
        x = np.array([ids], dtype=np.int64)
        feed = {"input_ids": x, "attention_mask": np.ones_like(x)}
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.zeros_like(x)
        logits = self._sess.run(None, feed)[0][0]
        logits = logits - logits.max(-1, keepdims=True)
        prob = np.exp(logits)
        prob /= prob.sum(-1, keepdims=True)
        out = [("<keep>", 0.0)] * len(words)
        seen = set()
        for t, w in enumerate(wid):
            if w is not None and w not in seen:
                seen.add(w)
                k = int(prob[t].argmax())
                out[w] = (self.labels[k], float(prob[t, k]))
        self.cache[key] = out
        return out


def tagger_available():
    return available_runtime() and _files_present("tagger.onnx", "tagger_tokenizer.json", "tagger_labels.json")


def available_runtime():
    if os.environ.get("AGENTX_MODELS", "1") == "0":
        return False
    try:
        import onnxruntime  # noqa: F401
        import tokenizers   # noqa: F401
        import numpy        # noqa: F401
    except ImportError:
        return False
    return True


_translator = None
_chooser = None
_tagger = None


def tagger():
    global _tagger
    if _tagger is None:
        _tagger = SpanTagger()
    return _tagger


def translator():
    global _translator
    if _translator is None:
        _translator = Translator()
    return _translator


def chooser():
    global _chooser
    if _chooser is None:
        _chooser = CrossChooser()
    return _chooser
