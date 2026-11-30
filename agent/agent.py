"""AgentX Challenge 1 (Anticipatory Commerce): an anticipatory shopping agent.

Run from the starter kit folder:
    python evaluate.py --agent ../../agent/agent.py

Per word:
  1. Rules first. The incremental parser (parser.py) reads the words so far into filters and
     knows which ones are still "open" ("under four ..." -> thousand? hundred?).
  2. Translator (only for words the rules don't know and that aren't filler). A fine-tuned
     Flan-T5-small maps the word onto one the rules understand ("maroonish" -> "maroon",
     "joggrs" -> "track pants", "scrap" -> "no wait") or "none". The model loads lazily, on
     the first unknown word; its output must be a word the rules know, or it is ignored.
  3. Retrieve once: when the filters are specific enough, one search fetches the candidate page;
     later words narrow it locally.
  4. Commit gate (gate.py): commit only when exactly one product is left, the learned risk of the
     answer still changing is below RISK_MAX, and the decision does not rest on a translated
     word (the models may fix the final answer, never trigger an early guess).

finish(), the end ladder:
  rules alone give exactly one product      -> answer (the models cannot overrule it)
  1. re-translate leftovers with the whole sentence as context, re-parse
  2. several products left                  -> the chooser (MiniLM cross-encoder) picks one
  3. no product left                        -> drop the least trusted filter first, search again
  4. otherwise                              -> best keyword match
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import models  # noqa: E402
from filler import FILLER  # noqa: E402
from gate import Gate  # noqa: E402
from parser import KNOWN, Tok, Vocab, _clean, _edit1, parse, parse_digits  # noqa: E402

FIELDS = ("category", "colour", "size", "brand")
ALL_FIELDS = FIELDS + ("max_price",)
PAGE = 50                 # one result page; a shorter page means we hold every candidate
MIN_FILTERS_TO_SEARCH = int(os.environ.get("AGENTX_MIN_FILTERS", "2"))
# Tunable cap on searches per request (stretch goal). One is always kept back for finish().
MAX_SEARCHES = int(os.environ.get("AGENTX_MAX_SEARCHES", "4"))
RECORD_GATE = os.environ.get("AGENTX_GATE_RECORD")   # used by training/train_gate.py
# end-ladder chooser: ensemble (MiniLM + Flan-T5, best on the hard test set) | minilm | t5
CHOOSER = os.environ.get("AGENTX_CHOOSER", "ensemble")
# v2: which model turns unknown words into words the rules know: tagger (MiniLM span tagger over
# the whole request so far) | t5 (v1's word-by-word Flan-T5 translator)
TRANSLATOR = os.environ.get("AGENTX_TRANSLATOR", "tagger")
# v2: an early commit may rest on a translated word only if the tagger is at least this sure of it
# (1.01 = never, as in v1)
# (hard set: 0.98 -> 3 wrong commits, 0.995 -> 0 wrong at the same score; 0.999 -> fewer early)
TAG_COMMIT_CONF = float(os.environ.get("AGENTX_TAG_COMMIT_CONF", "0.995"))
# v2: at finish(), which reading of the whole request is tried first: tagfirst | t5first
# (hard set: t5first 31.5 / 78.3% vs tagfirst 31.1 / 77.3%; dev and natural equal)
FINISH_ORDER = os.environ.get("AGENTX_FINISH_ORDER", "t5first")
# v2: below this tagger confidence the word goes to the Flan-T5 translator instead (0 = tagger only)
HYBRID_CONF = float(os.environ.get("AGENTX_HYBRID_CONF", "0.9"))


if os.environ.get("AGENTX_PRINT_STATS"):        # used by tests/run_all.py
    import atexit
    import json as _json
    atexit.register(lambda: print("MODEL_STATS", _json.dumps(models.STATS)))


def _z(xs):
    m = sum(xs) / len(xs)
    sd = (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5 or 1.0
    return [(x - m) / sd for x in xs]


def _load_catalogue():
    """The catalogue is read once, for vocabulary only (brands, colours, sizes per category).
    Product lookups at run time go through counted searches."""
    import search as kit_search  # the starter kit's module, next to evaluate.py
    return kit_search.load_catalogue()


def matches(p, f):
    for k in FIELDS:
        if f.get(k) is not None and p[k].lower() != str(f[k]).lower():
            return False
    if f.get("max_price") is not None and p["price"] > f["max_price"]:
        return False
    return True


class Agent:
    def __init__(self, tools):
        self.tools = tools
        self.vocab = Vocab(_load_catalogue())
        self.gate = Gate()
        self.use_models = models.available()
        self.use_chooser = models.chooser_available() and CHOOSER != "t5"
        self.use_tagger = TRANSLATOR == "tagger" and models.tagger_available()
        self.brand_words = {w for b in self.vocab.brands for w in b}
        self.out_vocab = KNOWN | self.brand_words | {"none"}
        self.gate_log = []

    # ------------------------------------------------------------------ lifecycle

    def start(self, request_id):
        self.rid = request_id
        self.words = []
        self.aug = []              # per raw word: the words the rules read (translated or not)
        self.from_model = []       # per raw word: True if the translator replaced it
        self.conf = []             # per raw word: the tagger's probability for its translation
        self.cache = None          # {"filters": {...}, "products": [...], "complete": bool}
        self.committed = None
        self.searches = 0
        self.trace = []
        self.model_used = False

    def observe(self, word):
        self.words.append(word)
        if self.use_tagger:
            self._tag_all()
        else:
            tr = self._translate_streaming(len(self.words) - 1)
            self.aug.append(tr if tr is not None else [word])
            self.from_model.append(tr is not None)
            self.conf.append(0.0 if tr is not None else 1.0)

        P_rules = parse(self.words, self.vocab)
        F_rules = self._stable(P_rules)
        if any(self.from_model):
            P = parse(self._aug_words(), self.vocab)
            F = self._stable(P)
        else:
            P, F = P_rules, F_rules
        out = {"filters": dict(P["filters"])}

        # trusted translations (tagger sure of every one) are used while streaming; otherwise
        # search on the rules' own filters and leave translations to finish()
        trusted = all(c >= TAG_COMMIT_CONF for c, m in zip(self.conf, self.from_model) if m)
        F_use, P_use = (F, P) if trusted else (F_rules, P_rules)
        if (self._specific_enough(F_use) and not self._cache_covers(F_use)
                and self.searches < MAX_SEARCHES - 1):
            self._search(F_use)
        cands = self._candidates(F_use)
        model_ok = (F == F_rules or trusted) and not self.from_model[-1]
        if cands is not None and len(cands) == 1 and self.committed is None and model_ok:
            sized = bool(self.vocab.cat_sizes.get(cands[0]["category"], set()) - {""})
            risk = self.gate.risk(P_use, self.words, sized)
            out["confidence"] = round(1 - risk, 3)
            if RECORD_GATE:
                self.gate_log.append((self.rid, len(self.words), cands[0]["product_id"], P_rules, list(self.words), sized))
            elif risk <= self.gate.risk_max:
                self.committed = cands[0]["product_id"]
                out["commit"] = self.committed
        elif cands is not None:
            out["confidence"] = round(1 / max(len(cands), 1), 3)
        self.trace.append((len(self.words), F, None if cands is None else len(cands)))
        return out

    def finish(self):
        P_rules = parse(self.words, self.vocab)
        F_rules = dict(P_rules["filters"])
        c_rules = self._lookup(F_rules)
        self.path = {"step": None, "cands": None}
        # rules first: if the rules alone settle it, the models cannot overrule them
        if c_rules and len(c_rules) == 1:
            self.path["step"] = "rules"
            return c_rules[0]["product_id"]

        F, cands = F_rules, c_rules
        model_fields = set()
        if self.use_models and self._unknown_positions():
            # 1. re-translate leftovers with the whole sentence as context
            t5_aug = None
            if self.use_tagger:
                self._tag_all(full=True)      # the tagger has read the whole request; unsure
                tag_aug = list(self.aug)      # words get T5 with the right context too
                if FINISH_ORDER == "t5first":
                    t5_aug = [self._translate_full(i) or [w] for i, w in enumerate(self.words)]
                    aug, second = t5_aug, tag_aug
                else:
                    aug, second = tag_aug, None
            else:
                aug = [self._translate_full(i) or [w] for i, w in enumerate(self.words)]
            words = [t for a in aug for t in a]
            P2 = parse(words, self.vocab)
            F2 = dict(P2["filters"])
            if F2 != F_rules:
                model_fields = {k for k in ALL_FIELDS if F2.get(k) != F_rules.get(k)}
                c2 = self._lookup(F2)
                if c2:
                    F, cands = F2, c2
                elif c_rules:
                    # together the translated filters match nothing: keep each one that still
                    # fits the rules' candidates (they narrow the choice), drop the rest
                    for k in ("category", "colour", "size", "brand", "max_price"):
                        if k in model_fields and F2.get(k) is not None:
                            trial = [c for c in cands if matches(c, {k: F2[k]})]
                            if trial:
                                cands = trial
                else:
                    F, cands = F2, c2
            if cands and len(cands) == 1:
                self.path["step"] = "retranslate"
                return cands[0]["product_id"]
            # 1b. second opinion (v2): the tagger did not settle it, so ask the Flan-T5
            # translator about every unknown word with the whole sentence as context. finish()
            # is not timed, so the extra model calls cost nothing in latency.
            if self.use_tagger and self.searches < MAX_SEARCHES:
                aug3 = second if second is not None else \
                    [self._translate_full(i) or [w] for i, w in enumerate(self.words)]
                F3 = dict(parse([t for a in aug3 for t in a], self.vocab)["filters"])
                if F3 != F and F3 != F_rules:
                    c3 = self._lookup(F3)
                    if c3 and (not cands or len(c3) < len(cands)):
                        F, cands = F3, c3
                        model_fields |= {k for k in ALL_FIELDS if F3.get(k) != F_rules.get(k)}
                if cands and len(cands) == 1:
                    self.path["step"] = "retranslate_t5"
                    return cands[0]["product_id"]

        if not cands:
            self.path["relaxed"] = True
            # 3. nothing fits: drop the least trusted filter first (translated ones), search again
            order = [k for k in ("max_price", "size", "brand", "colour", "category") if k in model_fields]
            order += [k for k in ("max_price", "size", "brand", "colour", "category") if k not in order]
            F = dict(F)
            for drop in order:
                if self.searches >= MAX_SEARCHES:
                    break
                if F.get(drop) is None:
                    continue
                F[drop] = None
                cands = self._search(F, keep=True)
                if cands:
                    break
        if not cands:
            self.path["step"] = "nothing"
            return self.committed
        if len(cands) == 1:
            self.path["step"] = "relax"
            return cands[0]["product_id"]
        # 2. several products fit: let the chooser pick among real products
        self.path["step"] = "choose"
        self.path["cands"] = [c["product_id"] for c in cands]
        return self._choose(cands)

    # ------------------------------------------------------------------ translator

    def _is_unknown(self, word):
        low = _clean(Tok(word).low)
        if not low or low in KNOWN or low in FILLER or low in self.brand_words:
            return False
        if parse_digits(low) is not None or not any(ch.isalpha() for ch in low):
            return False
        if len(low) >= 6 and low.isalpha() and any(_edit1(low, b) for b in self.vocab.brand_words):
            return False
        return True

    def _unknown_positions(self):
        return [i for i, w in enumerate(self.words) if self._is_unknown(w)]

    def _valid(self, text):
        toks = text.lower().split()
        return bool(toks) and text != "none" and all(_clean(t) in self.out_vocab for t in toks)

    def _apply(self, word, text):
        """Translated words keep the original word's trailing punctuation (a pause stays a pause)."""
        toks = text.split()
        tail = word.rstrip()[len(word.rstrip().rstrip(",.!?;:")):]
        toks[-1] = toks[-1] + tail
        self.model_used = True
        return toks

    def _tag_all(self, full=False):
        """Re-label every unknown word of the request so far with one tagger pass (later words
        can change an earlier word's reading: context decides)."""
        n = len(self.words)
        self.aug = [[w] for w in self.words]
        self.from_model = [False] * n
        self.conf = [1.0] * n
        if not self.use_models:
            return
        unk = self._unknown_positions()
        if not unk:
            return
        try:
            labels = models.tagger().tag(self.words)
        except Exception:                       # never let a model problem break a request
            self.use_tagger = False
            return
        for i in unk:
            lab, p = labels[i]
            if p < HYBRID_CONF and self.use_models:
                # the tagger's confidence is well calibrated (>=0.95: 98% right; below 0.9: about
                # half): when it is unsure, ask v1's Flan-T5 translator, whose pre-training knows
                # more synonyms; its answer is never trusted for an early commit
                left = " ".join(self.words[max(0, i - 6):i])
                # while streaming, left context only (one cached call per word, as in v1);
                # finish() re-asks with the right context too
                right = " ".join(self.words[i + 1:i + 5]) if full else ""
                try:
                    res = models.translator().translate(left, self.words[i], right)
                except Exception:
                    res = "none"
                if self._valid(res):
                    self.aug[i] = self._apply(self.words[i], res)
                    self.from_model[i] = True
                    self.conf[i] = 0.0
                continue
            if lab not in ("<keep>", "none") and self._valid(lab):
                self.aug[i] = self._apply(self.words[i], lab)
                self.from_model[i] = True
                self.conf[i] = p

    def _translate_streaming(self, i):
        if not self.use_models or not self._is_unknown(self.words[i]):
            return None
        left = " ".join(self.words[max(0, i - 6):i])
        try:
            res = models.translator().translate(left, self.words[i])
        except Exception:                       # never let a model problem break a request
            self.use_models = False
            return None
        return self._apply(self.words[i], res) if self._valid(res) else None

    def _translate_full(self, i):
        if not self._is_unknown(self.words[i]):
            return None
        left = " ".join(self.words[max(0, i - 6):i])
        right = " ".join(self.words[i + 1:i + 5])
        try:
            res = models.translator().translate(left, self.words[i], right)
        except Exception:
            return None
        return self._apply(self.words[i], res) if self._valid(res) else None

    def _aug_words(self):
        return [t for a in self.aug for t in a]

    # ------------------------------------------------------------------ choosing

    def _choose(self, cands):
        if self.committed and any(c["product_id"] == self.committed for c in cands):
            return self.committed
        cands = self._rank(cands)[:20]
        query = " ".join(self.words)
        if self.use_chooser and self.use_models and CHOOSER == "ensemble":
            try:   # average of both choosers, each z-normalised over the candidates
                a = _z(models.chooser().scores(query, cands))
                b = _z(models.translator().choose_scores(query, cands))
                self.model_used = True
                return cands[max(range(len(cands)), key=lambda i: a[i] + b[i])]["product_id"]
            except Exception:
                pass
        if self.use_chooser:
            try:
                scores = models.chooser().scores(" ".join(self.words), cands)
                self.model_used = True
                return cands[max(range(len(cands)), key=lambda i: scores[i])]["product_id"]
            except Exception:
                self.use_chooser = False
        if self.use_models and os.environ.get("AGENTX_T5_CHOOSER", "1") == "1":
            try:
                scores = models.translator().choose_scores(" ".join(self.words), cands)
                return cands[max(range(len(cands)), key=lambda i: scores[i])]["product_id"]
            except Exception:
                pass
        return cands[0]["product_id"]

    # ------------------------------------------------------------------ helpers

    def _lookup(self, F):
        if self._cache_covers(F):
            return self._candidates(F)
        if self.searches < MAX_SEARCHES:
            return self._search(F, keep=True)
        return None

    def _stable(self, P):
        f = dict(P["filters"])
        for k in P["open"]:
            f[k] = None
        return f

    def _specific_enough(self, F):
        known = sum(F[k] is not None for k in FIELDS)
        return known >= MIN_FILTERS_TO_SEARCH and (F["category"] is not None or known >= 3)

    def _cache_covers(self, F):
        """Does the cached page contain every product that fits F?"""
        c = self.cache
        if not c or not c["complete"]:
            return False
        for k in FIELDS:
            v = c["filters"].get(k)
            if v is not None and (F.get(k) is None or str(F[k]).lower() != str(v).lower()):
                return False
        cp = c["filters"].get("max_price")
        if cp is not None and (F.get("max_price") is None or F["max_price"] > cp):
            return False
        return True

    def _search(self, F, keep=True):
        filters = {k: v for k, v in F.items() if v is not None}
        query = " ".join(self.words)
        self.searches += 1
        res = self.tools.search(query=query, filters=filters, k=PAGE)
        if keep:
            self.cache = {"filters": dict(F), "products": res, "complete": len(res) < PAGE}
        return [p for p in res if matches(p, F)]

    def _candidates(self, F):
        if not self._cache_covers(F):
            return None
        return [p for p in self.cache["products"] if matches(p, F)]

    def _rank(self, cands):
        """Keyword overlap with the request, then the cheaper product (the store's own order)."""
        q = {_clean(w.lower()).strip(",.!?") for w in self.words}

        def key(p):
            text = " ".join(str(p[k]) for k in ("title", "brand", "category", "colour", "size",
                                                 "description")).lower()
            return (-len(q & set(text.replace(",", " ").split())), p["price"])
        return sorted(cands, key=key)
