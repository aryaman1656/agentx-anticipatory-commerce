"""Build the training data and the hard test set from the catalogue.

    python training/generate.py

Writes to data/:
  translator_train.jsonl / translator_val.jsonl   {"src": ..., "tgt": ...}   (Flan-T5, job 1)
  chooser_train.jsonl / chooser_val.jsonl         {"query", "product", "label"} (both choosers)
  synth_plain.jsonl        dev-style requests without new wording (learned commit gate)
  ../tests/hard_test.jsonl requests in wording held out from training (same format as dev.jsonl)

Every request is built around a real product, so its correct answer and filters are known by
construction. Train and test use different word variants, sentence frames and random seeds.
"""
import json
import os
import random
import re
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "agent"))
sys.path.insert(0, os.path.join(ROOT, "starter_kit", "ps1-anticipatory-commerce"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lexicon as LX                       # noqa: E402
from parser import KNOWN, Tok, parse_digits, _clean   # noqa: E402
from filler import FILLER                  # noqa: E402
from search import load_catalogue          # noqa: E402

CAT = load_catalogue()
FIELDS = ("category", "colour", "size", "brand")
BRANDS = sorted({p["brand"] for p in CAT})
BRAND_WORDS = {w for b in BRANDS for w in b.lower().split()}
CAT_SIZES = defaultdict(set)
for p in CAT:
    if p["size"]:
        CAT_SIZES[p["category"]].add(p["size"])


def rule_known(tok):
    t = Tok(tok)
    low = _clean(t.low)
    return (not low) or low in KNOWN or low in BRAND_WORDS or parse_digits(low) is not None


def split_lex(table, part):
    """{canonical: [variants usable by the rules-unknown test]} for part 0=train, 1=test."""
    out = {}
    for canon, lists in table.items():
        vs = [v for v in lists[part] if not rule_known(v.split()[-1])]
        if vs:
            out[canon] = vs
    return out


# ------------------------------------------------------------------ numbers in words

EN_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
EN_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
HI = {1: "ek", 2: "do", 3: "teen", 4: "chaar", 5: "paanch", 6: "chhe", 7: "saat", 8: "aath", 9: "nau",
      10: "das", 11: "gyarah", 12: "barah", 13: "terah", 14: "chaudah", 15: "pandrah", 16: "solah",
      17: "satrah", 18: "atharah", 19: "unnis", 20: "bees", 25: "pachees", 30: "tees", 40: "chalees",
      50: "pachaas"}


def en_small(n):
    if n < 20:
        return EN_ONES[n]
    return EN_TENS[n // 10] + ("" if n % 10 == 0 else " " + EN_ONES[n % 10])


def price_words(v, rng, hindi=False):
    """1500 -> 'fifteen hundred' / 'one thousand five hundred' / 'pandrah sau' / 'dedh hazaar'."""
    if hindi:
        if v % 1000 == 0 and v // 1000 in HI:
            return f"{HI[v // 1000]} hazaar"
        if v % 1000 == 500 and v >= 1500:
            k = v // 1000
            if k == 1:
                return "dedh hazaar"
            if k == 2:
                return "dhai hazaar"
            if k in HI:
                return f"saadhe {HI[k]} hazaar"
        if v % 100 == 0 and v // 100 in HI:
            return f"{HI[v // 100]} sau"
        return None
    if v % 1000 == 0 and v // 1000 < 100:
        return f"{en_small(v // 1000)} thousand"
    if v % 100 == 0 and v < 10000:
        if rng.random() < 0.5 and v > 1000:
            return f"{en_small(v // 1000)} thousand {en_small((v % 1000) // 100)} hundred"
        return f"{en_small(v // 100)} hundred"
    return None


def price_text(v, rng, hindi=False, digits_only=False):
    forms = [str(v), f"{v:,}", f"Rs {v}", f"Rs. {v}", f"₹{v}", f"₹{v:,}"]
    if v % 1000 == 0:
        forms += [f"{v // 1000}k"]
    elif v % 100 == 0 and v > 1000:
        forms += [f"{v / 1000:g}k"]
    if not digits_only:
        w = price_words(v, rng, hindi)
        if w:
            forms += [w] * 3
    return rng.choice(forms)


# ------------------------------------------------------------------ pieces with labels

class Piece:
    """A phrase as tokens with a translator label per token (None = rules handle it)."""

    def __init__(self, text, field=None, value=None, label_last=None, at=None):
        self.toks = text.split()
        self.labels = [None] * len(self.toks)
        if label_last is not None:
            self.labels[len(self.toks) - 1 if at is None else at] = label_last
        self.field, self.value = field, value


def framed(frame, word, field, value, label=None):
    """frame '{} colour' + word 'sabz' -> Piece whose label sits on the word itself."""
    before = frame.split("{}")[0].split()
    at = len(before) + len(word.split()) - 1
    return Piece(frame.format(word), field, value, label_last=label, at=at if label else None)


def variant(table_part, canon, rng, p):
    vs = table_part.get(canon)
    if vs and rng.random() < p:
        return rng.choice(vs)
    return None


def typo(word, rng, n=2):
    """Brand typos at edit distance >= 2 (one-letter typos the rules already catch)."""
    w = list(word)
    for _ in range(n):
        op = rng.random()
        k = rng.randrange(1, max(2, len(w) - 1))
        if op < 0.2 and len(w) > 5 and _ == 0:
            del w[k]
        elif op < 0.6:
            w.insert(k, rng.choice("aeiouyhrn"))
        elif op < 0.8 and k + 1 < len(w):
            w[k], w[k + 1] = w[k + 1], w[k]
        else:
            w[k] = rng.choice("aeiouy")
    return "".join(w)


def typo1(word, rng):
    """One random keyboard-style slip: drop, double, swap, insert or change a letter."""
    w = list(word)
    k = rng.randrange(len(w))
    op = rng.random()
    if op < 0.22 and len(w) > 3:
        del w[k]
    elif op < 0.42:
        w.insert(k, w[k])
    elif op < 0.62 and k + 1 < len(w):
        w[k], w[k + 1] = w[k + 1], w[k]
    elif op < 0.8:
        w.insert(k, rng.choice("aeiouhnrst"))
    else:
        w[k] = rng.choice("aeiouyhnrst")
    if rng.random() < 0.2:          # sometimes a second slip
        return typo1("".join(w), rng) if len(w) > 4 else "".join(w)
    return "".join(w)


class Gen:
    def __init__(self, part, seed, p_variant):
        self.part = part          # 0 train, 1 test
        self.rng = random.Random(seed)
        self.pv = p_variant
        self.colour = split_lex(LX.COLOUR, part)
        self.category = split_lex(LX.CATEGORY, part)
        self.size = split_lex(LX.SIZE, part)
        self.prefix = split_lex(LX.PREFIX, part)
        self.numbers = split_lex(LX.NUMBER_WORDS, part)
        self.price_cue = split_lex(LX.PRICE_CUE, part)
        self.correction = split_lex(LX.CORRECTION, part)
        self.none_words = [w for w in (LX.NONE_TRAIN if part == 0 else LX.NONE_TEST) if not rule_known(w)]
        self.test_frames = part == 1

    # ---------------------------------------------------------- choosing a target
    def target(self):
        rng = self.rng
        while True:
            p = rng.choice(CAT)
            gold = {k: p[k] or None for k in FIELDS}
            group = [q for q in CAT if all((q[k] or None) == gold[k] for k in FIELDS)]
            cheaper = [q for q in group if q["price"] < p["price"]]
            if cheaper:
                continue
            higher = sorted(q["price"] for q in group if q["price"] > p["price"])
            need_price = bool(higher)
            gold["max_price"] = None
            nice = [b for b in range(p["price"], (higher[0] if higher else p["price"] * 2) + 1)
                    if b >= p["price"] and (not higher or b < higher[0]) and
                    (b % 500 == 0 or (b % 100 == 0 and rng.random() < 0.3))]
            if need_price and not nice:
                continue
            if nice and (need_price or rng.random() < 0.8):
                gold["max_price"] = rng.choice(nice[:6])
            # sometimes leave out brand or size when the product stays unique
            for drop in ("brand", "size"):
                if gold[drop] and rng.random() < 0.12:
                    trial = dict(gold, **{drop: None})
                    if self.unique(trial, p):
                        gold = trial
            if self.unique(gold, p):
                return p, gold

    @staticmethod
    def unique(f, p):
        hits = [q for q in CAT if all(f[k] is None or q[k] == f[k] for k in FIELDS)
                and (f["max_price"] is None or q["price"] <= f["max_price"])]
        return len(hits) == 1 and hits[0]["product_id"] == p["product_id"]

    # ---------------------------------------------------------- phrases per field
    def ph_colour(self, c, hindi):
        rng = self.rng
        v = variant(self.colour, c, rng, self.pv)
        word = v or (rng.choice([w for w in LX_HINDI_COLOUR.get(c, [c])]) if hindi and rng.random() < 0.6 else c)
        if not v and c == "navy" and rng.random() < 0.3:
            word = "navy blue"
        if not v and c == "olive" and rng.random() < 0.3:
            word = "olive green"
        frames = ["{}", "in {}", "{}", "{} colour"] + (["in a {} shade", "{} coloured", "{} wala"] if self.test_frames else ["{} color", "in {} colour"])
        return framed(rng.choice(frames), word, "colour", c, label=c if v else None)

    def ph_category(self, cat):
        rng = self.rng
        v = variant(self.category, cat, rng, self.pv)
        if v:
            return Piece(v, "category", cat, label_last=cat)
        syn = {"running shoes": ["running shoes", "running sneakers", "jogging shoes", "runners"],
               "sneakers": ["sneakers", "casual shoes", "sneaker"], "sandals": ["sandals", "slides", "floaters", "flip flops"],
               "hoodies": ["hoodie", "hooded sweatshirt", "hoodies"], "t-shirts": ["t-shirt", "tshirt", "tee"],
               "shirts": ["shirt", "casual shirt"], "track pants": ["track pants", "joggers", "trackpants"],
               "jeans": ["jeans", "pair of jeans", "denims"], "jackets": ["jacket"], "dresses": ["dress"],
               "kurtas": ["kurta", "kurti"], "backpacks": ["backpack", "rucksack", "bag pack"], "caps": ["cap"],
               "headphones": ["headphones", "headset"], "watches": ["watch", "wrist watch"], "wallets": ["wallet"]}
        return Piece(rng.choice(syn[cat]), "category", cat)

    def ph_brand(self, b, hindi):
        rng = self.rng
        name = b
        label = None
        if rng.random() < self.pv * 0.8 and len(b) >= 5 and " " not in b:
            name = typo(b, rng)
            if name.lower() == b.lower() or rule_known(name):
                name = b
            else:
                label = b
        frames = ["{}", "from {}", "by {}", "{} brand", "only {}"] + (["{} ka"] if hindi else [])
        if self.test_frames:
            frames += ["made by {}", "of {}", "{} wala"]
        return framed(rng.choice(frames), name, "brand", b, label=label)

    def ph_size(self, s, cat):
        rng = self.rng
        if s.isdigit():
            n = int(s)
            word = en_small(n) if rng.random() < 0.3 else s
            if cat == "jeans":
                frames = ["size {}", "{} waist", "waist {}", "size {}"]
            else:
                frames = ["size {}", "size {}", "UK {}", "{} UK", "size {} UK"]
            if self.test_frames:
                frames += ["in size {}", "size: {}"]
            nv = variant(self.numbers, word, rng, self.pv) if word in self.numbers else None
            if nv:
                f = rng.choice([x for x in frames if x.startswith("size")])
                return framed(f, nv, "size", s, label=word)
            return Piece(rng.choice(frames).format(word), "size", s)
        canon = {"S": "small", "M": "medium", "L": "large", "XL": "extra large", "XS": "extra small", "XXL": "double xl"}[s]
        v = variant(self.size, canon, rng, self.pv)
        if v:
            return Piece(v, "size", s, label_last=canon)
        if canon in ("extra large", "extra small", "double xl"):
            pv = variant(self.prefix, canon.split()[0], rng, self.pv)
            if pv:
                p = Piece(f"{pv} {canon.split()[1]}", "size", s)
                p.labels[0] = canon.split()[0]
                return p
        forms = [f"size {s}", f"{s} size", s, canon] if s != "XXL" else ["XXL", "size XXL", "double XL", "2XL"]
        return Piece(rng.choice(forms), "size", s)

    def ph_price(self, v, hindi):
        rng = self.rng
        txt = price_text(v, rng, hindi=hindi and rng.random() < 0.6)
        toks = txt.split()
        labels = [None] * len(toks)
        # a typo in a number word
        if len(toks) > 1 and rng.random() < self.pv:
            idx = [i for i, t in enumerate(toks) if t in self.numbers]
            if idx:
                i = rng.choice(idx)
                labels[i] = toks[i]
                toks[i] = rng.choice(self.numbers[toks[i]])
        if hindi and rng.random() < 0.6:
            post = rng.choice(["tak", "se kam", "ke andar", "ke neeche", "tak ka"])
            cue_v = variant(self.price_cue, "tak", rng, self.pv) if post.startswith("tak") else None
            ptoks = post.split()
            plab = [None] * len(ptoks)
            if cue_v:
                ptoks[0], plab[0] = cue_v, "tak"
            p = Piece("x")
            p.toks, p.labels = toks + ptoks, labels + plab
        else:
            cue = rng.choice(["under", "below", "less than", "within", "max", "up to", "budget",
                              "not more than", "for under", "budget of", "around"] +
                             (["no more than", "at most", "maximum"] if self.test_frames else []))
            cv = None
            for c in ("under", "below", "within", "budget", "up to", "max"):
                if cue == c:
                    cv = variant(self.price_cue, c, rng, self.pv)
            ctoks = cue.split() if not cv else cv.split()
            clab = [None] * len(ctoks)
            if cv:
                clab[-1] = cue
            p = Piece("x")
            p.toks, p.labels = ctoks + toks, clab + labels
            if rng.random() < 0.15 and toks[-1].isdigit():
                rv = variant(self.price_cue, "rupees", rng, self.pv)
                p.toks.append(rv or "rupees")
                p.labels.append("rupees" if rv else None)
        p.field, p.value = "max_price", v
        return p

    def phrase(self, field, value, cat, hindi):
        return {"colour": lambda: self.ph_colour(value, hindi),
                "category": lambda: self.ph_category(value),
                "brand": lambda: self.ph_brand(value, hindi),
                "size": lambda: self.ph_size(value, cat),
                "max_price": lambda: self.ph_price(value, hindi)}[field]()

    def other_value(self, field, gold):
        rng = self.rng
        if field == "colour":
            return rng.choice(sorted({p["colour"] for p in CAT} - {gold["colour"]}))
        if field == "brand":
            return rng.choice([b for b in BRANDS if b != gold["brand"]])
        if field == "size":
            return rng.choice(sorted(CAT_SIZES[gold["category"]] - {gold["size"]}))
        if field == "max_price":
            return gold["max_price"] + rng.choice([-500, -200, 500, 1000, 300])
        if field == "category":
            return rng.choice([c for c in CAT_SIZES if c != gold["category"]
                               and bool(CAT_SIZES[c]) == bool(CAT_SIZES[gold["category"]])])

    def wrong_value(self, field, gold):
        """A wrong first value that (usually) still matches a real product, as in dev.jsonl,
        so the agent really is tempted to commit before the correction arrives."""
        best = None
        for _ in range(12):
            v = self.other_value(field, gold)
            if v is None:
                continue
            f = dict(gold, **{field: v})
            n = sum(1 for q in CAT if all(f[k] is None or q[k] == f[k] for k in FIELDS)
                    and (f["max_price"] is None or q["price"] <= f["max_price"]))
            if n == 1:
                return v
            if n and best is None:
                best = v
        return best if best is not None else self.other_value(field, gold)

    def correction_piece(self):
        rng = self.rng
        forms = ["sorry, I meant", "no wait,", "I mean", "no, change that to", "or rather", "no no,",
                 "actually", "make that", "sorry,", "nahi,", "matlab"]
        f = rng.choice(forms)
        if rng.random() < self.pv:
            canon = rng.choice(list(self.correction))
            v = rng.choice(self.correction[canon])
            p = Piece(v + ("," if rng.random() < 0.5 else ""))
            p.labels[-1] = canon
            if canon == "no wait":     # "scratch that", "scrap that"
                p.toks.append("that,")
                p.labels.append(None)
            return p
        return Piece(f)

    # ---------------------------------------------------------- whole requests
    def request(self, rid, need_earliest=True):
        rng = self.rng
        p, gold = self.target()
        hindi = rng.random() < 0.15
        tags = []
        cat = gold["category"]
        fields = ["colour", "brand", "size", "max_price"]
        fields = [f for f in fields if gold[f] is not None]
        rng.shuffle(fields)
        cat_pos = rng.randint(0, len(fields))
        order = fields[:cat_pos] + ["category"] + fields[cat_pos:]
        late = None
        if len(order) > 2 and rng.random() < 0.12:
            late = order.pop(rng.randrange(len(order)))
            if late == "category":
                order.append(late)
                late = None
        corr_field = None
        if rng.random() < 0.2:      # corrections mostly fix the detail just said (as in dev.jsonl)
            corr_field = order[-1] if rng.random() < 0.6 else rng.choice(order)

        pieces = []
        if hindi:
            op = rng.choice(["mujhe", "mere liye", "kya aapke paas", "ek", "bhaiya", "", "mujhe ek"] +
                            (["bhai ek", "mujhe dikhana", "yaar ek"] if self.test_frames else []))
        else:
            op = rng.choice(["show me", "I need", "I want", "get me", "looking for", "I'm looking for",
                             "do you have", "hey, do you have any", "hi, I want", "can you find me",
                             "I'd like", "", "find me", "need"] +
                            (["could you pull up", "any chance you've got", "searching for", "i'm after",
                              "help me find", "wanna buy", "yo, need"] if self.test_frames else []))
        if op:
            pieces.append(Piece(op))
        for f in order:
            if f == corr_field and f != "category":
                wrong = self.wrong_value(f, gold)
                if wrong is not None and (f != "max_price" or wrong > 0):
                    pieces.append(self.phrase(f, wrong, cat, hindi))
                    pieces[-1].field = f + "#wrong"
                    if rng.random() < 0.5 and not pieces[-1].toks[-1][-1:] in ",.":
                        pieces[-1].toks[-1] += rng.choice([",", ".", ","])
                    pieces.append(self.correction_piece())
                    tags.append("correction")
            pieces.append(self.phrase(f, gold[f], cat, hindi))
        if late:
            lp = rng.choice(["oh, and", "also", "and make sure it's", "oh and"] + (["aur"] if hindi else []))
            if pieces[-1].toks:
                pieces[-1].toks[-1] += "."
            pieces.append(Piece(lp))
            pieces.append(self.phrase(late, gold[late], cat, hindi))
            tags.append("late_constraint")
        if hindi:
            pieces.append(Piece(rng.choice(["chahiye", "dikhao", "milega?", "hai kya?", "dikhao na", "chahiye yaar", ""])))
            tags.append("code_mixed")
        tail = rng.choice(["", "", "", "please", "for my dad", "as a gift", "for office", "for the gym",
                           "for a wedding", "this week", "nothing too flashy", "if you have it", "thanks"])
        if tail:
            pieces.append(Piece(tail))
        if self.none_words and rng.random() < self.pv * 0.6:
            w = rng.choice(self.none_words)
            pieces.append(Piece(rng.choice(["for {}", "for {}'s", "{} special", "for the {}"]).format(w) if rng.random() < 0.7 else w))

        words, labels, ends = [], [], {}
        for pc in pieces:
            for t, lab in zip(pc.toks, pc.labels):
                if not t:
                    continue
                words.append(t)
                labels.append(lab)
            if pc.field and not pc.field.endswith("#wrong"):
                ends[pc.field] = len(words)
        # tokens the rules don't know and nobody labelled are filler: label "none"
        labels = [("none" if lab is None and not rule_known(w) else lab) for w, lab in zip(words, labels)]
        labels = [(None if lab not in (None, "none") and rule_known(w) else lab) for w, lab in zip(words, labels)]
        earliest = len(words)
        for t in (range(1, len(words) + 1) if need_earliest else ()):
            known = {f: gold[f] for f in ends if ends[f] <= t}
            if known and self.unique({k: known.get(k) for k in ("category", "colour", "size", "brand", "max_price")}, p):
                earliest = t
                break
        hard = sorted({"new_wording"} if any(l not in (None, "none") for l in labels) else set())
        return {"id": rid, "text": " ".join(words), "words": words, "filters": gold,
                "target": p["product_id"], "earliest": earliest, "tags": sorted(set(tags)) + hard,
                "_labels": labels}


LX_HINDI_COLOUR = {"black": ["kaala", "kaali", "kala"], "white": ["safed", "sufaid"], "red": ["laal", "lal"],
                   "blue": ["neela", "neeli"], "green": ["hara", "hari"], "yellow": ["peela", "peeli"],
                   "pink": ["gulabi"], "brown": ["bhura"], "gold": ["sunehra"], "silver": ["chandi"],
                   "maroon": ["mehroon"]}


# ------------------------------------------------------------------ training examples

from models import product_text           # noqa: E402  (the exact text the agent shows the chooser)

CH_RNG = random.Random(4242)              # chooser-only randomness (keeps translator data unchanged)
# chooser "v2" experiment (colour words in product text, typo'd queries, 8 near misses): it scored
# lower than v1 on the hard test set, so it is off by default; AGENTX_CHOOSER_V2=1 turns it on
CHOOSER_V2 = os.environ.get("AGENTX_CHOOSER_V2", "0") == "1"
COLOUR_WORDS_IN_TEXT = CHOOSER_V2


def noisy_query(text):
    """Chooser queries get random typos too, so it learns to see through misspellings."""
    out = []
    for w in text.split():
        if len(w) >= 4 and w.isalpha() and CH_RNG.random() < 0.15:
            w = typo1(w.lower(), CH_RNG)
        out.append(w)
    return " ".join(out)


def translator_examples(req, rng):
    """One example per word the rules don't know: left context (+ right context half the time)."""
    out = []
    words, labels = req["words"], req["_labels"]
    for i, (w, lab) in enumerate(zip(words, labels)):
        if lab is None:
            continue
        if lab == "none" and _clean(Tok(w).low) in FILLER and rng.random() > 0.03:
            continue
        left = " ".join(words[max(0, i - 6):i])
        right = " ".join(words[i + 1:i + 5]) if rng.random() < 0.5 else ""
        out.append({"src": translator_input(left, w, right), "tgt": lab})
    return out


def translator_input(left, word, right=""):
    word = word.strip(",.!?;:\"'()")
    return f"translate: {left} [{word}] {right}".strip()


def chooser_examples(req, rng, n_neg=None):
    n_neg = n_neg or (8 if CHOOSER_V2 else 5)
    target = next(p for p in CAT if p["product_id"] == req["target"])
    gold = req["filters"]
    negs = []
    for p in CAT:
        if p["product_id"] == target["product_id"]:
            continue
        diff = sum((gold[k] is not None and p[k] != gold[k]) for k in FIELDS)
        over = gold["max_price"] is not None and p["price"] > gold["max_price"]
        if p["category"] == target["category"] and diff + over <= 2:
            negs.append((diff + over, p))
    rng.shuffle(negs)
    negs.sort(key=lambda x: x[0])
    negs = [p for _, p in negs[:n_neg]]
    q = noisy_query(req["text"]) if CHOOSER_V2 and CH_RNG.random() < 0.5 else req["text"]
    rows = [{"query": q, "product": product_text(target, COLOUR_WORDS_IN_TEXT), "label": 1}]
    rows += [{"query": q, "product": product_text(p, COLOUR_WORDS_IN_TEXT), "label": 0} for p in negs]
    return rows


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    data = os.path.join(ROOT, "data")
    rng = random.Random(7)

    # training requests: train wording only
    gen = Gen(part=0, seed=11, p_variant=0.45)
    reqs = [gen.request(f"tr-{i:05d}", need_earliest=False) for i in range(14000)]
    trans, choose = [], []
    for r in reqs:
        trans += translator_examples(r, rng)
        choose += chooser_examples(r, rng)
    # extra "none" practice: plain requests with lots of filler words
    gen_none = Gen(part=0, seed=12, p_variant=0.0)
    for i in range(3000):
        r = gen_none.request(f"tn-{i}", need_earliest=False)
        trans += translator_examples(r, rng)
    # more "none" practice: drop a non-shopping word (names, occasions, product-description words)
    # into a random request, so the translator learns to leave such words alone
    desc_words = sorted({w for p in CAT for w in re.findall(r"[a-z]+", p["description"].lower())
                         if len(w) > 3 and not rule_known(w) and w not in FILLER})
    none_pool = gen.none_words + desc_words
    for _ in range(14000):
        r = rng.choice(reqs)
        words = list(r["words"])
        i = rng.randrange(len(words) + 1)
        w = rng.choice(none_pool)
        left = " ".join(words[max(0, i - 6):i])
        right = " ".join(words[i:i + 4]) if rng.random() < 0.5 else ""
        trans.append({"src": translator_input(left, w, right), "tgt": "none"})
    # typo practice for EVERY word the rules know: misspell one known word in a real request and
    # teach the model to give back the word itself ("witin" -> within, "jakit" -> jacket).
    # Typos are random edits, so this generalises to typos nobody listed.
    test_words = {v.lower() for tab in (LX.COLOUR, LX.CATEGORY, LX.SIZE, LX.PREFIX, LX.NUMBER_WORDS,
                                        LX.PRICE_CUE, LX.CORRECTION) for lists in tab.values() for v in lists[1]}
    n_typo = 0
    for _ in range(60000):
        if n_typo >= 26000:
            break
        r = rng.choice(reqs)
        words = r["words"]
        idx = [i for i, w in enumerate(words)
               if rule_known(w) and len(_clean(Tok(w).low)) >= 3 and _clean(Tok(w).low).isalpha()
               and _clean(Tok(w).low) not in FILLER and _clean(Tok(w).low) not in {"and", "the", "than", "for"}]
        if not idx:
            continue
        i = rng.choice(idx)
        core = Tok(words[i]).low
        orig = words[i].strip(",.!?;:\"'()")
        bad = typo1(core, rng)
        if bad == core or rule_known(bad) or bad in FILLER or bad in test_words:
            continue
        left = " ".join(words[max(0, i - 6):i])
        right = " ".join(words[i + 1:i + 5]) if rng.random() < 0.5 else ""
        tgt = orig if orig.lower() in BRAND_WORDS else core
        trans.append({"src": translator_input(left, bad, right), "tgt": tgt})
        n_typo += 1
    rng.shuffle(trans)
    rng.shuffle(choose)
    nv = len(trans) // 20
    write(os.path.join(data, "translator_val.jsonl"), trans[:nv])
    write(os.path.join(data, "translator_train.jsonl"), trans[nv:])
    nc = len(choose) // 20
    write(os.path.join(data, "chooser_val.jsonl"), choose[:nc])
    write(os.path.join(data, "chooser_train.jsonl"), choose[nc:])

    # dev-style requests without new wording, for the learned commit gate
    gp = Gen(part=0, seed=21, p_variant=0.0)
    plain = [gp.request(f"sp-{i:05d}") for i in range(6000)]
    write(os.path.join(data, "synth_plain.jsonl"), [{k: v for k, v in r.items() if k != "_labels"} for r in plain])

    # hard test set: held-out wording, frames and seed
    gt = Gen(part=1, seed=99, p_variant=0.6)
    hard = []
    i = 0
    while len(hard) < 700:
        r = gt.request(f"hard-{i:04d}")
        i += 1
        if "new_wording" in r["tags"] or len(hard) % 7 == 0:
            hard.append({k: v for k, v in r.items() if k != "_labels"})
    write(os.path.join(ROOT, "tests", "hard_test.jsonl"), hard)

    pos = sum(1 for t in trans if t["tgt"] != "none")
    print(f"requests {len(reqs)}  translator examples {len(trans)} ({pos} to translate, "
          f"{len(trans) - pos} none)  chooser pairs {len(choose)}  synth_plain {len(plain)}  hard {len(hard)}")


if __name__ == "__main__":
    main()
