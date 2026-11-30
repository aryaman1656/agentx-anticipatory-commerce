"""The commit gate: is it safe to show the product now, before the shopper has finished?

Once exactly one product is left, an added constraint cannot change the answer; only a
correction can. So the gate estimates P(the answer still changes) from the shape of the request
so far and commits only when that is below RISK_MAX.

Two estimators:
  * a learned logistic-regression model (gate_model.json, trained by training/train_gate.py on
    thousands of generated requests), used when present;
  * the measured risk table (analyse.py on dev.jsonl), as the fallback.
Both are pure Python: microseconds per word, no dependencies, every weight readable.
"""
import json
import math
import os

from parser import _clean

HERE = os.path.dirname(os.path.abspath(__file__))
GATE_PATH = os.path.join(HERE, "gate_model.json")

CORRECTION_OPENERS = {"i", "make", "no", "or", "change", "wait", "sorry", "actually", "oops",
                      "matlab", "nahi", "nahin", "rather", "mean", "meant", "oh", "hmm", "um",
                      "uh", "err", "well", "instead", "not", "galti", "rehne"}
TAIL_WORDS = {"for", "please", "thanks", "thank", "as", "this", "if", "nothing", "na", "chahiye",
              "dikhao", "hai", "milega", "kya", "pls", "plz"}
ADDITION_WORDS = {"and", "also", "oh", "aur", "plus"}
FIELDS5 = ("category", "colour", "size", "brand", "max_price")
# experiment: a half-heard phrase ("under four ...") can only ADD a constraint, and the candidate
# list already ignores open fields, so it cannot change a single remaining product
# 0 = always block (v1); 1 = never block; 2 = allow only when the shopper has not paused (no
# punctuation on the last word: corrections usually follow a comma or full stop)
# v2 default 3: on dev 45.6 -> 46.0 with 0 wrong commits; on 6,000 generated requests no new
# wrong commits; on the hard set no new wrong commits
SOFT_OPEN = int(os.environ.get("AGENTX_SOFT_OPEN", "3"))

# measured on dev.jsonl (analyse.py): share of one-candidate moments where the target changed later
RISK_BY_GAP = {0: 0.22, 1: 0.011, 2: 0.019}
RISK_LATER = 0.02


def hard_block(P, words):
    """Moments when committing is never allowed."""
    if P["pending"] or P["open"]:
        paused = words[-1].rstrip()[-1:] in (",", ".", "?", "!", ";", ":")
        # 3 = like 2, and only for a number still being said ("one thousand ..."), never for a
        # cue still waiting for its number ("up to ..."): the request is clearly not finished
        if SOFT_OPEN == 0 or (SOFT_OPEN >= 2 and paused) or (SOFT_OPEN == 3 and P["pending"]):
            return True                 # a phrase is mid-way ("under four ...")
    if P["last_correction"] >= P["n"] - 2:
        return True                     # a correction was just announced
    last = _clean(words[-1].lower()).strip(",.!?;:")
    return last in CORRECTION_OPENERS


def features(P, words, sized):
    n = P["n"]
    last_raw = words[-1].rstrip()
    last = _clean(last_raw.lower()).strip(",.!?;:")
    pos = P["pos"]
    last_field_pos = max(pos.values()) if pos else -1
    gap = (n - 1) - last_field_pos
    last_field = max(pos, key=pos.get) if pos else None
    f = P["filters"]
    counts = {}
    for _, field, _ in P["mentions"]:
        counts[field] = counts.get(field, 0) + 1
    filled = sum(f[k] is not None for k in FIELDS5)
    all_set = all(f[k] is not None for k in ("category", "colour", "brand", "max_price")) and \
        (f["size"] is not None or not sized)
    x = {
        "gap0": gap == 0, "gap1": gap == 1, "gap2": gap == 2, "gap3": gap >= 3,
        "punct": last_raw[-1:] in (",", ".", "?", "!", ";", ":"),
        "corr_seen": P["last_correction"] >= 0,
        "dup_field": any(c > 1 for c in counts.values()),
        "filled": filled / 5.0,
        "all_set": all_set,
        "t": min(n, 25) / 25.0,
        "tail": last in TAIL_WORDS,
        "addition": last in ADDITION_WORDS,
    }
    for k in FIELDS5:
        x["last_" + k] = last_field == k
        x["gap0_" + k] = gap == 0 and last_field == k
    return {k: float(v) for k, v in x.items()}


class Gate:
    def __init__(self):
        self.model = None
        if os.environ.get("AGENTX_GATE", "learned") == "learned" and os.path.exists(GATE_PATH):
            with open(GATE_PATH) as fh:
                self.model = json.load(fh)
        default = self.model["risk_max"] if self.model else 0.05
        self.risk_max = float(os.environ.get("AGENTX_RISK_MAX", default))

    def risk(self, P, words, sized):
        if hard_block(P, words):
            return 1.0
        if self.model:
            x = features(P, words, sized)
            z = self.model["bias"] + sum(w * x.get(k, 0.0) for k, w in self.model["weights"].items())
            return 1.0 / (1.0 + math.exp(-z))
        # measured-table fallback
        if words[-1].rstrip()[-1:] in (",", ".", "?", "!", ";", ":"):
            return 0.30
        pos = P["pos"]
        gap = (P["n"] - 1) - (max(pos.values()) if pos else -1)
        return RISK_BY_GAP.get(gap, RISK_LATER)
