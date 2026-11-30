"""Train the learned commit gate (logistic regression) and pick its risk threshold.

    python training/train_gate.py

1. Runs the agent (rules only, never committing) over the generated dev-style requests in
   data/synth_plain.jsonl and records every moment where exactly one product was left:
   the features of that moment and whether that product turned out to be the answer.
2. Fits P(the answer still changes | features) with logistic regression.
3. Replays the commit policy "commit at the first moment with risk <= threshold" on those
   requests, using the real scoring (+0.6 x share still to come if right, -1.0 if wrong), and
   keeps the best threshold, capped so that the expected wrong-commit rate stays tiny.
Writes agent/gate_model.json. dev.jsonl is never used here: it stays an honest check.
"""
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(ROOT, "starter_kit", "ps1-anticipatory-commerce")
os.environ["AGENTX_GATE_RECORD"] = "1"
os.environ["AGENTX_MODELS"] = "0"
os.environ["AGENTX_GATE"] = "table"
sys.path.insert(0, os.path.join(ROOT, "agent"))
sys.path.insert(0, KIT)
os.chdir(KIT)

import numpy as np                                   # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GroupKFold       # noqa: E402

from agent import Agent                              # noqa: E402
from evaluate import Tools                           # noqa: E402
from gate import features, hard_block                # noqa: E402


def collect(path):
    reqs = [json.loads(l) for l in open(path, encoding="utf-8")]
    tools = Tools()
    agent = Agent(tools)
    moments = []
    for r in reqs:
        agent.gate_log = []
        agent.start(r["id"])
        for w in r["words"]:
            agent.observe(w)
        agent.finish()
        for rid, t, cand, P, words, sized in agent.gate_log:
            if hard_block(P, words):
                continue
            moments.append({"rid": rid, "t": t, "n": len(r["words"]), "x": features(P, words, sized),
                            "unsafe": cand != r["target"]})
    return reqs, moments


def replay(moments, probs, thr):
    """Score of 'commit at the first moment with p <= thr' (per request, averaged x100)."""
    by = defaultdict(list)
    for m, p in zip(moments, probs):
        by[m["rid"]].append((m["t"], p, m))
    gain = wrong = 0
    for rid, ms in by.items():
        for t, p, m in sorted(ms, key=lambda z: z[0]):
            if p <= thr:
                if m["unsafe"]:
                    gain -= 1.0
                    wrong += 1
                else:
                    gain += 0.6 * (m["n"] - t) / m["n"]
                break
    return gain, wrong


def main():
    reqs, moments = collect(os.path.join(ROOT, "data", "synth_plain.jsonl"))
    keys = sorted(moments[0]["x"])
    X = np.array([[m["x"][k] for k in keys] for m in moments])
    y = np.array([m["unsafe"] for m in moments], dtype=int)
    groups = [m["rid"] for m in moments]
    print(f"{len(reqs)} requests, {len(moments)} one-candidate moments, {y.mean():.1%} unsafe")

    # cross-validated probabilities, so the threshold is chosen on unseen requests
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    n = len(reqs)
    print("threshold  score+  wrong_commits")
    best = None
    for thr in (0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1):
        g, w = replay(moments, oof, thr)
        print(f"  {thr:5.3f}   {100 * g / n:6.2f}   {w} ({w / n:.2%} of requests)")
        # keep wrong commits below 0.3% of requests: they cost trust as well as points
        if w / n <= 0.003 and (best is None or g > best[1]):
            best = (thr, g)
    thr = best[0] if best else 0.01
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
    model = {"bias": float(clf.intercept_[0]),
             "weights": {k: float(w) for k, w in zip(keys, clf.coef_[0])},
             "risk_max": thr,
             "trained_on": f"{len(reqs)} generated requests, {len(moments)} moments"}
    with open(os.path.join(ROOT, "agent", "gate_model.json"), "w") as fh:
        json.dump(model, fh, indent=1)
    print("chosen threshold", thr)
    for k, w in sorted(model["weights"].items(), key=lambda kv: kv[1]):
        print(f"  {k:16} {w:+.2f}")


if __name__ == "__main__":
    main()
