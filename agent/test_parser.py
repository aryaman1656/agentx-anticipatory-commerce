"""Generalisation check: parse requests written in wording that is NOT in dev.jsonl.

Run from the starter kit folder:  python ../../agent/test_parser.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")

from search import load_catalogue  # noqa: E402
from parser import Vocab, parse    # noqa: E402

vocab = Vocab(load_catalogue())
total = bad = 0
with open(os.path.join(HERE, "stress.jsonl"), encoding="utf-8") as fh:
    for line in fh:
        q = json.loads(line)
        total += 1
        got = parse(q["text"].split(), vocab)["filters"]
        diff = {k: (got[k], v) for k, v in q["filters"].items() if str(got[k]).lower() != str(v).lower()}
        if diff:
            bad += 1
            print("MISS", q["text"], "|", {k: f"got {a!r}, want {b!r}" for k, (a, b) in diff.items()})
print(f"{total - bad}/{total} novel-wording requests parsed exactly")
