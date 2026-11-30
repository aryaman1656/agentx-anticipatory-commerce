"""Robustness: feed the agent strange requests and check it never raises, always returns a
product id or None, and every observe() result has the expected shape.

    python tests/crash_test.py
"""
import os
import random
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(ROOT, "starter_kit", "ps1-anticipatory-commerce")
sys.path[:0] = [os.path.join(ROOT, "agent"), KIT]
os.chdir(KIT)
from evaluate import Tools  # noqa: E402
import agent as A           # noqa: E402

CASES = [
    [], [""], [" "], ["   ", ""], ["!!"], ["…"], ["-"], ["?", "?", "?"], ["😀"], ["👟", "🔥", "pls"],
    ["Pacevo"], ["hoodie"], ["under"], ["under", "four"], ["size"], ["no", "wait"], ["actually"],
    ["₹"], ["₹1,50,000"], ["rs."], ["2k-3k"], ["1,500,"], ["0"], ["-500"], ["99999999999999999999"],
    ["0.0001k"], ["1e9"], ["NaN"], ["inf"], ["1/2"], ["½"], ["१५००"], ["₹१,५००"],
    "मुझे काला हूडी चाहिए साइज़ M दो हज़ार तक".split(),
    "मुझे लाल कुर्ता चाहिए".split(),
    "PACEVO BLACK HOODIE SIZE M UNDER 2000".split(),
    "pacevo pacevo pacevo pacevo black black black hoodie hoodie".split(),
    "black hoodie size M size L size XL size S size M under 2000 under 3000 under 1000".split(),
    "sorry sorry sorry no wait actually i mean or rather".split(),
    "red blue green black white hoodie jeans kurta sneakers watch".split(),
    "a b c d e f g h i j k l m n o p q r s t u v w x y z".split(),
    "asdkjh qwpoei zmxncb lkjhgf poiuyt".split(),
    "show me a purple unicorn spaceship size 99 under 5 rupees".split(),
    "Kesar".split(), "Kesar Loom".split(), "Kesar Loom Kesar".split(),
    "under four".split(), "under four thousand five hundred and".split(),
    "saadhe".split(), "saadhe teen".split(), "dhai hazaar se kam, nahi, matlab teen".split(),
    ["hoodie\nsize", "M\t"], ["black​hoodie"], ["hoo\u0000die"], ["x" * 500],
    ["Pacevo,", "black,", "hoodie,", "M,", "2000,", "please,", "thanks,"],
    ("I need a black Pacevo hoodie size M under 2000 " * 8).split(),
]


def random_case(rng, vocab):
    n = rng.randint(1, 40)
    return [rng.choice(vocab) for _ in range(n)]


def main():
    ag = A.Agent(Tools())
    rng = random.Random(5)
    vocab = sorted(set(" ".join(" ".join(c) for c in CASES).split())) + \
        ["Pacevo", "Urbanyx", "Strydo", "hoodie", "jeans", "kurta", "under", "size", "M", "XL", "9",
         "2000", "1,500", "hazaar", "sau", "teen", "laal", "kaala", "nahi", "sorry", ",", "and", "rs"]
    cases = CASES + [random_case(rng, vocab) for _ in range(400)]
    fails = 0
    worst = 0.0
    t0 = time.time()
    for k, words in enumerate(cases):
        try:
            ag.start(f"crash-{k}")
            for w in words:
                s = time.perf_counter()
                out = ag.observe(w)
                worst = max(worst, time.perf_counter() - s)
                assert out is None or isinstance(out, dict), out
                if out and "commit" in out:
                    assert isinstance(out["commit"], str)
            res = ag.finish()
            assert res is None or (isinstance(res, str) and res.startswith("P")), res
        except Exception:
            fails += 1
            print(f"FAIL case {k}: {words[:12]}")
            traceback.print_exc(limit=3)
    print(f"{len(cases)} requests, {fails} failures, slowest observe {worst * 1000:.1f} ms, "
          f"{time.time() - t0:.0f}s total")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
