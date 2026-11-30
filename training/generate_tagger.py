"""Training data for the v2 span tagger (a sentence-level replacement for the word translator).

    python training/generate_tagger.py

Every generated request already carries one label per word (generate.py): "<keep>" for words the
rules understand, "none" for filler, or the canonical word(s) the rules should read instead
("sabz" -> "green", "joggrs" -> "track pants", "scrap" -> "no wait"). The tagger sees the whole
sentence so far and labels every word at once, so context decides ("dark" before "laal").

Adds, on top of generate.py's requests:
  * typo practice inside real sentences: a rule-known word is misspelt, label = the word itself
  * extra filler words (names, occasions, product-description words) labelled "none"
  * prefix truncation: 40% of examples stop mid-request, as the agent sees them while streaming
Only TRAIN-side word lists are used; the hard test set's held-out variants never appear.
Writes data/tagger_train.jsonl, data/tagger_val.jsonl, data/tagger_labels.json.
"""
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generate as G                       # noqa: E402
import lexicon as LX                       # noqa: E402
from filler import FILLER                  # noqa: E402
from parser import Tok, _clean             # noqa: E402

KEEP = "<keep>"
N_MAIN = int(os.environ.get("TAGGER_N", "36000"))
SUFFIX = os.environ.get("TAGGER_SUFFIX", "")        # e.g. "_big": data/tagger_big_train.jsonl


def main():
    rng = random.Random(77)
    gen = G.Gen(part=0, seed=31, p_variant=0.45)
    gen_plain = G.Gen(part=0, seed=32, p_variant=0.0)
    test_words = {v.lower() for tab in (LX.COLOUR, LX.CATEGORY, LX.SIZE, LX.PREFIX, LX.NUMBER_WORDS,
                                        LX.PRICE_CUE, LX.CORRECTION) for lists in tab.values() for v in lists[1]}
    desc_words = sorted({w for p in G.CAT for w in re.findall(r"[a-z]+", p["description"].lower())
                         if len(w) > 3 and not G.rule_known(w) and w not in FILLER and w not in test_words})
    none_pool = [w for w in gen.none_words if w.lower() not in test_words] + desc_words

    rows = []
    for i in range(N_MAIN + N_MAIN // 6):
        g = gen if i < N_MAIN else gen_plain
        r = g.request(f"tg-{i}", need_earliest=False)
        words = list(r["words"])
        labels = [KEEP if l is None else l for l in r["_labels"]]

        # typo practice: misspell 1-2 rule-known words, the label is the word itself
        if rng.random() < 0.4:
            for _ in range(1 if rng.random() < 0.75 else 2):
                idx = [k for k, w in enumerate(words) if labels[k] == KEEP
                       and len(_clean(Tok(w).low)) >= 3 and _clean(Tok(w).low).isalpha()
                       and _clean(Tok(w).low) not in FILLER and _clean(Tok(w).low) not in {"and", "the", "than", "for"}]
                if not idx:
                    break
                k = rng.choice(idx)
                core = Tok(words[k]).low
                orig = words[k].strip(",.!?;:\"'()")
                bad = G.typo1(core, rng)
                if bad == core or G.rule_known(bad) or bad in FILLER or bad in test_words:
                    continue
                tail = words[k][len(words[k].rstrip(",.!?;:")):]
                words[k] = bad + tail
                labels[k] = orig if orig.lower() in G.BRAND_WORDS else core
        # filler practice: drop a non-shopping word somewhere
        if rng.random() < 0.3 and none_pool:
            k = rng.randrange(len(words) + 1)
            words.insert(k, rng.choice(none_pool))
            labels.insert(k, "none")
        # streaming view: stop part-way through
        if rng.random() < 0.4 and len(words) > 3:
            cut = rng.randint(2, len(words) - 1)
            words, labels = words[:cut], labels[:cut]
        rows.append({"words": words, "labels": labels})

    rng.shuffle(rows)
    label_set = sorted({l for r in rows for l in r["labels"]})
    label_set.remove(KEEP)
    label_set = [KEEP] + label_set
    data = os.path.join(G.ROOT, "data")
    nv = len(rows) // 20
    G.write(os.path.join(data, f"tagger{SUFFIX}_val.jsonl"), rows[:nv])
    G.write(os.path.join(data, f"tagger{SUFFIX}_train.jsonl"), rows[nv:])
    with open(os.path.join(data, f"tagger{SUFFIX}_labels.json"), "w", encoding="utf-8") as fh:
        json.dump(label_set, fh, ensure_ascii=False)
    n_lab = sum(1 for r in rows for l in r["labels"] if l not in (KEEP, "none"))
    print(f"examples {len(rows)}  labels {len(label_set)}  translated words {n_lab}")


if __name__ == "__main__":
    main()
