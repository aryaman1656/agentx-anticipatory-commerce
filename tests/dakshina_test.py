"""External spelling test: real romanised spellings of our Hindi words, from Google's Dakshina
dataset (native speakers romanising Hindi words; github.com/google-research-datasets/dakshina).

    python tests/dakshina_test.py PATH/TO/dakshina_dataset_v1.0/hi/lexicons

For every Hindi word the agent understands (colours, numbers, price cues, corrections), every
spelling native speakers actually used for it is put into a short request frame. A spelling
counts as read correctly when the request means the same as with our canonical spelling.
Measured for the rules alone, and for the rules + models (the reading finish() uses: Flan-T5 with
the whole request as context, then the tagger). Weighted = by how many annotators chose the spelling.
"""
import collections
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(ROOT, "starter_kit", "ps1-anticipatory-commerce")
sys.path[:0] = [os.path.join(ROOT, "agent"), KIT]
os.chdir(KIT)

from parser import parse  # noqa: E402

# Devanagari word -> (our canonical spelling, kind, request frame)
COL = "Pacevo {} hoodie size M"
NUM = "under {} hazaar"
WORDS = {
    "काला": ("kaala", "colour", COL), "काली": ("kaali", "colour", COL), "काले": ("kaale", "colour", COL),
    "लाल": ("laal", "colour", COL), "नीला": ("neela", "colour", COL), "नीली": ("neeli", "colour", COL),
    "हरा": ("hara", "colour", COL), "हरी": ("hari", "colour", COL), "पीला": ("peela", "colour", COL),
    "पीली": ("peeli", "colour", COL), "सफ़ेद": ("safed", "colour", COL), "सफेद": ("safed", "colour", COL),
    "गुलाबी": ("gulabi", "colour", COL), "भूरा": ("bhura", "colour", COL), "सुनहरा": ("sunehra", "colour", COL),
    "एक": ("ek", "number", NUM), "दो": ("do", "number", NUM), "तीन": ("teen", "number", NUM),
    "चार": ("char", "number", NUM), "पांच": ("paanch", "number", NUM), "पाँच": ("paanch", "number", NUM),
    "छह": ("chhah", "number", NUM), "सात": ("saat", "number", NUM), "आठ": ("aath", "number", NUM),
    "नौ": ("nau", "number", NUM), "दस": ("das", "number", NUM),
    "ग्यारह": ("gyarah", "number", "under {} sau"), "बारह": ("barah", "number", "under {} sau"),
    "तेरह": ("terah", "number", "under {} sau"), "चौदह": ("chaudah", "number", "under {} sau"),
    "पंद्रह": ("pandrah", "number", "under {} sau"), "पन्द्रह": ("pandrah", "number", "under {} sau"),
    "सोलह": ("solah", "number", "under {} sau"), "सत्रह": ("satrah", "number", "under {} sau"),
    "अठारह": ("atharah", "number", "under {} sau"), "उन्नीस": ("unnis", "number", "under {} sau"),
    "बीस": ("bees", "number", "under {} sau"), "पच्चीस": ("pachees", "number", "under {} sau"),
    "तीस": ("tees", "number", "under {} sau"), "चालीस": ("chalees", "number", "under {} sau"),
    "पचास": ("pachaas", "number", "under {} sau"),
    "ढाई": ("dhai", "number", "{} hazaar tak"), "डेढ़": ("dedh", "number", "{} hazaar tak"),
    "साढ़े": ("saadhe", "number", "{} teen hazaar tak"),
    "हज़ार": ("hazaar", "price word", "do {} tak"), "हजार": ("hazaar", "price word", "do {} tak"),
    "सौ": ("sau", "price word", "paanch {} tak"), "तक": ("tak", "price word", "2000 {}"),
    "कम": ("kam", "price word", "2000 se {}"), "अंदर": ("andar", "price word", "2000 ke {}"),
    "नीचे": ("neeche", "price word", "2000 ke {}"), "रुपये": ("rupees", "price word", "2000 {}"),
    "नहीं": ("nahi", "correction", "Pacevo hoodie black, {}, navy size M"),
    "मतलब": ("matlab", "correction", "Pacevo hoodie black {} navy size M"),
}


def sig(words):
    P = parse(words, VOCAB)
    return tuple(sorted(P["filters"].items())), P["last_correction"] >= 0


def load_lexicon(folder):
    spell = collections.defaultdict(collections.Counter)
    for f in os.listdir(folder):
        if f.endswith(".tsv"):
            with open(os.path.join(folder, f), encoding="utf-8") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 2 and parts[0] in WORDS:
                        spell[parts[0]][parts[1].lower()] += int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 1
    return spell


def main():
    global VOCAB
    import agent as A
    from evaluate import Tools
    ag = A.Agent(Tools())
    VOCAB = ag.vocab
    use_models = ag.use_models
    spell = load_lexicon(sys.argv[1])
    per_kind = collections.defaultdict(lambda: collections.Counter())
    misses = []
    skipped = []
    for dev, spellings in spell.items():
        canon, kind, frame = WORDS[dev]
        target = sig(frame.format(canon).split())
        if target == sig(frame.format("zzqx").split()):
            skipped.append(canon)                 # the frame means the same without the word
            continue
        for sp, n in spellings.items():
            words = frame.format(sp).split()
            ok_rules = sig(words) == target
            ok_models = ok_rules
            if not ok_rules and use_models:
                ag.start("dk"); ag.words = words
                i = frame.split().index("{}")
                t5 = ag._translate_full(i)
                if t5:
                    ok_models = sig(words[:i] + t5 + words[i + 1:]) == target
                if not ok_models and ag.use_tagger:
                    ag._tag_all(full=True)
                    ok_models = sig([t for a in ag.aug for t in a]) == target
            c = per_kind[kind]
            c["spellings"] += 1; c["weight"] += n
            c["rules"] += ok_rules; c["rules_w"] += n * ok_rules
            c["models"] += ok_models; c["models_w"] += n * ok_models
            if not ok_models:
                misses.append((n, sp, dev, canon))
    tot = collections.Counter()
    print(f"{'kind':12} {'spellings':>9} {'rules':>8} {'rules+models':>13} {'rules (weighted)':>17} {'rules+models (w)':>17}")
    for kind, c in sorted(per_kind.items()) + [("ALL", None)]:
        if c is None:
            c = tot
        else:
            tot.update(c)
        print(f"{kind:12} {c['spellings']:9} {c['rules'] / c['spellings']:8.1%} {c['models'] / c['spellings']:13.1%} "
              f"{c['rules_w'] / c['weight']:17.1%} {c['models_w'] / c['weight']:17.1%}")
    print(f"\nwords found in Dakshina: {len(spell)} of {len(WORDS)}; not testable in a frame: {sorted(set(skipped))}")
    print("not in Dakshina:", sorted({c for d, (c, _, _) in WORDS.items() if d not in spell}))
    print("most common spellings still misread (annotators, spelling, word, ours):")
    for m in sorted(misses, reverse=True)[:40]:
        print("  ", m)


if __name__ == "__main__":
    main()
