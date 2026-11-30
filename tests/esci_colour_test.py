"""External colour test: real colour names from Amazon product listings (Shopping Queries
Dataset / ESCI, github.com/amazon-science/esci-data, Apache-2.0).

    python tests/esci_colour_test.py [PATH/TO/shopping_queries_dataset_products.parquet]

The 400 most common US colour strings were listed first; every one a person would clearly call
one of the catalogue's 16 colours was mapped by hand BEFORE running the agent (below). Names that
fit none of them (purple, teal, multicolor, chrome, ...) or two of them (dark blue, wine red) are
left out. Each name is put in the request "Pacevo <name> hoodie size M". It counts as read
correctly when the agent's colour filter is the mapped colour: by the rules alone, and by the
rules + models (Flan-T5 with the whole request as context, then the tagger). With the parquet
path, results are also weighted by how many listings use each name.
"""
import collections
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(ROOT, "starter_kit", "ps1-anticipatory-commerce")
sys.path[:0] = [os.path.join(ROOT, "agent"), KIT]
os.chdir(KIT)

MAP = {
    "black": "black matte-black jet-black midnight-black classic-black solid-black dark-black natural-black "
             "all-black gloss-black black-heather deep-black true-black pure-black matt-black flat-black "
             "charcoal-black ebony black-leather black-suede black-patent black-nubuck textured-black heather-black",
    "white": "white ivory off-white off_white bright-white pure-white soft-white cream-white ivory-white "
             "pearl-white snow-white optical-white true-white natural-white vintage-white matte-white",
    "grey": "grey gray charcoal dark-grey light-grey dark-gray light-gray heather-grey heather-gray graphite "
            "slate charcoal-heather grey-heather charcoal-grey charcoal-gray sport-grey space-gray space-grey "
            "ash slate-grey anthracite gunmetal light-grey-heather dark-heather-grey",
    "navy": "navy navy-blue dark-navy midnight-blue collegiate-navy heather-navy navy-heather",
    "blue": "blue light-blue royal-blue sky-blue baby-blue cobalt-blue cobalt ocean-blue deep-blue denim-blue "
            "ice-blue lake-blue sapphire-blue royal",
    "red": "red scarlet",
    "maroon": "maroon burgundy wine",
    "green": "green dark-green light-green forest-green hunter-green kelly-green emerald-green",
    "olive": "olive olive-green army-green olive-drab military-green",
    "yellow": "yellow mustard lemon neon-yellow",
    "pink": "pink hot-pink light-pink blush blush-pink baby-pink dusty-pink pale-pink rose-pink neon-pink",
    "brown": "brown dark-brown chocolate chocolate-brown coffee espresso chestnut medium-brown rustic-brown "
             "rich-brown mocha",
    "beige": "beige cream nude sand khaki light-beige desert-sand",
    "tan": "tan camel caramel",
    "gold": "gold golden yellow-gold champagne-gold brushed-gold",
    "silver": "silver sterling-silver silver-tone silvery sliver",
}
FRAME = "Pacevo {} hoodie size M"


def main():
    import agent as A
    from evaluate import Tools
    from parser import parse
    ag = A.Agent(Tools())
    counts = collections.Counter()
    if len(sys.argv) > 1:
        import pyarrow.parquet as pq
        t = pq.read_table(sys.argv[1], columns=["product_color", "product_locale"])
        for s, loc in zip(t.column("product_color").to_pylist(), t.column("product_locale").to_pylist()):
            if loc == "us" and s:
                counts[s.strip().lower()] += 1
    rows = [(name.replace("-", " ").replace("_", "-"), colour) for colour, names in MAP.items() for name in names.split()]
    res = collections.Counter()
    misses = []
    for name, colour in rows:
        words = FRAME.format(name).split()
        got = parse(words, ag.vocab)["filters"]["colour"]
        ok_rules = got == colour
        ok_models = ok_rules
        if not ok_rules and ag.use_models:
            ag.start("esci"); ag.words = words
            aug = [ag._translate_full(i) or [w] for i, w in enumerate(words)]
            got = parse([t for a in aug for t in a], ag.vocab)["filters"]["colour"]
            ok_models = got == colour
            if not ok_models and ag.use_tagger:
                ag._tag_all(full=True)
                got = parse([t for a in ag.aug for t in a], ag.vocab)["filters"]["colour"]
                ok_models = got == colour
        w = counts.get(name, 0)
        res["n"] += 1; res["rules"] += ok_rules; res["models"] += ok_models
        res["w"] += w; res["rules_w"] += w * ok_rules; res["models_w"] += w * ok_models
        if not ok_models:
            misses.append((w, name, colour, got))
    print(f"{res['n']} colour names   rules {res['rules'] / res['n']:.1%}   rules+models {res['models'] / res['n']:.1%}")
    if res["w"]:
        print(f"weighted by {res['w']:,} Amazon listings   rules {res['rules_w'] / res['w']:.1%}   "
              f"rules+models {res['models_w'] / res['w']:.1%}")
    print("still misread (listings, name, should be, got):")
    for m in sorted(misses, reverse=True):
        print("  ", m)


if __name__ == "__main__":
    main()
