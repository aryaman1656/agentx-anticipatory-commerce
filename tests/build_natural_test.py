"""A second, independent test set: 80 requests written by hand (not by training/generate.py),
around real target products, in free natural wording: slang, typos, Hinglish, corrections.

    python tests/build_natural_test.py   ->  tests/natural_test.jsonl

It exists to check that gains on the generated hard set are not just the model fitting our own
generator. Targets come from the catalogue; each filter set picks exactly one product.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "starter_kit", "ps1-anticipatory-commerce"))
from search import load_catalogue  # noqa: E402

# (target, filters: category, colour, size, brand, max_price, text, tags)
R = [
    ("P0963", ("caps", "navy", None, "Urbanyx", 400), "need a navy cap, Urbanyx one, nothing above 400", []),
    ("P0544", ("dresses", "black", "M", "Mehrin", 1900), "looking for a black Mehrin dress in medium, keep it under 1900 bucks", []),
    ("P0304", ("t-shirts", "red", "L", "Loomsy", 500), "Loomsy ki laal tshirt chahiye, size L, 500 se kam", ["code_mixed"]),
    ("P0285", ("t-shirts", "green", "S", "Northweft", 900), "northwest green tee small, under 900", []),
    ("P0834", ("track pants", "black", "XS", "Pacevo", 1100), "pacevo joggers in black, xs, should be less than eleven hundred", []),
    ("P0290", ("t-shirts", "navy", "L", None, 600), "a navy blue t shirt, large, max 600 rupees", []),
    ("P0483", ("dresses", "pink", "XS", "Loomsy", 3000), "show me pink dresses by Loomsy, extra small, i can spend up to 3k", []),
    ("P0094", ("sneakers", "navy", "11", "Kudova", 8000), "kudova sneakers, navy, UK eleven, under 8000 pls", []),
    ("P1017", ("watches", "blue", None, "Tikkra", 4700), "Tikkra watch with a blue dial under 4700", []),
    ("P0697", ("hoodies", "maroon", "XS", "Strydo", 1800), "burgundy Strydo hoodie xs below 1800", []),
    ("P0359", ("shirts", "beige", "L", "Loomsy", None), "loomsy shirt, cream-ish beige, L", []),
    ("P0560", ("kurtas", "green", "M", "Mehrin", 1500), "mehrin kurta hara rang medium size pandrah sau tak", ["code_mixed"]),
    ("P0834", ("track pants", "black", "XS", "Pacevo", 1500), "pacevo track pants black size S, sorry XS, under 1500", ["correction"]),
    ("P0465", ("jeans", "navy", "32", "Northweft", 1800), "northweft dark blue denims 32 waist under 1800", []),
    ("P0377", ("shirts", "beige", "M", "Tanaro", 3400), "Tanaro formal shirt beige medium max 3400", []),
    ("P0388", ("shirts", "olive", "M", "Loomsy", 1800), "olive green loomsy shirt in M within 1800", []),
    ("P0790", ("jackets", "brown", "XXL", "Urbanyx", 3000), "urbanyx brown jacket XXL, three thousand max", []),
    ("P0483", ("dresses", "pink", "XS", "Loomsy", 2300), "pink loomsy dress under 2300. oh and size XS", ["late_constraint"]),
    ("P0065", ("running shoes", "white", "8", "Strydo", 2300), "strydo runing shoes, white, size 8, upto 2300", []),
    ("P0948", ("caps", "beige", None, "Pacevo", 500), "a beige pacevo topi under 500", ["code_mixed"]),
    ("P0620", ("kurtas", "pink", "XXL", "Mehrin", 2500), "mehrin gulabi kurta double XL dhai hazaar tak", ["code_mixed"]),
    ("P0648", ("hoodies", "grey", "L", "Loomsy", 4500), "grey hoodie from loomsy large size budget 4500", []),
    ("P0812", ("track pants", "grey", "S", "Strydo", 1500), "Strydo grey trackies small under 1500", []),
    ("P0740", ("jackets", "beige", "L", "Zentrail", 3700), "Zentrail jacket in beige, L, under 3700", []),
    ("P0171", ("sandals", "olive", "6", "Urbanyx", 1200), "urbanyx flip-flops olive size 6 below 1200", []),
    ("P0074", ("running shoes", "navy", "6", "Zentrail", 6400), "zentral running shoes in navy, UK 6, under 6400", []),
    ("P0668", ("hoodies", "navy", "M", "Pacevo", 2600), "pacevo navy sweatshirt with hood, M, 2600 max", []),
    ("P0355", ("shirts", "white", "XL", "Loomsy", 3100), "white loomsy shirt size L, no sorry XL, under 3100", ["correction"]),
    ("P0708", ("jackets", "brown", "M", "Northweft", 5000), "Northweft brown jacket medium under 5000", []),
    ("P0670", ("hoodies", "navy", "XL", "Pacevo", 2000), "mujhe pacevo ka navy hoodie chahiye XL mein, 2000 tak", ["code_mixed"]),
    ("P0210", ("sandals", "black", "10", "Kudova", 1900), "kudova chappals black size 10 under 1900", ["code_mixed"]),
    ("P0410", ("jeans", "grey", "34", "Tanaro", 1500), "tanaro jeans charcoal grey 34 waist below 1500", []),
    ("P0746", ("jackets", "brown", "S", "Zentrail", 4300), "zentrail jacket chocolate brown small under 4300", []),
    ("P0077", ("running shoes", "black", "6", "Zentrail", None), "black zentrail running shoes size 6", []),
    ("P0154", ("sneakers", "grey", "9", "Loomsy", 8500), "Loomsy grey sneakers, nine, budget 8500", []),
    ("P0551", ("kurtas", "maroon", "XL", "Tanaro", 1200), "tanaro wine coloured kurta XL under 1200", []),
    ("P0523", ("dresses", "yellow", "L", "Mehrin", 4000), "mehrin yellow dress L, mustard if possible, 4000 max", []),
    ("P0189", ("sandals", "navy", "8", "Strydo", 1800), "strydo sandals in navy, size 8, under 1800", []),
    ("P0493", ("dresses", "navy", "L", "Loomsy", 2300), "loomsy dress navy large below 2300", []),
    ("P0061", ("running shoes", "black", "7", "Pacevo", 4000), "pacevo running shoes in red, oops, black, size 7, under 4000", ["correction"]),
    ("P0762", ("jackets", "beige", "S", "Urbanyx", 4500), "urbanyx beige jacket, small, under 4.5k", []),
    ("P0283", ("t-shirts", "yellow", "XL", "Pacevo", 1100), "pacevo peeli tshirt XL gyarah sau tak", ["code_mixed"]),
    ("P0516", ("dresses", "pink", "S", "Mehrin", 3900), "mehrin dress, baby pink, S, under 3900", []),
    ("P0721", ("jackets", "olive", "XL", "Northweft", 2100), "army green northweft jacket, XL, under 2100", []),
    ("P0021", ("running shoes", "white", "9", "Kudova", None), "kudova running shoes white size 9", []),
    ("P0085", ("sneakers", "white", "11", "Loomsy", 2900), "white loomsy sneakers UK 11 under 2900", []),
    ("P0235", ("t-shirts", "grey", "S", "Pacevo", 1400), "pacevo grey tee S under 1400", []),
    ("P0603", ("kurtas", "yellow", "XL", "Mehrin", 1300), "mehrin kurta haldi yellow XL terah sau tak", ["code_mixed"]),
    ("P0078", ("running shoes", "black", "7", "Zentrail", 6000), "zentrail running shoes, black, 7, under 6000", []),
    ("P0142", ("sneakers", "beige", "8", "Pacevo", None), "pacevo sneakers in beige size 8", []),
    ("P0212", ("sandals", "grey", "8", "Kudova", 1000), "kudova slippers grey size 8 under 1000", []),
    ("P0669", ("hoodies", "navy", "L", "Pacevo", 3000), "pacevo hoodie black, wait no, navy, large, under 3000", ["correction"]),
    ("P0333", ("shirts", "blue", "XL", "Loomsy", 2900), "loomsy shirt sky blue XL below 2900", []),
    ("P0745", ("jackets", "black", "XL", "Zentrail", 3800), "zentrail jacket jet black XL under 3800", []),
    ("P0206", ("sandals", "black", "9", "Strydo", None), "strydo sandals black size 9", []),
    ("P0055", ("running shoes", "blue", "9", "Pacevo", 4800), "Pacevo running shoes royal blue 9 under 4800", []),
    ("P0227", ("sandals", "navy", "9", "Urbanyx", 1500), "urbanyx sandals navy 9 under 1500", []),
    ("P0018", ("running shoes", "white", "6", "Kudova", 5200), "kudova running shoes white six under 5200", []),
    ("P0365", ("shirts", "navy", "XL", "Loomsy", 2000), "loomsy navy shirt XL, keep it under 2k", []),
    ("P0590", ("kurtas", "blue", "XS", "Kesar Loom", 2800), "Kesar Loom blue kurta XS under 2800", []),
    ("P0658", ("hoodies", "maroon", "M", "Loomsy", 1500), "loomsy hoodie in maroon, medium, under 1500", []),
    ("P0475", ("dresses", "red", "XS", "Tanaro", 2100), "tanaro red dress XS under 2100", []),
    ("P0264", ("t-shirts", "navy", "S", "Pacevo", 800), "pacevo tee navy S, eight hundred max", []),
    ("P0066", ("running shoes", "white", "9", "Strydo", 3300), "strydo running shoes white UK 9 under 3300", []),
    ("P0063", ("running shoes", "black", "9", "Pacevo", 5300), "pacevo black running shoes size 10, no, 9, under 5300", ["correction"]),
    ("P0568", ("kurtas", "white", "XL", "Kesar Loom", 1300), "kesar loom white kurta XL under 1300", []),
    ("P0122", ("sneakers", "black", "7", "Pacevo", 5900), "pacevo sneakers kaale size 7 under 5900", ["code_mixed"]),
    ("P0294", ("t-shirts", "white", "M", None, 1500), "plain white tshirt medium under 1500", []),
    ("P0666", ("hoodies", "black", "XXL", "Pacevo", 2800), "pacevo hoodie black 2XL under 2800", []),
    ("P0417", ("jeans", "navy", "32", "Tanaro", 1800), "Tanaro jeans navy blue 32 under 1800", []),
    ("P0312", ("shirts", "navy", "S", "Tanaro", 900), "tanaro shirt, navy, small, nothing over 900", []),
    ("P0108", ("sneakers", "green", "7", "Loomsy", None), "loomsy sneakers green size 7", []),
    ("P0140", ("sneakers", "beige", "6", "Pacevo", 3300), "pacevo beige sneakers six UK under 3300", []),
    ("P0414", ("jeans", "black", "34", "Tanaro", 2200), "tanaro black jeans 34 waist, budget twenty two hundred", []),
    ("P0476", ("dresses", "red", "S", "Tanaro", 1500), "tanaro dress red small fifteen hundred max", []),
    ("P0055", ("running shoes", "blue", "9", "Pacevo", 4300), "pacevo runners in blue size 9 under 4300", []),
    ("P0523", ("dresses", "yellow", "L", "Mehrin", 3500), "mehrin yellow dress large under 3500", []),
    ("P0309", ("t-shirts", "green", "M", "Loomsy", 500), "loomsy green tshirt M under 500", []),
    ("P0650", ("hoodies", "grey", "M", "Urbanyx", 1200), "urbanyx hoodie grey colour M size max 1200 rs", []),
    ("P0696", ("hoodies", "navy", "XL", "Strydo", 2000), "strydo navy hoodie XL under 2000", []),
]


def main():
    cat = {p["product_id"]: p for p in load_catalogue()}
    rows = []
    for i, (t, (c, col, s, b, mp), text, tags) in enumerate(R):
        p = cat[t]
        assert (p["category"], p["colour"], p["brand"]) == (c, col, b or p["brand"]), (i, p)
        f = {"category": c, "colour": col, "size": s, "brand": b, "max_price": mp}
        rows.append({"id": f"nat-{i:03d}", "text": text, "words": text.split(), "filters": f,
                     "target": t, "tags": tags})
    with open(os.path.join(ROOT, "tests", "natural_test.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "requests")


if __name__ == "__main__":
    main()
