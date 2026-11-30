"""Incremental request parser: words so far -> shopping filters.

Pure, rule-based and fast (well under 1 ms per word). It understands:
  * category synonyms ("slides", "floaters" -> sandals; "runners", "jogging shoes" -> running shoes)
  * colour synonyms and compounds ("navy blue" -> navy, "olive green" -> olive, "golden" -> gold)
  * sizes in letters, words and numbers ("extra large", "double XL", "2XL", "size nine", "UK 10",
    "32 waist", "das number")
  * budgets in digits, words and Hindi ("forty five hundred", "0.8k", "saadhe teen hazaar")
  * Hindi-English code-mixed words (kaala, gulabi, tak, se kam, ...)
  * corrections: the last mention of a field wins ("black, no wait, white")

`parse(words)` returns the filters plus bookkeeping the agent uses to decide when it is safe to
commit: which filters are still "open" (a number or compound that may continue with the next
word), and whether a correction cue was just heard.
"""
import re

# ---------------------------------------------------------------- vocabularies

CATEGORY_PHRASES = {
    "running shoes": ["running shoes", "running shoe", "running sneakers", "running sneaker",
                      "runners", "runner shoes", "jogging shoes", "jogging sneakers", "jogging sneaker", "jogging shoe", "sports shoes",
                      "sport shoes", "trainers", "running trainers", "running", "jogging"],
    "sneakers": ["casual sneakers", "casual sneaker", "casual shoes", "casual shoe", "sneakers",
                 "sneaker", "canvas shoes", "lifestyle shoes", "street shoes"],
    "sandals": ["sandals", "sandal", "slides", "floaters", "floater", "flip flops", "flip-flops",
                "flipflops", "chappals", "chappal", "slippers", "slipper"],
    "hoodies": ["hoodies", "hoodie", "hooded sweatshirt", "hooded sweatshirts", "sweatshirt",
                "sweatshirts", "hoody"],
    "t-shirts": ["t-shirts", "t-shirt", "t shirts", "t shirt", "tshirts", "tshirt", "tees", "tee",
                 "polo", "polos"],
    "shirts": ["casual shirts", "casual shirt", "formal shirt", "formal shirts", "shirts", "shirt"],
    "track pants": ["track pants", "track pant", "trackpants", "trackpant", "joggers", "jogger",
                    "jogger pants", "sweatpants", "sweat pants", "lowers"],
    "jeans": ["pair of jeans", "pair of denims", "jeans", "denims", "denim"],
    "jackets": ["jackets", "jacket"],
    "dresses": ["dresses", "dress", "frock", "frocks", "gown"],
    "kurtas": ["kurtas", "kurta", "kurtis", "kurti"],
    "backpacks": ["backpacks", "backpack", "rucksacks", "rucksack", "bag pack", "bagpack",
                  "bag packs", "school bag", "laptop bag", "college bag"],
    "caps": ["caps", "cap", "baseball cap", "hats", "hat"],
    "headphones": ["headphones", "headphone", "headsets", "headset", "earphones", "earphone",
                   "earbuds"],
    "watches": ["wrist watches", "wrist watch", "wristwatches", "wristwatch", "watches", "watch"],
    "wallets": ["wallets", "wallet", "purse", "purses"],
}
# words that only mean something together with the next one ("running" waits for "shoes")
CATEGORY_PREFIXES = {"running", "jogging", "casual", "formal", "hooded", "t", "track", "pair",
                     "bag", "school", "laptop", "wrist", "baseball", "sweat", "jogger", "flip",
                     "sports", "sport", "canvas", "college", "lifestyle", "street", "runner"}

COLOUR_PHRASES = {
    "navy": ["navy blue", "navy", "dark blue"],
    "olive": ["olive green", "olive"],
    "grey": ["grey", "gray", "charcoal"],
    "gold": ["golden", "gold", "sunehra", "sunehri", "sunehre", "sunahra", "sunahri"],
    "silver": ["silver", "chandi", "chaandi", "rupehla", "rupehli"],
    "black": ["black", "kaala", "kala", "kaali", "kali", "kaale", "kale", "kaalaa"],
    "white": ["white", "off white", "safed", "safaid", "sufaid", "safeid", "safedd"],
    "red": ["red", "laal", "lal", "laali", "surkh"],
    "blue": ["blue", "neela", "nila", "neeli", "neele", "nile", "neelaa", "aasmani", "asmani"],
    "green": ["green", "hara", "hari", "haraa", "hare", "harey"],
    "yellow": ["yellow", "peela", "pila", "peeli", "pili", "peele", "peelaa"],
    "pink": ["pink", "gulabi", "gulaabi", "gulaabee"],
    "brown": ["brown", "bhura", "bhoora", "bhuraa", "bhure", "bhoori", "bhuri"],
    "maroon": ["maroon", "burgundy", "wine", "mehroon", "mehrun", "maroonish"],
    "beige": ["beige", "cream", "khaki"],
    "tan": ["tan"],
}
COLOUR_PREFIXES = {"navy", "olive", "dark", "off", "gehra"}
COLOUR_PHRASES["navy"] += ["gehra neela", "gehra nila"]

# Devanagari words and digits typed instead of Latin script -> the Latin spelling the rules know
DEVANAGARI = {
    "काला": "kaala", "काली": "kaali", "काले": "kaale", "लाल": "laal", "नीला": "neela",
    "नीली": "neeli", "हरा": "hara", "हरी": "hari", "पीला": "peela", "पीली": "peeli",
    "सफ़ेद": "safed", "सफेद": "safed", "गुलाबी": "gulabi", "भूरा": "bhura", "सुनहरा": "sunehra",
    "हज़ार": "hazaar", "हजार": "hazaar", "सौ": "sau", "तक": "tak", "से": "se", "कम": "kam",
    "एक": "ek", "दो": "do", "तीन": "teen", "चार": "char", "पांच": "paanch", "पाँच": "paanch",
    "छह": "chhah", "सात": "saat", "आठ": "aath", "नौ": "nau", "दस": "das", "ढाई": "dhai",
    "साढ़े": "saadhe", "साढे": "saadhe", "डेढ़": "dedh", "डेढ": "dedh", "नहीं": "nahi",
    "मतलब": "matlab", "साइज़": "size", "साइज": "size", "रुपये": "rupees", "रुपए": "rupees",
    "के": "ke", "अंदर": "andar", "नीचे": "neeche",
}
_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

LETTER_SIZES = {"xs": "XS", "s": "S", "m": "M", "l": "L", "xl": "XL", "xxl": "XXL", "2xl": "XXL",
                "xxs": "XXS", "3xl": "XXXL", "xxxl": "XXXL"}
WORD_SIZES = [("extra extra large", "XXL"), ("double extra large", "XXL"), ("double xl", "XXL"),
              ("extra small", "XS"), ("extra large", "XL"), ("small", "S"), ("medium", "M"),
              ("large", "L")]
SIZE_CUES_BEFORE = {"size", "uk", "waist", "sz"}
SIZE_CUES_AFTER = {"uk", "waist", "number", "size"}

PRICE_CUES = [  # phrases right before a budget
    "not more than", "no more than", "less than", "lesser than", "up to", "upto", "under",
    "below", "within", "max", "maximum", "at most", "budget", "budget of", "around",
    "under rs", "rs", "rs.", "inr", "price", "only", "lagbhag", "takreeban", "kareeb", "karib",
]
PRICE_POSTFIX = {"rupees", "rupee", "rs", "rs.", "inr", "tak", "se", "ke", "ka", "budget", "only",
                 "rupaye", "rupaiye", "rupay", "rupye", "bucks"}

EN_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
            "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
            "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
            "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
            "seventy": 70, "eighty": 80, "ninety": 90, "a": 1}
HI_UNITS = {"ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5,
            "chhe": 6, "chhah": 6, "che": 6, "saat": 7, "aath": 8, "nau": 9, "das": 10,
            "gyarah": 11, "gyaarah": 11, "barah": 12, "baarah": 12, "terah": 13, "chaudah": 14,
            "pandrah": 15, "pandrah": 15, "solah": 16, "satrah": 17, "sattrah": 17, "atharah": 18,
            "athaarah": 18, "unnis": 19, "bees": 20, "pachees": 25, "pachchis": 25, "tees": 30,
            "chalees": 40, "chaalis": 40, "pachaas": 50, "ikkees": 21, "bais": 22, "baees": 22,
            "teis": 23, "tees": 30, "chaubis": 24, "chaubees": 24, "chhabbis": 26, "sattais": 27,
            "atthais": 28, "untees": 29, "unattis": 29, "paintees": 35, "paintalis": 45}
HI_FRACTION = {"saadhe": 0.5, "sadhe": 0.5, "dhai": 2.5, "dhaai": 2.5, "dedh": 1.5, "derh": 1.5,
               "paune": -0.25}
MULTIPLIERS = {"hundred": 100, "thousand": 1000, "k": 1000, "sau": 100, "hazaar": 1000,
               "hazar": 1000, "hajar": 1000, "hajaar": 1000, "grand": 1000, "hazzar": 1000,
               "hazaar.": 1000, "hajjar": 1000}
# English unit words that are also ordinary words: only numbers when a multiplier follows
AMBIGUOUS_UNITS = {"a", "do", "teen", "che", "ek", "das", "nau", "tees", "bees", "char"}

CORRECTION_CUES = ["no wait", "no no", "i mean", "i meant", "make that", "make it", "or rather",
                   "change that", "change it", "oops", "sorry", "actually", "wait", "rather",
                   "nahi", "nahin", "matlab", "rehne do", "galti se", "nahi yaar", "no"]
ADDITION_CUES = ["oh and", "and make sure", "one more thing", "also", "ek aur baat", "aur haan",
                 "aur", "and"]


def _phrase_table(groups):
    """{token tuple: value}, longest phrases first."""
    table = {}
    for value, phrases in groups.items():
        for p in phrases:
            table[tuple(p.split())] = value
    return dict(sorted(table.items(), key=lambda kv: -len(kv[0])))


CATEGORY_TABLE = _phrase_table(CATEGORY_PHRASES)
COLOUR_TABLE = _phrase_table(COLOUR_PHRASES)
WORD_SIZE_TABLE = {tuple(p.split()): v for p, v in WORD_SIZES}
PRICE_CUE_TABLE = sorted({tuple(p.split()) for p in PRICE_CUES}, key=len, reverse=True)
PRICE_CUE_STARTS = {c[0] for c in PRICE_CUE_TABLE if len(c) > 1} - {c[0] for c in PRICE_CUE_TABLE if len(c) == 1}
CORRECTION_TABLE = sorted({tuple(p.split()) for p in CORRECTION_CUES}, key=len, reverse=True)
MAX_PHRASE = 3


# ---------------------------------------------------------------- Hindi spelling normaliser

def hindi_key(w):
    """A loose spelling key for romanised Hindi: kaala/kala/kaalaa, neela/neeli/nile and
    hazaar/hazzar/hajaar all share a key. Doubled letters collapse, a few sound-alike letters
    merge, and the gender/plural ending (-a/-i/-e) is dropped."""
    w = w.lower()
    out = []
    for ch in w:
        if not out or out[-1] != ch:
            out.append(ch)
    w = "".join(out).replace("w", "v").replace("z", "j").replace("ph", "f").replace("q", "k")
    for a, b in (("chh", "ch"), ("dh", "d"), ("th", "t"), ("bh", "b"), ("kh", "k"), ("gh", "g"),
                 ("ai", "e"), ("ee", "i"), ("oo", "u")):
        w = w.replace(a, b)
    if len(w) > 3 and w[-1] == "h" and w[-2] in "aeiou":
        w = w[:-1]
    if len(w) > 3 and w[-1] in "aeiy":
        w = w[:-1]
    return w


def consonant_key(w):
    """Looser key: first letter plus consonants (sunehra/sunahare -> snr...)."""
    k = hindi_key(w)
    return k[0] + "".join(c for c in k[1:] if c not in "aeiouy")


# every word the rules understand directly
KNOWN = set()
for _tab in (CATEGORY_TABLE, COLOUR_TABLE, WORD_SIZE_TABLE):
    for _k in _tab:
        KNOWN |= set(_k)
for _seq in PRICE_CUE_TABLE + CORRECTION_TABLE:
    KNOWN |= set(_seq)
for _c in ADDITION_CUES:
    KNOWN |= set(_c.split())
KNOWN |= (set(LETTER_SIZES) | SIZE_CUES_BEFORE | SIZE_CUES_AFTER | PRICE_POSTFIX | set(EN_UNITS)
          | set(HI_UNITS) | set(HI_FRACTION) | set(MULTIPLIERS) | CATEGORY_PREFIXES
          | COLOUR_PREFIXES | {"kam", "andar", "neeche", "niche", "than", "more", "of"})

# romanised Hindi words the normaliser may map to (colours and numbers only)
_HINDI_WORDS = [w for v, ps in COLOUR_PHRASES.items() for p in ps for w in p.split()
                if w not in {"navy", "blue", "olive", "green", "grey", "gray", "charcoal", "golden",
                             "gold", "silver", "black", "white", "off", "red", "yellow", "pink",
                             "brown", "maroon", "burgundy", "wine", "beige", "cream", "khaki",
                             "tan", "dark", "maroonish"}]
_HINDI_WORDS += [w for w in list(HI_UNITS) + list(HI_FRACTION) + ["sau", "hazaar"]]
# English words whose key collides with a Hindi word: never remap them
_KEY_BLOCK = {"pile", "piles", "hare", "kale", "teens", "dose", "bees", "chair", "sat", "sate",
              "nile", "tees", "das", "char", "che", "do", "ek", "nau", "lie", "lit", "hair", "hari",
              "pill", "kill", "hall", "tin", "harry", "bias", "bays", "base", "nail", "neal", "kelly",
              "sale", "salt", "pali", "solo", "sol", "pick"}
HINDI_KEY, HINDI_CKEY = {}, {}
for _w in _HINDI_WORDS:
    HINDI_KEY.setdefault(hindi_key(_w), _w)
    _ck = consonant_key(_w)
    if len(_ck) >= 3:
        _meaning = COLOUR_TABLE.get((_w,)) or HI_UNITS.get(_w) or HI_FRACTION.get(_w) or _w
        HINDI_CKEY.setdefault(_ck, {})[_meaning] = _w
# a loose key is used only when it points to one meaning
# (short keys collide with English words such as store/chair/sites, so only safe ones are kept)
HINDI_CKEY = {k: next(iter(v.values())) for k, v in HINDI_CKEY.items()
              if len(v) == 1 and (len(k) >= 4 or k in {"sfd", "srk", "hjr", "drh"})}
KNOWN |= set(_HINDI_WORDS)


def normalise_word(low):
    """Map a romanised-Hindi spelling variant onto the spelling the rules know."""
    if low in KNOWN or low in _KEY_BLOCK or not low.isalpha() or len(low) < 3:
        return low
    hit = HINDI_KEY.get(hindi_key(low))
    if hit is None and len(low) >= 5:
        hit = HINDI_CKEY.get(consonant_key(low))
    return hit or low


# ---------------------------------------------------------------- tokens

class Tok:
    __slots__ = ("raw", "low", "end_punct")

    def __init__(self, raw):
        self.raw = raw
        core = raw.strip()
        self.end_punct = core[-1:] in {",", ".", "!", "?", ";", ":"} if core else False
        core = core.strip(",.!?;:\"'()।")
        if core and not core.isascii():
            core = DEVANAGARI.get(core, core.translate(_DEV_DIGITS))
        low = core.lower()
        self.low = normalise_word(low)


def _clean(low):
    """Normalise a lower-cased token for lookups ('rs.1500' -> keeps, '₹1,500' -> '1500')."""
    return low.replace("₹", "").replace(",", "")


def parse_digits(low):
    """'1,500' -> 1500, '0.8k' -> 800, '₹2k' -> 2000, 'rs1500' -> 1500; else None."""
    s = _clean(low)
    s = re.sub(r"^(rs\.?|inr)", "", s)
    s = re.sub(r"(rs|rupees|/-|-)$", "", s)
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(k)?", s)
    if not m:
        return None
    v = float(m.group(1)) * (1000 if m.group(2) else 1)
    return int(round(v))


def num_key(w):
    """Very loose key for Hindi number words (teen/tin, bees/bis, das/dus, terah/terh,
    pachees/pachis). Only used right before hazaar/sau/thousand/number, where no English word
    competes (found with Google's Dakshina romanisations, tests/dakshina_test.py)."""
    w = w.lower().replace("ee", "i").replace("oo", "u").replace("w", "v").replace("z", "j")
    w = w.replace("e", "i").replace("u", "a").replace("h", "")
    out = []
    for ch in w:
        if not out or out[-1] != ch:
            out.append(ch)
    w = "".join(out)
    if len(w) > 3 and w[-1] in "ai":
        w = w[:-1]
    return w


_NK = {}
for _w, _v in HI_UNITS.items():
    _NK.setdefault(num_key(_w), set()).add(_v)
HI_NUM_LOOSE = {k: next(iter(v)) for k, v in _NK.items() if len(v) == 1 and len(k) >= 2}


def number_at(toks, i):
    """Read a number starting at toks[i]. Returns (value, next_index, open_ended) or None.

    open_ended is True when the number reaches the last token and the next word could still
    extend it ("four" -> "four thousand").
    """
    n = len(toks)
    low = toks[i].low
    d = parse_digits(low)
    if d is not None:
        j = i + 1
        # "2 thousand", "15 sau", "4.5 k"
        if j < n and _clean(toks[j].low) in MULTIPLIERS and not toks[i].end_punct:
            return d * MULTIPLIERS[_clean(toks[j].low)], j + 1, j + 1 >= n
        open_ended = j >= n and not toks[i].end_punct and not low.endswith("k")
        return d, j, open_ended

    # word numbers (English and Hindi), e.g. "forty five hundred", "saadhe teen hazaar"
    total, current, frac, j, used = 0, 0, 0.0, i, False
    saw_mult = False
    while j < n:
        w = _clean(toks[j].low)
        if (w not in EN_UNITS and w not in HI_UNITS and w.isalpha() and j + 1 < n
                and _clean(toks[j + 1].low) in set(MULTIPLIERS) | {"number"} and num_key(w) in HI_NUM_LOOSE):
            w = next(k for k, v in HI_UNITS.items() if v == HI_NUM_LOOSE[num_key(w)])
        if w in HI_FRACTION and not used:
            frac = HI_FRACTION[w]
            used = True
        elif w in EN_UNITS or w in HI_UNITS:
            v = EN_UNITS.get(w, HI_UNITS.get(w))
            if current % 10 == 0 and current >= 20 and v < 10:
                current += v                     # "forty five"
            elif current and not saw_mult:
                break
            else:
                current += v
            used = True
        elif w in MULTIPLIERS and used:
            m = MULTIPLIERS[w]
            if frac in (0.5, -0.25) and current:
                current += frac
            elif frac and not current:
                current = frac
            frac = 0.0
            if m == 100:
                current = (current or 1) * 100
            else:
                total += (current or 1) * m
                current = 0
            saw_mult = True
        else:
            break
        if toks[j].end_punct:
            j += 1
            break
        j += 1
    if not used:
        return None
    first = _clean(toks[i].low)
    nxt = _clean(toks[j].low) if j < n else ""
    if first in AMBIGUOUS_UNITS and not saw_mult and nxt != "number" and first != "das":
        return None
    if frac and not saw_mult:
        return None
    value = total + current
    if value <= 0:
        return None
    open_ended = j >= n and not toks[j - 1].end_punct
    return int(round(value)), j, open_ended


# ---------------------------------------------------------------- the parser

def _match(toks, i, table, max_len=MAX_PHRASE):
    for L in range(min(max_len, len(toks) - i), 0, -1):
        key = tuple(_clean(t.low) for t in toks[i:i + L])
        if key in table:
            # a phrase may not run across a sentence break except at its end
            if any(t.end_punct for t in toks[i:i + L - 1]):
                continue
            return table[key], L
    return None


def _match_seq(toks, i, seqs):
    for seq in seqs:
        L = len(seq)
        if tuple(_clean(t.low) for t in toks[i:i + L]) == seq:
            return L
    return 0


class Vocab:
    """Catalogue-derived vocabulary: brands and the sizes each category is sold in."""

    def __init__(self, catalogue):
        self.brands = {}
        for p in catalogue:
            self.brands[tuple(p["brand"].lower().split())] = p["brand"]
        self.brands = dict(sorted(self.brands.items(), key=lambda kv: -len(kv[0])))
        self.cat_sizes = {}
        for p in catalogue:
            self.cat_sizes.setdefault(p["category"], set())
            if p["size"]:
                self.cat_sizes[p["category"]].add(p["size"])
        self.all_sizes = set().union(*self.cat_sizes.values())
        self.categories = set(self.cat_sizes)
        self.colours = {p["colour"] for p in catalogue}
        # fuzzy brand lookup for small typos ("Pacevoo", "Urbanix")
        self.brand_words = {b[0]: v for b, v in self.brands.items() if len(b) == 1}


def _edit1(a, b):
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    if len(a) > len(b):
        a, b = b, a
    return any(b[:k] + b[k + 1:] == a for k in range(len(b)))


def parse(words, vocab):
    """Parse the words heard so far.

    Returns a dict:
      filters   {category, colour, size, brand, max_price}  (None = not heard)
      pos       {field: index of the token that set it}
      open      set of fields whose last mention may still continue with the next word
      pending   True if the last token is a prefix that may still turn into a filter
      last_correction  index of the last correction cue, or -1
      mentions  [(index, field, value)] in order
    """
    toks = [Tok(w) for w in words]
    n = len(toks)
    mentions = []
    open_fields = set()
    pending = False
    last_corr = -1
    i = 0
    while i < n:
        low = _clean(toks[i].low)
        if not low:
            i += 1
            continue

        L = _match_seq(toks, i, CORRECTION_TABLE)
        if L and not (low == "no" and i + 1 < n and _clean(toks[i + 1].low) in ("more",)):
            # "no" alone is a correction only when punctuated ("no, ..."); "no more than" is a budget
            if low != "no" or toks[i].end_punct or L > 1:
                last_corr = i + L - 1
                i += L
                continue

        # brand (exact, then one-typo for long single words)
        m = _match(toks, i, vocab.brands, 2)
        if m:
            mentions.append((i, "brand", m[0]))
            if i + m[1] >= n and m[1] == 1 and any(len(b) > 1 and b[0] == low for b in vocab.brands):
                open_fields.add("brand")
            i += m[1]
            continue
        if len(low) >= 6 and low.isalpha():
            fuzzy = [v for b, v in vocab.brand_words.items() if _edit1(low, b)]
            if len(fuzzy) == 1:
                mentions.append((i, "brand", fuzzy[0]))
                i += 1
                continue
        if (low,) in [b[:1] for b in vocab.brands if len(b) > 1] and i + 1 >= n:
            pending = True  # "Kesar" may become "Kesar Loom"

        # budget: cue + number, or number + postfix
        L = _match_seq(toks, i, PRICE_CUE_TABLE)
        if L and i + L < n:
            j = i + L
            if _clean(toks[j].low) in ("rs", "rs.", "inr", "of"):
                j += 1
            if j < n:
                num = number_at(toks, j)
                if num and (num[0] >= 100 or _clean(toks[j].low).endswith("k")):
                    mentions.append((j, "max_price", num[0]))
                    if num[2]:
                        open_fields.add("max_price")
                    i = num[1]
                    continue
        if L and i + L >= n:
            pending = True  # "under" ... a number is coming
        if i + 1 >= n and low in PRICE_CUE_STARTS:
            pending = True  # "up" (to), "less" (than), "not" (more than): a budget is starting

        # size words ("extra large", "double XL", "small")
        m = _match(toks, i, WORD_SIZE_TABLE)
        if m:
            mentions.append((i, "size", m[0]))
            i += m[1]
            continue
        if low in ("extra", "double") and i + 1 >= n:
            pending = True
            i += 1
            continue

        # letter sizes: XS/XL/XXL anywhere; S/M/L only when written in capitals or next to "size"
        if low in LETTER_SIZES:
            raw = toks[i].raw.strip(",.!?;:\"'()")
            near_size = (i > 0 and _clean(toks[i - 1].low) == "size") or \
                        (i + 1 < n and _clean(toks[i + 1].low) == "size")
            if len(low) > 1 or raw.isupper() or near_size:
                if not (low == "s" and raw == "s" and not near_size):
                    mentions.append((i, "size", LETTER_SIZES[low]))
                    i += 1
                    continue

        # numbers: size or budget depending on context
        num = number_at(toks, i)
        if num:
            value, j, open_ended = num
            prev = _clean(toks[i - 1].low) if i > 0 else ""
            nxt = _clean(toks[j].low) if j < n else ""
            nxt2 = " ".join(_clean(t.low) for t in toks[j:j + 2])
            size_ctx = prev in SIZE_CUES_BEFORE or nxt in SIZE_CUES_AFTER
            # right after a correction cue a bare number replaces the field just corrected:
            # "size eight actually six", "under 800, sorry, 900"
            if last_corr == i - 1 and mentions and not size_ctx:
                if mentions[-1][1] == "size":
                    size_ctx = True
                elif mentions[-1][1] == "max_price" and value >= 100:
                    mentions.append((i, "max_price", value))
                    if open_ended:
                        open_fields.add("max_price")
                    i = j
                    continue
            price_ctx = nxt in PRICE_POSTFIX or nxt2 in ("se kam", "ke andar", "ke neeche",
                                                         "tak hai")
            if size_ctx and str(value) in vocab.all_sizes and j - i == 1 or \
                    size_ctx and str(value) in vocab.all_sizes and value <= 40:
                mentions.append((i, "size", str(value)))
                i = j
                continue
            if price_ctx or value >= 200:
                mentions.append((i, "max_price", value))
                if open_ended:
                    open_fields.add("max_price")
                i = j
                continue
            if str(value) in vocab.all_sizes and _clean(toks[i].low).isdigit():
                mentions.append((i, "size", str(value)))   # bare "kurta 2XL" style numbers
                if open_ended:
                    open_fields.add("size")
                i = j
                continue
            if open_ended:
                pending = True
            i = j
            continue
        if low in SIZE_CUES_BEFORE and i + 1 >= n:
            pending = True

        # category
        m = _match(toks, i, CATEGORY_TABLE)
        if m:
            value, L = m
            # "running" alone at the end may still become "running shoes"/"running sneakers"
            if L == 1 and low in ("running", "jogging"):
                if i + 1 >= n:
                    pending = True
                    i += 1
                    continue
            mentions.append((i + L - 1, "category", value))
            i += L
            continue
        if low in CATEGORY_PREFIXES and i + 1 >= n:
            pending = True

        # colour
        m = _match(toks, i, COLOUR_TABLE)
        if m:
            mentions.append((i + m[1] - 1, "colour", m[0]))
            if i + m[1] >= n and low in COLOUR_PREFIXES and m[1] == 1:
                open_fields.add("colour")   # "navy" may become "navy blue": same value anyway
            i += m[1]
            continue
        i += 1

    filters = {"category": None, "colour": None, "size": None, "brand": None, "max_price": None}
    pos = {}
    for idx, field, value in mentions:
        filters[field] = value
        pos[field] = idx

    # sizes must exist for the category; sizeless categories ignore sizes
    cat = filters["category"]
    if cat and filters["size"] is not None and filters["size"] not in vocab.cat_sizes.get(cat, ()):
        filters["size"] = None
    open_fields.discard("colour")
    return {"filters": filters, "pos": pos, "open": open_fields, "pending": pending,
            "last_correction": last_corr, "mentions": mentions, "n": n}
