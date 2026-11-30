"""Surface-form variants the rules do NOT know, with the word the rules DO know.

Every entry maps a messy word (slang, typo, new synonym, Hinglish spelling) onto the canonical
word(s) the rule parser understands. Each list is split in two:
  train  used to build the translator's training data
  test   used ONLY in the hard test set, so the test measures wording the model never saw
"""

# canonical -> (train variants, test variants). A variant may be several words; the label is
# attached to its LAST word (the earlier words are labelled "none").
COLOUR = {
    "red":    (["vermilion", "tomato-red", "brick-red", "garnet", "carmine", "strawberry", "fire-engine", "candy-red", "redish", "reddish", "crimson", "scarlet", "cherry", "redd", "rd", "blood-red", "lal-rang"],
               ["ruby", "reddy", "rouge", "laalrang"]),
    "maroon": (["claret", "mulberry", "bordeaux", "raisin", "maroonish-red", "dark-red", "maroonn", "wine-coloured", "wine-colored", "marun", "maroone", "oxblood", "maroony"],
               ["merlot", "burgandy", "mahroon"]),
    "blue":   (["cerulean", "royal", "electric-blue", "denim-blue", "ocean-blue", "sky", "cornflower", "baby-blue", "powder-blue", "bluish", "azure", "cobalt", "bleu", "blu", "blueish", "neeliya"],
               ["sapphire", "bluey", "bloo", "aasmaani"]),
    "navy":   (["admiral", "marine", "deep-blue", "nautical", "navyy", "navey", "midnight-blue", "navyblue", "navvy", "nevy", "ink-blue"],
               ["dark-navy", "navi", "neavy"]),
    "black":  (["obsidian", "coal", "raven", "sable", "inky", "charcoal-black", "kohl", "shyam", "blackish", "jet-black", "ebony", "onyx", "blak", "blck", "pitch-black"],
               ["noir", "blackk", "jetblack", "kaalu"]),
    "white":  (["chalk", "alabaster", "porcelain", "optic-white", "cotton-white", "milk", "shubhra", "safedi", "whitish", "snow-white", "offwhite", "milky", "wite", "whyte", "ivory"],
               ["pearl", "whte", "snowy", "dhavala"]),
    "grey":   (["graphite", "pewter", "stone", "heather", "cement", "smoke", "grayy", "steel-grey", "greyish", "grayish", "ash", "slate", "gry", "graey", "smoky"],
               ["gunmetal", "greyy", "dhusar", "sleti"]),
    "green":  (["kelly", "sage", "pista", "pistachio", "neon-green", "bottle-green", "parrot", "hariyali", "greenish", "emerald", "mint", "lime", "grn", "gren", "forest-green"],
               ["jade", "greeen", "dhani", "sabz"]),
    "olive":  (["moss", "camo", "fatigue", "olive-drab", "military", "army-green", "military-green", "olivegreen", "oliv", "olivey"],
               ["armygreen", "olve", "jaitooni"]),
    "yellow": (["sunflower", "butter", "amber", "banana", "peelapan", "yellowish", "mustard", "lemon", "yelow", "yello", "yellw"],
               ["canary", "yeller", "haldi"]),
    "pink":   (["salmon", "bubblegum", "flamingo", "hot-pink", "pastel-pink", "pinkk", "pinkish", "rose", "blush", "fuchsia", "pinky", "pnk", "baby-pink"],
               ["magenta", "pinck", "rani"]),
    "brown":  (["cocoa", "hazel", "umber", "espresso", "rust", "cinnamon", "brownn", "brownish", "chocolate", "coffee", "mocha", "brwn", "browny"],
               ["walnut", "chocolaty", "kathai"]),
    "beige":  (["fawn", "linen", "almond", "biscuit", "skin-colour", "beigey", "nude", "sand", "biege", "beig", "off-white-ish", "cream-coloured"],
               ["oatmeal", "baige", "ecru"]),
    "tan":    (["toffee", "honey", "butterscotch", "light-brown", "camel", "tann", "tanned", "caramel"],
               ["cognac", "tawny"]),
    "gold":   (["metallic-gold", "suneri", "golden-yellow", "gilt", "gold-toned", "goldish", "gld", "goldy"],
               ["brass", "gilded", "sona"]),
    "silver": (["platinum", "titanium", "nickel", "rupehri", "silvar", "silvery", "metallic-silver", "silvr", "chrome"],
               ["steel", "silverish", "chaandee"]),
}

CATEGORY = {
    "running shoes": (["track-shoes", "jogging-trainers", "running-kicks", "runningshoe", "runing", "runningshoes", "running-shoes", "jogers", "runnin", "marathon-shoes",
                       "trainer-shoes", "sportshoes"],
                      ["joggingshoes", "racers", "runnig"]),
    "sneakers":      (["high-tops", "low-tops", "skate-shoes", "sneakerz", "kicks", "sneaks", "sneekers", "snickers", "sneker", "plimsolls",
                       "casualshoes"],
                      ["sneakrs", "trainers-casual", "snkrs"]),
    "sandals":       (["crocs", "sandalz", "open-toes", "sandles", "sandels", "slipons", "slip-ons", "flipflop", "chappli"],
                      ["sandaal", "sliders", "chappalein"]),
    "hoodies":       (["zip-up", "hoodys", "hoodiez", "hoodi", "hoody-jacket", "pullover", "hudi", "hoodiee", "sweatshrt"],
                      ["hoddie", "hooded-top", "hoodey"]),
    "t-shirts":      (["crewneck", "graphic-tee", "tshirtz", "teeshirts", "tshrt", "teeshirt", "tee-shirt", "tshert", "t-shrt", "teez"],
                      ["tshirtt", "tees-shirt", "tishirt"]),
    "shirts":        (["oxford", "formals", "flannel", "shirtz", "shrt", "shirtt", "button-down", "buttondown", "sherts"],
                      ["shurt", "button-up", "kameez"]),
    "track pants":   (["lounge-pants", "sweats", "track-bottoms", "trackpant", "trackies", "tracksuit", "trackpnts", "trak-pants", "sweatpant",
                       "joggrs"],
                      ["trackpantz", "trackers", "pajama-pants"]),
    "jeans":         (["skinny-jeans", "denim-jeans", "jeanz", "jeens", "jean", "denimz", "jeanz", "denim-pants"],
                      ["jins", "jeanss", "denimm"]),
    "jackets":       (["overcoat", "gilet", "jacketz", "jackett", "jaket", "blazer", "windcheater", "bomber", "parka", "puffer", "jackt"],
                      ["jakit", "coat", "anorak"]),
    "dresses":       (["bodycon", "shift-dress", "skater-dress", "dresz", "dres", "maxi", "sundress", "one-piece", "dresss"],
                      ["drss", "midi", "onepiece"]),
    "kurtas":        (["kurta-pajama", "ethnic-top", "kurtis-set", "kurtaa", "kurtha", "tunic", "kurtiz", "kurthi"],
                      ["kurtaz", "kurtii", "kurtha-set"]),
    "backpacks":     (["bookbag", "haversack", "backpackz", "knapsack", "daypack", "bagpak", "backpak", "baggage-bag", "schoolbag"],
                      ["bakpack", "rucsack", "bastaa"]),
    "caps":          (["trucker", "visor", "capz", "beanie", "snapback", "kap", "capp", "topi"],
                      ["ballcap", "cappie", "topee"]),
    "headphones":    (["buds", "over-ears", "headphonez", "headfones", "earpods", "earbud", "headfone", "earfones"],
                      ["headphns", "airpods", "neckband"]),
    "watches":       (["analog", "digital-watch", "watchez", "timepiece", "smartwatch", "wristwach", "watchh", "ghadi"],
                      ["wach", "chronograph", "ghari"]),
    "wallets":       (["money-clip", "pocketbook", "coin-purse", "billfold", "cardholder", "walet", "wallett", "batua"],
                      ["wollet", "card-case", "batuaa"]),
}

SIZE = {  # canonical label -> variants
    "small":       (["smal", "smll", "smol", "s-size"], ["smalll", "sml"]),
    "medium":      (["medum", "meduim", "midium", "mediumm", "med", "m-size"],
                    ["medim", "mediam", "mid-size"]),
    "large":       (["larg", "lrg", "larje", "largee", "l-size"], ["lareg", "lage"]),
    "extra large": (["x-large", "xlarge", "xtra-large", "extralarge"], ["x-lrg", "xtralarge"]),
    "extra small": (["x-small", "xsmall", "xtra-small", "extrasmall"], ["x-sml", "xtrasmall"]),
    "double xl":   (["2x", "2x-large", "xx-large", "doublexl"], ["xxlarge", "2-xl"]),
}
# words that become part of an existing phrase ("xtra large" -> "extra large")
PREFIX = {
    "extra": (["xtra", "ekstra", "extr"], ["xtraa", "exta"]),
    "double": (["doubel", "dubble", "dbl"], ["dobule", "duble"]),
}

NUMBER_WORDS = {  # number-word typos -> the word the parser knows
    "thousand": (["thousnd", "thousad", "thosand", "thousend", "thousands", "thaousand"],
                 ["thousnad", "tousand", "thouusand"]),
    "hundred":  (["hundrd", "hunderd", "hundered", "hundreds", "hundread"],
                 ["hunred", "hundret", "hndred"]),
    "hazaar":   (["hazaaar", "hazaaron", "hzaar", "hazr"], ["hajaaar", "hazarr", "hjar"]),
    "sau":      (["sao", "saaw"], ["saau"]),
    "forty":    (["fourty", "forti"], ["fortyy"]),
    "ninety":   (["ninty", "ninetee"], ["ninetty"]),
    "eight":    (["eigth", "eiht", "aight"], ["eihgt"]),
    "seven":    (["sevn", "seben"], ["sevven"]),
    "five":     (["fiv", "fife"], ["fivee"]),
    "nine":     (["nien", "nyn"], ["ninee"]),
    "two":      (["tw", "twoo"], ["tuu"]),
    "three":    (["thre", "thrii"], ["threee"]),
    "fifteen":  (["fiftteen", "fifteeen"], ["fiveteen"]),
    "twelve":   (["twelv", "twelf"], ["twleve"]),
}

PRICE_CUE = {  # -> cue the parser knows
    "under":   (["undr", "unde", "beneath", "uner", "lower-than"], ["undder", "bneath"]),
    "below":   (["bellow", "belw", "belo"], ["beloww", "bilow"]),
    "within":  (["withn", "wthin"], ["withinn", "witin"]),
    "budget":  (["budjet", "bujet", "budgt", "budgeet"], ["bajat", "budgget"]),
    "up to":   (["uptill", "uptil", "till", "untill"], ["uptoo", "tilll"]),
    "max":     (["maxx", "maxi-mum", "mximum"], ["maxm", "maximun"]),
    "rupees":  (["rupess", "rupes", "ruppees", "rupaiya", "rupya"], ["rupiyaa", "rupeez", "rps"]),
    "tak":     (["takk", "takkk"], ["tk"]),
}

CORRECTION = {  # -> a correction cue the parser knows
    "sorry":    (["sry", "sorri", "soory", "srry", "whoops", "oopsie", "galti", "maafi"],
                 ["sowwy", "sorryy", "maaf"]),
    "actually": (["actualy", "acually", "actully", "akshually"], ["actuallyy", "acshually"]),
    "no wait":  (["scratch", "scrap", "cancel", "nope", "nah", "chhodo", "chodo", "naah"],
                 ["forget", "strike", "rehnedo"]),
    "i mean":   (["correction", "rather-make-it", "imean", "matlb"], ["meaning", "mtlb"]),
}

# words the translator must leave alone (label "none"): names, occasions, chit-chat, Hinglish filler
NONE_TRAIN = """rahul priya amit neha arjun sneha vikram anjali rohan kavya karan pooja aditya
ishita birthday anniversary diwali holi eid christmas party trip vacation trek college school
office interview date festival function sangeet mehendi comfy comfortable stylish trendy cool nice
lightweight breathable waterproof durable soft premium classic simple basic sporty elegant
fancy quality original genuine latest new fresh urgent urgently asap tomorrow today tonight
weekend monday friday delivery deliver ship shipping fast quick cash cod discount offer sale deal
yaar bhai bhaiya didi zara thoda accha achha theek wala waala wali waali dikhao dikhana dikha
chahiye chaiye chahie mujhe mereko humko hume apne liye kuch koi aisa sahi badhiya mast ekdum
jaldi aaj kal shaadi milega milegi milenge kya hai hain haan na batao bata bolo dekho dedo
please pls plz thx thanks kindly bro dude buddy sir maam madam ok okay hmm umm uh err like
really very super nicely good great awesome perfect lovely something anything stuff thing item
one pair piece set gift present son daughter wife husband mom mum mother father dad papa mummy
sister brother cousin friend boss colleague kid kids baby""".split()
NONE_TEST = """ananya siddharth meera tanvi farewell reunion picnic convocation navratri pongal
onam roka casual-wear snug chic swanky sturdy rugged everyday regular dope lit fab asli
pakka turant parso ghar dost behen bhabhi chacha mausi bhanja yaaro boss-lady humesha zaroor
ekdam bilkul shukriya dhanyavaad abhi""".split()
