# Architecture note: "Halfway to the Shelf", an anticipatory shopping agent (v2)

```
 word ─► RULE PARSER (parser.py): filters + "open"/"pending" phrase state, last mention wins
            │ any word the rules don't know (and isn't filler)?
            ▼
         SPAN TAGGER (MiniLM-L6, int8 ONNX, lazy): one pass over the whole request so far,
         a label + confidence for every unknown word   "hoody"→hoodies  "scrap"→no wait
            │ confidence < 0.9 ?──► TRANSLATOR (Flan-T5-small, int8 ONNX): word → rules' word
            ▼        (every output must be a word the rules know)
         RETRIEVE ONCE (1 search, k=50) ─► local narrowing ─► COMMIT GATE (gate.py) ─► commit?
              1 product left · learned correction risk < 0.005 · translated words only if tagger ≥ 0.995
 end ─► END LADDER: rules settle it? ─► Flan-T5 re-reads the whole request ─► tagger's reading as
        second opinion ─► CHOOSER (MiniLM + Flan-T5 scores) ─► drop least-trusted filter ─► best match
```

## 1. Rules first (`parser.py`)
The whole prefix is re-parsed on every word, in under 1 ms. The parser handles:
- **Synonyms and colours:** floaters → sandals, navy blue → navy, kaala → black, mehroon → maroon.
- **Sizes:** double XL, 32 waist, UK 9, das number.
- **Budgets:** in digits, English or Hindi ("forty five hundred", "saadhe teen hazaar", "2000 ke
  andar").
- **Corrections:** last mention wins ("size eight actually six").
- **Devanagari script.**
- **Romanised-Hindi spellings:** a spelling key matches kaala, kala and kaalaa. Before
  hazaar/sau/number, a looser sound-alike key also catches "tin hazaar" and "dus number".

A phrase that may still continue ("under four…") is *open*, and is not acted on.

## 2. Span tagger + translator hybrid (`models.py`, `agent._tag_all`)
Only words the rules don't know and that aren't filler reach a model.

**The tagger** is a fine-tuned **MiniLM-L6** token classifier (23 MB int8). It reads the
**whole request so far** in one pass, about 3 ms, and labels every word: rules-known, filler, or
one of 180 canonical words the rules understand. Context decides, and a later word can change
an earlier word's reading.

**Its confidence is calibrated.** On held-out wording it is right 98% of the time when at least
95% sure, and about half the time below 90%. So:
- **Below 0.9:** the word goes to the fine-tuned **Flan-T5-small** translator, whose pre-training
  knows more synonyms.
- **At 0.995 or above:** the tagged word may support an early commit. A Flan-T5 translation never
  can.

Every model output is accepted only if each token is in the rules' vocabulary, so no model can
invent a colour or a brand.

## 3. Retrieve once, refine locally (`agent.py`)
Once two filters are stable, one search fetches the whole candidate page (k = 50; a short page
holds every match). Later words narrow it at no search cost. Average: 1.05 searches per request
on dev.

## 4. Commit gate (`gate.py`)
A wrong commit costs −1.0, and an early right one earns at most +0.6 × the share of the request
still to come. With one candidate left, only a correction can change the answer, so the gate
predicts corrections.

It is a logistic regression on 22 readable features (words since the last filter, punctuation,
which field came last, whether a correction already happened, …). It was trained on 6,000
generated requests whose corrections imitate dev's style, and its threshold was set by
replaying the real scoring rule. Hard rules stay on top:
- never on a correction opener ("I mean", "matlab") or right after a correction
- never while a budget cue waits for its number ("up to…")
- **new in v2:** while a *number* is still being said ("one thousand…"), commit only if the
  shopper has not just paused. The candidate list already ignores the unfinished price, so more
  of the number cannot change a single remaining product; only a correction can, and corrections
  follow pauses. This took dev from 45.6 to 46.0 with no new wrong commits across about 7,000
  test requests.

## 5. End ladder (`finish`, not timed)
1. **Rules first.** If the rules alone leave exactly one product, that is the answer; no model
   can overrule it.
2. Flan-T5 re-reads every unknown word with the whole request as context.
3. If that does not settle it, the tagger's reading is a second opinion.
4. Several products left → the **chooser** picks among real products only: a fine-tuned
   **MiniLM-L6 cross-encoder** and Flan-T5's yes/no score, z-normalised and averaged.
5. No product left → drop the least-trusted filter (translated ones first) and search again.

## Training (offline, `training/`, all on a GTX 1650)
Data is generated from the catalogue, so every answer is known by construction.
- **Tagger:** 42k whole requests, one label per word, with typos, filler and prefixes cut
  mid-request (as the agent sees them while streaming). 4 epochs.
- **Translator:** 73k word examples. **Chooser:** 84k pairs with near-miss negatives.
- **Gate:** 6,000 requests.

Train and test use **different word lists, sentence frames and seeds**. dev.jsonl is never
trained on.

## Results, cost and checks
| Test set | Rules only | v1 | **v2** | v2 wrong commits |
|---|---|---|---|---|
| dev.jsonl (organisers, 300) | 45.4 | 45.6 | **46.0** | 0 |
| hard set (700, held-out wording) | 7.3 | 31.0 | **31.5** | 0 |
| hand-written (80, independent) | 39.8 | 40.6 | **41.6** | 0 |
| real Hindi spellings (Dakshina, 70) | 88.6% read correctly before the fix | | **98.6%** | |
| real colour names (Amazon ESCI, 147) | 80.3% read correctly | | **97.3%** | |

- **Cost:** CPU only, needing just `onnxruntime`, `tokenizers` and `numpy`. 0.4 ms per word on
  dev (no model loads there); 6.6 ms per word on hard requests. No API calls, no GPU.
- **Robustness:** the same answers on every run; strange input (emoji, empty words, 50-word
  requests, Devanagari sentences) never raises; without the models, rules alone still score 46.0.
- **Tried and dropped, on evidence:** a Flan-T5-encoder tagger (less accurate, overconfident);
  a looser commit threshold (every value above 0.005 made wrong commits on dev).
