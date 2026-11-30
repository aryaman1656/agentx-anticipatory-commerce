# Abstract: "Halfway to the Shelf", an anticipatory shopping agent

**Challenge 1: Anticipatory Commerce · AgentX, Techfest IIT Bombay 2026–27**

**Problem.** Shopping assistants wait for the shopper to finish, then search. A good salesperson
is already walking to the shelf halfway through "black running shoes, size nine, under two
thousand…". Showing the right product early cuts time-to-result in voice and chat commerce. A
wrong guess, though, costs more than an early right one earns. Indian shoppers also mix
languages: Flipkart reports about 21% of its search queries are Hinglish. Our agent is built
around both facts. It is **early when it is sure, silent when it is not, and fluent in
Hinglish**.

**Approach: rules first, small models only where the rules are stuck.**
(1) An **incremental parser** reads each word into five filters. It handles synonyms, spoken
numbers ("forty five hundred", "saadhe teen hazaar"), sizes in any form, Devanagari,
romanised-Hindi spelling variants and corrections. It knows which phrases are unfinished
("under four…"), so it never acts on half a phrase.
(2) A fine-tuned **MiniLM span tagger** reads the whole request so far and labels every word the
rules don't know, with a *calibrated* confidence: 98% right when at least 95% sure. Unsure words
go to a fine-tuned **Flan-T5-small**, whose pre-training knows more synonyms. Model output must
be a word the rules know, so no model can invent a product attribute.
(3) **Retrieve once:** one search fetches the candidate page, and later words narrow it at no
search cost.
(4) A **learned commit gate** predicts the only thing that can still change a single remaining
candidate, a correction. It commits only below 0.5% estimated risk, and on a translated word only
when the tagger is at least 99.5% sure.
(5) At the end, Flan-T5 re-reads the whole request, and a **MiniLM cross-encoder** chooses among
real products.

**Results** (organisers' scorer).

| Set | Baseline / v1 | **Ours** |
|---|---|---|
| Organisers' dev set (300) | 20.0 baseline | **46.0**, 100% accurate, **0 wrong commits**, 1.05 searches |
| Hard set (700, wording held out from training) | 7.3 rules only | **31.5**, 0 wrong commits |
| Hand-written set (80, independent of our generator) | 39.8 rules only | **41.6**, 0 wrong commits |
| Real Hindi spellings (Google Dakshina, 70) | 88.6% read | **98.6%** read |
| Real colour names (Amazon listings, 147) | 80.3% rules only | **97.3%** read |

On the hard set the models lift accuracy from 20% to 78%.

**Innovation.**
(i) Commit timing is treated as **correction-risk estimation** learned from data, not a
hand-set confidence.
(ii) A **calibrated hybrid**: a fast tagger handles what it is sure of, and a larger model
handles the rest.
(iii) **Lazy loading**: on the organisers' set no model even loads; the models wake only on the
first unknown word.
(iv) Testing on **independent data**, not only our own generator.

**Cost and scale.** CPU only, int8 ONNX (170 MB in total), no API calls: 0.4 ms per word on
ordinary requests, 6.6 ms on hard ones. It gives identical answers every run and runs on rules
alone if the models are missing.
