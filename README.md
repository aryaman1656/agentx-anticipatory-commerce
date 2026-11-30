# AgentX Challenge 1: Anticipatory Commerce agent (v2)

Techfest IIT Bombay 2026–27 · AgentX: The Agentic Commerce Challenge · Problem Statement 1

A shopping agent that reads a request **one word at a time**, works out the shopper's filters
(category, colour, size, brand, budget), runs **one** search, and commits to the product as soon
as it is safe, **without committing to a wrong one**.

**Rules first, small models only where the rules are stuck:**
* a rule-based incremental parser reads the words it knows: English and Hindi numbers, Hinglish
  spellings, Devanagari, corrections, and phrases that are not finished yet
* a fine-tuned **MiniLM span tagger** reads the whole request so far and labels every word the
  rules don't know ("hoody" → hoodies, "scrap" → a correction), with a calibrated confidence
* a fine-tuned **Flan-T5-small** takes the words the tagger is unsure of, and re-reads the whole
  request at the end
* a fine-tuned **MiniLM cross-encoder** (with Flan-T5 as a second scorer) picks among real
  products when several are left
* a **learned commit gate** decides when it is safe to show the product early

All models are int8 ONNX, run on the CPU and load lazily: on ordinary requests none of them is
even loaded.

## Results

Every run is in [`outputs/RESULTS.md`](outputs/RESULTS.md) (`python tests/run_all.py`).

| Test set | Rules only | v1 agent | **v2 agent** | v2 accuracy | v2 wrong commits |
|---|---|---|---|---|---|
| `dev.jsonl`, the organisers' 300 requests | 45.4 | 45.6 | **46.0** | 100% | 0 |
| `tests/hard_test.jsonl`, 700 generated, held-out wording | 7.3 | 31.0 | **31.5** | 78.3% | 0 |
| `tests/natural_test.jsonl`, 80 hand-written requests | 39.8 | 40.6 | **41.6** | 98.8% | 0 |

The baseline in the kit scores 20.0 on `dev.jsonl` (accuracy 52.7%).

* `dev.jsonl` is never trained on. The official per-request log is
  [`outputs/dev_results.jsonl`](outputs/dev_results.jsonl), the summary
  [`outputs/dev_score.txt`](outputs/dev_score.txt).
* The **hard set** uses word variants, sentence frames and random seeds **held out from
  training**: typos, new slang, new Hinglish spellings, new correction phrases.
* The **hand-written set** was written by hand, independently of the generator, so a gain on it
  is not the models fitting our own data generator.
* **Real Hindi spellings** (`tests/dakshina_test.py`): every romanisation that native speakers
  gave for the Hindi colours, numbers and correction words we support, from Google's Dakshina
  dataset: 70 spellings, **98.6%** read correctly (88.6% before the number fix it led to).
* **Real colour names** (`tests/esci_colour_test.py`): 147 colour names from Amazon product
  listings (Shopping Queries Dataset), mapped by hand to the catalogue's 16 colours before the
  run ("heather grey", "burgundy", "army green", "off white"…): **97.3%** read correctly (rules
  alone 80.3%); weighted by 372k listings, **99.7%**. Not tuned on: the 4 misses are left as they are.

## Run it

Python 3.9+. Put Rezolve's `ps1-anticipatory-commerce` kit in `starter_kit/` (layout below).

```
pip install -r requirements.txt          # onnxruntime, tokenizers, numpy (CPU only)
cd starter_kit/ps1-anticipatory-commerce
python evaluate.py --agent ../../agent/agent.py                       # official score on dev.jsonl
python evaluate.py --agent ../../agent/agent.py --data ../../tests/hard_test.jsonl
python evaluate.py --agent ../../agent/agent.py --data ../../tests/natural_test.jsonl
cd ../..
python agent/demo.py --dev dev-0003                                   # live word-by-word demo
python agent/demo.py --hard hard-0003                                 # a held-out-wording request
python agent/demo.py "mujhe kaala Urbanyx hoodie medium do hazaar tak chahiye"
python tests/run_all.py                                               # every run -> outputs/RESULTS.md
python tests/crash_test.py                                            # strange inputs never break it
```

Without `onnxruntime` or the model files the agent still runs, on rules alone (46.0 on dev).

Knobs (environment variables; defaults are the submitted configuration):
* `AGENTX_MODELS=0`: rules only (models off)
* `AGENTX_TRANSLATOR=t5`: v1's word-by-word Flan-T5 translator instead of the tagger hybrid
* `AGENTX_HYBRID_CONF` (0.9): below this tagger confidence a word goes to Flan-T5
* `AGENTX_TAG_COMMIT_CONF` (0.995): an early commit may rest on a tagged word only at this confidence
* `AGENTX_SOFT_OPEN` (3): commit while a number is still being said, unless the shopper paused (0 = never)
* `AGENTX_RISK_MAX` (0.005): the highest correction risk at which the agent commits
* `AGENTX_FINISH_ORDER` (t5first): which full-request reading `finish()` tries first
* `AGENTX_CHOOSER` (ensemble): `minilm` or `t5` to use one chooser alone
* `AGENTX_MAX_SEARCHES` (4): hard cap on searches per request

## Rebuild the models (optional)

```
pip install -r requirements-train.txt     # plus torch with CUDA
python training/generate.py               # translator/chooser data + hard test set
python training/generate_tagger.py        # span-tagger data (whole sentences, one label per word)
python training/train_t5.py               # Flan-T5-small: translator + backup chooser
python training/train_crossencoder.py     # MiniLM chooser
python training/train_tagger.py           # MiniLM span tagger
python training/train_gate.py             # learned commit gate -> agent/gate_model.json
python training/export_onnx.py            # int8 ONNX -> models/onnx/
python training/export_tagger.py          # tagger -> models/onnx/tagger.onnx
python tests/check_onnx.py                # ONNX gives the same answers as PyTorch
```

## Layout

```
agent/
  agent.py        the Agent: rules first, tagger + translator, retrieve-once cache, commit gate, end ladder
  parser.py       incremental rule parser (+ Hindi spelling normaliser, Devanagari)
  models.py       lazy ONNX runtime for the tagger, the translator and the chooser
  gate.py         commit gate (learned logistic regression + measured-table fallback)
  gate_model.json learned gate weights (readable)
  filler.py       words that never carry a filter (never sent to a model)
  demo.py         live terminal demo
  analyse.py, test_parser.py, stress.jsonl   measurements and the novel-wording parser test
models/onnx/      the shipped int8 models and tokenizers
training/         lexicon (train/test word variants), data generators, training and export
tests/            hard_test.jsonl, natural_test.jsonl, run_all.py, crash_test.py, dakshina_test.py, check_onnx.py
docs/             ABSTRACT.md, ARCHITECTURE.md
outputs/          dev_results.jsonl, dev_score.txt, RESULTS.md, per-set logs
starter_kit/      Rezolve's kit (not redistributed; see .gitignore)
```

How it works: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).
