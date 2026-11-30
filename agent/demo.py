"""Live terminal demo: watch the agent read a request word by word.

Runs from any folder (it finds the starter kit by itself):
    python agent/demo.py "show me black Strydo running shoes size 9 under 6000 please"
    python agent/demo.py --dev dev-0003          # replay a request from dev.jsonl
    python agent/demo.py --hard hard-0005        # replay a request from tests/hard_test.jsonl
    python agent/demo.py                          # type your own requests
Options: --delay 0.4 (seconds per word)
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# Find the starter kit (evaluate.py, search.py, catalogue.csv, dev.jsonl) so the demo runs from
# any folder: the current folder first, then agentx/starter_kit/ps1-anticipatory-commerce.
KIT = next((d for d in (os.getcwd(),
                        os.path.join(HERE, "..", "starter_kit", "ps1-anticipatory-commerce"))
            if os.path.exists(os.path.join(d, "evaluate.py"))), None)
if KIT is None:
    sys.exit("Can't find the starter kit (evaluate.py). Put it in agentx/starter_kit/ps1-anticipatory-commerce.")
KIT = os.path.abspath(KIT)
os.chdir(KIT)
sys.path.insert(0, HERE)
sys.path.insert(0, KIT)

from agent import Agent, matches  # noqa: E402
import models                     # noqa: E402
from evaluate import Tools        # noqa: E402  (the starter kit's counted search tools)
from search import load_catalogue  # noqa: E402

CATALOGUE = load_catalogue()      # only to print product names in the demo

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
os.system("")  # enable ANSI colours on Windows terminals

DIM, BOLD, GREEN, YELLOW, CYAN, RED, RESET = ("\033[2m", "\033[1m", "\033[92m", "\033[93m",
                                             "\033[96m", "\033[91m", "\033[0m")


def fmt_filters(f):
    parts = []
    for k in ("category", "colour", "size", "brand", "max_price"):
        v = f.get(k)
        label = {"max_price": "budget"}.get(k, k)
        parts.append(f"{label}={CYAN}{v}{RESET}" if v is not None else f"{DIM}{label}=?{RESET}")
    return "  ".join(parts)


def run(text, delay, agent, tools, gold=None):
    words = text.split()
    tools.searches = 0
    agent.start("demo")
    print(f"\n{BOLD}Shopper (word by word):{RESET}")
    shown = []
    commit_at = None
    for t, w in enumerate(words, 1):
        before = tools.searches
        out = agent.observe(w) or {}
        shown.append(w)
        line = f"{BOLD}{' '.join(shown)}{RESET}"
        if any(agent.from_model):
            # v2 re-reads the whole request every word: show every current translation, with the
            # tagger's confidence, or "T5" when the tagger was unsure and Flan-T5 answered
            parts = []
            for k, m in enumerate(agent.from_model):
                if m:
                    c = agent.conf[k] if k < len(agent.conf) else 0.0
                    src = f"{c:.2f}" if c > 0 else "T5"
                    parts.append(f"{agent.words[k]} -> {' '.join(agent.aug[k]).rstrip(',.!?;:')} ({src})")
            line += f"   {YELLOW}[{'; '.join(parts)}]{RESET}"
        print(line, flush=True)
        status = fmt_filters(out.get("filters", {}))
        if tools.searches > before:
            status += f"   {YELLOW}[search #{tools.searches}]{RESET}"
        n = agent.trace[-1][2] if agent.trace else None
        if n is not None:
            status += f"   candidates: {BOLD}{n}{RESET}"
        if "confidence" in out:
            status += f"   confidence {out['confidence']:.2f}"
        print(f"   {status}")
        if out.get("commit"):
            commit_at = t
            p = next(c for c in agent.cache["products"] if c["product_id"] == out["commit"])
            left = len(words) - t
            print(f"   {GREEN}{BOLD}>> COMMIT {p['product_id']}: {p['title']} (size {p['size'] or '-'}, "
                  f"Rs {p['price']}) with {left} word(s) still to come{RESET}")
        time.sleep(delay)
    final = agent.finish()
    p = next((c for c in CATALOGUE if c["product_id"] == final), None)
    print(f"\n{BOLD}Final answer:{RESET} {final}" + (f"  {p['title']}, size {p['size'] or '-'}, Rs {p['price']}" if p else ""))
    st = models.STATS
    if st["translator_loaded"] or st["chooser_loaded"] or st.get("tagger_loaded"):
        print(f"{DIM}models: tagger passes {st.get('tagger_calls', 0)}, Flan-T5 calls {st['translator_calls']}, "
              f"chooser calls {st['chooser_calls']} "
              f"(loaded on first use, {st['load_seconds']:.1f}s){RESET}")
    elif not models.available():
        print(f"{DIM}models: off (rules only){RESET}")
    else:
        print(f"{DIM}models: not needed, not loaded (rules handled every word){RESET}")
    print(f"searches used: {tools.searches}   committed early: "
          + (f"yes, {len(words) - commit_at} of {len(words)} words before the end" if commit_at else "no (waited to be safe)"))
    if gold:
        ok = final == gold
        print((GREEN + "correct" if ok else RED + f"wrong (target {gold})") + RESET)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*")
    ap.add_argument("--dev", help="replay a request id from dev.jsonl")
    ap.add_argument("--hard", help="replay a request id from tests/hard_test.jsonl")
    ap.add_argument("--delay", type=float, default=0.45)
    args = ap.parse_args()
    tools = Tools()
    agent = Agent(tools)
    if args.dev or args.hard:
        path = "dev.jsonl" if args.dev else os.path.join(HERE, "..", "tests", "hard_test.jsonl")
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                q = json.loads(line)
                if q["id"] == (args.dev or args.hard):
                    print(f"{DIM}{q['id']}  tags={q['tags']}{RESET}")
                    run(q["text"], args.delay, agent, tools, q["target"])
                    return
        sys.exit(f"{args.dev or args.hard} not found")
    if args.text:
        run(" ".join(args.text), args.delay, agent, tools)
        return
    print("Type a shopping request (empty line to quit).")
    while True:
        try:
            text = input("\n> ").strip()
        except EOFError:
            break
        if not text:
            break
        run(text, args.delay, agent, tools)


if __name__ == "__main__":
    main()
