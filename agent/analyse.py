"""Offline analysis on dev.jsonl: at each word where the agent holds exactly one candidate,
would committing be safe (the target never changes afterwards)? Bucketed by simple features."""
import json, sys, collections
from pathlib import Path
KIT = Path.cwd()
sys.path.insert(0, str(KIT)); sys.path.insert(0, str(Path(__file__).parent))
from search import load_catalogue, search
from parser import Vocab, parse, _clean
from agent import matches, FIELDS
sys.stdout.reconfigure(encoding='utf-8')
V = Vocab(load_catalogue())
reqs = [json.loads(l) for l in open(KIT / 'dev.jsonl', encoding='utf-8')]
stats = collections.defaultdict(lambda: [0, 0, 0.0])   # safe, unsafe, gain-if-commit
def feats(P, words):
    n = P['n']; last = max(P['pos'].values()) if P['pos'] else -1
    ws = min((n - 1) - last, 3)
    lw = _clean(words[-1].lower()).strip(',.!?')
    punct = words[-1].rstrip()[-1:] in ',.?'
    return (ws, punct, lw in {'i','make','no','or','change','wait','sorry','actually','oops','matlab','nahi'})
for q in reqs:
    words = q['words']; n = len(words)
    first = None
    for t in range(1, n + 1):
        P = parse(words[:t], V)
        if P['pending'] or P['open']: continue
        F = P['filters']
        if sum(F[k] is not None for k in FIELDS) < 2: continue
        c = search('', {k: v for k, v in F.items() if v is not None}, k=50)
        if len(c) != 1: continue
        ok = c[0]['product_id'] == q['target'] and t >= q['earliest']
        key = feats(P, words[:t])
        s = stats[key]
        s[0 if ok else 1] += 1
        s[2] += (0.6 * (n - t) / n) if ok else -1.0
for k in sorted(stats):
    s, u, g = stats[k]
    print(f"since_last_filter={k[0]} punct={k[1]!s:5} corr_prefix={k[2]!s:5}  safe {s:4} unsafe {u:3}  unsafe-rate {u/(s+u):.3f}")
