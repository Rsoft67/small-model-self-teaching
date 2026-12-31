"""Four ways for a small model to teach itself, measured on real requests to a voice assistant."""
import json
import sys
import time

import torch
from tokenizers import Tokenizer

from choose import possible, read, schema, split, vote
from model import answer, load, train

LABELS, POOL, TEST, VOTES, STEPS, ROUNDS = 400, 4000, 1000, 8, 700, 2
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
tok = Tokenizer.from_file('data/tokenizer.json')
enc = lambda s: tok.encode(s).ids
ask = lambda x: enc(f"Request: {x['text']}\nCall:")
dec = lambda out: [tok.decode(o).strip() for o in out]
pair = lambda x, a: (ask(x), enc(' ' + a) + [0])


def votes(m, rows):
    if DEV == 'cuda':
        torch.cuda.empty_cache()
    p = [ask(x) for x in rows]
    s = [dec(answer(m, p, 0.7)) for _ in range(VOTES)]
    return [vote(v) for v in zip(*s)]


def measure(m, rows, allowed):
    greedy = dec(answer(m, [ask(x) for x in rows]))
    v = votes(m, rows)
    right = sum(g == x['gold'] for g, x in zip(greedy, rows)) / len(rows)
    act = [(a == x['gold'], possible(x['text'], a, allowed)) for (a, s), x in zip(v, rows) if s == 1]
    both = [ok for ok, p in act if p]
    return dict(right=right, sure=len(act) / len(rows), sure_wrong=1 - sum(o for o, _ in act) / max(1, len(act)),
                checked=len(both) / len(rows), checked_wrong=1 - sum(both) / max(1, len(both)))


def run(seed):
    torch.manual_seed(seed)
    rows = read('data/en-US.jsonl')
    allowed = schema(x['gold'] for x in rows if x['part'] == 'train')
    known, pool, test = split(rows, LABELS, POOL, TEST, seed)
    base = [pair(x, x['gold']) for x in known]
    out = {}
    start = load('data/model.safetensors', DEV)
    train(start, base, 300, seed=seed)
    out['labels only'] = [measure(start, test, allowed)]
    print(seed, 'labels only', out['labels only'], flush=True)
    keep = {'every answer': lambda x, a, s: True,
            'all votes agree': lambda x, a, s: s == 1,
            'answer is possible': lambda x, a, s: possible(x['text'], a, allowed),
            'possible and agreed': lambda x, a, s: s == 1 and possible(x['text'], a, allowed)}
    first = votes(start, pool)
    del start
    for name, rule in keep.items():
        v, out[name] = first, []
        for r in range(ROUNDS):
            own = [(x, a) for x, (a, s) in zip(pool, v) if rule(x, a, s)]
            m = load('data/model.safetensors', DEV)
            train(m, base * max(1, len(own) // (3 * len(base))) + [pair(x, a) for x, a in own], STEPS, seed=seed)
            res = measure(m, test, allowed)
            res.update(kept=len(own) / len(pool), kept_wrong=1 - sum(a == x['gold'] for x, a in own) / len(own))
            out[name].append(res)
            print(seed, name, r + 1, {k: round(z, 3) for k, z in res.items()}, flush=True)
            if r + 1 < ROUNDS:
                v = votes(m, pool)
            del m
    m = load('data/model.safetensors', DEV)
    train(m, base + [pair(x, x['gold']) for x in pool], STEPS, seed=seed)
    out['true answers'] = [measure(m, test, allowed)]
    print(seed, 'true answers', out['true answers'], flush=True)
    return out


if __name__ == '__main__':
    t, res = time.time(), {}
    for seed in map(int, sys.argv[1:] or ['0', '1', '2']):
        res[seed] = run(seed)
        json.dump(res, open('results.json', 'w'), indent=1)
    print(round(time.time() - t), 's')
