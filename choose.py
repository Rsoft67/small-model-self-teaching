"""Read the requests, and choose which of its own answers a model may learn from."""
import json
import random
import re
from collections import Counter

SLOT = re.compile(r'\[(\w+) : ([^\]]+)\]')


def call(intent, annotated):
    """'wake me at [time : nine am]' -> 'alarm_set | time: nine am'"""
    return ' | '.join([intent] + [f'{k}: {v.strip()}' for k, v in SLOT.findall(annotated)])


def read(path):
    rows = [json.loads(x) for x in open(path, encoding='utf-8')]
    return [dict(part=r['partition'], text=r['utt'], gold=call(r['intent'], r['annot_utt'])) for r in rows]


def parse(text):
    head, *rest = text.strip().split(' | ')
    slots = [tuple(x.split(': ', 1)) for x in rest]
    return head, slots, all(len(s) == 2 for s in slots)


def schema(calls):
    """What the developer of the assistant knows: the actions and the fields each one accepts."""
    s = {}
    for c in calls:
        head, slots, _ = parse(c)
        s.setdefault(head, set()).update(k for k, _ in slots)
    return s


def possible(text, answer, allowed):
    """The action exists, accepts these fields, and every value is copied from the request."""
    head, slots, ok = parse(answer)
    return ok and head in allowed and all(k in allowed[head] and f' {v} ' in f' {text} ' for k, v in slots)


def vote(samples):
    """Most frequent answer and the share of samples that agree."""
    a, n = Counter(samples).most_common(1)[0]
    return a, n / len(samples)


def split(rows, n_label, n_pool, n_test, seed):
    r = random.Random(seed)
    train = [x for x in rows if x['part'] == 'train']
    test = [x for x in rows if x['part'] == 'test']
    r.shuffle(train)
    r.shuffle(test)
    seen = {x['text'] for x in test[:n_test]}
    train = [x for x in train if x['text'] not in seen]
    return train[:n_label], train[n_label:n_label + n_pool], test[:n_test]
