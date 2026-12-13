"""Exhaust the shared binary local update. Save exact training reward counts."""

import json
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np

from lexicon.cooperate import sessions
from motion.native import kernel

ROOT = Path(__file__).resolve().parent
TRAIN_SEED = 946735


def search(data, ids):
    fn = kernel("binary", "binary_search_scores")
    if data.outcomes is not None or data.dictionary.shape[2] != 4:
        raise ValueError("expected four abstract objects")
    n, t = data.query.shape
    query = data.query.numpy()
    goal = data.dictionary.gather(2, data.query[:, :, None]).squeeze(2).numpy()
    packed = np.ascontiguousarray(np.stack([query, goal], -1), dtype=np.uint8)
    rules = np.ascontiguousarray(ids, dtype=np.int32)
    scores = np.empty(len(rules), np.int32)
    if fn(n, t, packed, len(rules), rules, scores):
        raise ValueError("invalid packed trials")
    return scores


def gates(n):
    """For each realizable function keep the smallest L1 integer representation."""
    coeff = np.array(list(product(range(-5, 6), repeat=n + 1)), np.int16)
    inputs = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    matrix = np.column_stack([np.ones(2**n), inputs]).astype(np.int16)
    values = (coeff @ matrix.T) > 0
    codes = values @ (1 << np.arange(2**n))
    first = {}
    for i in np.argsort(np.abs(coeff).sum(1), kind="stable"):
        first.setdefault(int(codes[i]), int(i))
    return {r: coeff[i].tolist() for r, i in first.items()}


def candidates():
    yield "single", gates(4)
    dual = {}
    triple = gates(3)
    for absent, w in triple.items():
        for hit, u in triple.items():
            r = (absent & 15) | (hit & 15) << 4 | (absent >> 4) << 8 | (hit >> 4) << 12
            dual[r] = [w, u]
    yield "by_response", dual
    yield "all", {k: None for k in range(1 << 16)}


def summarize(scores, total):
    records = []
    for name, values in candidates():
        rules = np.array(sorted(values))
        ids = np.concatenate([rules, rules + 65536])
        ix = ids[scores[ids].argmax()]
        stats = dict(
            name=name,
            functions=len(values),
            code=int(ix),
            prior=int(ix >> 16),
            gate=values[ix & 65535],
            reward=int(scores[ix]),
            rate=float(scores[ix] / total),
            tied=int((scores[ids] == scores[ix]).sum()),
            above75=int((scores[ids] > 0.75 * total).sum()),
            transition=[(int(ix) >> j) & 1 for j in range(16)],
        )
        records.append(stats)
    return records


if __name__ == "__main__":
    n, t = 576, 32
    data = sessions(n, t, seed=TRAIN_SEED)
    start = monotonic()
    chunks = []
    for k in range(16):
        chunks.append(search(data, np.arange(k * 8192, (k + 1) * 8192)))
        print(k + 1, round(monotonic() - start, 2), flush=True)
    scores = np.concatenate(chunks)
    np.save(ROOT / "training.npy", scores.astype(np.uint16), allow_pickle=False)
    rows = summarize(scores, n * t)
    print(rows)
    (ROOT / "selection.json").write_text(
        json.dumps(dict(n=n, t=t, training_seed=TRAIN_SEED, rows=rows), indent=2) + "\n"
    )
