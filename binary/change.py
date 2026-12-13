"""Repeat the entire local binary search on a process with a hidden change."""

import json
from dataclasses import replace

import numpy as np
import torch

from binary.search import ROOT, search, summarize
from lexicon.cooperate import sessions
from lexicon.models import SPLITS


def revise(data, seed, partial=False):
    rng = torch.Generator().manual_seed(seed)
    maps = data.dictionary.clone()
    n, t, k = maps.shape
    if k != 4 or data.outcomes is not None:
        raise ValueError("revise the four-object order before playing the physical task")
    candidates = SPLITS["all"]
    moved = (candidates != torch.arange(4)).sum(-1)
    pool = candidates[moved == (2 if partial else 4)]
    order = pool[torch.randint(len(pool), (n,), generator=rng)]
    maps[:, t // 2 :] = order.gather(1, maps[:, 0])[:, None]
    return replace(data, dictionary=maps)


def first_half(data):
    t = data.query.shape[1] // 2
    return replace(
        data,
        query=data.query[:, :t],
        dictionary=data.dictionary[:, :t],
        observed=data.observed[:, :t],
        present=data.present[:, :t],
        randomizer=data.randomizer[:, :t],
    )


def frontier(scores):
    first, second = scores
    ordered = np.lexsort((np.arange(len(first)), -second, -first))
    best = -1
    rows = []
    for idx in ordered:
        if second[idx] > best:
            best = second[idx]
            rows.append([int(idx), int(first[idx]), int(best)])
    return rows


def train():
    n, t = 576, 64
    data = revise(sessions(n, t, seed=548934), 453851)
    ids = np.arange(1 << 17)
    first = search(first_half(data), ids)
    print("first bank complete", flush=True)
    scores = search(data, ids)
    after = scores - first
    joint = np.stack([first, after])
    choices = summarize(scores, n * t)
    safe = summarize(joint.min(0), n * t // 2)
    np.save(ROOT / "two_blocks.npy", joint.astype(np.uint16), allow_pickle=False)
    for r in choices + safe:
        r["blocks"] = (joint[:, r["code"]] / (n * t // 2)).tolist()
    return dict(n=n, t=t, choices=choices, minimum=safe, frontier=frontier(joint))


if __name__ == "__main__":
    out = train()
    print([(r["name"], r["code"], r["rate"]) for r in out["choices"]])
    (ROOT / "changed.json").write_text(json.dumps(out, indent=2) + "\n")
