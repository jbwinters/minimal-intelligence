"""A shared threshold neuron which can sense one property of an entire column."""

import json
from time import monotonic

import numpy as np
import torch

from binary.change import revise, sessions
from binary.search import ROOT
from lexicon.cooperate import play
from motion.native import kernel


def weights():
    """Enumerate a bounded integer grid in small blocks, collapsing identical gates."""
    all_rules = {}
    matrix = (np.arange(32)[:, None] >> np.arange(5)) & 1
    rows = np.column_stack([np.ones(32), matrix]).astype(np.int16)
    bases = 11 ** np.arange(5, -1, -1)
    for start in range(0, 11**6, 16384):
        ids = np.arange(start, min(start + 16384, 11**6))
        coeff = ((ids[:, None] // bases) % 11 - 5).astype(np.int16)
        functions = (coeff @ rows.T > 0) @ (1 << np.arange(32))
        norm = np.abs(coeff).sum(1)
        for i, f in enumerate(functions.tolist()):
            if f not in all_rules or norm[i] < all_rules[f][0]:
                all_rules[f] = (int(norm[i]), coeff[i].tolist())
    return {f: w for f, (_, w) in all_rules.items()}


def evaluate(data, ids):
    n, t = data.query.shape
    context = data.query.numpy()
    answer = data.dictionary.gather(2, data.query[:, :, None]).squeeze(2).numpy()
    inputs = np.ascontiguousarray(np.stack([context, answer], -1), dtype=np.uint8)
    rules = np.ascontiguousarray(ids, dtype=np.uint64)
    results = np.empty((len(ids), 2), np.int32)
    fn = kernel("pooled", "shared_scores")
    if fn(n, t, inputs, len(ids), rules, results):
        raise ValueError("pooled search rejected input")
    return results


class Gate:
    def __init__(self, spec, n, k, bits=None):
        self.w = spec["weights"]
        self.k = k
        self.state = torch.full((n, k, k), spec["prior"], dtype=torch.int8)
        self.rows = torch.arange(n)
        self.items = torch.arange(k)

    def choose(self, w):
        return self.state[self.rows, w].argmax(-1)

    def update(self, w, a, success, valid):
        intercept, col, row, ack, previous, pool = self.w
        unique = self.state[self.rows, :, a].sum(-1) == 1
        bias = intercept + (ack * success + pool * unique)
        value = (
            bias[:, None, None]
            + col * (self.items == a[:, None])[:, None, :]
            + row * (self.items == w[:, None])[:, :, None]
            + previous * self.state
        )
        self.state = torch.where(valid[:, None, None], (value > 0).to(torch.int8), self.state)


def selected():
    return json.loads((ROOT / "pooled.json").read_text())["winner"]


def train():
    n, t = 576, 64
    start = monotonic()
    trainset = revise(sessions(n, t, seed=548934), 453851)
    gates = weights()
    codes = np.array(sorted(gates), np.int64)
    ids = np.concatenate([codes, codes + (1 << 32)])
    print("grid", len(ids), round(monotonic() - start, 2), flush=True)
    chunks = []
    for codes in np.array_split(ids, 12):
        chunks.append(evaluate(trainset, codes))
        print("block", len(chunks), round(monotonic() - start, 2), flush=True)
    scores = np.concatenate(chunks)
    total = scores.sum(-1)
    best = total.argmax()
    code = int(ids[best])
    spec = dict(code=code, weights=gates[code & 0xFFFFFFFF], prior=code >> 32)
    _, matrix = play(spec, trainset, factory=Gate)
    actual = matrix.view(n, 2, t // 2).sum((0, 2)).numpy()
    np.testing.assert_array_equal(scores[best], actual)
    banks = sessions(4608, t, seed=567562)
    smoke = {}
    for name, data in [
        ("fixed", banks),
        ("changed", revise(banks, 812440)),
        ("partial", revise(banks, 812440, partial=True)),
    ]:
        row, pay = play(spec, data, factory=Gate)
        row["post"] = pay[:, t // 2 :].mean().item()
        smoke[name] = row
    np.savez(ROOT / "pooled_scores.npz", ids=ids, scores=scores.astype(np.uint16))
    return dict(
        n=n,
        t=t,
        grid=11**6,
        functions=len(gates),
        winner=spec,
        reward=float(total[best] / (n * t)),
        tied=int((total == total[best]).sum()),
        training_blocks=(scores[best] / (n * t / 2)).tolist(),
        test_n=len(banks.query),
        tests=smoke,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = train()
    print(result["winner"], result["reward"], result["tied"], flush=True)
    (ROOT / "pooled.json").write_text(json.dumps(result, indent=2) + "\n")
