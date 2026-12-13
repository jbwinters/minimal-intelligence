"""Evaluate the selected gates on new teams, changed partners and physical mazes."""

import json
from math import comb

import torch

from binary.search import ROOT
from lexicon.cooperate import play, sessions
from lexicon.embodied import prepare
from lexicon.revise import address, load


class Boolean:
    def __init__(self, rule, n, k, bits=None):
        self.state = torch.full((n, k, k), rule >> 16, dtype=torch.int8)
        self.table = torch.tensor([(rule >> i) & 1 for i in range(16)], dtype=torch.int8)
        self.k = k

    def choose(self, w):
        return self.state[torch.arange(len(w)), w].argmax(-1)

    def update(self, w, a, success, valid):
        index = address(w, a, self.k) + 4 * success[:, None, None] + 8 * self.state
        self.state = torch.where(valid[:, None, None], self.table[index], self.state)


def expected(k, t):
    """Exact accuracy by round of 'reserve the successful column'.

    Given j consecutive allocations of different new pairs, the next query
    is solved for one of j committed meanings or for the unique next one.
    The chance of a new allocation is 1/k until all meanings are known.
    """
    p = 1 / k
    return [
        1.0
        - sum(
            (k - 1 - j) * p * comb(r, j) * p**j * (1 - p) ** (r - j)
            for j in range(min(k - 1, r + 1))
        )
        for r in range(t)
    ]


def selection():
    return json.loads((ROOT / "selection.json").read_text())["rows"]


def test(data, physical=False):
    rows = []
    controls = ("both", "fixed", "shuffle", "only_listener", "only_speaker", "neither")
    if not physical:
        controls += ("remap", "new")
    for choice in selection():
        for ctl in controls if choice["name"] == "single" else ("both",):
            row, _ = play(choice["code"], data, ctl, factory=Boolean)
            rows.append(dict(name=choice["name"], control=ctl, **row))
    for name in ("pair", "error"):
        for s in range(5):
            for drift in (False, True):
                for ctl in ("both",) if physical else ("both", "remap"):
                    row, _ = play(load(name, s, drift), data, ctl)
                    rows.append(dict(name=name, seed=s, drift=drift, control=ctl, **row))
    return rows


def experiment():
    n, t = 4608, 32
    env = sessions(n, t, seed=946816)
    rows = test(env)
    single = selection()[0]["code"]
    print("abstract", rows[0]["rate"], rows[0]["last8"], flush=True)
    ladder = []
    for k in (2, 4, 6, 8, 12, 16):
        data = sessions(576, 12 * k, k, seed=946919)
        row, _ = play(single, data, factory=Boolean)
        ladder.append(dict(k=k, analytic=expected(k, 12 * k), **row))
    env, info = prepare(n=480, t=t, base=20200000, session_seed=918410)
    info["results"] = test(env, True)
    print("physical", info["results"][0]["rate"], info["results"][0]["last8"], flush=True)
    return dict(
        n=n, t=t, records=rows, exact=expected(4, t), ladder=ladder, ladder_n=576, physical=info
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = experiment()
    (ROOT / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
