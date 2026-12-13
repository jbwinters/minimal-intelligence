"""Diagnose and repair the monotone rule. The reset logic is supplied."""

import json
import time

import torch

from binary.change import revise
from binary.evaluate import Boolean, selection
from binary.search import ROOT
from lexicon.cooperate import play, sessions
from lexicon.embodied import prepare
from lexicon.revise import load


class Reset(Boolean):
    """A contradiction is a failed choice that was previously reserved."""

    def __init__(self, spec, n, k, bits=None):
        rule, self.mode = spec
        super().__init__(rule, n, k)
        self.reserved = (
            torch.zeros_like(self.state, dtype=torch.bool) if self.mode == "flags" else None
        )

    def update(self, w, a, success, valid):
        rows = torch.arange(len(w))
        if self.mode == "pool":
            known = self.state[rows, :, a].sum(-1) == 1
        elif self.mode == "flags":
            known = self.reserved[rows, w, a]
        elif self.mode == "any":
            known = torch.ones_like(valid)
        else:
            raise ValueError(self.mode)
        erase = valid & ~success & known
        super().update(w, a, success, valid)
        self.state[erase] = 1
        if self.reserved is not None:
            self.reserved[erase] = False
            self.reserved[rows, w, a] |= success & valid


def models():
    original = selection()[0]["code"]
    opts = json.loads((ROOT / "changed.json").read_text())
    yield "stable", original, Boolean
    for row in opts["choices"]:
        yield "joint_" + row["name"], row["code"], Boolean
    yield "maximin", opts["minimum"][-1]["code"], Boolean
    for mode in ("any", "pool", "flags"):
        yield mode, (original, mode), Reset
    for name in ("pair", "error"):
        for seed in range(5):
            yield f"{name}-{seed}", load(name, seed, True), None


def test(data, noise=None, new=False):
    outcome = []
    for name, net, factory in models():
        kwargs = dict(factory=factory) if factory is not None else {}
        row, scores = play(net, data, feedback_noise=noise, replace_receiver=new, **kwargs)
        half = scores.size(1) // 2
        row.update(
            name=name,
            first=scores[:, :half].mean().item(),
            post=scores[:, half:].mean().item(),
            first8_after=scores[:, half : half + 8].mean().item(),
        )
        outcome.append(row)
    return outcome


def experiment():
    t = 64
    output = []
    start = time.monotonic()
    for physical, n in [(False, 2304), (True, 240)]:
        seed = 761351 + int(physical)
        base = sessions(n, t, seed=seed)
        flip = torch.rand((n, t), generator=torch.Generator().manual_seed(seed + 308)) < 0.05
        full = revise(base, seed + 300)
        cases = [("full", full, None, False), ("noise", full, flip, False)]
        info = None
        if physical:
            maze, info = prepare(n, t, base=20300000, session_seed=seed, session=full)
            cases = [("full", maze, None, False), ("noise", maze, flip, False)]
        else:
            cases.extend(
                [
                    ("partial", revise(base, seed + 300, partial=True), None, False),
                    ("stable", base, None, False),
                    ("new", full, None, True),
                ]
            )
        results = {}
        for kind, worlds, error, fresh in cases:
            rows = test(worlds, error, fresh)
            results[kind] = rows
            print(
                physical,
                kind,
                [round(r["last8"], 3) for r in rows[:8]],
                round(time.monotonic() - start, 1),
                flush=True,
            )
        output.append(dict(physical=physical, n=n, t=t, motor=info, conditions=results))
    return output


if __name__ == "__main__":
    torch.set_num_threads(1)
    records = experiment()
    (ROOT / "repair.json").write_text(json.dumps(records, indent=2) + "\n")
