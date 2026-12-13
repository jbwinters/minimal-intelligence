"""Integrated local control and reciprocal signaling, without prior picture lists."""

import json
from dataclasses import replace
from time import monotonic

import numpy as np
import torch

from binary.change import revise
from binary.pool import Gate
from binary.pool import selected as gate
from binary.search import ROOT
from lexicon.cooperate import sessions
from lexicon.embodied import glyphs, task
from motion.game import pack, size
from motion.native import kernel
from motion.scale import read, selected

BASE = 21000000
BANK = 734099
CONTROLS = ("normal", "silence", "shuffle", "mask_pool", "no_feedback", "noisy")


def visit(p, b, worlds, catalogue, choices=None, recognition=0):
    n, k = catalogue.shape
    params = np.ascontiguousarray(p, dtype=np.float64)
    if params.shape != (size(b),) or len(worlds) != n:
        raise ValueError("bad shape")
    receiver = choices is not None
    want = np.ascontiguousarray(choices, dtype=np.int32) if receiver else np.zeros(n, np.int32)
    if want.shape != (n,):
        raise ValueError("one query per maze")
    result = np.empty((n, 7), np.int32)
    encounter = kernel("contact", "encounter")
    if encounter(
        b,
        params,
        n,
        worlds.shape[2],
        worlds,
        k,
        int(receiver),
        catalogue,
        want,
        result,
        recognition,
    ):
        raise ValueError("encounter kernel rejected inputs")
    return result


def tasks(n, t, k, change, seed):
    case = sessions(n, t, k, seed)
    if not change:
        return case
    if k == 4:
        return revise(case, seed + 8)
    rng = torch.Generator().manual_seed(seed + 8)
    updated = case.dictionary.clone()
    shift = torch.randint(1, k, (n, 1, 1), generator=rng)
    updated[:, t // 2 :] = (updated[:, t // 2 :] + shift) % k
    return replace(case, dictionary=updated)


def room(data, i, j, base, side=None):
    n, _, k = data.dictionary.shape
    env = task(i, j, data.query[i, j], k, base, n, side)
    listener = glyphs(i, k, base + 480051)
    # Map physical switches to private appearances. Only the environment
    # uses the latent correspondence. No catalogue exists inside the maze.
    view = tuple(listener[int(a)] for a in data.dictionary[i, j])
    env.images = (env.images[0], view, env.images[2], env.images[3])
    return env


def acquire(book, reports):
    """Give each escaped report the next available purely local row."""
    values = reports[:, 6]
    present = (reports[:, 0] > 0) & (values >= 0)
    match = book == values[:, None]
    empty = book < 0
    insert = present & ~match.any(1) & empty.any(1)
    book[insert, empty[insert].argmax(1)] = values[insert]
    hit = book == values[:, None]
    return torch.from_numpy(hit.argmax(1)), torch.from_numpy(present & hit.any(1))


class Team:
    recognition = 0
    catalogue_update = staticmethod(acquire)

    def __init__(self, n, k, b, control="normal", seed=None):
        self.bits = b
        self.seed = selected(b) if seed is None else seed
        self.params = read(b, self.seed)["weights"]
        spec = gate()
        if control == "mask_pool":
            spec["weights"][-1] = 0
        self.send = Gate(spec, n, k)
        self.listen = Gate(spec, n, k)
        self.inventory = np.full((n, k), -1, np.int32)
        self.other = self.inventory.copy()
        self.control = control
        self.results = []
        self.rows = torch.arange(n)

    def step(self, layouts, channel, noise, record=False):
        speaker = visit(self.params, self.bits, layouts, self.inventory)
        x, present = self.catalogue_update(self.inventory, speaker)
        sent = self.send.choose(x)
        delivered = sent
        if self.control == "shuffle":
            delivered = channel[self.rows, sent]
        if self.control == "silence":
            delivered = torch.zeros_like(sent)
        action = self.listen.choose(delivered)
        before = self.other.copy()
        listener = visit(self.params, self.bits, layouts, self.other, action, self.recognition)
        # If the speaker was absent, the synthetic potential rollout is not
        # executed. Its observations must not enter the receiver's history.
        self.other[~present.numpy()] = before[~present.numpy()]
        ack = torch.from_numpy(listener[:, 1] > 0)
        valid = present & torch.from_numpy(listener[:, 3] > 0)
        if self.control == "noisy":
            ack = ack ^ noise
        if self.control != "no_feedback":
            self.send.update(x, sent, ack, valid)
            self.listen.update(delivered, action, ack, valid)
        success = present & torch.from_numpy(listener[:, 0] > 0)
        # Mean combined cost includes attempted but failed escapes.
        cost = speaker[:, 2] + present.numpy() * listener[:, 2]
        self.results.append(
            np.stack(
                [
                    success.numpy(),
                    speaker[:, 0],
                    present.numpy(),
                    valid.numpy(),
                    (self.inventory >= 0).sum(1),
                    (self.other >= 0).sum(1),
                    cost,
                ],
                1,
            )
        )
        if record:
            return dict(
                speaker=speaker,
                listener=listener,
                query=x,
                sent=sent,
                received=delivered,
                choice=action,
                success=success,
                valid=valid,
                present=present,
                ack=ack,
            )

    def finish(self):
        data = np.stack(self.results, 1)
        scores = data[:, :, 0]
        half = scores.shape[1] // 2
        first8 = scores[:, :8].mean()
        after = scores[:, half:].mean()
        last8 = scores[:, -8:].mean()
        return dict(
            bits=self.bits,
            seed=self.seed,
            control=self.control,
            parameters=len(self.params) + 6,
            rate=float(scores.mean()),
            first8=float(first8),
            pre=float(scores[:, :half].mean()),
            pre_last8=float(scores[:, half - 8 : half].mean()),
            post=float(after),
            first8_after=float(scores[:, half : half + 8].mean()),
            last8=float(last8),
            by_trial=scores.mean(0).tolist(),
            scout=float(data[:, :, 1].mean()),
            sent=float(data[:, :, 2].mean()),
            attempted=float(data[:, :, 3].mean()),
            discovered_sender=float(data[:, -1, 4].mean()),
            discovered_listener=float(data[:, -1, 5].mean()),
            steps=float(data[:, :, 6].mean()),
            final_counts=np.bincount(scores[:, -8:].sum(1), minlength=9).tolist(),
        )


def condition(name, base, seed, n, t, k, change, side=None):
    start = monotonic()
    data = tasks(n, t, k, change, seed)
    rng = torch.Generator().manual_seed(seed + 3910)
    noise = torch.rand(n, t, generator=rng) < 0.05
    choices = [Team(n, k, b) for b in (0, 1, 2)]
    if name == "change":
        choices.extend(Team(n, k, 2, c) for c in CONTROLS[1:])
    for j in range(t):
        layouts = pack(room(data, i, j, base, side) for i in range(n))
        for policy in choices:
            policy.step(layouts, data.randomizer[:, j], noise[:, j])
    stats = [p.finish() for p in choices]
    print(
        name,
        [(x["parameters"], x["control"], round(x["post"], 3), round(x["last8"], 3)) for x in stats],
        round(monotonic() - start, 1),
        flush=True,
    )
    return dict(
        name=name, base=base, seed=seed, n=n, t=t, k=k, change=change, side=side, results=stats
    )


def evaluate():
    return [
        condition("change", BASE, BANK, 240, 64, 4, True),
        condition("stable", BASE, BANK, 240, 64, 4, False),
        condition("larger", BASE + 100000, BANK + 1, 96, 64, 4, True, side=31),
        condition("eight", BASE + 200000, BANK + 2, 120, 128, 8, True),
    ]


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = evaluate()
    (ROOT / "contact.json").write_text(json.dumps(report, indent=2) + "\n")
