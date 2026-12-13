"""Cross trained courier policies with frozen interpreters of their reports."""

import argparse
import json

import numpy as np
import torch

from meaning.evaluate import Interpreter
from meaning.lm import ABSENT, DIFFERENT, ROOT, load
from motion.assess import responses
from motion.game import run
from motion.paired import matched_bank, saved
from motion.terrain import load as walker
from motion.terrain import representative
from motion.walk import ROOT as MOTION


def listener(bits, seed, reverse=False):
    """Use a movement-only walker with a literal press or exclusion interface.

    On 16-bit patches a one-bit difference reduces signed similarity to .875.
    The midpoint .9375 cleanly separates identical from distinct. Unknown
    packets choose the first switch. The gate being open inhibits pressing.
    """
    f = -1 if reverse else 1
    gates = [1, -1 - 0.9375 * f, f, -3] + [0] * bits + [1, 0, 0, 0] * 2
    return walker(bits, seed)["weights"] + gates


def physical_data(speakers, base, trials, length):
    """Precompute matched potential outcomes. Ground truth never enters the LM."""
    games = matched_bank(base, trials * length, train=False)["few"]
    _, events = run(np.array(speakers), 2, games, detail=True)
    scout = events[:, :, 0, :]
    transmitted = (scout[:, :, 0] > 0) & (scout[:, :, 6] >= 0)
    cue = games[np.arange(len(games)), 0, 13 + games[:, 0, 6] * 5]
    # For two choices, seeking the other is equivalent to swapping the
    # injected pattern and seeking a match. Check against direct execution.
    policy = [listener(2, representative(2), neg) for neg in (False, True)]
    press, reverse = responses(policy, 2, games)
    if not np.array_equal(press, reverse[:, [1, 0, 2], :]):
        raise AssertionError("non-equivalence of the binary choices")
    target = (scout[:, :, 6] != cue[None]).astype(np.int64)
    # Candidate 0 means match the actual message. Candidate 1 means avoid.
    # Both use the first switch when the sender was silent.
    outcomes = np.where(transmitted[:, :, None], target[:, :, None] ^ np.arange(2), 2)
    possible = press[np.arange(len(games))[None, :, None], outcomes]
    maps = np.stack(
        [possible[:, :, :, 0], possible[:, :, :, 1], possible[:, :, :, 3], possible[:, :, :, 2]],
        axis=-1,
    )
    # Returned data is a batch of records with two possible decisions.
    vis = torch.tensor(transmitted.reshape(len(speakers), trials, length))
    results = torch.tensor(maps.reshape(len(speakers), trials, length, 2, 4))
    return vis, results


def make_sequences(rows, vis, results, swap):
    idxs = [[i for i, r in enumerate(rows) if r["code"] == c] for c in ("positive", "negative")]
    if not all(idxs):
        raise ValueError("cannot compare both conventions")
    order = idxs[0] + idxs[1]
    n, t = vis.shape[1:]
    a = vis[order].clone()
    b = results[order].clone()
    if swap:
        # Cross a sign boundary at the midpoint. Match index and trial number
        # choose a partner of opposite sign without reassignment by success.
        half = t // 2
        for k, i in enumerate(order):
            others = idxs[int(rows[i]["code"] == "positive")]
            for j in range(n):
                q = others[(k + j) % len(others)]
                a[k, j, half:] = vis[q, j, half:]
                b[k, j, half:] = results[q, j, half:]
    return a.flatten(0, 1), b.flatten(0, 1), len(idxs[0]) * n


def interaction(data, rule, model=None, bits=None, factory=Interpreter):
    visible, physical, split = data
    n, t = visible.shape
    if model is not None:
        interpreter = factory(model, n, bits)
    last = torch.zeros(n, dtype=torch.int64)
    result = []
    for j in range(t):
        signal = visible[:, j]
        if rule == "follow":
            action = torch.zeros(n, dtype=torch.int64)
        elif rule == "avoid":
            action = torch.ones(n, dtype=torch.int64)
        elif rule == "last":
            action = last
        else:
            if rule == "reset":
                interpreter = factory(model, n, bits)
            action = interpreter.decide(signal)
        relation = torch.where(signal, action, ABSENT)
        chosen = (relation == DIFFERENT).long()
        physical_out = physical[torch.arange(n), j, chosen]
        escaped, opened, attempted, _ = physical_out.T
        # Missing feedback on timeout is not negative evidence.
        if model is not None:
            interpreter.observe(relation, opened.bool(), attempted.bool())
        last = torch.where(signal & attempted.bool(), chosen ^ (1 - opened), last)
        result.append(escaped)
    scores = torch.stack(result, 1).double()

    def stats(ss, shown):
        return dict(
            all=ss.mean().item(),
            present=ss[shown].mean().item(),
            rate=shown.double().mean().item(),
            by_trial=ss.mean(0).tolist(),
        )

    pos = stats(scores[:split], visible[:split])
    neg = stats(scores[split:], visible[split:])
    return dict(
        positive_first=pos,
        negative_first=neg,
        balanced=(pos["all"] + neg["all"]) / 2,
        balanced_by_trial=[(a + b) / 2 for a, b in zip(pos["by_trial"], neg["by_trial"])],
    )


@torch.inference_mode()
def evaluate(pilot=False):
    groups = json.loads((MOTION / ("pilot.json" if pilot else "conventions.json")).read_text())
    rows = [r for r in groups["rows"] if r["code"] != "unresolved"]
    speakers = []
    for row in rows:
        seed = row["seed"]
        if pilot:
            record = json.loads((MOTION / "weights" / f"actor-2-{seed}.json").read_text())
        else:
            record = saved(row["arm"], seed)
        speakers.append(record["best"]["weights"])
    start = 18300000 if pilot else 18400000
    trials = 8 if pilot else 48
    vis, physical = physical_data(speakers, start, trials, 16)
    report = dict(
        start=start,
        episodes=16,
        repeats=trials,
        speakers=[(r["arm"], r["seed"], r["code"]) for r in rows],
        people=[],
    )
    for swap in (False, True):
        data = make_sequences(rows, vis, physical, swap)
        for rule in ("follow", "avoid", "last"):
            result = interaction(data, rule)
            print(swap, rule, round(result["balanced"], 4), flush=True)
            report["people"].append(dict(swap=swap, rule=rule, **result))
        for width in [1, 4, 8] if pilot else [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]:
            for process in ("stable", "unreliable"):
                for seed in range(1 if pilot else 5):
                    model = load(process, width, seed)
                    for rule, bits in [("lm", None), ("reset", None), ("q1", 1), ("q4", 4)]:
                        result = interaction(data, rule, model, bits)
                        report["people"].append(
                            dict(
                                swap=swap,
                                rule=rule,
                                width=width,
                                params=model.count(),
                                process=process,
                                seed=seed,
                                **result,
                            )
                        )
    return report


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    value = evaluate(args.pilot)
    path = ROOT / ("transfer-pilot.json" if args.pilot else "transfer.json")
    path.write_text(json.dumps(value, indent=2) + "\n")
