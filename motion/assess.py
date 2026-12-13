"""Measure conventions without assuming that the message names the goal."""

import argparse
import json
from math import comb

import numpy as np

from motion.game import run, score
from motion.native import kernel
from motion.paired import ARMS, SEEDS, matched_bank, saved
from motion.walk import ROOT


def responses(brains, bits, games):
    """For each fixed input, inject correct, alternate, and absent packets."""
    fn = kernel("probe", "intervene")
    weights = np.ascontiguousarray(np.atleast_2d(brains), dtype=np.float64)
    if weights.shape[1] != 16 + 7 * bits + bits**2:
        raise ValueError("wrong size")
    details = np.empty((len(weights), len(games), 3, 7), dtype=np.int32)
    if fn(bits, len(weights), weights, len(games), games.shape[2], games, details):
        raise ValueError("bad probe input")
    return details


def type_of(send_rate, positive_fraction, effect):
    if send_rate >= 0.20 and positive_fraction >= 0.90 and effect >= 0.30:
        return "positive"
    if send_rate >= 0.20 and positive_fraction <= 0.10 and effect <= -0.30:
        return "negative"
    return "unresolved"


def fraction(mask, subset):
    return int((mask & subset).sum()) / max(1, int(subset.sum()))


def diagnose(worlds, params, bits):
    """Noisy inputs are excluded because word identity must be unambiguous."""
    _, all_details = run(params, bits, worlds, detail=True)
    probes = responses(params, bits, worlds)
    outcome = []
    cases = np.arange(len(worlds))
    correct = worlds[cases, 0, 13 + worlds[:, 0, 6] * 5]
    incorrect = worlds[cases, 0, 13 + worlds[:, 0, 7] * 5]
    for d, test in zip(all_details, probes):
        escaped = d[:, 0, 0] == 1
        msg = d[:, 0, 6]
        sent = escaped & (msg >= 0)
        pos = msg == correct
        stimulus = np.where(~sent, 2, np.where(pos, 0, 1))
        if np.all(worlds[:, 0, 5] == 2):
            if not np.all((msg == incorrect) | pos | ~sent):
                raise AssertionError("unrecognized packet")
            if not np.array_equal(test[cases, stimulus], d[:, 1]):
                raise AssertionError("counterfactual replay disagrees")
        opened = test[:, :, 1].astype(float)
        effect = float(np.mean(opened[:, 0] - opened[:, 1]))
        rate = fraction(sent, escaped)
        positive = fraction(pos, sent)
        stats = {k: float(x.mean()) for k, x in score(worlds, d).items()}
        code = type_of(rate, positive, effect)
        stats.update(
            sent=rate,
            positive_given_sent=positive,
            stimulus_effect=effect,
            press_correct=opened[:, 0].mean(),
            press_wrong=opened[:, 1].mean(),
            press_silent=opened[:, 2].mean(),
            listener_silent=test[:, 2, 0].mean(),
        )
        outcome.append((code, stats, stimulus, test[:, :, 0]))
    return outcome


def contrast(a, b):
    """Two-sided exact sign test, conditioning on the number of discordant pairs."""
    z = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    up, down = int((z > 0).sum()), int((z < 0).sum())
    n = up + down
    tail = sum(comb(n, k) for k in range(min(up, down) + 1)) / 2**n
    bootstrap = np.random.default_rng(8161).choice(z, size=(50000, len(z))).mean(axis=1)
    return dict(
        estimate=float(z.mean()),
        ci=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        more=up,
        less=down,
        p=min(1.0, 2 * tail),
    )


def evaluate(models, base, count):
    sets = matched_bank(base, count, train=False)
    params = np.array([m[2] for m in models])
    binary = diagnose(sets["few"], params, 2)
    many = diagnose(sets["many"], params, 2)
    rows = []
    for (arm, seed, _), (code, stats, _, _), (_, transfer, _, _) in zip(models, binary, many):
        rows.append(dict(arm=arm, seed=seed, code=code, binary=stats, eight=transfer))
    groups = ["positive", "negative", "unresolved"]
    codes = np.array([row["code"] for row in rows])
    grouped = {
        arm: {k: sum(r["code"] == k and r["arm"] == arm for r in rows) for k in groups}
        for arm in sorted({r["arm"] for r in rows})
    }
    # Exactly simulate listener crossplay. For two switches these three
    # packets exhaust all possible signals. Exclude same-network pairings.
    by_sender = np.array([r[2] for r in binary])
    by_receiver = np.array([r[3] for r in binary])
    matrix = np.empty((len(models), len(models)))
    for i, stimulus in enumerate(by_sender):
        matrix[i] = by_receiver[:, np.arange(count), stimulus].mean(axis=1)
    cross = []
    for u in groups:
        for v in groups:
            selected = (
                (codes[:, None] == u) & (codes[None, :] == v) & ~np.eye(len(models), dtype=bool)
            )
            if selected.any():
                cross.append(
                    dict(
                        sender=u,
                        receiver=v,
                        n=int(selected.sum()),
                        escape=float(matrix[selected].mean()),
                    )
                )
    result = dict(base=base, count=count, groups=grouped, cross=cross, rows=rows)
    if "few" in grouped and "many" in grouped:

        def neg(arm):
            return [r["code"] == "negative" for r in rows if r["arm"] == arm]

        result["primary"] = contrast(neg("few"), neg("many"))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    if args.pilot:
        models = [
            (
                "pilot",
                s,
                json.loads((ROOT / "weights" / f"actor-2-{s}.json").read_text())["best"]["weights"],
            )
            for s in range(10)
        ]
        report = evaluate(models, 17800000, 360)
        path = ROOT / "pilot.json"
    else:
        models = [(arm, s, saved(arm, s)["best"]["weights"]) for arm in ARMS for s in SEEDS]
        report = evaluate(models, 18000000, 576)
        path = ROOT / "conventions.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "rows"})
