"""Evaluate predictive likelihood, decisions and the entire one-bit policy."""

import json
from math import log, log2

import numpy as np
import torch

from meaning import tied, tokenize
from meaning.evaluate import Interpreter, simulate
from meaning.exact import expected, stable_limit
from meaning.lm import PRESENT, PROCESSES, ROOT, logs, worlds
from meaning.threshold import as_table

N, T, BANK = 4096, 16, 1748392


def reference(visible=PRESENT, t=T):
    marginal = -visible * log2(visible / 4) - (1 - visible) * log2((1 - visible) / 2)
    uninformative = sum((1 - visible) ** i for i in range(t)) / t
    return dict(
        marginal=marginal,
        ideal=marginal - visible * (1 - uninformative),
        decisions=stable_limit(t, visible),
    )


def policy(net, n, bits=None):
    return (Interpreter if getattr(net, "arm", None) == "stream" else tokenize.JointInterpreter)(
        net, n, bits
    )


def flipped(episodes):
    truth, visible, error, actions, answer = (e.clone() for e in episodes)
    truth[:, T // 2 :] ^= 1
    answer[:, T // 2 :] ^= visible[:, T // 2 :].long()
    return truth, visible, error, actions, answer


@torch.inference_mode()
def evaluate():
    rng = torch.Generator().manual_seed(BANK)
    history = logs(rng, (N, T), *PROCESSES["stable"])
    stable = worlds(rng, (N, T), *PROCESSES["stable"])
    drift = worlds(rng, (N, T), *PROCESSES["unreliable"])
    switch = flipped(stable)
    ref = reference()
    rows = []
    summary = {}
    for arm in (*tied.ARMS, "gru"):
        seeds = tokenize.SEEDS if arm == "gru" else tied.SEEDS
        for seed in seeds:
            if arm == "gru":
                net = tokenize.load("joint", 1, seed)
                bits = tokenize.loss_for(net, history, "joint").item() / log(2)
                n = tokenize.count(net, "joint")
            else:
                net = tied.load(arm, seed)
                bits = None if arm == "stream" else net.nll(history).item() / log(2)
                n = net.count()
            code = as_table(net, policy)
            value = float(expected(np.array([code]))[0])
            row = dict(
                arm=arm,
                seed=seed,
                parameters=n,
                bits=bits,
                code=code,
                exact=value,
                optimal=abs(value - ref["decisions"]) < 1e-10,
            )
            for name, bank, quantization, reset in [
                ("stable", stable, None, False),
                ("rounded", stable, 1, False),
                ("reset", stable, None, True),
                ("drift", drift, None, False),
                ("changed", switch, None, False),
                ("change_bit", switch, 1, False),
            ]:
                wins = simulate(net, bank, quantization, reset, policy)
                row[name] = float(wins.double().mean())
                if bank is switch:
                    row[name + "_second"] = float(wins[:, T // 2 :].double().mean())
            if abs(row["rounded"] - row["exact"]) > 0.025:
                raise AssertionError("rollout inconsistent with exact rule")
            rows.append(row)
        group = rows[-len(seeds) :]
        info = dict(
            parameters=n,
            n=len(group),
            above=sum(x["stable"] >= 0.8 for x in group),
            optimal=sum(x["optimal"] for x in group),
            both=sum(x["optimal"] and x["stable"] >= 0.8 for x in group),
        )
        for key in (
            "bits",
            "stable",
            "rounded",
            "exact",
            "reset",
            "drift",
            "changed",
            "changed_second",
            "change_bit",
            "change_bit_second",
        ):
            if group[0][key] is not None:
                info[key] = float(np.mean([r[key] for r in group]))
        summary[arm] = info
        print(arm, info, flush=True)
    return dict(n=N, length=T, seed=BANK, reference=ref, summary=summary, rows=rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    output = evaluate()
    (ROOT / "tied.json").write_text(json.dumps(output, indent=2) + "\n")
