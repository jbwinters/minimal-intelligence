"""Paired evaluation of regrouping the tokens or masking irrelevant predictions."""

import argparse
import json

import numpy as np
import torch

from meaning.evaluate import bayes, simulate
from meaning.exact import expected
from meaning.lm import PROCESSES, ROOT, worlds
from meaning.tokenize import ARMS, SEEDS, WIDTHS, agent, count, load
from motion.assess import contrast


def as_table(model, factory=agent, state_bound=1.0):
    """Compile a single scalar rounded after every token to the exact policy set."""
    if model.cell.hidden_size != 1:
        raise ValueError("expected just two possible hidden states")
    obj = factory(model, 12, 1)
    obj.h = torch.tensor([-1.0, 1.0]).repeat_interleave(6)[None, :, None] * state_bound
    relations = torch.arange(3).repeat_interleave(2).repeat(2)
    win = torch.tensor([True, False]).repeat(6)
    pref = obj.decide(relations != 2)
    decision = (pref == relations).reshape(2, 3, 2)[:, :, 0].flatten()
    obj.observe(relations, win)
    update = obj.h.flatten() > 0
    bits = torch.cat([decision, update]).tolist()
    return sum(int(x) << i for i, x in enumerate(bits))


@torch.inference_mode()
def evaluate(seeds, n):
    data = {
        name: worlds(torch.Generator().manual_seed(972551), (n, 16), *pars)
        for name, pars in PROCESSES.items()
    }
    reference = {key: bayes(q, *PROCESSES[key]).double().mean().item() for key, q in data.items()}
    rows = []
    for width in WIDTHS:
        for arm in ARMS:
            for seed in seeds:
                net = load(arm, width, seed)
                row = dict(
                    width=width,
                    seed=seed,
                    arm=arm,
                    parameters=count(net, arm),
                    stored=sum(p.numel() for p in net.parameters()),
                )
                for tag, process, bits, reset in [
                    ("stable", "stable", None, False),
                    ("reset", "stable", None, True),
                    ("bit", "stable", 1, False),
                    ("drift", "unreliable", None, False),
                ]:
                    wins = simulate(net, data[process], bits, reset, agent)
                    row[tag] = wins.double().mean().item()
                if width == 1:
                    row["policy"] = as_table(net)
                    ids = np.array([row["policy"]])
                    row["exact"] = float(expected(ids)[0])
                    row["exact_drift"] = float(expected(ids, *PROCESSES["unreliable"])[0])
                    if abs(row["exact"] - row["bit"]) > 0.025:
                        raise AssertionError("disagreement with exact rule")
                rows.append(row)
            values = rows[-len(seeds) :]
            print(
                width,
                arm,
                "n >= .80",
                sum(r["stable"] >= 0.8 for r in values),
                "rounded",
                sum(r["bit"] >= 0.8 for r in values),
                flush=True,
            )

    def selected(arm):
        return [r["stable"] >= 0.80 for r in rows if r["width"] == 1 and r["arm"] == arm]

    return dict(
        episodes=n,
        reference=reference,
        rows=rows,
        primary=contrast(selected("joint"), selected("stream")),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--output", default="threshold.json")
    args = p.parse_args()
    result = evaluate(args.seeds, args.n)
    print(result["primary"])
    (ROOT / args.output).write_text(json.dumps(result, indent=2) + "\n")
