"""Follow-up with a fixed, hidden translation between the two public alphabets."""

import json

import torch

from phrases.evaluate import setup
from phrases.models import ROOT, SEEDS, SPLITS
from phrases.physical import conduct, prepare

N, BASE, SEED = 480, 23500000, 353039


def controls(n, seed):
    rng = torch.Generator().manual_seed(seed + 512)
    ids = torch.randperm(n, generator=rng) % 48
    structured = SPLITS["all"][ids]
    random = torch.rand(n, 8, generator=rng).argsort(-1)
    while True:
        valid = (random[:, None, :] == SPLITS["all"]).all(-1).any(1)
        if not valid.any():
            break
        random[valid] = torch.rand(int(valid.sum()), 8, generator=rng).argsort(-1)
    return {"identity": None, "ordered": structured, "unstructured": random}


def run():
    data = prepare(N, SEED, BASE)
    results = []
    for name in ("split", "transfer"):
        for condition, wire in controls(N, SEED).items():
            for seed in SEEDS:
                net = setup(name, seed)
                out = conduct(data, net, "learn", wire)
                results.append(dict(name=name, seed=seed, channel=condition, **out))
                print(
                    name, condition, seed, round(out["assessments"][48]["held_out"], 4), flush=True
                )
    return dict(n=N, seed=SEED, base=BASE, results=results)


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = run()
    (ROOT / "wires.json").write_text(json.dumps(report, indent=2) + "\n")
