"""Check the single-coordinate models with real unfamiliar speakers."""

import json

import torch

from meaning.lm import ROOT
from meaning.tokenize import ARMS, SEEDS, agent, load
from meaning.transfer import MOTION, interaction, make_sequences, physical_data, saved


@torch.inference_mode()
def compare():
    groups = json.loads((MOTION / "conventions.json").read_text())
    rows = [r for r in groups["rows"] if r["code"] != "unresolved"]
    speakers = [saved(r["arm"], r["seed"])["best"]["weights"] for r in rows]
    start, n, length = 18500000, 48, 16
    vis, physical = physical_data(speakers, start, n, length)
    report = dict(start=start, n=n, length=length, speakers=len(speakers), results=[])
    for swap in (False, True):
        session = make_sequences(rows, vis, physical, swap)
        for policy in ("follow", "avoid", "last"):
            result = interaction(session, policy)
            report["results"].append(dict(swap=swap, rule=policy, **result))
        for arm in ARMS:
            for w in [1, 2] if arm == "answer" else [1]:
                for seed in SEEDS:
                    net = load(arm, w, seed)
                    for rule, bits in [("lm", None), ("onebit", 1)]:
                        result = interaction(session, rule, net, bits, agent)
                        report["results"].append(
                            dict(swap=swap, arm=arm, width=w, seed=seed, rule=rule, **result)
                        )
            print(swap, arm, flush=True)
    return report


if __name__ == "__main__":
    torch.set_num_threads(1)
    out = compare()
    (ROOT / "small_transfer.json").write_text(json.dumps(out, indent=2) + "\n")
