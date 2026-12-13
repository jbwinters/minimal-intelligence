"""Quantization interval and a matched test on unfamiliar physical speakers."""

import json

import numpy as np
import torch

from meaning.exact import expected, stable_limit
from meaning.threshold import as_table
from meaning.tied import ROOT, SEEDS, load
from meaning.tokenize import JointInterpreter, combine
from meaning.transfer import MOTION, interaction, make_sequences, physical_data, saved

ARMS = ("unit", "learned", "bias")
BASE, N, T = 25900000, 48, 16


class Levels(JointInterpreter):
    def __init__(self, net, n, bits):
        super().__init__(net, n, bits)
        if bits:
            self.h *= 0.5

    def observe(self, actual, observed_win, update=None):
        token = combine(actual, observed_win)
        _, h = self.net(token[:, None], self.h)
        state = torch.where(h > 0, 0.5, -0.5)
        self.h = state if update is None else torch.where(update[None, :, None], state, self.h)


def interval(net):
    e = net.cell.weight_ih_l0.flatten().detach().numpy()
    k = float(net.cell.weight_hh_l0.item())
    if k <= 0:
        raise ValueError("gain must be positive")
    sign = np.sign(e[0])
    # The latent convention can be encoded with either orientation.
    if not np.array_equal(np.sign(e[:4]), sign * np.array([1, -1, -1, 1])):
        raise AssertionError("embeddings do not encode consistent evidence")
    return dict(
        lower=float(np.abs(e[4:]).max()) / k,
        upper=float(np.abs(e[:4]).min()) / k,
        gain=k,
        embedding=e.tolist(),
        bias=net.bias.detach().tolist(),
    )


@torch.inference_mode()
def evaluate():
    records = json.loads((MOTION / "conventions.json").read_text())["rows"]
    rows = [r for r in records if r["code"] != "unresolved"]
    speakers = [saved(r["arm"], r["seed"])["best"]["weights"] for r in rows]
    vis, pay = physical_data(speakers, BASE, N, T)
    sessions = [make_sequences(rows, vis, pay, swap) for swap in (False, True)]
    baselines = {
        rule: [interaction(data, rule)["balanced"] for data in sessions]
        for rule in ("follow", "avoid", "last")
    }
    results, by_arm = [], {}
    for arm in ARMS:
        group = []
        for seed in SEEDS:
            net = load(arm, seed)
            row = dict(arm=arm, seed=seed, **interval(net))
            for mode, interp, bits, radius in [
                ("full", JointInterpreter, None, None),
                ("one", JointInterpreter, 1, 1.0),
                ("half", Levels, 1, 0.5),
            ]:
                out = [interaction(d, "lm", net, bits, interp) for d in sessions]
                row[mode] = dict(
                    stable=out[0]["balanced"],
                    change=out[1]["balanced"],
                    change_curve=out[1]["balanced_by_trial"],
                )
                if radius is not None:
                    code = as_table(net, interp, radius)
                    score = float(expected(np.array([code]))[0])
                    row[mode].update(
                        code=code, exact=score, optimal=abs(score - stable_limit(16, 0.75)) < 1e-10
                    )
            group.append(row)
        summary = dict(lower=max(r["lower"] for r in group), upper=min(r["upper"] for r in group))
        for mode in ("full", "one", "half"):
            summary[mode] = {
                field: float(np.mean([r[mode][field] for r in group]))
                for field in ("stable", "change")
            }
            if mode != "full":
                summary[mode]["optimal"] = sum(r[mode]["optimal"] for r in group)
        by_arm[arm] = summary
        print(arm, summary, flush=True)
        results.extend(group)
    return dict(
        base=BASE,
        per_speaker=N,
        t=T,
        speakers=len(rows),
        baselines=baselines,
        summary=by_arm,
        rows=results,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = evaluate()
    (ROOT / "scale.json").write_text(json.dumps(report, indent=2) + "\n")
