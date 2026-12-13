"""Counterfactual single-round limits at the agents' actual pre-round states."""

import json
from time import monotonic

import numpy as np
import torch

from binary.contact import acquire, pack, tasks, visit
from binary.search import ROOT as BIN
from motion.routes import world
from motion.tiny import tiny_model
from motion.walk import ROOT

SEED = 912574
SETTINGS = [("standard", 480, 26000000), ("large", 96, 26100000), ("tree", 96, 26200000)]


def intervene(cases, bank):
    """Vary only the two target fields read by the physical simulators."""

    def indices(g):
        order = {v: k for k, v in enumerate(sorted(g.ground))}
        return [order[p] for p in g.buttons]

    targets = np.array([[indices(g) for g in obj.rooms[:2]] for obj in cases], dtype=np.int32)
    alts = []
    for target in range(4):
        alt = bank.copy()
        alt[:, :2, 6] = targets[:, :, target]
        alts.append(alt)
    return alts


def probe(team, alternatives):
    n = len(team.inventory)
    possible = np.zeros((n, 4, 4), bool)
    report = np.zeros((n, 4), bool)
    chosen = np.zeros((n, 4), int)
    for goal, bank in enumerate(alternatives):
        scout = visit(team.params, team.bits, bank, team.inventory.copy())
        query, sent = acquire(team.inventory.copy(), scout)
        report[:, goal] = sent.numpy()
        word = team.send.choose(query)
        chosen[:, goal] = team.listen.choose(word).numpy()
        for slot in range(4):
            keys = np.full(n, slot, dtype=np.int32)
            receiver = visit(team.params, team.bits, bank, team.other.copy(), keys)
            possible[:, goal, slot] = receiver[:, 0] > 0
    if (possible.sum(1) > 1).any():
        raise AssertionError("one receiver choice solved two targets")
    actual = report & np.take_along_axis(possible, chosen[:, :, None], 2).squeeze(-1)
    feasible = report & possible.any(2)
    f = feasible.sum(1)
    # Perfect sender and listener knowledge of all current counterfactuals
    # could assign distinct codes to any subset of the feasible targets.
    ceilings = np.minimum(f[:, None], np.arange(1, 5)) / 4
    components = np.stack(
        [
            actual.mean(1),
            (~report).mean(1),
            (report & ~feasible).mean(1),
            (feasible & ~actual).mean(1),
        ],
        1,
    )
    if not (components.sum(1) == 1).all():
        raise AssertionError("outcome partition")
    return actual, report, chosen, np.column_stack([components, ceilings])


def summarize(net, records):
    per_round = np.stack(records, 1)
    rows = {}
    names = [
        "solved",
        "no_report",
        "unreachable",
        "coordination",
        "bound1",
        "bound2",
        "bound3",
        "bound4",
    ]
    for key, cols in [
        ("all", slice(None)),
        ("first8", slice(8)),
        ("pre_last8", slice(24, 32)),
        ("post_first8", slice(32, 40)),
        ("post", slice(32, None)),
        ("last8", slice(56, None)),
    ]:
        values = per_round[:, cols].mean((0, 1)).tolist()
        rows[key] = dict(zip(names, values))
    return dict(
        bits=net.bits,
        parameters=14 + net.bits * (net.bits + 2),
        summary=rows,
        factual=net.finish()["rate"],
        curve=per_round.mean(0).tolist(),
        columns=names,
    )


def experiment():
    start = monotonic()
    groups = []
    for family, n, base in SETTINGS:
        data = tasks(n, 64, 4, True, SEED)
        models = [
            tiny_model(i, (BIN / f"compact-{p}.bin").read_bytes(), n)
            for i, p in enumerate((14, 17, 22))
        ]
        logs = [[], [], []]
        for j in range(64):
            layouts = [world(data, i, j, base, family, 8) for i in range(n)]
            bank = pack(layouts)
            variants = intervene(layouts, bank)
            index = (np.arange(n), data.query[:, j].numpy())
            for agent, history in zip(models, logs):
                actual, report, choices, records = probe(agent, variants)
                history.append(records)
                answer = agent.step(
                    bank, data.randomizer[:, j], torch.zeros(n, dtype=torch.bool), True
                )
                for field, result in [
                    ("success", actual),
                    ("present", report),
                    ("choice", choices),
                ]:
                    np.testing.assert_array_equal(answer[field].numpy(), result[index])
            if j % 16 == 15:
                print(family, j + 1, round(monotonic() - start, 1), flush=True)
        rows = [summarize(agent, history) for agent, history in zip(models, logs)]
        groups.append(dict(family=family, n=n, base=base, rows=rows))
        for r in rows:
            print(family, r["parameters"], r["summary"]["last8"], flush=True)
    return dict(seed=SEED, groups=groups)


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = experiment()
    (ROOT / "capacity.json").write_text(json.dumps(result, indent=2) + "\n")
