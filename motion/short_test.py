"""Held-out comparison of retrained symmetric and original local networks."""

import json
from time import monotonic

import numpy as np
import torch

from binary.contact import Team, room, tasks
from motion.game import game, pack, run
from motion.scale import read, strict
from motion.smaller import SEEDS, Restricted
from motion.smaller import read as smaller
from motion.walk import ROOT

POP = 480
BASE = 24000000
BANK = 202644
FIVE = 24100000


class Candidate(Team):
    def __init__(self, b, s, restricted):
        # All teams use the same previously selected six-coefficient communication gate.
        super().__init__(POP, 4, b, seed=s if not restricted else 0)
        self.seed = s
        self.restricted = restricted
        source = smaller(b, s) if restricted else read(b, s)
        self.validation = source["fitness"]
        self.nparams = len(source["weights"]) + 6
        if restricted:
            self.params = Restricted.expand(b, source["weights"])[0].tolist()


def all_agents():
    for b in range(3):
        for narrow in (False, True):
            population = [Candidate(b, s, narrow) for s in (SEEDS if narrow else range(10))]
            for n in (10, len(population)):
                best = max(population[:n], key=lambda x: x.validation)
                for a in population:
                    setattr(a, f"chosen{n}", a is best)
            yield from population


def check_five(agents):
    data = pack(game(FIVE + j, (7, 11, 15)[j % 3], (2, 4, 8)[j // 3 % 3]) for j in range(576))
    for b in range(3):
        subset = [a for a in agents if a.bits == b]
        _, outcomes = run([a.params for a in subset], b, data, detail=True)
        for candidate, d in zip(subset, outcomes):
            values = strict(data, d)
            candidate.five = {k: float(v.mean()) for k, v in values.items()}


def confidence(scores):
    rng = np.random.default_rng(2196)
    means = np.concatenate([rng.choice(scores, (500, len(scores))).mean(1) for _ in range(40)])
    return np.quantile(means, [0.025, 0.975]).tolist()


def evaluate():
    agents = list(all_agents())
    start = monotonic()
    check_five(agents)
    data = tasks(POP, 64, 4, True, BANK)
    for j in range(64):
        bank = pack(room(data, i, j, BASE) for i in range(POP))
        for agent in agents:
            agent.step(bank, data.randomizer[:, j], torch.zeros(POP, dtype=torch.bool))
        if j % 8 == 7:
            print(j + 1, round(monotonic() - start, 1), flush=True)
    rows = []
    for agent in agents:
        out = agent.finish()
        out.update(
            parameters=agent.nparams,
            five=agent.five,
            restricted=agent.restricted,
            validation=agent.validation,
            selected10=agent.chosen10,
            selected20=getattr(agent, "chosen20", None),
        )
        if agent.chosen10 or getattr(agent, "chosen20", None):
            matrix = np.stack(agent.results, 1)[:, :, 0]
            out["ci"] = {
                name: confidence(ss.mean(1))
                for name, ss in [
                    ("overall", matrix),
                    ("post", matrix[:, 32:]),
                    ("last8", matrix[:, -8:]),
                ]
            }
            print(agent.bits, agent.restricted, agent.seed, out["rate"], out["last8"], flush=True)
        rows.append(out)
    return dict(n=POP, base=BASE, task_seed=BANK, five_base=FIVE, five_n=576, rows=rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = evaluate()
    (ROOT / "smaller.json").write_text(json.dumps(result, indent=2) + "\n")
