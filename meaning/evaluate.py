"""Frozen feedback experiments. Score actual choices apart from token fit."""

import argparse
import json
import math

import torch
from torch.nn import functional as F

from meaning.lm import (
    ABSENT,
    DIFFERENT,
    LOSS,
    MATCH,
    PROCESSES,
    ROOT,
    WIDTHS,
    WIN,
    load,
    logs,
    worlds,
)


def quantize(x, bits):
    if bits is None:
        return x
    levels = (1 << bits) - 1
    return 2 * torch.round((x.clamp(-1, 1) + 1) * (levels * 0.5)) / levels - 1


class Interpreter:
    """Evaluate two counterfactual next-token distributions before acting."""

    def __init__(self, net, n, bits=None):
        self.net = net
        self.bits = bits
        self.h = quantize(torch.zeros((1, n, net.cell.hidden_size)), bits)

    def decide(self, visible):
        # Parallel evaluation for MATCH, DIFFERENT and ABSENT. Only the
        # branch corresponding to the chosen action will persist.
        n = len(visible)
        tokens = torch.arange(3).repeat_interleave(n)[:, None]
        logits, candidate = self.net(tokens, self.h.repeat(1, 3, 1))
        margins = (logits[:, 0, WIN] - logits[:, 0, LOSS]).view(3, n)
        rel = (margins[DIFFERENT] > margins[MATCH]).long()
        rel = torch.where(visible, rel, ABSENT)
        self.buffer = quantize(candidate, self.bits)
        return rel

    def observe(self, actual, observed_win, update=None):
        n = len(actual)
        indices = actual * n + torch.arange(n)
        tokens = torch.where(observed_win, WIN, LOSS)[:, None]
        _, h = self.net(tokens, self.buffer[:, indices])
        h = quantize(h, self.bits)
        self.h = h if update is None else torch.where(update[None, :, None], h, self.h)


def simulate(net, data, bits=None, reset=False, factory=Interpreter):
    truth, visible, error, _, answer = data
    batch, n = truth.shape
    agent = factory(net, batch, bits)
    initial = agent.h
    payouts = []
    for i in range(n):
        if reset:
            agent.h = initial
        chosen = agent.decide(visible[:, i])
        # Absence means pressing the first physical switch, independent of
        # the target. Its trial-specific correctness is already in answer.
        win = (chosen == DIFFERENT).long() == answer[:, i]
        payouts.append(win)
        agent.observe(chosen, win ^ error[:, i])
    return torch.stack(payouts, 1)


def bayes(data, flip, noise):
    """Posterior predictive accuracy bound with known process parameters."""
    truth, visible, error, _, answer = data
    n, t = truth.shape
    prior = torch.full((n,), 0.5, dtype=torch.float64)
    recommendations = []
    for i in range(t):
        predictions = (prior > 0.5).long()
        recommendations.append(torch.where(visible[:, i], predictions, 0) == answer[:, i])
        # The pair (action, observed feedback) identifies the indicated
        # convention up to a bit flip with probability noise.
        implied = truth[:, i] ^ error[:, i].long()
        likelihood = noise + (1 - 2 * noise) * implied.double()
        numer = prior * likelihood
        post = numer / (numer + (1 - prior) * (1 - likelihood))
        post = torch.where(visible[:, i], post, prior)
        prior = (1 - flip) * post + flip * (1 - post)
    return torch.stack(recommendations, 1)


def summarize(payout, visible):
    return dict(
        accuracy=payout.double().mean().item(),
        present=payout[visible].double().mean().item(),
        by_trial=payout.double().mean(0).tolist(),
    )


def nll(net, x):
    logits, _ = net(x[:, :-1])
    y = x[:, 1:]
    loss = F.cross_entropy(logits.transpose(1, 2), y, reduction="none") / math.log(2)
    return dict(bits_per_token=loss.mean().item(), outcome_bits=loss[:, ::2].mean().item())


@torch.inference_mode()
def evaluate(widths, seeds, count=8192):
    data = {}
    for test, pars in PROCESSES.items():
        rng = torch.Generator().manual_seed(160090)
        episodes = worlds(rng, (count, 16), *pars)
        sample = logs(rng, (min(count, 2048), 16), *pars)
        optimal = bayes(episodes, *pars)
        data[test] = dict(bayes=summarize(optimal, episodes[1]), rows=[])
        for w in widths:
            for train in PROCESSES:
                for seed in seeds:
                    model = load(train, w, seed)
                    row = dict(
                        width=w,
                        parameters=model.count(),
                        train=train,
                        seed=seed,
                        **nll(model, sample),
                    )
                    for name, bits, reset in [
                        ("full", None, False),
                        ("blank", None, True),
                        ("q1", 1, False),
                        ("q2", 2, False),
                        ("q4", 4, False),
                        ("q8", 8, False),
                    ]:
                        if train != test and name != "full":
                            continue
                        val = simulate(model, episodes, bits, reset)
                        row[name] = summarize(val, episodes[1])
                    data[test]["rows"].append(row)
                    if train == test:
                        print(
                            test,
                            w,
                            seed,
                            *(round(row[k]["accuracy"], 5) for k in ("full", "q1", "q2", "q4")),
                            flush=True,
                        )
    return dict(count=count, sets=data)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--widths", nargs="+", type=int, default=WIDTHS)
    p.add_argument("--seeds", nargs="+", type=int, default=range(5))
    p.add_argument("--count", type=int, default=8192)
    p.add_argument("--output", default="outcomes.json")
    args = p.parse_args()
    result = evaluate(args.widths, args.seeds, args.count)
    (ROOT / args.output).write_text(json.dumps(result, indent=2) + "\n")
