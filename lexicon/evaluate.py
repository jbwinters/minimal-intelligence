"""Score held-out event prediction and closed-loop online dictionary learning."""

import json
import time
from argparse import ArgumentParser
from math import log

import torch
from torch.nn import functional as F

from lexicon.models import NO, ROOT, SPLITS, YES, K, Memory, load, logs, names


def scenarios(n, split, change=False, length=32, seed=580233):
    rng = torch.Generator().manual_seed(seed)
    pool = SPLITS[split]
    idx = torch.arange(n) % len(pool)
    truth = pool[idx][:, None, :].expand(n, length, K).clone()
    if change:
        # The withheld dictionaries are cyclic shifts. All four meanings change.
        shifts = torch.randint(1, len(pool), (n,), generator=rng)
        truth[:, length // 2 :] = pool[(idx + shifts) % len(pool)][:, None, :]
    w = torch.randint(K, (n, length), generator=rng)
    return w, truth


class LanguageAgent:
    def __init__(self, net, n, window=None):
        self.net = net
        self.window = window
        self.history = torch.empty(n, 0, 3, dtype=torch.long)
        self.h = None

    def choose(self, words, probe=False):
        """Hypothetical actions only. No information about their outcomes."""
        n = len(words)
        choices = (torch.arange(K) + K).expand(n, K)
        if isinstance(self.net, Memory):
            q = torch.stack([words[:, None].expand(n, K), choices], -1)
            history = self.history
            if probe:
                history = history.repeat_interleave(K, 0)
            logits = self.net.retrieve(q, history)
        else:
            h = self.h
            if probe and h is not None:
                h = h.repeat_interleave(K, 1)
            _, new = self.net(words[:, None], h)
            pred, after = self.net(choices.reshape(-1, 1), new.repeat_interleave(K, 1))
            logits = (pred[:, 0, -2] - pred[:, 0, -1]).view(n, K)
            if not probe:
                self.pending = after
        return logits.argmax(1)

    def update(self, word, choice, success):
        reply = torch.where(success, YES, NO)
        if isinstance(self.net, Memory):
            x = torch.stack([word, choice + K, reply], -1)[:, None]
            self.history = torch.cat([self.history, x], 1)
            if self.window is not None:
                self.history = self.history[:, -self.window :]
        else:
            indices = torch.arange(len(word)) * K + choice
            _, self.h = self.net(reply[:, None], self.pending[:, indices])


class Rule:
    def __init__(self, name, n):
        self.name = name
        self.allowed = torch.ones(n, len(SPLITS["all"]), dtype=torch.bool)
        self.trials = torch.zeros(n, K, K, dtype=torch.int32)

    def choose(self, words, probe=False):
        rows = torch.arange(len(words)) // (K if probe else 1)
        if self.name == "posterior":
            candidates = SPLITS["all"].T[words]
            votes = (candidates[:, :, None] == torch.arange(K)) & self.allowed[rows, :, None]
            return votes.sum(1).argmax(1)
        if self.name == "independent":
            # Keep successes and avoid observed failures for this word only.
            return self.trials[rows, words].argmax(1)
        if self.name == "first":
            return torch.zeros_like(words)
        raise ValueError(self.name)

    def update(self, word, choice, success):
        if self.name == "posterior":
            feasible = (SPLITS["all"].T[word] == choice[:, None]) == success[:, None]
            self.allowed &= feasible
            # Reset on a logical contradiction, retaining the new observation.
            self.allowed = torch.where(self.allowed.any(1, keepdim=True), self.allowed, feasible)
        if self.name == "independent":
            self.trials[torch.arange(len(word)), word, choice] = torch.where(success, 1, -1).int()


@torch.inference_mode()
def play(net, scenes, window=None, reset=False):
    words, truth = scenes
    n, t = words.shape
    selected = []
    mastery = {}
    for j in range(t):
        if j == 0 or (reset and j == t // 2):
            actor = Rule(net, n) if isinstance(net, str) else LanguageAgent(net, n, window)
        token = words[:, j]
        choices = actor.choose(token)
        ok = choices == truth[:, j].gather(1, token[:, None]).squeeze(1)
        actor.update(token, choices, ok)
        selected.append(ok)
        if j + 1 in (4, 8, 16, 24, 32):
            pred = actor.choose(torch.arange(K).repeat(n), probe=True).view(n, K)
            mastery[str(j + 1)] = (pred == truth[:, j]).all(1).double().mean().item()
    scores = torch.stack(selected, dim=1).double()
    return dict(
        rate=scores.mean().item(),
        by_trial=scores.mean(0).tolist(),
        last8=scores[:, -8:].mean().item(),
        mastery=mastery,
    )


@torch.inference_mode()
def test(net, n, split, change=False):
    scene = scenarios(n, split, change)
    out = play(net, scene)
    if isinstance(net, str):
        return out
    # Model only sees prior triples and the current word and proposed action.
    gen = torch.Generator().manual_seed(641234)
    if not change:
        seq = logs(gen, n, 32, split)
        # Chunk the attention matrices for larger evaluations.
        logits = torch.cat([net.predict(x) for x in seq.split(128)])
        loss = F.binary_cross_entropy_with_logits(logits, (seq[:, :, 2] == YES).float())
        out["feedback_bits"] = float(loss) / log(2)
    return out


def evaluate(name, seed, n):
    baseline = name in ("posterior", "independent", "first")
    net = name if baseline else load(name, seed)
    row = dict(
        name=name, seed=seed, params=0 if baseline else sum(p.numel() for p in net.parameters())
    )
    row["seen"] = test(net, n, "seen")
    row["novel"] = test(net, n, "novel")
    row["swap"] = test(net, n, "novel", True)
    if isinstance(net, Memory):
        row["swap_recent"] = play(net, scenarios(n, "novel", True), window=8)
    if not baseline:
        row["swap_reset"] = play(net, scenarios(n, "novel", True), reset=True)
    return row


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", default=names())
    p.add_argument("--seeds", nargs="+", type=int, default=range(5))
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--output", default="online.json")
    args = p.parse_args()
    start = time.monotonic()
    data = [evaluate(name, None, args.n) for name in ("posterior", "independent", "first")]
    for name in args.models:
        for seed in args.seeds:
            row = evaluate(name, seed, args.n)
            data.append(row)
            print(
                name,
                seed,
                row["params"],
                *(round(row[k]["rate"], 3) for k in ("seen", "novel", "swap")),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    (ROOT / args.output).write_text(json.dumps(dict(count=args.n, records=data), indent=2) + "\n")
