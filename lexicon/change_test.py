"""Closed-loop response to unannounced changes, with memory interventions."""

import json
import time
from argparse import ArgumentParser

import torch

from lexicon.evaluate import LanguageAgent, Rule
from lexicon.models import ROOT, SPLITS, K
from lexicon.revise import BOUND, RUNS, Pair, load

TESTS = ("novel", "all", "swap", "partial")
RULES = ("first", "independent", "posterior")
QUANT = (1, 2, 3, 4, 8)


def scenes(n, mode, seed=751934, k=K, length=32):
    """Each word is sampled independently. Share the queries in paired conditions."""
    rng = torch.Generator().manual_seed(seed)
    words = torch.randint(k, (n, length), generator=rng)
    if k == K:
        pool = SPLITS["all"] if mode == "all" else SPLITS["novel"]
        if n % len(pool):
            raise ValueError("use a balanced count of dictionaries")
        idx = torch.arange(n) % len(pool)
        initial = pool[idx]
    else:
        initial = torch.rand((n, k), generator=rng).argsort(1)
    final = initial.clone()
    if mode == "swap":
        # A non-zero cyclic shift in the withheld split is a derangement.
        offset = torch.randint(1, k, (n,), generator=rng)
        final = (initial + offset[:, None]) % k
    elif mode == "partial":
        rows = torch.arange(n)
        a, b = torch.rand((n, k), generator=rng).argsort(1)[:, :2].T
        final[rows, a] = initial[rows, b]
        final[rows, b] = initial[rows, a]
    elif mode not in ("all", "novel"):
        raise ValueError(mode)
    return words, torch.stack([initial, final], 1).repeat_interleave(length // 2, 1)


class Association:
    def __init__(self, net, n, k=K, bits=None):
        self.net = net
        self.bits = bits
        self.state = self.quantize(net.start(n, k))

    def quantize(self, x):
        if self.bits is None:
            return x
        levels = 2**self.bits - 1
        v = torch.round((x.clamp(-BOUND, BOUND) + BOUND) * (levels / (2 * BOUND)))
        return v * (2 * BOUND / levels) - BOUND

    def choose(self, word, probe=False):
        rows = torch.arange(len(word))
        if probe:
            rows //= self.state.shape[-1]
        return self.state[rows, word].argmax(1)

    def update(self, word, choice, success, has_feedback=None):
        state = self.quantize(self.net.update(self.state, word, choice, success))
        if has_feedback is not None:
            state = torch.where(has_feedback[:, None, None], state, self.state)
        self.state = state


def make_agent(net, n, k=K, bits=None):
    if isinstance(net, Pair):
        return Association(net, n, k, bits)
    if k != K or bits is not None:
        raise ValueError("operation requires the pair model")
    if isinstance(net, str):
        return Rule(net, n)
    return LanguageAgent(net, n)


@torch.inference_mode()
def play(net, scene, bits=None, reset=False):
    words, truth = scene
    n, t, k = truth.shape
    rows = torch.arange(n)
    actor = make_agent(net, n, k, bits)
    outcomes = []
    mastery = {}
    for j in range(t):
        if reset and j == t // 2:
            actor = make_agent(net, n, k, bits)
        w = words[:, j]
        a = actor.choose(w)
        success = a == truth[rows, j, w]
        actor.update(w, a, success)
        outcomes.append(success)
        if j + 1 in (8, 16, 24, t):
            hypothetical = actor.choose(torch.arange(k).repeat(n), probe=True).view(n, k)
            mastery[j + 1] = (hypothetical == truth[:, j]).all(1).double().mean().item()
    actual = torch.stack(outcomes, 1).double()
    return dict(
        rate=actual.mean().item(),
        by_trial=actual.mean(0).tolist(),
        post=actual[:, t // 2 :].mean().item(),
        last8=actual[:, -8:].mean().item(),
        mastery=mastery,
    )


def summarize(name, seed, drift, data):
    rule = name in RULES
    net = name if rule else load(name, seed, drift)
    row = dict(
        name=name,
        seed=seed,
        drift=drift,
        params=0 if rule else sum(p.numel() for p in net.parameters()),
    )
    row.update({key: play(net, scene) for key, scene in data.items()})
    row["oracle"] = play(net, data["swap"], reset=True)
    if isinstance(net, Pair):
        row["quantized"] = {
            b: {m: play(net, data[m], bits=b) for m in ("novel", "swap")} for b in QUANT
        }
    return row


def extrapolate(n, seeds):
    result = []
    for k in (2, 4, 6, 8, 12, 16):
        # 8 questions per word in expectation, followed by a second block
        # of the same length for both the stable and changed conditions.
        for mode in ("all", "swap"):
            scene = scenes(n, mode, 771623, k, 16 * k)
            for name, drift in RUNS[:4]:
                for s in seeds:
                    net = load(name, s, drift)
                    result.append(
                        dict(k=k, mode=mode, name=name, drift=drift, seed=s, **play(net, scene))
                    )
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=960)
    p.add_argument("--seeds", type=int, nargs="+", default=range(5))
    p.add_argument("--output", default="change.json")
    args = p.parse_args()
    start = time.monotonic()
    data = {key: scenes(args.n, key) for key in TESTS}
    records = [summarize(rule, None, None, data) for rule in RULES]
    for name, drift in RUNS:
        for s in args.seeds:
            row = summarize(name, s, drift, data)
            print(
                name,
                drift,
                s,
                round(row["novel"]["rate"], 4),
                round(row["swap"]["post"], 4),
                round(time.monotonic() - start, 2),
                flush=True,
            )
            records.append(row)
    ladder = extrapolate(args.n // 4, args.seeds)
    (ROOT / args.output).write_text(
        json.dumps(
            dict(count=args.n, records=records, extrapolation_count=args.n // 4, larger=ladder),
            indent=2,
        )
        + "\n"
    )
