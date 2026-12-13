"""Closed-loop use of a causal decoder, with no gradients or test labels in context."""

import json
import math
import time
from argparse import ArgumentParser

import torch
from torch.nn import functional as F

from decoder.model import LENGTH, ROOT, SEEDS, VOCABS, WIDTHS, YES, K, encode, load
from lexicon.models import SPLITS, logs


def expand(cache, count):
    return [(k.repeat_interleave(count, 0), v.repeat_interleave(count, 0)) for k, v in cache]


class Reader:
    """The cache encodes the start marker and already observed events only."""

    def __init__(self, net, n, history=None):
        self.net, self.n = net, n
        bos = torch.full((n, 1), net.vocab)
        prefix = bos if history is None else torch.cat([bos, encode(history, net.mode)], 1)
        y, self.cache = net(prefix)
        self.forecast = y[:, -1]

    def scores(self, words):
        # words has shape [n,q], often q=1. Repeating it for the four
        # candidates costs no extra persisted state.
        n, q = words.shape
        ids = K * words[:, :, None] + torch.arange(K)
        if self.net.mode == "event":
            options = self.forecast.view(n, K * K, 2)
            result = options[torch.arange(n)[:, None, None], ids]
        elif self.net.mode == "query":
            result, _ = self.net(ids.reshape(-1, 1), expand(self.cache, q * K))
            result = result[:, 0, -2:].reshape(n, q, K, 2)
        else:
            cache = self.cache if q == 1 else expand(self.cache, q)
            _, given = self.net(words.reshape(-1, 1), cache)
            actions = (K + torch.arange(K)).repeat(n * q)[:, None]
            result, _ = self.net(actions, expand(given, K))
            result = result[:, 0, -2:].reshape(n, q, K, 2)
        return result[..., 0] - result[..., 1]

    def choose(self, word):
        return self.scores(word[:, None])[:, 0].argmax(-1)

    def update(self, words, choices, success):
        triples = torch.stack([words, K + choices, YES + (~success).long()], 1)[:, None]
        for step in encode(triples, self.net.mode).unbind(1):
            logits, self.cache = self.net(step[:, None], self.cache)
            self.forecast = logits[:, 0]
        return triples


def worlds(split, n, seed=748025, length=LENGTH):
    rng = torch.Generator().manual_seed(seed)
    words = torch.randint(K, (n, length), generator=rng)
    pool = SPLITS["novel" if split == "swap" else split]
    if n % len(pool):
        raise ValueError("unbalanced dictionaries")
    truth = pool[torch.arange(n) % len(pool)][:, None].repeat(1, length, 1)
    if split == "swap":
        shift = torch.randint(1, K, (n, 1, 1), generator=rng)
        truth[:, length // 2 :] = (truth[:, length // 2 :] + shift) % K
    return words, truth


def terminal(reader, truth):
    all_words = torch.arange(K).expand(reader.n, K)
    return reader.scores(all_words).argmax(-1) == truth


def play_chunk(net, words, truth, shuffle=False):
    n, t = words.shape
    learner = Reader(net, n)
    result = []
    history = []
    rows = torch.arange(n)
    for i in range(t):
        w = words[:, i]
        a = learner.choose(w)
        ok = a == truth[rows, i, w]
        history.append(learner.update(w, a, ok))
        result.append(ok)
    probes = terminal(learner, truth[:, -1])
    changed = None
    if shuffle:
        # Relabel only the past words. Actions, outcomes and query stay fixed.
        hist = torch.cat(history, 1)
        hist[:, :, 0] = (hist[:, :, 0] + 1) % K
        changed = terminal(Reader(net, n, hist), truth[:, -1])
    return torch.stack(result, 1), probes, changed


def play(net, scenario, shuffle=False):
    words, truth = scenario
    batches = [play_chunk(net, w, g, shuffle) for w, g in zip(words.split(48), truth.split(48))]
    per = torch.cat([b[0] for b in batches]).double()
    final = torch.cat([b[1] for b in batches])
    row = dict(
        rate=per.mean().item(),
        by_trial=per.mean(0).tolist(),
        last8=per[:, -8:].mean().item(),
        post=per[:, per.shape[1] // 2 :].mean().item(),
        mastery=final.all(-1).double().mean().item(),
        terminal=final.double().mean().item(),
    )
    if shuffle:
        row["relabeled"] = torch.cat([b[2] for b in batches]).double().mean().item()
    return row


def outcome_logits(net, events):
    pred, _ = net.teacher(events)
    if net.mode == "event":
        pairs = pred.reshape(*pred.shape[:2], K * K, 2)
        # Gather using just word and action. The outcome is not an input.
        idx = events[:, :, 0] * K + (events[:, :, 1] - K)
        pair = pairs.gather(2, idx[:, :, None, None].expand(-1, -1, 1, 2)).squeeze(2)
    else:
        spacing = 3 if net.mode == "stream" else 2
        pair = pred[:, spacing - 1 :: spacing, -2:]
    return pair[..., 0] - pair[..., 1]


@torch.inference_mode()
def score(mode, d, seed, drift, n):
    net = load(mode, d, seed, drift)
    row = dict(mode=mode, width=d, seed=seed, drift=drift, parameters=net.count())
    for k in ("novel", "seen", "swap"):
        row[k] = play(net, worlds(k, n), shuffle=k == "novel")
    seq = logs(torch.Generator().manual_seed(990253), n, LENGTH, "novel")
    margin = outcome_logits(net, seq)
    loss = F.binary_cross_entropy_with_logits(margin, (seq[:, :, 2] == YES).float())
    row["novel"]["feedback_bits"] = loss.item() / math.log(2)
    return row


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=240)
    p.add_argument("--modes", nargs="+", default=list(VOCABS))
    p.add_argument("--widths", nargs="+", type=int, default=WIDTHS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--drift", action="store_true")
    p.add_argument("--output")
    args = p.parse_args()
    start = time.monotonic()
    records = []
    for mode in args.modes:
        for d in args.widths:
            for s in args.seeds:
                row = score(mode, d, s, args.drift, args.n)
                records.append(row)
                print(
                    mode,
                    d,
                    s,
                    row["parameters"],
                    round(row["novel"]["rate"], 4),
                    round(row["swap"]["post"], 4),
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
    output = args.output or ("drift.json" if args.drift else "stable.json")
    (ROOT / output).write_text(
        json.dumps(dict(count=args.n, length=LENGTH, records=records), indent=2) + "\n"
    )
