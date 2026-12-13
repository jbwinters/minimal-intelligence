"""Closed-loop and forced-exploration tests of unseen two-word combinations."""

import json
from argparse import ArgumentParser
from time import monotonic

import torch

from lexicon.revise import load as load_writer
from phrases.models import (
    DECODERS,
    ROOT,
    SEEDS,
    SPLITS,
    VOCAB,
    WRITERS,
    K,
    Text,
    Update,
    load,
    symbol,
)

CASES = ("novel", "train", "random")
STEPS = (8, 16, 32, 48)


def scenarios(n, split, seed=132905):
    rng = torch.Generator().manual_seed(seed)
    if n % 120:
        raise ValueError("use a multiple of 120 for balanced testing")
    # Hold out one phrase involving each first word. The withheld second
    # words differ, so each constituent has at least one supported context.
    pairs = torch.tensor([[i, 4 + j] for i in range(4) for j in range(4) if i != j])
    hidden = pairs[torch.randperm(n, generator=rng) % len(pairs)]
    test = (torch.arange(K)[None, :, None] == hidden[:, None]).any(-1)
    train = torch.arange(K).expand(n, K)[~test].reshape(n, 6)
    # In every block of six the agent tries every practiced phrase once.
    order = torch.rand(n, 8, 6, generator=rng).argsort(2).flatten(1)
    prompts = train.gather(1, order)
    forced = torch.randint(K, prompts.shape, generator=rng)
    if split == "random":
        # Exclude accidental decomposable dictionaries in this control.
        mapping = torch.rand(n, K, generator=rng).argsort(1)
        while True:
            valid = (mapping[:, None] == SPLITS["all"]).all(-1).any(-1)
            if not valid.any():
                break
            mapping[valid] = torch.rand(int(valid.sum()), K, generator=rng).argsort(1)
    else:
        pool = SPLITS[split]
        mapping = pool[torch.randperm(n, generator=rng) % len(pool)]
    return dict(prompts=prompts, held=test, mapping=mapping, random=forced)


class Context:
    def __init__(self, model, n):
        self.model = model
        self.n = n
        self.rows = torch.arange(n)
        if isinstance(model, Update):
            self.state = model.initial(n)
        elif isinstance(model, Text):
            self.out, self.cache = model(torch.full((n, 1), VOCAB))
        elif model == "posterior":
            self.allowed = torch.ones(n, 48, dtype=torch.bool)

    def propose(self):
        """All eight hypothetical prompts, before seeing the reward."""
        model = self.model
        if isinstance(model, Text):
            logits = self.out.reshape(self.n, K, K, 2)
            return (logits[..., 0] - logits[..., 1]).argmax(-1)
        if isinstance(model, Update):
            if model.mode == "flat":
                return self.state[0].argmax(-1)
            bank, switch = self.state
            # Maximizes the joint by maximizing each factor independently.
            return (4 * bank.argmax(-1)[:, :, None] + switch.argmax(-1)[:, None, :]).flatten(1)
        if model == "posterior":
            all_votes = (SPLITS["all"][:, :, None] == torch.arange(K)).float()
            counts = self.allowed.float() @ all_votes.reshape(48, K * K)
            return counts.view(-1, K, K).argmax(2)
        if model == "first":
            return torch.zeros(self.n, K, dtype=torch.long)
        raise ValueError(model)

    def observe(self, word, act, y):
        net = self.model
        if isinstance(net, Text):
            self.out, self.cache = net(symbol(word, act, y)[:, None], self.cache)
        elif isinstance(net, Update):
            self.state = net.step(self.state, word, act, y)
        elif net == "posterior":
            could_be = (SPLITS["all"].T[word] == act[:, None]) == y[:, None]
            self.allowed &= could_be
            self.allowed = torch.where(self.allowed.any(1, keepdim=True), self.allowed, could_be)


@torch.inference_mode()
def play(net, worlds, force=False):
    prompts, held, mapping = (worlds[k] for k in ("prompts", "held", "mapping"))
    n, t = prompts.shape
    interpreter = Context(net, n)
    rows = torch.arange(n)
    probes = {}
    hits = []
    for i in range(t):
        w = prompts[:, i]
        choice = worlds["random"][:, i] if force else interpreter.propose()[rows, w]
        y = choice == mapping[rows, w]
        interpreter.observe(w, choice, y)
        hits.append(y)
        if i + 1 in STEPS:
            match = interpreter.propose() == mapping
            novel = match[held].reshape(n, 2)
            probes[i + 1] = dict(
                withheld=novel.double().mean().item(),
                both=novel.all(1).double().mean().item(),
                practiced=match[~held].double().mean().item(),
                perfect=match.all(1).double().mean().item(),
            )
    trial = torch.stack(hits, 1).double()
    return dict(rate=trial.mean().item(), last8=trial[:, -8:].mean().item(), probes=probes)


def setup(name, s):
    if name in ("posterior", "first"):
        return name
    if name == "transfer":
        net = Update("split")
        net.load_state_dict(load_writer("error", s, True).state_dict())
        return net.eval()
    return load(name, s)


def run(names, seeds, n):
    start = monotonic()
    tasks = {key: scenarios(n, key) for key in CASES}
    rows = []
    for name in ("posterior", "first", *names):
        for s in [None] if name in ("posterior", "first") else seeds:
            net = setup(name, s)
            row = {key: play(net, data) for key, data in tasks.items()}
            row["explore"] = play(net, tasks["novel"], True)
            params = 0 if s is None else sum(p.numel() for p in net.parameters())
            row.update(name=name, seed=s, parameters=params)
            rows.append(row)
            print(
                name,
                s,
                *(round(row[k]["probes"][48]["withheld"], 4) for k in (*CASES, "explore")),
                round(monotonic() - start, 2),
                flush=True,
            )
    return dict(count=n, rows=rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=480)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--models", nargs="+", default=("transfer",) + WRITERS + DECODERS)
    p.add_argument("--output", default="results.json")
    args = p.parse_args()
    out = run(args.models, args.seeds, args.n)
    (ROOT / args.output).write_text(json.dumps(out, indent=2) + "\n")
