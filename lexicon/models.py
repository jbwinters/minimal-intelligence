"""Causal models of a shuffled four-word world. Only logged tokens are targets."""

import argparse
import json
import time
from itertools import permutations
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
K = 4
YES = 2 * K
NO = YES + 1
VOCAB = NO + 1
EYE = torch.eye(VOCAB)
Dictionaries = list(permutations(range(K)))
RESERVED = [tuple((w + j) % K for w in range(K)) for j in range(K)]
TRAIN = [p for p in Dictionaries if p not in RESERVED]
SPLITS = {
    "seen": torch.tensor(TRAIN),
    "novel": torch.tensor(RESERVED),
    "all": torch.tensor(Dictionaries),
}
WIDTHS = (2, 4, 8, 16, 32, 64)
HEADS = ((1, 1), (1, 2), (1, 3), (1, 4), (1, 8), (2, 2), (2, 4), (4, 4), (4, 8))
STEPS = 3200
BATCH = 64
LENGTH = 24


def logs(rng, n=BATCH, t=LENGTH, split="seen"):
    pool = SPLITS[split]
    dictionary = pool[torch.randint(len(pool), (n,), generator=rng)]
    words, choices = torch.randint(K, (2, n, t), generator=rng)
    feedback = torch.where(choices == dictionary.gather(1, words), YES, NO)
    return torch.stack([words, K + choices, feedback], -1)


class NextToken(nn.Module):
    def __init__(self, width, only_feedback=False):
        super().__init__()
        self.gru = nn.GRU(VOCAB, width, batch_first=True)
        self.readout = nn.Linear(width, 2 if only_feedback else VOCAB)
        self.only_feedback = only_feedback

    def forward(self, tokens, h=None):
        seq, h = self.gru(EYE[tokens], h)
        return self.readout(seq), h

    def loss(self, events):
        x = events.flatten(1)
        logits, _ = self(x[:, :-1])
        if self.only_feedback:
            return F.cross_entropy(logits[:, 1::3].flatten(0, 1), x[:, 2::3].flatten() - YES)
        return F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten())

    def predict(self, events):
        logits, _ = self(events.flatten(1))
        return logits[:, 1::3, -2] - logits[:, 1::3, -1]


class Memory(nn.Module):
    """Single layer of causal attention, with scalar values for each head.

    Queries contain only the present word and candidate action. Keys are past
    event triples. An always-available empty memory has logit and value zero.
    """

    def __init__(self, heads, width):
        super().__init__()
        self.heads = heads
        self.width = width
        self.query = nn.Linear(2 * K, heads * width, bias=False)
        self.key = nn.Linear(VOCAB, heads * width, bias=False)
        self.value = nn.Parameter(torch.randn(heads, 2) * 0.2)
        self.prior = nn.Parameter(torch.zeros(()))

    def project(self, x):
        return x.unflatten(-1, (self.heads, self.width)).transpose(1, 2)

    def retrieve(self, queries, events, mask=None):
        # queries [batch,q,2], events [batch,t,3]
        q = self.project(self.query(EYE[queries].sum(-2)[..., : 2 * K]))
        k = self.project(self.key(EYE[events].sum(-2)))
        values = F.linear(EYE[events[:, :, 2]][..., 2 * K :], self.value).transpose(1, 2)
        attn = q @ k.transpose(-1, -2) / (self.width**0.5)
        if mask is not None:
            attn = attn.masked_fill(mask, -torch.inf)
        prob = F.pad(attn, (1, 0)).softmax(-1)[..., 1:]
        return self.prior + (prob @ values.unsqueeze(-1)).squeeze(-1).sum(1)

    def predict(self, events):
        t = events.shape[1]
        mask = torch.ones(t, t, dtype=torch.bool).triu()
        return self.retrieve(events[:, :, :2], events, mask)

    def loss(self, events):
        return F.binary_cross_entropy_with_logits(
            self.predict(events), (events[:, :, 2] == YES).float()
        )


def create(name):
    if name.startswith("mem"):
        h, d = map(int, name[3:].split("x"))
        return Memory(h, d)
    if name.startswith("gru") or name.startswith("out"):
        return NextToken(int(name[3:]), name.startswith("out"))
    raise ValueError(name)


def names():
    return (
        [f"mem{h}x{d}" for h, d in HEADS]
        + [f"gru{w}" for w in WIDTHS]
        + [f"out{w}" for w in (4, 16, 64)]
    )


def checkpoint(name, seed):
    return ROOT / "weights" / f"{name}-{seed}.pt"


def load(name, seed):
    net = create(name)
    net.load_state_dict(torch.load(checkpoint(name, seed), map_location="cpu", weights_only=True))
    return net.eval()


def train(name, seed):
    torch.manual_seed(87091 + seed)
    net = create(name)
    rng = torch.Generator().manual_seed(98434 + seed)
    lr = 0.045 if isinstance(net, Memory) else min(0.025, 0.50 / net.gru.hidden_size)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0005)
    curve = []
    for i in range(STEPS):
        if i in (int(STEPS * 0.7), int(STEPS * 0.9)):
            opt.param_groups[0]["lr"] *= 0.25
        batch = logs(rng)
        loss = net.loss(batch)
        if i == 0 or (i + 1) % 200 == 0:
            curve.append([i + 1, float(loss.detach())])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    return net.eval(), curve


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=range(5))
    p.add_argument("--models", nargs="+", default=names())
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    (ROOT / "weights").mkdir(exist_ok=True)
    start = time.monotonic()
    jobs = [(name, seed) for seed in args.seeds for name in args.models]
    for name, seed in jobs[args.worker :: args.workers]:
        path = checkpoint(name, seed)
        if path.exists():
            continue
        net, curve = train(name, seed)
        path.with_suffix(".json").write_text(json.dumps(curve) + "\n")
        temp = path.with_suffix(".pending")
        torch.save(net.state_dict(), temp)
        temp.replace(path)
        print(
            name,
            seed,
            sum(p.numel() for p in net.parameters()),
            round(curve[-1][-1], 6),
            round(time.monotonic() - start, 1),
            flush=True,
        )
