"""Two-word commands, a single binary acknowledgement and no naming examples."""

import json
import math
from argparse import ArgumentParser
from itertools import permutations
from pathlib import Path
from time import monotonic

import torch
from torch import nn
from torch.nn import functional as F

from decoder.model import Decoder
from lexicon.revise import BOUND, address

ROOT = Path(__file__).resolve().parent
K, VOCAB = 8, 128
STEPS = 3200
TABLES = [
    tuple(4 * (i // 4 ^ flip) + p[i % 4] for i in range(K))
    for flip in range(2)
    for p in permutations(range(4))
]
NOVEL = [
    tuple(4 * (i // 4 ^ flip) + (i + j) % 4 for i in range(K))
    for flip in range(2)
    for j in range(4)
]
TRAIN = [d for d in TABLES if d not in NOVEL]
SPLITS = {key: torch.tensor(v) for key, v in zip(("novel", "train", "all"), (NOVEL, TRAIN, TABLES))}
SEEDS = tuple(range(5))
DECODERS = tuple(f"{mode}{width}" for width in (8, 16, 32) for mode in ("opaque", "parts"))
WRITERS = ("flat", "split", "credit")


def logs(rng, n=64, t=48):
    mapping = SPLITS["train"][torch.randint(40, (n,), generator=rng)]
    words, choices = torch.randint(8, (2, n, t), generator=rng)
    correct = choices == mapping.gather(1, words)
    return words, choices, correct


def symbol(w, a, hit):
    return 2 * (8 * w + a) + (~hit).long()


class Parts(nn.Module):
    def __init__(self, d):
        super().__init__()
        # 2+4 words, 2+4 action labels, two outcomes, one start marker.
        self.embedding = nn.Embedding(15, d)
        code = torch.arange(128)
        ids = torch.stack(
            [
                code // 64,
                (code // 16) % 4 + 2,
                (code // 8) % 2 + 6,
                (code // 2) % 4 + 8,
                code % 2 + 12,
            ],
            1,
        )
        self.register_buffer("ids", torch.cat([ids, torch.full((1, 5), 14)]), persistent=False)

    def forward(self, x):
        return self.embedding(self.ids[x]).sum(-2) / math.sqrt(5)


class Text(Decoder):
    def __init__(self, d, parts):
        super().__init__("phrase", d, vocab=VOCAB)
        if parts:
            self.embed = Parts(d)

    def loss(self, events):
        y = symbol(*events)
        x = F.pad(y[:, :-1], (1, 0), value=VOCAB)
        return F.cross_entropy(self(x)[0].flatten(0, 1), y.flatten())


def components(x):
    return x // 4, x % 4


class Update(nn.Module):
    """One interpolation network shared by both matrices. Only full feedback."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.sizes = (8,) if mode == "flat" else (2, 4)
        self.prior = nn.Parameter(torch.zeros(()))
        self.table = nn.Parameter(0.15 * torch.randn(8, 4 if mode == "credit" else 3))

    def initial(self, n):
        return [self.prior.clamp(-BOUND, BOUND).expand(n, k, k) for k in self.sizes]

    def parts(self, x):
        return [x] if self.mode == "flat" else components(x)

    def advance(self, states, chosen, hit, values):
        # Read both predictions before updating either. Neither side is told
        # whether it was individually correct.
        updated = []
        for i, (old, v) in enumerate(zip(states, values)):
            target = BOUND * v[..., 0].tanh()
            error = (hit.float() - chosen[i].sigmoid()).abs()
            gate = v[..., 1] + v[..., 2] * error[:, None, None]
            if self.mode == "credit":
                gate = gate + v[..., 3] * chosen[1 - i].sigmoid()[:, None, None]
            updated.append(old + gate.sigmoid() * (target - old))
        return updated

    def step(self, states, w, a, y):
        pairs = list(zip(self.parts(w), self.parts(a), self.sizes))
        rows = torch.arange(len(w))
        chosen = [old[rows, word, act] for old, (word, act, _) in zip(states, pairs)]
        values = [
            self.table[address(word, act, k) + 4 * y[:, None, None]] for word, act, k in pairs
        ]
        return self.advance(states, chosen, y, values)

    def forecasts(self, events):
        w, a, y = [e.T for e in events]
        t, n = w.shape
        rows = torch.arange(n)
        states = self.initial(n)
        pairs = list(zip(self.parts(w), self.parts(a), self.sizes))
        params = [
            self.table[address(word, act, k) + 4 * y[..., None, None]] for word, act, k in pairs
        ]
        forecasts = []
        for j in range(t):
            selected = [h[rows, word[j], act[j]] for h, (word, act, k) in zip(states, pairs)]
            forecasts.append(torch.stack(selected, -1))
            if j < t - 1:
                states = self.advance(states, selected, y[j], [v[j] for v in params])
        return torch.stack(forecasts, 1).sigmoid().prod(-1)

    def loss(self, events):
        return F.binary_cross_entropy(self.forecasts(events), events[2].float())


def create(name):
    if name in WRITERS:
        return Update(name)
    if name in DECODERS:
        return Text(
            int(name[5:] if name.startswith("parts") else name[6:]), name.startswith("parts")
        )
    raise ValueError(name)


def path_for(name, seed):
    return ROOT / "weights" / f"{name}-{seed}.pt"


def load(name, seed):
    net = create(name)
    net.load_state_dict(torch.load(path_for(name, seed), weights_only=True, map_location="cpu"))
    return net.eval()


def train(name, seed):
    torch.manual_seed(791345 + seed)
    rng = torch.Generator().manual_seed(837213 + seed)
    net = create(name)
    text = isinstance(net, Text)
    base = 0.012 * math.sqrt(8 / net.d) if text else 0.035
    opt = torch.optim.AdamW(
        net.parameters(), lr=base, weight_decay=0.001, betas=(0.9, 0.98 if text else 0.999)
    )
    recent, curve = 0.0, []
    for i in range(STEPS):
        step = max(0.0, (i / STEPS - 0.6) / 0.4)
        rate = min(1.0, (i + 1) / 100) if text else 1.0
        opt.param_groups[0]["lr"] = base * rate * (0.55 + 0.45 * math.cos(math.pi * step))
        loss = net.loss(logs(rng))
        recent += float(loss.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if (i + 1) % 100 == 0:
            curve.append([i + 1, recent / 100])
            recent = 0.0
    return net, curve


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--models", nargs="+", default=WRITERS + DECODERS)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = p.parse_args()
    (ROOT / "weights").mkdir(exist_ok=True)
    start = monotonic()
    jobs = [(name, s) for s in args.seeds for name in args.models]
    for name, s in jobs[args.worker :: args.workers]:
        path = path_for(name, s)
        if path.exists():
            continue
        net, losses = train(name, s)
        path.with_suffix(".json").write_text(json.dumps(losses) + "\n")
        temp = path.with_suffix(".pending")
        torch.save(net.state_dict(), temp)
        temp.replace(path)
        print(
            name,
            s,
            sum(p.numel() for p in net.parameters()),
            round(losses[-1][-1], 5),
            round(monotonic() - start, 1),
            flush=True,
        )
