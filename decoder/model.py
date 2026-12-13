"""One small decoder, three invertible tokenizations, full next-token cross entropy."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from lexicon.models import BATCH, LENGTH, STEPS, YES, K
from lexicon.revise import generate

ROOT = Path(__file__).resolve().parent
VOCABS = {"stream": 10, "query": 18, "event": 32}
WIDTHS = (4, 8, 16, 32)
HEADS, BLOCKS = 2, 2
SEEDS = tuple(range(5))


def encode(events, mode):
    if mode == "stream":
        return events.flatten(1)
    w, a, y = events.unbind(-1)
    key = K * w + (a - K)
    if mode == "query":
        return torch.stack([key, 16 + y - YES], -1).flatten(1)
    if mode == "event":
        return 2 * key + (y - YES)
    raise ValueError(mode)


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.project = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, cos, sin, past):
        n, t, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(n, t, 3, HEADS, d // HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        def rotate(x):
            lo, hi = x.chunk(2, dim=-1)
            return torch.cat([lo * cos - hi * sin, hi * cos + lo * sin], dim=-1)

        q, k = rotate(q), rotate(k)
        if past is not None:
            # Incremental mode appends exactly one token, never an unmasked suffix.
            if t != 1:
                raise ValueError("cached forward requires just one new token")
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
        x = x + self.project(y.transpose(1, 2).reshape(n, t, d))
        return x + self.ff(self.norm2(x)), (k, v)


class Decoder(nn.Module):
    def __init__(self, mode, d, vocab=None):
        super().__init__()
        if d % (2 * HEADS):
            raise ValueError("width must contain rotary pairs per head")
        self.mode, self.d = mode, d
        self.vocab = VOCABS[mode] if vocab is None else vocab
        self.embed = nn.Embedding(self.vocab + 1, d)
        self.blocks = nn.ModuleList([Block(d) for _ in range(BLOCKS)])
        self.final = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, self.vocab))
        positions = torch.arange(512)[:, None]
        per = d // HEADS
        theta = positions * 10000 ** (-torch.arange(0, per, 2).float() / per)
        self.register_buffer("cos", theta.cos(), persistent=False)
        self.register_buffer("sin", theta.sin(), persistent=False)

    def forward(self, x, cache=None):
        first = 0 if cache is None else cache[0][0].shape[2]
        seg = slice(first, first + x.shape[1])
        h = self.embed(x)
        result = []
        for i, layer in enumerate(self.blocks):
            h, kv = layer(h, self.cos[seg], self.sin[seg], None if cache is None else cache[i])
            result.append(kv)
        return self.final(h), result

    def teacher(self, events):
        y = encode(events, self.mode)
        x = F.pad(y[:, :-1], (1, 0), value=self.vocab)
        return self(x)[0], y

    def loss(self, events):
        pred, y = self.teacher(events)
        return F.cross_entropy(pred.flatten(0, 1), y.flatten())

    def count(self):
        return sum(p.numel() for p in self.parameters())


def path_for(mode, d, seed, drift):
    return ROOT / "weights" / f"{mode}-{d}-{seed}-{'drift' if drift else 'fixed'}.pt"


def load(mode, d, seed, drift=False):
    net = Decoder(mode, d)
    state = torch.load(path_for(mode, d, seed, drift), map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    return net.eval()


def train(mode, d, seed, drift, steps=STEPS, batch=BATCH):
    torch.manual_seed(67842 + seed)
    rng = torch.Generator().manual_seed(98434 + seed)
    shifts = torch.Generator().manual_seed(557694 + seed)
    net = Decoder(mode, d)
    base = 0.012 * math.sqrt(8 / d)
    opt = torch.optim.AdamW(net.parameters(), lr=base, weight_decay=0.001, betas=(0.9, 0.98))
    curve = []
    smooth = 0.0
    for i in range(steps):
        warm = min(1.0, (i + 1) / 100)
        decay = max(0.0, (i / steps - 0.6) / 0.4)
        opt.param_groups[0]["lr"] = base * warm * (0.55 + 0.45 * math.cos(decay * math.pi))
        events = generate(rng, shifts, drift, n=batch, t=LENGTH)
        loss = net.loss(events)
        smooth += loss.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if (i + 1) % 100 == 0 or i + 1 == steps:
            curve.append([i + 1, smooth / (i % 100 + 1)])
            smooth = 0.0
    return net.eval(), curve


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--widths", type=int, nargs="+", default=WIDTHS)
    p.add_argument("--modes", nargs="+", choices=VOCABS, default=list(VOCABS))
    p.add_argument("--drift", action="store_true")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    (ROOT / "weights").mkdir(exist_ok=True)
    start = time.monotonic()
    # Interleave widths, seeds and token formats. Keep all checkpoints.
    jobs = [(m, d, s) for s in args.seeds for d in args.widths for m in args.modes]
    for mode, d, seed in jobs[args.worker :: args.workers]:
        path = path_for(mode, d, seed, args.drift)
        if path.exists():
            continue
        net, curve = train(mode, d, seed, args.drift)
        path.with_suffix(".json").write_text(json.dumps(curve) + "\n")
        temp = path.with_suffix(".pending")
        torch.save(net.state_dict(), temp)
        temp.replace(path)
        print(
            mode,
            d,
            seed,
            net.count(),
            round(curve[-1][-1], 5),
            round(time.monotonic() - start, 1),
            flush=True,
        )
