"""Train outcome predictors that can use the order of observations."""

import json
import math
import time
from argparse import ArgumentParser

import torch
from torch import nn
from torch.nn import functional as F

from lexicon.models import BATCH, EYE, LENGTH, ROOT, SPLITS, STEPS, YES, K, Memory
from lexicon.models import create as previous
from lexicon.models import load as pretrained

HAZARD = 0.06
CHANGES = ("pair", "error", "age", "mem4x8", "out64")
NEW = CHANGES[:3]
RUNS = tuple((name, drift) for name in CHANGES for drift in (False, True))
BOUND = 8.0


def generate(rng, shifts, drift, n=BATCH, t=LENGTH):
    """Random decisions preserve the distribution of words after each change."""
    pool = SPLITS["seen"]
    idx = torch.randint(len(pool), (n,), generator=rng)
    words, choices = torch.randint(K, (2, n, t), generator=rng)
    if drift:
        redraw = torch.rand(n, t, generator=shifts) < HAZARD
        redraw[:, 0] = True
        pick = torch.randint(len(pool), (n, t), generator=shifts)
        pick[:, 0] = idx
        recent = torch.where(redraw, torch.arange(t), 0).cummax(1).values
        truth = pool[pick.gather(1, recent), words]
    else:
        truth = pool[idx].gather(1, words)
    return torch.stack([words, K + choices, YES + (choices != truth).long()], -1)


class Age(Memory):
    """Separate learnable exponential discount for each attention head."""

    def __init__(self):
        super().__init__(4, 8)
        self.decay = nn.Parameter(torch.full((self.heads,), -2.5))

    def retrieve(self, queries, events, mask=None):
        q = self.project(self.query(EYE[queries].sum(-2)[..., : 2 * K]))
        k = self.project(self.key(EYE[events].sum(-2)))
        v = F.linear(EYE[events[:, :, 2]][..., 2 * K :], self.value).transpose(1, 2)
        raw = q @ k.transpose(-1, -2) / math.sqrt(self.width)
        # A constant independent of the query is needed at inference.
        # Zero is the implicit weight of the always-present null logit.
        times = torch.arange(len(events[0]))
        now = times[:, None] if mask is not None else times.numel()
        lag = now - times[None, :]
        logits = raw - F.softplus(self.decay)[:, None, None] * lag
        if mask is not None:
            logits = logits.masked_fill(mask, -torch.inf)
        p = F.pad(logits, (1, 0)).softmax(-1)[..., 1:]
        return self.prior + (p @ v.unsqueeze(-1)).squeeze(-1).sum(1)


def address(w, a, k):
    """Same-word and same-action flags for each cell of an associative array."""
    idx = torch.arange(k)
    return 2 * (idx == w[..., None])[..., None] + (idx == a[..., None])[..., None, :]


class Pair(nn.Module):
    """Single bounded scalar per candidate association. No stored event log."""

    def __init__(self, adaptive):
        super().__init__()
        self.prior = nn.Parameter(torch.zeros(()))
        self.table = nn.Parameter(0.15 * torch.randn(8, 3 if adaptive else 2))
        self.adaptive = adaptive

    def start(self, n, k):
        return self.prior.clamp(-BOUND, BOUND).expand(n, k, k)

    def transform(self, old, params, error):
        target = BOUND * params[..., 0].tanh()
        logit = params[..., 1]
        if self.adaptive:
            logit = logit + params[..., 2] * error[..., None, None]
        return old + logit.sigmoid() * (target - old)

    def update(self, old, w, a, y):
        n, k = old.shape[:2]
        idx = 4 * y[:, None, None].long() + address(w, a, k)
        unanticipated = (old[torch.arange(n), w, a].sigmoid() - y.float()).abs()
        return self.transform(old, self.table[idx], unanticipated)

    def predict(self, events):
        n, t = events.shape[:2]
        w, a, y = events.transpose(0, 1).unbind(-1)
        a = a - K
        y = (y == YES).long()
        state = self.start(n, K)
        # Precompute all address comparisons in parallel. Only a completed
        # observation may be used to predict the next response.
        idx = address(w, a, K) + 4 * y[..., None, None]
        params = self.table[idx]
        result = []
        rows = torch.arange(n)
        for j in range(t):
            score = state[rows, w[j], a[j]]
            result.append(score)
            if j + 1 < t:
                err = (score.sigmoid() - y[j]).abs()
                state = self.transform(state, params[j], err)
        return torch.stack(result, 1)

    def loss(self, events):
        label = (events[:, :, 2] == YES).float()
        return F.binary_cross_entropy_with_logits(self.predict(events), label)


def create(name):
    if name == "age":
        return Age()
    if name in ("pair", "error"):
        return Pair(name == "error")
    return previous(name)


def checkpoint(name, seed, drift):
    return ROOT / "weights" / f"{name}-{'drift' if drift else 'fixed'}-{seed}.pt"


def load(name, seed, drift):
    if not drift and name not in NEW:
        return pretrained(name, seed)
    net = create(name)
    weights = torch.load(checkpoint(name, seed, drift), map_location="cpu", weights_only=True)
    net.load_state_dict(weights)
    return net.eval()


def train(name, seed, drift, steps=STEPS):
    torch.manual_seed(87091 + seed)
    net = create(name)
    rng = torch.Generator().manual_seed(98434 + seed)
    shift = torch.Generator().manual_seed(557694 + seed)
    lr = 0.035 if isinstance(net, Pair) else 0.045 if isinstance(net, Memory) else 0.50 / 64
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0005)
    curve = []
    for i in range(steps):
        if i in (int(steps * 0.7), int(steps * 0.9)):
            opt.param_groups[0]["lr"] *= 0.25
        batch = generate(rng, shift, drift)
        loss = net.loss(batch)
        if not i or (i + 1) % 200 == 0:
            curve.append([i + 1, float(loss.detach())])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    return net.eval(), curve


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=range(5))
    parser.add_argument("--models", choices=CHANGES, nargs="+", default=CHANGES)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker", type=int, default=0)
    args = parser.parse_args()
    (ROOT / "weights").mkdir(exist_ok=True)
    jobs = [
        (s, name, d)
        for s in args.seeds
        for name, d in RUNS
        if name in args.models and (d or name in NEW)
    ]
    start = time.monotonic()
    for s, name, d in jobs[args.worker :: args.workers]:
        path = checkpoint(name, s, d)
        if path.exists():
            continue
        net, curve = train(name, s, d)
        path.with_suffix(".json").write_text(json.dumps(curve) + "\n")
        temp = path.with_suffix(".pending")
        torch.save(net.state_dict(), temp)
        temp.replace(path)
        print(
            s,
            name,
            d,
            sum(p.numel() for p in net.parameters()),
            round(curve[-1][-1], 5),
            round(time.monotonic() - start, 1),
            flush=True,
        )
