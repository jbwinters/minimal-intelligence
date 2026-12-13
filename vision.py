"""Learn which image matches a spoken label. No maze, position or color inputs."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
NOISE = {"clean": 0.0, "noisy": 0.08}


class Comparator(nn.Module):
    """Shared function of two aligned intensities. Pool over any patch size."""

    def __init__(self, width=4):
        super().__init__()
        self.pixel = nn.Sequential(nn.Linear(2, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, x, y):
        pairs = torch.stack(torch.broadcast_tensors(x, y), dim=-1)
        return self.pixel(pairs).squeeze(-1).sum(-1)


def lesson(batch, rate, rng):
    """Four randomly named 4x4 patterns. Identify a query, or report no match."""

    def rand(*shape):
        return torch.rand(*shape, generator=rng)

    # Even parity leaves the entire odd-parity half for evaluation.
    raw = torch.randint(2, (batch, 5, 15), generator=rng)
    raw = torch.cat([raw, raw.sum(-1, keepdim=True) % 2], -1)
    # Sometimes include an absent query just two pixels away from a lesson.
    bits = rand(batch, 16).topk(2, -1).indices
    near = raw[:, 0].clone()
    near.scatter_(1, bits, 1 - near.gather(1, bits))
    raw[:, 4] = torch.where((rand(batch, 1) < 0.5), near, raw[:, 4])
    raw = raw.float() * 2 - 1
    # Rare collisions of independently sampled examples are left ambiguous.
    target = torch.randint(5, (batch,), generator=rng)
    query = raw[torch.arange(batch), target]
    samples = torch.cat([raw[:, :4], query[:, None]], 1)
    if rate:
        samples *= torch.where(rand(*samples.shape) < rate, -1.0, 1.0)
    return samples[:, :4], samples[:, 4:], target


def train(seed, kind, width=4, steps=1600):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(1100 + seed)
    model = Comparator(width)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.035)
    for _ in range(steps):
        keys, query, label = lesson(96, NOISE[kind], rng)
        scores = model(keys, query)
        # Zero is the logit for 'none of the four'. No correspondence labels
        # for individual pixels and no target distance function.
        loss = F.cross_entropy(F.pad(scores, (0, 1)), label)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


def filename(seed, kind, width):
    return ROOT / "models" / f"vision-{kind}-w{width}-s{seed}.pt"


def load(seed, kind, width=4):
    model = Comparator(width)
    model.load_state_dict(
        torch.load(filename(seed, kind, width), weights_only=True, map_location="cpu")
    )
    return model.eval()


@torch.no_grad()
def lookup(model):
    """Exact four elementary scores for binary input pairs, used for evaluation."""
    signs = torch.tensor([-1.0, 1.0])
    return model(signs[:, None, None], signs[None, :, None])


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--widths", type=int, nargs="+", default=[4, 2, 1])
    args = p.parse_args()
    for seed in args.seeds:
        for width in args.widths:
            for kind in NOISE:
                net = train(seed, kind, width)
                dest = filename(seed, kind, width)
                dest.parent.mkdir(exist_ok=True)
                torch.save(net.state_dict(), dest)
                print(dest.name, lookup(net).flatten().tolist(), flush=True)
