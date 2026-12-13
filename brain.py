"""Train a shared, event-driven memory cell. No maps or routes in training."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
COLORS = "blue orange lime violet rose cyan gold slate".split()
WORDS = "dax mip wug fep zub tov kig ral".split()
V = len(WORDS)
# Pointing at an object addresses a row. Hearing a word updates every row.
NAME, HEAR = 0, V
YES, NO, ENTER, OTHER = range(2 * V, 2 * V + 4)
EVENTS = OTHER + 1
FLOOR, SWITCH, DOOR = range(3)
USE, PROBE, EXPLORE, IGNORE = range(4)
UNKNOWN, WORKS, FAILS = range(3)
TILES = torch.tensor(
    [
        [int(k == j) for j in range(3)] + [visited, opened]
        for k in range(3)
        for visited in range(2)
        for opened in range(2)
    ],
    dtype=torch.float32,
)


class Brain(nn.Module):
    """One set of weights for every color, map, role, word and time step."""

    def __init__(self, width):
        super().__init__()
        self.cell = nn.GRU(EVENTS, width, batch_first=True)
        self.voice = nn.Linear(width, V + 1)  # last class means silence
        self.effect = nn.Linear(width, 3)  # unknown, opens, stays closed
        self.policy = nn.Sequential(nn.Linear(width + 6, width), nn.Tanh(), nn.Linear(width, 4))

    def read(self, state, tiles, confidence):
        # Only switches have a color. Floor and door use a blank color state.
        x = torch.cat([state * tiles[..., 1:2], tiles, confidence[..., None]], -1)
        return self.policy(x)

    def forward(self, events):
        x = F.one_hot(events, EVENTS).float()
        return self.cell(x)[0]


def lessons(size, length, rng, varied=False):
    """Local supervised histories. Joint layouts/lexicons never enter this generator."""

    def draw(n, *shape):
        return torch.randint(n, shape or (size,), generator=rng)

    word = draw(V)
    evidence = torch.stack(
        [
            word,
            HEAR + word,
            HEAR + (word + 1 + draw(V - 1)) % V,
            word * 0 + YES,
            word * 0 + NO,
            word * 0 + ENTER,
            word * 0 + OTHER,
        ],
        1,
    )
    # By default three short regions. The varied curriculum includes long runs
    # of unrelated feedback and irregular gaps between new rooms.
    # A new room clears failed trials. Retain the last working hypothesis until
    # contradicted. A word uttered by the other agent nominates one hypothesis.
    events = [word]
    states = [torch.zeros_like(word)]
    for t in range(1, length):
        if varied:
            event = evidence.gather(1, (1 + draw(5))[:, None]).squeeze(1)
            event = torch.where(draw(10) < 6, OTHER, event)
        elif t % 4 == 0:
            event = torch.full_like(word, ENTER)
        else:
            event = evidence.gather(1, (1 + draw(4))[:, None]).squeeze(1)
            event = torch.where(draw(10) < 4, OTHER, event)
        state = states[-1]
        state = torch.where(event == ENTER, (state == WORKS).long(), state)
        state = torch.where(event < YES, (event == HEAR + word).long(), state)
        state = torch.where(event == YES, WORKS, state)
        state = torch.where(event == NO, FAILS, state)
        states.append(state)
        events.append(event)
    state = torch.stack(states, 1)
    events = torch.stack(events, 1)
    speech = torch.where(state == WORKS, word[:, None], V)
    # Oversample closed switches. The controller sees tile kind + two flags.
    idx = draw(len(TILES), size, length)
    idx = torch.where(draw(2, size, length).bool(), idx, 4 + 2 * (idx % 2))
    tiles = TILES[idx]
    kind, visited, opened = idx // 4, idx % 4 >= 2, idx % 2 == 1
    priority = torch.where(visited, IGNORE, EXPLORE)
    live = (kind == SWITCH) & ~opened
    # Pair each history with one competitor. At inference any number of rows
    # can compete. An unseen preferred color should preempt speculative tests.
    priority = torch.where(live & (state == UNKNOWN) & (state.roll(1, 0) != WORKS), PROBE, priority)
    priority = torch.where((live & (state == WORKS)) | ((kind == DOOR) & opened), USE, priority)
    return events, tiles, state, speech, priority


def train(width, seed, steps=1800, verbose=False, varied=False):
    torch.manual_seed(seed)
    model = Brain(width)
    # Every size sees the same examples for a given seed.
    rng = torch.Generator().manual_seed(1024 + seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=min(0.015, 0.6 / width))
    for step in range(steps):
        if step == int(steps * 0.85):
            optimizer.param_groups[0]["lr"] *= 0.25
        events, tiles, state, words, priority = lessons(96, 12, rng, varied)
        hidden = model(events)
        effects = model.effect(hidden)
        confidence = effects.softmax(-1)[..., WORKS]
        pooled = torch.maximum(confidence, confidence.roll(1, 0))
        outputs = [effects, model.voice(hidden), model.read(hidden, tiles, pooled)]
        labels = [state, words, priority]
        losses = [F.cross_entropy(a.flatten(0, 1), b.flatten()) for a, b in zip(outputs, labels)]
        optimizer.zero_grad(set_to_none=True)
        sum(losses).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        if verbose and (step + 1) % 300 == 0:
            acc = [
                round((a.argmax(-1) == b).float().mean().item(), 4) for a, b in zip(outputs, labels)
            ]
            print(width, seed, step + 1, acc, flush=True)
    return model.eval()


def parameters(model):
    return sum(p.numel() for p in model.parameters())


def checkpoint(width, seed, steps, varied=False):
    prefix = "varied-" if varied else ""
    return ROOT / "models" / f"{prefix}w{width}-s{seed}-t{steps}.pt"


def load(width, seed, steps=1800, varied=False):
    model = Brain(width)
    model.load_state_dict(
        torch.load(checkpoint(width, seed, steps, varied), map_location="cpu", weights_only=True)
    )
    return model.eval()


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=int, nargs="+", default=[148, 32, 16, 8, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--varied", action="store_true")
    opts = parser.parse_args()
    for seed in opts.seeds:
        for width in opts.widths:
            model = train(width, seed, opts.steps, opts.verbose, opts.varied)
            dest = checkpoint(width, seed, opts.steps, opts.varied)
            dest.parent.mkdir(exist_ok=True)
            torch.save(model.state_dict(), dest)
            print(dest.name, parameters(model), "parameters", flush=True)
