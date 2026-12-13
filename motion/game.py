"""One local actor for exploration, remembering, reporting, listening and revision."""

from dataclasses import dataclass
from random import Random

import numpy as np

from motion.native import kernel
from motion.walk import KINDS, dim

META = 9
CONTROL = ("normal", "silence", "stale", "forget", "ignore", "invert")
STAGES = ("scout", "listener", "same", "changed", "corrected")
FIELDS = ("escaped", "opened", "steps", "presses", "first", "hit_time", "packet")


def size(bits):
    return dim(bits) + 12 + bits


@dataclass
class Game:
    rooms: tuple
    images: tuple
    first: int
    second: int
    width: int
    starts: tuple
    budget: int


def game(
    seed,
    side=15,
    count=8,
    width=16,
    noise=0.0,
    family="original",
    budget=8,
    train=False,
    fixed=None,
):
    """Generate four mazes and two potential rules for the third maze.

    World seeds, movement streams and pattern assignments have separate RNGs.
    The simulator alone knows which physical tile opens each gate.
    """
    from world import Maze, trial

    if not (2 <= count <= 8 and 4 <= width <= 30 and 0 <= noise <= 1 and 1 <= budget <= 64):
        raise ValueError("invalid condition")
    case = trial(side, count, seed)
    if family == "original":
        rooms = case.rooms
    else:
        from motion.terrain import terrain

        rooms = []
        for j in range(4):
            room = terrain(family, side, seed * 7 + j)
            rooms.append(Maze(side, room.ground, room.start, room.door, room.buttons[:count]))
        rooms = tuple(rooms)
    rng = Random(270011 * seed + 47)
    patterns = []
    while len(patterns) < count:
        x = rng.getrandbits(width - 1)
        x = (x << 1) | ((x.bit_count() + int(not train)) % 2)
        if x not in patterns:
            patterns.append(x)
    if fixed is not None:
        patterns = list(fixed)

    def sensor():
        if not noise:
            return tuple(patterns)
        return tuple(
            p ^ sum(1 << k for k in range(width) if rng.random() < noise) for p in patterns
        )

    images = tuple(sensor() for _ in rooms)
    motion = Random(120121 * seed + 7193)
    starts = tuple((motion.randrange(4), motion.getrandbits(31)) for _ in rooms)
    return Game(rooms, images, case.first, case.changed, width, starts, budget)


def serialize(g):
    rows = []
    for room, faces, (heading, stream) in zip(g.rooms, g.images, g.starts):
        tiles = sorted(room.ground)
        index = {p: i for i, p in enumerate(tiles)}
        row = [
            len(tiles),
            index[room.start],
            heading,
            stream,
            room.side**2 * g.budget,
            len(room.buttons),
            index[room.buttons[g.first]],
            index[room.buttons[g.second]],
            g.width,
        ]
        labels = {p: f for p, f in zip(room.buttons, faces)}
        labels[room.door] = -2
        for p in tiles:
            row.extend(index.get(p + d, -1) for d in room.directions)
            row.append(labels.get(p, -1))
        rows.append(row)
    return rows


def pack(games):
    rows = [serialize(g) for g in games]
    stride = max(len(row) for case in rows for row in case)
    out = np.full((len(rows), 4, stride), -1, dtype=np.int32)
    for i, case in enumerate(rows):
        for j, row in enumerate(case):
            out[i, j, : len(row)] = row
    verify(out)
    return out


def verify(arr):
    """Validate packed geometry once before entrusting it to the rollout kernel."""
    if arr.ndim != 3 or arr.shape[1] != 4 or (arr.shape[2] - META) % 5:
        raise ValueError("bad input shape")
    rows = arr.reshape(-1, arr.shape[2])
    n = rows[:, 0]
    tiles = rows[:, META:].reshape(len(rows), -1, 5)
    real = np.arange(tiles.shape[1])[None, :] < n[:, None]
    adj = tiles[:, :, :4]
    if not (
        np.all(n > 1)
        and np.all(n <= tiles.shape[1])
        and np.all((rows[:, 1] >= 0) & (rows[:, 1] < n))
        and np.all((rows[:, 2] >= 0) & (rows[:, 2] < 4))
        and np.all((rows[:, 4] > 0) & (rows[:, 4] < 10000000))
        and np.all((rows[:, 8] >= 4) & (rows[:, 8] <= 30))
        and np.all(adj < n[:, None, None])
        and np.all((adj >= 0).any(-1)[real])
    ):
        raise ValueError("invalid maze record")


def run(
    params, bits, worlds, kind="sample", control="normal", detail=False, trace=False, copies=False
):
    """worlds must be from pack(). Mutable buffers are never exposed to the policy."""
    par = np.ascontiguousarray(np.atleast_2d(params), dtype=np.float64)
    if (
        worlds.ndim != 3
        or worlds.shape[1] != 4
        or worlds.shape[2] <= META
        or (worlds.shape[2] - META) % 5
        or worlds.dtype != np.int32
        or not worlds.flags.c_contiguous
    ):
        raise ValueError("worlds must be a contiguous int32 batch from pack()")
    if par.ndim != 2 or par.shape[1] != size(bits) or not 0 <= bits <= 5:
        raise ValueError("bad parameter shape")
    if not np.isfinite(par).all() or np.abs(par).max() > 32:
        raise ValueError("bad weight")
    if trace and (len(par) != 1 or len(worlds) != 1):
        raise ValueError("one trial and policy per trace")
    rewards = np.empty((len(par), len(worlds)))
    details = np.empty((*rewards.shape, 5, len(FIELDS)), np.int32) if detail or trace else None
    span = int(worlds[:, :, 4].max()) + 1 if trace else 0
    tracks = np.empty((5, span, 5), np.int32) if trace else None
    organism = kernel("copies" if copies else "actor", "organism")
    status = organism(
        bits,
        KINDS.index(kind),
        len(par),
        par,
        len(worlds),
        worlds.shape[2],
        worlds,
        CONTROL.index(control),
        rewards,
        details.ctypes.data if details is not None else None,
        tracks.ctypes.data if trace else None,
        span,
    )
    if status:
        raise ValueError(f"kernel status {status}")
    if trace:
        return rewards, details, [tracks[i, : 1 + details[0, 0, i, 2]] for i in range(5)]
    if detail:
        return rewards, details
    return rewards


def score(worlds, details):
    """Vectorized scoring for a single brain on a batch of worlds."""
    if details.ndim != 3:
        raise ValueError("expected cases x stages x fields")
    escaped, opened, steps, presses, first, _, packet = details.transpose(2, 0, 1)
    index = np.arange(len(worlds))
    expected = worlds[index, 0, META + 5 * worlds[:, 0, 6] + 4]
    replacement = worlds[index, 2, META + 5 * worlds[:, 2, 7] + 4]
    original_ok = packet[:, 0] == expected
    revised_ok = packet[:, 3] == replacement
    tried_prior = first[:, 3] == worlds[:, 2, 6]
    all_escapes = escaped.all(1)
    rows = dict(zip(STAGES, escaped.T))
    rows.update(
        all_escape=all_escapes,
        first_message=original_ok & (escaped[:, 0] > 0),
        adapted=tried_prior & revised_ok & (escaped[:, 3] > 0),
        full=all_escapes & original_ok & revised_ok & tried_prior,
        first_contact=opened[:, 0],
        steps=steps.sum(1),
        presses=presses[:, 0],
        retry=presses[:, 3],
        tried_prior=tried_prior,
    )
    return rows
