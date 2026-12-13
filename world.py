"""Small partially observed worlds, with an explicit, fixed route planner."""

from collections import deque
from copy import copy
from dataclasses import dataclass
from random import Random

import torch
from torch.nn import functional as F

from brain import (
    DOOR,
    ENTER,
    EVENTS,
    FLOOR,
    HEAR,
    IGNORE,
    NAME,
    NO,
    OTHER,
    SWITCH,
    TILES,
    USE,
    WORKS,
    YES,
    V,
)


@dataclass(frozen=True)
class Maze:
    side: int
    ground: frozenset
    start: int
    door: int
    buttons: tuple  # color = index. Positions use x + side*y.

    @property
    def directions(self):
        return (-self.side, 1, self.side, -1)

    def scan(self, pos):
        """The only way a controller can obtain terrain information."""
        for delta in (0,) + self.directions:
            p = pos + delta
            if p in self.ground:
                if p == self.door:
                    yield p, (DOOR, 0)
                elif p in self.buttons:
                    yield p, (SWITCH, self.buttons.index(p))
                else:
                    yield p, (FLOOR, 0)


def maze(side, count, rng):
    if side % 2 == 0 or side < 7 or not 2 <= count <= V:
        raise ValueError("Use odd side >= 7 and 2 to 8 switches")
    nodes = [x + y * side for x in range(1, side, 2) for y in range(1, side, 2)]
    stack = [rng.choice(nodes)]
    ground = set(stack)
    # A random spanning tree plus cross-links. A one-cell wall surrounds it.
    while stack:
        p = stack[-1]
        choices = [
            q for q in (p - 2 * side, p + 2, p + 2 * side, p - 2) if q in nodes and q not in ground
        ]
        if choices:
            q = rng.choice(choices)
            ground.update((q, (p + q) // 2))
            stack.append(q)
        else:
            stack.pop()
    for p in nodes:
        for q in (p + 2, p + 2 * side):
            if q in nodes and rng.random() < 0.23:
                ground.add((p + q) // 2)
    start, door, *buttons = rng.sample(sorted(ground), 2 + count)
    return Maze(side, frozenset(ground), start, door, tuple(buttons))


@dataclass(frozen=True)
class Trial:
    words: tuple
    first: int
    changed: int
    rooms: tuple


def trial(side, count, seed):
    rng = Random(seed)
    words = tuple(rng.sample(range(V), count))
    first, changed = rng.sample(range(count), 2)
    return Trial(words, first, changed, tuple(maze(side, count, rng) for _ in range(4)))


class Mind:
    """Only h persists across events. The derived policies are recomputed on writes."""

    def __init__(self, net, words, pool=True):
        self.net = net
        self.pool = pool
        self.h = None
        self.update([NAME + w for w in words])

    def copy(self):
        # States are replaced, never mutated.
        return copy(self)

    def update(self, tokens):
        events = torch.tensor(tokens)
        x = F.one_hot(events, EVENTS).float().unsqueeze(1)
        self.h = self.net.cell(x, self.h)[1]

    def hear(self, word):
        if word is not None:
            self.update([HEAR + word] * self.h.size(1))

    def enter(self):
        self.update([ENTER] * self.h.size(1))

    def touch(self, color, works):
        tokens = [OTHER] * self.h.size(1)
        tokens[color] = YES if works else NO
        self.update(tokens)

    def say(self):
        # A competition between memory rows. No successful color supplied.
        logits = self.net.voice(self.h[0])
        votes = (logits[:, :V] - logits[:, V:]).amax(0)
        return int(votes.argmax()) if float(votes.max()) > 0 else None

    def read(self):
        h = self.h[0]
        effects = self.net.effect(h)
        confidence = effects.softmax(-1)[:, WORKS]
        if self.pool:
            confidence = confidence.max().expand(len(h))
        priorities = self.net.read(
            h[:, None].expand(-1, 12, -1),
            TILES.expand(len(h), -1, -1),
            confidence[:, None].expand(-1, 12),
        ).argmax(-1)
        return priorities.tolist(), effects.argmax(-1).tolist()


def plan(position, directions, chart, visited, opened, priority, local=False):
    """Move one step toward the nearest tile of the best predicted class.

    Breadth-first search can use only observed ground. It has no access to
    undiscovered tiles, the language lesson, the rule, or successful paths.
    """
    queue = deque([(position, position)])
    seen = {position}
    best, action = IGNORE, None
    while queue:
        p, step = queue.popleft()
        kind, color = chart[p]
        rank = priority[color][kind * 4 + 2 * (p in visited) + opened]
        if rank < best:
            best, action = rank, step
            if best == USE:
                break
        if local and p != position:
            continue
        for d in directions:
            q = p + d
            if q in chart and q not in seen:
                seen.add(q)
                queue.append((q, q if p == position else step))
    return action


@dataclass
class Visit:
    escaped: bool
    path: list
    tests: list  # step index, color, result, prior effect prediction
    word: int | None

    def trace(self, room):
        return dict(
            side=room.side,
            ground=sorted(room.ground),
            door=room.door,
            buttons=room.buttons,
            path=self.path,
            tests=self.tests,
            escaped=self.escaped,
            word=self.word,
        )


def visit(mind, room, rule, *, listener=False, local=False, trail=False):
    """Run an episode. The physical switch response is the only rule observation."""
    pos, opened = room.start, False
    chart, visited = {}, {}
    path, tests = [pos], []
    policy, effects = mind.read()
    for _ in range(8 * room.side**2):
        if local or trail:
            chart.clear()
        chart.update(room.scan(pos))
        visited[pos] = visited.get(pos, 0) + 1
        if pos == room.door and opened:
            return Visit(True, path, tests, mind.say())
        step = plan(pos, room.directions, chart, visited, opened, policy, local or trail)
        if step is None and trail:
            # Only a local footprint counter remains. No route or terrain memory.
            step = min((p for p in chart if p != pos), key=lambda p: visited.get(p, 0))
        if step is None:
            break
        if step == pos:
            kind, color = chart[pos]
            if kind != SWITCH or opened or len(tests) >= 2 * len(room.buttons):
                break
            # The physics depends on position, even if two sensors look alike.
            opened = pos == room.buttons[rule]
            path.append(pos)
            tests.append((len(path) - 1, color, opened, effects[color]))
            if listener and not opened:
                break
            mind.touch(color, opened)
            policy, effects = mind.read()
        else:
            pos = step
            path.append(pos)
    return Visit(False, path, tests, None)
