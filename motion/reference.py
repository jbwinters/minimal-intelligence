"""Readable scalar interpreter for the local neural policy.

This file is independent of the native hot loops. It is a reference for
reproduction, tracing and checking exactly which information reaches the agent.
"""

from math import exp

from motion.walk import dim

MASK = (1 << 64) - 1


class Stream:
    def __init__(self, seed):
        self.state = int(seed)

    def unit(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return ((z ^ (z >> 31)) >> 11) / (1 << 53)


def digits(n, b):
    return [(int(n) >> i) & 1 for i in range(b)]


def affine(w, features):
    return sum((a * x for a, x in zip(w[1:], features)), w[0])


def move(w, b, mark, nearby, stream, greedy=False):
    """nearby is egocentric, with None for illegal directions."""
    own = digits(mark, b)
    logits = []
    for turn, n in enumerate(nearby):
        if n is None:
            logits.append(None)
        else:
            score = w[turn]
            for i in range(b):
                score += w[4 + b * turn + i] * own[i]
            for i, x in enumerate(digits(n, b)):
                score += w[4 + 4 * b + i] * x
            logits.append(score)
    weights = [exp(max(-60.0, min(60.0, x))) if x is not None else 0.0 for x in logits]
    if greedy:
        turn = weights.index(max(weights))
    else:
        u = stream.unit() * sum(weights)
        turn = sum(u >= sum(weights[: i + 1]) for i in range(3))
    write = w[4 + 5 * b :]
    value = sum(1 << i for i in range(b) if affine(write[(b + 1) * i :], own) > 0)
    return turn, value


def similarity(packet, view, width):
    return 0.0 if packet < 0 else 1.0 - 2.0 * (int(packet) ^ int(view)).bit_count() / width


def update(p, b, packet, candidate, width, response):
    if candidate < 0:
        return packet
    u = p[dim(b) + 4 + b :]
    features = [int(packet >= 0), similarity(packet, candidate, width), response]
    if affine(u, features) <= 0:
        return -1
    return candidate if affine(u[4:], features) > 0 else packet


def replay(
    p,
    b,
    env,
    index,
    changed=False,
    one=False,
    memory=-1,
    catalogue=None,
    wanted=None,
    intervention="normal",
):
    """Return the full log so that tests can detect a wrong move, even on ties."""
    layout = env.rooms[index]
    codes = dict(zip(layout.buttons, env.images[index]))
    goal = layout.buttons[env.second if changed else env.first]
    pos = layout.start
    heading, seed = env.starts[index]
    stream = Stream(seed)
    marks = {}
    rejected = set()
    if intervention not in ("normal", "defer", "failed"):
        raise ValueError(intervention)
    ix = {p: i for i, p in enumerate(sorted(layout.ground))}
    first = -1
    hit = -1
    gate = 0
    presses = 0
    route = []
    events = []
    w = p[dim(b) :]
    limit = layout.side**2 * env.budget
    if catalogue is not None and catalogue[wanted] >= 0:
        memory = update(p, b, -1, catalogue[wanted], env.width, 0)

    def record():
        route.append([ix[pos], heading, marks.get(pos, 0), memory, gate])

    record()
    while len(route) <= limit and not (gate and pos == layout.door):
        tried = False
        if pos in codes:
            view = codes[pos]
            if catalogue is not None and not presses and view not in catalogue:
                if -1 in catalogue:
                    slot = catalogue.index(-1)
                    catalogue[slot] = view
                    if slot == wanted:
                        memory = update(p, b, -1, view, env.width, 0)
            sensed = int(pos in rejected) if intervention == "failed" else marks.get(pos, 0)
            features = [
                int(memory >= 0),
                similarity(memory, view, env.width),
                gate,
                *digits(sensed, b),
            ]
            ready = catalogue is None or catalogue[wanted] >= 0
            if ready and affine(w, features) > 0:
                if gate or presses >= 2 * len(layout.buttons):
                    break
                if presses == 0:
                    first = ix[pos]
                presses += 1
                tried = True
                gate = int(pos == goal)
                if gate:
                    hit = len(route)
                elif intervention == "failed":
                    rejected.add(pos)
                memory = update(p, b, memory, view, env.width, 1 if gate else -1)
                events.append((len(route), pos, view, gate))
                record()
                if (one and not gate) or len(route) > limit:
                    break
        directions = layout.directions
        neighbors = [pos + directions[(heading + i) % 4] for i in range(4)]
        inputs = [marks.get(x, 0) if x in layout.ground else None for x in neighbors]
        turn, mark = move(p, b, marks.get(pos, 0), inputs, stream)
        if not (intervention == "defer" and pos in codes and not tried and not gate):
            marks[pos] = mark
        heading = (heading + turn) % 4
        pos = neighbors[turn]
        record()
    info = [int(gate and pos == layout.door), gate, len(route) - 1, presses, first, hit, memory]
    return info, route, events


def episode(p, b, env, control="normal", intervention="normal"):
    def visit(*args, **kwargs):
        return replay(p, b, env, *args, intervention=intervention, **kwargs)

    first = visit(0)

    def hear(run):
        info = run[0]
        msg = info[-1] if info[0] else -1
        if control in ("silence", "ignore"):
            msg = -1
        if control == "invert" and msg >= 0:
            msg ^= (1 << env.width) - 1
        return update(p, b, -1, msg, env.width, 0)

    pupil = visit(1, one=True, memory=hear(first))
    prior = -1 if control == "forget" else first[0][-1]
    same = visit(2, one=True, memory=prior)
    flip = visit(2, changed=True, memory=prior)
    corrected = visit(3, changed=True, one=True, memory=hear(first if control == "stale" else flip))
    return [first, pupil, same, flip, corrected]
