"""A chronological visual memory for Switchboard. Only the simulator knows IDs."""

from copy import copy
from dataclasses import dataclass
from random import Random

import torch

from brain import ENTER, HEAR, NAME, NO, OTHER, SWITCH, YES
from vision import lookup
from world import Mind, trial, visit


@dataclass(frozen=True)
class Retina:
    pixels: int
    coeff: tuple

    @classmethod
    def from_net(cls, pixels, model):
        # Compile the binary input network to four scalar responses. All
        # coefficients are learned. No metric or symmetry is imposed.
        return cls(pixels, tuple(lookup(model).flatten().tolist()))

    def score(self, key, view):
        a, b, c, d = self.coeff
        return (
            a * (self.pixels - (key | view).bit_count())
            + b * (view & ~key).bit_count()
            + c * (key & ~view).bit_count()
            + d * (key & view).bit_count()
        )


@dataclass(frozen=True)
class Camera:
    room: object
    pictures: tuple

    @property
    def side(self):
        return self.room.side

    @property
    def start(self):
        return self.room.start

    @property
    def directions(self):
        return self.room.directions

    @property
    def buttons(self):
        return self.room.buttons

    @property
    def door(self):
        return self.room.door

    def scan(self, position):
        for p, (kind, color) in self.room.scan(position):
            # Blank terrain uses None. Zero is a valid black patch.
            yield p, (kind, self.pictures[color] if kind == SWITCH else None)


@dataclass(frozen=True)
class World:
    case: object
    rooms: tuple
    scout: tuple
    listener: tuple
    originals: tuple


def scene(seed, pixels=16, noise=0.0, count=8, side=15):
    """Two independent lessons, four independent cameras and a common physics."""
    if pixels < 4 or not 0 <= noise <= 1:
        raise ValueError("Need >=4 pixels and a flip probability in [0,1]")
    case = trial(side, count, seed)
    rng = Random(seed * 31 + 19)
    # Exactly odd parity for clean images, including at the training resolution.
    glyphs = []
    while len(glyphs) < count:
        x = rng.getrandbits(pixels - 1)
        x = (x << 1) | (1 - x.bit_count() % 2)
        if x not in glyphs:
            glyphs.append(x)

    # Independent order and sensor draws. Use the same underlying uniforms at
    # different noise rates, so higher noise flips a superset of pixels.
    def snapshot():
        return tuple(g ^ sum(1 << j for j in range(pixels) if rng.random() < noise) for g in glyphs)

    def teach():
        items = list(zip(snapshot(), case.words))
        rng.shuffle(items)
        return tuple(items)

    scout, pupil = teach(), teach()
    cameras = tuple(Camera(m, snapshot()) for m in case.rooms)
    return World(case, cameras, scout, pupil, tuple(glyphs))


class ByImage:
    """Translate an observed image into a transient response. No color argument."""

    def __init__(self, retina, keys, values):
        self.retina = retina
        self.keys = keys
        self.values = values
        self.cache = {}

    def __getitem__(self, picture):
        if picture is None:
            # Floor and door readouts mask out the recurrent state.
            return self.values[0]
        if picture not in self.cache:
            scores = [self.retina.score(k, picture) for k in self.keys]
            self.cache[picture] = self.values[scores.index(max(scores))]
        return self.cache[picture]


class Journal:
    """Persist only the raw lesson and ordered sensor events, no state by color."""

    def __init__(self, net, retina, lesson, mode="best"):
        self.net, self.retina, self.lesson = net, retina, lesson
        self.mode = mode
        self.events = ()

    def copy(self):
        return copy(self)

    def hear(self, word):
        if word is not None:
            self.events += ((None, HEAR + word),)

    def enter(self):
        self.events += ((None, ENTER),)

    def touch(self, picture, works):
        self.events += ((picture, YES if works else NO),)

    def replay(self):
        # Recompute temporary responses from scratch, in parallel over the
        # demonstrated patches. The episode contains no stored routing choices.
        keys, words = zip(*self.lesson)
        sequence = [[NAME + w for w in words]]
        for picture, token in self.events:
            if picture is None:
                sequence.append([token] * len(keys))
                continue
            scores = [self.retina.score(k, picture) for k in keys]
            if self.mode == "best":
                # The world guarantees exactly one name per switch. Break ties
                # by lesson order, which differs between scout and listener.
                winner = scores.index(max(scores))
                sequence.append([token if i == winner else OTHER for i in range(len(keys))])
            elif self.mode == "threshold":
                sequence.append([token if x > 0 else OTHER for x in scores])
            else:
                raise ValueError(self.mode)
        # Transient GRU rows are scratch for this call, never carried forward.
        mind = Mind.__new__(Mind)
        mind.net, mind.pool = self.net, True
        mind.h = self.net(torch.tensor(sequence).T)[:, -1, :].unsqueeze(0)
        return keys, mind

    def read(self):
        keys, mind = self.replay()
        return tuple(ByImage(self.retina, keys, rows) for rows in mind.read())

    def say(self):
        return self.replay()[1].say()


def run(net, retina, env, mode="best", trail=False, trace=False, controls=False):
    c = env.case
    a, b, r, d = env.rooms
    scout = Journal(net, retina, env.scout, mode)

    def receive(room, word, goal, lesson=env.listener):
        m = Journal(net, retina, lesson, mode)
        m.hear(word)
        return visit(m, room, goal, listener=True, trail=trail)

    initial = visit(scout, a, c.first, trail=trail)
    pupil = receive(b, initial.word, c.first)
    scout.enter()
    same = visit(scout.copy(), r, c.first, trail=trail)
    changed = visit(scout.copy(), r, c.changed, trail=trail)
    final = receive(d, changed.word, c.changed)
    reported = initial.escaped and initial.word == c.words[c.first]
    recall = same.escaped and len(same.tests) == 1 and same.word == c.words[c.first]
    # Identify the physical switch using the position, never the rendered patch.
    revision = (
        changed.escaped
        and changed.word == c.words[c.changed]
        and changed.path[changed.tests[0][0]] == r.buttons[c.first]
        and not changed.tests[0][2]
    )
    full = reported and pupil.escaped and recall and revision and final.escaped
    out = dict(
        scout=initial.escaped,
        word=reported,
        listener=pupil.escaped,
        recall=recall,
        revision=revision,
        corrected=final.escaped,
        full=full,
    )
    if controls:
        out["stale"] = receive(d, initial.word, c.changed).escaped
        out["silent"] = receive(b, None, c.first).escaped
        keys, words = zip(*env.listener)
        rotated = tuple(zip(keys, words[1:] + words[:1]))
        out["rotated"] = receive(b, initial.word, c.first, rotated).escaped
    if trace:
        return out, (initial, pupil, same, changed, final)
    return out
