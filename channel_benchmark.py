"""Can two agents cooperate using private names and a learned discrete protocol?"""

import argparse
import json
from dataclasses import dataclass
from statistics import mean

import torch

import brain
import channel
from vision_benchmark import sensor
from visual_world import Journal, scene
from world import visit


@dataclass
class Episode:
    # Only the scorer can see the physical goal or the corresponding private tag.
    lesson_a: tuple
    lesson_b: tuple
    sent: tuple
    truth: tuple
    correct: tuple
    scout_ok: bool
    rooms: tuple
    rules: tuple


def explore(net, retina, env):
    """Agents assign tags by their independently shuffled demonstration order."""
    a = tuple((image, i) for i, (image, _) in enumerate(env.scout))
    b = tuple((image, i) for i, (image, _) in enumerate(env.listener))
    scout = Journal(net, retina, a)
    start, other, region, last = env.rooms
    rules = (env.case.first, env.case.changed)
    first = visit(scout, start, rules[0])
    scout.enter()
    recall = visit(scout.copy(), region, rules[0])
    flip = visit(scout.copy(), region, rules[1])

    # Evaluation only. The public words from the previous task are never
    # passed to either controller or the communication functions.
    def tags(lesson):
        order = [word for _, word in lesson]
        return tuple(order.index(env.case.words[r]) for r in rules)

    sent = (first.word, flip.word)
    truth = tags(env.scout)
    ok = (
        first.escaped
        and sent == truth
        and recall.escaped
        and len(recall.tests) == 1
        and recall.word == truth[0]
        and flip.escaped
        and flip.path[flip.tests[0][0]] == region.buttons[rules[0]]
    )
    return Episode(a, b, sent, truth, tags(env.listener), ok, (other, last), rules)


def exchange(episode, speaker, receiver, length, stale=False):
    """Messages cross the boundary as tuples of zero to four integers in 0..7."""
    messages, decoded = [], []
    for tag in episode.sent:
        if tag is None:
            packet = ()
        else:
            packet = speaker.speak(episode.lesson_a[tag][0], length)
        if stale and messages:
            packet = messages[0]
        messages.append(packet)
        decoded.append(receiver.interpret(episode.lesson_b, packet))
    return tuple(messages), tuple(decoded)


class Raw:
    """Control with a supplied code. Keep the first three bits of each quartet."""

    @staticmethod
    def speak(picture, length):
        return tuple((picture >> (4 * i)) & 7 for i in range(length))

    def interpret(self, lesson, message):
        if not message:
            return None
        return min(
            lesson,
            key=lambda pair: sum(
                (a ^ b).bit_count() for a, b in zip(self.speak(pair[0], len(message)), message)
            ),
        )[1]


def score(net, retina, episode, speaker, receiver, length, cache, stale=False):
    sent, decoded = exchange(episode, speaker, receiver, length, stale)
    passes = []
    for stage, choice in enumerate(decoded):
        # Reusing the same deterministic visit for identical listener inputs
        # only saves computation across experimental controls.
        key = (stage, choice)
        if key not in cache:
            agent = Journal(net, retina, episode.lesson_b)
            agent.hear(choice)
            cache[key] = visit(
                agent, episode.rooms[stage], episode.rules[stage], listener=True
            ).escaped
        passes.append(cache[key])
    codes = [speaker.speak(picture, length) for picture, _ in episode.lesson_a]
    hits = [a == b for a, b in zip(decoded, episode.correct)]
    return dict(
        first=passes[0],
        corrected=passes[1],
        both=all(passes),
        full=episode.scout_ok and all(passes),
        scout=episode.scout_ok,
        target_identified=mean(hits),
        distinct_fraction=len(set(codes)) / len(codes),
        same_packet=(sent[0] == sent[1]),
    )


def protocols(seed):
    own = channel.Wire(channel.load(seed))
    foreign = channel.Wire(channel.load((seed + 1) % 3))
    torch.manual_seed(seed + 70)
    blank = channel.Wire(channel.Channel())
    for length in (0, 1, 2, 3, 4):
        yield "learned", length, own, own
    for length in (1, 2, 3, 4):
        yield "raw", length, Raw(), Raw()
    yield "stale", 4, own, own
    yield "foreign", 4, own, foreign
    yield "untrained", 4, blank, blank


@torch.inference_mode()
def evaluate(seed, start, count):
    net = brain.load(5, seed, varied=True)
    retina = sensor(16, "clean", 4, seed)
    pairs = list(protocols(seed))
    data = []
    for noise in (0.0, 0.05):
        all_scores = [[] for _ in pairs]
        for i in range(start, start + count):
            env = scene(i, noise=noise)
            case = explore(net, retina, env)
            cache = {}
            for j, (kind, length, speaker, receiver) in enumerate(pairs):
                result = score(
                    net, retina, case, speaker, receiver, length, cache, stale=kind == "stale"
                )
                all_scores[j].append(result)
        for (kind, length, _, _), scores in zip(pairs, all_scores):
            stats = {k: mean(float(x[k]) for x in scores) for k in scores[0]}
            data.append(
                dict(
                    kind=kind,
                    length=length,
                    noise=noise,
                    means=stats,
                    failures=[start + i for i, x in enumerate(scores) if not x["full"]],
                )
            )
            if kind == "learned":
                print(
                    seed,
                    noise,
                    length,
                    round(stats["first"], 4),
                    round(stats["full"], 4),
                    flush=True,
                )
    result = dict(seed=seed, base=start, count=count, rows=data, code=pairs[0][2].send)
    (brain.ROOT / f"channel-results-{seed}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--base", type=int, default=604000)
    parser.add_argument("--count", type=int, default=256)
    args = parser.parse_args()
    for seed in args.seeds:
        evaluate(seed, args.base, args.count)
