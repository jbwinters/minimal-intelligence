"""Execute the browser engine in Node, then compare with Python and native rollouts."""

import json
import subprocess

import torch

from binary.compress import decode
from binary.contact import Team
from field.export import ROOT, models
from motion.game import Game, pack
from motion.reference import replay
from motion.smaller import Restricted
from motion.tiny import decode as decode_restricted
from world import Maze


def unpack(x):
    def maze(m):
        return Maze(m["side"], frozenset(m["ground"]), m["start"], m["door"], tuple(m["buttons"]))

    a, b = x["a"], x["b"]
    rooms = [a, b, a, b]
    return Game(
        tuple(maze(m) for m in rooms),
        tuple(tuple(m["pictures"]) for m in rooms),
        x["target"],
        (x["target"] + 1) % 4,
        16,
        tuple((m["heading"], m["seed"]) for m in rooms),
        8,
    )


def main():
    torch.set_num_threads(1)
    # The JS trials are generated independently, with no Python solution trajectories.
    runner = """
    const sim=require('./engine.js')
    const inputs=JSON.parse(process.argv[1])
    const sessions=[2,7,13].map(seed=>sim.generate(seed))
    const logs=[]
    for (const hex of Object.values(inputs)) {
      for (const mode of ['normal','shuffle','mask_pool','silence','no_feedback']) {
        for (const trial of sessions) {
          const seq=sim.run(sim.decode(hex),trial,mode)
          const rows=seq.map(r=>[r.word,r.delivered,r.y,r.success,r.after,
               r.a.route.map(s=>s.p),r.b?.route.map(s=>s.p)||[]])
          logs.push({hex,mode,rows})
        }
      }
    }
    process.stdout.write(JSON.stringify({sessions,logs}))
    """
    data = json.loads(
        subprocess.check_output(["node", "-e", runner, json.dumps(models())], cwd=ROOT)
    )
    count = steps = 0
    for index, trial in enumerate(data["logs"]):
        n = index % len(data["sessions"])
        cases = data["sessions"][n]
        payload = bytes.fromhex(trial["hex"])
        if payload[0] & 8:
            b, coeff, w = decode_restricted(payload)
            p = Restricted.expand(b, coeff)[0]
        else:
            b, p, w = decode(payload)
        team = Team(1, 4, b, trial["mode"])
        team.params = p
        if trial["mode"] == "mask_pool":
            w[-1] = 0
        team.send.w = w
        team.listen.w = w
        for case, js in zip(cases, trial["rows"]):
            env = unpack(case)
            previous = team.other[0].tolist()
            out = team.step(pack([env]), torch.tensor([case["wire"]]), torch.tensor([False]), True)
            observed = bool(out["present"][0])
            word, delivered, choice, success, memory, left, right = js
            assert bool(out["success"][0]) == success
            assert (int(out["sent"][0]) if observed else -1) == word
            assert (int(out["received"][0]) if observed else -1) == delivered
            assert (int(out["choice"][0]) if observed else -1) == choice
            assert memory["a"] == team.send.state[0].tolist(), (
                count,
                trial["mode"],
                word,
                choice,
                memory["a"],
                team.send.state[0].tolist(),
                w,
            )
            assert memory["b"] == team.listen.state[0].tolist()
            assert memory["left"] == [int(u) for u in team.inventory[0] if u >= 0]
            assert memory["right"] == [int(u) for u in team.other[0] if u >= 0]
            if trial["mode"] == "normal":
                for side, path in enumerate((left, right)):
                    if not path:
                        continue
                    tiles = sorted(env.rooms[side].ground)
                    _, track, _ = replay(
                        p,
                        b,
                        env,
                        side,
                        one=bool(side),
                        catalogue=previous if side else None,
                        wanted=choice if side else None,
                    )
                    assert path == [tiles[event[0]] for event in track]
                    steps += len(path) - 1
            count += 1
    print(count, "rounds matched including both memory matrices,", steps, "actions checked")


if __name__ == "__main__":
    main()
