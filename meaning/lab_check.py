"""Compare the entire editable JS example to the saved PyTorch models."""

import json
import subprocess

import numpy as np
import torch

from meaning.lab_export import models
from meaning.scale import ARMS, Levels
from meaning.tied import ROOT, SEEDS, load
from meaning.tokenize import JointInterpreter


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    script = """
    const lab=require('./lab.js')
    const models=JSON.parse(process.argv[1])
    const results={}
    for(const [id,model] of Object.entries(models)) {
        results[id]=[]
        for(const radius of [1,.5,0]) {
            results[id].push(lab.run(model,radius,lab.scenario()))
        }
    }
    process.stdout.write(JSON.stringify(results))
    """
    data = json.loads(
        subprocess.check_output(["node", "-e", script, json.dumps(models())], cwd=ROOT)
    )
    n = 0
    for name in ARMS:
        for seed in SEEDS:
            net = load(name, seed)
            for history, radius in zip(data[name + str(seed)], (1.0, 0.5, 0.0)):
                cls = Levels if radius == 0.5 else JointInterpreter
                player = cls(net, 1, 1 if radius else None)
                for event in history:
                    prob = net.out(player.h[0]).softmax(1)[0]
                    np.testing.assert_allclose(
                        prob.tolist(), event["prior"]["probability"], atol=1e-6, rtol=1e-6
                    )
                    rule = event["condition"]
                    action = player.decide(torch.tensor([rule < 2]))
                    assert action.item() == event["action"]
                    ok = action.item() == rule
                    assert ok == event["hit"]
                    player.observe(action, torch.tensor([ok]))
                    assert abs(player.h.item() - event["state"]) < 1e-6
                    n += 1
    print(f"{n:,} language decisions and {6 * n:,} token probabilities matched")


if __name__ == "__main__":
    main()
