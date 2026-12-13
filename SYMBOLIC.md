# Symbolic switches and a naming lesson

[Project overview](README.md) · [Latest study](STUDY.md)

**Follow-up experiment** · [Signal lab](signals.html) · [Visual memory and communication results](VISION.md). The next study replaces color IDs with pixels, tests a chronological memory and gives agents private names for the same objects.

How small can a learned controller be if it must discover a rule, communicate it and revise it? **561 learned parameters** sufficed across three training seeds in this particular symbolic world. One 436-parameter training run also solved every held-out trial. The other two were less reliable.

Open [the offline replay](index.html) next to [traces.js](traces.js). Select **Rule flips**, jump through the presses, then compare **Correction** and **Stale word**. The dropdown includes the same world with a larger model that gets stuck, a retrained version that recovers and the tiny model's rare wrong-word failure. The replays come from saved PyTorch models. The viewer never runs a substitute controller.

## Final test

The model weights stay fixed. Each trial has four independently generated mazes, one randomly permuted naming lesson and two possible rules in the third maze. Each model ran the same 1,152 cases. There are 128 world seeds for each combination of 7×7, 11×11 or 15×15 tiles and 2, 4 or 8 switches. Sizes include the border. Seed values are reused across conditions and training runs, so these are paired comparisons. Each of the three training seeds saw different synthetic histories.

| Learned parameters | Seed 0 | Seed 1 | Seed 2 | Combined | 2 switches | 4 switches | 8 switches |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 319 | 0/1,152 | 0/1,152 | 391/1,152 | 11.3% | 19.5% | 10.9% | 3.6% |
| 436 | 1,152/1,152 | 528/1,152 | 1,088/1,152 | 80.1% | 90.0% | 79.9% | 70.4% |
| 561 | 1,152/1,152 | 1,152/1,152 | 1,152/1,152 | 100% | 100% | 100% | 100% |

[Raw final results](holdout.json) include means, failing world seeds and control experiments. Each run counts as a success only when **all** stages succeed.

1. **Explore.** The scout sees its tile and up to four orthogonal neighbors. Exactly one colored switch opens the gate. It must find it, reach the gate and emit the proper word.
2. **Communicate.** A fresh copy shares the same one-example-per-color lesson. It receives only the scout's single word, gets one switch press and must escape its own maze.
3. **Remember.** The scout enters a third maze with its previous memory. With the old rule it must succeed on the first press, escape and report correctly.
4. **Revise.** Replay that same third maze from the same saved state. The first press must try the formerly correct switch and fail. The scout must find the replacement, escape and emit its new name. No change flag is provided.
5. **Transfer.** A fresh listener must use the correction to escape a fourth maze with one press.

For the 436-parameter networks, scout escape, initial reporting and unchanged-rule recall each scored 100%. The first listener scored 89.3%, revision 95.6% and the final listener 88.2%. The stage scores can overlap. On the 319-parameter runs, two training seeds never escaped at all.

## What actually carries the behavior?

Matched interventions use the same 561-parameter checkpoints and worlds as the final test.

| Intervention | Outcome |
|---|---|
| Provide the right word vs silence | First listener success falls from 100% to 28.0% without speech. With eight switches it falls to 10.2%. |
| Rotate the listener's lesson by one color | First listener succeeds 0% of the time. |
| Deliver the old word after the rule changes | Final listener success falls from 100% to 0%. |
| Reset the scout's memory and repeat the naming lesson | First-press escape in the unchanged room falls from 100% to 29.7%. |
| Suppress the shared confidence signal | First listener success falls to 30.9%. |
| Limit the planner to immediate neighbors without backtracking | Initial scout escape falls to 13.8%. |
| Replace mapped routes with local choices and footprint counts | Full success remains 100%. Mean first-maze actions rise from 54.1 to 97.9. |

The last condition has no stored terrain or multi-step search. When no local tile has a useful predicted priority, a fixed rule takes the least-visited adjacent ground tile. It still uses external spatial memory. The direction tie-break is north, east, south, west.

## Architecture and accounting

[brain.py](brain.py) uses a single GRU with shared weights. Each color gets one recurrent state row. The simulator routes a pointing demonstration to the corresponding row. A press routes a success or failure token to that row and an unrelated-event token to the other rows. A heard word and room entry are broadcast. The model never receives the solution, the maze seed or a color-to-word table at inference. The controller's memory updates only on these events, so walking 100 steps imposes no extra recurrent delay.

- An effect head predicts unknown, opens or fails per switch. Its maximum probability of opening across rows is a shared input to the policy. This lets the agent pass by possible switches when it has reason to seek a specific one.
- A voice head emits a familiar token from an eight-word vocabulary or abstains. The strongest word relative to silence wins across rows. Each episode supplies a new mapping between labels and colors. The agent learns a binding at runtime. It has no open-ended English, invented syntax or new sensory categories.
- A tile policy takes the local state, tile class, visited and gate-open flags and shared confidence. It prioritizes using a known target, probing, exploring or ignoring. The simulator supplies coordinates, symbolic vision and interaction mechanics. A fixed breadth-first planner picks a step toward the nearest highest-priority observed tile. It cannot route through unobserved ground.
- Each maze has a spanning tree plus random cross-links. Walking on a switch is allowed without pressing it. The gate tile is traversable while locked. Reaching it while open ends the visit. Limits are 8 × side² decision iterations and twice the number of switches in scout presses. A listener loses on its first incorrect press. Getting stuck counts as failure.

At width 5 the GRU has 405 parameters, the voice head 54, the effect head 18 and the policy 84. That is **2,244 bytes** of float32 parameter values plus **160 bytes** for 8 × 5 recurrent values. Checkpoint metadata, executable code, transient tensors, the observed map, route-search queue and visited counters are extra. The Python implementation stores at most one chart and one visited entry per tile per active agent. The largest test grid contains 225 tiles including walls. Footprint mode keeps local terrain and up to one count per ground tile. These memory and computational supports matter when comparing the experiment to a language model.

## Training and limits

Supervised examples contain local histories, never maze trajectories. Each optimizer update uses 96 histories of 12 events. There are 1,800 updates per model. The teacher specifies what counts as a good priority, the current switch hypothesis and speech. During training two histories share a confidence signal. The same operation can pool over eight colors at evaluation. No optimizer runs in an episode. This measures learned short-term binding, communication and revision within one family of rules. A small hand-written state machine could also solve the task. Neither the architecture nor the parameter count establishes a universal lower bound on intelligence.

1. [Size sweep](results.json) explored 13 widths from 109 to 100,804 parameters on world seeds 710000–710063. Three short regions in each history limited the gap between room entries. A pilot motivated sharing confidence between rows.
2. [Validation](validation.json) increased to 256 seeds starting at 980000. The 561-parameter network passed 2,303/2,304 runs. Seed 2 on world 980170 with eight switches found the new color but said *fep* instead of *ral*. The 100,804-parameter model solved only 56.25% of the eight-switch runs.
3. [Memory probes](diagnostic.json) forced seven different switches to fail. Across three training seeds and eight rotated lessons the large model retained every rejection in 0/24 cases. It could still name a successful eighth switch. [Varied training](varied.json) randomized room changes and increased unrelated events with the same update budget. Retention rose to 24/24 and all three large models passed the same validation suite. Both timing and event frequencies changed. The comparison cannot isolate those effects. The 561-parameter model with varied training still makes naming errors in a separate 31-event delay probe.
4. [Final test](holdout.json) used previously unused world seeds 320000–320127 and crossed map size with switch count. Three seeds are enough to expose instability but cannot establish a reliable population success probability. Performance on unseen physics, ambiguous perception and new word forms remains untested.

## Reproduce

Run from the project root after [setting up Python](REPRODUCE.md#setup). All trained weights are in [models](models/). Only Python and PyTorch are needed for training and evaluation. The commands below regenerate the corresponding files. The seed sweeps were run as separate invocations per seed.

```sh
PYTHON=${PYTHON:-python3}
for seed in 0 1 2
do
  "$PYTHON" -B brain.py --widths 148 8 4 16 32 12 10 7 6 5 3 2 1 --seeds "$seed"
  "$PYTHON" -B brain.py --varied --widths 148 5 4 3 6 8 --seeds "$seed"
done
"$PYTHON" -B benchmark.py
"$PYTHON" -B benchmark.py --base 980000 --trials 256 --widths 5 4 8 148 --controls 5 --output validation.json
"$PYTHON" -B benchmark.py --varied --widths 148 5 4 3 6 8 --base 980000 --trials 256 --controls --output varied.json
"$PYTHON" -B benchmark.py --varied --crossed --widths 5 4 3 --base 320000 --trials 128 --controls 5 --output holdout.json
"$PYTHON" -B diagnose.py
"$PYTHON" -B replay.py
"$PYTHON" -B -m unittest -v test_agent
```

To add a custom 15×15 maze to the dropdown, use `"$PYTHON" -B replay.py --add 42` and reload the local file. The test suite checks connectivity, sensor radius, identical behavior before the first counterfactual outcome, frozen weights, renaming, replay fidelity and the 15×15 eight-switch rows for every saved model in the four benchmark files.

The [optional browser suite](REPRODUCE.md#browser-checks) includes `test-viewer.cjs`, which checks both the replay controls and the recorded outcomes.

The earlier [fork experiment](forks.py) is independent. Its four-bit task and parameter counts are not comparable to the new system without accounting for the shared color rows, supplied curriculum and spatial memory.
