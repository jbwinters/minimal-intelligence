# How far can local decisions take an agent?

[Study overview](STUDY.md) · [Two agents with private pictures](FIELD.md) · [Language models](MODELS.md) · [Reproduction](REPRODUCE.md)

The [first agent](SYMBOLIC.md) used a route planner or a supplied rule for following visit counts. To find out which parts of navigation a much smaller network could learn, we removed both. The new policy has no map, coordinates or goal vector. It can tell which ways are open. It can see a mark on its own tile and each neighboring opening, write a mark before leaving, and make a turn relative to the direction it faces.

The mark is external memory. Earlier work such as [Neural Map](https://arxiv.org/abs/1702.08360) investigated the advantages of spatially organized memory. Here the agent accesses memory only at its physical location and immediate neighbors. The amount of memory available grows with the maze even though the number of weights stays constant.

## One hidden destination

The [design](motion/PLAN.md) scores a walk against every possible destination except its start. Reaching 90 of the other 100 tiles in time gives 90% success on a uniformly hidden goal. The walker has no goal sensor. It is rewarded for covering ground quickly. A path can be excellent by that measure and still miss at least one tile almost every time.

At b writable bits per tile, the movement network has 4 + 5b + b(b+1) weights. Four turn logits depend on the current mark. Shared weights add the cost of a neighboring mark. Blocked directions are excluded, and a turn is sampled from the remaining softmax. Another b threshold units collectively turn the current mark into its successor. Writing and turning use the old mark.

[Held-out results](motion/movement.json) average ten separately trained policies per size, on the same 512 mazes per row. Each walker has four times as many steps as open tiles. The last column uses the much harder complete coverage criterion. Training used sides 7, 11 and 15. All percentages in this section describe the standalone exploration task.

| Maze | Uniform | Avoid reversal | Least visits | Learned, 0 bits | 1 bit | 2 bits | 2 bits, all tiles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 15 | 46.4 | 95.2 | 99.7 | 95.3 | 99.1 | 99.8 | 93.1 |
| Original 31 | 34.0 | 90.9 | 91.2 | 91.2 | 96.6 | 98.7 | 45.8 |
| Original 51 | 29.7 | 87.9 | 75.2 | 88.3 | 93.8 | 96.8 | **9.0** |
| Tree 31 | 19.5 | 59.5 | 97.8 | 60.7 | 79.0 | 99.9 | 98.0 |
| Four rooms 31 | 47.8 | 72.1 | **98.7** | 73.3 | 84.7 | 97.3 | 73.7 |

The no-mark policy is competitive with a simple walk that avoids reversing unless forced. The two-bit model has 20 weights. It generalizes particularly well on long branching corridors in this test. The hand-coded wall follower also visited every tile on the tree test and performed poorly on loopy layouts. The supplied least-visits baseline keeps full integer counts, with a fixed ordering to break ties.

## One controller, five escapes

Next, each room has a locked gate and K pictured switches. Only pressing the working switch opens the gate. One action moves or presses. A visit allows at most one press before the next move. There are at most 8 × side² actions and 2K presses per exploratory room. A listener gets one press. A wrong first press also fails the unchanged recall condition. The policy reads the picture only on a switch.

1. A scout must discover a working switch and walk to the exit.
2. A fresh listener gets the picture remaining in the scout's register, or silence, and must escape another room.
3. The same scout starts a third room with the register from step 1. The rule is unchanged.
4. Replay the third room from that same state and random stream. Now the old switch fails. The scout can try other switches.
5. A fresh listener receives the correction and must escape a fourth room under the new rule.

The actor has a register that can hold one 16-bit picture, including a separate validity flag. The press neuron gets a bias, whether memory is present, signed picture similarity, whether the gate is open and the current mark. Similarity is supplied as 1 − twice the fraction of pixels that differ, or zero for blank memory. Two additional threshold neurons decide whether to retain anything and whether to replace the old value with the new picture. They see the presence bit, similarity and feedback. A failed press gives −1, an incoming message 0 and a hit +1. The actuator transmits the stored pattern after escape. This version has shared pictures and a high-bandwidth message.

The [search](motion/train.py) uses 72 candidates for 1,200 generations. A generation samples 54 tasks from 1,800 balanced training layouts and refreshes movement randomness. Fitness awards 0.12 per escape, an extra 0.35 for all five and up to 0.01 per escape for speed. The top 12 face 216 validation layouts at the first generation and every 25 generations. Candidate selection uses this same reward. No target messages, ideal turns or desired memory updates are supplied.

The [literal score](motion/SCALE.md) adds requirements to those five escapes. The scout must report the working picture after discovery and unchanged recall. It must try the old solution first in the changed replay, then report the replacement. This score is stricter than training. For instance, the selected 16-weight model escaped all five rooms 80% of the time but lost the working picture on unchanged recall.

| Learned actor weights | Tile bits | Selected seed | All five escapes | Literal | Runs with ≥90% literal out of 10 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0 | 5 | 80.03% | 0% | 0 |
| 24 | 1 | 9 | 95.31% | 95.31% | 1 |
| 34 | 2 | 4 | 98.26% | 98.26% | 4 |
| 46 | 3 | 7 | 99.13% | 99.13% | 5 |
| 60 | 4 | 6 | 99.83% | 99.83% | 6 |

These [576 matched trials](motion/scale.json) use 64 cases per size and switch-count combination. For each size take the highest validation fitness of ten. The selected 34-weight actor averaged 91.8 actions in the initial room. Scoring the [earlier models on these rooms](motion/previous.json), the 561-weight symbolic agent reached 100% with a planner at 54.3 actions and 100% with visit counts at 95.1 actions. The earlier 658-weight visual system reached 99.88%. Those systems had a naming lesson and different sensory interfaces, message budgets and boundary checks. This comparison identifies what changed between experiments. Parameter counts across these interfaces cannot establish a fair efficiency ranking.

The 34-weight actor's literal score fell to 80.38% when forced to move greedily, 57.81% without tile writes, 31.08% when the register was erased between the first and third rooms, and 11.98% under forced silence. Replaying the old packet in place of the correction gave zero completions. Independently corrupting 5% of picture bits gave 2.43% under the strict exact-picture criterion. The earlier visual system reached 88.19% with its own decoding and scoring rules.

## Does a report mean “use this” or “avoid this”?

Some high-reward controllers sent a picture of a switch that had failed. With just two options, a listener can act on a rejection. This interpretation needs a test. A message can correlate with behavior while the listener ignores it, a problem discussed in [On the Pitfalls of Measuring Emergent Communication](https://arxiv.org/abs/1903.05168).

After the [pilot](motion/pilot.json), we specified a [paired comparison](motion/PLAN.md) and used 36 fresh training seeds in each of three conditions. Each seed shares its starting weights, geometry, both possible working locations, optimization draws and movement random streams across conditions. The other switches are removed for lower counts. Pictures have even parity in training and odd parity on these new tests. A controller never gets the parity label.

On 576 new binary tasks we measured the fraction of successful escapes with a packet, the packet's identity, and what happened if we injected each possible picture while holding the maze and movement randomness fixed. A direct convention requires at least 20% reporting, at least 90% of reports naming the target and a rise of at least 30 percentage points in correct pressing with the target packet versus the alternate packet. Avoidance reverses both direction tests. Everything else remains unresolved.

| Training | Direct | Avoidance | Unresolved |
| --- | ---: | ---: | ---: |
| 2 alternatives | 19 | 12 | 5 |
| 2, 4 or 8 | 29 | 5 | 2 |
| 8 alternatives | 31 | 0 | 5 |

[Primary result](motion/conventions.json) — the two-alternative condition produced 33.3 percentage points more avoidance than the eight-alternative condition. The 95% paired bootstrap interval over training seeds was 19.4–50.0 points. Twelve discordant pairs favored the two-alternative condition, none favored eight. The exact two-sided sign test gives *p* = 0.000488. The independent units are training seeds.

The avoidance speakers reported on only about half of their successful initial escapes. With two options the speaker can remember a failed attempt only when there was one. When the first attempt worked these agents often had nothing to say. Their first listeners escaped 74.6% of the time with two options and 13.4% with eight. The direct speakers trained with two options reached 99.4% and 97.6%, respectively.

### Can independently trained partners understand one another?

Combining senders and listeners from different runs on those same binary worlds gives the following first-listener escape rates. We excluded pairings of a model with itself. The two pictured messages and silence exhaust the possibilities, so we could reuse the three injected responses. These cross-pairings share models and test worlds.

| Speaker | Direct listener | Avoidance listener |
| --- | ---: | ---: |
| Direct | 98.78% | **0.61%** |
| Avoidance | 24.40% | 74.29% |

The split illustrates the coordination problem motivating [Other-Play](https://arxiv.org/abs/2003.02979). One pair can solve its own task while a capable stranger interprets the same signal in the opposite way. This led to the [tiny next-token listener](MODELS.md), which tries to infer the convention from its own experiences.

### Which part of training changed the convention?

Removing switches changed the number of distinct alternatives, the density of switches and the number of attempts allowed. A [follow-up](motion/DENSITY.md) trained 72 more controllers and [rescored all four arms](motion/density.json) on another 576 test worlds per switch count.

| Sites | Distinct pictures | Press cap | Avoidance out of 36 |
| ---: | ---: | ---: | ---: |
| 2 | 2 | 4 | 12 |
| 2 | 2 | 16 | 11 |
| 8 | 2, four copies each | 16 | 6 |
| 8 | 8 | 16 | 0 |

Changing the press cap alone produced little difference. At fixed density, training with copies gave six paired gains and zero losses versus eight distinct pictures, an exploratory *p* = 0.03125. Copies also change the likelihood of stumbling upon a working switch. This follow-up leaves the independent contribution of site density uncertain.

## How the smaller controller travels

The final task has private pictures, local catalogues and a learned four-signal channel. [Details of what the agents see and learn](FIELD.md) matter here. The [smaller architecture](motion/SMALLER.md) shares turn costs, fixes the right and left logits at zero, removes marks from pressing and always copies if the retention gate opens. It learns 8 + 2b + b² physical coefficients and six more for communication. It trains from scratch. The same six coefficients work for either role.

[Movement controls](motion/routes.json) keep pressing, register use and communication fixed. The numbers below are the percentages of final-eight rounds in which **both** agents escaped, following a complete hidden change at round 33. These are the floating-point deployments chosen on validation. The first two rows contain 240 teams each and the rest 96. Original small mazes mix sides 7, 11 and 15. All other mazes are side 31.

| Layout | Avoid reversal | 14 weights | 17 weights | 22 weights | 22, writes and mark inputs removed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original small | 89.2 | 89.5 | 95.6 | 97.4 | 84.4 |
| Small, quarter time | 78.3 | 79.3 | 88.6 | 91.9 | 65.5 |
| Larger original | 76.6 | 79.2 | 84.9 | 96.0 | 68.0 |
| Open | 70.3 | 74.3 | 91.5 | 98.0 | 82.4 |
| Four rooms | 35.7 | 48.6 | 75.4 | 93.9 | 62.1 |
| Tree | 35.2 | 27.7 | **48.2** | **68.5** | 1.8 |

On small original layouts, the 17-weight pair averaged 195 actions per round, including failures, versus 220 with the near-nonreversing baseline and 180 with 22 weights. An unmarked uniform walk reached only 27.3% late success there. The benefit from marks depends on the layout and the time budget. The outstanding standalone exploration score on trees does not carry over to discovering a switch within a press cap, using a signal and getting both agents to their exits.

The [larger replication](STUDY.md) quantifies the gap between 14 and 17 weights. The [standalone controller](pocket/agent.h) shows exactly what was learned and what the caller still supplies.

## Which mistakes could a better signal fix?

For each actual history we held the current worlds, private memories and random draws fixed. Before advancing the history, we independently replayed **all four possible target identities**, each with **all four possible choices** by the listener. The [counterfactual test](motion/CAPACITY.md) checks that the real branch gives exactly the result of ordinary play. Only the real branch changes memory.

The following [results](motion/capacity.json) average the four possible targets uniformly on the histories of the **packed 17-weight model**. We used 480 teams on the small worlds and 96 each on larger worlds and trees. Percentages in the first four score columns partition every outcome. “Wrong choice” includes only failures for which the listener could have escaped by selecting another slot.

| Rounds | Solved | No scout report | No viable listener slot | Wrong choice | Ceiling with four messages |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small, first 8 | 43.20% | 3.74% | 0.00% | 53.06% | 96.26% |
| Small, first 8 after change | 34.96% | 3.98% | 0.00% | 61.06% | 96.02% |
| Small, final 8 | 94.57% | 4.39% | 0.01% | 1.03% | 95.60% |
| Larger, final 8 | 85.61% | 12.60% | 0.00% | 1.79% | 87.40% |
| Tree, final 8 | 48.60% | 40.72% | 6.25% | 4.43% | 53.03% |

With one press, a fixed listener choice can solve at most one possible target on that same map and random stream. We verified this for every choice. If F targets are physically feasible, a coordinator with complete access to both agents and the current potential outcomes can fit at most min(F, M) of them into M distinct messages. In the final eight small-maze rounds the resulting ceilings for one, two, three and four messages were 25.00%, 49.97%, 74.43% and 95.60%. These are single-round bounds conditional on the histories of the deployed policy. A different policy might also change future histories.

## Seeing a switch versus testing it

The packed agent presses on each switch it encounters while its memory is blank. It can spend its whole budget on the same wrong switch. On [480 new small-maze histories](motion/retries.json), 3.82% of scout attempts stopped early after using the eight allowed presses. All but one scout failure came from this limit. Giving the scout 16 attempts raised its escape rate from 96.18% to 99.60%. Allowing 32 raised it to 99.96%.

We [added one fixed connection](motion/RETRIES.md) from the current tile mark to the press neuron, with weight −1. This tells the agent to skip an already visited switch. Both roles received the connection. With the original eight attempts the joint final-eight score rose from 95.08% to 98.96% on small layouts and from 42.97% to 77.60% on trees. It was a poor general rule. On the five-escape task the scout might pass the right switch **before learning that the old rule failed**. It would write a visit mark, then refuse to try that switch when it needed to backtrack. Literal completion fell from 88.54% to 53.30% on 576 cases.

We [tested two repairs](motion/VISITS.md) on fresh cases. One defers writing the visit mark when the gate is closed and the agent passed a switch without pressing. The other keeps a separate local bit per switch that means “my attempt here failed.” That second bit is checked only when standing on the switch. The navigation policy still uses the original visit mark. Both changes were designed by hand after examining the failure, with all trained weights frozen.

| How to remember | 1,152 small five-escape tasks | 128 large five-escape tasks |
| --- | ---: | ---: |
| Original packed policy | 87.76% | 66.41% |
| Suppress presses on visited switches | 48.70% | 50.00% |
| Defer marking switches passed without trying | **99.83%** | **99.22%** |
| Separate local failure bit | **100%** | **100%** |

The [fresh evaluation](motion/visits.json) used the scalar Python interpreter, cross-checked against the native simulator for the original and visited variants. The [independent C11 simulation](pocket/recheck.py) also completed all five stages in all 1,280 cases with the extra failure bits. Success required more movement on average, partly because more agents stayed active until the exit. The larger task has eight alternatives. These tests use the shared raw-picture protocol with a known picture injected for listeners. They do not imply perfect performance with two private catalogues or noisy cameras.
