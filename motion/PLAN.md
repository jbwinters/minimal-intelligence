# Local learning study

The question is how well a small learned agent navigates when we remove the route planner, and which of its other abilities survive. The first validation run with two bits per tile was promising. These are the evaluation choices before looking at the new test maps.

## Part 1. A single hidden target

A walker starts at a random open tile and heading. It only knows which of forward, right, backward and left are open and can read the marks on its current tile and adjacent openings. The environment supplies these sensors and the ability to write a mark. The network chooses what to write when leaving. No coordinates, boundary dimensions, search queue, cumulative counter, hand-coded turn rule or signal about the hidden goal are available to the learned policy.

For b = 0, 1, 2, 3, 4 bits, use ten training seeds. Reuse goals analytically. With N open tiles, every possible destination except the starting tile has equal weight. A first arrival at time t by 4N steps earns 1 − t/(8N). A missed destination earns 0. This is scalar environment feedback, equivalent to averaging over hidden destinations on that path. Evolution ranks 48 networks using the same 64 maps and random streams. Select a checkpoint using 384 other mazes. Training uses 3,000 mazes per seed from the original generator with side lengths 7, 11 and 15. Test seeds start at 12,000,000.

Primary metrics are the fraction of possible goals reached and fraction of runs reaching *every* tile by 4N steps. Report mean first hitting times capped at 4N. Compare random, avoid immediate reversal, wall following, least visits and a deterministic cyclic port rule. Test original mazes at in-range and larger sizes as well as tree corridors, open rooms, a second tree generator with loops and bottlenecks. Report all training seeds. Select representative models by median validation utility, before looking at test outcomes. Inspect deterministic vs stochastic execution and ablate current or neighbor marks.

## Part 2. Several objectives

Measure success across the full chain of discovery, transfer to another agent, recall under an unchanged rule, adaptation when the old switch fails and transfer of the correction. Report costs and stage failures. Separate analysis on perfect sensory/communication inputs from full visual communication. Compare with the previous planner and local count heuristic on matched maps. A complete trial must pass every stage. The earlier one-press constraint still applies to listeners.

## Part 3. Reduce prior knowledge

Try to replace supervised state transitions or demonstrations with scalar success signals. Measure the value of memory by damaging, compressing or removing it at inference. Hold out fresh maps and rule assignments for the final comparison. Separate exploratory tuning from confirmation. Disclose which components, sensors and abstractions are supplied and how much state sits outside the weights.

## Confirmation study of conventions

Exploratory runs on seeds 0–9 showed both direct reporting and apparent avoidance. The first exploratory seed never sent the working pattern. This was visible before choosing the next comparison, so exclude all exploratory seeds from this study.

**Hypothesis.** Training with two alternatives favors communication of a rejection and avoidance of the indicated pattern. Training with eight favors communicating the positive pattern and seeking a match. These are associations between learned behavior and a controlled intervention. There is no claim about the meaning of single events outside the task.

**Manipulation.** Use 36 paired evolution seeds (20–55), three conditions and two writable bits per site. In every condition, start with the same population and use the same hidden geometries, old and changed working patterns, all stream seeds, random mutation draws and selection schedule. The few condition retains the two potential working switches. The many condition retains all eight. The mixed condition retains two, four or eight in a balanced factorial design with maze side. Holding physical switch locations constant for the two active patterns means removing distractors also changes switch density and time between encounters. Each condition uses its own matching validation distribution. No hand-selected checkpoint or message label. Training and validation patterns have even parity. Test patterns have odd parity.

**Scoring.** On new two-switch worlds, classify the sender among successful initial escapes. At least 20% must carry a nonempty packet. At least 90% of nonempty packets must carry the working pattern for a positive code or the previously unsuccessful alternative for a negative code. In a paired listener test, inject the correct pattern and the other pattern independently, with identical movement randomness. The probability of pressing the target first must be at least 0.30 higher for the correct packet for a positive pair, or at least 0.30 lower for a negative pair. Otherwise classify the pair as unresolved. Record omissions and unclassified policies too.

**Inference.** Compare the fraction of negative pairs between few and many using the 36 paired training seeds as the units. Use an exact two-sided paired sign test on discordant classifications. Estimate effect size and paired bootstrap interval. All other contrasts are descriptive. Report actual five-escape reward separately from accurate literal reporting. Test transfer to eight alternatives, communication removal and crossing independently trained senders and listeners. No recalibration on the fixed test bank.
