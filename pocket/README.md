# The 17-weight controller in C

[Study overview](../STUDY.md) · [Run it visually](../field.html) · [Controller header](agent.h) · [Ten-byte payload](../binary/compact-17.bin)

The agent fits in one C11 header and needs the system math library. The header includes the model bytes. It can be used offline without Python, JavaScript or a tensor library. The included [demonstration](demo.c) uses small open floors with randomized switches and a fixed sequence of draws. It illustrates the API. Published results use the separate maze generators.

From the project directory, compile the example with the following commands.

```sh
export TMPDIR="$HOME/scratch/minimal-intelligence-motion"
mkdir -p "$TMPDIR"
cc -std=c11 -O2 -Wall -Wextra -pedantic pocket/demo.c -lm -o "$TMPDIR/pocket-demo"
"$TMPDIR/pocket-demo"
```

## Memory accounting

| Component | Space |
| --- | ---: |
| Header byte and seventeen signed four-bit trained values, shared | 10 bytes |
| Four 16-bit catalogue pictures per agent | 8 bytes |
| 4×4 availability matrix per agent | 2 bytes |
| Temporary packet per agent | 2 bytes |
| Count, pending addresses, validity and role flags per agent | 2 bytes |
| Total persistent C structure per agent on this build | **14 bytes** |
| Mark field supplied by each room | 1 significant bit per tile |

The compiled example prints the actual structure size. On this build two agents and one copy of the learned data account for 38 bytes, plus the room marks. The sample uses one byte per tile to hold the mark. Each call also needs ordinary stack and arithmetic temporaries. The environment manages location, heading, legal turns, the press cap, action budget, the open flag and a random stream. The movement function takes one uniform variate per step. Compiled instructions, tables in the environment, the PRNG, stack space, math library and system runtime are outside the 38 bytes. The program file on disk is much larger. The 10 bytes alone cannot execute.

## Exactly what was learned

The packed bytes are `49 c0 1e 10 4c 1b f1 1f 5d 03` in hexadecimal. The high nibble of the header gives the bit width. Bit 3 marks the restricted architecture and bits 0–2 give the number of mark bits. Read the low nibble of each following byte first. The first three numbers are scaled by two. Read all others as signed integers, ignoring the last padding nibble.

| Group | Decoded weights | Operation |
| --- | --- | --- |
| Turns | 0, −8, −4 | Forward bias, back bias, cost of the destination mark. Sideways bias is zero. |
| Mark update | 1, 0 | A threshold unit that always leaves a one. |
| Press | 1, −4, 4, −5 | Bias, memory present, signed similarity, gate open. |
| Retain | 1, 1 | Bias and feedback. Keep a received or successful picture and clear after a miss. |
| Associations | −1, −1, 1, −3, 5, 3 | Bias, selected column, selected row, hit, old value, sole remaining row for the chosen column. |

Thresholds use strict positivity. In this maze a wrong press clears the packet. When a packet is present, the press neuron accepts a picture if it differs by fewer than two bits. The clean pictures have odd parity and are distinct, so different pictures disagree on at least two bits. This makes that particular decision equivalent to equality in the clean task.

## Integrating it

1. Initialize two separate `Pocket` structures with `pocket_init`. Retain them for the whole partnership.
2. Clear the new room's tile marks. Call `pocket_room` for the scout. On encountering a switch, ask `pocket_press`. When it presses, pass the observed picture and +1 or −1 to `pocket_outcome`. If the episode continues, use `pocket_move` to write the mark and choose a turn.
3. After the scout escapes, call `pocket_report`. Skip the receiver if the scout cannot escape or cannot report. Otherwise send the returned index to `pocket_listen` on the other structure. This begins the listener's room. The two picture lists are private.
4. The listener uses the same local API, with a limit of one press. If it presses, call `pocket_ack` on both structures with the gate outcome. A missed attempt and a timeout without a press are different. Only a valid attempt updates the tables. Score the round only when both exit.
5. Start the next round with new mazes and empty tile marks. No additional reset is made when the hidden correspondence changes.

## Checks

The [harness](check.py) checks the model bytes, all 65,536 availability matrices under all 32 row, column and feedback combinations, and the evolution of both agents on 24 histories of 64 rounds. It compares the C step logs against a [Python scalar interpreter](../motion/reference.py), and reports, choices, final outcomes, private picture orders and association tables against [the full benchmark](../binary/contact.py). The run covered 3,002 rooms and 296,036 actions. Run `sh run-study.sh checks` from the project root with the [research dependencies](../REPRODUCE.md).

A [second check](recheck.py) uses the same local decisions on the five-escape task with direct picture messages. The optional failure flag in `demo.c` lives in the second bit of the simulator's mark byte and is read only for switches. The default pair leaves that extra bit unused. This is a separate hand-designed intervention. It is excluded from the published 17-weight pair results.
