# Running the experiments

[Study overview](STUDY.md) · [Movement](MOTION.md) · [Communication](FIELD.md) · [Language modeling](MODELS.md)

## Fastest way to inspect the behavior

Open [study.html](study.html) directly from disk to explore actual held-out scores. [field.html](field.html) and [meaning.html](meaning.html) each contain their own code, controls and trained weights. No web server, browser extension or network connection is needed. The [C controller](pocket/README.md) is independent of the Python research environment.

All commands below run from the `minimal-intelligence` directory containing [run-study.sh](run-study.sh). The study includes trained checkpoints and the evaluation data. To check the integrity of the 60 top-level study results, arrays, packed files and generated pages, run

```sh
sh run-study.sh verify
```

This compares files with [RESULTS.sha256](RESULTS.sha256). The manifest covers selected generated results. Training checkpoints, code, prose and the README chart are outside its scope. A changed file means the bytes differ. Floating-point results can vary with libraries and hardware.

## Setup

For the full runner, use Linux with a POSIX shell, a C11 compiler, a C++17 compiler, Python 3.13 and Node.js 20 or newer. The Python replay harness calls Node directly. The optional browser tests also need npm and Chromium. Training uses the CPU and synthetic data.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
python -m pip install -r requirements.txt
export PYTHON=python
sh run-study.sh checks
```

The reference run used Python 3.13.15, PyTorch 2.15.0+cu132 on CPU, NumPy 2.5.5, GCC and G++ 15.2.0, and Node 26.12.1. The setup above installs the CPU build first to avoid downloading GPU libraries. [requirements.txt](requirements.txt) pins the two direct Python dependencies.

The runner defaults to `python3`, `cc` and `g++`. Override them with `PYTHON`, `CC` and `CXX`. Native libraries and temporary files go under `$HOME/scratch/minimal-intelligence-motion` by default. Set `MOTION_BUILD` to a different on-disk directory to isolate separate checkouts. The runner uses one math-library thread per process.

## Browser checks

With the Python environment still active, install the locked development dependencies. If Chromium is already available, set `CHROME` to its executable path and skip the browser installation line.

```sh
npm ci
npx playwright-core install chromium
npm test
```

`npm test` runs `sh run-study.sh browser`. The tests open files directly and exercise all five demos. Set `CAPTURE` to a directory to save screenshots. To use an existing installation of Playwright Core, set `PLAYWRIGHT_CORE` to its package directory and run the shell command directly.

## What each check covers

- `checks` compiles the native simulators and C example, runs C replays, discovers Python tests, compares Node and Python results and checks the generated pages and README chart against their sources.
- `browser` checks replay controls and 2,880 communication decisions in the earlier demos. It tests the three standalone pages at desktop size and seven narrower widths down to 320 pixels, checking for unexpected requests and page errors.
- `retrain-check` regenerates the first six- and seven-weight predictors, a 39-weight GRU, a 19,008-weight event decoder, the two-part update model and the selected 11-weight motor controller in memory. It compares learned tensors or the complete evolution record with the saved training results. It does not overwrite checkpoints.
- `verify` needs only the shell and GNU `sha256sum`. The browser checks are separate from the numerical evaluations.

## Editing the project

Edit the templates and scripts in [field/](field/) and [meaning/](meaning/), then run `sh run-study.sh pages` to regenerate `field.html`, `study.html`, `meaning.html` and `field/recovery.svg` from saved data. Run the checks and review the differences before updating any affected lines in [RESULTS.sha256](RESULTS.sha256). The earlier [symbolic](SYMBOLIC.md#reproduce) and [visual](VISION.md) experiments have their own data exporters.

Use `npm run format:check` for the browser sources. The Python and native formatters are optional. The reference formatting used Ruff 0.17.6 and clang-format 21.1.8.

```sh
ruff check .
ruff format --check .
clang-format --dry-run --Werror motion/*.cpp motion/*.hpp pocket/*.c pocket/*.h
```

The repository tracks published checkpoints and results. Use the ignored `runs/` directory for local experiments. The commands below write to the tracked paths unless you work in a separate copy.

## Repeat the numerical results

Run the evaluation stages with the supplied checkpoints, then compare their outputs with the manifest.

```sh
sh run-study.sh enumerate
sh run-study.sh scores
sh run-study.sh followups
sh run-study.sh diagnostics
sh run-study.sh verify
```

| Command | Work performed |
| --- | --- |
| `enumerate` | Search the local binary table families and the bounded grid of six integer coefficients. Regenerate the winning communication functions. |
| `scores` | Run the navigation and convention comparisons, exact one-bit solver, next-token tests, physical transfer, four-word and two-part tasks, original private-picture pair, compression and sensor checks. Rebuild the language lab. The long decoder sweep collects the per-checkpoint evaluations saved during extended training. |
| `followups` | Score the two new switch-density arms, smaller policies, route interventions, 3,840-team replication and packed-policy stress tests. Rebuild the maze lab and the study explorer. |
| `diagnostics` | Replay all target and listener choices, diagnose repeated presses, and retest the distinction between visiting and trying. |

To repeat just the central pair test with the supplied weights and communication rule, use

```sh
export TMPDIR="$HOME/scratch/minimal-intelligence-motion"
export MOTION_BUILD="$TMPDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$TMPDIR"
sh motion/build.sh
"$PYTHON" -B -m motion.tiny
```

This regenerates all three restricted payloads and [boundary.json](motion/boundary.json). In [boundary_trials.npz](motion/boundary_trials.npz), `wins` has axes deployment × team × trial. Deployment order follows the nine rows in the JSON, including the matched movement controls. The trials within one partnership are dependent. The following reads the individual wins for the decoded 17-weight model.

```python
import json
from pathlib import Path
import numpy as np

study = json.loads(Path("motion/boundary.json").read_text())
i = next(
    i for i, r in enumerate(study["rows"]) if r["parameters"] == 17 and r["control"] == "compact"
)
with np.load("motion/boundary_trials.npz") as data:
    wins = data["wins"][i]
print(wins.shape, wins.sum(), wins[:, -8:].sum())
print(wins.reshape(len(wins), 8, 8).mean(axis=(0, 2)))
```

The reference shape is (3840, 64). The counts are 186,428 overall and 29,158 in the final eight. Intervals in that experiment use 20,000 bootstrap resamples of team histories. For movement comparisons the same histories are paired before resampling. The training-seed comparison in [conventions.json](motion/conventions.json) instead pairs 36 separate runs per training condition.

## Retraining from scratch

`sh run-study.sh train` runs the training stages. `sh run-study.sh all` runs training, enumeration, numerical scores, follow-ups, diagnostics and the standard checks in order. The optional browser tests remain separate. Full serial training is substantially more expensive than evaluating saved weights. The original research run interleaved independent training jobs.

The walk and original motor trainers replace their requested outputs. Other trainers skip completed jobs or resume. For a fresh run, prepare a clean project copy **without** the generated directories below. Keep the earlier [models](models/) directory and root-level reference results for the original benchmarks.

```text
motion/weights    motion/paired    motion/density    motion/smaller
meaning/weights   meaning/grouped  meaning/tied
lexicon/weights   decoder/weights  decoder/duration  phrases/weights
```

The C header embeds the published ten bytes as a reproducibility check. A different winning model requires consciously updating those bytes before treating it as the C deployment. The saved results include unsuccessful runs. There is no need to select seeds by test performance.

## Audit trail

The current suite includes 58 unit tests. The separate C replay matched 2,097,152 table updates and 296,036 physical actions. The maze page matched 5,760 rounds and 230,956 actions. The language page matched 2,880 decisions and 17,280 token probabilities. The three standalone browser pages passed at desktop size and seven narrower widths. The independent failure-memory check completed all 1,280 five-escape trials. Recompiling with Clang also reproduced the C replays, the maze page checks, the 480-team stress test and the 108-controller convention comparison.

The saved-weight evaluations, compact-model replication, diagnostics and binary searches were rerun and checked for identical output on this machine. The smaller retraining audit reproduced the selected motor weights and validation curve and the saved tensors of the five examples named above. The long decoder extensions are archived as checkpoint files and evaluation records. Their 16,000-step training histories were not independently retrained during this audit.

The [original](motion/PLAN.md), [size](motion/SCALE.md), [smaller](motion/SMALLER.md), [replication](motion/BOUNDARY.md), [token](meaning/OBJECTIVE.md), [tied-weight](meaning/TIED.md) and other local design notes describe which comparisons followed earlier observations. They are internal study notes, without external registration. Most follow-up tests are exploratory.

During development a check caught the wrong private picture list in the supplied-catalogue physical harness. [The corrected code](lexicon/embodied.py) uses the receiver's pictures for its candidate actions. The affected pilot was discarded. A [regression test](lexicon/test_cooperate.py) uses distinct pictures on the two sides. Reported measurements use the corrected harness. The independent no-lesson pair builds catalogues during its own walks.

The most useful raw records are [per-training-run recovery](motion/smaller.json), [packed controller robustness](motion/robustness.json), [the counterfactual analysis](motion/capacity.json), [the failure-memory experiment](motion/visits.json), [the next-event sweep](meaning/tied.json), [memory-scale transfer](meaning/scale.json), [held-out Transformer results](decoder/stable.json) and [composition in mazes](phrases/physical.json).
