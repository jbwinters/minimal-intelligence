#!/bin/sh
# Run from this project root. The default does not train or rewrite any results.
set -eu
cd "$(dirname "$0")"
usage() {
    cat <<'EOF'
Usage: sh run-study.sh [command]

  checks         Build simulators and run unit and replay tests (default)
  browser        Run all five offline demos in Chromium
  verify         Verify saved outputs against RESULTS.sha256
  retrain-check  Compare representative retrained models with checkpoints

The following commands write files in the project.
  pages          Regenerate standalone HTML pages and the README chart
  train          Train models or resume completed stages
  enumerate      Search the binary communication rules
  scores         Evaluate saved models and rebuild the language lab
  followups      Run size and robustness studies and rebuild the maze and study pages
  diagnostics    Run counterfactual and memory diagnostics
  all            Train, enumerate, score, run follow-ups and diagnostics, then check
EOF
}

command=${1:-checks}
if [ "$#" -gt 1 ]; then
    usage >&2
    exit 2
fi
case "$command" in
    -h|--help|help) usage; exit 0 ;;
    verify) exec sha256sum --check RESULTS.sha256 ;;
    checks|browser|retrain-check|pages|train|enumerate|scores|followups|diagnostics|all) ;;
    *) usage >&2; exit 2 ;;
esac

export MOTION_BUILD="${MOTION_BUILD:-$HOME/scratch/minimal-intelligence-motion}"
export TMPDIR="$MOTION_BUILD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$TMPDIR"
export PYTHON="${PYTHON:-python3}"

run_module() {
    echo ">>> $*"
    "$PYTHON" -B -m "$@"
}

run_tests() {
    "${CC:-cc}" -std=c11 -O2 -Wall -Wextra -pedantic pocket/demo.c -lm -o "$MOTION_BUILD/pocket-demo"
    "$MOTION_BUILD/pocket-demo"
    "${CC:-cc}" -std=c11 -O2 -Wall -Wextra -pedantic -fPIC -shared pocket/check.c -lm -o "$MOTION_BUILD/pocket-check.so"
    run_module pocket.check
    run_module pocket.recheck
    run_module unittest discover -v
    run_module field.check
    run_module meaning.lab_check
}

run_training() {
    run_module motion.walk --seeds 0 1 2 3 4 5 6 7 8 9
    run_module motion.train --seeds 0 1 2 3 4 5 6 7 8 9
    run_module motion.paired
    run_module motion.density --arm copies
    run_module motion.density --arm allowance
    for bits in 0 1 2
    do
        run_module motion.smaller --bits "$bits"
    done
    run_module meaning.lm
    run_module meaning.tokenize
    run_module meaning.tied
    run_module lexicon.models
    run_module lexicon.revise
    run_module decoder.model
    run_module decoder.model --drift
    run_module decoder.duration
    run_module phrases.models
}

run_saved_evaluations() {
    run_module motion.terrain
    run_module motion.compare
    run_module motion.scale
    run_module motion.assess --pilot
    run_module motion.assess
    run_module meaning.exact
    run_module meaning.evaluate
    run_module meaning.threshold
    run_module meaning.tied_scores
    run_module meaning.scale
    run_module meaning.lab_export
    run_module meaning.transfer --pilot
    run_module meaning.transfer
    run_module meaning.small_transfer
    run_module lexicon.evaluate
    run_module lexicon.change_test
    run_module lexicon.cooperate
    run_module lexicon.embodied
    run_module binary.evaluate
    run_module binary.repair
    run_module binary.contact
    run_module binary.replicate
    run_module binary.compress
    run_module binary.sensors
    run_module decoder.evaluate
    run_module decoder.evaluate --drift
    run_module decoder.duration --collect
    run_module phrases.evaluate
    run_module phrases.physical
    run_module phrases.wires
}

run_followups() {
    run_module motion.density
    run_module motion.short_test
    run_module motion.routes
    run_module motion.tiny
    run_module motion.robustness
    run_module field.export
    run_module field.summary
}

run_diagnostics() {
    run_module motion.capacity
    run_module motion.retries
    run_module motion.visits
}

run_enumeration() {
    run_module binary.search
    run_module binary.change
    run_module binary.pool
}

case "$command" in
    pages)
        run_module field.export
        run_module field.summary
        run_module meaning.lab_export
        exit 0 ;;
    browser)
        node test-viewer.cjs
        node test-signals.cjs
        node field/browser.cjs
        node meaning/browser.cjs
        node field/summary.cjs
        exit 0 ;;
esac

sh motion/build.sh
case "$command" in
    checks) run_tests ;;
    retrain-check) run_module retrain_check ;;
    train) run_training ;;
    enumerate) run_enumeration ;;
    scores) run_saved_evaluations ;;
    followups) run_followups ;;
    diagnostics) run_diagnostics ;;
    all)
        run_training
        run_enumeration
        run_saved_evaluations
        run_followups
        run_diagnostics
        run_tests ;;
esac
