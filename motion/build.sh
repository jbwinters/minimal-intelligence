#!/bin/sh
# Each Python entry point loads a small C ABI from this directory.
set -eu
cd "$(dirname "$0")/.."
out="${MOTION_BUILD:-$HOME/scratch/minimal-intelligence-motion}"
mkdir -p "$out"
export TMPDIR="$out"

build_kernel() {
    name="$1"
    shift
    temporary="$out/$name.$$.so"
    "${CXX:-g++}" -std=c++17 -O3 -Wall -Wextra -fPIC -shared "$@" -o "$temporary"
    mv "$temporary" "$out/$name.so"
}

for unit in walk actor probe binary pooled contact
do
    build_kernel "$unit" "motion/$unit.cpp"
done
# Identical actor code, with success determined by picture class instead of position.
build_kernel copies -DREPEATED_PICTURES motion/actor.cpp
