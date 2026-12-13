#pragma once

// End-to-end agent. Uses the exact same unconstrained movement network as walk.cpp.
// No search, counter sensor, teacher actions, map, naming lesson or object IDs.
#include "policy.hpp"

namespace {
struct Register {
    int value = -1; // -1 means blank
    double match(int patch, int width) const {
        if (value < 0)
            return 0.;
        return 1. - 2. * __builtin_popcount(static_cast<unsigned int>(value ^ patch)) / width;
    }
};

struct Agent {
    Policy policy;
    const double *q;
    int bits, kind;
    // The candidate is either a packet (response=0) or the observed pattern
    // from a press (+1 for success, -1 for failure). No automatic storing.
    Register update(Register old, int candidate, int width, int response) const {
        if (candidate < 0)
            return old;
        const auto gates = q + 4 + bits;
        auto fires = [&](const double *w) {
            return w[0] + w[1] * (old.value >= 0) + w[2] * old.match(candidate, width) +
                       w[3] * response >
                   0;
        };
        if (!fires(gates))
            return Register{};
        return fires(gates + 4) ? Register{candidate} : old;
    }
    bool press(Register mem, int patch, int width, bool open, int mark) const {
        double v = q[0] + q[1] * (mem.value >= 0) + q[2] * mem.match(patch, width) + q[3] * open;
        for (int k = 0; k < bits; ++k)
            v += q[4 + k] * ((mark >> k) & 1);
        return v > 0;
    }
};

// Room: n vertices, initial vertex, heading, rng seed, step limit, count,
// old and alternate switch positions, patch width, then 5 entries per tile:
// four ports and an observation (-2 for exit, -1 for ground, otherwise patch).
struct Run {
    Register reg;
    int escape = 0, open = 0, steps = 0, presses = 0, first = -1, hit = -1;
    void dump(int *ptr) const {
        ptr[0] = escape;
        ptr[1] = open;
        ptr[2] = steps;
        ptr[3] = presses;
        ptr[4] = first;
        ptr[5] = hit;
        ptr[6] = reg.value;
    }
};
constexpr int META = 9;
// Optional apparatus for the no-lesson experiment. Filled only while the
// agent is standing on a switch and still looking for its first press.
struct Catalogue {
    int *entries;
    int count, wanted, recognition;
    bool ready() const { return entries[wanted] >= 0; }
    int recognize(int pattern) const {
        if (!recognition)
            return pattern;
        const int allowance = (recognition == 2 && entries[count - 1] >= 0) ? 16 : 2;
        int shortest = allowance + 1, result = pattern;
        for (int i = 0; i < count && entries[i] >= 0; ++i) {
            int d = __builtin_popcount(static_cast<unsigned>(pattern ^ entries[i]));
            if (d < shortest) {
                shortest = d;
                result = entries[i];
            }
        }
        return result;
    }
    void see(int pattern) {
        for (int i = 0; i < count; ++i) {
            if (entries[i] == pattern)
                break;
            if (entries[i] < 0) {
                entries[i] = pattern;
                break;
            }
        }
    }
};
inline Run play(const Agent &actor, const int *room, Register memory, int *marks, bool changed,
                bool one, int *track = nullptr, Catalogue *library = nullptr) {
    int n = room[0], at = room[1], dir = room[2], limit = room[4], width = room[8];
    int target = room[changed ? 7 : 6];
    Random rng{static_cast<uint32_t>(room[3])};
    std::fill_n(marks, n, 0);
    Run v;
    v.reg = memory;
    auto record = [&]() {
        if (track) {
            auto x = track + 5 * v.steps;
            x[0] = at;
            x[1] = dir;
            x[2] = marks[at];
            x[3] = v.reg.value;
            x[4] = v.open;
        }
    };
    record();
    while (true) {
        auto cell = room + META + 5 * at;
        int patch = cell[4];
        if (patch == -2 && v.open) {
            v.escape = 1;
            return v;
        }
        if (v.steps >= limit)
            return v;
        if (library && patch >= 0)
            patch = library->recognize(patch);
        if (library && patch >= 0 && !v.presses) {
            bool before = library->ready();
            library->see(patch);
            if (!before && library->ready())
                v.reg = actor.update(Register{}, patch, width, 0);
        }
        if (patch >= 0 && (!library || library->ready()) &&
            actor.press(v.reg, patch, width, v.open, marks[at])) {
            if (v.open || v.presses >= room[5] * 2)
                return v;
            if (!v.presses)
                v.first = at;
            ++v.steps;
            ++v.presses;
#ifdef REPEATED_PICTURES
            v.open = patch == room[META + 5 * target + 4];
#else
            v.open = at == target;
#endif
            if (v.open)
                v.hit = v.steps;
            v.reg = actor.update(v.reg, patch, width, v.open ? 1 : -1);
            record();
            if ((!v.open && one) || v.steps >= limit)
                return v;
        }
        // The two outputs are press-or-skip and a turn. Each arrival permits
        // one press. Pressing and then walking costs two actions.
        dir = decide(actor.policy, actor.kind, dir, cell, marks, at, rng);
        at = cell[dir];
        ++v.steps;
        record();
    }
}
} // namespace
