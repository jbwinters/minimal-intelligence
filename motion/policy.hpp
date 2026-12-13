#pragma once

// CPU kernel for local exploration. The scoring code can see the maze,
// the policy gets legal directions, its heading and up to five local marks.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int LIMIT = 5, STATES = 1 << LIMIT;
constexpr int movement_size(int bits) { return 4 + 5 * bits + bits * (bits + 1); }
using Real = double;

struct Random {
    uint64_t x;
    // SplitMix64. Separate stream per maze for matched random numbers.
    uint64_t draw() {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double unit() { return (draw() >> 11) * 0x1.0p-53; }
};

struct Policy {
    // Exactly tabulate the small affine network, avoiding expensive inner-loop exp.
    double pref[STATES][4][STATES];
    int next[STATES];
    void build(int bits, const Real *par, int kind) {
        int n = 1 << bits;
        for (int h = 0; h < n; ++h) {
            int z = 0;
            for (int i = 0; i < bits; ++i) {
                const auto *w = par + 4 + 5 * bits + i * (bits + 1);
                double a = w[0];
                for (int k = 0; k < bits; ++k)
                    a += w[1 + k] * ((h >> k) & 1);
                if (a > 0.)
                    z |= 1 << i;
            }
            next[h] = kind == 9 ? 0 : z;
            for (int a = 0; a < 4; ++a) {
                double s = par[a];
                for (int k = 0; k < bits; ++k)
                    if (kind != 8)
                        s += par[4 + a * bits + k] * ((h >> k) & 1);
                for (int m = 0; m < n; ++m) {
                    double v = s;
                    for (int k = 0; k < bits; ++k)
                        if (kind != 7)
                            v += par[4 + 4 * bits + k] * ((m >> k) & 1);
                    pref[h][a][m] = std::exp(std::clamp(v, -60., 60.));
                }
            }
        }
    }
};

inline int decide(const Policy &p, int kind, int dir, const int *adj, int *mark, int here,
                  Random &rng) {
    // kind 0 stochastic policy, 1 greedy, 2 uniform, 3 avoid U-turns,
    // 4 wall-following, 5 least visited, 6 cyclic port, 7..9 ablations.
    const int own = mark[here];
    if (kind == 4) {
        for (int a : {3, 0, 1, 2})
            if (adj[(dir + a) & 3] >= 0)
                return (dir + a) & 3;
    }
    if (kind == 5) {
        int best = -1;
        for (int a = 0; a < 4; ++a)
            if (adj[a] >= 0 && (best < 0 || mark[adj[a]] < mark[adj[best]]))
                best = a;
        ++mark[here];
        return best;
    }
    if (kind == 6) {
        for (int j = 0; j < 4; ++j) {
            int a = (own + j) & 3;
            if (adj[a] >= 0) {
                mark[here] = (a + 1) & 3;
                return a;
            }
        }
    }
    if (kind == 2 || kind == 3) {
        int choices[4], n = 0;
        for (int a = 0; a < 4; ++a)
            if (adj[a] >= 0 && (kind == 2 || a != ((dir + 2) & 3)))
                choices[n++] = a;
        return n ? choices[int(rng.unit() * n)] : ((dir + 2) & 3);
    }
    double probs[4], sum = 0., top = -1.;
    int best = -1;
    const auto &row = p.pref[own];
    for (int i = 0; i < 4; ++i) {
        int q = adj[(dir + i) & 3];
        if (q >= 0) {
            double w = row[i][mark[q]];
            sum += w;
            if (w > top) {
                best = i;
                top = w;
            }
        }
        probs[i] = sum;
    }
    mark[here] = p.next[own];
    if (kind == 1)
        return (dir + best) & 3;
    double u = rng.unit() * sum;
    return (dir + int(u >= probs[0]) + int(u >= probs[1]) + int(u >= probs[2])) & 3;
}
} // namespace
