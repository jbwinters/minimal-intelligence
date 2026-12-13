#include "policy.hpp"

constexpr int NSTAT = 11;

// Input records contain n, start, initial heading, stream seed, n rows of 4 neighbors.
// Trace storage is optional and enabled only for a single policy on a single maze.
extern "C" int walk(int bits, int kind, int population, const Real *weights, int batch, int stride,
                    const int *graphs, int budget, Real *results, int *trace) {
    if (bits < 0 || bits > LIMIT || kind < 0 || kind > 9 || budget < 1 ||
        (trace && (population != 1 || batch != 1)))
        return 1;
    int dim = movement_size(bits);
    std::vector<int> marks(stride / 4);
    std::vector<unsigned char> seen(stride / 4);
    Policy p;
    for (int i = 0; i < population; ++i) {
        p.build(bits, weights + dim * i, kind);
        for (int j = 0; j < batch; ++j) {
            const int *g = graphs + stride * j;
            int n = g[0], pos = g[1], dir = g[2];
            if (n < 2 || 4 + 4 * n > stride || pos < 0 || pos >= n || dir < 0 || dir > 3)
                return 2;
            Random rng{static_cast<uint32_t>(g[3])};
            std::fill_n(marks.begin(), n, 0);
            std::fill_n(seen.begin(), n, 0);
            seen[pos] = 1;
            int found = 0, steps = 0, limit = n * budget;
            int64_t sum = 0;
            Real *out = results + NSTAT * (i * batch + j);
            int checkpoints[5] = {n, 2 * n, 4 * n, 8 * n, 16 * n};
            int next = 0, t95 = limit;
            if (trace)
                trace[0] = pos;
            while (steps < limit && found < n - 1) {
                auto adj = g + 4 + 4 * pos;
                dir = decide(p, kind, dir, adj, marks.data(), pos, rng);
                if (dir < 0 || dir > 3 || adj[dir] < 0 || adj[dir] >= n)
                    return 3;
                pos = adj[dir];
                ++steps;
                if (trace)
                    trace[steps] = pos;
                if (!seen[pos]) {
                    seen[pos] = 1;
                    ++found;
                    sum += steps;
                    if (20 * found >= 19 * (n - 1) && t95 == limit)
                        t95 = steps;
                }
                if (next < 5 && steps == checkpoints[next])
                    out[1 + next++] = Real(found) / (n - 1);
            }
            while (next < 5) {
                out[1 + next] = checkpoints[next] <= limit ? 1. : -1.;
                ++next;
            }
            const double frac = Real(found) / (n - 1);
            // Uniform hidden goal. No target information enters the policy.
            out[0] = frac - 0.5 * double(sum) / limit / (n - 1);
            out[6] = frac;
            out[7] = found == n - 1;
            out[8] = (Real(sum) + Real(n - 1 - found) * limit) / n / (n - 1);
            out[9] = steps;
            out[10] = Real(t95) / n;
        }
    }
    return 0;
}
