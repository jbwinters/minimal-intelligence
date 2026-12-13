#include "agent.hpp"

// Simulate one party. No switch list is supplied before play. Only the
// receiver has a writable catalogue throughout its own walk.
extern "C" int encounter(int bits, const double *weights, int batch, int stride, const int *worlds,
                         int k, int receiver, int *memory, const int *queries, int *result,
                         int recognition) {
    if (bits < 0 || bits > LIMIT || stride < META + 10 || k < 2 || k > 8 || receiver < 0 ||
        receiver > 1 || recognition < 0 || recognition > 2)
        return 1;
    Agent actor;
    actor.kind = 0;
    actor.bits = bits;
    actor.policy.build(bits, weights, 0);
    actor.q = weights + movement_size(bits);
    std::vector<int> marks(stride);
    for (int i = 0; i < batch; ++i) {
        const int *map = worlds + (4 * i + receiver) * stride;
        if (map[5] != k || queries[i] < 0 || queries[i] >= k)
            return 2;
        Register prior{};
        Catalogue c{memory + i * k, k, queries[i], recognition};
        if (receiver && c.ready())
            prior = actor.update(prior, c.entries[c.wanted], map[8], 0);
        auto r = play(actor, map, prior, marks.data(), false, receiver, nullptr,
                      receiver ? &c : nullptr);
        r.dump(result + 7 * i);
    }
    return 0;
}
