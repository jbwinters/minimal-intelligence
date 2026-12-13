#include "agent.hpp"

// Evaluate only the first listener with three counterfactual packets. No
// information about the goal is conveyed except in the manipulated stimulus.
extern "C" int intervene(int bits, int pop, const double *weights, int batch, int stride,
                         const int *worlds, int *details) {
    if (bits < 0 || bits > LIMIT)
        return 1;
    const int motion = movement_size(bits), dim = motion + 12 + bits;
    std::vector<int> marks(stride);
    Agent actor;
    actor.kind = 0;
    actor.bits = bits;
    for (int i = 0; i < pop; ++i) {
        actor.policy.build(bits, weights + dim * i, 0);
        actor.q = weights + dim * i + motion;
        for (int j = 0; j < batch; ++j) {
            auto room = worlds + (4 * j + 1) * stride;
            for (int stimulus = 0; stimulus < 3; ++stimulus) {
                int packet = stimulus == 2 ? -1 : room[META + 5 * room[6 + stimulus] + 4];
                Register mem = actor.update(Register{}, packet, room[8], 0);
                auto e = play(actor, room, mem, marks.data(), false, true);
                e.dump(details + 21 * (i * batch + j) + 7 * stimulus);
            }
        }
    }
    return 0;
}

// Each candidate is a physical picture in the listener's own ordering.
// These are counterfactual rollouts. Only the selected result reaches an agent.
extern "C" int alternatives(int bits, const double *weights, int batch, int stride,
                            const int *worlds, int count, const int *pictures, int *details) {
    if (bits < 0 || bits > LIMIT || count < 1 || count > 8 || stride < META + 10)
        return 1;
    std::vector<int> marks(stride);
    Agent actor;
    actor.kind = 0;
    actor.bits = bits;
    actor.policy.build(bits, weights, 0);
    actor.q = weights + movement_size(bits);
    for (int j = 0; j < batch; ++j) {
        auto room = worlds + (4 * j + 1) * stride;
        for (int a = 0; a < count; ++a) {
            int packet = pictures[j * count + a];
            Register memory = actor.update(Register{}, packet, room[8], 0);
            auto report = play(actor, room, memory, marks.data(), false, true);
            report.dump(details + 7 * (j * count + a));
        }
    }
    return 0;
}
