#include "agent.hpp"

// noise-free messages are the entire stored bit pattern, if present.
// control codes: 1 silence, 2 stale final packet, 3 erase between mazes,
// 4 no updates in the listener (ignore packets), 5 scrambled message bits.
extern "C" int organism(int bits, int kind, int pop, const double *weights, int batch, int stride,
                        const int *worlds, int control, double *payoff, int *details, int *traces,
                        int span) {
    if (bits < 0 || bits > LIMIT || kind < 0 || kind > 9 || stride < META + 10 || control < 0 ||
        control > 5 || (traces && (pop != 1 || batch != 1)))
        return 1;
    const int motion = movement_size(bits), dim = motion + 12 + bits;
    std::vector<int> marks(stride);
    Agent actor;
    actor.kind = kind;
    actor.bits = bits;
    for (int i = 0; i < pop; ++i) {
        actor.policy.build(bits, weights + dim * i, kind);
        actor.q = weights + dim * i + motion;
        for (int j = 0; j < batch; ++j) {
            auto a = worlds + j * stride * 4;
            auto b = a + stride, c = b + stride, d = c + stride;
            auto log = [&](int k) { return traces ? traces + k * span * 5 : nullptr; };
            auto listen = [&](const Run &speaker) {
                int packet = speaker.escape ? speaker.reg.value : -1;
                if (control == 1 || control == 4)
                    packet = -1;
                if (control == 5 && packet >= 0)
                    packet ^= (1 << a[8]) - 1;
                return actor.update(Register{}, packet, a[8], 0);
            };
            Run episode[5];
            episode[0] = play(actor, a, {}, marks.data(), false, false, log(0));
            episode[1] = play(actor, b, listen(episode[0]), marks.data(), false, true, log(1));
            auto memory = (control == 3 ? Register{} : episode[0].reg);
            episode[2] = play(actor, c, memory, marks.data(), false, true, log(2));
            episode[3] = play(actor, c, memory, marks.data(), true, false, log(3));
            episode[4] = play(actor, d, listen(episode[control == 2 ? 0 : 3]), marks.data(), true,
                              true, log(4));
            int successes = 0;
            double speed = 0.;
            const int *rooms[5] = {a, b, c, c, d};
            for (int k = 0; k < 5; ++k) {
                const auto &e = episode[k];
                successes += e.escape;
                if (e.escape)
                    speed += 1. - double(e.steps) / rooms[k][4];
                if (details)
                    e.dump(details + 35 * (i * batch + j) + 7 * k);
            }
            // Only successes and time of successful escapes determine fitness.
            payoff[i * batch + j] = .12 * successes + .35 * (successes == 5) + .01 * speed;
        }
    }
    return 0;
}
