#include "association.hpp"

namespace {
inline unsigned unique(unsigned state, unsigned col) {
    unsigned x = (state >> col) & 0x1111u;
    return x && !(x & (x - 1));
}
} // namespace

// The table selects between two local transition functions using one bit
// computed from the current column, before either player makes any edits.
extern "C" int shared_scores(int n, int t, const uint8_t *trials, int count, const uint64_t *ids,
                             int *scores) {
    if (n < 1 || t < 2 || t % 2 || count < 1 || static_cast<int64_t>(n) * t > 100000000)
        return 1;
    for (int j = 0; j < 2 * n * t; ++j)
        if (trials[j] >= 4)
            return 2;
    for (int i = 0; i < count; ++i) {
        uint64_t code = ids[i];
        if (code >> 33)
            return 3;
        const LUT gates[2] = {compile(code & 65535u), compile((code >> 16) & 65535u)};
        const uint8_t *ptr = trials;
        int early = 0, late = 0;
        for (int row = 0; row < n; ++row) {
            unsigned a = (code >> 32) * 65535u, b = a;
            for (int phase = 0; phase < 2; ++phase) {
                int sum = 0;
                for (int j = 0; j < t / 2; ++j) {
                    unsigned s = *ptr++, target = *ptr++;
                    unsigned msg = choose(a, s);
                    unsigned act = choose(b, msg);
                    unsigned hit = act == target;
                    sum += hit;
                    a = gates[unique(a, msg)][16 * hit + 4 * s + msg](a);
                    b = gates[unique(b, act)][16 * hit + 4 * msg + act](b);
                }
                (phase ? late : early) += sum;
            }
        }
        scores[2 * i] = early;
        scores[2 * i + 1] = late;
    }
    return 0;
}
