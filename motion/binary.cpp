#include "association.hpp"

// Trial record holds (sender index, listener index of the same object).
extern "C" int binary_search_scores(int n, int t, const uint8_t *trials, int count, const int *ids,
                                    int *scores) {
    if (n < 1 || t < 1 || count < 1 || static_cast<int64_t>(n) * t > 100000000)
        return 1;
    for (int k = 0; k < 2 * n * t; ++k)
        if (trials[k] >= 4)
            return 2;
    for (int i = 0; i < count; ++i) {
        int rule = ids[i];
        if (rule < 0 || rule >= 131072)
            return 3;
        auto update = compile(rule);
        const uint8_t *step = trials;
        int score = 0;
        for (int team = 0; team < n; ++team) {
            unsigned a = (rule >> 16) * 65535u;
            unsigned b = a;
            for (int j = 0; j < t; ++j) {
                unsigned s = *step++, target = *step++;
                unsigned msg = choose(a, s);
                unsigned choice = choose(b, msg);
                unsigned hit = choice == target;
                score += hit;
                a = update[16 * hit + 4 * s + msg](a);
                b = update[16 * hit + 4 * msg + choice](b);
            }
        }
        scores[i] = score;
    }
    return 0;
}
