#pragma once

// Exhaustive search on 4-by-4 binary association tables. A low nibble
// represents one row. Both players use the same policy and different state.
#include <algorithm>
#include <array>
#include <cstdint>

namespace {
struct Write {
    uint16_t zero, one;
    uint16_t operator()(uint16_t old) const {
        return static_cast<uint16_t>((zero & ~old) | (one & old));
    }
};
inline unsigned choose(unsigned state, unsigned row) {
    // Flags are stored in ascending tie priority. Bit four supplies a
    // sentinel which maps to the first entry when the row is all zeros.
    return __builtin_ctz(((state >> (4 * row)) & 15u) | 16u) & 3u;
}
using LUT = std::array<Write, 32>;
LUT compile(unsigned rule) {
    LUT out{};
    for (unsigned context = 0; context < 32; ++context) {
        unsigned r = (context >> 2) & 3u, c = context & 3u;
        for (unsigned j = 0; j < 16; ++j) {
            unsigned ix = (context & 16u) / 4u + 2 * ((j >> 2) == r) + ((j & 3u) == c);
            out[context].zero |= ((rule >> ix) & 1u) << j;
            out[context].one |= ((rule >> (ix + 8)) & 1u) << j;
        }
    }
    return out;
}
} // namespace
