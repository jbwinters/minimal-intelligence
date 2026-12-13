#ifndef POCKET_AGENT_H
#define POCKET_AGENT_H

/* Four pictures, four signals and one mark bit per tile.
 * C11. No heap, dependencies beyond -lm, or network access.
 * The caller owns the environment, heading and source of random numbers.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>

/* Byte-for-byte copy of binary/compact-17.bin, tested by pocket.check.
 * Header 0x49 = 4-bit weights, restricted architecture, one mark bit.
 * Signed nibbles follow, low nibble first. */
static const uint8_t pocket_model[] = {0x49, 0xc0, 0x1e, 0x10, 0x4c, 0x1b, 0xf1, 0x1f, 0x5d, 0x03};

typedef struct {
    uint16_t picture[4]; /* In order of first admission */
    uint16_t available;  /* Row major 4 by 4 matrix */
    uint16_t memory;     /* One temporary picture */
    uint8_t count;
    uint8_t flags; /* Choice, row, pending, memory valid, listening */
} Pocket;

enum { POCKET_PENDING = 16, POCKET_VALID = 32, POCKET_LISTENER = 64 };

static inline int pocket_w(unsigned i) {
    unsigned x = (pocket_model[1 + i / 2] >> (4 * (i % 2))) & 15;
    return (int)(x ^ 8) - 8;
}

/* Start a partnership. Each participant has its own state. */
static inline void pocket_init(Pocket *p) { *p = (Pocket){.available = UINT16_MAX}; }

/* Call once at the start of each new maze. Keeps learned associations. */
static inline void pocket_room(Pocket *p) { p->flags = 0; }

/* Input is local and relative to the current heading. Supply the current
 * mark in *here and four adjacent marks (wall = -1) in forward, right,
 * backward, left order. The draw is uniform in [0,1). Returns a turn and
 * writes the new mark on the tile being left. A trapped agent returns -1. */
static inline int pocket_move(uint8_t *here, const int near[4], double draw) {
    double cumulative[4], total = 0;
    for (int j = 0; j < 4; ++j) {
        if (near[j] >= 0) {
            int turn = j == 0 ? pocket_w(0) : j == 2 ? pocket_w(1) : 0;
            total += exp(2.0 * (turn + pocket_w(2) * near[j]));
        }
        cumulative[j] = total;
    }
    if (total == 0)
        return -1;
    *here = pocket_w(3) + pocket_w(4) * (*here) > 0;
    for (int j = 0; j < 4; ++j)
        if (draw * total < cumulative[j])
            return j;
    return -1;
}

/* Supply +1 for a successful press, -1 for a wrong one. Zero means a
 * local picture selected through a message. */
static inline void pocket_outcome(Pocket *p, uint16_t view, int feedback) {
    if (pocket_w(9) + pocket_w(10) * feedback > 0) {
        p->flags |= POCKET_VALID;
        p->memory = view;
    } else {
        p->flags &= ~POCKET_VALID;
    }
}

/* Exact local recognition and admission, provided as part of the task. */
static inline int pocket_admit(Pocket *p, uint16_t view) {
    for (int i = 0; i < p->count; ++i)
        if (p->picture[i] == view)
            return i;
    if (p->count == 4)
        return -1;
    p->picture[p->count] = view;
    return p->count++;
}

/* Select first available column of a row. Save both addresses until ack. */
static inline int pocket_select(Pocket *p, unsigned row) {
    if (row >= 4)
        return -1;
    unsigned mask = (p->available >> (4 * row)) & 15;
    int col = 0;
    while (col < 4 && !(mask & (1u << col)))
        ++col;
    if (col == 4)
        col = 0;
    p->flags = (p->flags & (POCKET_VALID | POCKET_LISTENER)) | POCKET_PENDING | (row << 2) | col;
    return col;
}

/* Scout after escaping. A negative return means there is no report. */
static inline int pocket_report(Pocket *p) {
    if (!(p->flags & POCKET_VALID))
        return -1;
    int row = pocket_admit(p, p->memory);
    return row < 0 ? -1 : pocket_select(p, (unsigned)row);
}

/* Listener before walking. Returns the local slot it will look for. */
static inline int pocket_listen(Pocket *p, unsigned word) {
    if (word >= 4)
        return -1;
    p->flags = POCKET_LISTENER;
    int slot = pocket_select(p, word);
    if (slot < p->count)
        pocket_outcome(p, p->picture[slot], 0);
    return slot;
}

/* Call on arrival at a switch. The listener gets one attempt, and fills
 * its private catalogue only during the search preceding that attempt. */
static inline bool pocket_press(Pocket *p, uint16_t view, bool opened) {
    if ((p->flags & POCKET_LISTENER) && !opened) {
        unsigned slot = p->flags & 3;
        bool waiting = slot >= p->count;
        pocket_admit(p, view);
        if (slot >= p->count)
            return false;
        if (waiting)
            pocket_outcome(p, view, 0);
    }
    int valid = !!(p->flags & POCKET_VALID);
    int match = 0; /* Eight times the supplied signed similarity */
    if (valid) {
        match = 8;
        uint16_t x = p->memory ^ view;
        while (x) {
            --match;
            x &= x - 1;
        }
    }
    return 8 * (pocket_w(5) + valid * pocket_w(6) + opened * pocket_w(8)) + match * pocket_w(7) > 0;
}

/* Call on both participants only when the listener actually pressed.
 * Each reads its own table, remembered selection and the common reply. */
static inline void pocket_ack(Pocket *p, bool hit) {
    if (!(p->flags & POCKET_PENDING))
        return;
    unsigned col = p->flags & 3, row = (p->flags >> 2) & 3;
    unsigned count = 0;
    for (unsigned i = col; i < 16; i += 4)
        count += (p->available >> i) & 1;
    uint16_t next = 0;
    for (unsigned i = 0; i < 16; ++i) {
        int old = (p->available >> i) & 1;
        int value = pocket_w(11) + pocket_w(12) * (i % 4 == col) + pocket_w(13) * (i / 4 == row) +
                    pocket_w(14) * hit + pocket_w(15) * old + pocket_w(16) * (count == 1);
        if (value > 0)
            next |= 1u << i;
    }
    p->available = next;
    p->flags &= ~POCKET_PENDING;
}

#endif
