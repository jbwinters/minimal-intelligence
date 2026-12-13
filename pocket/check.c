/* Minimal bindings for an independent replay of a complete pair. */
#define POCKET_LIBRARY
#include "demo.c"

size_t state_size(void) { return sizeof(Pocket); }
const uint8_t *payload(void) { return pocket_model; }
void start(Pocket *p) { pocket_init(p); }
void new_room(Pocket *p) { pocket_room(p); }
int report(Pocket *p) { return pocket_report(p); }
int listen(Pocket *p, int word) { return pocket_listen(p, (unsigned)word); }
void acknowledge(Pocket *p, int ok) { pocket_ack(p, !!ok); }

/* A separate, single-room simulator entry point for the older five-escape
 * task. It carries one picture directly rather than a four-symbol code. */
void recall(const int *map, int memory, int one, int protect, uint8_t *marks, int *out) {
    Pocket controller;
    pocket_init(&controller);
    if (memory >= 0)
        pocket_outcome(&controller, (uint16_t)memory, 0);
    walk_room(&controller, map, marks, out, NULL, one, protect);
}

void table(uint16_t *out, int row, int col, int ack) {
    for (uint32_t x = 0; x < 65536; ++x) {
        Pocket p = {.available = (uint16_t)x, .flags = POCKET_PENDING | (row << 2) | col};
        pocket_ack(&p, !!ack);
        out[x] = p.available;
    }
}
