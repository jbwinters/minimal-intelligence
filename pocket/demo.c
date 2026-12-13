/* Compile with cc -std=c11 -O2 pocket/demo.c -lm -o pocket-demo
 * All information about the geometry and goal stays in this simulator. */
#include "agent.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double uniform_draw(uint64_t *s) {
    uint64_t z = (*s += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return (double)((z ^ (z >> 31)) >> 11) * 0x1.0p-53;
}

/* The test harness supplies worlds in the format used by motion/game.py.
 * Each tile has four edges and a picture or a ground/exit sentinel.
 * Marks use one byte per tile here, of which one bit is significant.
 * log needs room for (step limit + 1) records of five integers, or NULL.
 * Valid maps have at least one way out of every tile. */
static void walk_room(Pocket *p, const int *map, uint8_t *marks, int out[7], int *log,
                      int one_attempt, int remember_failures) {
    int tile = map[1], heading = map[2], limit = map[4];
    uint64_t stream = (uint32_t)map[3];
    int opened = 0, steps = 0, presses = 0, first = -1, hit = -1;
    memset(marks, 0, (size_t)map[0]);
    for (;;) {
        const int *cell = map + 9 + 5 * tile;
        if (log) {
            int row[] = {tile, heading, marks[tile] & 1,
                         (p->flags & POCKET_VALID) ? (int)p->memory : -1, opened};
            memcpy(log + 5 * steps, row, sizeof row);
        }
        if ((opened && cell[4] == -2) || steps >= limit)
            break;
        /* Optional five-escape intervention only. Bit 1 means a rejected
         * switch. The ordinary private-picture demo uses just bit 0. */
        if (cell[4] >= 0 && !(marks[tile] & 2) && pocket_press(p, (uint16_t)cell[4], opened)) {
            if (opened || presses == 2 * map[5])
                break;
            if (!presses)
                first = tile;
            ++steps;
            ++presses;
            opened = tile == map[6];
            if (opened)
                hit = steps;
            if (remember_failures && !opened)
                marks[tile] |= 2;
            pocket_outcome(p, (uint16_t)cell[4], opened ? 1 : -1);
            if (log) {
                int row[] = {tile, heading, marks[tile] & 1,
                             (p->flags & POCKET_VALID) ? (int)p->memory : -1, opened};
                memcpy(log + 5 * steps, row, sizeof row);
            }
            if ((one_attempt && !opened) || steps == limit)
                break;
        }
        int near[4];
        for (int k = 0; k < 4; ++k) {
            int adjacent = cell[(heading + k) % 4];
            near[k] = adjacent < 0 ? -1 : (marks[adjacent] & 1);
        }
        uint8_t mark = marks[tile] & 1;
        int turn = pocket_move(&mark, near, uniform_draw(&stream));
        marks[tile] = (marks[tile] & 2) | mark;
        if (turn < 0)
            break;
        heading = (heading + turn) % 4;
        tile = cell[heading];
        ++steps;
    }
    int result[] = {
        opened && map[9 + 5 * tile + 4] == -2,          opened, steps, presses, first, hit,
        (p->flags & POCKET_VALID) ? (int)p->memory : -1};
    memcpy(out, result, sizeof result);
}

void pocket_walk(Pocket *p, const int *map, uint8_t *marks, int out[7], int *log) {
    walk_room(p, map, marks, out, log, p->flags & POCKET_LISTENER, 0);
}

#ifndef POCKET_LIBRARY
/* Tiny demonstration generator. Each 5 by 5 room gets a random start,
 * exit and four private pictures. Its open floor differs from the maze
 * generator used to obtain the research scores. */
static void make_room(int *map, uint64_t *rng, int goal, int listener, int changed) {
    const int left[] = {1, 2, 4, 8}, right[] = {0x31, 0x26, 0x43, 0xb0};
    int order[25];
    for (int i = 0; i < 25; ++i) {
        order[i] = i;
        int *cell = map + 9 + 5 * i;
        cell[0] = i >= 5 ? i - 5 : -1;
        cell[1] = i % 5 < 4 ? i + 1 : -1;
        cell[2] = i < 20 ? i + 5 : -1;
        cell[3] = i % 5 > 0 ? i - 1 : -1;
        cell[4] = -1;
    }
    for (int i = 24; i > 0; --i) {
        int j = (int)(uniform_draw(rng) * (i + 1)), tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
    }
    int meta[] = {25,
                  order[4],
                  (int)(uniform_draw(rng) * 4),
                  (int)(uniform_draw(rng) * 2147483647),
                  392,
                  4,
                  order[goal],
                  -1,
                  16};
    memcpy(map, meta, sizeof meta);
    map[9 + 5 * order[5] + 4] = -2;
    for (int i = 0; i < 4; ++i)
        map[9 + 5 * order[i] + 4] = listener ? right[(i + changed) % 4] : left[i];
}

int main(void) {
    Pocket a, b;
    pocket_init(&a);
    pocket_init(&b);
    uint64_t rng = 17;
    int map[9 + 5 * 25], result[7], wins = 0;
    uint8_t marks[25];
    printf("%zu model bytes shared, %zu bytes per agent, plus local tile marks\n",
           sizeof pocket_model, sizeof a);
    for (int j = 0; j < 64; ++j) {
        if (j == 32)
            puts("Hidden switch pairing changed");
        int goal = (int)(uniform_draw(&rng) * 4);
        make_room(map, &rng, goal, 0, 0);
        pocket_room(&a);
        pocket_walk(&a, map, marks, result, NULL);
        int word = result[0] ? pocket_report(&a) : -1;
        make_room(map, &rng, goal, 1, j >= 32);
        int won = 0;
        if (word >= 0) {
            pocket_listen(&b, (unsigned)word);
            pocket_walk(&b, map, marks, result, NULL);
            if (result[3]) {
                pocket_ack(&a, result[1]);
                pocket_ack(&b, result[1]);
            }
            won = result[0];
        }
        wins += won;
        putchar(won ? '+' : '.');
        if (j % 8 == 7) {
            printf("  rounds %2d to %2d   %d/8 joint escapes\n", j - 6, j + 1, wins);
            wins = 0;
        }
    }
    return EXIT_SUCCESS;
}
#endif
