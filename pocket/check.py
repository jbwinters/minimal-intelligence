"""Check a C11 implementation using the original solver and a separate interpreter."""

import ctypes as c
from pathlib import Path

import numpy as np
import torch

from binary.contact import pack, room, tasks
from motion.native import BUILD
from motion.reference import replay
from motion.tiny import tiny_model


class Pocket(c.Structure):
    _fields_ = [
        ("pictures", c.c_uint16 * 4),
        ("available", c.c_uint16),
        ("memory", c.c_uint16),
        ("count", c.c_uint8),
        ("flags", c.c_uint8),
    ]


def load():
    lib = c.CDLL(str(BUILD / "pocket-check.so"))
    state = c.POINTER(Pocket)
    array = np.ctypeslib.ndpointer
    u8 = array(np.uint8, flags="C_CONTIGUOUS")
    i32 = array(np.int32, flags="C_CONTIGUOUS")
    u16 = array(np.uint16, flags="C_CONTIGUOUS")
    for name, result, args in [
        ("state_size", c.c_size_t, []),
        ("payload", c.POINTER(c.c_uint8), []),
        ("start", None, [state]),
        ("new_room", None, [state]),
        ("report", c.c_int, [state]),
        ("listen", c.c_int, [state, c.c_int]),
        ("acknowledge", None, [state, c.c_int]),
        ("pocket_walk", None, [state, i32, u8, i32, i32]),
        ("recall", None, [i32, c.c_int, c.c_int, c.c_int, u8, i32]),
        ("table", None, [u16, c.c_int, c.c_int, c.c_int]),
    ]:
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = result, args
    return lib


def tables(lib, weights):
    # Include unreachable table states, so even a change to an unusual
    # combination of inputs is detected.
    data = np.arange(65536, dtype=np.uint32)
    addr = np.arange(16)
    old = (data[:, None] >> addr) & 1
    c_table = np.empty(65536, np.uint16)
    bias, chosen, active, success, prior, solo = weights
    for row in range(4):
        for col in range(4):
            unique = old[:, col::4].sum(1) == 1
            a = (
                bias
                + chosen * (addr % 4 == col)
                + active * (addr // 4 == row)
                + prior * old
                + solo * unique[:, None]
            )
            for ack in range(2):
                lib.table(c_table, row, col, ack)
                expected = ((a + success * ack) > 0) @ (1 << addr)
                np.testing.assert_array_equal(c_table, expected)


def check_memory(p, photos, matrix):
    assert 0 <= p.count <= 4
    assert list(p.pictures)[: p.count] == [int(x) for x in photos if x >= 0]
    assert p.available == sum(int(bit) << i for i, bit in enumerate(matrix.flatten()))


def check_room(lib, agent, layout, world, params, side, expected, catalogue=None, choice=None):
    """Check one trajectory against both independent implementations."""
    trace = np.empty((layout[4] + 1, 5), np.int32)
    result = np.empty(7, np.int32)
    lib.pocket_walk(agent, layout, np.empty(layout[0], np.uint8), result, trace)
    np.testing.assert_array_equal(result, expected)
    _, route, _ = replay(params, 1, world, side, one=bool(side), catalogue=catalogue, wanted=choice)
    np.testing.assert_array_equal(trace[: result[2] + 1], route)
    return result


def main():
    torch.set_num_threads(1)
    lib = load()
    blob = (Path(__file__).resolve().parents[1] / "binary/compact-17.bin").read_bytes()
    assert bytes(lib.payload()[:10]) == blob
    assert lib.state_size() == c.sizeof(Pocket)
    n, t = 24, 64
    cases = tasks(n, t, 4, True, 215278)
    agent = tiny_model(1, blob, n)
    tables(lib, agent.send.w)
    histories = [(Pocket(), Pocket()) for _ in range(n)]
    for a, b in histories:
        lib.start(a)
        lib.start(b)
    actions = rooms = 0
    for j in range(t):
        worlds = [room(cases, i, j, 25800000) for i in range(n)]
        bank = pack(worlds)
        old_book = agent.other.copy()
        out = agent.step(bank, cases.randomizer[:, j], torch.zeros(n, dtype=torch.bool), True)
        for i, (a, b) in enumerate(histories):
            lib.new_room(a)
            scout = check_room(lib, a, bank[i, 0], worlds[i], agent.params, 0, out["speaker"][i])
            rooms += 1
            actions += int(scout[2])
            word = lib.report(a) if scout[0] else -1
            assert (word >= 0) == bool(out["present"][i])
            ok = False
            if word >= 0:
                assert word == int(out["sent"][i])
                choice = lib.listen(b, word)
                assert choice == int(out["choice"][i])
                listener = check_room(
                    lib,
                    b,
                    bank[i, 1],
                    worlds[i],
                    agent.params,
                    1,
                    out["listener"][i],
                    old_book[i].tolist(),
                    choice,
                )
                rooms += 1
                actions += int(listener[2])
                ok = bool(listener[0])
                assert bool(listener[3]) == bool(out["valid"][i])
                if listener[3]:
                    lib.acknowledge(a, int(listener[1]))
                    lib.acknowledge(b, int(listener[1]))
            assert ok == bool(out["success"][i])
            check_memory(a, agent.inventory[i], agent.send.state[i])
            check_memory(b, agent.other[i], agent.listen.state[i])
    print(f"{lib.state_size()} bytes per agent. 2,097,152 table updates matched.")
    print(f"{n * t:,} rounds, {rooms:,} rooms and {actions:,} actions matched.")


if __name__ == "__main__":
    main()
