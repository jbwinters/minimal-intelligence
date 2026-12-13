"""Common on-disk format for the full and restricted maze controllers."""

import numpy as np

from motion.game import size
from motion.smaller import Restricted

COMMUNICATION = 6
COMPACT_FLAG = 0x08
COMPACT_WIDTHS = (4, 5, 6, 8)


class CoefficientOverflow(ValueError):
    """A valid set of weights needs a wider signed representation."""


def _layout(bits, width, compact):
    """Return the number of movement logits and the total coefficient count."""
    widths = COMPACT_WIDTHS if compact else range(4, 9)
    if bits not in range(3) or width not in widths:
        raise ValueError("invalid mark count or coefficient width")
    if compact:
        return 2 + bits, Restricted.count(bits) + COMMUNICATION
    return 4 + 5 * bits, size(bits) + COMMUNICATION


def encode_weights(bits, width, trained, *, compact):
    """Store quantized movement logits, integer gates and communication weights."""
    movement, count = _layout(bits, width, compact)
    logits, gates = trained
    if len(logits) != movement or len(gates) != count - movement:
        raise ValueError("wrong number of coefficients")
    rounded = np.rint(np.asarray(logits) * 2.0 ** (width - 5))
    limit = 1 << (width - 1)
    if not all(-limit <= x < limit for x in (*rounded, *gates)):
        raise CoefficientOverflow("coefficient out of range")
    coeff = rounded.astype(int).tolist() + gates
    # Bits 0–2 count tile marks, bit 3 selects wiring, bits 4–7 give the width.
    header = (width << 4) | (COMPACT_FLAG if compact else 0) | bits
    mask = (1 << width) - 1
    value = sum((v & mask) << (width * i) for i, v in enumerate(coeff))
    return bytes([header]) + value.to_bytes((count * width + 7) // 8, "little")


def decode_weights(blob, *, compact):
    """Check the header and padding before sign-extending each coefficient."""
    if not blob or bool(blob[0] & COMPACT_FLAG) != compact:
        raise ValueError("missing header or wrong controller family")
    bits, width = blob[0] & 7, blob[0] >> 4
    movement, count = _layout(bits, width, compact)
    if len(blob) != 1 + (count * width + 7) // 8:
        raise ValueError("wrong payload length")
    value = int.from_bytes(blob[1:], "little")
    if value >> (count * width):
        raise ValueError("nonzero padding bits")
    mask, sign = (1 << width) - 1, 1 << (width - 1)
    coeff = [(((value >> (width * i)) & mask) ^ sign) - sign for i in range(count)]
    logits = [x * 2.0 ** (5 - width) for x in coeff[:movement]]
    return bits, logits + coeff[movement:-COMMUNICATION], coeff[-COMMUNICATION:]
