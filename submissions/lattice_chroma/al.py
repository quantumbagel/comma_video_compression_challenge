"""Restore the motion section and shared AL2 entropy coding primitives."""

import numpy as np

import dz_bitcoder as bits
import dz_motion as motion


class LegacyEncoder:
    """Inverse of dz_bitcoder.Decoder."""

    def __init__(self):
        self.low, self.rng, self.out = 0, 0xFFFFFFFF, bytearray()

    def shift(self):
        if self.low >> 32:
            i = len(self.out) - 1
            while self.out[i] == 255:
                self.out[i] = 0
                i -= 1
            self.out[i] += 1
        self.out.append(self.low >> 24 & 255)
        self.low = self.low << 8 & 0xFFFFFFFF

    def bit(self, model, value):
        bound = (self.rng >> bits.PROB_BITS) * model.p0()
        if value:
            self.low += bound
            self.rng -= bound
        else:
            self.rng = bound
        model.update(value)
        while self.rng < 1 << 24:
            self.shift()
            self.rng <<= 8
        return value

    encode = bit

    def finish(self):
        for _ in range(4):
            self.shift()
        return bytes(self.out).rstrip(b"\0")


P, L = 24, 1 << 31
M = 1 << P


class ANS:
    """Read byte rANS symbols in reverse byte order."""

    def __init__(self, stream):
        self.data = bytearray(stream[:-5])
        self.state = int.from_bytes(stream[-5:], "little")

    def symbol(self, cdf):
        slot = self.state & (M - 1)
        value = int(cdf.searchsorted(slot, side="right")) - 1
        start = int(cdf[value])
        freq = int(cdf[value + 1]) - start
        self.state = (self.state >> P) * freq + slot - start
        while self.state < L:
            self.state = (self.state << 8) | self.data.pop()
        return value

    def finish(self):
        if self.state != L or self.data:
            raise ValueError("invalid final rANS state")


def table(bound, scale, mode):
    z = np.arange(-bound, bound + 1) / scale
    if mode == 0:
        p = np.exp(-0.5 * z * z)
    elif mode == 1:
        p = 1 / np.cosh(np.minimum(100, abs(z) * 0.907)) ** 2
    elif mode == 2:
        p = np.exp(-0.114 * z**4)
    else:
        p = (1 + z * z / 3) ** -3
    counts = np.rint((M - len(p)) * p.cumsum() / p.sum()).astype("int64")
    return np.r_[0, counts + np.arange(1, len(p) + 1)]


def carrier(blob):
    n, _, _ = motion.HEAD.unpack_from(blob)
    k = len(motion.KNOBS)
    offset = motion.HEAD.size + k
    head, data = blob[:offset], blob[offset:]
    x = np.zeros((n, k), np.int64)
    codec = ANS(data)
    raw = np.arange(257, dtype=np.int64) * (M // 256)

    def param():
        return codec.symbol(raw) - 128

    # Read the sparse channels first. Their support is signalled explicitly.
    active = np.ones_like(x, bool)
    for j in range(6, k):
        count = 0
        for t in range(n):
            split = M - M * (2 * count + 1) // (2 * t + 2)
            zero = codec.symbol(np.array([0, split, M]))
            active[t, j] = not zero
            count += zero

    features = []
    for j in [*range(6, k), *range(6)]:
        bound = 131071 if j == 0 else 1023
        if j == 0:
            base = ((param() << 8) + param() + 128) << 8
        else:
            base = 0
        # For dense channels, predict a running center. Regress each residual
        # on previously decoded channels with their slow drift removed.
        a = x[:, j]
        use = features if 0 < j < 6 else []
        mode, scale = param(), param() + 128
        weights = [param() for _ in use]
        cdf = table(bound, 2 ** (scale / 12), mode)
        center = base
        for t in range(n):
            if active[t, j]:
                pred = center + (sum(int(u[t]) * w for u, w in zip(use, weights)) + 16) // 32
                a[t] = codec.symbol(cdf) - bound + pred
                if j < 6:
                    center += (int(a[t]) - center + 4) // 8
        if j != 0:
            smooth = np.convolve(np.pad(a, 4, mode="edge"), np.ones(9, np.int64), mode="valid")
            features.append(a - (smooth + 4) // 9 if j < 6 else a)
    codec.finish()
    e = LegacyEncoder()
    motion._knob_pass(e, bits.Models(), x, head[-k:], True)
    return head + e.finish()
