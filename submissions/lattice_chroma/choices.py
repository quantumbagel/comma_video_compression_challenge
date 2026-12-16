"""An enumerative code for a subset of 600 pairs and one of 48 fields per pair."""

from math import comb

N, K = 600, 48


def size(n):
    # Least significant ten bits specify the number of nonzero choices.
    return (10 + (comb(N, n) * K**n - 1).bit_length() + 7) // 8


def pack(seq):
    if len(seq) != N or any(int(v) not in range(K + 1) for v in seq):
        raise ValueError("invalid chroma indices")
    n = rank = digits = 0
    for i, v in enumerate(seq):
        if v:
            n += 1
            rank += comb(i, n)
            digits = K * digits + int(v) - 1
    word = ((rank * K**n + digits) << 10) | n
    return word.to_bytes(size(n), "little")


def unpack(buf):
    n = int.from_bytes(buf[:2], "little") & 1023
    if n > N or len(buf) < size(n):
        raise ValueError("bad code count or truncated chroma data")
    word = int.from_bytes(buf[: size(n)], "little") >> 10
    rank, digits = divmod(word, K**n)
    if rank >= comb(N, n):
        raise ValueError("invalid subset rank")
    seq = [0] * N
    left = n
    for i in reversed(range(N)):
        if not left:
            break
        v = comb(i, left)
        if v <= rank:
            digits, code = divmod(digits, K)
            seq[i] = code + 1
            rank -= v
            left -= 1
    assert not (rank or digits or left)
    return seq, buf[size(n) :]


def wrap(data, codes):
    if data[:4] != b"TG1\x03":
        raise ValueError("expected neural TG1")
    return b"TC1" + pack(codes) + data[3:]


def unwrap(data):
    if data[:3] != b"TC1":
        raise ValueError("expected TC1")
    codes, rest = unpack(data[3:])
    return codes, b"TG1" + rest
