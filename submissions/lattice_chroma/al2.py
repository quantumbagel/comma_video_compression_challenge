"""Restore renderer weights from the stored initial seed and quantized residuals."""

import struct

import numpy as np
import torch

import al
import dz_render as render


def basis(shapes, seed, skip):
    g = torch.Generator().manual_seed(seed)
    while skip:
        size = min(1 << 20, skip)
        torch.rand(size, generator=g)
        skip -= size
    result = {}
    for n, shape in shapes:
        if "norm" not in n:
            result[n] = (torch.rand(shape, generator=g).numpy() * 2 - 1).astype(
                np.float64
            )
    return result


def normal_table(s, fraction):
    z = (np.arange(-127, 128) - fraction / 8) / (2 ** (s / 12))
    p = np.exp(-0.5 * z * z)
    counts = np.rint((al.M - len(p)) * p.cumsum() / p.sum()).astype("int64")
    return np.r_[0, counts + np.arange(1, len(p) + 1)]


def pointwise(n, q, init, codec, updates):
    # Model the update conditionally on both sides of the pointwise matrix.
    name = n[: -len("pw.weight")]
    dw = q[name + "dw.weight"].reshape(len(q[n]), -1).astype(float)
    pw = q[n].reshape(len(dw), -1)
    dwbias = q[name + "dw.bias"]
    x0 = init[n].reshape(pw.shape)

    def standardize(a):
        return (a - a.mean()) / max(1e-6, a.std())

    def coeff():
        raw = np.arange(257, dtype=np.int64) * (al.M // 256)
        return codec.symbol(raw) - 128

    d = standardize(dw.mean(1))
    b = np.outer(standardize(updates[name + "pw.bias"]), standardize(dwbias))
    h = np.stack([x0.ravel(), np.broadcast_to(d, pw.shape).ravel(), b.ravel()], 1)
    w = [coeff() for _ in range(3)]
    center = np.rint((h @ np.array(w)).reshape(pw.shape) / 4).astype(int)

    norm = standardize(q[name + "norm.weight"])
    rms = standardize(np.sqrt((dw * dw).mean(1)))
    scale, wn, wd = coeff(), coeff() / 128, coeff() / 128
    prior = 2 ** (scale / 12)
    sd = np.exp(np.clip(norm[:, None] * wn + rms[None, :] * wd, -1, 1))
    accum = np.zeros(pw.shape[1])
    cache = {}
    for j, row in enumerate(pw):
        sigmas = np.rint(
            12 * np.log2(sd[j] * np.sqrt((32 * prior**2 + accum) / (32 + j)))
        ).astype(int)
        for k in range(len(row)):
            pred, frac = divmod(int(center[j, k]), 8)
            key = (int(sigmas[k]), frac)
            if key not in cache:
                cache[key] = normal_table(*key)
            row[k] = codec.symbol(cache[key]) - 127 + pred
        accum += ((row - center[j] / 8) / sd[j]) ** 2


def predict(n, q, init, kind, codec):
    """One signed coefficient and one model byte, using the same rANS stream."""
    raw = np.arange(257, dtype=np.int64) * (al.M // 256)
    target = q[n]
    b = init.get(n)
    if b is None:
        b = np.ones_like(target)
    unit = 4
    coeff = codec.symbol(raw) - 128
    pred = np.rint(b * coeff / unit).astype(np.int64)

    # Spatial correlation between adjacent trained filter updates.
    spatial = kind in ("dw.weight", "head.weight")
    if spatial:
        width = target.shape[-1]
        code = codec.symbol(raw)
        wx, wy = code // 16 - 8, code % 16 - 8
    mode, scale = divmod(codec.symbol(raw), 64)
    cdf = al.table(127, 2 ** (scale / 12), mode)
    a = target.reshape(len(target), -1)
    p = pred.reshape(a.shape)
    for j, row in enumerate(a):
        for k in range(len(row)):
            center = int(p[j, k])
            if spatial:
                corr = 0
                if k % width:
                    corr += wx * int(row[k - 1] - p[j, k - 1])
                if k % (width * width) >= width:
                    corr += wy * int(row[k - width] - p[j, k - width])
                center += (corr + 8) // 16
            val = codec.symbol(cdf) - 127
            row[k] = val + center
    return target - pred


def renderer(blob):
    w, hk, fd, nd = blob[:4]
    shapes = render.shapes_of(
        render.Renderer(w, tuple(blob[4 : 4 + nd]), fd, head_kernel=hk)
    )
    offset = 4 + nd + len(shapes) * 2
    head, data = blob[:offset], blob[offset:]
    seed, skip = struct.unpack_from("<II", data)
    q = {n: np.zeros(shape, np.int64) for n, shape in shapes}
    init = basis(shapes, seed, skip)
    codec = al.ANS(data[8:])
    updates = {}
    for n, shape in shapes:
        if render._kind(n) != "pw.weight":
            updates[n] = predict(n, q, init, render._kind(n), codec)
    for n, shape in shapes:
        if render._kind(n) == "pw.weight":
            pointwise(n, q, init, codec, updates)
    codec.finish()
    e = al.LegacyEncoder()
    render._pass(e, shapes, q)
    return head + e.finish()
