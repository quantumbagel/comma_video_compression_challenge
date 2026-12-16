"""Apply the sign-balanced chroma field selected for each frame pair."""

import numpy as np
import torch

H, W = 384, 512


def fields(dev, n=16):
    # Fixed shared dictionary. Cancel each color component in horizontal pairs
    # and use a luminance-orthogonal direction at each pixel.
    r = np.random.default_rng(1313)
    signs = (r.integers(0, 2, (n, 2, H, W // 2), dtype="i1") * 2 - 1).astype("f")
    R, B = signs[:, 0], signs[:, 1]
    G = -(0.299 * R + 0.114 * B) / 0.587
    v = np.stack([R, G, B], 1)
    return torch.from_numpy(np.stack([v, -v], -1).reshape(n, 3, H, W)).to(dev)


def safe(x, amp):
    ok = ((x > amp) & (x < 255 - amp)).all(1, keepdim=True)
    return (ok[:, :, :, ::2] & ok[:, :, :, 1::2]).repeat_interleave(2, dim=3)


def adjust(target, codes, dictionary):
    """The slave has already been rendered from the original master."""
    amp = torch.tensor([1.0, 2.5, 5.0], device=target.device)
    idx = (codes.long() - 1).clamp_min(0)
    value = torch.where(codes == 0, 0.0, amp[idx // 16])[:, None, None, None]
    return target + dictionary[idx % 16] * value * safe(target, value)
