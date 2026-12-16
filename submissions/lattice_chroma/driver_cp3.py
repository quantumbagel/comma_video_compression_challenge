"""TC1 archive reader and CUDA configuration, adapted from #158 driver_cp3."""

from pathlib import Path

import al
import al2
import choices
import e21_format


# Verify decoded maps before accepting output. No decoder decisions use this digest.
EXPECT_TOKEN = "fa3afd011665bfc07f5959d66c74badee6eb571151a6f77ac3accb65e99e0fe0"


def configure(device):
    import torch
    # match the reference decoder's numerics (see pr141 runtime/hpac_inference.configure_cuda_reproducibility)
    if device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        torch.use_deterministic_algorithms(False)
    return device


def read_payload(arg: str) -> bytes:
    p = Path(arg).expanduser()
    if p.is_dir():
        f = p / 'p'
        if not f.exists():
            raise SystemExit(f"{p} has no 'p' payload")
        return f.read_bytes()
    if p.suffix == '.zip':
        return e21_format.read_archive(str(p))
    return p.read_bytes()


def read_parts(arg):
    codes, inner = choices.unwrap(read_payload(arg))
    parts = e21_format.unpack(e21_format.MAGIC + inner[3:])
    if not parts["flags"] & e21_format.FLAG_NN:
        raise ValueError("expected a neural token stream")
    parts["renderer"] = al2.renderer(parts["renderer"])
    parts["carrier"] = al.carrier(parts["carrier"])
    parts["codes"] = codes
    return parts
