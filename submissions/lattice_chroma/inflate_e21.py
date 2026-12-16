#!/usr/bin/env python3
"""TC1 inflation using the online neural decoder and render worker from #158.

Usage: inflate_e21.py <archive.zip | archive_dir | payload_file> <out_dir>
Requires CUDA and TCM_LIB. Set E21_RENDER_OVERLAP=0 to render after decoding.
"""
from __future__ import annotations

import hashlib
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

import chroma
import driver_cp3 as D
import dz_dither
import dz_motion
import dz_render
import e21_codec as C


class RenderWorker(threading.Thread):
    """后台渲染线程: feed(t, maps) 在第 t 帧解完后由解码循环调用, 凑满一批就渲染这一批。"""

    def __init__(self, parts, out_raw, device, batch, overlap):
        super().__init__(daemon=True)
        self.device, self.batch = device, batch
        self.semantic = dz_render.decode(parts['renderer']).eval().to(device)
        self.knobs = torch.from_numpy(dz_motion.decode_blob(parts['carrier'])).to(device)
        self.dither = dz_dither.Dither(device)
        self.codes = torch.tensor(parts['codes'], device=device)
        self.dictionary = chroma.fields(device)
        self.n = len(parts['codes'])
        if self.knobs.shape[0] != self.n:
            raise ValueError('motion and chroma pair counts differ')
        self.out = np.memmap(out_raw, mode='w+', dtype=np.uint8, shape=(self.n * 2, 874, 1164, 3))
        self.q = queue.Queue()
        self.start_f = 0
        self.busy = 0.0
        self.err = None
        if overlap:
            lo, _ = torch.cuda.Stream.priority_range()
            self.stream = torch.cuda.Stream(priority=lo)
            self.stream.wait_stream(torch.cuda.current_stream())
            self.start()

    def feed(self, t, maps):
        if self.err is not None:         # [Claude 12-07] 渲染线程已出错: 立刻在主线程报, 不等解码跑完
            raise RuntimeError('RenderWorker failed') from self.err
        if (t + 1) % self.batch == 0 or t + 1 == self.n:
            self.q.put((self.start_f, t + 1, maps))
            self.start_f = t + 1

    @torch.inference_mode()
    def _render(self, s, e, maps):
        F = torch.nn.functional
        tok = torch.from_numpy(np.ascontiguousarray(maps[s:e])).long().to(self.device)
        sem = self.semantic(tok, torch.arange(s, e, device=self.device))
        master = self.dither.full(sem).float()
        seen = F.interpolate(master, size=(dz_motion.EH, dz_motion.EW), mode='bilinear')
        slave = self.dither.full(dz_motion.slave(seen, tok, self.knobs[s:e]))
        # Motion uses the original master. Correct only the second output frame.
        master = self.dither.full(chroma.adjust(sem, self.codes[s:e], self.dictionary))
        self.out[2 * s + 1:2 * e:2] = master.permute(0, 2, 3, 1).cpu().numpy()
        self.out[2 * s:2 * e:2] = slave.permute(0, 2, 3, 1).cpu().numpy()

    def run(self):
        try:
            while True:
                item = self.q.get()
                if item is None:
                    break
                t0 = time.time()
                with torch.cuda.stream(self.stream), torch.no_grad():
                    self._render(*item)
                self.busy += time.time() - t0
        except BaseException as ex:      # noqa: BLE001  (主线程在 finish 里重新抛出)
            self.err = ex

    def finish(self):
        self.q.put(None)
        self.join()
        if self.err is not None:
            raise self.err
        self.out.flush()


def main(argv):
    if len(argv) < 3:
        raise SystemExit(__doc__)
    out_dir = Path(argv[2]).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    parts = D.read_parts(argv[1])
    if not torch.cuda.is_available():
        raise SystemExit("lattice_chroma requires CUDA for neural decoding")
    device = D.configure('cuda')
    batch = 8
    out_raw = out_dir / '0.raw'
    if out_raw.exists():
        out_raw.unlink()
    overlap = os.environ.get('E21_RENDER_OVERLAP', '1') == '1'
    rw = RenderWorker(parts, out_raw, device, batch, overlap)

    t0 = time.time()
    maps = C.decode_stream(parts['token_stream'], device, log_path=os.environ.get('E21_LOG'),
                           progress=rw.feed if overlap else None)
    t1 = time.time()
    sha = hashlib.sha256(maps.tobytes()).hexdigest()
    print(f"[e21] decoded {maps.shape[0]} maps in {t1 - t0:.1f} s, token sha256 {sha[:16]} "
          f"{'OK' if sha == D.EXPECT_TOKEN else 'MISMATCH'}", flush=True)

    t2 = time.time()
    if overlap:
        rw.finish()
        how = f'overlapped (worker busy {rw.busy:.1f} s)'
    else:
        if sha != D.EXPECT_TOKEN:
            return 1
        for start in range(0, rw.n, batch):
            rw._render(start, min(start + batch, rw.n), maps)
        rw.out.flush()
        how = 'serial'
    if device == 'cuda':
        torch.cuda.synchronize()
    t3 = time.time()
    print(f"[e21] render {how}, tail after decode {t3 - t2:.1f} s -> {out_raw} {out_raw.stat().st_size:,} B", flush=True)
    print(f"[e21] TIMING decode {t1 - t0:.1f} s | render tail {t3 - t2:.1f} s | total {time.time() - t_all:.1f} s",
          flush=True)
    return 0 if sha == D.EXPECT_TOKEN else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
