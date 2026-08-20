"""Backing clip library → frames.pack (+ frames.pack.idx.json): every decoded backing
frame as one raw blob the runtime mmaps, so a render does zero h264 decode.

Same shape as lips.pack, and for the same reason: mmap means N persistent workers
share ONE physical copy through the page cache instead of each holding its own decoded
copy on the heap. A per-process dict of numpy arrays would multiply the footprint by
the worker count.

Sizing (businesswoman55: 761 clips x 75 frames = 57,075 frames, native 256x256):
    256x256x3  = 11.2 GB   — does not fit alongside anything else on a 32 GB box
    128x128x3  =  2.8 GB   — the renderScale=0.5 tier, fits comfortably

Frames are stored at ONE resolution; the index records it, and read_frames only serves
from the pack when the request's scale matches. Everything else falls back to decode.

    python -m render.pack_frames <backing_dir> [out_dir] [--res 128]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

PACK_VERSION = 1


def pack(backing_dir: str, out_dir: str | None = None, res: int = 128) -> Path:
    d = Path(backing_dir)
    out = Path(out_dir) if out_dir else d
    clips = sorted(d.glob("*.mp4"))
    if not clips:
        raise RuntimeError(f"no clips in {d}")

    out.mkdir(parents=True, exist_ok=True)
    blob_path = out / "frames.pack"
    index: dict[str, dict] = {}
    offset = 0
    total = 0
    native: list[int] | None = None

    # Streamed straight to disk — the whole blob never exists in memory at once.
    with open(blob_path, "wb") as fh:
        for ci, clip in enumerate(clips):
            cap = cv2.VideoCapture(str(clip))
            n = 0
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                if native is None:
                    native = [fr.shape[1], fr.shape[0]]
                if fr.shape[0] != res or fr.shape[1] != res:
                    fr = cv2.resize(fr, (res, res), interpolation=cv2.INTER_AREA)
                fh.write(np.ascontiguousarray(fr).tobytes())
                n += 1
            cap.release()
            if n == 0:
                raise RuntimeError(f"clip decoded to zero frames: {clip}")
            index[clip.name] = {"off": offset, "n": n}
            offset += n * res * res * 3
            total += n
            if (ci + 1) % 100 == 0:
                print(f"  ... {ci + 1}/{len(clips)} clips, {total} frames", flush=True)

    (out / "frames.pack.idx.json").write_text(json.dumps({
        "packVersion": PACK_VERSION,
        "res": res,
        "native": native,
        # The uniform factor the runtime must apply to the full-res sidecars. Derived
        # here so the pack and the geometry can never disagree about it.
        "scale": res / float(native[0]) if native else 1.0,
        "frames": total,
        "clips": index,
    }))
    print(f"packed {total} frames @ {res}x{res}, {offset / 1e9:.2f} GB -> {blob_path}")
    return blob_path


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    res = 128
    for a in sys.argv[1:]:
        if a.startswith("--res"):
            res = int(a.split("=", 1)[1]) if "=" in a else int(sys.argv[sys.argv.index(a) + 1])
    pack(args[0], args[1] if len(args) > 1 else None, res)
