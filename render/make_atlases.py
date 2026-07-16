"""Plan-mode assets: per-(node, viseme) RGBA spritesheet atlases (lip frame in RGB,
MASK IN ALPHA — the browser's source-over compositing then does the mask blend for
free) + atlases.json manifest mapping ladder ranks to tiles.

Reads lips.pack(.idx.json) (already monotone re-ranked). Tiles are laid out in
openness-rank order, fixed grid. WebP-lossless.

    python -m render.make_atlases <lips_dir> [out_dir=<lips_dir>/atlas]
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def make(lips_dir: str, out_dir: str | None = None) -> None:
    d = Path(lips_dir)
    idx = json.loads((d / "lips.pack.idx.json").read_text())
    pack = np.memmap(d / "lips.pack", dtype=np.uint8, mode="r")
    out = Path(out_dir) if out_dir else d / "atlas"
    out.mkdir(parents=True, exist_ok=True)

    groups = defaultdict(list)
    for e in idx["entries"]:
        groups[(int(e["node"]), e["viseme"])].append(e)

    manifest = {"groups": []}
    for (node, vis), entries in sorted(groups.items()):
        entries.sort(key=lambda e: float(e["openness"]))
        h, w = entries[0]["h"], entries[0]["w"]
        n = len(entries)
        cols = max(1, math.ceil(math.sqrt(n)))
        rows = math.ceil(n / cols)
        atlas = np.zeros((rows * h, cols * w, 4), np.uint8)
        tiles = []
        for t, e in enumerate(entries):
            off = e["off"]
            img = pack[off:off + h * w * 3].reshape(h, w, 3)
            mask = pack[off + h * w * 3:off + h * w * 4].reshape(h, w)
            r, c = divmod(t, cols)
            cell = atlas[r * h:(r + 1) * h, c * w:(c + 1) * w]
            cell[..., 0:3] = img          # BGR + alpha = BGRA, cv2.imwrite's order
            cell[..., 3] = mask
            tiles.append({"openness": e["openness"], "aperture": e.get("aperture"),
                          "mouth": e.get("mouth"), "roll": e.get("roll"),
                          "spread": e.get("spread")})
        fn = f"n{node:02d}_{vis}.webp"
        ok = cv2.imwrite(str(out / fn), atlas,
                         [cv2.IMWRITE_WEBP_QUALITY, 101])  # 101 = lossless
        if not ok:
            raise RuntimeError(f"webp write failed: {fn}")
        manifest["groups"].append({"node": node, "viseme": vis, "file": fn,
                                   "tileW": w, "tileH": h, "cols": cols,
                                   "tiles": tiles})
    (out / "atlases.json").write_text(json.dumps(manifest))
    total = sum(f.stat().st_size for f in out.glob("*.webp"))
    print(f"{len(manifest['groups'])} atlases, {total / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    make(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
