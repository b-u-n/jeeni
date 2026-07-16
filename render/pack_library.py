"""PNG lip library → lips.pack (+ lips.pack.idx.json): one raw blob the runtime
mmaps — zero image decode at boot, page cache shared across all workers.

Record layout per entry (offsets in the index): frame BGR uint8 (h*w*3 bytes)
immediately followed by mask uint8 (h*w bytes). The MONOTONE APERTURE RE-RANK
(pipeline invariant) is applied HERE, at pack time, so the runtime index's openness
keys are already final.

    python -m render.pack_library <lips_dir> [out_dir]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

PACK_VERSION = 1


def pack(lips_dir: str, out_dir: str | None = None) -> Path:
    d = Path(lips_dir)
    out = Path(out_dir) if out_dir else d
    manifest = json.loads((d / "lips.json").read_text())

    # Load entries + apply the monotone re-rank (same algorithm as lip_pack.load_library).
    entries = []
    for e in manifest["frames"]:
        img = cv2.imread(str(d / e["file"]))
        if img is None:
            raise RuntimeError(f"unreadable lip frame {e['file']}")
        mask = None
        if e.get("mask"):
            m = cv2.imread(str(d / e["mask"]), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                mask = m
        if mask is None:
            raise RuntimeError(f"lip frame without mask: {e['file']} — masks are mandatory")
        entries.append((int(e.get("node", 0)), e["viseme"], float(e["openness"]), img, mask, e))

    groups = defaultdict(list)
    for node, vis, o, img, mask, e in entries:
        groups[(node, vis)].append((o, img, mask, e))

    index = []
    blob_parts = []
    offset = 0
    for (node, vis), items in sorted(groups.items()):
        items.sort(key=lambda t: (float(t[3].get("aperture", 0.0)), t[0]),
                   reverse=(vis == "PP"))
        n = len(items)
        for rank, (_o, img, mask, e) in enumerate(items):
            o_new = round(rank / max(n - 1, 1) if n > 1 else 0.0, 3)
            h, w = img.shape[:2]
            blob_parts.append(np.ascontiguousarray(img).tobytes())
            blob_parts.append(np.ascontiguousarray(mask).tobytes())
            meta = {k: v for k, v in e.items() if k not in ("file", "mask")}
            meta.update({"node": node, "viseme": vis, "openness": o_new,
                         "h": h, "w": w, "off": offset})
            index.append(meta)
            offset += h * w * 3 + h * w

    out.mkdir(parents=True, exist_ok=True)
    (out / "lips.pack").write_bytes(b"".join(blob_parts))
    (out / "lips.pack.idx.json").write_text(json.dumps({
        "packVersion": PACK_VERSION,
        "avatar": manifest.get("avatar"),
        "nodes": manifest.get("nodes"),
        "size": manifest.get("size"),
        "entries": index,
    }))
    print(f"packed {len(index)} entries, {offset / 1e9:.2f} GB -> {out / 'lips.pack'}")
    return out / "lips.pack"


if __name__ == "__main__":
    pack(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
