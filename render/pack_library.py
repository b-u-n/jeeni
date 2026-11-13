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

    # Two passes, so only ONE image is ever in memory. The previous version decoded
    # every frame into a list AND accumulated the whole blob before writing — ~4.4 GB
    # for an 80k-entry library, which OOMs a 32 GB box that is doing anything else.
    # Pass 1 needs metadata only (the re-rank sorts on aperture); pass 2 streams.
    groups = defaultdict(list)
    for e in manifest["frames"]:
        if not e.get("mask"):
            raise RuntimeError(f"lip frame without mask: {e['file']} — masks are mandatory")
        groups[(int(e.get("node", 0)), e["viseme"])].append((float(e["openness"]), e))

    index = []
    offset = 0
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "lips.pack", "wb") as blob:
        for (node, vis), items in sorted(groups.items()):
            # MONOTONE APERTURE RE-RANK (pipeline invariant), unchanged: openness is
            # reassigned by measured-aperture order; PP descends (closure semantics).
            items.sort(key=lambda t: (float(t[1].get("aperture", 0.0)), t[0]),
                       reverse=(vis == "PP"))
            n = len(items)
            for rank, (_o, e) in enumerate(items):
                img = cv2.imread(str(d / e["file"]))
                if img is None:
                    raise RuntimeError(f"unreadable lip frame {e['file']}")
                mask = cv2.imread(str(d / e["mask"]), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise RuntimeError(f"unreadable mask {e['mask']}")
                o_new = round(rank / max(n - 1, 1) if n > 1 else 0.0, 3)
                h, w = img.shape[:2]
                blob.write(np.ascontiguousarray(img).tobytes())
                blob.write(np.ascontiguousarray(mask).tobytes())
                meta = {k: v for k, v in e.items() if k not in ("file", "mask")}
                meta.update({"node": node, "viseme": vis, "openness": o_new,
                             "h": h, "w": w, "off": offset})
                index.append(meta)
                offset += h * w * 3 + h * w

    (out / "lips.pack.idx.json").write_text(json.dumps({
        "packVersion": PACK_VERSION,
        "avatar": manifest.get("avatar"),
        "nodes": manifest.get("nodes"),
        "size": manifest.get("size"),
        "mouth_width": manifest.get("mouth_width"),   # per-library horizontal mouth scale (crop-FOV correction)
        "lead_s": manifest.get("lead_s"),             # per-avatar mouth lead (libraries.js reads it from lips.json)
        "entries": index,
    }))
    print(f"packed {len(index)} entries, {offset / 1e9:.2f} GB -> {out / 'lips.pack'}")
    return out / "lips.pack"


if __name__ == "__main__":
    pack(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
