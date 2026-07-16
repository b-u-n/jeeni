"""Maintenance: regenerate every lip frame's mask from its saved crop using the
current _lips_only_mask (no SadTalker re-render — masks only). Entries whose
segmentation fails inherit the nearest same-viseme neighbor's mask instead of
falling back to the runtime ellipse."""
from __future__ import annotations

import json
import logging

import cv2
import numpy as np

from .lip_library import lib_dir
from .render_lips_sadtalker import _lips_only_mask

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("remask")


def remask(avatar: str = "businesswoman55") -> None:
    d = lib_dir(avatar)
    mf = d / "lips.json"
    manifest = json.loads(mf.read_text())
    ok = borrowed = 0
    by_group: dict[tuple[int, str], list[dict]] = {}
    for e in manifest["frames"]:
        by_group.setdefault((int(e.get("node", 0)), e["viseme"]), []).append(e)

    for (node, vis), es in by_group.items():
        masks: dict[str, np.ndarray] = {}
        for e in es:
            img = cv2.imread(str(d / e["file"]))
            if img is None:
                continue
            y_hint = (float(e["mouth"][1]) / img.shape[0]) if e.get("mouth") else None
            m = _lips_only_mask(img, y_hint=y_hint)
            if m is not None:
                masks[e["file"]] = m
        for e in es:
            m = masks.get(e["file"])
            if m is None and masks:   # borrow nearest-aperture neighbor's mask
                near = min(masks.keys(), key=lambda f: abs(
                    next(float(x.get("aperture", 0)) for x in es if x["file"] == f)
                    - float(e.get("aperture", 0))))
                m = masks[near]
                borrowed += 1
            if m is None:
                continue
            mfn = e["file"][:-4] + ".mask.png"
            cv2.imwrite(str(d / mfn), (np.clip(m, 0, 1) * 255).astype(np.uint8))
            e["mask"] = mfn
            ok += 1
    mf.write_text(json.dumps(manifest, indent=1))
    log.info("remasked %d frames (%d borrowed) -> %s", ok, borrowed, mf)


if __name__ == "__main__":
    remask()
