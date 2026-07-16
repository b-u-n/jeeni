"""Maintenance: recompute each lip frame's stored mouth anchor/roll/aperture from its
saved crop (FAN landmarks on the PNG — no SadTalker re-render needed). Run after any
change to mouth_stats() anchor semantics; the compositor reads these fields per frame.
"""
from __future__ import annotations

import json
import logging

import cv2

from .lip_library import lib_dir
from .mouth_track import landmarks_for_frame, mouth_stats

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("reanchor")


def reanchor(avatar: str = "businesswoman55") -> None:
    d = lib_dir(avatar)
    mf = d / "lips.json"
    manifest = json.loads(mf.read_text())
    ok = fail = 0
    for e in manifest["frames"]:
        img = cv2.imread(str(d / e["file"]))
        if img is None:
            fail += 1
            continue
        H, W = img.shape[:2]
        lm = landmarks_for_frame(img, (0, H, 0, W))  # crop IS the face box
        if lm is None:
            fail += 1
            continue
        anchor, roll, ap = mouth_stats(lm)
        e["mouth"] = [round(float(anchor[0]), 1), round(float(anchor[1]), 1)]
        e["roll"] = round(roll, 2)
        e["aperture"] = round(float(ap), 1)
        e["spread"] = round(float(lm[54, 0] - lm[48, 0]), 1)
        ok += 1
    mf.write_text(json.dumps(manifest, indent=1))
    log.info("re-anchored %d frames (%d failed) -> %s", ok, fail, mf)


if __name__ == "__main__":
    reanchor()
