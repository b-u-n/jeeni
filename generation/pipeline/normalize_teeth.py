"""Teeth NORMALIZATION pass (post reduce_teeth): flag → fix, like the blink QC.

The removal pass is sometimes too aggressive: an open frame loses ALL its upper teeth
while its ladder neighbors keep theirs, so teeth pop in and out as the mouth moves.
This pass audits every (node, viseme) ladder:

  flag:  aperture ≥ APERTURE_MIN and upper-teeth fraction < TEETH_MIN while a
         neighbor within ±2 ladder steps has ≥ TEETH_OK
  fix:   graft the nearest toothy neighbor's upper-teeth band into the flagged frame,
         anchored by the stored upper-lip anchors (frames in a group share one
         trajectory, so geometry matches), feathered.

Incremental via per-entry `teeth_norm` markers. Run after reduce_teeth.
"""
from __future__ import annotations

import json
import logging

import cv2
import numpy as np

from .lip_library import gen_avatar, lib_dir
from .reduce_teeth import _interior_and_lips

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("teethnorm")

APERTURE_MIN = 4.0   # only frames whose mouth is clearly open need teeth
TEETH_MIN = 0.05     # below this upper-interior bright fraction = "teeth vanished"
TEETH_OK = 0.12      # a neighbor at/above this can donate
V_BRIGHT = 100


def _upper_teeth(img: np.ndarray, y_hint: float | None):
    """(teeth mask in the upper interior, upper-interior area, interior) or Nones."""
    interior, lips = _interior_and_lips(img, y_hint)
    if interior is None or interior.sum() < 20:
        return None, 0, None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    ys, xs = np.where(interior > 0)
    mid = {}
    for x in np.unique(xs):
        rows = ys[xs == x]
        mid[x] = (rows.min() + rows.max()) / 2.0
    upper = np.zeros_like(interior)
    for yy, xx in zip(ys, xs):
        if yy <= mid[xx]:
            upper[yy, xx] = 1
    teeth = ((upper > 0) & (v > V_BRIGHT)).astype(np.uint8)
    return teeth, int(upper.sum()), interior


def run(avatar: str = "businesswoman55") -> None:
    d = lib_dir(avatar)
    mf = d / "lips.json"
    manifest = json.loads(mf.read_text())
    from collections import defaultdict

    groups: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for e in manifest["frames"]:
        if e["viseme"] not in ("sil", "PP"):        # closures should show no teeth
            groups[(int(e.get("node", 0)), e["viseme"])].append(e)

    flagged = fixed = 0
    for (node, vis), es in sorted(groups.items()):
        es.sort(key=lambda e: float(e["openness"]))
        stats = []
        for e in es:
            img = cv2.imread(str(d / e["file"]))
            y_hint = (float(e["mouth"][1]) / img.shape[0]) if e.get("mouth") else None
            teeth, area, _int = _upper_teeth(img, y_hint)
            frac = (float(teeth.sum()) / max(area, 1)) if teeth is not None else 0.0
            stats.append({"e": e, "img": img, "teeth": teeth, "frac": frac,
                          "ap": float(e.get("aperture", 0.0))})
        # ONSET-based flagging: find where teeth legitimately begin in this ladder
        # (first index followed by a mostly-toothy run). Repairs apply only STRICTLY
        # INSIDE the toothy zone — the boundary itself is legitimately ambiguous, and
        # grafting there caused edge flicker ("confused whether there should be teeth").
        onset = None
        for i in range(len(stats)):
            window = stats[i:i + 3]
            if len(window) >= 2 and sum(t["frac"] >= TEETH_OK for t in window) >= 2:
                onset = i
                break
        if onset is None:
            continue   # ladder never develops teeth — nothing to normalize
        for i, s in enumerate(stats):
            if i <= onset + 1:                     # boundary zone: leave alone
                continue
            if s["e"].get("teeth_norm") or s["ap"] < APERTURE_MIN or s["frac"] >= TEETH_MIN:
                continue
            donors = [t for j, t in enumerate(stats)
                      if abs(j - i) <= 2 and j > onset and t["frac"] >= TEETH_OK
                      and t["teeth"] is not None and t["e"].get("mouth")]
            if not donors or not s["e"].get("mouth"):
                continue
            flagged += 1
            don = min(donors, key=lambda t: abs(t["ap"] - s["ap"]))
            dx = float(s["e"]["mouth"][0]) - float(don["e"]["mouth"][0])
            dy = float(s["e"]["mouth"][1]) - float(don["e"]["mouth"][1])
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            H, W = s["img"].shape[:2]
            band = cv2.warpAffine(don["img"], M, (W, H), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
            bmask = cv2.warpAffine(don["teeth"], M, (W, H), flags=cv2.INTER_NEAREST)
            bmask = cv2.dilate(bmask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            am = cv2.GaussianBlur(bmask.astype(np.float32), (5, 5), 0)[..., None]
            out = s["img"].astype(np.float32) * (1 - am) + band.astype(np.float32) * am
            cv2.imwrite(str(d / s["e"]["file"]), np.clip(out, 0, 255).astype(np.uint8))
            s["e"]["teeth_norm"] = "grafted"
            fixed += 1
        for s in stats:
            s["e"].setdefault("teeth_norm", "ok")
    mf.write_text(json.dumps(manifest, indent=1))
    logger.info("teeth normalization: %d flagged, %d fixed -> %s", flagged, fixed, mf)


if __name__ == "__main__":
    run(gen_avatar())
