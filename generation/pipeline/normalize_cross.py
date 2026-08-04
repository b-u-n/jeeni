"""CROSS-VISEME teeth normalization — consistency across SOUNDS, not just within a
ladder. The frozen normalize_teeth only grafts within one (node,viseme) and only when
teeth VANISHED (holes). It cannot fix teeth that are the wrong SHAPE for a sound
(SadTalker renders aa/E teeth malformed while O is clean), and it never makes the
teeth look the same across different sounds.

This pass makes teeth a function of APERTURE, not viseme: per node it builds a donor
pool of well-toothed frames across ALL visemes, and for each toothy frame grafts the
nearest-aperture donor's teeth band — translated to the frame's upper-lip anchor and
SCALED to the frame's mouth width (spread) and openness (aperture). So every sound
shows the same coherent teeth, just more or less of them as the mouth opens.

Runs AFTER reduce_teeth (operates on the reduced/filled frames). Env:
  TEETH_XNORM_MODE = fill | all   (default fill: only frames missing teeth;
                                   all: re-teeth every open frame for max consistency)
  TEETH_XNORM_APTOL = aperture match tolerance (px, default 3.0)
Idempotent via per-entry `teeth_xnorm` marker.
"""
from __future__ import annotations

import json
import logging
import os

import cv2
import numpy as np

from .lip_library import gen_avatar, lib_dir
from .normalize_teeth import _upper_teeth, APERTURE_MIN, TEETH_MIN, TEETH_OK

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("xnorm")

MODE = os.environ.get("TEETH_XNORM_MODE", "fill")     # fill | all
APTOL = float(os.environ.get("TEETH_XNORM_APTOL", "3.0"))


def _stats(img, e):
    """(teeth mask, upper-interior area, teeth frac) for a frame."""
    yh = (float(e["mouth"][1]) / img.shape[0]) if e.get("mouth") else None
    teeth, area, _ = _upper_teeth(img, yh)
    frac = (float(teeth.sum()) / max(area, 1)) if teeth is not None else 0.0
    return teeth, area, frac


def run(avatar: str = "businesswoman55") -> None:
    d = lib_dir(avatar)
    mf = d / "lips.json"
    manifest = json.loads(mf.read_text())
    from collections import defaultdict

    by_node: dict[int, list[dict]] = defaultdict(list)
    for e in manifest["frames"]:
        if e["viseme"] not in ("sil", "PP") and e.get("mouth"):
            by_node[int(e.get("node", 0))].append(e)

    grafted = 0
    for node, es in sorted(by_node.items()):
        # cache imgs + per-frame stats
        recs = []
        for e in es:
            img = cv2.imread(str(d / e["file"]))
            if img is None:
                continue
            teeth, area, frac = _stats(img, e)
            recs.append({"e": e, "img": img, "teeth": teeth, "frac": frac,
                         "ap": float(e.get("aperture", 0.0)),
                         "sp": float(e.get("spread") or 0.0)})
        # donor pool: strong, well-formed teeth across ALL visemes at this node
        donors = [r for r in recs if r["frac"] >= TEETH_OK and r["teeth"] is not None
                  and r["sp"] > 0]
        if not donors:
            continue
        for r in recs:
            e = r["e"]
            if e.get("teeth_xnorm"):
                continue
            if r["ap"] < APERTURE_MIN:
                continue
            need = (MODE == "all") or (r["frac"] < TEETH_MIN)
            if not need:
                continue
            # nearest-aperture donor (from a DIFFERENT frame), within tolerance if fill
            pool = [dn for dn in donors if dn["e"]["file"] != e["file"]]
            if not pool:
                continue
            dn = min(pool, key=lambda t: abs(t["ap"] - r["ap"]))
            if MODE == "fill" and abs(dn["ap"] - r["ap"]) > APTOL and r["frac"] >= TEETH_MIN:
                continue
            H, W = r["img"].shape[:2]
            # similarity warp donor->target: scale x by spread ratio, y by aperture
            # ratio, about the donor mouth anchor, then translate anchor->anchor.
            sx = (r["sp"] / dn["sp"]) if dn["sp"] > 0 else 1.0
            sy = (r["ap"] / dn["ap"]) if dn["ap"] > 0 else 1.0
            sx = float(np.clip(sx, 0.6, 1.6)); sy = float(np.clip(sy, 0.6, 1.6))
            dax, day = float(dn["e"]["mouth"][0]), float(dn["e"]["mouth"][1])
            tax, tay = float(e["mouth"][0]), float(e["mouth"][1])
            M = np.array([[sx, 0, tax - sx * dax],
                          [0, sy, tay - sy * day]], np.float32)
            band = cv2.warpAffine(dn["img"], M, (W, H), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
            bmask = cv2.warpAffine(dn["teeth"], M, (W, H), flags=cv2.INTER_NEAREST)
            bmask = cv2.dilate(bmask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            am = cv2.GaussianBlur(bmask.astype(np.float32), (5, 5), 0)[..., None]
            out = r["img"].astype(np.float32) * (1 - am) + band.astype(np.float32) * am
            cv2.imwrite(str(d / e["file"]), np.clip(out, 0, 255).astype(np.uint8))
            e["teeth_xnorm"] = "grafted"
            grafted += 1
        for r in recs:
            r["e"].setdefault("teeth_xnorm", "ok")
    manifest["teeth_xnorm"] = {"mode": MODE, "aptol": APTOL}
    mf.write_text(json.dumps(manifest, indent=1))
    logger.info("cross-viseme normalize (%s): grafted %d frames -> %s", MODE, grafted, mf)


if __name__ == "__main__":
    run(gen_avatar())
