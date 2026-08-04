"""256->160 bake pass (post normalize_teeth): downscale the harvested lip crops to the
target head resolution so the atlas/pack aren't oversized for a 160x160 composite head.

The lip renders are harvested at the frozen SadTalker 256 head resolution; the backing
clips (and thus the composite head) are 160x160. The compositor resizes every stored
lip crop to the backing face box at render time (compositor.py:125), so it uses the
crop only as a RATIO:

    src_pt = mouth * (W/sw, H/sh)          # mouth anchor in backing-box space
    over   = spread / (rest_spread * CLAMP)  # width-clamp ratio

Both are invariant under a UNIFORM scale of {crop pixels, mouth, spread, aperture} by
f = baked_res/baked_from. So this pass rescales every frame + mask png and its
crop-space metadata by that single factor: geometry is preserved exactly, only the
stored pixel count drops (256-head -> 160-head). `roll` is an angle and is untouched.

Cross-check: a 256-crop of ~[147,174] * (160/256) = [92,109] — the size the earlier
build recorded. Incremental via a per-entry `baked` marker; safe to re-run.
"""
from __future__ import annotations

import json
import logging
import os

import cv2
import numpy as np

from .lip_library import gen_avatar, lib_dir

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("bake160")

BAKE_FROM = int(os.environ.get("BAKE_FROM", "256"))   # SadTalker render head res
BAKE_RES = int(os.environ.get("BAKE_RES", "160"))     # target composite head res


def run(avatar: str = "businesswoman55") -> None:
    f = BAKE_RES / BAKE_FROM
    if f >= 1.0:
        logger.warning("bake factor %.4f >= 1 (from=%d res=%d) — nothing to downscale",
                       f, BAKE_FROM, BAKE_RES)
    d = lib_dir(avatar)
    mf = d / "lips.json"
    manifest = json.loads(mf.read_text())

    if manifest.get("baked_res") == BAKE_RES:
        logger.info("already baked to %d — nothing to do", BAKE_RES)
        return

    seen: set[str] = set()          # file paths resized this run (dedup shared masks)
    baked = skipped = 0
    last_size: list[int] | None = manifest.get("size")

    def _resize_file(name: str) -> tuple[int, int] | None:
        """Resize the png at <name> in place by f; return its NEW (w, h). Deduped."""
        p = d / name
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            logger.warning("unreadable, skipping: %s", name)
            return None
        if name in seen:                       # shared mask already resized this run
            return (img.shape[1], img.shape[0])
        h, w = img.shape[:2]
        nw, nh = max(1, round(w * f)), max(1, round(h * f))
        out = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(p), out)
        seen.add(name)
        return (nw, nh)

    def _checkpoint() -> None:
        # Persist per-entry `baked` flags mid-run so an interrupted bake resumes
        # instead of double-downscaling already-resized pngs on the next run.
        manifest["baked_from"] = BAKE_FROM
        if last_size is not None:
            manifest["size"] = last_size
        mf.write_text(json.dumps(manifest, indent=1))

    for e in manifest["frames"]:
        if e.get("baked"):
            skipped += 1
            continue
        new_size = _resize_file(e["file"])
        if e.get("mask"):
            _resize_file(e["mask"])
        # Scale crop-space metadata by the same factor (roll is an angle — leave it).
        m = e.get("mouth")
        if m is not None:
            e["mouth"] = [round(float(m[0]) * f, 1), round(float(m[1]) * f, 1)]
        if "aperture" in e:
            e["aperture"] = round(float(e["aperture"]) * f, 1)
        if "spread" in e:
            e["spread"] = round(float(e["spread"]) * f, 1)
        e["baked"] = True
        if new_size is not None:
            last_size = [new_size[0], new_size[1]]
        baked += 1
        if baked % 1000 == 0:
            _checkpoint()
            logger.info("  ... %d frames baked", baked)

    # baked_res is written only on full completion — it is the manifest-level "done"
    # guard that short-circuits a re-run; the per-entry flags carry partial progress.
    manifest["baked_res"] = BAKE_RES
    fb = manifest.get("face_box")
    if fb is not None:
        manifest["face_box"] = [int(round(float(v) * f)) for v in fb]
    _checkpoint()
    logger.info("baked %d frames (%d already baked) to %d-head, factor %.4f, size %s -> %s",
                baked, skipped, BAKE_RES, f, manifest.get("size"), mf)


if __name__ == "__main__":
    run(gen_avatar())
