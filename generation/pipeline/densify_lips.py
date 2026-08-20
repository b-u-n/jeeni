"""Densify the lip library with GENERATED interstitial frames (offline).

Runtime alpha-blending of ladder levels ghosted translucent teeth across the mouth
(v13 defect: bright structures bleed through a cross-fade). Instead: for every
adjacent ladder pair, generate real in-between frames by symmetric optical-flow
morphing — pixels MOVE along the flow instead of double-exposing, so each generated
frame carries the endpoint frames' teeth amount, not a ghost overlay.

N_BETWEEN in-betweens per adjacent pair. At the default 3 a 20-level ladder becomes 77
per (node, viseme) = ~12.9k frames; at 24 it becomes 476 = ~80k frames. Masks are
recomputed per generated frame (lips-only); anchors/aperture are interpolated.
Idempotent per group, and the manifest is checkpointed per group so an interrupted run
resumes instead of losing hours.

NOTE this only interpolates BETWEEN the rungs the harvest produced — it cannot add
shapes. If adjacent rungs are the same shape (the pre-2026-08-16 single-window harvest
left ~88-94% of rungs duplicated by aperture), every frame morphed between them is that
same shape too. Raising N_BETWEEN is only worth it on a ladder with distinct endpoints.
"""
from __future__ import annotations

import json
import logging
import os
import sys

import cv2
import numpy as np

from .lip_library import gen_avatar, lib_dir
from .render_lips_sadtalker import _lips_only_mask

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("densify")

# Generated frames per adjacent ladder pair. Env/CLI so a rebuild can be dialled without
# editing code: rungs = N_LEVELS + (N_LEVELS - 1) * N_BETWEEN.
N_BETWEEN = int(os.environ.get("LIPS_N_BETWEEN", "3"))


def _flow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    return cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 4, 21, 3, 5, 1.1, 0)


def _warp(img: np.ndarray, flow: np.ndarray, t: float) -> np.ndarray:
    h, w = img.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx = gx + t * flow[..., 0]
    my = gy + t * flow[..., 1]
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _morph(a: np.ndarray, b: np.ndarray, t: float,
           fab: np.ndarray, fba: np.ndarray) -> np.ndarray:
    """Symmetric flow morph: warp BOTH endpoints toward time t, then blend the two
    ALIGNED images — no ghosting, structures travel instead of double-exposing."""
    wa = _warp(a, fab, t)          # a advanced toward b
    wb = _warp(b, fba, 1.0 - t)    # b pulled back toward a
    return ((1.0 - t) * wa.astype(np.float32) + t * wb.astype(np.float32)) \
        .clip(0, 255).astype(np.uint8)


def densify(avatar: str = "businesswoman55") -> None:
    d = lib_dir(avatar)
    mf = d / "lips.json"
    manifest = json.loads(mf.read_text())
    entries = manifest["frames"]
    from collections import defaultdict

    groups: dict[tuple[int, str], list[dict]] = defaultdict(list)
    done_groups: set[tuple[int, str]] = set()
    for e in entries:
        key = (int(e.get("node", 0)), e["viseme"])
        if e.get("generated"):
            done_groups.add(key)   # this group was densified already — skip it
        else:
            groups[key].append(e)

    new_entries: list[dict] = []
    made = 0
    for (node, vis), es in sorted(groups.items()):
        if vis == "sil" or len(es) < 2 or (node, vis) in done_groups:
            continue
        es.sort(key=lambda e: float(e.get("aperture", 0.0)),
                reverse=(vis == "PP"))
        made_group = 0
        for j in range(len(es) - 1):
            A, B = es[j], es[j + 1]
            if A["file"] == B["file"]:
                continue  # duplicated bucket frames — nothing between them
            ia = cv2.imread(str(d / A["file"]))
            ib = cv2.imread(str(d / B["file"]))
            fab = _flow(ia, ib)
            fba = _flow(ib, ia)
            for s in range(1, N_BETWEEN + 1):
                t = s / (N_BETWEEN + 1)
                img = _morph(ia, ib, t, fab, fba)
                fn = f"n{node:02d}_{vis}_g{j:02d}{s}.png"
                cv2.imwrite(str(d / fn), img)
                e = {"node": node, "viseme": vis,
                     "openness": round((1 - t) * float(A["openness"])
                                       + t * float(B["openness"]), 4),
                     "file": fn, "generated": True,
                     "aperture": round((1 - t) * float(A.get("aperture", 0))
                                       + t * float(B.get("aperture", 0)), 2),
                     "roll": round((1 - t) * float(A.get("roll", 0))
                                   + t * float(B.get("roll", 0)), 2)}
                # Teeth are INHERITED from the endpoints (the morph carries their
                # pixels). Stamp it so the frozen teeth stage never runs on a generated
                # frame — reduce_frame is NOT idempotent, each pass shifts the upper cut
                # up again, so a second reduction would eat these frames' teeth.
                if A.get("teeth_done") and B.get("teeth_done"):
                    e["teeth_done"] = True
                    e["teeth_norm"] = "inherited"
                if A.get("spread") is not None and B.get("spread") is not None:
                    e["spread"] = round((1 - t) * float(A["spread"])
                                        + t * float(B["spread"]), 1)
                if A.get("mouth") and B.get("mouth"):
                    e["mouth"] = [round((1 - t) * A["mouth"][0] + t * B["mouth"][0], 1),
                                  round((1 - t) * A["mouth"][1] + t * B["mouth"][1], 1)]
                    m = _lips_only_mask(img, y_hint=float(e["mouth"][1]) / img.shape[0])
                    if m is not None:
                        mfn = fn[:-4] + ".mask.png"
                        cv2.imwrite(str(d / mfn),
                                    (np.clip(m, 0, 1) * 255).astype(np.uint8))
                        e["mask"] = mfn
                new_entries.append(e)
                made += 1
                made_group += 1
        # Checkpoint per GROUP: 168 groups, and at N_BETWEEN=24 a crash near the end
        # would otherwise throw away hours of morphing. The per-group `generated` scan
        # above makes a resumed run skip whatever already landed.
        manifest["frames"] = entries + new_entries
        mf.write_text(json.dumps(manifest, indent=1))
        logger.info("n%d %s densified (+%d, %d total)", node, vis, made_group, made)

    manifest["frames"] = entries + new_entries
    manifest["densified"] = True
    manifest["n_between"] = N_BETWEEN
    mf.write_text(json.dumps(manifest, indent=1))
    logger.info("generated %d interstitial frames (N_BETWEEN=%d) -> %s",
                made, N_BETWEEN, mf)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        N_BETWEEN = int(sys.argv[1])
    densify(gen_avatar())
