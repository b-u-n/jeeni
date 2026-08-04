"""Lip-frame library IO (PRERENDERED_VIDEO_SETUP.md §7.5).

Layout (work dir, avatar_lips/<avatar>/):
    lips.json                              manifest (incl. "nodes": pose-bin angles)
    n00_aa_o100.png / n00_aa_o100.mask.png pose-binned lip frames + organic masks

Keys are (node, viseme, openness): node = pose bin (the talking library's head-angle
nodes), openness = continuous articulation level. The 'sil' frame per node is the
resting mouth and is ALWAYS pasted, keeping texture uniform across sil↔speech.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

from .paths import LIPS_ROOT

Key = tuple[int, str, float]  # (node, viseme, openness)


def gen_avatar() -> str:
    """Avatar for the offline build; DJEENI_GEN_AVATAR overrides the default.

    The build scripts (render/densify/reduce/normalize) historically hard-defaulted
    to businesswoman55 with no CLI arg; this lets a whole run target another avatar
    without editing string literals. Default preserves prior behavior."""
    return os.environ.get("DJEENI_GEN_AVATAR", "businesswoman55")


def lib_dir(avatar: str) -> Path:
    return LIPS_ROOT / avatar


def frame_name(node: int, viseme: str, openness: float) -> str:
    return f"n{node:02d}_{viseme}_o{int(round(openness * 100)):03d}.png"


def save_library(avatar: str, frames: dict[Key, np.ndarray],
                 src_pose_deg: list[float], meta: dict | None = None,
                 masks: dict[Key, np.ndarray] | None = None,
                 extras: dict[Key, dict] | None = None,
                 merge: bool = False) -> Path:
    """Write frames + manifest. merge=True keeps existing manifest entries for nodes
    NOT present in `frames` — lets the pose-binned render save node-by-node and
    resume after interruption (long renders outlive the shell timeout)."""
    d = lib_dir(avatar)
    d.mkdir(parents=True, exist_ok=True)
    entries = []
    for (node, viseme, openness), img in sorted(frames.items()):
        fn = frame_name(node, viseme, openness)
        cv2.imwrite(str(d / fn), img)
        e = {"node": node, "viseme": viseme, "openness": openness, "file": fn}
        m = (masks or {}).get((node, viseme, openness))
        if m is not None:
            mfn = fn[:-4] + ".mask.png"
            cv2.imwrite(str(d / mfn), (np.clip(m, 0, 1) * 255).astype(np.uint8))
            e["mask"] = mfn
        e.update((extras or {}).get((node, viseme, openness), {}))
        entries.append(e)

    if merge and (d / "lips.json").exists():
        new_nodes = {k[0] for k in frames}
        old = json.loads((d / "lips.json").read_text())
        kept = [e for e in old.get("frames", [])
                if int(e.get("node", 0)) not in new_nodes]
        entries = kept + entries
        # NOTE: manifest is rebuilt fresh here, so post-pass flags (densified /
        # teeth_reduced) drop automatically — the post-passes are incremental via
        # per-entry/per-group markers and must simply be re-run after a merge.

    manifest = {
        "avatar": avatar,
        "visemes": sorted({e["viseme"] for e in entries}),
        "src_pose_deg": src_pose_deg,
        "size": [int(next(iter(frames.values())).shape[1]),
                 int(next(iter(frames.values())).shape[0])],
        "frames": entries,
        **(meta or {}),
    }
    (d / "lips.json").write_text(json.dumps(manifest, indent=1))
    return d


# (BGR image, float 0..1 mask | None, entry metadata: mouth/roll/aperture/node...)
LipFrame = tuple[np.ndarray, "np.ndarray | None", dict]


def load_library(avatar: str) -> tuple[dict, dict[Key, LipFrame]]:
    d = lib_dir(avatar)
    manifest = json.loads((d / "lips.json").read_text())
    frames: dict[Key, LipFrame] = {}
    for e in manifest["frames"]:
        img = cv2.imread(str(d / e["file"]))
        if img is None:
            raise RuntimeError(f"unreadable lip frame {e['file']}")
        mask = None
        if e.get("mask"):
            m = cv2.imread(str(d / e["mask"]), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                mask = m.astype(np.float32) / 255.0
        frames[(int(e.get("node", 0)), e["viseme"], float(e["openness"]))] = (img, mask, e)

    # Monotone re-rank: within each (node, viseme) ladder, reassign openness by the
    # frames' MEASURED aperture order. Harvest tie-tolerances can pick neighbors
    # slightly out of visual order; a non-monotone ladder turns smooth schedule motion
    # into frame-to-frame jitter (motormouth).
    regrouped: dict[Key, LipFrame] = {}
    from collections import defaultdict

    groups: dict[tuple[int, str], list] = defaultdict(list)
    for (node, vis, o), v in frames.items():
        groups[(node, vis)].append((o, v))
    for (node, vis), items in groups.items():
        # Closures are inverted (openness 1.0 = lips SEALED), so their ladder sorts
        # by DESCENDING aperture; everything else ascends toward open.
        items.sort(key=lambda t: (float(t[1][2].get("aperture", 0.0)), t[0]),
                   reverse=(vis == "PP"))
        n = len(items)
        for rank, (_o, v) in enumerate(items):
            o_new = rank / max(n - 1, 1) if n > 1 else 0.0
            regrouped[(node, vis, round(o_new, 3))] = v
    return manifest, regrouped


FALLBACKS = 0   # incremented when a (node, viseme) miss forces a cross-node fallback —
                # a nonzero count after compositing means the library is missing/stale
                # for nodes the pose track actually visits (the v28 pale-lips bug).


def _cands(frames: dict[Key, LipFrame], node: int, viseme: str) -> list[Key]:
    global FALLBACKS
    cands = [k for k in frames if k[0] == node and k[1] == viseme]
    if not cands:
        FALLBACKS += 1
        cands = [k for k in frames if k[1] == viseme]      # any node, right viseme
    if not cands:
        cands = [k for k in frames if k[0] == node and k[1] == "sil"] or list(frames)
    return cands


def pick(frames: dict[Key, LipFrame], node: int, viseme: str,
         openness: float) -> LipFrame:
    """Nearest available (node, viseme, openness); degrades gracefully: same node
    other visemes' sil → same viseme any node → anything."""
    key = min(_cands(frames, node, viseme), key=lambda k: abs(k[2] - openness))
    return frames[key]


def pick_pair(frames: dict[Key, LipFrame], node: int, viseme: str,
              openness: float) -> tuple[LipFrame, LipFrame, float]:
    """The two ladder levels bracketing `openness` plus the blend weight toward the
    upper one — interstitial frames: the compositor cross-blends the pair so the
    mouth moves EVERY output frame (backing fps) instead of stepping between held
    ladder poses."""
    cands = _cands(frames, node, viseme)
    below = [k for k in cands if k[2] <= openness]
    above = [k for k in cands if k[2] >= openness]
    lo = max(below, key=lambda k: k[2]) if below else min(above, key=lambda k: k[2])
    hi = min(above, key=lambda k: k[2]) if above else lo
    span = hi[2] - lo[2]
    w = 0.0 if span <= 1e-6 else (openness - lo[2]) / span
    return frames[lo], frames[hi], float(np.clip(w, 0.0, 1.0))
