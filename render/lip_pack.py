"""Lip library loading + frame picking — runtime port of
mouth-video-fixes/prototype/lip_library.py (load/pick only; save lives in generation/).

Phase 1: the legacy PNG loader (lips.json + per-frame PNGs + masks). Phase 3 adds the
mmap'd lips.pack loader behind the same interface. The monotone aperture re-rank and
the cross-node fallback counter are pipeline invariants (docs/PIPELINE_INVARIANTS.md).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

Key = tuple[int, str, float]                      # (node, viseme, openness)
LipFrame = tuple[np.ndarray, "np.ndarray | None", dict]

FALLBACKS = 0   # nonzero after a render = library missing/stale for visited nodes
                # (the v28 pale-lips bug class) — exported per render.


def load_library(lips_dir: str) -> tuple[dict, dict[Key, LipFrame]]:
    d = Path(lips_dir)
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
    # frames' MEASURED aperture order (closures descend: 1.0 = sealed).
    regrouped: dict[Key, LipFrame] = {}
    groups: dict[tuple[int, str], list] = defaultdict(list)
    for (node, vis, o), v in frames.items():
        groups[(node, vis)].append((o, v))
    for (node, vis), items in groups.items():
        items.sort(key=lambda t: (float(t[1][2].get("aperture", 0.0)), t[0]),
                   reverse=(vis == "PP"))
        n = len(items)
        for rank, (_o, v) in enumerate(items):
            o_new = rank / max(n - 1, 1) if n > 1 else 0.0
            regrouped[(node, vis, round(o_new, 3))] = v
    return manifest, regrouped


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
    """Nearest available (node, viseme, openness); degrades gracefully."""
    key = min(_cands(frames, node, viseme), key=lambda k: abs(k[2] - openness))
    return frames[key]
