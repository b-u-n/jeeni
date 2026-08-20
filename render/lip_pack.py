"""Lip library loading + frame picking — runtime port of
mouth-video-fixes/prototype/lip_library.py (load/pick only; save lives in generation/).

Two loaders behind one interface (masks are returned as raw uint8; the compositor
normalizes to float after picking):
  - lips.pack + lips.pack.idx.json — mmap'd raw blob, zero decode at boot, page cache
    shared across all workers (preferred; built by render/pack_library.py, which also
    applies the monotone aperture re-rank at pack time).
  - legacy PNG library (lips.json + per-frame PNGs + masks) — dev; re-rank at load.

The monotone re-rank and the cross-node fallback counter are pipeline invariants
(docs/PIPELINE_INVARIANTS.md).
"""
from __future__ import annotations

import json
import mmap
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

Key = tuple[int, str, float]                      # (node, viseme, openness)
LipFrame = tuple[np.ndarray, "np.ndarray | None", dict]

FALLBACKS = 0   # nonzero after a render = library missing/stale for visited nodes
                # (the v28 pale-lips bug class) — exported per render.


class LipLibrary(dict):
    """The frames dict, plus (node, viseme) and viseme indexes for _cands.

    _cands used to scan all ~13k keys twice per output frame (lip pick + chin pick);
    that was 20% of the composite leg and does not shrink with resolution. The indexes
    are built in ONE pass over the dict in ITERATION ORDER, so each candidate list is
    ordered identically to the linear scan it replaces — pick() breaks openness ties
    with min(), which keeps the first-seen key, so that ordering is a correctness
    requirement, not an implementation detail.

    The lists are the index's own; _cands is module-private and only reads them.
    """

    __slots__ = ("_by_nv", "_by_v")

    def __init__(self, frames: dict[Key, LipFrame]):
        super().__init__(frames)
        by_nv: dict[tuple[int, str], list[Key]] = defaultdict(list)
        by_v: dict[str, list[Key]] = defaultdict(list)
        for k in self:
            by_nv[(k[0], k[1])].append(k)
            by_v[k[1]].append(k)
        self._by_nv = dict(by_nv)
        self._by_v = dict(by_v)


def _load_pack(d: Path) -> tuple[dict, dict[Key, LipFrame]]:
    idx = json.loads((d / "lips.pack.idx.json").read_text())
    f = open(d / "lips.pack", "rb")  # noqa: SIM115 — lives as long as the process
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    buf = np.frombuffer(mm, dtype=np.uint8)
    frames: dict[Key, LipFrame] = {}
    for e in idx["entries"]:
        h, w, off = e["h"], e["w"], e["off"]
        img = buf[off:off + h * w * 3].reshape(h, w, 3)
        mask = buf[off + h * w * 3:off + h * w * 4].reshape(h, w)
        frames[(int(e["node"]), e["viseme"], float(e["openness"]))] = (img, mask, e)
    manifest = {k: idx.get(k) for k in ("avatar", "nodes", "size")}
    return manifest, LipLibrary(frames)


def load_library(lips_dir: str) -> tuple[dict, dict[Key, LipFrame]]:
    d = Path(lips_dir)
    if (d / "lips.pack").exists() and (d / "lips.pack.idx.json").exists():
        return _load_pack(d)   # already re-ranked at pack time

    manifest = json.loads((d / "lips.json").read_text())
    frames: dict[Key, LipFrame] = {}
    for e in manifest["frames"]:
        img = cv2.imread(str(d / e["file"]))
        if img is None:
            raise RuntimeError(f"unreadable lip frame {e['file']}")
        mask = None
        if e.get("mask"):
            mask = cv2.imread(str(d / e["mask"]), cv2.IMREAD_GRAYSCALE)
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
    return manifest, LipLibrary(regrouped)


def _cands(frames: dict[Key, LipFrame], node: int, viseme: str) -> list[Key]:
    global FALLBACKS
    by_nv = getattr(frames, "_by_nv", None)
    if by_nv is None:            # plain dict (external callers / tests) — linear scan
        cands = [k for k in frames if k[0] == node and k[1] == viseme]
        if not cands:
            FALLBACKS += 1
            cands = [k for k in frames if k[1] == viseme]  # any node, right viseme
        if not cands:
            cands = [k for k in frames if k[0] == node and k[1] == "sil"] or list(frames)
        return cands

    cands = by_nv.get((node, viseme))
    if not cands:
        FALLBACKS += 1
        cands = frames._by_v.get(viseme)                   # any node, right viseme
    if not cands:
        cands = by_nv.get((node, "sil")) or list(frames)
    return cands


def pick(frames: dict[Key, LipFrame], node: int, viseme: str,
         openness: float) -> LipFrame:
    """Nearest available (node, viseme, openness); degrades gracefully."""
    key = min(_cands(frames, node, viseme), key=lambda k: abs(k[2] - openness))
    return frames[key]
