"""Backing-clip IO: sequential frame decode + precomputed sidecar loading.

Runtime NEVER runs face/landmark models — every per-frame quantity comes from
sidecars generated offline (generation/sidecars/):

    <clip>.boxes.npy   per-frame face boxes (y1, y2, x1, x2), avatar resolution
    <clip>.mouth.npy   per-frame mouth track: centers (N,2), rolls (N,), apertures (N,)
                       (structured .npz saved with numpy — same arrays the prototype
                       cached in mouth_cache/<stem>.npz)

Dev fallback: DJEENI_MOUTH_CACHE can point at the prototype's mouth_cache dir so the
existing per-clip npz caches are reused without copying them next to the clips.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np


def read_frames(files: list[str]) -> list[np.ndarray]:
    """All frames of the stitched path, in clip order (drop-in for the prototype's
    single-backing-video decode; ~27 MB for a 10 s path at 256px)."""
    out: list[np.ndarray] = []
    for f in files:
        cap = cv2.VideoCapture(f)
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            out.append(fr)
        cap.release()
    if not out:
        raise RuntimeError(f"backing clips produced no frames: {files}")
    return out


def boxes_for(files: list[str]) -> list[tuple[int, int, int, int]]:
    out = []
    for f in files:
        bf = f[:-4] + ".boxes.npy"
        if not Path(bf).exists():
            raise RuntimeError(f"missing boxes sidecar: {bf}")
        out.extend(tuple(int(x) for x in b) for b in np.load(bf))
    return out


def _mouth_npz(clip: str) -> str:
    side = clip[:-4] + ".mouth.npy"
    if Path(side).exists():
        return side
    cache = os.environ.get("DJEENI_MOUTH_CACHE")
    if cache:
        alt = Path(cache) / (Path(clip).stem + ".npz")
        if alt.exists():
            return str(alt)
    raise RuntimeError(f"missing mouth-track sidecar for {clip} "
                       f"(no .mouth.npy and no DJEENI_MOUTH_CACHE hit)")


def tracks_for(files: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenated (centers, rolls) across a path's clips, frame order."""
    cs, rs = [], []
    for f in files:
        d = np.load(_mouth_npz(f))
        cs.append(d["centers"])
        rs.append(d["rolls"])
    return np.concatenate(cs), np.concatenate(rs)
