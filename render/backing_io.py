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

import json
import mmap
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np


_PACK: dict | None | bool = None       # None = not tried, False = unavailable


def _frame_pack() -> dict | None:
    """The mmap'd decoded-frame store, or None. Loaded once per process; the page
    cache means every worker shares one physical copy (same deal as lips.pack)."""
    global _PACK
    if _PACK is None:
        _PACK = False
        d = os.environ.get("DJEENI_FRAMES_PACK")
        if d:
            p = Path(d)
            idx_f, blob_f = p / "frames.pack.idx.json", p / "frames.pack"
            if idx_f.exists() and blob_f.exists():
                idx = json.loads(idx_f.read_text())
                f = open(blob_f, "rb")  # noqa: SIM115 — lives as long as the process
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                # ACCESS_READ => the ndarray views are read-only, so a stray write
                # fails loudly instead of corrupting the store for every worker.
                buf = np.frombuffer(mm, dtype=np.uint8)
                # Prefault. Without it the page faults land INSIDE the composite loop
                # (measured: +22 ms/render on a cold cache) instead of once at boot;
                # workers are persistent, so paying it here amortizes to nothing.
                # Touch one byte per 4K page — cheaper than reading the whole blob.
                if os.environ.get("DJEENI_FRAMES_PREFAULT", "1") != "0":
                    t0 = time.perf_counter()
                    int(buf[::4096].sum())
                    print(f"[frames.pack] prefaulted {buf.nbytes / 1e9:.2f} GB in "
                          f"{time.perf_counter() - t0:.1f}s", file=sys.stderr)
                _PACK = {"idx": idx, "buf": buf,
                         "res": int(idx["res"]), "scale": float(idx["scale"])}
    return _PACK or None


def _from_pack(files: list[str], scale: float) -> tuple[list[np.ndarray], float] | None:
    """Frames straight out of the store, or None if it can't serve this request."""
    pk = _frame_pack()
    if pk is None or abs(pk["scale"] - scale) > 1e-6:
        return None                       # wrong resolution — decode instead
    res, buf, clips = pk["res"], pk["buf"], pk["idx"]["clips"]
    stride = res * res * 3
    out: list[np.ndarray] = []
    for f in files:
        ent = clips.get(Path(f).name)
        if ent is None:
            return None                   # unknown clip — fall back wholesale
        off = ent["off"]
        for k in range(ent["n"]):
            o = off + k * stride
            out.append(buf[o:o + stride].reshape(res, res, 3))
    return out, pk["scale"]


def read_frames(files: list[str], scale: float = 1.0) -> tuple[list[np.ndarray], float]:
    """All frames of the stitched path, in clip order (drop-in for the prototype's
    single-backing-video decode; ~27 MB for a 10 s path at 256px).

    Returns (frames, actual_scale). scale=1.0 decodes at native size and executes no
    new code — the default render path stays bit-exact. Otherwise every frame is
    INTER_AREA-downscaled to even dimensions (yuv420p needs them), and the ACTUAL
    factor is returned so the caller scales the sidecars by the same number rather
    than the requested one; the composite's geometry is only preserved under a single
    uniform factor (see generation/pipeline/bake_160.py for the same invariant).
    """
    if scale != 1.0:
        hit = _from_pack(files, scale)
        if hit is not None:
            return hit
    out: list[np.ndarray] = []
    actual = 1.0
    for f in files:
        cap = cv2.VideoCapture(f)
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if scale != 1.0:
                h, w = fr.shape[:2]
                nw, nh = max(2, int(round(w * scale)) & ~1), max(2, int(round(h * scale)) & ~1)
                actual = nw / w
                fr = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA)
            out.append(fr)
        cap.release()
    if not out:
        raise RuntimeError(f"backing clips produced no frames: {files}")
    return out, actual


def scale_sidecars(boxes: list, centers: np.ndarray, s: float):
    """Boxes + mouth centers under a uniform scale, as NEW arrays (never in place —
    the caller's may be cached/mmap'd). Rolls are ANGLES and are not scaled."""
    if s == 1.0:
        return boxes, centers
    sb = [tuple(int(round(v * s)) for v in b) for b in boxes]
    return sb, centers * s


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
    # Generation writes the track as <stem>.npz NEXT TO the clip; prefer that over the
    # shared cache, which is keyed by stem alone and so collides across avatars.
    beside = clip[:-4] + ".npz"
    if Path(beside).exists():
        return beside
    cache = os.environ.get("DJEENI_MOUTH_CACHE")
    if cache:
        alt = Path(cache) / (Path(clip).stem + ".npz")
        if alt.exists():
            return str(alt)
    raise RuntimeError(f"missing mouth-track sidecar for {clip} "
                       f"(no .mouth.npy, no sibling .npz, no DJEENI_MOUTH_CACHE hit)")


def tracks_for(files: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenated (centers, rolls) across a path's clips, frame order."""
    cs, rs = [], []
    for f in files:
        d = np.load(_mouth_npz(f))
        cs.append(d["centers"])
        rs.append(d["rolls"])
    return np.concatenate(cs), np.concatenate(rs)
