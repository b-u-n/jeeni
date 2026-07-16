"""Shared avatar source-frame helpers (home-pose still + face box, from the library)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import mb

ASSETS = Path(__file__).resolve().parent.parent / "assets"


def home_still_and_box(avatar: str) -> tuple[np.ndarray, tuple[int, int, int, int], list[float]]:
    """The avatar's canonical source still + face box + home pose.

    The still is CANONICALLY stored at assets/<avatar>_source.png (versioned, visible).
    If absent it is derived — frame 0 of the home node's in-place backing clip (itself
    a SadTalker render at the library's exact 256 geometry, so everything rendered from
    it stays pixel-aligned with the backing clips) — and saved there. The face box
    comes from the clip's precomputed .boxes.npy either way; no face detection."""
    planner = mb.get_backing_planner(avatar)
    if not planner.loaded:
        planner.load()
    h = planner.home_node
    lib = mb.talking_library(avatar)
    clip = None
    for d in range(12):
        c = lib / f"a{h}_a{h}_d{d}_v0.mp4"
        if c.exists() and (lib / f"a{h}_a{h}_d{d}_v0.boxes.npy").exists():
            clip = c
            break
    if clip is None:
        raise RuntimeError(f"no in-place clip with boxes for home node a{h} in {lib}")
    pose = [float(v) for v in planner.angle_of(h)] + [0.3]

    # Custom source override (LIP_SOURCE env): a different/higher-quality identity
    # image. It has no precomputed sidecar box, so detect the face box directly; it
    # renders at 256 like everything else, and the compositor's mouth-anchor warp
    # absorbs framing differences.
    import os

    override = os.environ.get("LIP_SOURCE")
    if override:
        from .mouth_track import detect_face_box

        img = cv2.imread(override)
        if img is None:
            raise RuntimeError(f"LIP_SOURCE unreadable: {override}")
        img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
        box = detect_face_box(img)
        if box is None:
            raise RuntimeError(f"no face detected in LIP_SOURCE {override}")
        return img, box, pose

    src_png = ASSETS / f"{avatar}_source.png"
    frame = cv2.imread(str(src_png)) if src_png.exists() else None
    if frame is None:
        cap = cv2.VideoCapture(str(clip))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"could not read {clip}")
        ASSETS.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(src_png), frame)
    boxes = np.load(str(clip)[:-4] + ".boxes.npy")
    box = tuple(int(x) for x in boxes[0])
    return frame, box, pose
