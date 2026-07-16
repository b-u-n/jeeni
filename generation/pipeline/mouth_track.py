"""Facial-landmark mouth tracks — offline, cached per backing clip.

For each backing-library clip, run the FAN landmark model (face_alignment, already a
runtime dependency of the wav2lip engine) over every frame using the clip's existing
`.boxes.npy` face boxes (no detection needed), and cache per-frame:

    centers   (N, 2)  inner-mouth centre, full-frame pixel coords
    rolls     (N,)    mouth-corner line angle, degrees
    apertures (N,)    inner-lip vertical gap, pixels

The compositor aligns each pasted lip frame to the backing's REAL mouth position and
tilt per frame — the lips track head motion instead of sitting at the home-pose spot.
In production these become `.mouth.npy` sidecars generated next to `.boxes.npy`
(_cache_boxes.py-style); the prototype computes and caches them on demand under the
work dir (meadowbee-interviews stays read-only).
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from .paths import WORK

logger = logging.getLogger(__name__)

CACHE = WORK / "mouth_cache"
CACHE.mkdir(parents=True, exist_ok=True)

_fa = None


def _landmarker():
    global _fa
    if _fa is None:
        import face_alignment
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D,
                                           flip_input=False, device=device)
        logger.info("FAN landmarker loaded on %s", device)
    return _fa


def landmarks_for_frame(frame_bgr: np.ndarray,
                        box_yxyx: tuple[int, int, int, int]) -> np.ndarray | None:
    """(68, 2) landmarks for one frame, using a known face box (no detection)."""
    fa = _landmarker()
    y1, y2, x1, x2 = box_yxyx
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    lms = fa.get_landmarks_from_image(rgb, detected_faces=[(x1, y1, x2, y2)])
    if not lms:
        return None
    return np.asarray(lms[0], dtype=np.float32)


def detect_face_box(frame_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    """(y1, y2, x1, x2) face box via FAN's own detector + landmark extents, padded
    like the backing sidecar boxes (forehead + chin margin). For custom source
    images that have no precomputed .boxes.npy."""
    fa = _landmarker()
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    lms = fa.get_landmarks_from_image(rgb)
    if not lms:
        return None
    lm = np.asarray(lms[0], dtype=np.float32)
    x0, x1 = float(lm[:, 0].min()), float(lm[:, 0].max())
    y0, y1 = float(lm[:, 1].min()), float(lm[:, 1].max())
    w, h = x1 - x0, y1 - y0
    H, W = frame_bgr.shape[:2]
    return (max(0, int(y0 - 0.30 * h)), min(H, int(y1 + 0.10 * h)),
            max(0, int(x0 - 0.10 * w)), min(W, int(x1 + 0.10 * w)))


def mouth_stats(lm: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(anchor_xy, roll_deg, aperture_px) from 68-pt iBUG landmarks.

    The anchor is the UPPER-LIP centre (outer top arc 50-52) — NOT the inner-mouth
    centroid. The centroid drops by half the aperture when the mouth opens, so
    centroid-to-centroid alignment dragged open lip frames upward onto the backing's
    upper lip ("teeth inside her top lip"). The upper lip is aperture-invariant: the
    jaw opens downward beneath it. Corners = 48/54 → roll; aperture = inner gap."""
    anchor = lm[[50, 51, 52]].mean(axis=0)
    l, r = lm[48], lm[54]
    roll = float(np.degrees(np.arctan2(r[1] - l[1], r[0] - l[0])))
    aperture = float(np.mean(lm[[65, 66, 67], 1]) - np.mean(lm[[61, 62, 63], 1]))
    return anchor.astype(np.float32), roll, max(0.0, aperture)


def track_for_clip(clip_path: str) -> dict:
    """Per-frame mouth track for a backing clip, cached. Uses the sidecar boxes."""
    key = CACHE / (Path(clip_path).stem + ".npz")
    if key.exists():
        d = np.load(str(key))
        return {"centers": d["centers"], "rolls": d["rolls"], "apertures": d["apertures"]}

    boxes = np.load(clip_path[:-4] + ".boxes.npy")
    cap = cv2.VideoCapture(clip_path)
    centers, rolls, apertures = [], [], []
    i = 0
    last = (np.array([0.0, 0.0], np.float32), 0.0, 0.0)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        box = tuple(int(x) for x in boxes[min(i, len(boxes) - 1)])
        lm = landmarks_for_frame(fr, box)
        if lm is not None:
            c, r, a = mouth_stats(lm)
            last = (c, r, a)
        centers.append(last[0])
        rolls.append(last[1])
        apertures.append(last[2])
        i += 1
    cap.release()

    centers = np.asarray(centers, np.float32)
    rolls = np.asarray(rolls, np.float32)
    apertures = np.asarray(apertures, np.float32)
    # Landmark jitter → smooth (the head moves slowly; the mouth shouldn't wobble).
    if len(rolls) >= 7:
        from scipy.signal import savgol_filter

        centers = savgol_filter(centers, 7, 2, axis=0).astype(np.float32)
        rolls = savgol_filter(rolls, 7, 2).astype(np.float32)
    np.savez(str(key), centers=centers, rolls=rolls, apertures=apertures)
    logger.info("mouth track cached: %s (%d frames)", key.name, len(rolls))
    return {"centers": centers, "rolls": rolls, "apertures": apertures}


def tracks_for(files: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenated (centers, rolls) across a stitched path's clips, frame order."""
    cs, rs = [], []
    for f in files:
        t = track_for_clip(f)
        cs.append(t["centers"])
        rs.append(t["rolls"])
    return np.concatenate(cs), np.concatenate(rs)
