"""Post-render teeth reduction over the lip library (offline, in place).

Per user spec: upper teeth keep only their TOP ~50% (the bottom edge is cut upward,
per column, and replaced with cavity), and lower teeth are removed entirely. Runs on
every library frame including densified/generated ones; idempotent via a manifest
flag. Lip pixels and masks are untouched — only interior teeth pixels change.

    python -m prototype.reduce_teeth            # process businesswoman55
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np

from .lip_library import gen_avatar, lib_dir

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("teeth")

import os

TOP_KEEP = float(os.environ.get("TEETH_TOP_KEEP", "0.57"))
                     # fraction of upper-teeth height kept; 0 = remove ALL teeth
                     # (env override for A/B experiments)
FEATHER = 3          # px, edit-boundary feather
# Interior base color: sampled from WAV2LIP's own rendition of this avatar's mouth
# (36 open frames of demo_wav2lip.mp4, darker-half median inside the inner-lip
# polygon). Offline reference only — wav2lip is not in the workflow. STATIC by spec.
WAV2LIP_INTERIOR = np.array(
    [float(x) for x in os.environ.get("TEETH_INTERIOR_BGR", "0,18,94.5").split(",")],
    np.float32)      # BGR cavity fill — PER-AVATAR (bw55 default 0,18,94.5). Re-sample
                     # for a new face: darker-half median inside the inner-lip polygon of
                     # open frames. Wrong color reads as a dark HOLE on a lighter mouth.
TEETH_HI_V = float(os.environ.get("TEETH_HI_V", "100"))
                     # upper-teeth brightness classifier (HSV V>). PER-AVATAR: bw55's teeth
                     # are warm/bright (S~130, no saturation test). A dimmer/brighter avatar
                     # needs a different cut, else teeth mis-classify -> uneven removal.
LOW_TEETH_V = float(os.environ.get("TEETH_LOW_V", "80"))
                     # bottom teeth sweep: more permissive than the upper classifier —
                     # shadowed lower teeth slipped under V>100 and survived. Env override
                     # (TEETH_LOW_V): RAISE to strip fewer lower teeth (per-avatar tuning;
                     # bw55 default 80). Too-low over-strips → dark cavity "hole".

_BACKING_CACHE: dict[tuple, np.ndarray] = {}
BACKING_IMG = Path(__file__).resolve().parent.parent / "assets" / "mouth_inside.jpg"


def mouth_backing(base_color: np.ndarray, w: int = 128, h: int = 96) -> np.ndarray:
    """Procedural MOUTH-INTERIOR texture (user compared vs a real-photo backing and
    chose this one): base = the given STATIC color (wav2lip-sampled interior),
    darkening toward the throat, soft side vignette, faint tongue-back arc,
    low-frequency noise. Anchored to each frame's interior box at paste time, so a
    wider mouth reveals more of the SAME coherent interior."""
    key = (tuple(np.round(base_color, 1)), w, h)
    if key in _BACKING_CACHE:
        return _BACKING_CACHE[key]
    base = base_color.astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ny, nx = yy / h, (xx - w / 2) / (w / 2)
    depth = 0.55 + 0.45 * np.clip(1.1 - 0.9 * ny - 0.35 * nx ** 2, 0.25, 1.0)  # throat falloff
    tongue = 1.0 + 0.14 * np.exp(-((ny - 0.78) ** 2) / 0.02 - (nx ** 2) / 0.35)  # faint tongue-back
    rng = np.random.default_rng(3)
    noise = cv2.GaussianBlur(rng.normal(0, 6.0, (h, w)).astype(np.float32), (9, 9), 0)
    tex = base[None, None, :] * (depth * tongue)[..., None] + noise[..., None]
    _BACKING_CACHE[key] = np.clip(tex, 0, 255).astype(np.float32)
    return _BACKING_CACHE[key]


def _interior_and_lips(img: np.ndarray, y_hint: float | None):
    """Lip bands (LAB a-channel) + the enclosed interior region between them."""
    H, W = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    a = lab[:, :, 1].astype(np.float32)
    r0 = int(H * 0.45)
    lower = a[r0:, :]
    thr = float(lower.mean()) + 1.2 * float(lower.std())
    bands = np.zeros((H, W), np.uint8)
    bands[r0:, :] = (lower > thr).astype(np.uint8)
    bands = cv2.morphologyEx(bands, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(bands)
    keep = np.zeros_like(bands)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 0.0015 * H * W:
            continue
        cy = cents[i][1] / H
        if cy < 0.5 or (y_hint is not None and abs(cy - y_hint) > 0.22):
            continue
        keep[labels == i] = 1
    if keep.sum() < 0.002 * H * W:
        return None, None
    # Interior via COLUMN RUNS: rows strictly between the upper band's bottom edge
    # and the lower band's top edge, per column. (A morphological close fills the
    # narrow mouth gap entirely and leaves no hole to detect.) Columns where band
    # detection fails get INTERPOLATED boundaries — otherwise the removal is
    # lopsided (half the mouth kept its teeth: harsh asymmetric bite artifact).
    te = np.full(W, np.nan, np.float32)   # bottom of upper lip, per column
    bs = np.full(W, np.nan, np.float32)   # top of lower lip, per column
    for x in range(W):
        rows = np.where(keep[:, x] > 0)[0]
        if len(rows) < 2:
            continue
        gaps = np.where(np.diff(rows) > 1)[0]
        if len(gaps) == 0:
            continue                       # single run — lips touching in this column
        if rows[gaps[-1] + 1] - rows[gaps[0]] > 1:
            te[x] = rows[gaps[0]]
            bs[x] = rows[gaps[-1] + 1]
    valid = np.where(~np.isnan(te))[0]
    if len(valid) < 4:
        return None, None
    x0, x1 = int(valid[0]), int(valid[-1])
    span = np.arange(x0, x1 + 1)
    te_i = np.interp(span, valid, te[valid])
    bs_i = np.interp(span, valid, bs[valid])
    if len(span) >= 7:                    # smooth the boundary curves (no jagged edges)
        kern = np.ones(5) / 5.0
        te_i = np.convolve(te_i, kern, mode="same")
        bs_i = np.convolve(bs_i, kern, mode="same")
    interior = np.zeros((H, W), np.uint8)
    for xi, x in enumerate(span):
        a, b = int(round(te_i[xi])) + 1, int(round(bs_i[xi]))
        if b - a >= 1:
            interior[a:b, x] = 1
    interior &= (1 - keep)                # never eat into the lips themselves
    return interior, keep


def _teeth_pixels(img: np.ndarray, interior: np.ndarray) -> np.ndarray:
    """BRIGHT pixels inside the interior = teeth. No saturation test: SadTalker's
    teeth are warm-tinted (S≈130 — the very reason they read as 'lip teeth'), so
    only brightness separates teeth (V≳130) from cavity (V≲70)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    inside = interior > 0
    if not inside.any():
        return np.zeros(interior.shape, np.uint8)
    teeth = (inside & (v > TEETH_HI_V)).astype(np.uint8)
    return cv2.morphologyEx(teeth, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))


def reduce_frame(img: np.ndarray, y_hint: float | None) -> np.ndarray | None:
    """Returns the edited image, or None if there's nothing to do."""
    H, W = img.shape[:2]
    interior, lips = _interior_and_lips(img, y_hint)
    if interior is None or interior.sum() < 20:
        return None
    teeth = _teeth_pixels(img, interior)
    if teeth.sum() < 10:
        return None

    # Split upper vs lower teeth by the interior's vertical midline per column.
    ys, xs = np.where(interior > 0)
    col_mid = np.full(W, -1.0, np.float32)
    for x in np.unique(xs):
        rows = ys[xs == x]
        col_mid[x] = (rows.min() + rows.max()) / 2.0

    # Upper teeth: SHIFT THE BOTTOM CONTOUR UP rigidly (user: "the teeth have a tooth
    # shape already — find the bottom and move up"). One constant per-frame shift =
    # (1−TOP_KEEP) × median column height; the scalloped tooth edge is preserved by
    # construction, so no cross-column smoothing that would flatten it.
    tys, txs = np.where(teeth > 0)
    cols = np.unique(txs)
    heights = []
    for x in cols:
        rows = np.sort(tys[txs == x])
        mid = col_mid[x]
        upper = rows[rows <= mid] if mid >= 0 else rows
        if len(upper):
            heights.append(upper.max() - upper.min())
    shift = (1.0 - TOP_KEEP) * (np.median(heights) if heights else 0.0)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    remove = np.zeros((H, W), np.uint8)
    if TOP_KEEP <= 0:
        remove[teeth > 0] = 1                  # ALL-teeth-removed experiment mode
    for x in cols:
        rows = np.sort(tys[txs == x])
        mid = col_mid[x]
        upper = rows[rows <= mid] if mid >= 0 else rows
        if len(upper) and shift > 0 and TOP_KEEP > 0:
            remove[upper[upper > upper.max() - shift], x] = 1  # bottom edge moved up
    # Bottom teeth: EVERYTHING bright below the midline goes — the V>100 classifier
    # missed shadowed lower teeth ("you don't always get all the teeth out the bottom").
    ys_i, xs_i = np.where(interior > 0)
    for yy, xx in zip(ys_i, xs_i):
        if col_mid[xx] >= 0 and yy > col_mid[xx] and v[yy, xx] > LOW_TEETH_V:
            remove[yy, xx] = 1
    if remove.sum() < 5:
        return None

    # Cavity fill: MOUTH-INTERIOR BACKING in the wav2lip-sampled static color.
    base_color = WAV2LIP_INTERIOR

    em = cv2.GaussianBlur(remove.astype(np.float32),
                          (2 * FEATHER + 1, 2 * FEATHER + 1), 0)[..., None]
    em = np.clip(em, 0.0, 1.0)
    # Paste the interior backing, scaled/anchored to this frame's interior bbox.
    iy, ix = np.where(interior > 0)
    y0, y1_, x0, x1_ = iy.min(), iy.max() + 1, ix.min(), ix.max() + 1
    tex = mouth_backing(base_color)
    tex_fit = cv2.resize(tex, (x1_ - x0, y1_ - y0), interpolation=cv2.INTER_LINEAR)
    fill_img = img.astype(np.float32).copy()
    fill_img[y0:y1_, x0:x1_] = tex_fit
    out = img.astype(np.float32) * (1 - em) + fill_img * em
    return np.clip(out, 0, 255).astype(np.uint8)


def run(avatar: str = "businesswoman55") -> None:
    d = lib_dir(avatar)
    mf = d / "lips.json"
    manifest = json.loads(mf.read_text())
    edited = skipped = done = 0
    for e in manifest["frames"]:
        if e.get("teeth_done"):     # per-entry marker — incremental over partial rebuilds
            done += 1
            continue
        img = cv2.imread(str(d / e["file"]))
        if img is None:
            continue
        y_hint = (float(e["mouth"][1]) / img.shape[0]) if e.get("mouth") else None
        out = reduce_frame(img, y_hint)
        e["teeth_done"] = True
        if out is None:
            skipped += 1
            continue
        cv2.imwrite(str(d / e["file"]), out)
        edited += 1
    manifest["teeth_reduced"] = {"top_keep": TOP_KEEP, "bottom": "removed"}
    mf.write_text(json.dumps(manifest, indent=1))
    logger.info("teeth reduced on %d frames (%d no-op, %d already done) -> %s",
                edited, skipped, done, mf)


if __name__ == "__main__":
    run(gen_avatar())
