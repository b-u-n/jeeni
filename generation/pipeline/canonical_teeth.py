"""CANONICAL TEETH PLATE v14 — full-width hollow, PIXEL-PRECISE clear, paste fixed PNG teeth.

The process the user asked for: (1) HOLLOW OUT the real inside of the mouth and clear what
SadTalker rendered, (2) paste in HER teeth from the plate (`bw62_just_teefies.png`), leaving
the natural GAP between the arches. Do NOT touch the lips.

  * THE HOLLOW is the whole mouth opening — `_full_hollow` traces bottom-of-upper-lip to
    top-of-lower-lip per column across the FULL width, tapering at the corners (the frozen
    `_interior_and_lips` only found the CENTER columns, so teeth used to land in a narrow
    central block with SadTalker teeth stranded on the sides — the "deleted vertical teeth"
    bug). A largest-connected-component filter drops interpolation slivers. `&= ~lips` so it
    can never include lip pixels; teeth are clipped strictly to it.
  * ZERO OUT is PIXEL-PRECISE (never block a region): only SadTalker's actual BRIGHT teeth
    pixels inside the hollow (V above a per-frame percentile) are cleared to HER OWN local
    cavity tone (median of the darker interior pixels), feathered per-pixel. Her real cavity
    is left untouched. (Region fills / mirror-symmetry made "squares in her mouth" + doubled
    teeth — removed.)
  * teeth: FIXED-size upper + lower rows (the PNG teeth are a fixed object — they do NOT
    restretch per frame; that was the shape-changing). Upper hangs from the top of the
    opening, lower sits on the jaw, at their natural (fixed) plate proportions × TEETH_SCALE.
    The opening reveals more/less of them: a GAP opens when wide, they meet when nearly
    closed. Pasted through a filled silhouette (no inter-tooth holes), rotated by head `roll`.
  * when the detector fails, a calibrated INSET ellipse is used (positioned at the real
    opening depth ay+te_off measured per node, NOT at the lip) so those frames still get
    teeth without spilling; marked `plated_fb`.

Runs after densify_lips; bw62-only via DJEENI_GEN_AVATAR. Idempotent (`teeth_plate`).

Env: TEETH_PLATE_PNG, TEETH_TOOTH_V (105), TEETH_SCALE (1.0 fixed tooth size),
     TEETH_INTERIOR_BGR (override cavity colour), TEETH_WIDTH_SCALE (1.0), TEETH_FEATHER (1).
"""
from __future__ import annotations

import json
import logging
import os
from collections import defaultdict

import cv2
import numpy as np

from .lip_library import gen_avatar, lib_dir

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("plate8")

PLATE_PNG = os.environ.get("TEETH_PLATE_PNG", r"E:\git\djeeni\bw62_just_teefies.png")
TOOTH_V = float(os.environ.get("TEETH_TOOTH_V", "105"))
WIDTH_SCALE = float(os.environ.get("TEETH_WIDTH_SCALE", "1.0"))
FEATHER = int(os.environ.get("TEETH_FEATHER", "1"))
TOP_OFFSET = float(os.environ.get("TEETH_TOP_OFFSET", "0"))
TEETH_SCALE = float(os.environ.get("TEETH_SCALE", "1.0"))       # FIXED upper-tooth size (× natural plate scale)
APERTURE_MIN = 3.0
_KER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def _fill_silhouette(mask: np.ndarray) -> np.ndarray:
    """Solidify a keyed tooth-row mask into a filled arch silhouette: bridge thin
    inter-tooth gaps then fill each column between its first and last tooth pixel, so no
    dark shows THROUGH the pasted teeth."""
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    out = np.zeros_like(m)
    for c in np.where(m.any(0))[0]:
        rows = np.where(m[:, c])[0]
        out[rows.min():rows.max() + 1, c] = 1
    return out


def _load_plate():
    """Split the plate into UPPER/LOWER tooth rows at the cavity gap. Each row keeps its
    original BGR (tooth texture) with a FILLED silhouette alpha (no inter-tooth holes)."""
    img = cv2.imread(PLATE_PNG)
    if img is None:
        raise RuntimeError(f"teeth plate not found: {PLATE_PNG}")
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    teeth = (g > TOOTH_V).astype(np.uint8)
    teeth = cv2.morphologyEx(teeth, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    ys, xs = np.where(teeth > 0)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    rowcnt = teeth[:, x0:x1 + 1].sum(axis=1)
    present = np.where(rowcnt[y0:y1 + 1] > 0.06 * float(rowcnt.max()))[0] + y0
    gaps = np.where(np.diff(present) > 1)[0]
    if len(gaps):
        biggest = gaps[int(np.argmax(np.diff(present)[gaps]))]
        u_bot = int(present[biggest])
        l_top = int(present[biggest + 1])
    else:
        u_bot = l_top = (y0 + y1) // 2
    logger.info("plate rows: upper y[%d..%d] lower y[%d..%d] width %d", y0, u_bot, l_top, y1, x1 - x0 + 1)

    # cavity tone = the plate's OWN mouth-interior colour (median of the band between the
    # arches) — used to fill the gap/hollow so it reads as her real mouth, not a black hole.
    cav = img[u_bot + 1:l_top, x0:x1 + 1].reshape(-1, 3)
    cavity = np.median(cav, axis=0).astype(np.float32) if len(cav) else np.array([20, 25, 60], np.float32)

    def row(r0, r1):
        sil = _fill_silhouette(teeth[r0:r1 + 1, x0:x1 + 1]).astype(np.float32)
        sil = cv2.GaussianBlur(sil, (2 * FEATHER + 1, 2 * FEATHER + 1), 0)
        return {"bgr": img[r0:r1 + 1, x0:x1 + 1].astype(np.float32),
                "a": np.clip(sil, 0, 1), "h": r1 - r0 + 1}
    return {"upper": row(y0, u_bot), "lower": row(l_top, y1), "width": x1 - x0 + 1,
            "cavity": cavity}


def _stamp(layer, lal, bgr, al, top, left):
    """Alpha-over a small (bgr, al) patch onto the accumulating teeth layer + its alpha."""
    H, W = lal.shape; nh, nw = bgr.shape[:2]
    y0, x0 = int(round(top)), int(round(left)); y1, x1 = y0 + nh, x0 + nw
    sy0, sx0 = max(0, -y0), max(0, -x0)
    dy0, dx0, dy1, dx1 = max(0, y0), max(0, x0), min(H, y1), min(W, x1)
    if dy1 <= dy0 or dx1 <= dx0:
        return
    b = bgr[sy0:sy0 + dy1 - dy0, sx0:sx0 + dx1 - dx0]
    aa = al[sy0:sy0 + dy1 - dy0, sx0:sx0 + dx1 - dx0][..., None]
    lc = layer[dy0:dy1, dx0:dx1]; la = lal[dy0:dy1, dx0:dx1][..., None]
    layer[dy0:dy1, dx0:dx1] = b * aa + lc * (1 - aa)
    lal[dy0:dy1, dx0:dx1] = (aa + la * (1 - aa))[..., 0]


def _full_hollow(img, y_hint):
    """FULL-WIDTH mouth opening. The frozen `_interior_and_lips` only keeps the central
    columns where a clean lip gap is found, so it hands back a narrow strip; that made the
    teeth/cavity land in a central block with SadTalker teeth on the sides. Here we detect
    the two lip bands, then per column take the bottom of the upper-lip pixels to the top of
    the lower-lip pixels — across the WHOLE mouth, tapering to nothing at the corners."""
    H, W = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    a = lab[:, :, 1].astype(np.float32)
    r0 = int(H * 0.45)
    low = a[r0:, :]
    thr = float(low.mean()) + 1.2 * float(low.std())
    bands = np.zeros((H, W), np.uint8)
    bands[r0:, :] = (low > thr).astype(np.uint8)
    bands = cv2.morphologyEx(bands, cv2.MORPH_OPEN, _KER)
    n, lb, st, ct = cv2.connectedComponentsWithStats(bands)
    keep = np.zeros_like(bands)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 0.0015 * H * W:
            continue
        cy = ct[i][1] / H
        if cy < 0.5 or (y_hint is not None and abs(cy - y_hint) > 0.22):
            continue
        keep[lb == i] = 1
    if keep.sum() < 0.002 * H * W:
        return None
    ys, xs = np.where(keep > 0)
    mcy = (int(ys.min()) + int(ys.max())) / 2.0
    te = np.full(W, np.nan, np.float32)
    bs = np.full(W, np.nan, np.float32)
    for x in np.unique(xs):
        col = np.where(keep[:, x] > 0)[0]
        up = col[col <= mcy]; lo = col[col >= mcy]
        if len(up) and len(lo):
            t, b = int(up.max()), int(lo.min())
            if b - t >= 1:
                te[x] = t; bs[x] = b
    valid = np.where(~np.isnan(te))[0]
    if len(valid) < 4:
        return None
    span = np.arange(int(xs.min()), int(xs.max()) + 1)     # FULL lip width, not just valid cols
    te_i = np.interp(span, valid, te[valid])
    bs_i = np.interp(span, valid, bs[valid])
    if len(span) >= 7:
        k = np.ones(5) / 5.0
        te_i = np.convolve(te_i, k, mode="same")
        bs_i = np.convolve(bs_i, k, mode="same")
    interior = np.zeros((H, W), np.uint8)
    for xi, x in enumerate(span):
        aa, bb = int(round(te_i[xi])) + 1, int(round(bs_i[xi]))
        if bb - aa >= 1:
            interior[aa:bb, x] = 1
    interior &= (1 - keep)                                  # never eat into the lips
    # keep only the largest blob: interpolation across a stray high column can leave thin
    # slivers reaching toward the nose — drop them so the opening is just the real mouth.
    nlb, lab, st, _ = cv2.connectedComponentsWithStats(interior, 8)
    if nlb > 1:
        interior = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return interior


def _fallback_interior(img, e, te_off, bs_off, node_w):
    """Opening estimate when the detector fails. The anchor `ay` is the MIDDLE of the upper
    lip — the mouth actually opens ~`te_off` px BELOW it (calibrated per node from the
    detected frames), so place the opening there, not at `ay` (which put teeth on the lip)."""
    H, W = img.shape[:2]
    if not e.get("mouth"):
        return None
    ax, ay = float(e["mouth"][0]), float(e["mouth"][1])
    ap = float(e.get("aperture", 0.0))
    if ap < APERTURE_MIN:
        return None
    top = ay + (te_off if te_off is not None else 6.0)     # real opening top (below the lip)
    h = max(2.0, ap)                                        # opening height = this frame's aperture
                                                            # (near-closed -> small, not a forced 8px)
    ww = (node_w if node_w else 0.34 * W) * 0.9
    m = np.zeros((H, W), np.uint8)
    cv2.ellipse(m, (int(round(ax)), int(round(top + h / 2.0))),
                (max(2, int(ww / 2)), max(1, int(round(h / 2)))), 0, 0, 360, 1, -1)
    return m


def _plate_frame(img, e, plate, teeth_w, te_off, bs_off, node_w):
    """Place HER teeth CONSISTENTLY, driven by the SMOOTH stored mouth track (anchor +
    aperture + roll), not the noisy per-frame pixel hollow (that made teeth jagged/jump and
    occasionally paint flesh). The pixel hollow is only used, heavily SMOOTHED, to hug the
    real lips where it's reliable. UPPER row = FIXED size under the upper lip (constant shape
    every frame); LOWER row FILLS down to the lower lip (reveal follows the mouth height).
    Returns (new BGR float32, used_fallback) or (None, fb)."""
    H, W = img.shape[:2]
    if not e.get("mouth"):
        return None, False
    ax, ay = float(e["mouth"][0]), float(e["mouth"][1])
    ap = float(e.get("aperture", 0.0))
    roll = float(e.get("roll", 0.0) or 0.0)

    # SMOOTH opening geometry (identical logic every frame -> consistent teeth):
    to = te_off if te_off is not None else 5.0
    te = int(round(ay + to))                                 # opening top (below the upper lip)
    bs = int(round(ay + to + max(2.0, ap)))                  # opening bottom = anchor + aperture (smooth)
    cx = ax
    gw = (node_w if node_w else 0.34 * W)

    # SMOOTH clip: an ellipse from the stored geometry, INTERSECTED with the heavily-smoothed
    # detected hollow so it hugs the real lips where reliable but has smooth (non-jagged)
    # edges. Falls back to the ellipse alone if the detector fails (never paints flesh: the
    # ellipse is anchored in the real opening by te_off + aperture).
    ell = np.zeros((H, W), np.float32)
    cv2.ellipse(ell, (int(round(cx)), (te + bs) // 2),
                (max(2, int(gw * 0.46)), max(1, (bs - te) // 2 + 1)), 0, 0, 360, 1.0, -1)
    hol = _full_hollow(img, ay / H)
    used_fallback = hol is None or int(hol.sum()) < 12
    if not used_fallback:
        holf = np.clip(cv2.GaussianBlur((hol > 0).astype(np.float32), (9, 9), 0) * 1.6, 0, 1)
        clip = ell * holf
    else:
        clip = ell
    clip = np.clip(cv2.GaussianBlur(clip, (2 * FEATHER + 1, 2 * FEATHER + 1), 0), 0, 1)
    if float(clip.max()) < 0.2:
        return None, used_fallback

    # (1) zero-out SadTalker's bright teeth inside the clip -> a FIXED warm mouth-red cavity
    # tone (never the per-frame median, which could sample lip/skin and paint flesh).
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32)
    reg = clip > 0.3
    cav = (np.array([float(x) for x in os.environ["TEETH_INTERIOR_BGR"].split(",")], np.float32)
           if os.environ.get("TEETH_INTERIOR_BGR")
           else np.clip(plate["cavity"] * 2.6, 0, 120).astype(np.float32))
    thr = float(np.percentile(v[reg], 50)) if reg.any() else 128.0
    sad = np.clip(cv2.GaussianBlur(((reg) & (v > thr)).astype(np.float32),
                  (2 * FEATHER + 1, 2 * FEATHER + 1), 0), 0, 1) * clip
    sad3 = sad[..., None]
    base = img.astype(np.float32) * (1 - sad3) + cav[None, None, :] * sad3

    # (2) teeth: UPPER fixed size under the lip; LOWER fills down to the lower lip.
    iw = max(2, int(round(teeth_w * WIDTH_SCALE)))
    left = cx - iw / 2.0
    s = iw / plate["width"] * TEETH_SCALE                    # fixed -> constant upper-tooth shape
    uh = max(1, int(round(plate["upper"]["h"] * s)))
    ubot = min(bs - 1, te + uh)
    lo_top = min(bs - 1, ubot + 1)                          # 1px gap: upper/lower separation
    lh_fill = max(1, bs - lo_top)

    layer = np.zeros((H, W, 3), np.float32)
    lal = np.zeros((H, W), np.float32)
    lb = cv2.resize(plate["lower"]["bgr"], (iw, lh_fill), interpolation=cv2.INTER_AREA)
    la = cv2.resize(plate["lower"]["a"], (iw, lh_fill), interpolation=cv2.INTER_AREA)
    _stamp(layer, lal, lb, la, lo_top, left)                # lower fills to the lower lip
    ub = cv2.resize(plate["upper"]["bgr"], (iw, uh), interpolation=cv2.INTER_AREA)
    ua = cv2.resize(plate["upper"]["a"], (iw, uh), interpolation=cv2.INTER_AREA)
    _stamp(layer, lal, ub, ua, te, left)                    # upper fixed under the lip

    if abs(roll) > 0.3:                                     # tilt the teeth to the head roll
        M = cv2.getRotationMatrix2D((float(cx), float((te + bs) / 2.0)), roll, 1.0)
        layer = cv2.warpAffine(layer, M, (W, H), flags=cv2.INTER_LINEAR)
        lal = cv2.warpAffine(lal, M, (W, H), flags=cv2.INTER_LINEAR)
    a = (lal * clip)[..., None]                            # clip stays in image space (not rotated)
    return base * (1 - a) + layer * a, used_fallback


def _node_stats(d, es):
    """From this node's detected base frames: fixed teeth span (85th pct of mouth widths),
    median mouth width, and the calibrated opening offsets below the anchor
    (te_off = interior_top - ay, bs_off = interior_bottom - ay) used by the fallback."""
    allw: list[int] = []; ot: list[float] = []; ob: list[float] = []
    for e in es:
        if not e.get("mouth") or "_g" in e["file"] or e["viseme"] in ("sil", "PP"):
            continue
        img = cv2.imread(str(d / e["file"]))
        if img is None:
            continue
        ay = float(e["mouth"][1])
        interior = _full_hollow(img, ay / img.shape[0])
        if interior is not None and interior.sum() >= 12:
            xs = np.where(interior.any(0))[0]; allw.append(int(xs.max() - xs.min()))
            iy = np.where(interior.any(1))[0]
            ot.append(int(iy.min()) - ay); ob.append(int(iy.max()) - ay)
    teeth_w = float(np.percentile(allw, 85)) if allw else None
    node_w = float(np.median(allw)) if allw else None
    te_off = float(np.median(ot)) if ot else None
    bs_off = float(np.median(ob)) if ob else None
    return teeth_w, node_w, te_off, bs_off


def run(avatar: str = "businesswoman55") -> None:
    d = lib_dir(avatar)
    mf = d / "lips.json"
    manifest = json.loads(mf.read_text())
    plate = _load_plate()
    by_node: dict[int, list[dict]] = defaultdict(list)
    for e in manifest["frames"]:
        by_node[int(e.get("node", 0))].append(e)

    done = fallbacks = 0
    for node, es in sorted(by_node.items()):
        teeth_w, node_w, te_off, bs_off = _node_stats(d, es)
        for e in es:
            if e.get("teeth_plate"):
                continue
            ap = float(e.get("aperture", 0.0))
            if e["viseme"] in ("sil", "PP") or ap < APERTURE_MIN or not e.get("mouth"):
                e["teeth_plate"] = "skip"; continue
            img = cv2.imread(str(d / e["file"]))
            if img is None:
                continue
            tw = teeth_w if teeth_w else 0.42 * img.shape[1]
            out, fb = _plate_frame(img, e, plate, tw, te_off, bs_off, node_w)
            if out is None:
                e["teeth_plate"] = "noint"; continue
            cv2.imwrite(str(d / e["file"]), np.clip(out, 0, 255).astype(np.uint8))
            e["teeth_plate"] = "plated_fb" if fb else "plated"
            done += 1; fallbacks += int(fb)
            if done % 1000 == 0:
                mf.write_text(json.dumps(manifest, indent=1)); logger.info("  ... %d", done)

    manifest["teeth_plate"] = {"src": os.path.basename(PLATE_PNG), "v": 14,
                               "teeth_scale": TEETH_SCALE}
    mf.write_text(json.dumps(manifest, indent=1))
    logger.info("canonical teeth v14: plated %d frames (%d used fallback interior) -> %s",
                done, fallbacks, mf)


if __name__ == "__main__":
    run(gen_avatar())
