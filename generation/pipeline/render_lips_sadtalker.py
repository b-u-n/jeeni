"""SadTalker lip-library renderer — the real §7.5 pipeline (shippable frames).

Drives SadTalker OFFLINE exactly the way the library generators do (same init, same
"full" preprocess, same 256 render), but with REAL Kokoro audio so audio2exp produces
genuine mouth articulation — then LOCKS the head-pose coefficient columns (64:70) to
the source pose so the head holds perfectly still while the mouth moves.

Because the source image is frame 0 of the home-pose backing clip, the renders are
pixel-aligned with the backing library: the mouth crop taken at the home face box
pastes back onto any backing frame's face box with matching geometry and identical
SadTalker texture. Frames are harvested at articulation-ramp positions through each
exemplar's target phoneme (per the Kokoro phoneme timeline) → the (viseme, openness)
ladder, at NATIVE face-box resolution (no 96px GAN bottleneck).
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from . import mb  # noqa: F401  (path bridge)
from .avatar_src import home_still_and_box
from .lip_library import gen_avatar, save_library
from .mouth_track import landmarks_for_frame, mouth_stats
from .paths import WORK
from .phoneme_timeline import SR, synthesize_with_timeline, write_wav

logger = logging.getLogger(__name__)

SAD_DIR = WORK / "SadTalker"
FPS = 25

# (text, target misaki phoneme chars). Repetitions on purpose: the dense harvest
# collects candidate frames from EVERY occurrence of the target phone, so each repeat
# contributes another closed→peak→closed trajectory to bucket by openness.
EXEMPLARS: dict[str, tuple[str, set[str]]] = {
    "PP": ("mmm, hmm. mama, bombom. mmm, hmm.", {"m"}),
    "FF": ("fifty five, forever fond, fifty five", {"f"}),
    "TH": ("think things through, this thing, think things through", {"θ", "ð"}),
    "DD": ("today, deed done, today, dawdle", {"d", "t"}),
    "kk": ("cuckoo, cocoa, cuckoo, koala", {"k"}),
    "CH": ("shush, shoosh, shush, hush", {"ʃ"}),
    "SS": ("hiss, hiss, so soft, hiss", {"s"}),
    "nn": ("nun, noon, nun, nono", {"n"}),
    "RR": ("roar, rural, roar, aurora", {"ɹ"}),
    "aa": ("ah, father, calm palm. ah, father.", {"ɑ", "a"}),
    "E":  ("eh, bed, said red, fed. eh, bed.", {"ɛ"}),
    "I":  ("ee, see, free tea. ee, see.", {"i"}),
    "O":  ("aw, law, raw dawn. aw, law.", {"ɔ"}),
    "U":  ("ooh, boo, too soon. ooh, boo.", {"u"}),
}

N_LEVELS = 20  # openness buckets per viseme ("partial visemes"); raised 12→20 with the
               # less-open mouth spec — finer granularity in the low range where speech
               # now lives. Offline-only cost; runtime lookup is openness-nearest.
# NOTE: teeth-suppression selection (drop/cost weighting) was tried and REVERTED —
# it silently cut vowels' wide-open frames (aa capped at 7px aperture vs 13px) and the
# mouth stopped visibly opening. Teeth are accepted; buckets select purely by aperture.

# Articulation-metric harvest: SadTalker's audio2exp anticipates phonemes by ~2-3
# frames and short vowels articulate for ~1 frame, so clock-time sampling misses the
# open mouth (verified with _probe_articulation). Instead: within a window around the
# target phone, measure per-frame mouth motion vs the clip's first (closed) frame and
# pick frames by metric — peak = full openness, ramp-to-peak = the lower steps.
WINDOW_BEFORE = 4  # frames before phone start to include (anticipation)
WINDOW_AFTER = 2   # frames after phone end

# Closure visemes: the target shape is the lips PRESSED TOGETHER, so pick the metric
# MINIMUM in the window (max motion during an m/b/p is the surrounding opening, not
# the closure itself). The openness ladder degenerates toward the closure frame —
# fine, the compositor's cross-fade provides the ramp.
CLOSURE_VISEMES = {"PP"}
# Jaw visemes: raw pixel-diff rewards lip retraction over clenched teeth (lots of
# change, zero jaw drop). An open jaw reads as a DARK mouth cavity, so these pick by
# darkening instead — frames where the mouth region gets darker than the closed base.
JAW_VISEMES = {"aa", "E", "O", "U"}

# Mouth-corner WIDENING (empirical, _probe_exp_axes.py on this avatar): these exp-coeff
# axes move the corners laterally with little/no aperture coupling. Amplify ONLY the
# TIME-VARYING part (deviation from each clip's own mean): amplifying vs the silence
# baseline scaled the static wide-offset of speech itself — uniformly stretched lips
# ("clown mouth") with no extra corner MOTION. Dynamic-only = motion, natural rest.
WIDEN_AXES = [4, 48, 58, 43, 12, 18, 19]
WIDEN_GAIN = 1.0   # REVERTED (was 2.2): amplifying corner deltas baked rest+12% spread
                   # into every retraction-heavy viseme (I/E/SS/kk/nn/DD all peaked at
                   # 54px vs 48px rest) — the "mouth turns into a line" complaint.
                   # Global width preference lives in the compositor's WIDEN_X sweep.
# Spread guardrail at harvest: candidates wider than rest × cap are rejected (the
# line-mouth can't enter the ladder even if renders misbehave).
SPREAD_CAP = 1.08
SPREAD_CAP_I = 1.12   # I is legitimately the spread shape — slightly more headroom
# Jaw ("fish mouth" fix): probe axes with strong APERTURE response and ~zero corner
# coupling (1: -3.7px, 7: -3.0, 6: -2.0, 2: -2.8 w/ minor spread). Same dynamic-only
# amplification — more jaw travel, natural rest position.
JAW_AXES = [1, 7, 6, 2]
JAW_GAIN = 1.0   # REVERTED to baseline (probe showed 1.0/1.6/3.0 → 15/17/21px works,
                 # but boosted renders + chin warp = "wayyy too much jaw" per user;
                 # the compositor chin warp alone renders the jaw movement)


def _mouth_diff(crops: list[np.ndarray]) -> np.ndarray:
    base = crops[0][int(crops[0].shape[0] * 0.55):, :].astype(np.float32)
    return np.array([float(np.abs(c[int(c.shape[0] * 0.55):, :].astype(np.float32)
                                  - base).mean()) for c in crops])


def _mouth_darkening(crops: list[np.ndarray]) -> np.ndarray:
    """Mean luma DROP vs the closed first frame, mouth region only. Clenched white
    teeth brighten (negative); an open jaw's cavity darkens (positive)."""
    h0 = int(crops[0].shape[0] * 0.55)
    base = cv2.cvtColor(crops[0][h0:], cv2.COLOR_BGR2GRAY).astype(np.float32)
    out = []
    for c in crops:
        g = cv2.cvtColor(c[h0:], cv2.COLOR_BGR2GRAY).astype(np.float32)
        out.append(float(np.clip(base - g, 0, None).mean()))
    return np.array(out)


def _teeth_brightness(crops: list[np.ndarray]) -> np.ndarray:
    """Mean luma RISE vs the closed first frame — bared teeth brighten the mouth
    region. Used as a penalty when choosing among frames of equal openness."""
    h0 = int(crops[0].shape[0] * 0.55)
    base = cv2.cvtColor(crops[0][h0:], cv2.COLOR_BGR2GRAY).astype(np.float32)
    out = []
    for c in crops:
        g = cv2.cvtColor(c[h0:], cv2.COLOR_BGR2GRAY).astype(np.float32)
        out.append(float(np.clip(g - base, 0, None).mean()))
    return np.array(out)


def _lip_region(base: np.ndarray) -> np.ndarray | None:
    """Segment the actual LIPS on the resting crop by color: the LAB a-channel (red-
    green axis) is distinctly high on lips. Lower-face only, largest component wins.
    This is the anchor every per-frame mask must connect to — and the sil mask itself."""
    H, W = base.shape[:2]
    lab = cv2.cvtColor(base, cv2.COLOR_BGR2LAB)
    a = lab[:, :, 1].astype(np.float32)
    lower = a[int(H * 0.45):, :]
    thr = float(lower.mean()) + 1.3 * float(lower.std())
    m = np.zeros((H, W), np.uint8)
    m[int(H * 0.45):, :] = (lower > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, labels, stats, _c = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[big, cv2.CC_STAT_AREA] < 0.002 * H * W:
        return None
    return (labels == big).astype(np.uint8)


def _lips_only_mask(crop: np.ndarray, y_hint: float | None = None) -> np.ndarray | None:
    """Per-frame LIPS-ONLY alpha mask: color-segment the lip bands of THIS frame (LAB
    a-channel; an open mouth yields separate upper/lower bands), bridge across the open
    cavity, hole-fill so the cavity/teeth between the lips are included, then a SMALL
    3px flesh margin and a distance-transform edge ramp (~5px) — smooth controlled
    falloff, unlike blurring a binary. Nothing that isn't lip/cavity is included.
    `y_hint`: expected lip-row centre (fraction of H) from the resting frame — filters
    out other reddish regions. Returns float32 0..1 or None if segmentation fails."""
    H, W = crop.shape[:2]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    a = lab[:, :, 1].astype(np.float32)
    r0 = int(H * 0.45)
    lower = a[r0:, :]
    thr = float(lower.mean()) + 1.2 * float(lower.std())
    raw = np.zeros((H, W), np.uint8)
    raw[r0:, :] = (lower > thr).astype(np.uint8)
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(raw)
    keep = np.zeros_like(raw)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 0.0015 * H * W:
            continue
        cy = cents[i][1] / H
        if cy < 0.5:
            continue
        if y_hint is not None and abs(cy - y_hint) > 0.22:
            continue
        keep[labels == i] = 1
    if keep.sum() < 0.002 * H * W:
        return None
    # Bridge upper/lower lip bands across the open cavity, then fill enclosed holes
    # (cavity + teeth BETWEEN the lips belong to the paste; cheeks/chin do not).
    kb = max(7, (int(0.16 * min(H, W)) | 1))
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kb, kb)))
    ff = keep.copy()
    ffmask = np.zeros((H + 2, W + 2), np.uint8)
    cv2.floodFill(ff, ffmask, (0, 0), 1)
    keep = keep | (1 - ff)                      # holes = not reachable from border
    # ELLIPTICAL-METRIC band (user spec): fit an ellipse to the mouth shape to get its
    # ANGLE and ASPECT — nothing else. The flesh band = every pixel within MARGIN of
    # the actual shape boundary measured in that metric (5px at the ellipse's height
    # axis, 5×aspect at the sides — wider left/right than top/bottom), fully opaque;
    # then a FADE-px falloff in the same metric. The band follows the mouth's own
    # contour; the ellipse only warps the distance measure.
    MARGIN, FADE = 5.0, 5.0
    CORNER_EXTRA_PX = 1.0   # user: +1px wider at the corners — bump the metric's
                            # aspect by 1/MARGIN so only lateral reach grows
    cnts, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    if len(c) >= 5:
        (ecx, ecy), (d1, d2), ang = cv2.fitEllipse(c)
        ratio = float(np.clip(max(d1, d2) / max(min(d1, d2), 1e-3), 1.0, 4.0))
        theta = float(ang if d1 >= d2 else ang + 90.0)   # major-axis angle, degrees
    else:
        ecx, ecy, ratio, theta = W / 2.0, H * 0.75, 2.0, 0.0
    ratio += CORNER_EXTRA_PX / MARGIN
    # Rotate mouth axis to horizontal, compress x by the aspect so the metric becomes
    # isotropic, take the true distance transform there, band+fade, undo.
    M1 = cv2.getRotationMatrix2D((ecx, ecy), theta, 1.0)
    rot = cv2.warpAffine(keep, M1, (W, H), flags=cv2.INTER_NEAREST)
    sw = max(4, int(round(W / ratio)))
    small = cv2.resize(rot, (sw, H), interpolation=cv2.INTER_NEAREST)
    dist = cv2.distanceTransform((small == 0).astype(np.uint8), cv2.DIST_L2, 3)
    a = np.clip(1.0 - (dist - MARGIN) / FADE, 0.0, 1.0).astype(np.float32)
    a[small > 0] = 1.0
    a = cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)
    M2 = cv2.getRotationMatrix2D((ecx, ecy), -theta, 1.0)
    alpha = cv2.warpAffine(a, M2, (W, H), flags=cv2.INTER_LINEAR)
    return np.clip(np.maximum(alpha, keep.astype(np.float32)), 0.0, 1.0)


class SadTalkerLipRenderer:
    """Holds the loaded SadTalker models + the prepared source identity."""

    def __init__(self, source_png: str):
        if not (SAD_DIR / "inference.py").exists():
            raise RuntimeError(f"SadTalker not installed at {SAD_DIR} "
                               "(run scripts/setup_sadtalker_local.sh)")
        os.chdir(SAD_DIR)
        if str(SAD_DIR) not in sys.path:
            sys.path.insert(0, str(SAD_DIR))
        import torch

        _orig = torch.load
        torch.load = lambda *a, **k: _orig(*a, **{**k, "weights_only": False})

        from src.facerender.animate import AnimateFromCoeff
        from src.generate_batch import get_data
        from src.generate_facerender_batch import get_facerender_data
        from src.test_audio2coeff import Audio2Coeff
        from src.utils.init_path import init_path
        from src.utils.preprocess import CropAndExtract

        self._get_data = get_data
        self._get_facerender_data = get_facerender_data
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        paths = init_path(str(SAD_DIR / "checkpoints"), str(SAD_DIR / "src" / "config"),
                          256, False, "full")
        logger.info("loading SadTalker models on %s ...", self.device)
        self.preprocess = CropAndExtract(paths, self.device)
        self.audio2coeff = Audio2Coeff(paths, self.device)
        self.animate = AnimateFromCoeff(paths, self.device)

        self.work = Path(tempfile.mkdtemp(prefix="liprender_"))
        self.source_png = source_png
        ffd = self.work / "first"
        ffd.mkdir(parents=True, exist_ok=True)
        self.first_coeff_path, self.crop_pic_path, self.crop_info = self.preprocess.generate(
            source_png, str(ffd), "full", source_image_flag=True, pic_size=256)
        from scipy.io import loadmat

        self.src_pose6 = loadmat(self.first_coeff_path)["coeff_3dmm"][0, 64:70].astype(float)
        self.exp0: np.ndarray | None = None   # silence-baseline expression (64,)
        logger.info("source prepared: %s", source_png)

    def calibrate_exp0(self, sil_wav: str) -> None:
        """Expression baseline from silence — the reference the widening amplification
        scales deltas against (same pattern as the generators' blink EXP0)."""
        from scipy.io import loadmat

        batch = self._get_data(self.first_coeff_path, sil_wav, self.device, None, still=False)
        cdir = self.work / "exp0"
        cdir.mkdir(exist_ok=True)
        path = self.audio2coeff.generate(batch, str(cdir), 0, None)
        self.exp0 = loadmat(path)["coeff_3dmm"][:, :64].mean(axis=0).astype(np.float64)
        logger.info("exp0 calibrated (silence baseline)")

    def pose6_for_angles(self, yaw: float, pitch: float, roll: float) -> np.ndarray:
        """Head-pose coeff row for target angles (degrees). Coeff order is
        [pitch, yaw, roll] in RADIANS (the generators' seed3 convention); the
        translation components (3:6) stay at the source's values."""
        p = self.src_pose6.copy()
        p[0] = np.radians(pitch)
        p[1] = np.radians(yaw)
        p[2] = np.radians(roll)
        return p

    def render_talking_frames(self, wav_path: str, expression_scale: float = 1.0,
                              pose6: np.ndarray | None = None) -> list[np.ndarray]:
        """Full SadTalker render of `wav_path` with the head LOCKED at `pose6`
        (default: the source pose). Returns the frames (BGR, 256×256) at 25 fps."""
        from scipy.io import loadmat, savemat

        batch = self._get_data(self.first_coeff_path, wav_path, self.device, None, still=False)
        cdir = self.work / "coeff"
        cdir.mkdir(exist_ok=True)
        coeff_path = self.audio2coeff.generate(batch, str(cdir), 0, None)

        m = loadmat(coeff_path)
        c = m["coeff_3dmm"]
        lock = self.src_pose6 if pose6 is None else pose6
        c[:, 64:70] = lock[None, :]  # lock the head at the requested pose, every frame
        for axes, gain in ((WIDEN_AXES, WIDEN_GAIN), (JAW_AXES, JAW_GAIN)):
            if gain != 1.0:
                for ax in axes:      # amplify MOTION only (dynamic part, per-clip mean)
                    mu = float(c[:, ax].mean())
                    c[:, ax] = mu + gain * (c[:, ax] - mu)
        locked = str(self.work / "locked.mat")
        savemat(locked, {"coeff_3dmm": c})

        rd = self.work / "r"
        rd.mkdir(exist_ok=True)
        # batch 4 (not the generators' 8): this dev box shares 12 GB VRAM with the
        # display; 8 contributed to a machine-crashing overload on the first attempt.
        data = self._get_facerender_data(locked, self.crop_pic_path, self.first_coeff_path,
                                         wav_path, 4, None, None, None,
                                         expression_scale=expression_scale,
                                         still_mode=False, preprocess="full", size=256)
        result = self.animate.generate(data, str(rd), self.source_png, self.crop_info,
                                       enhancer=None, background_enhancer=None,
                                       preprocess="full", img_size=256)
        norm = str(self.work / "norm.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", result,
                        "-vf", "scale=256:256,setsar=1", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "18",
                        "-an", norm], check=True)
        cap = cv2.VideoCapture(norm)
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        shutil.rmtree(rd, ignore_errors=True)
        import torch

        if self.device == "cuda":
            torch.cuda.empty_cache()  # keep VRAM headroom between exemplar renders
        if not frames:
            raise RuntimeError("SadTalker produced no frames")
        return frames


MIN_CLIP_S = 2.0  # SadTalker's random-blink generator crashes on ~21-frame clips
                  # (random.choice on an empty range); ≥2 s (50 frames) is always safe.


def _synth_exemplars(work: Path) -> dict[str, tuple[str, list[tuple[int, int]]]]:
    """Phase 1 — Kokoro only: synthesize every exemplar, return
    viseme -> (wav_path, [frame windows around EVERY occurrence of a target phone]).
    All audio is padded to MIN_CLIP_S. Kokoro is freed by the caller before SadTalker
    loads (running both on the GPU at once overloaded the machine)."""
    out: dict[str, tuple[str, list[tuple[int, int]]]] = {}
    for viseme, (text, targets) in EXEMPLARS.items():
        audio, phones = synthesize_with_timeline(text)
        pad = max(0, int(SR * MIN_CLIP_S) - len(audio)) + int(SR * 0.3)
        audio = np.concatenate([audio, np.zeros(pad, dtype=audio.dtype)])
        wav_path = str(work / f"ex_{viseme}.wav")
        write_wav(audio, wav_path)

        windows = [(int(p.start * FPS) - WINDOW_BEFORE, int(p.end * FPS) + WINDOW_AFTER)
                   for p in phones if p.ph in targets]
        if not windows:
            logger.warning("%s: no %s in %r — skipped", viseme, targets, text)
            continue
        out[viseme] = (wav_path, windows)
        logger.info("%s: %r → %d occurrence windows", viseme, text, len(windows))
    return out


def _free_kokoro() -> None:
    import gc

    from . import phoneme_timeline

    phoneme_timeline._pipelines.clear()
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


Key = tuple[int, str, float]  # (node, viseme, openness)


def _harvest_node(r: SadTalkerLipRenderer, node: int, pose6: np.ndarray,
                  box: tuple[int, int, int, int], sil_wav: str,
                  exemplars: dict, expression_scale: float,
                  frames_out: dict[Key, np.ndarray], extras_out: dict[Key, dict],
                  masks: dict[Key, np.ndarray]) -> None:
    """Render + harvest the full viseme set at ONE head pose (node bin)."""
    y1, y2, x1, x2 = box

    def _extra(stat, ap):
        c_full, roll, _ = stat
        return {"mouth": [round(float(c_full[0] - x1), 1),
                          round(float(c_full[1] - y1), 1)],
                "roll": round(stat[1], 2), "aperture": round(ap, 1), "node": node}

    # sil at this pose: resting mouth + the lip-color anchor for this node's masks.
    sil_frames = r.render_talking_frames(sil_wav, expression_scale, pose6=pose6)
    sil_mid = sil_frames[len(sil_frames) // 2]
    base = sil_mid[y1:y2, x1:x2].copy()
    frames_out[(node, "sil", 0.0)] = base
    sl = landmarks_for_frame(sil_mid, box)
    rest_spread = None
    if sl is not None:
        st = mouth_stats(sl)
        extras_out[(node, "sil", 0.0)] = _extra(st, st[2])
        rest_spread = float(sl[54, 0] - sl[48, 0])
    lips = _lip_region(base)
    if lips is None:
        raise RuntimeError(f"lip segmentation failed at node {node}")
    rows = np.where(lips.any(axis=1))[0]
    lips_y_hint = float((rows[0] + rows[-1]) / 2) / lips.shape[0]  # expected lip row
    sil_mask = _lips_only_mask(base, y_hint=lips_y_hint)
    if sil_mask is None:
        raise RuntimeError(f"lips-only mask failed on the resting crop at node {node}")
    masks[(node, "sil", 0.0)] = sil_mask

    for viseme, (wav_path, windows) in exemplars.items():
        # Jaw visemes at 1.5: v7's drop to 1.35 (an anti-teeth move) removed the real
        # jaw drops entirely — the ladder filled with lips-parted-over-clenched-teeth
        # frames and the mouth interior had no cavity at all. Teeth control lives in
        # the interior-score pick below instead.
        scale = 1.5 if viseme in JAW_VISEMES else expression_scale
        frames = r.render_talking_frames(wav_path, scale, pose6=pose6)
        crops = [f[y1:y2, x1:x2].copy() for f in frames]

        # TRUE openness via facial landmarks: inner-lip aperture per frame — teeth-
        # independent and geometrically ordered (pixel proxies mis-ranked frames and
        # the mid buckets weren't mid). Also yields mouth centre + roll per frame for
        # the compositor's alignment warp.
        stats = []
        spreads = []
        for f in frames:
            lm = landmarks_for_frame(f, box)
            if lm is not None:
                stats.append(mouth_stats(lm))
                spreads.append(float(lm[54, 0] - lm[48, 0]))
            else:
                stats.append((np.array([(x1 + x2) / 2, (y1 + y2) / 2], np.float32), 0.0, 0.0))
                spreads.append(0.0)
        spreads = np.array(spreads)
        aperture = np.array([s[2] for s in stats])
        raw = -aperture if viseme in CLOSURE_VISEMES else aperture

        # SINGLE-TRAJECTORY harvest: the whole ladder comes from the ONE occurrence
        # with the best interior (max cavity darkening for jaw visemes, max aperture
        # otherwise). A ladder assembled from different takes plays back as a
        # slideshow of unrelated mouth interiors; one trajectory opens like a mouth.
        teeth = _teeth_brightness(crops)
        dark = _mouth_darkening(crops)
        # Strong cavity bias: the user spec is "mostly black inside, a SMALL amount of
        # actual teeth" — at equal openness a dark-interior frame always beats a
        # teeth-forward one.
        interior = teeth - 2.5 * dark   # lower = cavity-dark, higher = teeth-grin

        def _win_cands(w) -> list[int]:
            return list(range(max(0, w[0]), min(len(crops), w[1] + 1)))

        score_by = dark if viseme in JAW_VISEMES else aperture
        best_win = max(windows, key=lambda w: max(float(score_by[c]) for c in _win_cands(w)))
        cand = _win_cands(best_win)
        if rest_spread:
            cap = rest_spread * (SPREAD_CAP_I if viseme == "I" else SPREAD_CAP)
            narrow = [c for c in cand if spreads[c] <= cap]
            k = max(4, N_LEVELS // 3)
            if len(narrow) >= k:
                cand = narrow   # line-mouth frames can't enter the ladder
            else:               # whole trajectory is wide → keep only its narrowest half
                cand = sorted(cand, key=lambda c: float(spreads[c]))[:max(k, len(cand) // 2)]
        xs = raw[cand]
        xs = (xs - xs.min()) / max(float(xs.max() - xs.min()), 1e-6)
        x_of = dict(zip(cand, xs))
        TIE_TOL = 0.15
        for b in np.linspace(0.0, 1.0, N_LEVELS):
            near = [c for c in cand if abs(x_of[c] - b) <= TIE_TOL]
            if near:  # among equal-aperture frames prefer dark cavity over bared teeth
                best = min(near, key=lambda c: float(interior[c]))
            else:
                best = min(cand, key=lambda c: abs(x_of[c] - b))
            key = (node, viseme, round(float(b), 3))
            frames_out[key] = crops[best]
            extras_out[key] = _extra(stats[best], float(aperture[best]))
            m = _lips_only_mask(crops[best], y_hint=lips_y_hint)
            masks[key] = m if m is not None else masks[(node, "sil", 0.0)]
        logger.info("n%d %s: window f%d-f%d of %d, aperture %.1f-%.1fpx, peak dark %.1f",
                    node, viseme, best_win[0], best_win[1], len(windows),
                    float(aperture[cand].min()), float(aperture[cand].max()),
                    float(dark[cand].max()))


def render_library(avatar: str = "businesswoman55",
                   expression_scale: float = 1.3,
                   nodes: list[int] | None = None) -> Path:
    # expression_scale 1.3 (not the backing libraries' 0.6, not neutral 1.0): audio2exp
    # at 1.0 parts the lips but barely drops the jaw — "ah" came out as clenched teeth.
    still, box, pose = home_still_and_box(avatar)
    src_png = str(WORK / "lipgen_source.png")
    cv2.imwrite(src_png, still)

    # Pose bins = the talking library's own nodes, so lips are rendered AT the angles
    # the backing actually visits (frontal lips pasted on a pitched/turned face was the
    # "doesn't track her face" failure — position alone can't fake perspective).
    planner = mb.get_backing_planner(avatar)
    if not planner.loaded:
        planner.load()
    node_angles = [[float(v) for v in a] for a in planner.angles]  # [yaw, pitch, roll]
    node_ids = nodes if nodes is not None else list(range(len(node_angles)))

    work = Path(tempfile.mkdtemp(prefix="lipsynth_"))
    exemplars = _synth_exemplars(work)          # phase 1: Kokoro
    _free_kokoro()                              # GPU handoff
    r = SadTalkerLipRenderer(src_png)           # phase 2: SadTalker
    sil_wav = str(work / "sil.wav")
    write_wav(np.zeros(int(SR * MIN_CLIP_S), dtype=np.float32), sil_wav)

    meta = {"source": "sadtalker-locked-pose",
            "expression_scale": expression_scale,
            "face_box": list(box),
            "nodes": node_angles}   # FULL node table — entries reference by index
    out = None
    for node in node_ids:
        yaw, pitch, roll = node_angles[node]
        pose6 = r.pose6_for_angles(yaw, pitch, roll)
        logger.info("=== node %d (of %s): yaw %.1f pitch %.1f roll %.1f ===",
                    node, node_ids, yaw, pitch, roll)
        frames_out: dict[Key, np.ndarray] = {}
        extras_out: dict[Key, dict] = {}
        masks: dict[Key, np.ndarray] = {}
        _harvest_node(r, node, pose6, box, sil_wav, exemplars, expression_scale,
                      frames_out, extras_out, masks)
        # Save PER NODE with merge — an interrupted run (shell timeout, crash) keeps
        # every completed node and resumes with the missing ones.
        out = save_library(avatar, frames_out, src_pose_deg=pose, masks=masks,
                           extras=extras_out, meta=meta, merge=True)
        logger.info("node %d saved (%d frames)", node, len(frames_out))
    logger.info("SadTalker lip library at: %s", out)
    return out


def missing_nodes(avatar: str = "businesswoman55") -> list[int]:
    """Node ids not yet fully present in the saved manifest (resume helper)."""
    import json as _json

    from .lip_library import lib_dir

    planner = mb.get_backing_planner(avatar)
    if not planner.loaded:
        planner.load()
    want = set(range(len(planner.angles)))
    mf = lib_dir(avatar) / "lips.json"
    if not mf.exists():
        return sorted(want)
    entries = _json.loads(mf.read_text()).get("frames", [])
    per_node: dict[int, int] = {}
    for e in entries:
        per_node[int(e.get("node", 0))] = per_node.get(int(e.get("node", 0)), 0) + 1
    full = len(EXEMPLARS) * N_LEVELS + 1
    return sorted(n for n in want if per_node.get(n, 0) < full)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    avatar = gen_avatar()
    logger.info("avatar: %s", avatar)
    if len(sys.argv) > 1:   # explicit node list, e.g. `... render_lips_sadtalker 0,8,11`
        todo = sorted({int(x) for x in sys.argv[1].split(",")})
    else:
        todo = missing_nodes(avatar)
    if not todo:
        logger.info("library complete — nothing to render")
    else:
        logger.info("rendering nodes: %s", todo)
        render_library(avatar, nodes=todo)
