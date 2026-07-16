"""Shared blink model for the SadTalker backing-library generators (idle + talking).

Both `_gen_idle_library.py` and `_gen_library*.py` reuse SadTalker's `batch` for every
clip, which bakes ONE blink schedule into `batch['ratio_gt']` → every clip blinked
identically, and a full ratio=1 closure renders only as a faint lid-droop. This module is
the SINGLE SOURCE OF TRUTH for the fix both use: a fresh per-clip schedule (randomized
timing) + a deterministic per-d-level intensity (quadratic) + a small per-blink jitter,
plus the amplification that turns the faint eye-coeff delta into a visible blink.

Tune the blink feel HERE and both libraries follow. See IDLE_LOOP_GENERATION.md §Blinks.
"""
import numpy as np

# ── cadence ──────────────────────────────────────────────────────────────────
BLINK_INTERVAL = 2.9                      # seconds between blinks (~20/min, natural rate)
BLINK_RATE = 60.0 / BLINK_INTERVAL
BLINK_FPS = 25
BLINK_RAMP = [0.5, 0.9, 1.0, 0.9, 0.5]    # SadTalker's 5-frame close→open ramp

# ── intensity: deterministic quadratic across d-levels + per-blink jitter ────
BLINK_GAIN_LO = 1.22       # base gain at d0 — soft floor raised 22% to tighten the range
BLINK_GAIN_HI = 1.96       # base gain at the top d-level — hard ceiling dropped 0.5 (softer max blink)
BLINK_CENTER_FRAC = 0.66   # the MIDDLE d-level's base = LO + 0.66·(HI−LO) (bow of the curve)
BLINK_JITTER = 0.2         # per-blink random add-on, uniform [0, BLINK_JITTER)


def dlevel_intensity(li, n_levels):
    """Deterministic base blink gain for d-level `li` of `n_levels`, on a quadratic from
    LO (d0) to HI (top level), bowed so the MIDDLE level sits at BLINK_CENTER_FRAC of
    [LO,HI] (not the linear midpoint). q(t)=a·t²+b·t+LO, t=li/(n_levels−1)."""
    n = max(n_levels - 1, 1)
    t = li / n
    lo, hi = BLINK_GAIN_LO, BLINK_GAIN_HI
    mid = lo + BLINK_CENTER_FRAC * (hi - lo)        # value the curve passes through at t=0.5
    a = 2.0 * (lo + hi - 2.0 * mid)
    b = (hi - lo) - a
    return a * t * t + b * t + lo


def blink_schedule(num_frames, li, n_levels):
    """A FRESH blink schedule for one clip. Returns (ratio, gain):
      ratio — SadTalker blink input (overrides the once-generated `ratio_gt`),
      gain  — per-frame amplification. The d-level's quadratic gain is the BASE; each blink
              adds a per-blink random jitter [0, BLINK_JITTER). Timing/count also randomized.
    Guarantees AT LEAST ONE blink per clip, drawn at ~BLINK_RATE/min; blinks sit off the
    clip boundaries (eyes open at the seams) and never overlap."""
    ratio = np.zeros((num_frames, 1), dtype=np.float32)
    gain = np.ones((num_frames,), dtype=np.float32)
    lo, hi = 3, num_frames - len(BLINK_RAMP) - 3
    if hi <= lo:
        return ratio, gain
    base = dlevel_intensity(li, n_levels)                   # d-level sets this clip's blink floor
    expected = BLINK_RATE / 60.0 * (num_frames / BLINK_FPS)  # natural-rate count for this clip
    n = max(1, int(np.random.poisson(expected)))            # but ALWAYS ≥1 blink
    n = min(n, (hi - lo) // len(BLINK_RAMP))                # cap so they fit without overlap
    starts = sorted(np.random.choice(range(lo, hi - len(BLINK_RAMP) + 1), size=n, replace=False))
    for s in starts:
        g = base + np.random.random() * BLINK_JITTER        # + per-blink random jitter [0, JITTER)
        ratio[s:s + len(BLINK_RAMP), 0] = BLINK_RAMP
        gain[s:s + len(BLINK_RAMP)] = g
    return ratio, gain


def amplify(coeff_3dmm, exp0, gainvec):
    """Deepen blinks IN-PLACE on the expression coeffs: c[:, :64] = EXP0 + gain·(c−EXP0).
    Clean because audio2exp is deterministic in (mel, ratio), so c−EXP0 is the pure
    eye-closure delta (no mouth/pose). `gainvec` may be a per-frame array or a scalar."""
    n = len(coeff_3dmm)
    gv = gainvec[:n][:, None] if isinstance(gainvec, np.ndarray) else gainvec
    coeff_3dmm[:, :64] = exp0[:n] + gv * (coeff_3dmm[:, :64] - exp0[:n])
    return coeff_3dmm


# ── per-clip blink METADATA + weirdness (the blink-QC audit reads these) ───────
# The blinks rendered into a clip are too subtle to recover reliably from the finished
# video (the eyes never fully close). Instead the generator RECORDS each clip's schedule
# at render time and the audit reads that ground truth. Weirdness features below capture
# the schedule-driven causes of a weird-LOOKING blink in these synthetic clips.
WEIRD_FEATURES = ("gain", "seam_dist")   # gain: high = weird (hard blink); seam_dist: low = weird


def blinks_from_schedule(ratio, gain):
    """The blink events a (ratio, gain) schedule bakes in: each contiguous nonzero run of
    `ratio` is one blink → {start, len, gain}. Recorded per clip so the QC audit gets an
    EXACT count + timing instead of reconstructing blinks from pixels."""
    r = np.asarray(ratio).reshape(-1)
    g = np.asarray(gain).reshape(-1)
    out, i, n = [], 0, len(r)
    while i < n:
        if r[i] > 0:
            j = i
            while j < n and r[j] > 0:
                j += 1
            out.append({"start": int(i), "len": int(j - i), "gain": float(g[i])})
            i = j
        else:
            i += 1
    return out


def blink_features(blink, num_frames):
    """Weirdness features for one recorded blink: gain (a hard / jittered-up blink looks
    weird) and seam_dist = frames from the blink to the nearest clip boundary (a blink
    mid-stroke near the loop seam looks weird)."""
    s, ln = blink["start"], blink["len"]
    return {"gain": float(blink["gain"]),
            "seam_dist": float(min(s, num_frames - (s + ln)))}


def weirdness(blink, num_frames, stats):
    """Composite weirdness = sum of one-sided robust deviations: gain ABOVE the norm +
    seam_dist BELOW it. `stats` = {feature: (median, mad)} frozen at calibration time."""
    f = blink_features(blink, num_frames)
    tot = 0.0
    for k in WEIRD_FEATURES:
        med, mad = stats[k]
        z = (f[k] - med) / (mad if mad else 1.0)
        tot += max(0.0, z) if k == "gain" else max(0.0, -z)
    return float(tot)


def sample_schedule(num_frames, li, n_levels, force_single=False, max_weird=None,
                    stats=None, tries=400):
    """Draw a fresh blink schedule, optionally REJECTING ones that fail QC up front (cheap
    — no render): force exactly one blink and/or keep its weirdness <= max_weird. Returns
    (ratio, gain, blinks). Schedule sampling is ~free, so a flagged clip is re-rolled to a
    clean schedule and rendered ONCE rather than render→audit→repeat."""
    last = None
    for _ in range(tries):
        rr, gv = blink_schedule(num_frames, li, n_levels)
        bl = blinks_from_schedule(rr, gv)
        last = (rr, gv, bl)
        if force_single and len(bl) != 1:
            continue
        if max_weird is not None and stats is not None and bl \
                and max(weirdness(b, num_frames, stats) for b in bl) > max_weird:
            continue
        return rr, gv, bl
    return last
