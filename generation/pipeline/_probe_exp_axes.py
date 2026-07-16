"""Probe SadTalker's 64 expression-coefficient axes for mouth-corner WIDENING.

One facerender pass where frame i shows EXP0 + ALPHA on axis i (then the same with
-ALPHA): landmarks per frame measure corner spread (x54-x48) and inner-lip aperture.
Axes with strong |Δspread| and weak |Δaperture| are the "wider not taller" channels —
their indices feed WIDEN_AXES in render_lips_sadtalker (amplified like blink channels).

    python -m prototype._probe_exp_axes [ALPHA]
"""
from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .avatar_src import home_still_and_box
from .mouth_track import landmarks_for_frame
from .paths import OUT, WORK
from .phoneme_timeline import SR, write_wav
from .render_lips_sadtalker import MIN_CLIP_S, SadTalkerLipRenderer, _free_kokoro  # noqa: F401

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("axes")


def main() -> None:
    alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5
    still, box, _pose = home_still_and_box("businesswoman55")
    src_png = str(WORK / "lipgen_source.png")
    cv2.imwrite(src_png, still)

    n_frames = 130  # 64 axes x 2 signs + baseline + padding
    work = Path(tempfile.mkdtemp(prefix="axes_"))
    wav = str(work / "probe.wav")
    write_wav(np.zeros(int(SR * (n_frames / 25.0 + 0.4)), dtype=np.float32), wav)

    r = SadTalkerLipRenderer(src_png)

    # Monkey-patch the coeff step: replace audio2exp output with axis probes.
    from scipy.io import loadmat, savemat

    orig_generate = r.audio2coeff.generate

    def probed_generate(batch, cdir, pose_style, ref):
        path = orig_generate(batch, cdir, pose_style, ref)
        m = loadmat(path)
        c = m["coeff_3dmm"]
        exp0 = c[:1, :64].copy()          # silence baseline expression
        T = c.shape[0]
        for t in range(T):
            row = exp0.copy()
            if 1 <= t <= 64:
                row[0, t - 1] += alpha
            elif 65 <= t <= 128:
                row[0, t - 65] -= alpha
            c[t, :64] = row
        savemat(path, {"coeff_3dmm": c})
        return path

    r.audio2coeff.generate = probed_generate
    frames = r.render_talking_frames(wav, expression_scale=1.0)
    log.info("%d probe frames rendered", len(frames))

    def stats(f):
        lm = landmarks_for_frame(f, box)
        if lm is None:
            return None
        spread = float(lm[54, 0] - lm[48, 0])
        aperture = float(np.mean(lm[[65, 66, 67], 1]) - np.mean(lm[[61, 62, 63], 1]))
        return spread, aperture

    base = stats(frames[0])
    rows = []
    for ax in range(64):
        sp = sn = None
        if 1 + ax < len(frames):
            sp = stats(frames[1 + ax])
        if 65 + ax < len(frames):
            sn = stats(frames[65 + ax])
        if base is None or sp is None or sn is None:
            continue
        dsp = ((sp[0] - base[0]) - (sn[0] - base[0])) / 2.0   # spread response
        dap = ((sp[1] - base[1]) - (sn[1] - base[1])) / 2.0   # aperture response
        rows.append((ax, dsp, dap))

    rows.sort(key=lambda r: -abs(r[1]))
    log.info("top axes by |corner-spread| response (axis, dSpread px, dAperture px):")
    for ax, dsp, dap in rows[:12]:
        log.info("  axis %2d: spread %+6.2f  aperture %+6.2f  ratio %5.1f",
                 ax, dsp, dap, abs(dsp) / (abs(dap) + 0.1))
    np.save(str(OUT / "exp_axis_probe.npy"), np.array(rows, dtype=np.float32))
    log.info("full table -> %s", OUT / "exp_axis_probe.npy")


if __name__ == "__main__":
    main()
