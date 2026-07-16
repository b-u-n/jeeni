"""Debug probe: render ONE exemplar via the SadTalker lip renderer and write a
contact sheet of all frames (frame index labels) → out/probe_<name>.png, plus a
mouth-openness curve computed from pixel variance in the mouth ellipse. Throwaway."""
from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .avatar_src import home_still_and_box
from .paths import OUT, WORK
from .phoneme_timeline import SR, synthesize_with_timeline, write_wav
from .render_lips_sadtalker import (MIN_CLIP_S, SadTalkerLipRenderer, _free_kokoro)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("probe")


def library_sheets(avatar: str = "businesswoman55") -> None:
    """QC mode: per pose-bin (node) contact sheet of the whole library — rows =
    visemes, cols = openness ladder — written to out/library_nXX.png. Eyeball the
    ladders (monotone opening) and the pose (visibly angled at pitch/yaw extremes)
    BEFORE compositing a demo."""
    from .lip_library import load_library

    manifest, frames = load_library(avatar)
    nodes = sorted({k[0] for k in frames})
    visemes = sorted({k[1] for k in frames})
    for node in nodes:
        rows = []
        for v in visemes:
            keys = sorted([k for k in frames if k[0] == node and k[1] == v],
                          key=lambda k: k[2])
            if not keys:
                continue
            crops = [frames[k][0].copy() for k in keys]
            ch, cw = crops[0].shape[:2]
            for c, k in zip(crops, keys):
                cv2.putText(c, f"{v} {k[2]:.2f}", (3, 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
            row = np.concatenate(crops, axis=1)
            rows.append(row)
        maxw = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 0), (0, maxw - r.shape[1]), (0, 0))) for r in rows]
        sheet = np.concatenate(rows, axis=0)
        outp = str(OUT / f"library_n{node:02d}.png")
        cv2.imwrite(outp, sheet)
        log.info("wrote %s", outp)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "sheets":
        library_sheets(sys.argv[2] if len(sys.argv) > 2 else "businesswoman55")
        return
    text = sys.argv[1] if len(sys.argv) > 1 else "father"
    scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    still, box, _pose = home_still_and_box("businesswoman55")
    y1, y2, x1, x2 = box
    src_png = str(WORK / "lipgen_source.png")
    cv2.imwrite(src_png, still)

    audio, phones = synthesize_with_timeline(text)
    pad = max(0, int(SR * MIN_CLIP_S) - len(audio)) + int(SR * 0.3)
    audio = np.concatenate([audio, np.zeros(pad, dtype=audio.dtype)])
    work = Path(tempfile.mkdtemp(prefix="probe_"))
    wav = str(work / "probe.wav")
    write_wav(audio, wav)
    log.info("phones: %s", " ".join(f"{p.ph}@{p.start:.2f}" for p in phones))
    _free_kokoro()

    r = SadTalkerLipRenderer(src_png)
    frames = r.render_talking_frames(wav, expression_scale=scale)
    log.info("%d frames", len(frames))

    # contact sheet: mouth crops, 10 per row
    crops = [f[y1:y2, x1:x2] for f in frames]
    ch, cw = crops[0].shape[:2]
    cols = 10
    rows = (len(crops) + cols - 1) // cols
    sheet = np.zeros((rows * ch, cols * cw, 3), np.uint8)
    for i, c in enumerate(crops):
        rr, cc = divmod(i, cols)
        cv2.putText(c, str(i), (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        sheet[rr * ch:(rr + 1) * ch, cc * cw:(cc + 1) * cw] = c
    out = str(OUT / "probe_sheet.png")
    cv2.imwrite(out, sheet)

    # openness metric: mean |diff| from frame 0 inside the mouth region
    H, W = ch, cw
    m0 = crops[0][int(H * 0.55):, :].astype(np.float32)
    diffs = [float(np.abs(c[int(H * 0.55):, :].astype(np.float32) - m0).mean()) for c in crops]
    log.info("mouth diff per frame: %s",
             " ".join(f"{i}:{d:.1f}" for i, d in enumerate(diffs)))
    log.info("sheet: %s", out)


if __name__ == "__main__":
    main()
