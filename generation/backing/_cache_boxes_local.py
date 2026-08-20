"""LOCAL adaptation of _cache_boxes.py — per-frame face boxes for backing clips.

The Docker version used meadowbee's Wav2LipEngine._detect_face (wav2lip = S3FD detector +
box; the module is gone from this checkout). FAN ships the SAME detector family (SFDDetector),
so we use FAN's `face_detector.detect_from_image` directly — calibrated against bw55's real
wav2lip boxes: wav2lip box == SFD bbox + ~0.056·h bottom pad (top/left/right ≈ 0). This
reproduces the exact box geometry the compositor expects (a landmark-extent box was ~1.29x too
wide -> huge mouth, and shaped wrong -> smear). Boxes at min(image, AVATAR_RESOLUTION). Saves
<clip>.boxes.npy (y1,y2,x1,x2). Resumable.

Run: AVATAR_NAME=businesswoman63 AVATAR_IMG="E:\\git\\djeeni\\businesswoman63.png" \
     <venv-py> -m generation.backing._cache_boxes_local
"""
import glob
import os

import cv2
import numpy as np
from PIL import Image

from generation.pipeline.mouth_track import _landmarker

_FD = _landmarker().face_detector      # SFDDetector (S3FD), same family wav2lip used
BOT_PAD = 0.056                        # wav2lip's chin extension below the SFD box


def sfd_box(fr, W, H):
    det = _FD.detect_from_image(fr[..., ::-1].copy())   # BGR->RGB; [[x1,y1,x2,y2,score],...]
    if det is None or len(det) == 0:
        return None
    x1, y1, x2, y2 = (float(v) for v in max(det, key=lambda d: d[4])[:4])
    h = y2 - y1
    return (max(0, int(round(y1))), min(H, int(round(y2 + BOT_PAD * h))),
            max(0, int(round(x1))), min(W, int(round(x2))))


NAME = os.environ.get("AVATAR_NAME", "businesswoman63")
AV_IMG = os.environ.get("AVATAR_IMG", r"E:\git\djeeni\businesswoman63.png")
CAP = int(os.environ.get("AVATAR_RESOLUTION", "256"))
_iw, _ih = Image.open(AV_IMG).size
W, H = min(_iw, CAP), min(_ih, CAP)
MB = r"E:\git\meadowbee-interviews\backend"
LIB = os.environ.get("LIB_DIR", os.path.join(MB, "avatar_idle_angles", NAME, "library"))

if __name__ == "__main__":
    clips = sorted(glob.glob(os.path.join(LIB, "*.mp4")))
    print(f"box-cache START: {len(clips)} clips in {NAME} ({W}x{H}) [SFD detector box]", flush=True)
    done = 0
    for ci, c in enumerate(clips):
        bf = c[:-4] + ".boxes.npy"
        if os.path.exists(bf):
            continue
        cap = cv2.VideoCapture(c)
        boxes, last = [], None
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if (fr.shape[1], fr.shape[0]) != (W, H):
                fr = cv2.resize(fr, (W, H))
            b = sfd_box(fr, W, H)
            if b is None:
                b = last or (0, H, 0, W)
            last = b
            boxes.append(b)
        cap.release()
        np.save(bf, np.array(boxes, dtype=np.int32))
        done += 1
        if done % 25 == 0:
            print(f"box-cache: {ci + 1}/{len(clips)} clips, {done} newly cached", flush=True)
    print(f"box-cache DONE: cached {done}/{len(clips)} clips ({W}x{H}) in {NAME}", flush=True)
