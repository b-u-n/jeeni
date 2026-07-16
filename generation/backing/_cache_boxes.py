"""Precompute per-frame face boxes for an avatar's library clips (they're fixed
assets, so detecting them live is pure waste). Boxes MUST be computed at the same
resolution the composite runs at (avatar_wh = the image size CAPPED at
AVATAR_RESOLUTION) so they line up with the assembled backing video — otherwise the
mouth is pasted off-frame. Saves a sidecar <clip>.boxes.npy next to each clip. Resumable.

Run: docker compose exec -T -e AVATAR_ID=<id> -e AVATAR_NAME=<name> backend python /app/_cache_boxes.py
"""
import glob
import os

import cv2
import numpy as np
import torch
from PIL import Image

from app.config import settings
from app.services.wav2lip.engine import Wav2LipEngine

NAME = os.environ["AVATAR_NAME"]
AID = os.environ["AVATAR_ID"]
_iw, _ih = Image.open(f"/app/uploads/avatars/{AID}/image.jpg").size
_cap = settings.AVATAR_RESOLUTION                 # composite caps here (see websocket avatar_wh)
W, H = min(_iw, _cap), min(_ih, _cap)
LIB = os.environ.get("LIB_DIR", f"/app/avatar_idle_angles/{NAME}/library")

eng = Wav2LipEngine("/opt/wav2lip/wav2lip_gan.pth", "cuda" if torch.cuda.is_available() else "cpu")
eng.load()

clips = sorted(glob.glob(f"{LIB}/*.mp4"))


def _beat(msg):
    """Heartbeat: stdout + a _progress.txt the operator (or a notifier) can tail, so a
    long box-cache isn't a silent black box. See DEVOPS.md §7."""
    print(msg, flush=True)
    try:
        open(os.path.join(LIB, "_progress.txt"), "w").write(msg + "\n")
    except Exception:
        pass


_beat(f"box-cache START: {len(clips)} clips in {NAME} ({W}x{H})")
HEARTBEAT_EVERY = int(os.environ.get("HEARTBEAT_EVERY", "25"))
done = 0
for ci, c in enumerate(clips):
    bf = c[:-4] + ".boxes.npy"
    if os.path.exists(bf):
        continue
    if done and done % HEARTBEAT_EVERY == 0:
        _beat(f"box-cache: {ci}/{len(clips)} clips, {done} newly cached")
    cap = cv2.VideoCapture(c)
    boxes, last = [], None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if (fr.shape[1], fr.shape[0]) != (W, H):
            fr = cv2.resize(fr, (W, H))
        try:
            b = eng._detect_face(fr); last = b
        except Exception:
            b = last or (0, H, 0, W)
        boxes.append(b)
    cap.release()
    np.save(bf, np.array(boxes, dtype=np.int32))
    done += 1
_beat(f"box-cache DONE: cached {done}/{len(clips)} clips ({W}x{H}) in {NAME}")
