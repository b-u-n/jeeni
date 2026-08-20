"""LOCAL mouth-track stage — per-clip FAN mouth tracks for backing clips.

REQUIRED downstream stage that the first bw63 chain silently skipped: without a `<stem>.npz`
mouth track, the compositor falls back to BOX-CENTRE alignment (crop centre -> box centre), but
the mouth sits ~70% down the crop, so it lands on the nose and reads as huge/smeared. Generates
tracks into a PER-AVATAR cache (mouth_track.CACHE is keyed by clip stem, so bw55/bw63 collide if
shared). Needs the `.boxes.npy` sidecars from _cache_boxes_local. Resumable.

Run: AVATAR_NAME=businesswoman63 \
     LIPS_MOUTH_CACHE="C:\\Users\\bun\\bw62_review\\mc63" \
     <venv-py> -m generation.backing._cache_tracks_local
"""
import glob
import os
import time
from pathlib import Path

import generation.pipeline.mouth_track as mt

NAME = os.environ.get("AVATAR_NAME", "businesswoman63")
MB = r"E:\git\meadowbee-interviews\backend"
LIB = os.environ.get("LIB_DIR", os.path.join(MB, "avatar_idle_angles", NAME, "library"))
CACHE = Path(os.environ.get("LIPS_MOUTH_CACHE", str(mt.WORK / f"mouth_cache_{NAME}")))

if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    mt.CACHE = CACHE                              # per-avatar; keyed by clip stem
    clips = sorted(glob.glob(os.path.join(LIB, "*.mp4")))
    print(f"track-cache START: {len(clips)} clips in {NAME} -> {CACHE}", flush=True)
    t0, done = time.time(), 0
    for ci, c in enumerate(clips):
        if (CACHE / (Path(c).stem + ".npz")).exists():
            continue
        if not os.path.exists(c[:-4] + ".boxes.npy"):
            print(f"  MISSING boxes (run _cache_boxes_local first): {os.path.basename(c)}", flush=True)
            continue
        mt.track_for_clip(c)
        done += 1
        if done % 20 == 0:
            print(f"track-cache: {ci + 1}/{len(clips)} clips, {done} new ({time.time() - t0:.0f}s)", flush=True)
    n = len(list(CACHE.glob("*.npz")))
    print(f"track-cache DONE: {done} new, {n} total npz in {CACHE} ({time.time() - t0:.0f}s)", flush=True)
