"""Pipeline step: extract one REST frame of the avatar and save it as `avatar_still.jpg`.

The frontend shows a static backstop image on connect (and under the idle/speech video). Using
the raw uploaded image there causes a visible jump when the rendered (cropped, 256) video
crossfades in. This grabs frame 0 of the idle HOME clip — the exact home pose, eyes open, mouth
closed (the drift window is zero at the clip ends, blinks sit off the seams) — so the still
matches the rendered look exactly. The backend serves it in place of the original image
(see websocket._avatar_still_url).

  AVATAR_NAME=businesswoman55 AVATAR_ID=<id> docker compose exec backend python _gen_avatar_still.py
"""
import os
import subprocess
import sys

AVATAR_NAME = os.environ.get("AVATAR_NAME", "businesswoman55")
AVATAR_ID = os.environ.get("AVATAR_ID", "dde25b87-07f8-408a-a9f6-94934815aa08")
HOME_CLIP = os.environ.get(
    "HOME_CLIP", f"/app/avatar_idle_angles/{AVATAR_NAME}_idle/library/a0_a0_d3_v0.mp4")
OUT = os.environ.get("STILL_OUT", f"/app/uploads/avatars/{AVATAR_ID}/avatar_still.jpg")

if not os.path.exists(HOME_CLIP):
    sys.exit(f"home clip not found: {HOME_CLIP}")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
# Frame 0 = exact home pose (drift window=0 at the seam), eyes open, mouth closed = "at rest".
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", HOME_CLIP,
                "-vf", r"select=eq(n\,0)", "-frames:v", "1", "-q:v", "2", OUT], check=True)
print(f"AVATAR STILL: {OUT}")
