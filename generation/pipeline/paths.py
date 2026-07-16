"""Where generated artifacts live.

E: (this repo's drive) was at 100% capacity when the stack was built, so everything
heavy — the venv, the wav2lip checkpoint, harvested lip frames, rendered outputs —
lives in a work dir on C: instead. Override with MOUTH_WORK_DIR once E: has space
(the layout underneath is identical); code stays in the repo either way.
"""
from __future__ import annotations

import os
from pathlib import Path

WORK = Path(os.environ.get("MOUTH_WORK_DIR", r"C:\Users\bun\.mouth-video-fixes"))

MODELS = WORK / "models"
OUT = WORK / "out"
LIPS_ROOT = WORK / "avatar_lips"

for _d in (MODELS, OUT, LIPS_ROOT):
    _d.mkdir(parents=True, exist_ok=True)

WAV2LIP_CKPT = MODELS / "wav2lip_gan.pth"
