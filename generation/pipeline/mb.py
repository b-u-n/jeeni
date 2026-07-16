"""Bridge to the meadowbee-interviews backend (READ-ONLY).

Puts ../meadowbee-interviews/backend on sys.path so the prototype imports the REAL
runtime pieces (BackingPlanner, Wav2LipEngine) instead of copies — pathing and
compositing behavior then matches prod by construction. Nothing in that repo is
ever written to.
"""
from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path

# djeeni/generation/pipeline/mb.py -> parents[3] = the git root holding both repos.
MB_ROOT = Path(__file__).resolve().parents[3] / "meadowbee-interviews"
MB_BACKEND = MB_ROOT / "backend"

if not MB_BACKEND.exists():
    raise RuntimeError(f"meadowbee-interviews backend not found at {MB_BACKEND}")

if str(MB_BACKEND) not in sys.path:
    sys.path.insert(0, str(MB_BACKEND))

# app.config requires SECRET_KEY/JWT_SECRET_KEY (>=32 chars) with no defaults — they're
# control-plane auth secrets irrelevant to the planner/engine code we import, and the
# dev .env doesn't define them. Provide throwaway values for this process only.
os.environ.setdefault("SECRET_KEY", secrets.token_hex(32))
os.environ.setdefault("JWT_SECRET_KEY", secrets.token_hex(32))


def talking_library(avatar: str = "businesswoman55") -> Path:
    """Absolute path to an avatar's talking-library dir (clips + clips.json + boxes)."""
    return MB_BACKEND / "avatar_idle_angles" / avatar / "library"


def get_backing_planner(avatar: str = "businesswoman55"):
    """The real BackingPlanner over the real talking library."""
    from app.services.backing import get_planner  # noqa: E402 (path bridged above)

    return get_planner(str(talking_library(avatar)))
