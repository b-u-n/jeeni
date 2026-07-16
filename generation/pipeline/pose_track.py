"""Per-frame head-pose (roll) track for a stitched backing path — the tilt input.

Real per-frame pose needs the `.pose.npy` sidecars (SADTALKER_DUMP_POSE_FILE backfill,
design doc §7.7) which don't exist yet. Until then: linear interpolation between each
clip's manifest start_deg and achieved_deg (measured end pose). The libraries' roll
range is only ~±1.5°, so lerp is a close approximation of the true track.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def poses_for(files: list[str]) -> np.ndarray:
    """Per-frame (yaw, pitch, roll) degrees across a path's clips, frame order —
    lerp of each clip's manifest start_deg → achieved_deg (measured end pose).
    Used to select the lip library's pose bin (node) per frame."""
    out: list[np.ndarray] = []
    by_dir: dict[Path, dict] = {}
    for f in files:
        d = Path(f).parent
        man = by_dir.get(d)
        if man is None:
            man = json.loads((d / "clips.json").read_text())
            man["_by_file"] = {c["file"]: c for c in man["clips"]}
            by_dir[d] = man
        c = man["_by_file"].get(Path(f).name)
        n = int(man.get("nframes", 75))
        if c is None:
            out.append(np.tile([0.0, 8.5, 0.3], (n, 1)))   # unknown clip — home pose
            continue
        p0 = np.array(c["start_deg"], dtype=np.float64)
        p1 = np.array(c.get("achieved_deg") or c["end_deg"], dtype=np.float64)
        t = np.linspace(0.0, 1.0, n)[:, None]
        out.append(p0[None, :] * (1 - t) + p1[None, :] * t)
    return np.concatenate(out).astype(np.float32)


def rolls_for(files: list[str]) -> list[float]:
    """Per-frame roll (degrees) — kept for compatibility; slice of poses_for."""
    return poses_for(files)[:, 2].tolist()
