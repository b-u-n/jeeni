"""Merge every backing clip's sidecars (boxes.npy + mouth track npz) into ONE
Node/browser-parseable tracks.json next to clips.json — plan mode computes affines
in JS and can't read .npy.

    python -m render.make_tracks <backing_dir> [out_file] [mouth_cache_dir]

Output: tracks.json  { "<clip file>": {"boxes": [[y1,y2,x1,x2]...],
                                        "centers": [[x,y]...], "rolls": [...] } }
NOTE: out_file defaults to <backing_dir>/tracks.json — pass an explicit path when
the backing dir is read-only (e.g. the meadowbee-interviews master copy).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np


def make(backing_dir: str, out_file: str | None = None,
         mouth_cache: str | None = None) -> None:
    mouth_cache = mouth_cache or os.environ.get("DJEENI_MOUTH_CACHE")
    d = Path(backing_dir)
    man = json.loads((d / "clips.json").read_text())
    out = {}
    for c in man["clips"]:
        clip = d / c["file"]
        boxes = np.load(str(clip)[:-4] + ".boxes.npy")
        npz = None
        side = Path(str(clip)[:-4] + ".mouth.npy")
        if side.exists():
            npz = np.load(side)
        elif mouth_cache:
            alt = Path(mouth_cache) / (clip.stem + ".npz")
            if alt.exists():
                npz = np.load(alt)
        if npz is None:
            # Dev caches only cover clips that have been rendered through at least
            # once; production sidecars (generation/) cover everything. Plan mode
            # 422s on untracked clips rather than guessing.
            continue
        out[c["file"]] = {
            "boxes": np.asarray(boxes, dtype=np.int32).tolist(),
            "centers": np.round(np.asarray(npz["centers"], dtype=np.float64), 3).tolist(),
            "rolls": np.round(np.asarray(npz["rolls"], dtype=np.float64), 4).tolist(),
        }
    dest = Path(out_file) if out_file else d / "tracks.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out))
    print(f"tracks.json: {len(out)} clips -> {dest}")


if __name__ == "__main__":
    make(sys.argv[1],
         sys.argv[2] if len(sys.argv) > 2 else None,
         sys.argv[3] if len(sys.argv) > 3 else os.environ.get("DJEENI_MOUTH_CACHE"))
