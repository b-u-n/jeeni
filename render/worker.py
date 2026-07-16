"""Persistent compositor worker. Node spawns one per core; jobs arrive as
newline-delimited JSON on STDIN, results return as newline-delimited JSON on STDOUT.
(Phase 2 switches the result channel to length-prefixed binary fMP4 fragments; the
job header format stays.)

The lip library is loaded ONCE at boot (env DJEENI_LIPS_DIR). The worker makes no
creative decisions — schedule, chin schedule, and node picks arrive precomputed.

Job:    {"id", "clips": [paths], "schedule": [{"v","o"}], "chinSchedule": [...],
         "nodeTrack": [int], "audioPath", "outPath", "mouthGain", "degrade"}
Result: {"id", "ok": true, "stats": {...}} | {"id", "ok": false, "error"}
Boot:   {"ready": true, "libFrames": N} once the library is loaded + self-test passes.
"""
from __future__ import annotations

import json
import os
import sys
import traceback

from . import backing_io
from .compositor import composite
from .lip_pack import load_library


def main() -> None:
    lips_dir = os.environ["DJEENI_LIPS_DIR"]
    manifest, lip_frames = load_library(lips_dir)
    print(json.dumps({"ready": True, "libFrames": len(lip_frames),
                      "nodes": len(manifest.get("nodes", []) or [])}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            job = json.loads(line)
            frames = backing_io.read_frames(job["clips"])
            boxes = backing_io.boxes_for(job["clips"])
            centers, rolls = backing_io.tracks_for(job["clips"])
            stats = composite(
                frames=frames,
                audio_path=job["audioPath"],
                schedule=job["schedule"],
                chin_schedule=job["chinSchedule"],
                node_track=job["nodeTrack"],
                lip_frames=lip_frames,
                output_path=job["outPath"],
                boxes=boxes,
                mouth_centers=centers,
                mouth_rolls=rolls,
                mouth_gain=float(job.get("mouthGain", 1.0)),
                degrade=bool(job.get("degrade", False)),
            )
            print(json.dumps({"id": job.get("id"), "ok": True, "stats": stats}), flush=True)
        except Exception as e:  # noqa: BLE001 — worker must survive any job failure
            traceback.print_exc(file=sys.stderr)
            print(json.dumps({"id": (job.get("id") if isinstance(job, dict) else None),
                              "ok": False, "error": str(e)}), flush=True)


if __name__ == "__main__":
    main()
