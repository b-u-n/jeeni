"""Persistent compositor worker. Node spawns one per core; jobs arrive as
newline-delimited JSON on STDIN; ALL output is framed binary on STDOUT:

    frame = 4-byte big-endian length | 1-byte type | body
    type 'J' = UTF-8 JSON control message; type 'F' = fMP4 fragment bytes

Control messages: {"ready": true, ...} at boot; per job either
{"id", "ok": true, "stats": {...}} (after any 'F' frames) or {"id", "ok": false,
"error"}. Blocking on stdout writes is the backpressure path: Node stops reading →
the OS pipe fills → the relay thread blocks → ffmpeg stalls → the compositor stalls.

Job: {"id", "clips": [paths], "schedule": [{"v","o"}], "chinSchedule": [...],
      "nodeTrack": [int], "audioPath", "outPath" | null (null = stream fragments),
      "mouthGain", "degrade"}
"""
from __future__ import annotations

import json
import os
import struct
import sys
import threading
import traceback

from . import backing_io
from .compositor import composite
from .lip_pack import load_library

_out = sys.stdout.buffer
_out_lock = threading.Lock()


def emit(kind: bytes, body: bytes) -> None:
    with _out_lock:
        _out.write(struct.pack(">I", len(body) + 1))
        _out.write(kind)
        _out.write(body)
        _out.flush()


def emit_json(obj: dict) -> None:
    emit(b"J", json.dumps(obj).encode("utf-8"))


def main() -> None:
    lips_dir = os.environ["DJEENI_LIPS_DIR"]
    manifest, lip_frames = load_library(lips_dir)
    emit_json({"ready": True, "libFrames": len(lip_frames),
               "nodes": len(manifest.get("nodes", []) or [])})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        job = None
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
                output_path=job.get("outPath"),
                boxes=boxes,
                mouth_centers=centers,
                mouth_rolls=rolls,
                mouth_gain=float(job.get("mouthGain", 1.0)),
                degrade=bool(job.get("degrade", False)),
                on_chunk=(lambda b: emit(b"F", b)) if job.get("outPath") is None else None,
            )
            emit_json({"id": job.get("id"), "ok": True, "stats": stats})
        except Exception as e:  # noqa: BLE001 — worker must survive any job failure
            traceback.print_exc(file=sys.stderr)
            emit_json({"id": (job.get("id") if isinstance(job, dict) else None),
                       "ok": False, "error": str(e)})


if __name__ == "__main__":
    main()
