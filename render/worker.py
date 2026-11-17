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

import cv2

from . import backing_io
from .compositor import FRAME_REPEAT, composite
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
    # OpenCV thread count. MEASURED on this box (Ryzen AI 9 HX 370, 24 logical): the
    # default 24 threads composites the fixture in 233 ms, setNumThreads(1) takes
    # 386 ms — 1.66x SLOWER. The k=31 weld blurs are big enough to parallelize well,
    # so do NOT pin this to 1; the received wisdom about parallel_for_ overhead on
    # small ROIs does not hold here.
    # Left open: N concurrent workers x a full pool each may oversubscribe, which is a
    # throughput question this single-render number cannot answer. Knob, not a default,
    # so test/load_test.js can settle it without a code change.
    _cv_threads = os.environ.get("DJEENI_CV_THREADS")
    if _cv_threads:
        cv2.setNumThreads(int(_cv_threads))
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
            scale = float(job.get("renderScale", 1.0))
            frames, actual = backing_io.read_frames(job["clips"], scale)
            boxes = backing_io.boxes_for(job["clips"])
            centers, rolls = backing_io.tracks_for(job["clips"])
            # Sidecars are in FULL-RES coordinates; bring them onto the same uniform
            # factor the frames actually landed on (not the requested one).
            boxes, centers = backing_io.scale_sidecars(boxes, centers, actual)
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
                frame_repeat=int(job.get("frameRepeat", FRAME_REPEAT)),
                qp=(int(job["qp"]) if job.get("qp") is not None else None),
                on_chunk=(lambda b: emit(b"F", b)) if job.get("outPath") is None else None,
            )
            emit_json({"id": job.get("id"), "ok": True, "stats": stats})
        except Exception as e:  # noqa: BLE001 — worker must survive any job failure
            traceback.print_exc(file=sys.stderr)
            emit_json({"id": (job.get("id") if isinstance(job, dict) else None),
                       "ok": False, "error": str(e)})


if __name__ == "__main__":
    main()
