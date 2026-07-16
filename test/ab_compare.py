"""Pixel-parity A/B: djeeni's compositor vs the mouth-video-fixes prototype on
IDENTICAL inputs (seed-7 backing walk, fixture schedule, JS node track).

Run with the prototype's venv from the djeeni repo root:

    python test/ab_compare.py

PASS = per-frame mean abs diff < 1.0 across the decoded outputs (x264 is not
bit-deterministic across builds/threads; the composited raw frames are identical,
so only encoder noise may differ).
"""
from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

DJEENI = Path(__file__).resolve().parents[1]
PROTO = DJEENI.parent / "mouth-video-fixes"
sys.path.insert(0, str(DJEENI))
sys.path.insert(0, str(PROTO))

SEED = 7


def decode(p):
    import cv2
    cap = cv2.VideoCapture(str(p))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f.astype(np.float32))
    cap.release()
    return out


def main() -> None:
    from prototype import mb
    from prototype import viseme_schedule as vs
    from prototype.composite_lips import composite_lips
    from prototype.lip_library import load_library
    from prototype.mouth_track import tracks_for
    from prototype.pose_track import poses_for
    from render.compositor import composite as dj_composite
    from render import backing_io
    from render.lip_pack import load_library as dj_load_library

    fixtures = DJEENI / "test" / "fixtures"
    phones_doc = json.loads((fixtures / "sample.phones.json").read_text(encoding="utf-8"))
    wav = str(fixtures / "sample.wav")
    dur = float(phones_doc["durationS"])
    n_frames = max(1, math.ceil(dur * vs.FPS))

    # Same schedule objects for both sides (JS equality already golden-gated).
    from prototype.phoneme_timeline import Phone
    phones = [Phone(p["ph"], p["start"], p["end"]) for p in phones_doc["phonemes"]]
    segs = vs.phones_to_segments(phones)
    sched = vs.sample_frames(segs, n_frames)
    chin = vs.sample_frames(vs.phones_to_segments(phones, min_seg_s=vs.CHIN_SEG_S), n_frames)

    # Prototype-side inputs (seed-7 walk, assembled backing, cached tracks).
    tmp = Path(tempfile.mkdtemp(prefix="djeeni_ab_"))
    random.seed(SEED)
    planner = mb.get_backing_planner("businesswoman55")
    clips, _end = planner.build_path(None, 5, dur)
    backing = str(tmp / "backing.mp4")
    planner.assemble(clips, backing, (256, 256))
    boxes = planner.boxes_for(clips)
    centers, rolls = tracks_for(clips)
    poses = poses_for(clips)
    manifest, proto_lips = load_library("businesswoman55")
    nodes = manifest.get("nodes")

    # A: the prototype compositor (computes its own node hysteresis internally).
    a_mp4 = str(tmp / "a.mp4")
    composite_lips(backing, wav, sched, proto_lips, a_mp4, boxes=boxes,
                   mouth_centers=centers, mouth_rolls=rolls,
                   poses=poses, nodes=nodes, chin_schedule=chin)

    # B: djeeni's compositor with the JS node track (validates the poseBins port too).
    req = tmp / "ntrack_in.json"
    req.write_text(json.dumps({
        "nodes": nodes, "poses": poses.tolist(),
        "nFrames": n_frames, "nBacking": len(boxes),
    }))
    track = json.loads(subprocess.run(
        ["node", str(DJEENI / "test" / "golden" / "dump_node_track.mjs"), str(req)],
        capture_output=True, text=True, check=True, cwd=str(DJEENI)).stdout)

    import os
    os.environ.setdefault("DJEENI_MOUTH_CACHE",
                          str(Path.home() / ".mouth-video-fixes" / "mouth_cache"))
    frames = backing_io.read_frames(clips)
    dj_boxes = backing_io.boxes_for(clips)
    dj_centers, dj_rolls = backing_io.tracks_for(clips)
    _m, dj_lips = dj_load_library(str(Path.home() / ".mouth-video-fixes" / "avatar_lips" / "businesswoman55"))
    b_mp4 = str(tmp / "b.mp4")
    stats = dj_composite(
        frames=frames, audio_path=wav,
        schedule=[{"v": f.viseme, "o": f.openness} for f in sched],
        chin_schedule=[{"v": f.viseme, "o": f.openness} for f in chin],
        node_track=track, lip_frames=dj_lips, output_path=b_mp4,
        boxes=dj_boxes, mouth_centers=dj_centers, mouth_rolls=dj_rolls)

    a, b = decode(a_mp4), decode(b_mp4)
    n = min(len(a), len(b))
    diffs = [float(np.abs(a[i] - b[i]).mean()) for i in range(n)]
    worst = max(diffs)
    print(f"frames A={len(a)} B={len(b)}  mean-abs-diff avg={np.mean(diffs):.3f} "
          f"worst={worst:.3f}  fallbacks={stats['node_fallbacks']}")
    assert len(a) == len(b), "frame count mismatch"
    assert stats["node_fallbacks"] == 0, "node fallbacks in djeeni render"
    assert worst < 1.0, f"pixel divergence: worst frame diff {worst:.3f}"
    print("A/B PASS")


if __name__ == "__main__":
    main()
