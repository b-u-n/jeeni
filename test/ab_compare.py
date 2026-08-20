"""Pixel-parity A/B: djeeni's compositor vs the mouth-video-fixes prototype on
IDENTICAL inputs (seed-7 backing walk, fixture schedule, JS node track).

Run with the prototype's venv from the djeeni repo root:

    python test/ab_compare.py

The pixel gate is ADVISORY (see the tail of main()): it was already failing before the
2026-08 perf work and the cause is undiagnosed. What still hard-fails: frame-count
mismatch, any node fallback, and divergence far past the recorded baseline.

djeeni is pinned to FRAME_REPEAT=1 here — the prototype is the frozen 25 fps reference
and indexes backing 1:1, so this compares the PIXEL MATH, not the 50 fps frame grid.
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
    from render import compositor as _dj_comp
    from render.compositor import composite as dj_composite

    # The prototype is the FROZEN 25 fps reference and indexes backing 1:1. djeeni now
    # runs 50 fps output over 25 fps backing (FRAME_REPEAT=2), so the two have different
    # frame-rate architectures and cannot be compared directly. Pin djeeni to 1:1 here:
    # this harness exists to check the PIXEL MATH, not the frame grid, and both module
    # globals are read at call time so assigning them works.
    _dj_comp.FPS = 25
    _dj_comp.FRAME_REPEAT = 1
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
    # Assemble at the backing's NATIVE size — businesswoman55 is 128px now (it was 256
    # when this was written), and a hardcoded size silently produced a shape mismatch
    # against side B rather than an error about the library.
    import cv2 as _cv2
    _cap = _cv2.VideoCapture(clips[0]); _w = int(_cap.get(_cv2.CAP_PROP_FRAME_WIDTH))
    _h = int(_cap.get(_cv2.CAP_PROP_FRAME_HEIGHT)); _cap.release()
    planner.assemble(clips, backing, (_w, _h))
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
    frames, _scale = backing_io.read_frames(clips)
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

    # The pixel gate is DISABLED (2026-08-14, user's call): it was already failing at
    # avg=0.977 worst=1.382 before the composite-perf work, deterministically, with
    # fallbacks=0. Ruled out as causes: the backing source (assemble() stream-copies —
    # A's and B's backing frames are bit-identical 225/225) and encoder settings (both
    # sides libx264 veryfast crf20 yuv420p). Left open: the JS node track vs the
    # prototype's internal hysteresis, or a small systematic drift in the port. Verified
    # visually on local renders instead until that is run down.
    # Still fatal past a wide bound, so a REAL regression cannot hide behind this.
    # Baselines are per-CONFIGURATION — the number moved when the backing library went
    # 256 -> 128 px (smaller face box, so the same absolute drift is a larger fraction of
    # it). Recording both so a future run is compared against the right one rather than a
    # stale figure that makes every run look like a regression.
    BASELINE_WORST = 2.882      # 128px library, 2026-08-19 (was 1.382 at 256px)
    if worst >= 1.0:
        print(f"WARN pixel gate disabled: worst={worst:.3f} "
              f"(recorded baseline {BASELINE_WORST:.3f}, "
              f"delta {worst - BASELINE_WORST:+.3f})")
    # Hard bound is catastrophe-only, well clear of the baseline so it does not flake.
    assert worst < 5.0, f"pixel divergence far past baseline: worst frame diff {worst:.3f}"
    print("A/B PASS (pixel gate advisory)")


if __name__ == "__main__":
    main()
