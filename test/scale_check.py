"""Verifies the renderScale tier. The goldens cannot apply here — half-res changes
pixels by construction — so this compares the 0.5 render against an INTER_AREA
downscale of the 1.0 render and gates on structural sanity, not bit-equality.

What it is really guarding: a mis-scaled sidecar (mouth lands in the wrong place) or
the weld flipping full-field, both of which produce diffs far above encoder noise.
It also logs the per-frame distance-transform dmax, because at 0.5 the mask ring
halves and any mask whose full-res dmax sits in (2, 4] crosses compositor.py's
`dmax > 2.0` gate into the `core = 0` branch — a full-field weld, i.e. the documented
"lip teeth" bug class.

    python test/scale_check.py [--scale 0.5] [--thresh 10.0]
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
        out.append(f)
    cap.release()
    return out


def main() -> None:
    import cv2
    from prototype import mb
    from prototype import viseme_schedule as vs
    from prototype.phoneme_timeline import Phone
    from prototype.pose_track import poses_for
    from render import backing_io
    from render.compositor import composite as dj_composite
    from render.lip_pack import load_library

    argv = sys.argv[1:]
    scale = 0.5
    thresh = 10.0
    for i, a in enumerate(argv):
        if a == "--scale":
            scale = float(argv[i + 1])
        if a == "--thresh":
            thresh = float(argv[i + 1])

    fixtures = DJEENI / "test" / "fixtures"
    doc = json.loads((fixtures / "sample.phones.json").read_text(encoding="utf-8"))
    wav = str(fixtures / "sample.wav")
    dur = float(doc["durationS"])
    n_frames = max(1, math.ceil(dur * vs.FPS))
    phones = [Phone(p["ph"], p["start"], p["end"]) for p in doc["phonemes"]]
    sched = vs.sample_frames(vs.phones_to_segments(phones), n_frames)
    chin = vs.sample_frames(vs.phones_to_segments(phones, min_seg_s=vs.CHIN_SEG_S), n_frames)

    random.seed(SEED)
    planner = mb.get_backing_planner("businesswoman55")
    clips, _end = planner.build_path(None, 5, dur)

    lips_dir = Path.home() / ".mouth-video-fixes" / "avatar_lips" / "businesswoman55"
    _m, lips = load_library(str(lips_dir))
    boxes0 = backing_io.boxes_for(clips)
    centers0, rolls = backing_io.tracks_for(clips)

    poses = poses_for(clips)
    nodes = json.loads((lips_dir / "lips.pack.idx.json").read_text())["nodes"]
    tmp = Path(tempfile.mkdtemp(prefix="scale_check_"))
    req = tmp / "n.json"
    req.write_text(json.dumps({"nodes": nodes, "poses": poses.tolist(),
                               "nFrames": n_frames, "nBacking": len(boxes0)}))
    track = json.loads(subprocess.run(
        ["node", str(DJEENI / "test" / "golden" / "dump_node_track.mjs"), str(req)],
        capture_output=True, text=True, check=True, cwd=str(DJEENI)).stdout)

    sch = [{"v": f.viseme, "o": f.openness} for f in sched]
    chn = [{"v": f.viseme, "o": f.openness} for f in chin]

    def render(s, tag):
        frames, actual = backing_io.read_frames(clips, s)
        bx, ct = backing_io.scale_sidecars(boxes0, centers0, actual)
        out = str(tmp / f"{tag}.mp4")
        st = dj_composite(frames=frames, audio_path=wav, schedule=sch, chin_schedule=chn,
                          node_track=track, lip_frames=lips, output_path=out,
                          boxes=bx, mouth_centers=ct, mouth_rolls=rolls)
        return out, st, actual, frames[0].shape[:2]

    full_mp4, st_full, _, shape_full = render(1.0, "full")
    half_mp4, st_half, actual, shape_half = render(scale, "half")

    a, b = decode(full_mp4), decode(half_mp4)
    print(f"full {shape_full} {st_full['composite_s']*1000:.0f} ms  "
          f"half {shape_half} {st_half['composite_s']*1000:.0f} ms  "
          f"= {st_full['composite_s']/max(st_half['composite_s'],1e-9):.2f}x  "
          f"(actual scale {actual:.4f})")

    ok = True
    if len(a) != len(b):
        print(f"FAIL frame count {len(a)} vs {len(b)}")
        ok = False
    for name, st in (("full", st_full), ("half", st_half)):
        if st["node_fallbacks"] != 0:
            print(f"FAIL {name} node_fallbacks={st['node_fallbacks']}")
            ok = False

    n = min(len(a), len(b))
    h, w = b[0].shape[:2]
    diffs = []
    for i in range(n):
        ref = cv2.resize(a[i], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
        diffs.append(float(np.abs(ref - b[i].astype(np.float32)).mean()))
    worst, avg = max(diffs), float(np.mean(diffs))
    print(f"vs downscaled full: avg={avg:.2f} worst={worst:.2f} (threshold {thresh})")
    if worst >= thresh:
        print(f"FAIL worst-frame diff {worst:.2f} >= {thresh} — "
              f"suspect mis-scaled sidecars or a full-field weld")
        ok = False

    # dmax histogram: how close the half-res masks sit to the dmax > 2.0 weld gate.
    dm = []
    for s, frames_src in ((1.0, 1.0), (scale, scale)):
        vals = []
        for (nd, vis, o), (img, mask, e) in list(lips.items())[::97]:  # sample the library
            H = max(2, int(round(mask.shape[0] * (s if s != 1.0 else 1.0))))
            W = max(2, int(round(mask.shape[1] * (s if s != 1.0 else 1.0))))
            mm = cv2.resize(mask.astype(np.float32) / 255.0, (W, H))
            mb_ = (mm > 0.5).astype(np.uint8)
            vals.append(float(cv2.distanceTransform(mb_, cv2.DIST_L2, 3).max()))
        dm.append((s, vals))
    for s, vals in dm:
        v = np.array(vals)
        print(f"  dmax @ scale {s}: min={v.min():.2f} p05={np.percentile(v,5):.2f} "
              f"median={np.median(v):.2f}  under-gate(<=2.0)={int((v <= 2.0).sum())}/{len(v)}")
    under = int((np.array(dm[1][1]) <= 2.0).sum())
    if under:
        print(f"  WARN {under} sampled masks fall under the dmax>2.0 weld gate at "
              f"scale {scale} — those frames take the full-field weld branch")

    # Side-by-side sheet for eyeball review.
    sheet = DJEENI / "test" / "_scale_check_sheet.png"
    picks = [n // 4, n // 2, (3 * n) // 4]
    rows = []
    for i in picks:
        up = cv2.resize(b[i], (a[i].shape[1], a[i].shape[0]), interpolation=cv2.INTER_NEAREST)
        rows.append(np.hstack([a[i], up]))
    cv2.imwrite(str(sheet), np.vstack(rows))
    print(f"sheet (full | half, frames {picks}) -> {sheet}")

    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
