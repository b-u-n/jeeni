"""Transition-clip library generator (Part 1 of the backing-video plan).

For each of the 12 approved angles A, pick 6 direction-spread neighbors. For each d
(intensity ladder step) and variation: seed start=A, rejection-match end=B on all axes,
render. KEEP ONLY CLEAN HITS (drop unreachable). Always render an in-place idle clip
(A->A) per (A,d) so the live picker never dead-ends. Writes a manifest the live planner
loads. All angle/reachability logic lives HERE; the live picker is dumb.

Run:  docker compose exec -T backend python /app/_gen_library.py
Phase A = small subset (set D_LEVELS / VARIATIONS small). Resumable: skips existing clips.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat

os.chdir("/opt/SadTalker"); sys.path.insert(0, "/opt/SadTalker"); sys.argv = ["inference.py"]
import torch  # noqa
_o = torch.load; torch.load = lambda *a, **k: _o(*a, **{**k, "weights_only": False})
from src.utils.preprocess import CropAndExtract  # noqa
from src.test_audio2coeff import Audio2Coeff  # noqa
from src.facerender.animate import AnimateFromCoeff  # noqa
from src.generate_batch import get_data  # noqa
from src.generate_facerender_batch import get_facerender_data  # noqa
from src.utils.init_path import init_path  # noqa

# ---- config (Phase A = small; widen for Phase B) ----
D_LEVELS = [3, 9]          # intensity ladder steps to generate (Phase B: range(12))
N_NEIGHBORS = 6            # direction-spread neighbors per angle
VARIATIONS = 1            # clips per (edge, d)  (Phase B: 2)
PER, BUDGET = 3500, 3000   # per-target / per-clip sample budget
PROBE_AT, PROBE_THRESH = 250, 6.0   # abort early if a target is clearly unreachable
TY, TP, TR = 1.5, 1.5, 2.5  # per-axis match tolerance (deg)
EXPR = "0.6"
DEG = 180.0 / np.pi

AV_IMG = "/app/uploads/avatars/97a7d094-1830-4f38-9297-5b57250f1c7e/image.jpg"
W, H = Image.open(AV_IMG).size  # render at the avatar's native resolution (no hardcoded size)
ANGLES = "/app/avatar_idle_angles/digitalface/angles.json"
OUT = Path("/app/avatar_idle_angles/digitalface/library"); OUT.mkdir(parents=True, exist_ok=True)
WORK = Path("/tmp/gen_lib"); WORK.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"


def ease(u):
    return 2 * u * u if u < 0.5 else 1 - 2 * (1 - u) ** 2


LADDER = [(round(1.2 - 0.4 * ease(i / 11.0), 3), round(0.4 + 0.4 * ease(i / 11.0), 3)) for i in range(12)]
OPT = [(a["target_deg"]["yaw"], a["target_deg"]["pitch"], a["target_deg"]["roll"])
       for a in json.load(open(ANGLES))["angles"]]


def log(m):
    print(m, flush=True); (OUT / "_progress.txt").write_text(m + "\n")


def ypr(a):
    return (float(a[1] * DEG), float(a[0] * DEG), float(a[2] * DEG))


def neighbors(ai):
    """6 direction-spread neighbors: bin the other angles into 60deg sectors (yaw/pitch
    plane around A), take the nearest in each non-empty sector."""
    ay, ap = OPT[ai][0], OPT[ai][1]
    others = []
    for bi in range(len(OPT)):
        if bi == ai:
            continue
        dy, dp = OPT[bi][0] - ay, OPT[bi][1] - ap
        ang = (np.degrees(np.arctan2(dp, dy)) + 360) % 360
        others.append((bi, ang, np.hypot(dy, dp)))
    picked, used = [], set()
    for s in range(N_NEIGHBORS):
        lo, hi = s * (360 / N_NEIGHBORS), (s + 1) * (360 / N_NEIGHBORS)
        insec = [o for o in others if lo <= o[1] < hi and o[0] not in used]
        if insec:
            b = min(insec, key=lambda o: o[2]); picked.append(b[0]); used.add(b[0])
    # backfill if some sectors were empty
    for o in sorted(others, key=lambda o: o[2]):
        if len(picked) >= N_NEIGHBORS:
            break
        if o[0] not in used:
            picked.append(o[0]); used.add(o[0])
    return picked


log("loading models…")
paths = init_path("/opt/SadTalker/checkpoints", "/opt/SadTalker/src/config", 256, False, "full")
preprocess_model = CropAndExtract(paths, device)
audio_to_coeff = Audio2Coeff(paths, device)
animate_from_coeff = AnimateFromCoeff(paths, device)
sil = str(WORK / "sil.wav")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
                "-i", "anullsrc=r=16000:cl=mono", "-t", "3", sil], check=True)
ffd = str(WORK / "first"); os.makedirs(ffd, exist_ok=True)
first_coeff_path, crop_pic_path, crop_info = preprocess_model.generate(
    AV_IMG, ffd, "full", source_image_flag=True, pic_size=256)
batch = get_data(first_coeff_path, sil, device, None, still=False)
src6 = loadmat(first_coeff_path)["coeff_3dmm"][0, 64:70].astype(float)
sdir = str(WORK / "samp"); os.makedirs(sdir, exist_ok=True)


def cheap_end(g6, idle, peak, seed3):
    d = g6 - src6[None, :]
    mag = np.linalg.norm(d, axis=1)
    lo, hi = np.percentile(mag, 20), np.percentile(mag, 90)
    t = np.clip((mag - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    sc = idle + t * (peak - idle)
    ang = (src6[None, :] + sc[:, None] * d)[:, :3]
    return (ang + (seed3 - ang[0])[None, :])[-1]


def render(coeff_path, idle, peak, seed3, out):
    seedf = str(WORK / "seed.npy"); np.save(seedf, seed3)
    dump = str(WORK / "dump.npy")
    os.environ.update({"SADTALKER_HEAD_IDLE_SCALE": str(idle), "SADTALKER_HEAD_PEAK_SCALE": str(peak),
                       "SADTALKER_SEED_POSE_FILE": seedf, "SADTALKER_DUMP_POSE_FILE": dump})
    rd = str(WORK / "r"); os.makedirs(rd, exist_ok=True)
    data = get_facerender_data(coeff_path, crop_pic_path, first_coeff_path, sil, 8, None, None, None,
                               expression_scale=float(EXPR), still_mode=False, preprocess="full", size=256)
    result = animate_from_coeff.generate(data, rd, AV_IMG, crop_info, enhancer=None,
                                         background_enhancer=None, preprocess="full", img_size=256)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", result, "-vf", f"scale={W}:{H},setsar=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "22",
                    "-an", "-movflags", "+faststart", out], check=True)
    shutil.rmtree(rd, ignore_errors=True)
    return ypr(np.load(dump)[-1])


def gen_clip(start_deg, target_deg, idle, peak, out):
    """Seed start_deg, rejection-match end=target_deg on all axes. Returns
    (hit, achieved_deg, attempts) or (False, None, n) if budget exhausted."""
    seed3 = np.array([start_deg[1], start_deg[0], start_deg[2]]) / DEG
    tgt = np.array(target_deg); a = 0; bestd = 1e9; bestp = str(WORK / "best.mat"); hitp = None
    while a < BUDGET:
        a += 1
        cp = audio_to_coeff.generate(batch, sdir, 0, None)
        end = np.array(ypr(cheap_end(loadmat(cp)["coeff_3dmm"][:, 64:70], idle, peak, seed3)))
        d = float(np.linalg.norm(end - tgt))
        if d < bestd:
            bestd = d; shutil.copy(cp, bestp)
        if abs(end[0] - tgt[0]) <= TY and abs(end[1] - tgt[1]) <= TP and abs(end[2] - tgt[2]) <= TR:
            hitp = str(WORK / "hit.mat"); shutil.copy(cp, hitp); break
        if a >= PROBE_AT and bestd > PROBE_THRESH:
            break  # clearly unreachable at this intensity — give up fast (drop the edge)
    if hitp is None:
        return False, None, a
    achieved = render(hitp, idle, peak, seed3, out)
    return True, [round(x, 1) for x in achieved], a


NB = [neighbors(ai) for ai in range(len(OPT))]
manifest = []
t0 = time.time(); kept = 0; dropped = 0
for d in D_LEVELS:
    idle, peak = LADDER[d]
    for ai in range(len(OPT)):
        # in-place idle clip (always kept -> guarantees >=1 option per (node,d))
        tag = f"a{ai}_a{ai}_d{d}_v0"; out = str(OUT / f"{tag}.mp4")
        if not Path(out).exists():
            hit, got, n = gen_clip(OPT[ai], OPT[ai], idle, peak, out)
        else:
            hit, got, n = True, None, 0
        if hit:
            manifest.append({"start_id": ai, "end_id": ai, "start_deg": list(OPT[ai]),
                             "end_deg": list(OPT[ai]), "d": d, "idle": idle, "peak": peak,
                             "var": 0, "achieved_deg": got, "hit": True, "file": f"{tag}.mp4",
                             "in_place": True}); kept += 1
        # neighbor transitions
        for bi in NB[ai]:
            for v in range(VARIATIONS):
                tag = f"a{ai}_a{bi}_d{d}_v{v}"; out = str(OUT / f"{tag}.mp4")
                if Path(out).exists():
                    manifest.append({"start_id": ai, "end_id": bi, "start_deg": list(OPT[ai]),
                                     "end_deg": list(OPT[bi]), "d": d, "idle": idle, "peak": peak,
                                     "var": v, "achieved_deg": None, "hit": True, "file": f"{tag}.mp4",
                                     "in_place": False}); kept += 1; continue
                hit, got, n = gen_clip(OPT[ai], OPT[bi], idle, peak, out)
                if hit:
                    manifest.append({"start_id": ai, "end_id": bi, "start_deg": list(OPT[ai]),
                                     "end_deg": list(OPT[bi]), "d": d, "idle": idle, "peak": peak,
                                     "var": v, "achieved_deg": got, "hit": True, "file": f"{tag}.mp4",
                                     "in_place": False}); kept += 1
                else:
                    dropped += 1
        log(f"d{d} a{ai}: kept {kept} dropped {dropped} · {time.time()-t0:.0f}s")
    json.dump({"angles": OPT, "ladder": LADDER, "clips": manifest},
              open(OUT / "clips.json", "w"), indent=1)

log(f"ALL DONE in {time.time()-t0:.0f}s · {kept} clips kept, {dropped} edges dropped · "
    f"manifest {OUT/'clips.json'}")
