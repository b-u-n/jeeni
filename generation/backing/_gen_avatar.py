"""Parameterised per-avatar backing-library generator.

Given AVATAR_ID + AVATAR_NAME env, this:
  0. (re)applies the SadTalker pose patch if missing,
  1. derives the avatar's home pose + 12 optimal angles (sample the reachable cloud,
     6 directions x 2 distances) -> avatar_idle_angles/<name>/angles.json,
  2. generates the transition-clip library (6 dir-spread neighbors per angle + an
     in-place idle, across D_LEVELS) rendered at the avatar IMAGE's native size so the
     chat video matches the avatar -> avatar_idle_angles/<name>/library/clips.json.
Resumable (skips existing clips / angles.json).

Run: docker compose exec -T -e AVATAR_ID=<id> -e AVATAR_NAME=<name> backend python /app/_gen_avatar.py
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

# Apply the SadTalker pose patch BEFORE importing the module it modifies — otherwise
# the unpatched module is already loaded and the seed/dump hooks never run.
SAD_FILE = "/opt/SadTalker/src/generate_facerender_batch.py"
ANCHOR = "        generated_3dmm[:, 64:] = np.repeat(source_semantics[:, 64:], generated_3dmm.shape[0], axis=0)"
PATCH = ANCHOR + "\n" + (
    "    import os as _os, numpy as _np\n"
    "    _i = float(_os.environ.get('SADTALKER_HEAD_IDLE_SCALE', '1.0'))\n"
    "    _p = float(_os.environ.get('SADTALKER_HEAD_PEAK_SCALE', '1.0'))\n"
    "    if (_i != 1.0 or _p != 1.0) and not still_mode:\n"
    "        _srcp = _np.repeat(source_semantics[:, 64:70], generated_3dmm.shape[0], axis=0)\n"
    "        _d = generated_3dmm[:, 64:70] - _srcp\n"
    "        _mag = _np.linalg.norm(_d, axis=1)\n"
    "        if _mag.max() > 1e-6:\n"
    "            _lo, _hi = _np.percentile(_mag, 20), _np.percentile(_mag, 90)\n"
    "            _t = _np.clip((_mag - _lo) / max(_hi - _lo, 1e-6), 0.0, 1.0)\n"
    "            _sc = (_i + _t * (_p - _i))[:, None]\n"
    "            generated_3dmm[:, 64:70] = _srcp + _sc * _d\n"
    "    _seedf = _os.environ.get('SADTALKER_SEED_POSE_FILE')\n"
    "    if _seedf and _os.path.exists(_seedf) and not still_mode:\n"
    "        _seed = _np.load(_seedf).reshape(-1)[:3]\n"
    "        _off = _seed - generated_3dmm[0, 64:67]\n"
    "        generated_3dmm[:, 64:67] = generated_3dmm[:, 64:67] + _off\n"
    "    _dumpf = _os.environ.get('SADTALKER_DUMP_POSE_FILE')\n"
    "    if _dumpf:\n"
    "        _np.save(_dumpf, generated_3dmm[:, 64:67])\n"
)
_src = open(SAD_FILE).read()
if "SADTALKER_HEAD_IDLE_SCALE" not in _src:
    assert ANCHOR in _src, "SadTalker anchor not found — cannot patch"
    open(SAD_FILE, "w").write(_src.replace(ANCHOR, PATCH))
    subprocess.run(["bash", "-c", "rm -f /opt/SadTalker/src/__pycache__/generate_facerender_batch*.pyc"])
    print("applied SadTalker pose patch", flush=True)

from src.utils.preprocess import CropAndExtract  # noqa
from src.test_audio2coeff import Audio2Coeff  # noqa
from src.facerender.animate import AnimateFromCoeff  # noqa
from src.generate_batch import get_data  # noqa
from src.generate_facerender_batch import get_facerender_data  # noqa
from src.utils.init_path import init_path  # noqa

AVATAR_ID = os.environ["AVATAR_ID"]
NAME = os.environ["AVATAR_NAME"]
AV_IMG = f"/app/uploads/avatars/{AVATAR_ID}/image.jpg"
RW, RH = Image.open(AV_IMG).size
BASE = Path(f"/app/avatar_idle_angles/{NAME}"); BASE.mkdir(parents=True, exist_ok=True)
LIB = BASE / "library"; LIB.mkdir(exist_ok=True)
WORK = Path(f"/tmp/gen_{NAME}"); WORK.mkdir(parents=True, exist_ok=True)

D_LEVELS = [3, 9]; N_NEIGHBORS = 6; VARIATIONS = 1; NSAMP = 100; NDIR = 6
if os.environ.get("QUICK") == "1":   # ~5-min head-motion test: in-place idle only, one intensity
    D_LEVELS = [6]; N_NEIGHBORS = 0; VARIATIONS = 1
if os.environ.get("D_LEVELS"):       # explicit level list override, e.g. "6,11"
    D_LEVELS = [int(x) for x in os.environ["D_LEVELS"].split(",") if x.strip()]
PER, BUDGET = 3500, 3000; PROBE_AT, PROBE_THRESH = 250, 6.0
TY, TP, TR = 1.5, 1.5, 2.5; EXPR = "0.6"; DEG = 180.0 / np.pi


def ease(u):
    return 2 * u * u if u < 0.5 else 1 - 2 * (1 - u) ** 2


LADDER = [(round(1.2 - 0.4 * ease(i / 11.0), 3), round(0.4 + 0.4 * ease(i / 11.0), 3)) for i in range(12)]


def log(m):
    print(m, flush=True); (BASE / "_progress.txt").write_text(m + "\n")


log(f"loading models for {NAME} ({RW}x{RH})…")
paths = init_path("/opt/SadTalker/checkpoints", "/opt/SadTalker/src/config", 256, False, "full")
preprocess_model = CropAndExtract(paths, "cuda")
audio_to_coeff = Audio2Coeff(paths, "cuda")
animate_from_coeff = AnimateFromCoeff(paths, "cuda")
sil = str(WORK / "sil.wav")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
                "-i", "anullsrc=r=16000:cl=mono", "-t", "3", sil], check=True)
ffd = str(WORK / "first"); os.makedirs(ffd, exist_ok=True)
first_coeff_path, crop_pic_path, crop_info = preprocess_model.generate(
    AV_IMG, ffd, "full", source_image_flag=True, pic_size=256)
batch = get_data(first_coeff_path, sil, "cuda", None, still=False)
src6 = loadmat(first_coeff_path)["coeff_3dmm"][0, 64:70].astype(float)
home = src6[:3].copy()
sdir = str(WORK / "samp"); os.makedirs(sdir, exist_ok=True)


def ypr(a):
    return (float(a[1] * DEG), float(a[0] * DEG), float(a[2] * DEG))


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
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", result, "-vf", f"scale={RW}:{RH},setsar=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
                    "-an", "-movflags", "+faststart", out], check=True)
    shutil.rmtree(rd, ignore_errors=True)
    return ypr(np.load(dump)[-1])


def gen_clip(start_deg, target_deg, idle, peak, out):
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
            break
    if hitp is None:
        return False, None
    try:
        got = render(hitp, idle, peak, seed3, out)
    except Exception as e:  # occasional SadTalker save/ffmpeg failure on a pose — drop it
        print(f"  render failed ({str(e)[:80]}); dropping clip", flush=True)
        return False, None
    return True, [round(x, 1) for x in got]


# ── Phase 1: derive optimal angles ──────────────────────────────────────────
if not (BASE / "angles.json").exists():
    log("phase 1: deriving optimal angles…")
    ends = []
    for k in range(NSAMP):
        cp = audio_to_coeff.generate(batch, sdir, 0, None)
        ends.append(ypr(cheap_end(loadmat(cp)["coeff_3dmm"][:, 64:70], 0.8, 0.694, home)))
    ends = np.array(ends)
    cen = ends[:, :2].mean(0); croll = float(ends[:, 2].mean())
    radii = np.linalg.norm(ends[:, :2] - cen[None, :], axis=1)
    r_near, r_far = float(np.percentile(radii, 40)), float(np.percentile(radii, 80))
    angles = []
    for j in range(NDIR):
        th = 2 * np.pi * j / NDIR
        for r, _ in ((r_near, "near"), (r_far, "far")):
            angles.append({"target_deg": {"yaw": round(cen[0] + r * np.cos(th), 1),
                                           "pitch": round(cen[1] + r * np.sin(th), 1),
                                           "roll": round(croll, 1)}})
    hd = ypr(home)
    json.dump({"avatar": NAME, "avatar_id": AVATAR_ID,
               "home_pose_deg": {"yaw": round(hd[0], 2), "pitch": round(hd[1], 2), "roll": round(hd[2], 2)},
               "angles": angles}, open(BASE / "angles.json", "w"), indent=1)
    log(f"derived 12 angles · home y{hd[0]:+.1f}/p{hd[1]:+.1f}/r{hd[2]:+.1f} · r_near {r_near:.1f} r_far {r_far:.1f}")

OPT = [(a["target_deg"]["yaw"], a["target_deg"]["pitch"], a["target_deg"]["roll"])
       for a in json.load(open(BASE / "angles.json"))["angles"]]


def neighbors(ai):
    ay, ap = OPT[ai][0], OPT[ai][1]
    others = [(bi, (np.degrees(np.arctan2(OPT[bi][1] - ap, OPT[bi][0] - ay)) + 360) % 360,
               np.hypot(OPT[bi][0] - ay, OPT[bi][1] - ap)) for bi in range(len(OPT)) if bi != ai]
    picked, used = [], set()
    for s in range(N_NEIGHBORS):
        lo, hi = s * (360 / N_NEIGHBORS), (s + 1) * (360 / N_NEIGHBORS)
        insec = [o for o in others if lo <= o[1] < hi and o[0] not in used]
        if insec:
            b = min(insec, key=lambda o: o[2]); picked.append(b[0]); used.add(b[0])
    for o in sorted(others, key=lambda o: o[2]):
        if len(picked) >= N_NEIGHBORS:
            break
        if o[0] not in used:
            picked.append(o[0]); used.add(o[0])
    return picked


# ── Phase 2: transition library ─────────────────────────────────────────────
NB = [neighbors(ai) for ai in range(len(OPT))]
manifest = []
t0 = time.time(); kept = 0; dropped = 0
log("phase 2: building transition library…")
for d in D_LEVELS:
    idle, peak = LADDER[d]
    for ai in range(len(OPT)):
        tag = f"a{ai}_a{ai}_d{d}_v0"; out = str(LIB / f"{tag}.mp4")
        if not Path(out).exists():
            hit, got = gen_clip(OPT[ai], OPT[ai], idle, peak, out)
        else:
            hit, got = True, None
        if hit:
            manifest.append({"start_id": ai, "end_id": ai, "start_deg": list(OPT[ai]), "end_deg": list(OPT[ai]),
                             "d": d, "idle": idle, "peak": peak, "var": 0, "achieved_deg": got, "hit": True,
                             "file": f"{tag}.mp4", "in_place": True}); kept += 1
        for bi in NB[ai]:
            for v in range(VARIATIONS):
                tag = f"a{ai}_a{bi}_d{d}_v{v}"; out = str(LIB / f"{tag}.mp4")
                if Path(out).exists():
                    manifest.append({"start_id": ai, "end_id": bi, "start_deg": list(OPT[ai]), "end_deg": list(OPT[bi]),
                                     "d": d, "idle": idle, "peak": peak, "var": v, "achieved_deg": None, "hit": True,
                                     "file": f"{tag}.mp4", "in_place": False}); kept += 1; continue
                hit, got = gen_clip(OPT[ai], OPT[bi], idle, peak, out)
                if hit:
                    manifest.append({"start_id": ai, "end_id": bi, "start_deg": list(OPT[ai]), "end_deg": list(OPT[bi]),
                                     "d": d, "idle": idle, "peak": peak, "var": v, "achieved_deg": got, "hit": True,
                                     "file": f"{tag}.mp4", "in_place": False}); kept += 1
                else:
                    dropped += 1
        log(f"d{d} a{ai}: kept {kept} dropped {dropped} · {time.time()-t0:.0f}s")
    json.dump({"angles": OPT, "ladder": LADDER, "clips": manifest}, open(LIB / "clips.json", "w"), indent=1)

log(f"ALL DONE in {time.time()-t0:.0f}s · {kept} clips · manifest {LIB/'clips.json'}")
