"""Synthetic idle generator: writes the head pose directly = lerp(startAngle -> targetAngle)
+ windowed organic DRIFT (~drift_med) + BREATHING. Endpoints are EXACT (start lands on A, end on
B) so clips chain seamlessly like the rejection library — but deterministic (no sampling/drops)
and with real, controllable head movement. Mouth closed (silence) + idle blinks. No sound drives
motion. Rebuilds the angle graph at the served d-level into a staging dir + manifest."""
import json, os, sys, subprocess
from pathlib import Path
import numpy as np
from scipy.io import loadmat, savemat
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, "/app")
from _blink import amplify, sample_schedule, blinks_from_schedule, BLINK_FPS


def _finish(sentinel=None):
    """Drop a completion sentinel, then HARD-exit by killing the whole process group — so the
    CUDA worker CHILDREN die too. (os._exit alone leaves them orphaned with our cmdline, which
    makes pgrep-based monitors loop forever.) Monitors should watch the sentinel, not the process."""
    sys.stdout.flush()
    if sentinel:
        try:
            open(sentinel, "w").write("done")
        except Exception:
            pass
    try:
        import signal
        os.killpg(os.getpgid(0), signal.SIGKILL)
    except Exception:
        os._exit(0)

AID = os.environ.get("AVATAR_ID", "dde25b87-07f8-408a-a9f6-94934815aa08")
NAME = os.environ.get("AVATAR_NAME", "businesswoman55")
N_NEIGHBORS = int(os.environ.get("N_NEIGHBORS", "4"))
SECS = float(os.environ.get("CLIP_SECS", "4"))
D = int(os.environ.get("IDLE_D", "3"))                       # served d-level (IDLE_BACKING_D)
LEVEL = (0.4, 0.05)                                          # metadata only (no audio2pose scaling)
YAW = float(os.environ.get("DRIFT_YAW", "6.0"))             # drift amplitudes (deg); env-tunable
PITCH = float(os.environ.get("DRIFT_PITCH", "3.5"))         # smaller pitch = less chin bob (no nose-up)
ROLL = float(os.environ.get("DRIFT_ROLL", "1.5"))
BREATH = float(os.environ.get("DRIFT_BREATH", "1.0"))
SMOOTH, BREATH_HZ = 40, 0.25
DEG = 180.0 / np.pi

# ── blink-QC knobs (used by the blink-QC workflow's re-render step) ───────────
FORCE_SINGLE = os.environ.get("BLINK_FORCE_SINGLE", "0") == "1"   # reject schedules != 1 blink
_mw = os.environ.get("BLINK_MAX_WEIRD")
MAX_WEIRD = float(_mw) if _mw else None                          # reject schedules weirder than this
STATS = None
_cal = os.environ.get("BLINK_CALIB")
if _cal and os.path.exists(_cal):
    STATS = {k: tuple(v) for k, v in json.load(open(_cal))["feature_stats"].items()}
RERENDER = os.environ.get("RERENDER_TAGS", "").strip()           # "file,file" -> re-render just these clips

os.chdir("/opt/SadTalker"); sys.path.insert(0, "/opt/SadTalker"); sys.argv = ["inference.py"]
import torch  # noqa
_o = torch.load; torch.load = lambda *a, **k: _o(*a, **{**k, "weights_only": False})
from src.utils.preprocess import CropAndExtract  # noqa
from src.test_audio2coeff import Audio2Coeff  # noqa
from src.facerender.animate import AnimateFromCoeff  # noqa
from src.generate_batch import get_data  # noqa
from src.generate_facerender_batch import get_facerender_data  # noqa
from src.utils.init_path import init_path  # noqa
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"
STG = Path(f"/app/avatar_idle_angles/{NAME}_drift"); OUT = STG / "library"; OUT.mkdir(parents=True, exist_ok=True)
ANG = json.load(open(os.environ.get("IDLE_ANGLES_PATH",
                                    f"/app/avatar_idle_angles/{NAME}_idle/angles.json")))
(STG / "angles.json").write_text(json.dumps(ANG))
OPT = [(a["target_deg"]["yaw"], a["target_deg"]["pitch"], a["target_deg"]["roll"]) for a in ANG["angles"]]


def neighbors(ai):
    ay, ap = OPT[ai][0], OPT[ai][1]; others = []
    for bi in range(len(OPT)):
        if bi == ai: continue
        dy, dp = OPT[bi][0] - ay, OPT[bi][1] - ap
        others.append((bi, (np.degrees(np.arctan2(dp, dy)) + 360) % 360, np.hypot(dy, dp)))
    picked, used = [], set()
    for s in range(N_NEIGHBORS):
        lo, hi = s * (360 / N_NEIGHBORS), (s + 1) * (360 / N_NEIGHBORS)
        ins = [o for o in others if lo <= o[1] < hi and o[0] not in used]
        if ins: b = min(ins, key=lambda o: o[2]); picked.append(b[0]); used.add(b[0])
    for o in sorted(others, key=lambda o: o[2]):
        if len(picked) >= N_NEIGHBORS: break
        if o[0] not in used: picked.append(o[0]); used.add(o[0])
    return picked


WORK = Path("/tmp/drift_gen"); WORK.mkdir(parents=True, exist_ok=True)
AV_IMG = f"/app/uploads/avatars/{AID}/image.jpg"; W, H = 256, 256  # render 256x256 (AVATAR_RESOLUTION)
LIMIT = int(os.environ.get("LIMIT", "0"))   # >0 = stop after this many clips (quick test)
sil = str(WORK / "sil.wav")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                "anullsrc=r=16000:cl=mono", "-t", str(SECS), sil], check=True)
paths = init_path("/opt/SadTalker/checkpoints", "/opt/SadTalker/src/config", 256, False, "full")
pre = CropAndExtract(paths, device); a2c = Audio2Coeff(paths, device); anim = AnimateFromCoeff(paths, device)
ffd = str(WORK / "first"); os.makedirs(ffd, exist_ok=True)
fcp, crop_pic, crop_info = pre.generate(AV_IMG, ffd, "full", source_image_flag=True, pic_size=256)
batch = get_data(fcp, sil, device, None, still=False); nf = int(batch["num_frames"])
src = loadmat(fcp)["coeff_3dmm"][0, 64:70].astype(float)
sdir = str(WORK / "s"); os.makedirs(sdir, exist_ok=True)
batch["ratio_gt"] = torch.zeros_like(batch["ratio_gt"])
EXP0 = loadmat(a2c.generate(batch, sdir, 0, None))["coeff_3dmm"][:, :64].copy()
t = np.arange(nf)
ease = (1 - np.cos(np.pi * t / max(nf - 1, 1))) / 2          # smooth 0->1 (ease in/out)
window = np.sin(np.pi * t / max(nf - 1, 1)) ** 2             # 0 at ends -> drift never disturbs endpoints
cyc = max(1, round(SECS * BREATH_HZ))
breath = (BREATH / DEG) * np.sin(2 * np.pi * cyc * t / max(nf - 1, 1))
for k in ("SADTALKER_HEAD_IDLE_SCALE", "SADTALKER_HEAD_PEAK_SCALE", "SADTALKER_SEED_POSE_FILE",
          "SADTALKER_DUMP_POSE_FILE"):
    os.environ.pop(k, None)


def organic(amp):
    w = gaussian_filter1d(np.cumsum(np.random.randn(nf)), SMOOTH); w = w - w.mean()
    return w / (np.abs(w).max() + 1e-6) * (amp / DEG)


def gen(ai, bi, out):
    A, B = OPT[ai], OPT[bi]
    pA = np.array([A[1], A[0], A[2]]) / DEG; pB = np.array([B[1], B[0], B[2]]) / DEG   # [pitch,yaw,roll] rad
    pose = np.tile(src, (nf, 1))
    pose[:, 0:3] = pA[None, :] + ease[:, None] * (pB - pA)[None, :]                    # lerp A->B (exact ends)
    pose[:, 0] += window * organic(PITCH) + breath
    pose[:, 1] += window * organic(YAW)
    pose[:, 2] += window * organic(ROLL)
    rr, gainvec, blinks = sample_schedule(nf, D, 6, force_single=FORCE_SINGLE,
                                          max_weird=MAX_WEIRD, stats=STATS)
    batch["ratio_gt"] = torch.FloatTensor(rr).unsqueeze(0).to(device)
    exp = loadmat(a2c.generate(batch, sdir, 0, None))["coeff_3dmm"][:, :64].copy(); amplify(exp, EXP0, gainvec)
    cp = str(WORK / "c.mat"); savemat(cp, {"coeff_3dmm": np.concatenate([exp, pose], axis=-1)})
    rd = str(WORK / "r"); os.makedirs(rd, exist_ok=True)
    data = get_facerender_data(cp, crop_pic, fcp, sil, 8, None, None, None, expression_scale=0.6,
                               still_mode=False, preprocess="full", size=256)
    res = anim.generate(data, rd, AV_IMG, crop_info, enhancer=None, background_enhancer=None,
                        preprocess="full", img_size=256)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", res, "-vf", f"scale={W}:{H},setsar=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
                    "-an", "-movflags", "+faststart", out], check=True)
    return blinks


idle, peak = LEVEL

if RERENDER:
    # blink-QC re-render: regenerate ONLY the listed clips (by filename) in place + refresh
    # their recorded blinks in clips.json (manifest layout untouched). Cheap-reject above gives
    # a clean schedule so one render fixes the flagged clip.
    tags = [t if t.endswith(".mp4") else t + ".mp4" for t in RERENDER.split(",") if t]
    data = json.load(open(OUT / "clips.json"))
    by_file = {c["file"]: c for c in data["clips"]}
    done = 0
    for fn in tags:
        c = by_file.get(fn)
        if c is None:
            print(f"skip {fn}: not in manifest", flush=True); continue
        bl = gen(c["start_id"], c["end_id"], str(OUT / fn))
        c["blinks"], c["n_blinks"] = bl, len(bl); done += 1
        print(f"re-rendered {fn}: {len(bl)} blink(s)", flush=True)
    json.dump(data, open(OUT / "clips.json", "w"), indent=1)
    print(f"RERENDERED: {done} clips -> {OUT}", flush=True)
    _finish(str(OUT / "_RERENDER_DONE"))

NB = [neighbors(ai) for ai in range(len(OPT))]
manifest = []; n = 0
for ai in range(len(OPT)):
    tag = f"a{ai}_a{ai}_d{D}_v0"; bl = gen(ai, ai, str(OUT / f"{tag}.mp4")); n += 1
    manifest.append({"start_id": ai, "end_id": ai, "start_deg": list(OPT[ai]), "end_deg": list(OPT[ai]),
                     "d": D, "idle": idle, "peak": peak, "var": 0, "achieved_deg": list(OPT[ai]),
                     "hit": True, "file": f"{tag}.mp4", "in_place": True, "blinks": bl, "n_blinks": len(bl)})
    for bi in NB[ai]:
        if LIMIT and n >= LIMIT: break
        tag = f"a{ai}_a{bi}_d{D}_v0"; bl = gen(ai, bi, str(OUT / f"{tag}.mp4")); n += 1
        manifest.append({"start_id": ai, "end_id": bi, "start_deg": list(OPT[ai]), "end_deg": list(OPT[bi]),
                         "d": D, "idle": idle, "peak": peak, "var": 0, "achieved_deg": list(OPT[bi]),
                         "hit": True, "file": f"{tag}.mp4", "in_place": False, "blinks": bl, "n_blinks": len(bl)})
    print(f"angle a{ai}: {n} clips so far", flush=True)
    if LIMIT and n >= LIMIT: break
json.dump({"angles": OPT, "levels": [[idle, peak]], "clip_secs": SECS, "nframes": int(nf),
           "fps": BLINK_FPS, "clips": manifest}, open(OUT / "clips.json", "w"), indent=1)
print(f"DONE: {n} synthetic-drift clips (exact endpoints) -> {OUT}", flush=True)
_finish(str(OUT / "_DONE"))   # sentinel + kill process group (incl. CUDA worker children)
