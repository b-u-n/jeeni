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
from scipy.io import loadmat, savemat
from scipy.signal import savgol_filter

sys.path.insert(0, "/app")  # resolve the shared blink module even after os.chdir below
from _blink import (  # noqa: E402 — shared blink feel + recorded metadata (idle + talking)
    amplify, sample_schedule, blinks_from_schedule, BLINK_FPS)


def _finish(sentinel=None):
    """Sentinel + hard-exit killing the process group (reaps CUDA worker children). Monitors
    watch the sentinel, not the process (a CUDA-stuck child can outlive os._exit and keep
    matching pgrep, which hangs pgrep-based monitors."""
    import os as _os, sys as _sys
    _sys.stdout.flush()
    if sentinel:
        try: open(sentinel, "w").write("done")
        except Exception: pass
    try:
        import signal
        _os.killpg(_os.getpgid(0), signal.SIGKILL)
    except Exception:
        _os._exit(0)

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
D_LEVELS = [int(x) for x in os.environ.get("D_LEVELS", ",".join(map(str, range(12)))).split(",")]  # env override for quick tests
N_NEIGHBORS = 6            # direction-spread neighbors per angle
VARIATIONS = 1            # clips per (edge, d)  (Phase B: 2)
PER, BUDGET = 3500, 300   # capped low — an edge that can't land within the budget never will
PROBE_AT, PROBE_THRESH = 250, 6.0   # abort early if a target is clearly unreachable
TY, TP, TR = 1.5, 1.5, 2.5  # per-axis match tolerance (deg)
TOL_SLACK = 0.35   # budget exhausted with no exact hit → accept the best within tol+this (best-effort)
# Empirical reachable radius (yaw/pitch deg): from this library's own manifest, nothing landed
# beyond ~5.3° at these talking peaks (max kept 5.3, p90 4.0). Skip transitions farther than this —
# they'd only burn ~PROBE_AT pose samples and drop. 5.5 = observed ceiling + margin. Env: REACH_DEG.
REACH_DEG = float(os.environ.get("REACH_DEG", "5.5"))
EXPR = "0.6"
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
LAST_BLINKS = []                                                 # blink schedule of the most recent gen_clip

AV_IMG = "/app/uploads/avatars/dde25b87-07f8-408a-a9f6-94934815aa08/image.jpg"
W, H = 256, 256  # render 256x256 (AVATAR_RESOLUTION)
ANGLES = os.environ.get("ANGLES_PATH", "/app/avatar_idle_angles/businesswoman55/angles.json")
# OUT defaults to the live library, but can target a staging dir (TALK_OUT) so a full
# re-render keeps live speech up; QC + swap to live when it's done.
OUT = Path(os.environ.get("TALK_OUT", "/app/avatar_idle_angles/businesswoman55/library"))
OUT.mkdir(parents=True, exist_ok=True)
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

# Blinks (shared `_blink` model). A full ratio=1 closure only nudges the eye coeffs ~0.5
# (faint), so render() amplifies the PURE blink delta `EXP0 + gain·(c − EXP0)`, where EXP0 =
# the expression coeffs at ratio_gt=0 (audio2exp is deterministic in (mel, ratio), so c−EXP0 is
# eye-closure alone). Per-clip schedule (random timing) + d-level quadratic intensity is set in
# gen_clip; GAINVEC carries the per-frame gain. N_DLEVELS = the ladder length (12).
GAINVEC = None
N_DLEVELS = len(LADDER)
_saved = batch["ratio_gt"]
batch["ratio_gt"] = torch.zeros_like(_saved)
EXP0 = loadmat(audio_to_coeff.generate(batch, sdir, 0, None))["coeff_3dmm"][:, :64].copy()
batch["ratio_gt"] = _saved


def cheap_end(g6, idle, peak, seed3):
    d = g6 - src6[None, :]
    mag = np.linalg.norm(d, axis=1)
    lo, hi = np.percentile(mag, 20), np.percentile(mag, 90)
    t = np.clip((mag - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    sc = idle + t * (peak - idle)
    ang = (src6[None, :] + sc[:, None] * d)[:, :3]
    return (ang + (seed3 - ang[0])[None, :])[-1]


def render(coeff_path, idle, peak, seed3, out):
    if GAINVEC is not None:                      # deepen this clip's blinks (shared _blink.amplify)
        m = loadmat(coeff_path); c = m["coeff_3dmm"]
        amplify(c, EXP0, GAINVEC)
        coeff_path = str(WORK / "amp.mat"); savemat(coeff_path, {"coeff_3dmm": c})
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


def _sample_pose():
    """One stochastic head-pose sample (the rejection-loop variable), savgol-smoothed exactly as
    Audio2Coeff.generate does. Returns (T, 6) numpy — the head-pose coeffs (the 64:70 columns)."""
    with torch.no_grad():
        pp = audio_to_coeff.audio2pose_model.test(batch)["pose_pred"]   # (1, T, 6)
    pl = pp.shape[1]
    win = 13 if pl >= 13 else int((pl - 1) / 2) * 2 + 1
    return savgol_filter(np.array(pp.cpu()), win, 2, axis=1)[0]          # (T, 6)


def _mirror_pose(pose):
    """Left-right mirror of a head-motion sample: reflect yaw/roll/tx about the SOURCE pose, so a
    left-drifting audio2pose sample becomes an equally valid right-drifting one. audio2pose is
    lopsided for this avatar (the source faces slightly aside), which starves one yaw direction
    and biases the reachable graph; trying each sample AND its mirror makes both directions equally
    reachable -> a left/right-balanced graph. The face is rendered AT the mirrored angle (not
    image-flipped), so it stays correct."""
    m = pose.copy()
    for c in (1, 2, 3):                # yaw, roll, tx (the lateral components)
        m[:, c] = 2.0 * src6[c] - pose[:, c]
    return m


def gen_clip(start_deg, target_deg, idle, peak, out, d, force=False):
    """Seed start_deg, rejection-match end=target_deg on all axes. Returns
    (hit, achieved_deg, attempts) or (False, None, n) if budget exhausted.
    force=True (QC re-render): never bail — render the BEST pose found in the budget so a
    flagged clip always gets a clean single blink instead of keeping the old weird one
    (a slightly-off end pose beats a double-blink). Same 300-attempt cycle, no early abort."""
    global GAINVEC, LAST_BLINKS
    seed3 = np.array([start_deg[1], start_deg[0], start_deg[2]]) / DEG
    # Fresh per-clip blink schedule (intensity by ladder d-level); applied once in render().
    # sample_schedule lets the QC re-render force a clean single blink + reject weird ones.
    rr, GAINVEC, LAST_BLINKS = sample_schedule(int(batch["num_frames"]), d, N_DLEVELS,
                                               force_single=FORCE_SINGLE, max_weird=MAX_WEIRD, stats=STATS)
    batch["ratio_gt"] = torch.FloatTensor(rr).unsqueeze(0).to(device)
    batch["class"] = torch.LongTensor([0]).to(device)
    # Expression coeffs are DETERMINISTIC given (audio, ratio_gt) — compute ONCE, not per attempt.
    # The rejection loop only evaluates head POSE, so it samples pose alone (~2.3x cheaper/attempt
    # than re-running the full generate(), which re-ran exp + a disk round-trip every time).
    with torch.no_grad():
        exp_pred = audio_to_coeff.audio2exp_model.test(batch)["exp_coeff_pred"][0].cpu().numpy()  # (T,64)
    tgt = np.array(target_deg); a = 0; bestd = 1e9; hit_pose = None; best_pose = None
    relax_pose = None; relax_d = 1e9   # closest sample within the relaxed (tol+slack) box
    while a < BUDGET:
        a += 1
        base = _sample_pose()                                          # (T, 6) head pose only
        for pose in (base, _mirror_pose(base)):                        # try the sample AND its L/R mirror
            end = np.array(ypr(cheap_end(pose, idle, peak, seed3)))
            ey, ep, er = abs(end[0] - tgt[0]), abs(end[1] - tgt[1]), abs(end[2] - tgt[2])
            dist = float(np.linalg.norm(end - tgt))
            if dist < bestd:
                bestd = dist; best_pose = pose                        # best pose overall (QC fallback)
            if ey <= TY and ep <= TP and er <= TR:
                hit_pose = pose; break
            if ey <= TY + TOL_SLACK and ep <= TP + TOL_SLACK and er <= TR + TOL_SLACK and dist < relax_d:
                relax_d = dist; relax_pose = pose                     # best-effort fallback candidate
        if hit_pose is not None:
            break
        if not force and a >= PROBE_AT and bestd > PROBE_THRESH:
            break  # clearly unreachable at this intensity — give up fast (drop the edge)
    # exact hit, else best within slack, else (QC re-render only) the best pose found — never bail.
    chosen = hit_pose if hit_pose is not None else relax_pose
    if chosen is None and force:
        chosen = best_pose
    if chosen is None:
        return False, None, a
    # Stitch the deterministic expression with the chosen pose → the full 70-dim coeff for the render.
    hitp = str(WORK / "hit.mat")
    savemat(hitp, {"coeff_3dmm": np.concatenate([exp_pred, chosen], axis=-1)})
    achieved = render(hitp, idle, peak, seed3, out)
    return True, [round(x, 1) for x in achieved], a


# TALK_EXAMPLES=16 → render N *real* talking clips (the actual gen_clip path: rejection-sampled
# head motion + the real randomized blink_schedule with d-level intensity, NOT fixed-frame tiles)
# spread across the 12-step ladder, into a labelled montage at uploads/talk_examples.mp4. In-place
# A→A clips (always reachable). Live library untouched. Mirrors _gen_idle_library.py's IDLE_EXAMPLES.
if os.environ.get("TALK_EXAMPLES"):
    nex = int(os.environ["TALK_EXAMPLES"])
    exdir = Path("/tmp/talk_examples"); exdir.mkdir(parents=True, exist_ok=True)
    exouts = []; exlabels = []; attempts = 0
    while len(exouts) < nex and attempts < nex * 4:
        d = round(len(exouts) * (N_DLEVELS - 1) / max(nex - 1, 1))   # spread d0..d11 across the grid
        ai = attempts % len(OPT)
        attempts += 1
        idle, peak = LADDER[d]
        o = str(exdir / f"ex_{len(exouts):02d}.mp4")
        hit, got, n = gen_clip(OPT[ai], OPT[ai], idle, peak, o, d)
        if not hit:
            log(f"talk example d{d} a{ai}: no pose hit in {n}, retrying"); continue
        realized = float(GAINVEC.max()) if GAINVEC is not None else 0.0
        exouts.append(o); exlabels.append(f"d{d} {realized:.2f}")
        log(f"talk example {len(exouts)}/{nex}: d{d} a{ai} hit={got} blink~{realized:.2f} ({n} tries)")
    nc = len(exouts); cols = int(os.environ.get("GRID_COLS", "4")); TILE = 256
    FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    montage = "/app/uploads/talk_examples.mp4"
    inputs = sum([["-i", o] for o in exouts], [])
    sc = "".join(
        f"[{i}:v]scale={TILE}:{TILE},setsar=1,"
        f"drawtext=fontfile={FONT}:text='{exlabels[i]}':x=(w-tw)/2:y=h-30:"
        f"fontsize=24:fontcolor=yellow:box=1:boxcolor=black@0.6:boxborderw=5[v{i}];"
        for i in range(nc))
    lay = "|".join(f"{(i % cols) * TILE}_{(i // cols) * TILE}" for i in range(nc))
    fc = sc + "".join(f"[v{i}]" for i in range(nc)) + f"xstack=inputs={nc}:layout={lay}:fill=black[out]"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", fc,
                    "-map", "[out]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                    "-an", "-movflags", "+faststart", montage], check=True)
    log(f"TALK EXAMPLES done → {montage}  ({nc} real talking clips, tile = d-level + blink intensity)")
    _finish()

if RERENDER:
    # blink-QC re-render: regenerate ONLY the listed clips (by filename), re-roll a clean
    # single-blink schedule (cheap-reject above), refresh their recorded blinks in clips.json.
    tags = [t if t.endswith(".mp4") else t + ".mp4" for t in RERENDER.split(",") if t]
    data = json.load(open(OUT / "clips.json"))
    by_file = {c["file"]: c for c in data["clips"]}
    done = 0
    for fn in tags:
        c = by_file.get(fn)
        if c is None:
            log(f"skip {fn}: not in manifest"); continue
        dd = c["d"]; idle, peak = LADDER[dd]
        # force=True: never keep the old (weird) clip — render the best pose found so the
        # flagged clip always gets a clean single blink. If it STILL fails the re-audit's
        # weird check it's a genuine outlier; the QC driver reports it after max passes.
        hit, got, n = gen_clip(OPT[c["start_id"]], OPT[c["end_id"]], idle, peak, str(OUT / fn), dd, force=True)
        if not hit:
            log(f"re-render {fn}: no pose sampled in {n} — kept old clip"); continue
        c["achieved_deg"] = got
        c["blinks"], c["n_blinks"] = list(LAST_BLINKS), len(LAST_BLINKS)
        done += 1; log(f"re-rendered {fn}: {len(LAST_BLINKS)} blink(s)")
    json.dump(data, open(OUT / "clips.json", "w"), indent=1)
    log(f"RERENDERED {done} clips -> {OUT}")
    _finish(str(OUT / "_RERENDER_DONE"))

NB = [neighbors(ai) for ai in range(len(OPT))]
manifest = []
t0 = time.time(); kept = 0; dropped = 0; pruned = 0
for d in D_LEVELS:
    idle, peak = LADDER[d]
    for ai in range(len(OPT)):
        # in-place idle clip (always kept -> guarantees >=1 option per (node,d))
        tag = f"a{ai}_a{ai}_d{d}_v0"; out = str(OUT / f"{tag}.mp4")
        if not Path(out).exists():
            hit, got, n = gen_clip(OPT[ai], OPT[ai], idle, peak, out, d); bl = list(LAST_BLINKS)
        else:
            hit, got, n = True, None, 0; bl = None    # existing clip: blink metadata unknown
        if hit:
            e = {"start_id": ai, "end_id": ai, "start_deg": list(OPT[ai]),
                 "end_deg": list(OPT[ai]), "d": d, "idle": idle, "peak": peak,
                 "var": 0, "achieved_deg": got, "hit": True, "file": f"{tag}.mp4", "in_place": True}
            if bl is not None:
                e["blinks"] = bl; e["n_blinks"] = len(bl)
            manifest.append(e); kept += 1
        # neighbor transitions
        for bi in NB[ai]:
            for v in range(VARIATIONS):
                tag = f"a{ai}_a{bi}_d{d}_v{v}"; out = str(OUT / f"{tag}.mp4")
                if Path(out).exists():
                    manifest.append({"start_id": ai, "end_id": bi, "start_deg": list(OPT[ai]),
                                     "end_deg": list(OPT[bi]), "d": d, "idle": idle, "peak": peak,
                                     "var": v, "achieved_deg": None, "hit": True, "file": f"{tag}.mp4",
                                     "in_place": False}); kept += 1; continue
                if float(np.hypot(OPT[bi][0] - OPT[ai][0], OPT[bi][1] - OPT[ai][1])) > REACH_DEG:
                    pruned += 1; continue  # past the empirical reachable radius — skip the doomed loop
                hit, got, n = gen_clip(OPT[ai], OPT[bi], idle, peak, out, d)
                if hit:
                    manifest.append({"start_id": ai, "end_id": bi, "start_deg": list(OPT[ai]),
                                     "end_deg": list(OPT[bi]), "d": d, "idle": idle, "peak": peak,
                                     "var": v, "achieved_deg": got, "hit": True, "file": f"{tag}.mp4",
                                     "in_place": False, "blinks": list(LAST_BLINKS),
                                     "n_blinks": len(LAST_BLINKS)}); kept += 1
                else:
                    dropped += 1
        log(f"d{d} a{ai}: kept {kept} dropped {dropped} pruned {pruned} · {time.time()-t0:.0f}s")
    json.dump({"angles": OPT, "ladder": LADDER, "nframes": int(batch["num_frames"]),
               "fps": BLINK_FPS, "clips": manifest}, open(OUT / "clips.json", "w"), indent=1)

log(f"ALL DONE in {time.time()-t0:.0f}s · {kept} clips kept, {dropped} dropped, {pruned} pruned "
    f"(skipped as unreachable, >{REACH_DEG}°) · manifest {OUT/'clips.json'}")

_finish(str(OUT / "_DONE"))
