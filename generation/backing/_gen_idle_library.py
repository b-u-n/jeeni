"""Idle-loop transition library generator (subtle navigable idle).

Same rejection-sampling rules as `_gen_library.py`, but tuned for an IDLE loop:
- a small angle set (default 8 nearest-home targets, from <dir>/angles.json),
- fewer connections (N_NEIGHBORS, default 4) per angle,
- explicit idle/peak LEVELS (the workshop-chosen combos) instead of the 12-step ladder,
- clips rendered at the avatar IMAGE resolution (not 240x320) and CLIP_SECS long.

For each level L and angle A: render the in-place idle clip (A->A, always kept so the
live picker never dead-ends) and rejection-match transitions A->B to N_NEIGHBORS
neighbours, dropping unreachable edges. Writes a manifest (clips.json) the planner /
_make_idle_loop.py load. Resumable (skips existing clips).

Run: docker compose exec -dT -e AVATAR_ID=<id> -e AVATAR_NAME=<name> backend python /app/_gen_idle_library.py
Optional env: IDLE_DIR (default avatar_idle_angles/<name>_idle), N_NEIGHBORS=4,
              CLIP_SECS=4, IDLE_LEVELS="0.45:0.05,0.4:0.15,0.4:0.1,0.4:0.05,0.3:0.1,0.45:0.15"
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
from _blink import (  # noqa: E402 — single source of truth for blink feel (idle + talking)
    BLINK_INTERVAL, BLINK_RATE, BLINK_FPS, BLINK_RAMP,
    BLINK_GAIN_LO, BLINK_GAIN_HI, BLINK_CENTER_FRAC, BLINK_JITTER,
    dlevel_intensity as _dlevel_intensity, blink_schedule as _blink_schedule)


def _finish(sentinel=None):
    """Sentinel + hard-exit killing the process group (reaps CUDA worker children). Monitors
    watch the sentinel, not the process: a CUDA-stuck child can outlive os._exit and keep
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

AID = os.environ["AVATAR_ID"]
NAME = os.environ["AVATAR_NAME"]
IDLE_DIR = os.environ.get("IDLE_DIR", f"avatar_idle_angles/{NAME}_idle")
N_NEIGHBORS = int(os.environ.get("N_NEIGHBORS", "4"))    # connections per angle
CLIP_SECS = float(os.environ.get("CLIP_SECS", "4"))      # length of each rendered clip
LEVELS = [tuple(float(x) for x in c.split(":")) for c in os.environ.get(
    "IDLE_LEVELS", "0.45:0.05,0.4:0.15,0.4:0.1,0.4:0.05,0.3:0.1,0.45:0.15").split(",")]
PER, BUDGET = 3500, 300   # capped low — an edge that can't land within the budget never will
PROBE_AT, PROBE_THRESH = 250, 6.0
TY, TP, TR = 1.5, 1.5, 2.5
# If the budget exhausts with no exact hit, accept the BEST attempt if it's within tol+this on
# every axis (graceful best-effort instead of dropping the edge). Keeps the seam jump small.
TOL_SLACK = 0.35
EXPR = "0.6"
DEG = 180.0 / np.pi
# Blink cadence + intensity model (d-level quadratic base + per-blink jitter + amplification)
# all live in the shared `_blink` module, imported above — tune the feel there; idle and the
# talking library both follow. See IDLE_LOOP_GENERATION.md §Blinks.

os.chdir("/opt/SadTalker"); sys.path.insert(0, "/opt/SadTalker"); sys.argv = ["inference.py"]
import torch  # noqa
_o = torch.load; torch.load = lambda *a, **k: _o(*a, **{**k, "weights_only": False})
from src.utils.preprocess import CropAndExtract  # noqa
from src.test_audio2coeff import Audio2Coeff  # noqa
from src.facerender.animate import AnimateFromCoeff  # noqa
from src.generate_batch import get_data  # noqa
from src.generate_facerender_batch import get_facerender_data  # noqa
from src.utils.init_path import init_path  # noqa

AV_IMG = f"/app/uploads/avatars/{AID}/image.jpg"
ANGLES = f"/app/{IDLE_DIR}/angles.json"
OUT = Path(f"/app/{IDLE_DIR}/library"); OUT.mkdir(parents=True, exist_ok=True)
WORK = Path("/tmp/gen_idle"); WORK.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
W, H = 256, 256  # render 256x256 (AVATAR_RESOLUTION)

OPT = [(a["target_deg"]["yaw"], a["target_deg"]["pitch"], a["target_deg"]["roll"])
       for a in json.load(open(ANGLES))["angles"]]


def log(m):
    print(m, flush=True); (OUT / "_progress.txt").write_text(m + "\n")


def ypr(a):
    return (float(a[1] * DEG), float(a[0] * DEG), float(a[2] * DEG))


def neighbors(ai):
    """N_NEIGHBORS direction-spread neighbours: bin the other angles into sectors around
    A (yaw/pitch plane), take the nearest in each non-empty sector, backfill by distance."""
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
    for o in sorted(others, key=lambda o: o[2]):
        if len(picked) >= N_NEIGHBORS:
            break
        if o[0] not in used:
            picked.append(o[0]); used.add(o[0])
    return picked


log(f"loading models… {NAME} {W}x{H}, {len(OPT)} angles, {N_NEIGHBORS} neighbours, "
    f"{len(LEVELS)} levels, {CLIP_SECS:g}s clips")
paths = init_path("/opt/SadTalker/checkpoints", "/opt/SadTalker/src/config", 256, False, "full")
preprocess_model = CropAndExtract(paths, device)
audio_to_coeff = Audio2Coeff(paths, device)
animate_from_coeff = AnimateFromCoeff(paths, device)
sil = str(WORK / "sil.wav")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
                "-i", "anullsrc=r=16000:cl=mono", "-t", str(CLIP_SECS), sil], check=True)
ffd = str(WORK / "first"); os.makedirs(ffd, exist_ok=True)
first_coeff_path, crop_pic_path, crop_info = preprocess_model.generate(
    AV_IMG, ffd, "full", source_image_flag=True, pic_size=256)
batch = get_data(first_coeff_path, sil, device, None, still=False)
src6 = loadmat(first_coeff_path)["coeff_3dmm"][0, 64:70].astype(float)
sdir = str(WORK / "samp"); os.makedirs(sdir, exist_ok=True)

# A full ratio_gt=1 closure only nudges the eye coeffs ~0.5 → faint lid-droop, not a real blink.
# audio2exp is deterministic in (audio, ratio), so exp(with-blink) - EXP0 is the PURE blink delta
# (no mouth, no pose); render() deepens it by BLINK_GAIN to make a visible closure.
BLINK_GAIN = float(os.environ.get("BLINK_GAIN", "5.0"))  # gain~5 → full eye closure at the peak
_saved = batch["ratio_gt"]
batch["ratio_gt"] = torch.zeros_like(_saved)
EXP0 = loadmat(audio_to_coeff.generate(batch, sdir, 0, None))["coeff_3dmm"][:, :64].copy()
batch["ratio_gt"] = _saved


GAINVEC = None  # per-frame blink-intensity gain for the current clip; render() applies it
N_DLEVELS = len(LEVELS)


def dlevel_intensity(li):
    return _dlevel_intensity(li, N_DLEVELS)


def blink_schedule(num_frames, li):
    return _blink_schedule(num_frames, li, N_DLEVELS)


def cheap_end(g6, idle, peak, seed3):
    d = g6 - src6[None, :]
    mag = np.linalg.norm(d, axis=1)
    lo, hi = np.percentile(mag, 20), np.percentile(mag, 90)
    t = np.clip((mag - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    sc = idle + t * (peak - idle)
    ang = (src6[None, :] + sc[:, None] * d)[:, :3]
    return (ang + (seed3 - ang[0])[None, :])[-1]


def render(coeff_path, idle, peak, seed3, out):
    # Deepen each blink: exp ← EXP0 + gain·(exp − EXP0). Per-frame GAINVEC (random per-blink
    # intensity) when set, else a scalar BLINK_GAIN (used by the gain-sweep diagnostic).
    g = None
    if GAINVEC is not None:
        g = GAINVEC
    elif BLINK_GAIN != 1.0:
        g = BLINK_GAIN
    if g is not None:
        m = loadmat(coeff_path); c = m["coeff_3dmm"]; n = len(c)
        gv = (g[:n][:, None] if isinstance(g, np.ndarray) else g)
        c[:, :64] = EXP0[:n] + gv * (c[:, :64] - EXP0[:n])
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
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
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


def gen_clip(start_deg, target_deg, idle, peak, out, li):
    global GAINVEC
    seed3 = np.array([start_deg[1], start_deg[0], start_deg[2]]) / DEG
    # Fresh per-clip blink schedule (intensity by d-level); applied once in render().
    rr, GAINVEC = blink_schedule(int(batch["num_frames"]), li)
    batch["ratio_gt"] = torch.FloatTensor(rr).unsqueeze(0).to(device)
    batch["class"] = torch.LongTensor([0]).to(device)
    # Expression coeffs are DETERMINISTIC given (audio, ratio_gt) — compute ONCE, not per attempt.
    # The rejection loop only evaluates head POSE (cols 64:70), so it samples pose alone (~2.3x
    # cheaper per attempt than the full generate(), which re-ran exp + a disk round-trip every time).
    with torch.no_grad():
        exp_pred = audio_to_coeff.audio2exp_model.test(batch)["exp_coeff_pred"][0].cpu().numpy()  # (T,64)
    tgt = np.array(target_deg); a = 0; bestd = 1e9; hit_pose = None
    relax_pose = None; relax_d = 1e9   # closest sample within the relaxed (tol+slack) box
    while a < BUDGET:
        a += 1
        pose = _sample_pose()                                          # (T, 6) head pose only
        end = np.array(ypr(cheap_end(pose, idle, peak, seed3)))
        ey, ep, er = abs(end[0] - tgt[0]), abs(end[1] - tgt[1]), abs(end[2] - tgt[2])
        d = float(np.linalg.norm(end - tgt))
        if d < bestd:
            bestd = d
        if ey <= TY and ep <= TP and er <= TR:
            hit_pose = pose; break
        if ey <= TY + TOL_SLACK and ep <= TP + TOL_SLACK and er <= TR + TOL_SLACK and d < relax_d:
            relax_d = d; relax_pose = pose                            # best-effort fallback candidate
        if a >= PROBE_AT and bestd > PROBE_THRESH:
            break
    chosen = hit_pose if hit_pose is not None else relax_pose         # exact hit, else best within slack
    if chosen is None:
        return False, None, a
    # Stitch the deterministic expression with the chosen pose → the full 70-dim coeff for the render.
    hitp = str(WORK / "hit.mat")
    savemat(hitp, {"coeff_3dmm": np.concatenate([exp_pred, chosen], axis=-1)})
    achieved = render(hitp, idle, peak, seed3, out)
    return True, [round(x, 1) for x in achieved], a


# Quick visual check of the blink fix: render N clips (same pose, fresh blink each) and
# tile them into uploads/idle_blink_verify.mp4, then exit — no full library regen needed.
#   docker compose exec -T backend python _gen_idle_library.py   (with BLINK_VERIFY=4)
if os.environ.get("BLINK_VERIFY"):
    nv = int(os.environ["BLINK_VERIFY"])
    # BLINK_DLEVELS=1 → render the ACTUAL per-d-level intensities (d0..d5 quadratic), tiles labelled
    # "dN g.gg" — the real shipping values. BLINK_SWEEP_N=16 → 16 clips evenly spaced LO..HI.
    # BLINK_SWEEP="2,3,4" → those explicit gains. Else random schedules. All use a fixed single
    # blink (peak frame 50) so closures are directly comparable.
    dlev = bool(os.environ.get("BLINK_DLEVELS"))
    if dlev:
        sweep = [round(dlevel_intensity(li), 2) for li in range(N_DLEVELS)]
    elif os.environ.get("BLINK_SWEEP_N"):
        sweep = [round(float(g), 2) for g in np.linspace(BLINK_GAIN_LO, BLINK_GAIN_HI, int(os.environ["BLINK_SWEEP_N"]))]
    elif os.environ.get("BLINK_SWEEP"):
        sweep = [float(g) for g in os.environ["BLINK_SWEEP"].split(",")]
    else:
        sweep = None
    nf = int(batch["num_frames"])
    seed3 = np.array([OPT[0][1], OPT[0][0], OPT[0][2]]) / DEG

    # SINGLE full-resolution clip with DETERMINISTIC blinks every BLINK_INTERVAL seconds — the
    # clearest possible test (no tiny tiles, no randomness). Use a long CLIP_SECS for several blinks.
    if os.environ.get("BLINK_ONE"):
        rr = np.zeros((nf, 1), dtype=np.float32)
        gv = np.ones((nf,), dtype=np.float32)
        step = int(round(BLINK_INTERVAL * BLINK_FPS))
        peaks = []
        for s in range(step // 2, nf - len(BLINK_RAMP), step):
            g = float(np.random.uniform(BLINK_GAIN_LO, BLINK_GAIN_HI))  # random intensity per blink
            rr[s:s + len(BLINK_RAMP), 0] = BLINK_RAMP
            gv[s:s + len(BLINK_RAMP)] = g
            peaks.append((s + 2, round(g, 1)))
        GAINVEC = gv
        log(f"single-clip blink test: {CLIP_SECS:g}s, intensity∈[{BLINK_GAIN_LO},{BLINK_GAIN_HI}], "
            f"1 blink/{BLINK_INTERVAL}s, (peak,gain)={peaks}")
        batch["ratio_gt"] = torch.FloatTensor(rr).unsqueeze(0).to(device)
        cp = audio_to_coeff.generate(batch, sdir, 0, None)
        out = "/app/uploads/idle_blink_verify.mp4"
        try:
            render(cp, LEVELS[0][0], LEVELS[0][1], seed3, out)
        except FileNotFoundError:
            pass
        log("BLINK ONE done → /app/uploads/idle_blink_verify.mp4")
        _finish()

    # BLINK_JGRID="4x8" → a grid of ROWS d-levels (spread across d0..d5) × COLS random-jitter
    # samples each, every tile a fixed single blink at base(level)+random*JITTER, labelled "dN x.xx".
    # Lets you SEE the per-blink jitter spread at each level. Rows = levels, cols = samples.
    if os.environ.get("BLINK_JGRID"):
        rows, cols = (int(x) for x in os.environ["BLINK_JGRID"].lower().split("x"))
        levels = [round(r * (N_DLEVELS - 1) / max(rows - 1, 1)) for r in range(rows)]
        fixed = np.zeros((nf, 1), dtype=np.float32); fixed[48:53, 0] = BLINK_RAMP
        seed3 = np.array([OPT[0][1], OPT[0][0], OPT[0][2]]) / DEG
        GAINVEC = None
        vouts = []; vlabels = []
        for r, lvl in enumerate(levels):
            base = dlevel_intensity(lvl)
            for c in range(cols):
                BLINK_GAIN = base + np.random.random() * BLINK_JITTER   # fixed single blink, scalar gain
                batch["ratio_gt"] = torch.FloatTensor(fixed).unsqueeze(0).to(device)
                cp = audio_to_coeff.generate(batch, sdir, 0, None)
                o = str(WORK / f"jg_{r}_{c}.mp4")
                try:
                    render(cp, LEVELS[0][0], LEVELS[0][1], seed3, o)
                except FileNotFoundError:
                    pass
                vouts.append(o); vlabels.append(f"d{lvl} {BLINK_GAIN:.2f}")
                log(f"jgrid d{lvl} sample {c + 1}/{cols}: gain={BLINK_GAIN:.2f}")
        nc = len(vouts); TILE = 256
        FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        montage = "/app/uploads/idle_blink_verify.mp4"
        inputs = sum([["-i", o] for o in vouts], [])
        sc = "".join(
            f"[{i}:v]scale={TILE}:{TILE},setsar=1,"
            f"drawtext=fontfile={FONT}:text='{vlabels[i]}':x=(w-tw)/2:y=h-30:"
            f"fontsize=24:fontcolor=yellow:box=1:boxcolor=black@0.6:boxborderw=5[v{i}];"
            for i in range(nc))
        lay = "|".join(f"{(i % cols) * TILE}_{(i // cols) * TILE}" for i in range(nc))
        fc = sc + "".join(f"[v{i}]" for i in range(nc)) + f"xstack=inputs={nc}:layout={lay}:fill=black[out]"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", fc,
                        "-map", "[out]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                        "-an", "-movflags", "+faststart", montage], check=True)
        log(f"BLINK JGRID done → {montage}  ({rows} rows=d-levels × {cols} cols=jitter samples)")
        _finish()
    fixed = np.zeros((nf, 1), dtype=np.float32); fixed[48:53, 0] = BLINK_RAMP  # peak at frame 50
    seed3 = np.array([OPT[0][1], OPT[0][0], OPT[0][2]]) / DEG
    nclip = len(sweep) if sweep else nv
    vouts = []; vlabels = []
    for i in range(nclip):
        if sweep:
            BLINK_GAIN = sweep[i]; rr = fixed; GAINVEC = None
            lab = (f"d{i} {sweep[i]:.2f}") if dlev else f"{sweep[i]:.2f}"
            log(f"clip {i}: gain={BLINK_GAIN} fixed blink peak-frame=50")
        else:
            # Spread the clips across d0..d5 so the montage samples the whole curve (with jitter).
            lvl = round(i * (N_DLEVELS - 1) / max(nclip - 1, 1))
            rr, GAINVEC = blink_schedule(nf, lvl)
            fb = np.where(rr[:, 0] == 1.0)[0]
            realized = float(GAINVEC[fb[0]]) if len(fb) else dlevel_intensity(lvl)
            lab = f"d{lvl} {realized:.2f}"
            log(f"clip {i}: d{lvl} num_frames={nf} (peak-frame,intensity)="
                f"{[(int(f), round(float(GAINVEC[int(f)]), 2)) for f in fb]}")
        batch["ratio_gt"] = torch.FloatTensor(rr).unsqueeze(0).to(device)
        cp = audio_to_coeff.generate(batch, sdir, 0, None)
        o = str(WORK / f"verify_{i}.mp4")
        try:
            render(cp, LEVELS[0][0], LEVELS[0][1], seed3, o)
        except FileNotFoundError:
            pass  # render writes the clip before its pose-dump return; dump isn't needed here
        vouts.append(o); vlabels.append(lab)
        log(f"blink-verify rendered {i + 1}/{nclip}")
    nc = len(vouts)
    montage = "/app/uploads/idle_blink_verify.mp4"
    cols = int(os.environ.get("GRID_COLS", "4")); TILE = 256
    FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    inputs = sum([["-i", o] for o in vouts], [])
    # Each tile: scaled to TILE², with its blink intensity drawn at the bottom-centre.
    sc = "".join(
        f"[{i}:v]scale={TILE}:{TILE},setsar=1,"
        f"drawtext=fontfile={FONT}:text='{vlabels[i]}':x=(w-tw)/2:y=h-32:"
        f"fontsize=28:fontcolor=yellow:box=1:boxcolor=black@0.6:boxborderw=6[v{i}];"
        for i in range(nc))
    lay = "|".join(f"{(i % cols) * TILE}_{(i // cols) * TILE}" for i in range(nc))
    fc = sc + "".join(f"[v{i}]" for i in range(nc)) + f"xstack=inputs={nc}:layout={lay}:fill=black[out]"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", fc,
                    "-map", "[out]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                    "-an", "-movflags", "+faststart", montage], check=True)
    log(f"BLINK VERIFY done → {montage}  (tile label = blink intensity)")
    _finish()

# IDLE_EXAMPLES=16 → render N *real* idle clips (the actual gen_clip path: rejection-sampled head
# motion + the real randomized blink_schedule, NOT the fixed-frame verify tiles) spread across the
# d-level spectrum, into a montage at uploads/idle_examples.mp4. Uses in-place A→A clips (always
# reachable) so the only variable across the grid is the level. Live library untouched.
if os.environ.get("IDLE_EXAMPLES"):
    nex = int(os.environ["IDLE_EXAMPLES"])
    exdir = Path("/tmp/idle_examples"); exdir.mkdir(parents=True, exist_ok=True)
    exouts = []; exlabels = []; attempts = 0
    while len(exouts) < nex and attempts < nex * 4:
        li = round(len(exouts) * (N_DLEVELS - 1) / max(nex - 1, 1))   # spread d0..d5 across the grid
        ai = attempts % len(OPT)
        attempts += 1
        o = str(exdir / f"ex_{len(exouts):02d}.mp4")
        hit, got, n = gen_clip(OPT[ai], OPT[ai], LEVELS[li][0], LEVELS[li][1], o, li)
        if not hit:
            log(f"example d{li} a{ai}: no pose hit in {n}, retrying"); continue
        realized = float(GAINVEC.max()) if GAINVEC is not None else dlevel_intensity(li)
        exouts.append(o); exlabels.append(f"d{li} {realized:.2f}")
        log(f"example {len(exouts)}/{nex}: d{li} a{ai} hit={got} blink~{realized:.2f} ({n} tries)")
    nc = len(exouts); cols = int(os.environ.get("GRID_COLS", "4")); TILE = 256
    FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    montage = "/app/uploads/idle_examples.mp4"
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
    log(f"IDLE EXAMPLES done → {montage}  ({nc} real idle clips, tile = d-level + blink intensity)")
    _finish()

NB = [neighbors(ai) for ai in range(len(OPT))]
manifest = []
t0 = time.time(); kept = 0; dropped = 0
for li, (idle, peak) in enumerate(LEVELS):
    for ai in range(len(OPT)):
        tag = f"a{ai}_a{ai}_d{li}_v0"; out = str(OUT / f"{tag}.mp4")
        if not Path(out).exists():
            hit, got, n = gen_clip(OPT[ai], OPT[ai], idle, peak, out, li)
        else:
            hit, got, n = True, None, 0
        if hit:
            manifest.append({"start_id": ai, "end_id": ai, "start_deg": list(OPT[ai]),
                             "end_deg": list(OPT[ai]), "d": li, "idle": idle, "peak": peak,
                             "var": 0, "achieved_deg": got, "hit": True, "file": f"{tag}.mp4",
                             "in_place": True}); kept += 1
        for bi in NB[ai]:
            tag = f"a{ai}_a{bi}_d{li}_v0"; out = str(OUT / f"{tag}.mp4")
            if Path(out).exists():
                manifest.append({"start_id": ai, "end_id": bi, "start_deg": list(OPT[ai]),
                                 "end_deg": list(OPT[bi]), "d": li, "idle": idle, "peak": peak,
                                 "var": 0, "achieved_deg": None, "hit": True, "file": f"{tag}.mp4",
                                 "in_place": False}); kept += 1; continue
            hit, got, n = gen_clip(OPT[ai], OPT[bi], idle, peak, out, li)
            if hit:
                manifest.append({"start_id": ai, "end_id": bi, "start_deg": list(OPT[ai]),
                                 "end_deg": list(OPT[bi]), "d": li, "idle": idle, "peak": peak,
                                 "var": 0, "achieved_deg": got, "hit": True, "file": f"{tag}.mp4",
                                 "in_place": False}); kept += 1
            else:
                dropped += 1
        log(f"L{li} (idle {idle}/peak {peak}) a{ai}: kept {kept} dropped {dropped} · {time.time()-t0:.0f}s")
    json.dump({"angles": OPT, "levels": LEVELS, "clip_secs": CLIP_SECS, "clips": manifest},
              open(OUT / "clips.json", "w"), indent=1)

log(f"ALL DONE in {time.time()-t0:.0f}s · {kept} clips kept, {dropped} edges dropped · "
    f"manifest {OUT/'clips.json'}")

_finish(str(OUT / "_DONE"))   # sentinel + kill process group (incl. CUDA worker children)
