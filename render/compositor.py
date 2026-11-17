"""The pixel engine — faithful port of mouth-video-fixes/prototype/composite_lips.py
at the accepted v36 stack. ALL pixel math is verbatim; what changed is the interface:
the schedule, chin schedule, and per-frame node picks arrive PRECOMPUTED (Node owns
planning), and backing frames/sidecars come from backing_io.

Pipeline invariants (docs/PIPELINE_INVARIANTS.md): raw 25 fps single-frame picks,
SMOOTH=0 (no runtime mouth blending), ring-limited lighting weld (outer ~30% of mask
thickness only), triangle + luma-gated jaw warp (v36), WIDEN_X/SPREAD_CLAMP width
guarantees, masks precomputed offline.
"""
from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import lip_pack
from .lip_pack import pick

BACKING_FPS = 25          # the backing clips' own rate — fixed by the library
FPS = 50                  # output rate; lips/jaw update this often
FRAME_REPEAT = FPS // BACKING_FPS   # backing frames held this many output frames
SMOOTH = 0.0    # NO temporal blending — per spec the mouth runs raw at 25 fps.
CHIN_K = 0.7    # chin drop as a fraction of the displayed lip frame's aperture
WIDEN_X = 1.12
SPREAD_CLAMP = 1.08
DEGRADE_SCALE = 0.8   # demo degrade shed (prod parity = 0.6)


def _pingpong(i: int, n: int) -> int:
    if n <= 1:
        return 0
    per = 2 * n - 2
    k = i % per
    return k if k < n else per - k


def _open_ffmpeg(audio_path: str, output_path: str | None, w: int, h: int, degrade: bool, qp: int | None = None):
    """output_path=None → fragmented MP4 (CMAF) on stdout: empty_moov emits the init
    segment immediately, frag_keyframe + GOP 12 → one fragment per 0.48s, zerolatency
    (no B-frames) for MSE-appendable low-latency chunks. Else: whole faststart file."""
    if degrade:
        dw, dh = (int(w * DEGRADE_SCALE) // 2) * 2, (int(h * DEGRADE_SCALE) // 2) * 2
        vf = ["-vf", f"scale={dw}:{dh}:flags=bilinear,noise=alls=8:allf=t"]
        crf = "28"
    else:
        vf = []
        crf = "20"
    common = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
        "-i", audio_path, *vf,
        "-c:v", "libx264", "-preset", "veryfast",
        *(["-qp", str(qp), "-bf", "0"] if qp is not None and not degrade else ["-crf", crf]),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
    ]
    if output_path is None:
        cmd = common + [
            "-tune", "zerolatency", "-g", "12", "-keyint_min", "12", "-sc_threshold", "0",
            "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
            "-f", "mp4", "-shortest", "pipe:1",
        ]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = common + ["-movflags", "+faststart", "-shortest", output_path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def composite(
    frames: list,                 # backing frames, path order (backing_io.read_frames)
    audio_path: str,
    schedule: list[dict],         # [{"v": viseme, "o": openness}] per output frame
    chin_schedule: list[dict],    # same length — drives ONLY the jaw warp
    node_track: list[int],        # lip-library node per output frame (poseBins.js)
    lip_frames: dict,             # lip_pack.load_library()[1]
    output_path: str | None,      # None → stream fMP4 via on_chunk
    boxes: list,                  # per backing frame (y1, y2, x1, x2)
    mouth_centers: np.ndarray,    # per backing frame, full-frame px
    mouth_rolls: np.ndarray,      # per backing frame, degrees
    mouth_gain: float = 1.0,
    degrade: bool = False,
    frame_repeat: int = FRAME_REPEAT,
    qp: int | None = None,              # constant x264 QP, no B-frames (clips.json "qp"); None = CRF 20   # output frames per backing frame (FPS / library fps)
    on_chunk=None,                # stream mode: called with each ffmpeg stdout chunk;
                                  # blocking here backpressures the whole pipeline
) -> dict:
    t0 = time.perf_counter()
    N = len(frames)
    h, w = frames[0].shape[:2]
    lip_pack.FALLBACKS = 0
    ffmpeg = _open_ffmpeg(audio_path, output_path, w, h, degrade, qp)

    # Stream mode: relay ffmpeg's stdout from a thread — writing frames to stdin
    # while nobody drains stdout would deadlock once the OS pipe fills.
    relay_err: list[BaseException] = []
    relay = None
    if output_path is None:
        def _relay():
            try:
                while True:
                    chunk = ffmpeg.stdout.read(65536)
                    if not chunk:
                        break
                    on_chunk(chunk)
            except BaseException as e:  # noqa: BLE001 — surfaced after wait()
                relay_err.append(e)
        relay = threading.Thread(target=_relay, daemon=True)
        relay.start()

    # Per-node resting corner spread (from each node's sil entry) — SPREAD_CLAMP ref.
    _rest_spread: dict[int, float] = {}
    for (nd_, vis_, _o), (_img, _msk, _e) in lip_frames.items():
        if vis_ == "sil" and _e.get("spread"):
            _rest_spread[nd_] = float(_e["spread"])

    try:
        for j, lip in enumerate(schedule):
            # Backing advances at BACKING_FPS: each backing frame (head pose, blink,
            # box, mouth track) is held for FRAME_REPEAT output frames while the lips
            # and jaw update every frame. Must match poseBins.nodeTrack.
            i = _pingpong(j // frame_repeat, N)
            bg = frames[i].copy()
            y1, y2, x1, x2 = boxes[i]
            H, W = y2 - y1, x2 - x1
            H0, W0 = H, W
            nd = node_track[j]

            def _prep(lf):
                p, pmask, ex = lf
                ss = int(ex.get("ss", 1))
                W, H = W0 * ss, H0 * ss
                pr = cv2.resize(p, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                if pmask is not None:
                    # masks arrive as raw uint8 (mmap view or PNG); normalize BEFORE
                    # the resize — float interpolation, same math as the prototype.
                    mm = cv2.resize(pmask.astype(np.float32) / 255.0, (W, H),
                                    interpolation=cv2.INTER_LINEAR)
                else:
                    raise RuntimeError("lip frame without mask — masks are mandatory")
                if ex.get("mouth"):
                    sh, sw = p.shape[:2]
                    sx, sy = W / sw, H / sh
                    src_pt = (float(ex["mouth"][0]) * sx, float(ex["mouth"][1]) * sy)
                    tgt = mouth_centers[min(i, len(mouth_centers) - 1)]
                    tgt_pt = ((float(tgt[0]) - x1) * ss, (float(tgt[1]) - y1) * ss)
                    d_roll = 0.0
                    if "roll" in ex:
                        d_roll = float(mouth_rolls[min(i, len(mouth_rolls) - 1)]) - float(ex["roll"])
                    R = cv2.getRotationMatrix2D(src_pt, -d_roll, 1.0)
                    R[0, 2] += tgt_pt[0] - src_pt[0]
                    R[1, 2] += tgt_pt[1] - src_pt[1]
                    sxs = WIDEN_X
                    rest_sp = _rest_spread.get(int(ex.get("node", 0)))
                    if rest_sp and ex.get("spread"):
                        over = float(ex["spread"]) / (rest_sp * SPREAD_CLAMP)
                        if over > 1.0:      # line-mouth frame → compress to the cap
                            sxs /= over
                    if sxs != 1.0:           # horizontal scale about the mouth anchor
                        S = np.array([[sxs, 0, (1 - sxs) * src_pt[0]],
                                      [0, 1, 0], [0, 0, 1]], np.float32)
                        M = (np.vstack([R, [0, 0, 1]]).astype(np.float32) @ S)[:2]
                    else:
                        M = R
                    pr = cv2.warpAffine(pr, M, (W, H), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REPLICATE)
                    mm = cv2.warpAffine(mm, M, (W, H), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                if ss > 1:
                    pr = cv2.resize(pr, (W0, H0), interpolation=cv2.INTER_AREA)
                    mm = cv2.resize(mm, (W0, H0), interpolation=cv2.INTER_AREA)
                return pr, mm

            lf = pick(lip_frames, nd, lip["v"], lip["o"])

            # JAW WARP (v36): chin driven by the calmer chin schedule; region =
            # wide band to the chin then a TRIANGLE to a point; displacement gated
            # by pixel brightness (blouse/hair get zero).
            clip_ = chin_schedule[min(j, len(chin_schedule) - 1)]
            clf = pick(lip_frames, nd, clip_["v"], clip_["o"])
            ap = float(clf[2].get("aperture", 0.0))
            if ap > 0.5:
                sh = lf[0].shape[0]
                drop = CHIN_K * ap * (H / sh)
                mc = mouth_centers[min(i, len(mouth_centers) - 1)]
                my = float(mc[1])
                Hf, Wf = bg.shape[:2]
                top = int(my)
                chin = min(Hf - 1, y2 + int(0.06 * H))
                vend = min(Hf, chin + int(0.20 * max(y2 - y1, 1)))
                if vend > top + 6:
                    ys = np.arange(top, vend, dtype=np.float32)
                    up = np.clip((ys - top) / max(chin - top, 1), 0.0, 1.0) ** 1.5
                    dn = np.clip((vend - ys) / max(vend - chin, 1), 0.0, 1.0) ** 1.2
                    prof = np.where(ys <= chin, up, dn)
                    half0 = (x2 - x1) / 2.0
                    u_up = np.clip((ys - top) / max(chin - top, 1), 0.0, 1.0)
                    u_dn = np.clip((ys - chin) / max(vend - chin, 1), 0.0, 1.0)
                    halfw = np.where(ys <= chin,
                                     half0 * (0.95 - 0.15 * u_up),
                                     half0 * 0.80 * (1.0 - u_dn))
                    cx_m = float(np.clip(mc[0], x1 + half0 * 0.5, x2 - half0 * 0.5))
                    xs = np.arange(x1, x2, dtype=np.float32)
                    rel = np.abs(xs[None, :] - cx_m) / np.maximum(halfw[:, None], 1.0)
                    taper = np.clip(np.cos(np.clip(rel, 0, 1) * np.pi / 2), 0.0, 1.0) ** 0.8
                    taper[rel >= 1.0] = 0.0
                    d = drop * prof[:, None] * taper
                    roi = bg[top:vend, x1:x2]
                    luma = (0.114 * roi[..., 0] + 0.587 * roi[..., 1]
                            + 0.299 * roi[..., 2]).astype(np.float32)
                    gate = np.clip((luma - 70.0) / 40.0, 0.0, 1.0)
                    gate = cv2.GaussianBlur(gate, (5, 5), 0)
                    d *= gate
                    gx, gy = np.meshgrid(xs, ys)
                    strip = cv2.remap(bg, gx.astype(np.float32),
                                      (gy - d).astype(np.float32),
                                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    bg[top:vend, x1:x2] = strip

            pr, m = _prep(lf)
            m = m[..., None]

            box = bg[y1:y2, x1:x2].astype(np.float32)
            if mouth_gain != 1.0:
                pr = box + mouth_gain * (pr - box)
            # Ring-limited lighting weld: transfer backing lighting ONLY in the mask's
            # boundary ring — a full-field weld painted flesh over the interior.
            k = max(9, ((min(H, W) // 4) | 1))
            mb = (m[..., 0] > 0.5).astype(np.uint8)
            dist = cv2.distanceTransform(mb, cv2.DIST_L2, 3)
            dmax = float(dist.max())
            if dmax > 2.0:
                core = np.clip((dist - 0.30 * dmax) / (0.15 * dmax), 0.0, 1.0)[..., None]
            else:
                core = np.zeros((H, W, 1), np.float32)
            if lf[2].get("weld", True):   # per-entry opt-out: flat/cartoon art has no lighting to weld (bunny lips.json)
                weld = cv2.GaussianBlur(box, (k, k), 0) - cv2.GaussianBlur(pr, (k, k), 0)
                pr += weld * (1.0 - core)
            bg[y1:y2, x1:x2] = np.clip(m * pr + (1 - m) * box, 0, 255).astype(np.uint8)
            # bg is C-contiguous (it starts as frames[i].copy()), so hand ffmpeg the
            # buffer directly — tobytes() copied the whole frame on every write.
            ffmpeg.stdin.write(bg.data)
        ffmpeg.stdin.close()
        if relay is not None:
            relay.join()
        if ffmpeg.wait() != 0:
            raise RuntimeError("ffmpeg encode failed")
        if relay_err:
            raise RuntimeError(f"fragment relay failed: {relay_err[0]}")
    finally:
        if ffmpeg.poll() is None:
            ffmpeg.kill()

    return {"frames": len(schedule), "node_fallbacks": lip_pack.FALLBACKS,
            "composite_s": round(time.perf_counter() - t0, 3)}
