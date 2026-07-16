"""Apply the SadTalker head-pose patch to /opt/SadTalker/src/generate_facerender_batch.py.

This adds the env-driven hooks the library generators rely on, inserted right after the
idle/peak head-motion anchor (operates on the per-frame pose `generated_3dmm[:, 64:70]`):
  - SADTALKER_HEAD_IDLE_SCALE / _PEAK_SCALE : per-frame motion scaling (idle floor / peak
    ceiling), magnitude-weighted — MUST match `cheap_end()` in _gen_library_bw55.py.
  - SADTALKER_SEED_POSE_FILE : offset all frames so frame 0 lands on the seed angle.
  - SADTALKER_DUMP_POSE_FILE : write the rendered per-frame angles (N,3) for the caller.

Idempotent (no-op if already patched). /opt/SadTalker lives in the IMAGE, not the ./backend
mount, so recreating the container reverts it — re-run this after any container recreate, OR
rely on setup_sadtalker.sh (which now bakes it at build time). Clears the stale .pyc so a fresh
import picks up the change.
"""
import subprocess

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

src = open(SAD_FILE).read()
if "SADTALKER_HEAD_IDLE_SCALE" in src:
    print("already patched — no-op")
else:
    assert ANCHOR in src, "SadTalker anchor not found — cannot patch"
    open(SAD_FILE, "w").write(src.replace(ANCHOR, PATCH))
    subprocess.run(["bash", "-c", "rm -f /opt/SadTalker/src/__pycache__/generate_facerender_batch*.pyc"])
    print("applied SadTalker pose patch")
