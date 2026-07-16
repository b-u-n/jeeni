#!/usr/bin/env bash
# Local (Windows/git-bash) port of meadowbee-interviews/backend/setup_sadtalker.sh.
# Installs SadTalker + the V0.0.2 256 safetensors into the C: work dir and applies the
# SAME compat + head-pose patches the library generators rely on. Uses the prototype
# venv. Deliberately identical patch content so behavior matches the prod generation env.
set -euo pipefail

DEST="/c/Users/bun/.mouth-video-fixes/SadTalker"
VENV="/c/Users/bun/.venvs/mouth-video-fixes/Scripts/python.exe"
REL_NEW=https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc

echo ">>> SadTalker python deps"
"$VENV" -m pip install --quiet facexlib yacs safetensors imageio-ffmpeg resampy pydub kornia

if [ ! -d "$DEST" ]; then
  echo ">>> clone"
  git clone --depth 1 https://github.com/OpenTalker/SadTalker.git "$DEST"
fi
cd "$DEST"

echo ">>> checkpoints (256 model + mapping nets — NOT the legacy BFM/wav2lip bundle)"
mkdir -p checkpoints
for f in SadTalker_V0.0.2_256.safetensors mapping_00109-model.pth.tar mapping_00229-model.pth.tar; do
  # -C -: resume partial downloads (long downloads can be interrupted); size-verify below.
  curl -fsSL -C - --retry 5 -o "checkpoints/$f" "$REL_NEW/$f" || true
  remote=$(curl -fsSLI "$REL_NEW/$f" | tr -d '\r' | grep -i '^content-length:' | tail -1 | awk '{print $2}')
  local_sz=$(stat -c %s "checkpoints/$f" 2>/dev/null || echo 0)
  echo "$f: local=$local_sz remote=$remote"
  [ "$local_sz" = "$remote" ] || { echo "ERROR: $f incomplete"; exit 1; }
done

echo ">>> compat patch 1: deprecated numpy aliases"
grep -rlE 'np\.(float|int|bool|object|str|complex|long)\b' src/ | while read -r f; do
  sed -i -E 's/np\.float\b/float/g; s/np\.int\b/int/g; s/np\.bool\b/bool/g; s/np\.object\b/object/g; s/np\.str\b/str/g; s/np\.complex\b/complex/g; s/np\.long\b/int/g' "$f"
done || true

echo ">>> compat patch 2: lazy enhancer import"
sed -i 's/^from src.utils.face_enhancer import enhancer_generator_with_len, enhancer_list/# &  (made lazy below)/' src/facerender/animate.py
sed -i 's/^\(        \)if enhancer:/\1if enhancer:\n            from src.utils.face_enhancer import enhancer_generator_with_len, enhancer_list/' src/facerender/animate.py

echo ">>> compat patch 3: align_img inhomogeneous np.array"
sed -i 's/trans_params = np.array(\[w0, h0, s, t\[0\], t\[1\]\])/trans_params = np.array([w0, h0, float(s), float(t[0]), float(t[1])])/' src/face3d/util/preprocess.py

echo ">>> head-pose patch: idle/peak scale + seed + dump hooks"
"$VENV" - <<'PYEOF'
SAD = r"C:\Users\bun\.mouth-video-fixes\SadTalker\src\generate_facerender_batch.py"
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
src = open(SAD).read()
if "SADTALKER_HEAD_IDLE_SCALE" in src:
    print("head-pose patch already present")
else:
    assert ANCHOR in src, "SadTalker head-pose anchor not found - cannot patch"
    open(SAD, "w").write(src.replace(ANCHOR, PATCH))
    print("applied head-pose patch")
PYEOF

echo ">>> verify"
grep -q 'SADTALKER_DUMP_POSE_FILE' src/generate_facerender_batch.py || { echo "ERROR: head-pose patch missing"; exit 1; }
grep -q 'float(t\[0\])' src/face3d/util/preprocess.py || { echo "ERROR: align_img patch missing"; exit 1; }
grep -q '# from src.utils.face_enhancer' src/facerender/animate.py || { echo "ERROR: enhancer-lazy patch missing"; exit 1; }
test -f src/config/similarity_Lm3D_all.mat || { echo "ERROR: Lm3D landmarks missing"; exit 1; }
test -s checkpoints/SadTalker_V0.0.2_256.safetensors || { echo "ERROR: checkpoint missing"; exit 1; }
echo ">>> SadTalker local setup complete"
