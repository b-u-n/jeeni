"""Measure the head angles SadTalker actually produced in each inverse-ladder
clip (d0..d5) by re-fitting its own 3DMM to the rendered video. Reports
yaw/pitch/roll in degrees (mean + range). Writes /app/uploads/grid6/_angles.json"""
import json
import os
import sys

import numpy as np
from scipy.io import loadmat

os.chdir("/opt/SadTalker")
sys.path.insert(0, "/opt/SadTalker")
sys.argv = ["inference.py"]
import torch  # noqa: E402
from src.utils.preprocess import CropAndExtract  # noqa: E402
from src.utils.init_path import init_path  # noqa: E402

GRID = "/app/uploads/grid6"
device = "cuda" if torch.cuda.is_available() else "cpu"
paths = init_path("/opt/SadTalker/checkpoints", "/opt/SadTalker/src/config", 256, False, "full")
pp = CropAndExtract(paths, device)


def stat(a):
    return {"mean": round(float(a.mean()), 2), "min": round(float(a.min()), 2),
            "max": round(float(a.max()), 2), "start": round(float(a[0]), 2),
            "end": round(float(a[-1]), 2), "swing": round(float(a.max() - a.min()), 2)}


results = {}
for i in range(6):
    vid = f"{GRID}/d{i}.mp4"
    sd = f"/tmp/measure/d{i}"
    os.makedirs(sd, exist_ok=True)
    cp, _, _ = pp.generate(vid, sd, "full", source_image_flag=False)
    if cp is None:
        print(f"d{i}: no face fit", flush=True)
        continue
    m = loadmat(cp)["coeff_3dmm"]                 # [N, 73]
    ang = m[:, 64:67] * 180.0 / np.pi             # cols: pitch, yaw, roll (radians->deg)
    pitch, yaw, roll = ang[:, 0], ang[:, 1], ang[:, 2]
    results[f"d{i}"] = {"frames": int(len(m)), "yaw": stat(yaw), "pitch": stat(pitch), "roll": stat(roll)}
    print(f"d{i}: yaw {yaw.mean():+.1f} [{yaw.min():+.1f},{yaw.max():+.1f}]  "
          f"pitch {pitch.mean():+.1f} [{pitch.min():+.1f},{pitch.max():+.1f}]  "
          f"roll {roll.mean():+.1f} [{roll.min():+.1f},{roll.max():+.1f}]", flush=True)

open(f"{GRID}/_angles.json", "w").write(json.dumps(results, indent=2))
print("WROTE _angles.json", flush=True)
