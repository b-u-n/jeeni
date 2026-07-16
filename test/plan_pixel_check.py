"""Plan-math pixel check (no browser needed): replicate the web client's draw —
backing frame + atlas tile warped by the plan's affine, alpha-blended — and compare
the mouth region against the SERVER render of the same request.

Expected: close but not identical (planQuality "affine" omits the chin warp and
lighting weld). Gate: mouth-region mean abs diff < 12 on every sampled frame.

    python test/plan_pixel_check.py   (server must be running on :5656)
"""
from __future__ import annotations

import base64
import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np

DJEENI = Path(__file__).resolve().parents[1]
BASE = "http://localhost:5656"


def post(url: str, body: dict, raw: bool = False):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        data = r.read()
    return data if raw else json.loads(data)


def main() -> None:
    doc = json.loads((DJEENI / "test/fixtures/sample.phones.json").read_text(encoding="utf-8"))
    wav_b64 = base64.b64encode((DJEENI / "test/fixtures/sample.wav").read_bytes()).decode()
    body = {"avatar": "businesswoman55", "phonemes": doc["phonemes"],
            "durationS": doc["durationS"], "seed": 7}

    plan = post(f"{BASE}/v1/renders?mode=plan", body)
    full = post(f"{BASE}/v1/renders?mode=full",
                {**body, "audio": {"b64": wav_b64}, "cache": False}, raw=True)
    tmp = DJEENI / "test" / "_plan_check"
    tmp.mkdir(exist_ok=True)
    (tmp / "server.mp4").write_bytes(full)

    # Decode server frames + backing clips + atlases.
    def frames_of(p):
        cap = cv2.VideoCapture(str(p))
        out = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            out.append(f)
        return out

    server = frames_of(tmp / "server.mp4")
    clips = []
    for b in plan["backing"]:
        url = b["url"] if b["url"].startswith("http") else BASE + b["url"]
        fn = tmp / Path(b["url"]).name
        fn.write_bytes(urllib.request.urlopen(url).read())
        clips.append(frames_of(fn))
    atlases = []
    for a in plan["atlases"]:
        if a is None:
            atlases.append(None)
            continue
        url = a["url"] if a["url"].startswith("http") else BASE + a["url"]
        fn = tmp / Path(a["url"]).name
        fn.write_bytes(urllib.request.urlopen(url).read())
        img = cv2.imread(str(fn), cv2.IMREAD_UNCHANGED)  # BGRA
        atlases.append({**a, "img": img})

    worst = 0.0
    sample = list(range(10, len(plan["frames"]), 17))
    tiles = []
    for j in sample:
        fr = plan["frames"][j]
        ci, fi = fr["b"]
        bg = clips[ci][fi].copy()
        at = atlases[fr["g"]]
        col, row = fr["t"] % at["cols"], fr["t"] // at["cols"]
        tile = at["img"][row * at["tileH"]:(row + 1) * at["tileH"],
                         col * at["tileW"]:(col + 1) * at["tileW"]]
        M = np.array([[fr["m"][0], fr["m"][2], fr["m"][4]],
                      [fr["m"][1], fr["m"][3], fr["m"][5]]], np.float32)
        w_rgb = cv2.warpAffine(tile[..., :3].astype(np.float32), M, (256, 256),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        w_a = cv2.warpAffine((tile[..., 3].astype(np.float32) / 255.0), M, (256, 256),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                             borderValue=0)[..., None]
        comp = np.clip(w_a * w_rgb + (1 - w_a) * bg.astype(np.float32), 0, 255).astype(np.uint8)
        # Mouth region = the union bbox of the warped alpha.
        ys, xs = np.where(w_a[..., 0] > 0.5)
        if not len(ys):
            continue
        y0, y1_, x0, x1_ = ys.min(), ys.max(), xs.min(), xs.max()
        d = float(np.abs(comp[y0:y1_, x0:x1_].astype(np.float32)
                         - server[j][y0:y1_, x0:x1_].astype(np.float32)).mean())
        worst = max(worst, d)
        pair = np.hstack([comp[80:230, 60:200], server[j][80:230, 60:200]])
        cv2.putText(pair, f"f{j} d={d:.1f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 255, 255), 1)
        tiles.append(cv2.resize(pair, (560, 300), interpolation=cv2.INTER_NEAREST))
    cv2.imwrite(str(tmp / "plan_vs_server.png"), np.vstack(tiles))
    print(f"sampled {len(sample)} frames, worst mouth-region diff {worst:.2f} "
          f"(sheet: {tmp / 'plan_vs_server.png'})")
    assert worst < 12.0, f"plan/server divergence too high: {worst:.2f}"
    print("PLAN PIXEL CHECK PASS")


if __name__ == "__main__":
    main()
