# djeeni

Talking-avatar **video compositing** API — prerendered pathing only. Input: avatar +
audio + phoneme timings (from a separate audio service). Output: a talking-avatar
video, streamed (fMP4), whole-file, or as a client-compositing plan.

No runtime TTS, no runtime GAN, no runtime landmark models. The heavy lifting happened
offline (see `generation/`); the runtime is a planner walk + schedule (Node) and a pure
pixel engine (Python workers).

- **docs/ARCHITECTURE.md** — process model, data flow, scale design.
- **docs/PIPELINE_INVARIANTS.md** — the frozen v36 recipe every change must preserve.
- **docs/AUDIO_SEAM.md** — the audio-service contract (`phonemes[]`/`visemes[]`).
- **docs/DEMO_VIDEOS.md** — how to make an example video from a line of text
  (`demo/say.mjs`: TTS → render → concat, mirroring the live interview path).
- **generation/** — offline avatar-library workflow (own README; GPU box).

## Run (dev)

```bash
npm ci
pip install -r render/requirements.txt   # or point DJEENI_PYTHON at a venv that has numpy+cv2
cp .env.example .env                     # set DJEENI_BACKING_DIR / DJEENI_LIPS_DIR / DJEENI_MOUTH_CACHE
npm run dev
```

```bash
# render the checked-in fixture (whole file):
node test/post_fixture.js > out.mp4
```

## Avatars

- `businesswoman55`: photoreal, the live meadowbee interviewer.
- `bunny`: cartoon, built from a raster puppet rig in `E:/git/video-avatars/bunny`. The library is in `djeeni_avatar/backing` + `djeeni_avatar/lips` (1176 clips). Serve it with `DJEENI_AVATARS=bunny` (that repo's `build_all.sh` runs it on :5757). Its lips.json sets `lead_s` 0.034 and `weld: false`, so clients send plain phonemes. The env-dir override applies to every avatar, so locally one djeeni serves one of them; prod gets the bunny via `generation.publish` + `DJEENI_AVATARS`.
- `bwdee`: cartoon tie-dye chick with a beak, built with the character kit in `E:/git/video-avatars/kit/` (notes in `E:/git/video-avatars/bwdee/README.md`). The library is in `E:/git/video-avatars/bwdee/djeeni_avatar_128s/{backing,lips}`: 1176 clips, 128 px, 25 fps. It's a raster shrink with no SVG redraw. Its lips.json sets `lead_s` 0.034, `weld: false` and `ss: 4`, and its clips.json sets `fps` 25 and `qp` 2, the same as the bunny. `hello` measured +20 ms. Her +1.5-semitone voice pitch shift is applied at TTS time, upstream of djeeni.
- `npm test` fails on Node 24 (it won't take a bare directory); run `node --test test/schedule.test.js`.

## API

- `POST /v1/renders?mode=stream|full|plan` — see docs/AUDIO_SEAM.md for the body.
  `stream` = chunked fragmented MP4 while rendering; `full` = finished faststart MP4.
- `POST /v1/jobs` → 202 `{jobId}`; `GET /v1/jobs/:id`; `GET /v1/jobs/:id/video`
- `GET /v1/avatars`, `GET /v1/avatars/:name/manifest`
- `GET /health`, `GET /health/ready`

Auth: `X-API-Key` (env `DJEENI_API_KEYS`; empty = disabled for dev).

### Playing the stream in a browser (MSE)

Chunked fMP4 in a bare `<video src>` breaks Safari — feed it through MediaSource
(ManagedMediaSource on iOS 17.1+; older iOS: fall back to `mode=full`, the render
finishes in a few seconds anyway):

```js
const ms = new (window.ManagedMediaSource || window.MediaSource)();
video.src = URL.createObjectURL(ms);
ms.addEventListener('sourceopen', async () => {
  const sb = ms.addSourceBuffer('video/mp4; codecs="avc1.64001f, mp4a.40.2"');
  const r = await fetch('/v1/renders?mode=stream', { method: 'POST', headers, body });
  const reader = r.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    await new Promise((ok) => { sb.addEventListener('updateend', ok, { once: true }); sb.appendBuffer(value); });
  }
  ms.endOfStream();
});
video.play();
```

## Tests

```bash
node --test test/                        # golden: JS scheduler === Python reference
python test/golden/generate_golden.py    # regenerate vectors (needs the prototype venv)
python test/ab_compare.py                # pixel drift vs the prototype (gate ADVISORY — see its header)
python test/pick_equiv.py <lips_dir>     # indexed pick() === the linear scan it replaced
python test/ladder_check.py <lips_dir>   # ladder quality: distinct shapes, max step, peak parity
python test/scale_check.py               # the renderScale tier (goldens can't apply at half res)
```
