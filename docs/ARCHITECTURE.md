# Architecture

```
POST /v1/renders ─► auth ─► validate {audio, phonemes|visemes} ─► [cache check]
      │  Node (HyperExpress): planner walk (seeded mulberry32) → viseme schedule +
      │  chin schedule (JS, golden-gated) → per-frame node track (hysteresis)
      ▼
  render pool (persistent Python workers, stdin/stdout JSON; Phase 2: framed fMP4
  fragments with backpressure) — pure pixel engine: clip decode → composite (v36) →
  ffmpeg encode → mp4
```

- **Node owns all planning** (single source of truth — the same JS drives server
  renders and, in Phase 4, the client-compositing `mode=plan`). Python makes zero
  creative decisions.
- **Workers are persistent** (library loaded once; Phase 3 mmaps `lips.pack` so N
  workers share one copy via the page cache).
- **Determinism**: default seed = content hash ⇒ identical request = identical video ⇒
  content-addressed render cache (`renders/<sha256>.mp4`, Phase 3).
- **Roles**: `DJEENI_ROLE=api` (no workers; plan mode + cache hits), `render`, `all`.
- **Runtime never runs ML models.** FAN landmarks, SadTalker, Kokoro exist only in
  `generation/` (offline, GPU box). Runtime deps: numpy + opencv-headless + ffmpeg.

## Scale model (from the research phase; see plan for the cost tables)

1. Browser traffic → `mode=plan` (client composites; server cost ≈ one JSON) + CDN
   assets. This is what makes tens-of-thousands-of-users/second affordable.
2. Cache hits → CDN redirect, zero compute.
3. Server renders (non-browser clients, cache misses, downloads, Tier-3 fallback
   browsers ≈ 3-8%) → the worker pool, ~3 CPU-core-seconds per 10s render.
4. Egress: GCS is the ORIGIN; at-scale delivery goes through cheap-egress CDN
   (R2/Bunny class) — hyperscaler egress at 20Gbps would cost ~25× the compute.

## Render resolution

Two independent shrink mechanisms, and they **compound** — know which you are using:

- **The library.** `businesswoman55`'s backing clips are 128x128 (the 256 originals are
  archived as `businesswoman55_256`). This is where the shrink lives by default.
- **`renderScale`** (request field, or `DJEENI_RENDER_SCALE` server-side; default 1.0).
  Downscales the backing BEFORE compositing, so every pixel stage gets ~1/s^2 cheaper —
  unlike `degrade`, which scales in ffmpeg *after* the composite has been paid for in
  full. It enters the render-cache key, and `PIPELINE_VERSION` was bumped to `v36-2`
  when it landed; the two must always ship together or cached renders come back at the
  wrong resolution. `mode=plan` ignores it — the client composites at native res.

0.5 on a 128px library renders **64x64**. Verified by `test/scale_check.py`, which
compares against an INTER_AREA downscale of the full-res render (the goldens cannot
apply below 1.0, since half-res changes pixels by construction).

`render/pack_frames.py` builds an mmap'd store of every decoded backing frame
(`DJEENI_FRAMES_PACK`). It removes the decode leg entirely but measured a NET LOSS on a
box with little free RAM (page-cache pressure costs more inside the composite loop than
the decode it saves), so it ships **off**. Revisit on a dedicated render node.

## Phases

1. ✅ MVP: mode=full, golden-gated JS ports, pixel-parity A/B vs the prototype.
2. Streaming: fMP4 fragments over the worker pipe → chunked HTTP; tee + faststart
   remux for full/cache; async jobs.
3. GCS boot sync, lips.pack mmap, render cache, role split, load test.
4. mode=plan + clients/web-compositor (WebCodecs + Canvas2D, with our own MP4
   demuxer in `clients/web-compositor/mp4demux.js`; spritesheet atlases). Not WebGL —
   at 128px Canvas2D is comfortably realtime and the decode was the accuracy problem.
5. generation/ consolidation (backing generators, publish pipeline).
