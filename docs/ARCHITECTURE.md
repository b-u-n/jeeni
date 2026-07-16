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

## Phases

1. ✅ MVP: mode=full, golden-gated JS ports, pixel-parity A/B vs the prototype.
2. Streaming: fMP4 fragments over the worker pipe → chunked HTTP; tee + faststart
   remux for full/cache; async jobs.
3. GCS boot sync, lips.pack mmap, render cache, role split, load test.
4. mode=plan + clients/web-compositor (WebCodecs+WebGL; spritesheet atlases).
5. generation/ consolidation (backing generators, publish pipeline).
