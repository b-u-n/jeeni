# Pipeline invariants — the frozen v36 recipe

Port of `mouth-video-fixes/STATE.md` (v36, 2026-07-15). Every change to the render
path must preserve these; the golden tests + A/B harness (`test/ab_compare.py`)
enforce them. History/rationale: mouth-video-fixes `LESSONS.md` (v1→v37).

## Scheduler (api/services/schedule.js — golden-gated against the Python reference)

| param | value | meaning |
|---|---|---|
| LEAD_S | 0.180 | lips lead the sound; measured against the audio-locked wav2lip mouth (cross-corr residual 0) |
| MIN_SEG_S | 0.040 | near-full visemes (user pick; 0.02 is the next stop) — CRITICAL {PP,FF,U,O,CH} never culled, vowels ≥0.03s survive |
| CHIN_SEG_S | 0.080 | the jaw warp runs on a SECOND, calmer schedule (desynced chin) |
| caps | 1.0/0.85/0.65 at 0.07/0.04s | duration undershoot |
| CONSONANT_CAP | 0.75 | non-vowel non-closure ceiling |
| ATTACK/RELEASE_PREV | 0.15 / 0.65 | asymmetric EMA (fast attack = sync; slow release = no flutter) |
| OPEN_SCALE | 0.40 | global openness multiplier |
| closures (PP) | snap 1.0, no ramp/EMA | library openness = closure progress; ramping shows OPEN lips first |
| sil threshold | x < 0.10 | resting lips |
| MAX_CONS_HOLD | 0.18 | over-long non-vowel decays to rest (closures exempt) |

## Compositor (render/compositor.py)

- **Raw 25fps single-frame picks** (SMOOTH=0). NEVER blend mouth interiors at runtime
  (ghosts teeth); granularity comes from the densified library.
- Node select: nearest (yaw,pitch) lip node with 0.5°/2-frame hysteresis — computed in
  JS (poseBins.js), consumed as a precomputed track. Cross-node fallback counter must
  be 0 (nonzero = stale/missing library nodes — the pale-lips bug class); exported as
  `X-Djeeni-Node-Fallbacks`.
- Mouth-anchor warp: the stored anchor is the UPPER-LIP centre (landmarks 50-52,
  aperture-invariant — an inner centroid drags open mouths upward: "teeth inside the
  upper lip"). Roll-matched, WIDEN_X 1.12, per-frame SPREAD_CLAMP 1.08.
- Jaw warp: CHIN_K 0.7 × the CHIN schedule's displayed aperture; wide band to
  chin (0.95→0.80 half-box) then a TRIANGLE to a point at chin+0.20H; displacement ×
  feathered luma gate (dark pixels — blouse/hair — get ZERO). Anchor is the padded
  box bottom + 6% (v37's landmark re-anchor was REVERTED: chin looked weird).
- Ring-limited lighting weld: blur-difference transfer ONLY in the mask's outer ~30%
  thickness (distance transform). Full-field welds paint flesh over the interior
  ("lip teeth"). Ring scales with each mask's own thickness.
- Masks are precomputed offline and MANDATORY (no runtime mask generation, no
  geometric-primitive masks — see the elliptical-metric band algorithm in generation/).

## Library (offline; enforced at publish)

- Monotone aperture re-rank per (node, viseme) ladder at load/pack time; PP descends
  (closure semantics).
- Teeth pipeline is FROZEN (reduce_teeth.py recipe: V>100 classifier — NO saturation
  test, shift-up cut TOP_KEEP 0.57, V>80 bottom sweep, procedural interior in
  wav2lip-sampled BGR(0,18,94)).
- publish must refuse a library missing (node × viseme) coverage for any
  graph-reachable node — node completeness is per-FRAME pose visits, not endpoints.
