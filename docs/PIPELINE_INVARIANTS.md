# Pipeline invariants — the frozen v36 recipe

Port of `mouth-video-fixes/STATE.md` (v36, 2026-07-15). Every change to the render
path must preserve these. The GOLDEN tests enforce the schedule bit-for-bit;
`test/ab_compare.py`'s pixel gate is **advisory** (it was failing before the 2026-08
perf work and the cause is undiagnosed — it still hard-fails on frame-count mismatch,
any node fallback, and catastrophic divergence). History/rationale: mouth-video-fixes `LESSONS.md` (v1→v37).

## Scheduler (api/services/schedule.js — golden-gated against the Python reference)

| param | value | meaning |
|---|---|---|
| LEAD_S | 0.194 | lips lead the sound. v36 measured 0.180 against the audio-locked wav2lip mouth (cross-corr residual 0); retuned by ear 0.206 → 0.186 → **0.194** (net +14 ms). Lives in THREE places that must agree — `api/services/schedule.js`, meadowbee `viseme_schedule.py` (env `LIPS_LEAD_S`), and `test/golden/generate_golden.py` — because the golden test asserts JS == Python bit-for-bit. The prototype still defaults to 0.180. That is the DEFAULT: an avatar can override it with a top-level `lead_s` in its `lips.json` (carried into `lips.pack.idx.json`, logged at boot as `lead Xs`). The bunny uses 0.034 (its Kokoro voice already runs 30–60 ms late; measured +20 ms, same as its approved own-renderer clips). A non-default lead is part of the render cache key; at the default the key is unchanged. |
| MIN_SEG_S | 0.040 | near-full visemes (user pick; 0.02 is the next stop) — CRITICAL {PP,FF,U,O,CH} never culled, vowels ≥0.03s survive |
| CHIN_SEG_S | 0.080 | the jaw warp runs on a SECOND, calmer schedule (desynced chin) |
| caps | 1.0/0.85/0.65 at 0.07/0.04s | duration undershoot |
| CONSONANT_CAP | 0.75 | non-vowel non-closure ceiling |
| ATTACK/RELEASE_PREV | √0.15 / √0.65 = 0.3873 / 0.8062 | asymmetric EMA (fast attack = sync; slow release = no flutter). The weights apply PER OUTPUT FRAME, so the move to 50 fps would have halved both time constants; sqrt() preserves the 25 fps feel exactly (applying √w twice = applying w once). The 25 fps equivalents are 0.15 / 0.65. |
| OPEN_SCALE | 0.40 | global openness multiplier |
| closures (PP) | snap 1.0, no ramp/EMA | library openness = closure progress; ramping shows OPEN lips first |
| sil threshold | x < 0.10 | resting lips |
| MAX_CONS_HOLD | 0.30 | over-long non-vowel decays to rest (closures exempt). Raised from 0.18 so longer sounds linger on the lips instead of being cut back mid-phone. |

## Compositor (render/compositor.py)

- **Raw single-frame picks** (SMOOTH=0). NEVER blend mouth interiors at runtime
  (ghosts teeth); granularity comes from the densified library.
- **50 fps output over 25 fps backing.** `FPS = 50`, `BACKING_FPS = 25`,
  `FRAME_REPEAT = 2`: each backing frame — and with it the head pose, blink, face box
  and mouth track — is HELD for `FRAME_REPEAT` output frames while lips and jaw update
  every frame. The hold lives in three places that must agree, or the head runs at
  double speed: `render/compositor.py` (`_pingpong(j // FRAME_REPEAT, N)`),
  `api/services/poseBins.js`, and `buildPlan` in `api/routes/renders.js`.
  Regenerating the backing/idle libraries at 50 fps would break this assumption.
- **Node hysteresis counts BACKING frames, not output frames.** The 0.5°/2-frame
  debounce below must only advance when the backing index advances; counting output
  frames halves it at 50 fps and makes pose-bin switching jumpy.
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
- A lips.json entry may set `"weld": false` (default true) to skip the weld entirely: flat/cartoon art has no lighting to transfer (the bunny sets it on every entry).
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
