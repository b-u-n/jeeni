# Worklog — 50 fps, renderScale, and a library rebuild that didn't work

**2026-08-14 → 2026-08-19.** Spans `djeeni` and `meadowbee-interviews`. Dated history,
not current documentation — the invariants live in `docs/PIPELINE_INVARIANTS.md`.

## Shipped

**Output is 50 fps** (`FPS`/`BACKING_FPS`/`FRAME_REPEAT` in `api/services/schedule.js`).
Backing clips stay 25 fps and are held for `FRAME_REPEAT` output frames, so head motion
and blinks still run at 25 while lips and jaw update at 50. The hold is applied in three
places that must agree: `render/compositor.py`, `api/services/poseBins.js`, and
`buildPlan` in `api/routes/renders.js`. Measured: per-frame mouth delta 1.037 → 0.567.

**EMA compensated for the rate change.** `ATTACK_PREV`/`RELEASE_PREV` are `sqrt()` of the
25 fps values. Applying `sqrt(w)` twice equals applying `w` once, so doubling the frame
rate no longer halves the time constants. Without this the mouth gets twitchier.

**Timing retuned by ear.** `LEAD_S` 0.180 → 0.206 → 0.186 → **0.194** (net +14 ms).
`MAX_CONS_HOLD` 0.18 → **0.30**, so longer sounds linger instead of decaying to rest
mid-phone.

**`renderScale`** + `DJEENI_RENDER_SCALE`, applied UPSTREAM of the composite (unlike
`degrade`, which scales in ffmpeg after full-price compositing). Default 1.0 because the
shrink now lives in the library. It COMPOUNDS with the 128 px library — 0.5 renders 64×64.

**`pack_library` streams to disk.** Was ~4.4 GB peak for an 80k-entry library (every
decoded image plus the whole blob in memory); now one image at a time. Proven
byte-identical by sha256 against the shipped pack.

**`pick()` indexed** by `(node, viseme)` — was scanning ~13k keys twice per frame, 20% of
the composite leg. Order-identical candidate lists, so pixels are unchanged by
construction (`test/pick_equiv.py`).

**Client decodes with WebCodecs** via our own MP4 demuxer (`clients/web-compositor/`),
replacing a `<video>`-seek capture that was ±1 frame — enough to put the mouth on the
wrong head pose. Gated against ffprobe by `test/mp4demux.test.js`.

**In meadowbee** (branch `perf/lips-128-native`, NOT yet pushed): 128 px native rendering,
the `pick()` index, phoneme overrides at the G2P lexicon level, and the lead knob.

## Introduced and fixed

**The 50 fps change silently halved the node hysteresis.** `nodeTrack` loops per OUTPUT
frame, so `candRun >= 2` — the documented "0.5°/2-frame" debounce — began confirming after
1 backing frame. Jumpier pose-bin switching, adjacent to the pale-lips / node-fallback bug
class. Fixed by advancing the hysteresis only when the backing index advances, verified
identical to the original algorithm expanded by `FRAME_REPEAT`. The same bug exists in
meadowbee's `composite.py` `_node_for` and must be fixed as part of that port.

## Didn't work

**The lip-library harvest rebuild.** Goal was more distinct mouth shapes; the ladder is
~90% degenerate (77 rungs carrying ~7.6 distinct apertures), so densifying interpolates
between frames that are already identical. Pooling every phoneme occurrence instead of the
single best window raised distinct shapes 4.1 → 13.2 per ladder — but **broke
articulation**: rendered mouth opening fell to 0.776 of the reference and the ladder
barely moved end to end. Cause was almost certainly the pixel-continuity tie-break I added
to prevent a "slideshow" of unrelated mouth interiors; it biased every rung toward the
previous one and flattened the range. Reverted to the committed process.

Also learned the hard way: the single-window harvest was a deliberate decision with a
comment explaining it, and `home_still_and_box` derives its crop box from `.boxes.npy` —
so after the 128 px library landed, a rebuild would silently harvest at half resolution.

**`densify_lips` at 8×** (`LIPS_N_BETWEEN=24`, 79,980 entries, 11 GB pack). Articulation
preserved, **no measurable smoothness gain** — frame-to-frame delta 1.043 → 1.037, spikes
73 → 79. Confirms the degeneracy analysis: more in-betweens between identical endpoints
produce more identical frames. The knob is worth keeping; the 8× library is not.

**`render/pack_frames.py`** — an mmap'd store of every decoded backing frame. Eliminates
decode entirely (57.8 ms → 0.2 ms) but costs **+106 ms inside the composite loop** from
page-cache pressure, and degrades further under repetition. Net loss on this box. Kept,
env-gated OFF; may pay off on a dedicated render node with real headroom.

**`ab_compare`'s pixel gate** was already failing before any of this work (avg 0.977,
worst 1.382, deterministic, `fallbacks=0`). Ruled out: backing source (bit-identical) and
encoder settings (identical). Cause still undiagnosed. Gate is advisory; frame count,
node fallbacks, and catastrophic divergence still hard-fail. The harness also needed
repair after the 128 px change (hardcoded 256 assemble) and is now pinned to
`FRAME_REPEAT=1`, since the prototype is a frozen 25 fps reference.

## Measured numbers worth keeping

| | before | after |
|---|---|---|
| composite leg, warm (135 frames) | 335 ms | ~215 ms after the `pick()` index |
| end-to-end render, 20 s of speech | 3166 ms | 612 ms (128 px library) |
| per-frame mouth delta | 1.037 | 0.567 (50 fps) |
| ladder distinct shapes / rungs | 7.6 / 77 | unchanged — this is the real ceiling |

Also: OpenCV threading HELPS here (`setNumThreads(1)` measured **1.66× slower**), the
concat step is already an optimal `-c copy` stream copy, and TTS model load — not
compositing — dominated the demo path.

## Disk ledger (`C:\Users\bun\.mouth-video-fixes\avatar_lips\`)

| build | size | disposition |
|---|---|---|
| `businesswoman55` | 1.9 G | LIVE |
| `businesswoman55_8x` | 11 G | delete — null result, recorded above |
| `businesswoman55_256` | 3.7 G | KEEP until post-deploy soak; `config.js` calls it the archived 256 original |
| `businesswoman55_256.nocap` | 128 M | delete |
| `_160`, `.v20teeth`, `_r152` | ~1.2 G | triage |

## Open

- `ab_compare` divergence undiagnosed (baseline now 2.882 at 128 px).
- `RENDER_INFLIGHT` (16 on the endpoint) predates the cost changes — re-run `find_c.py`.
- `LIPS_LEAD_S` may carry a stale override on the RunPod console; it beats the default.
- **djeeni has no git remote.** The working tree was the only copy of this work.
