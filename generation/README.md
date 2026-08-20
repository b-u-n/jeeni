# generation/ — offline avatar-library workflow (GPU box)

Everything here runs OFFLINE on a GPU machine; nothing in this folder ships to the
runtime. Vendored from `mouth-video-fixes/prototype` (lip pipeline, v36 recipe) and
`meadowbee-interviews/backend` (backing-library generators — that repo stays
READ-ONLY; `pipeline/mb.py` imports it in place).

**Read first:** `../docs/PIPELINE_INVARIANTS.md` and mouth-video-fixes `LESSONS.md`
(the v1→v37 failure history — required before changing harvest/schedule/composite
logic). The teeth-cutting recipe is FROZEN.

## Environment

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
bash setup_sadtalker.sh          # SadTalker + meadowbee's 4-hook patch (resumable)
```

GPU sequencing rule (dev box): NEVER run Kokoro and SadTalker simultaneously —
synthesize all exemplars first, free Kokoro, then render (crashed the machine once).
Work dirs default under `~/.mouth-video-fixes` (`MOUTH_WORK_DIR` overrides).

## New avatar, end to end

1. **Source still** → `pipeline/avatar_src.py` (canonical derived still; LIP_SOURCE
   env selects an alternate high-res source).
2. **Backing libraries** (`backing/`): `_measure_angles.py` → angle table;
   `_gen_library*.py` → talking library (clips.json graph + mp4s);
   `_gen_idle_*.py` → idle library; `_blink.py`/`_blink_qc.py`; `_cache_boxes.py`
   → `.boxes.npy` sidecars. Regenerate WITHOUT the baked degrade (frontend owns look).
3. **Mouth-track sidecars**: `pipeline/mouth_track.py` (FAN landmarks; upper-lip
   anchor 50-52 — aperture-invariant, do not change) per backing clip.
4. **Lip library** (`pipeline/`): `render_lips_sadtalker.py` per node (pose-locked
   SadTalker renders, landmark-aperture harvest, resumable per-node merge saves;
   render ALL graph-reachable nodes — completeness is per-FRAME pose visits) →
   `densify_lips.py` (flow-morph interstitials; `LIPS_N_BETWEEN`, default 3, with
   per-group resume). **Densify only interpolates BETWEEN harvested rungs — it cannot
   add shapes.** businesswoman55's ladder is ~90% degenerate (77 rungs carrying ~7.6
   distinct apertures), so raising `LIPS_N_BETWEEN` on it produces more identical
   frames and no measurable smoothness gain (measured at 8x: no change, 11 GB pack).
   Check a ladder with `test/ladder_check.py` — distinct shapes, max adjacent step, and
   peak-aperture parity against a reference library — BEFORE spending render time → `reduce_teeth.py` +
   `normalize_teeth.py` (frozen recipe) → QC: `_probe_articulation.py sheets`.
5. **Exemplar audio** for the renders comes from Kokoro via
   `pipeline/phoneme_timeline.py` (the only place Kokoro exists in djeeni).
6. **Publish**: `python -m generation.publish <avatar> <backing_dir> <lips_dir> <vN>`
   — validates (node × viseme) coverage (refuses gaps), builds `lips.pack` +
   atlases + `tracks.json`, uploads the versioned GCS prefix, bumps
   `avatars/index.json`. `--dry-run` to stage without uploading.

## Licensing (why this pipeline exists)

Wav2Lip is non-commercial — it must never ship; the runtime has zero GAN. SadTalker
(lip renders) and Kokoro/misaki (exemplars) are commercial-OK; MuseTalk was verified
commercial-safe (MIT + open weights) if ever needed as an alternate lip engine, with
two gray preprocessing checkpoints (S3FD, CelebAMask-HQ BiSeNet) that would need
permissive replacements.
