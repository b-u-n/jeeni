# Making example videos

The standing procedure for turning a line of interviewer dialogue into a talking-avatar
mp4 — for demos, sales decks, prompt/voice review, or eyeballing a library change.

It lives **here** (not in `meadowbee` or `video-avatars`) because djeeni is the thing that
renders, and this is just the audio seam (`docs/AUDIO_SEAM.md`) driven from a script
instead of from the control plane. The two neighbours only lend pieces: `mouth-video-fixes`
lends the Kokoro venv, `meadowbee/node` lends the chunking rule.

```
demo/say.mjs          the driver — split → TTS → render → concat
demo/tts_phonemes.py  Kokoro TTS + phoneme timeline (the stand-in audio service)
demo/out/<name>/      output (gitignored by the repo-wide `out/` rule)
```

## Prerequisites

| Need | Where |
|---|---|
| djeeni running on `:5656` with local libraries | `.env` — `DJEENI_BACKING_DIR`, `DJEENI_LIPS_DIR`, `DJEENI_MOUTH_CACHE` |
| a Kokoro Python env | `C:\Users\bun\.venvs\mouth-video-fixes` (`DJEENI_PYTHON`) |
| `E:\git\mouth-video-fixes` checked out next to this repo | `demo/tts_phonemes.py` imports `prototype.phoneme_timeline` from it |
| `ffmpeg` on PATH | concat only |

## Run it

```bash
cd E:/git/djeeni
node api/bootstrap.js &                 # or: npm run dev  — wait for /health/ready

node demo/say.mjs --out demo/out/forager --text \
  "I see on your résumé that you were a forager. It says you saved the whole hive from a food shortage."
```

Output: `NN.mp4` per sentence, a concatenated `reply.mp4`, `NN.phones.json` (the exact
seam payload that was sent), and `manifest.json` recording the text, avatar, voice,
intensity, seed, and the `startNode → endNode` path each chunk took.

```
--text "…" | --file <path>     the line to speak (required)
--out <dir>                    default demo/out/<slug of text>
--avatar businesswoman55       must have a local backing + lips library
--voice af_heart               Kokoro voice; matches the worker's KOKORO_VOICE
--intensity 1                  0–11 head motion. 1 = what the live interview sends
--seed <n>                     omit → djeeni derives it from the content hash (deterministic)
--single                       free-tier shape: whole reply as ONE render, no split
--keep-wav                     keep the synthesized wavs (deleted by default)
```

## What it reproduces from production, and what it skips

The point of the demo is that it is the *same path*, so a demo video is evidence about prod.

| Stage | Prod | Demo |
|---|---|---|
| interviewer's line | LLM turn against the persona stack (`meadowbee/node/prompts/`) | **skipped** — you supply the text |
| sentence split | `websockets/interview.js :: splitForRender()`, per sentence on paid, whole reply on free | `splitForRender()` in `say.mjs`, a verbatim port; `--single` = the free shape |
| TTS + phonemes | the worker's Kokoro leg → `pred_dur` timeline | `demo/tts_phonemes.py`, same `prototype.phoneme_timeline` the goldens come from |
| render | worker → djeeni `POST /v1/renders` | identical call, `mode=full` |
| head continuity | `endNode` → next chunk's `startNode` (`streamSpokenReply`) | `X-Djeeni-End-Node` → next `startNode` |
| playback | browser plays the chunks back to back | `ffmpeg -c copy` concat into `reply.mp4` |

Two prod behaviours are deliberately absent: **idle sync** (prod seeds `startNode` from the
idle clip on screen via `nearestTalkingNode`; the demo always starts at node 0, since there
is no idle stream), and **streaming** (`mode=stream` exists but a demo wants a file).

## Gotchas

- **Spell it `résumé`.** misaki gives plain `resume` the verb reading `ɹəzˈum` ("re-ZOOM").
  With the accents it phonemizes `ɹˈɛzumˌA`. Check any suspect word by reading the
  `ph` string out of `NN.phones.json` before you ship a clip.
- **256×256** is the library's native size, not a demo downscale — `businesswoman55`'s
  backing clips are 256×256 @ 25 fps.
- Kokoro and the HF hub print chatter on **stdout**, so `tts_phonemes.py` marks its own
  lines with an `@@CLIP@@` sentinel. Don't remove it.
- The concat is `-c copy` — it only works because every chunk comes out of the same djeeni
  encoder settings. If you mix renders from different builds, re-encode instead.
- First run pays a Kokoro model load (~20 s); after that a sentence renders in well under
  a second on this box. TTS, not compositing, is the slow leg.

## The checked-in examples

Rendered from the interviewer line about the forager bee (2026-08-03, `businesswoman55`,
`af_heart`):

| `demo/out/` | Shape | Result |
|---|---|---|
| `forager/` | paid tier — 4 chunks, node-chained | `reply.mp4`, 16.7 s |
| `forager-single/` | free tier — one render | `00.mp4`, 15.9 s |
| `forager-i5/` | paid tier at `--intensity 5` | `reply.mp4`, 16.7 s |

They are gitignored — regenerate with the commands above.
