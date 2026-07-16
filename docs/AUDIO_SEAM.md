# The audio seam — djeeni's input contract (schemaVersion 1)

djeeni does NOT synthesize speech. The audio service (designed separately) supplies
per request:

```jsonc
{
  "avatar": "businesswoman55",
  "audio": { "b64": "<wav bytes>" },        // or {"url": "https://..."} — wav, any rate
  "phonemes": [                              // misaki single-char phonemes, seconds
    {"ph": "h", "start": 0.05, "end": 0.10},
    {"ph": "ˈ", "start": 0.10, "end": 0.10}, // stress/length marks allowed (folded)
    ...
  ],
  "durationS": 5.40,                         // must match the wav length (±50ms)
  "intensity": 5,                            // 0-11 head-motion level
  "seed": 7,                                 // optional; default derived from content hash
  "startNode": null                          // head-pose continuity across sentences
}
```

- `phonemes` = exactly the Kokoro `pred_dur` timeline shape (misaki chars, absolute
  seconds; 1 Kokoro frame = 600 samples = 25ms @ 24kHz). The executable spec is the
  fixture pair `test/fixtures/sample.wav` + `sample.phones.json`.
- **Alternative input**: `visemes: [{"v": "aa", "start": ..., "end": ...}]` — a
  pre-mapped Oculus-15 viseme track for audio services that don't speak misaki. The
  misaki→viseme table lives in `api/services/visemeMap.js`.
- djeeni never inspects `text` (optional metadata for logging only).
- Response headers carry `X-Djeeni-End-Node` — pass it back as `startNode` on the next
  sentence for continuous head motion.

Generating a fixture (needs the mouth-video-fixes venv / Kokoro, offline only):
`python test/golden/generate_golden.py`
