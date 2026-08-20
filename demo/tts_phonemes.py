"""Kokoro TTS + exact phoneme timeline for the demo driver (`demo/say.mjs`).

djeeni does not synthesize speech (docs/AUDIO_SEAM.md) — it wants
`{audio, phonemes[], durationS}`. This is the offline stand-in for the audio
service: the same `prototype.phoneme_timeline` the golden fixtures are cut from
(test/golden/generate_golden.py), so demo audio is bit-identical in shape to what
the seam contract promises.

    python demo/tts_phonemes.py --in sentences.json --outdir <dir>

`--in` is `{"sentences": ["...", "..."], "voice": "af_heart", "langCode": "a"}`.
Writes `<dir>/NN.wav` + `<dir>/NN.phones.json` per sentence, and prints one JSON
line per sentence to stdout for the driver.

Needs the mouth-video-fixes venv (Kokoro). CPU is fine — a sentence takes a few
seconds. See docs/DEMO_VIDEOS.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DJEENI = Path(__file__).resolve().parents[1]
PROTO = DJEENI.parent / "mouth-video-fixes"
sys.path.insert(0, str(PROTO))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="sentences JSON")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    spec = json.loads(Path(args.inp).read_text(encoding="utf-8"))
    sentences = spec["sentences"]
    voice = spec.get("voice") or "af_heart"
    lang_code = spec.get("langCode") or "a"

    from prototype.phoneme_timeline import SR, synthesize_with_timeline, write_wav

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for i, text in enumerate(sentences):
        audio, phones = synthesize_with_timeline(text, voice=voice, lang_code=lang_code)
        stem = f"{i:02d}"
        wav_path = outdir / f"{stem}.wav"
        write_wav(audio, str(wav_path))
        dur = len(audio) / SR
        phones_path = outdir / f"{stem}.phones.json"
        phones_path.write_text(json.dumps({
            "schemaVersion": 1,
            "text": text,
            "durationS": dur,
            "phonemes": [{"ph": p.ph, "start": p.start, "end": p.end} for p in phones],
        }, ensure_ascii=False), encoding="utf-8")
        # Sentinel prefix: Kokoro/HF write their own chatter to stdout, so the driver
        # cannot just JSON.parse every line.
        print("@@CLIP@@ " + json.dumps({
            "index": i, "wav": str(wav_path), "phones": str(phones_path),
            "durationS": dur, "nPhones": len(phones),
        }), flush=True)


if __name__ == "__main__":
    main()
