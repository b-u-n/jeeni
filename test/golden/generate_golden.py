"""Generate golden test vectors from the Python reference implementation
(mouth-video-fixes prototype). Run from the djeeni repo root on the dev box:

    python test/golden/generate_golden.py

Produces:
    test/fixtures/sample.wav          - Kokoro audio for the standard sentence
    test/fixtures/sample.phones.json  - the phoneme timeline (the audio-seam contract)
    shared/schema/golden/schedule.json      - expected per-frame (viseme, openness)
    shared/schema/golden/chin_schedule.json - expected chin-schedule frames

The JS port (api/services/schedule.js) must reproduce these exactly (CI gate).
Requires the mouth-video-fixes venv (Kokoro). Only needed when the schedule
algorithm or the fixture sentence changes.
"""
import json
import math
import sys
from pathlib import Path

DJEENI = Path(__file__).resolve().parents[2]
PROTO = DJEENI.parent / "mouth-video-fixes"
sys.path.insert(0, str(PROTO))

TEXT = "Hi, thanks for joining. Let's talk about your experience with distributed systems."


def main() -> None:
    from prototype.phoneme_timeline import SR, synthesize_with_timeline, write_wav
    from prototype import viseme_schedule as vs

    audio, phones = synthesize_with_timeline(TEXT)
    fixtures = DJEENI / "test" / "fixtures"
    golden = DJEENI / "shared" / "schema" / "golden"
    fixtures.mkdir(parents=True, exist_ok=True)
    golden.mkdir(parents=True, exist_ok=True)

    write_wav(audio, str(fixtures / "sample.wav"))
    dur = len(audio) / SR
    (fixtures / "sample.phones.json").write_text(json.dumps({
        "schemaVersion": 1,
        "text": TEXT,
        "durationS": dur,
        "phonemes": [{"ph": p.ph, "start": p.start, "end": p.end} for p in phones],
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    # The prototype is the frozen v36 reference and still carries the 25 fps constants;
    # the runtime was retuned, so override them here or the vectors would describe a
    # different schedule than the JS and parity would fail for the wrong reason.
    # ATTACK/RELEASE/MAX_CONS_HOLD are read as module globals at call time so assigning
    # them works — but `fps` is a DEFAULT ARGUMENT bound at import, so it must be passed
    # explicitly. Keep every value in step with api/services/schedule.js.
    FPS = 50
    LEAD_S = 0.194
    vs.ATTACK_PREV = math.sqrt(0.15)     # 25fps 0.15, sqrt keeps the feel at 2x rate
    vs.RELEASE_PREV = math.sqrt(0.65)    # 25fps 0.65
    vs.MAX_CONS_HOLD = 0.30              # was 0.18 — longer sounds linger
    # Lead jitter: the prototype defaults these OFF (it is the frozen v36 reference), the
    # runtimes ship them on, so set them here or the vectors would describe an unjittered
    # schedule and parity would fail for the wrong reason.
    vs.LEAD_JITTER_VISEME_S = 0.0005
    vs.LEAD_JITTER_RANDOM_S = 0.0005

    n = max(1, math.ceil(dur * FPS))
    sched = vs.sample_frames(vs.phones_to_segments(phones), n, fps=FPS, lead_s=LEAD_S)
    chin = vs.sample_frames(vs.phones_to_segments(phones, min_seg_s=vs.CHIN_SEG_S), n,
                            fps=FPS, lead_s=LEAD_S)
    for name, s in (("schedule.json", sched), ("chin_schedule.json", chin)):
        (golden / name).write_text(json.dumps(
            [{"viseme": f.viseme, "openness": f.openness} for f in s],
            ensure_ascii=False), encoding="utf-8")
    print(f"golden: {n} frames, {len(phones)} phones, {dur:.3f}s -> {golden}")


if __name__ == "__main__":
    main()
