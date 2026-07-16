"""Kokoro synthesis + exact per-phoneme timing from pred_dur.

Kokoro's duration predictor emits one integer frame count per phoneme character and the
vocoder renders exactly that many frames, so the timing below is exact by construction —
1 pred_dur frame = 600 samples = 25 ms at 24 kHz. See PRERENDERED_VIDEO_SETUP.md §5/§7.3.

Timestamps from the pipeline are chunk-relative; a running sample offset makes them
absolute across chunks.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

SR = 24000
FRAME_S = 600 / SR  # 25 ms per pred_dur frame


@dataclass
class Phone:
    ph: str        # single misaki phoneme character (may be space/punct → silence)
    start: float   # seconds, absolute in the concatenated audio
    end: float


_pipelines: dict = {}


def _pipeline(lang_code: str = "a"):
    if lang_code not in _pipelines:
        from kokoro import KPipeline

        _pipelines[lang_code] = KPipeline(lang_code=lang_code)
    return _pipelines[lang_code]


def synthesize_with_timeline(
    text: str, voice: str = "af_heart", lang_code: str = "a"
) -> tuple[np.ndarray, list[Phone]]:
    """Synthesize `text` and return (audio float32 @24kHz, per-phoneme timeline)."""
    pipe = _pipeline(lang_code)
    vocab = pipe.model.vocab

    chunks: list[np.ndarray] = []
    phones: list[Phone] = []
    offset = 0.0  # seconds of audio emitted by previous chunks

    for result in pipe(text, voice=voice):
        audio = result.audio
        if audio is None:
            continue
        audio_np = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
        pred_dur = getattr(result, "pred_dur", None)
        ps = result.phonemes or ""

        if pred_dur is None:
            # No duration info for this chunk (shouldn't happen on >=0.7.0) — emit
            # silence-typed filler so downstream still covers the audio.
            logger.warning("chunk without pred_dur (%r...) — filling with silence", ps[:30])
            phones.append(Phone(" ", offset, offset + len(audio_np) / SR))
            chunks.append(audio_np)
            offset += len(audio_np) / SR
            continue

        dur = pred_dur.detach().cpu().numpy().astype(np.int64)
        # The model builds input_ids from phoneme chars present in its vocab, wrapped in
        # BOS/EOS zeros — mirror that filtering exactly or the alignment is garbage.
        chars = [c for c in ps if c in vocab]
        if len(chars) + 2 != len(dur):
            raise RuntimeError(
                f"pred_dur misalignment: {len(chars)} vocab chars + 2 != {len(dur)} "
                f"(phonemes={ps!r})"
            )
        total_frames = int(dur.sum())
        if abs(total_frames * 600 - len(audio_np)) > 600:
            logger.warning(
                "pred_dur sum (%d frames = %d samples) != audio (%d samples)",
                total_frames, total_frames * 600, len(audio_np),
            )

        t = offset + float(dur[0]) * FRAME_S  # BOS padding precedes speech
        for c, d in zip(chars, dur[1:-1]):
            phones.append(Phone(c, t, t + float(d) * FRAME_S))
            t += float(d) * FRAME_S

        chunks.append(audio_np)
        offset += len(audio_np) / SR

    if not chunks:
        raise RuntimeError("Kokoro produced no audio")
    return np.concatenate(chunks), phones


def write_wav(audio: np.ndarray, path: str) -> None:
    import soundfile as sf

    sf.write(path, audio, SR)
