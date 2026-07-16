"""Phoneme timeline → per-video-frame (viseme, openness) schedule.

Implements PRERENDERED_VIDEO_SETUP.md §7.2/§7.4: misaki→Oculus-15 mapping, merge
duplicates, cull sub-frame tongue-only shapes, ~40 ms lead, and an articulation
envelope (ramp in → hold → ramp out) sampled at the video fps.
"""
from __future__ import annotations

from dataclasses import dataclass

from .phoneme_timeline import Phone

FPS = 25
LEAD_S = 0.180          # was 0.100 (sweep pick L10); +0.08 from the measured wav2lip A/B:
                        # v30's aperture curve ran ~2 frames BEHIND wav2lip's audio-locked
                        # mouth (cross-corr lag -1..-4 across halves, both schedules) —
                        # the release-heavy EMA smears peaks late; extra lead cancels it
MIN_SEG_S = 0.040       # v32 (user): full-viseme pass (cull off) was too much — motormouth
                        # protection back, but at 40ms instead of the old 80ms (user picked
                        # 0.04 to start; 0.02 is the next stop if still too tame)
CHIN_SEG_S = 0.080      # v33 (user): the CHIN animates on a calmer schedule than the
                        # lips — jaw warp driven by an 80ms-cull schedule while the mouth
                        # runs the 40ms one (a real jaw can't flap at viseme rate)
OPENNESS_STEPS = (0.25, 0.5, 0.75, 1.0)
RAMP_S = 0.060          # articulation ramp in/out length (capped at half the segment)

# Articulation undershoot (co-articulation): a phone only reaches full openness if the
# mouth has time to get there. Short phones peak lower — this is what keeps running
# speech from looking like a flapping full-open/full-shut motormouth.
CAP_FULL_S = 0.07       # >= this duration → may reach 1.0
CAP_MID_S = 0.04        # >= this → 0.85; below → 0.65
CONSONANT_CAP = 0.75    # non-vowel shapes never gape (tongue does the work, not lips)
VOWELS = {"aa", "E", "I", "O", "U"}
# Closure visemes: openness in the LIBRARY means closure progress (o100 = lips sealed).
# The envelope ramp must NOT apply — approaching an m/b/p through the ramp would show
# the OPEN-lip frames first (that bug shipped in v5). Closures snap to 1.0 for the
# whole segment; the compositor's temporal EMA supplies the softening.
CLOSURES = {"PP"}
# Asymmetric smoothing: mouths OPEN fast and CLOSE slower. A symmetric EMA lagged the
# articulation ~1.5 frames behind the audio (visible desync); fast attack fixes that
# while slow release still prevents flutter.
ATTACK_PREV = 0.15      # prev-frame weight while openness is rising (fast = sync)
RELEASE_PREV = 0.65     # LOCKED from timing sweep (a15r65 L10): lingering release
OPEN_SCALE = 0.40       # LOCKED by user from sweep-3 (tile o40 w112)

VISEMES = ("sil", "PP", "FF", "TH", "DD", "kk", "CH", "SS", "nn", "RR",
           "aa", "E", "I", "O", "U")

# Lip-critical shapes we never cull: closures/labiodentals + rounded vowels + CH
# (ʤ/ʧ protrusion — culling it made "joining" collapse into a flat I hold).
CRITICAL = {"PP", "FF", "U", "O", "CH"}
MAX_CONS_HOLD = 0.18    # consonants can't freeze the mouth: pre-pause lengthening gave
                        # ŋ a 0.38s hold; after this long a non-vowel decays to rest
                        # (closures exempt — a long "mm" should stay sealed)
# Tongue-dominated shapes that may inherit the neighboring lip shape when short (JALI).
TONGUE_ONLY = {"DD", "nn", "SS", "TH", "kk"}

# misaki phoneme char → viseme, or a (viseme, viseme) pair for split diphthongs.
# NOTE the namespace collision: misaki phoneme 'I' is the aI diphthong; viseme 'I' is
# the i/I mouth shape. Keys are misaki, values are visemes.
MISAKI_TO_VISEME: dict[str, object] = {
    # consonants
    "p": "PP", "b": "PP", "m": "PP",
    "f": "FF", "v": "FF",
    "θ": "TH", "ð": "TH",
    "t": "DD", "d": "DD", "ɾ": "DD", "T": "DD",  # T = misaki's flapped t ("distribuTed")
    "k": "kk", "ɡ": "kk", "ŋ": "kk", "h": "kk",
    "ʧ": "CH", "ʤ": "CH", "ʃ": "CH", "ʒ": "CH",
    "s": "SS", "z": "SS",
    "n": "nn", "l": "nn",
    "ɹ": "RR",
    # vowels
    "ɑ": "aa", "ʌ": "aa", "æ": "aa", "a": "aa", "ɒ": "aa",
    "ɛ": "E", "ɜ": "E", "ə": "E", "ᵊ": "E",
    "ɪ": "I", "i": "I", "ᵻ": "I", "j": "I",
    "ɔ": "O",
    "u": "U", "ʊ": "U", "w": "U",
    # diphthongs (single misaki chars) → split 50/50
    "A": ("E", "I"),    # eɪ
    "I": ("aa", "I"),   # aɪ
    "W": ("aa", "U"),   # aʊ
    "Y": ("O", "I"),    # ɔɪ
    "O": ("O", "U"),    # oʊ (US)
    "Q": ("E", "U"),    # əʊ (GB)
}
SKIP = {"ˈ", "ˌ", "ː"}  # stress/length marks: fold duration into the next phone


@dataclass
class Segment:
    viseme: str
    start: float
    end: float


@dataclass
class FrameLip:
    viseme: str          # "sil" → the resting-lips frame
    openness: float      # CONTINUOUS 0..1 articulation amount ("partial viseme");
                         # the library lookup picks the nearest available level


def phones_to_segments(phones: list[Phone],
                       min_seg_s: float | None = None) -> list[Segment]:
    segs: list[Segment] = []
    carry = 0.0  # duration folded forward from skipped stress marks

    def push(v: str, s: float, e: float) -> None:
        if segs and segs[-1].viseme == v:      # merge consecutive identical visemes
            segs[-1].end = e
        else:
            segs.append(Segment(v, s, e))

    for p in phones:
        if p.ph in SKIP:
            carry += p.end - p.start
            continue
        start = p.start - carry
        carry = 0.0
        v = MISAKI_TO_VISEME.get(p.ph)
        if v is None:                          # space / punctuation / unknown → silence
            push("sil", start, p.end)
        elif isinstance(v, tuple):             # diphthong: two targets, 50/50
            mid = (start + p.end) / 2
            push(v[0], start, mid)
            push(v[1], mid, p.end)
        else:
            push(v, start, p.end)

    # Cull sub-frame segments (v32: MIN_SEG_S dropped 0.08 → 0.04 — the full-viseme
    # pass with no cull was "too much"; this keeps near-full viseme coverage while
    # dissolving only truly sub-frame shapes). Lip-critical ones always survive;
    # vowels ≥0.03s survive too (syllable nuclei — culling them deletes visible
    # syllables from fast words). min_seg_s overrides the default (the chin schedule
    # passes CHIN_SEG_S here).
    thresh = MIN_SEG_S if min_seg_s is None else min_seg_s
    out: list[Segment] = []
    for s in segs:
        d = s.end - s.start
        keep = (s.viseme in CRITICAL
                or (s.viseme in VOWELS and d >= 0.03)
                or d >= thresh)
        if not keep and out:
            out[-1].end = s.end
        else:
            out.append(s)
    # Re-merge any duplicates the cull created.
    merged: list[Segment] = []
    for s in out:
        if merged and merged[-1].viseme == s.viseme:
            merged[-1].end = s.end
        else:
            merged.append(s)
    return merged


def _envelope_at(seg: Segment, t: float) -> float:
    """Raw articulation envelope 0..1: ramp in → hold → ramp out. Continuous."""
    d = seg.end - seg.start
    ramp = min(RAMP_S, d / 2)
    if ramp <= 0:
        return 1.0
    into = t - seg.start
    left = seg.end - t
    return max(0.0, min(1.0, into / ramp, left / ramp))


def _seg_cap(seg: Segment) -> float:
    """Max openness this segment may reach — duration undershoot + consonant cap."""
    d = seg.end - seg.start
    cap = 1.0 if d >= CAP_FULL_S else (0.85 if d >= CAP_MID_S else 0.65)
    if seg.viseme not in VOWELS and seg.viseme not in CLOSURES:
        cap = min(cap, CONSONANT_CAP)
    return cap


def sample_frames(segs: list[Segment], n_frames: int, fps: int = FPS,
                  lead_s: float = LEAD_S) -> list[FrameLip]:
    """One FrameLip per output video frame. Frame j shows the viseme active at the
    frame's midpoint shifted `lead_s` into the future (lips move before the sound).
    Continuous openness (envelope × undershoot cap) is EMA-smoothed across frames,
    then quantized to the NEAREST ladder step."""
    raw: list[tuple[str, float]] = []
    si = 0
    for j in range(n_frames):
        t = (j + 0.5) / fps + lead_s
        while si < len(segs) and segs[si].end <= t:
            si += 1
        if si >= len(segs) or t < segs[si].start or segs[si].viseme == "sil":
            raw.append(("sil", 0.0))
        elif segs[si].viseme in CLOSURES:
            raw.append((segs[si].viseme, 1.0))   # closures snap shut, no ramp
        elif (segs[si].viseme not in VOWELS
              and t > segs[si].start + MAX_CONS_HOLD):
            raw.append(("sil", 0.0))             # over-long consonant → decay to rest
        else:
            seg = segs[si]
            raw.append((seg.viseme, _envelope_at(seg, t) * _seg_cap(seg)))

    out: list[FrameLip] = []
    prev_x = 0.0
    for viseme, x in raw:
        if viseme in CLOSURES:               # don't smooth a lip seal into half-open
            prev_x = x
            out.append(FrameLip(viseme, 1.0))
            continue
        w = ATTACK_PREV if x >= prev_x else RELEASE_PREV
        x = (1 - w) * x + w * prev_x
        prev_x = x
        if viseme == "sil" or x < 0.10:
            out.append(FrameLip("sil", 0.0))
            continue
        out.append(FrameLip(viseme, x * OPEN_SCALE))   # library resolves the level
        # (an x^0.85 openness gamma was tried for the jaw and REVERTED: combined with
        # the render boost + chin warp it overshot — the chin warp alone carries the
        # visible jaw at the user's grid-pick motion numbers)
    return out


def build_schedule(phones: list[Phone], audio_seconds: float,
                   fps: int = FPS, min_seg_s: float | None = None) -> list[FrameLip]:
    """text-timeline → per-frame lip schedule covering ceil(audio_seconds * fps) frames
    (mirrors the mel-chunk frame count the wav2lip path produced)."""
    import math

    segs = phones_to_segments(phones, min_seg_s=min_seg_s)
    n = max(1, math.ceil(audio_seconds * fps))
    return sample_frames(segs, n, fps=fps)
