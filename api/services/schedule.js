/**
 * @fileoverview Phoneme timeline → per-video-frame (viseme, openness) schedule.
 * Line-for-line port of mouth-video-fixes/prototype/viseme_schedule.py at the locked
 * v36 stack. GOLDEN-TESTED against the Python original (test/golden) — any change
 * here must regenerate the vectors from the Python reference and pass equality.
 *
 * All math is plain IEEE-754 double ops in the same order as Python ⇒ bit-identical.
 */
import { MISAKI_TO_VISEME, SKIP, VOWELS, CLOSURES, CRITICAL, VISEMES } from './visemeMap.js';

// Output frame rate. The BACKING clips are 25 fps and that is fixed by the library, so
// at 50 the compositor holds each backing frame for FRAME_REPEAT output frames: the head
// and blinks still move at 25 while the lips and jaw update at 50.
export const BACKING_FPS = 25;
export const FPS = 50;
export const FRAME_REPEAT = FPS / BACKING_FPS;
// How far AHEAD of the audio the mouth is sampled (t = (j+0.5)/fps + LEAD_S), so a
// LARGER value moves the lips EARLIER. 0.180 was the v31 sweep pick (L10 + 0.08,
// measured vs wav2lip, residual 0); 0.206 was +26 ms by ear, then pulled back 20 ms to
// 0.186 because 0.206 ran fast, then +8 ms to 0.194 (net +14 ms over v31).
// Must stay in step with meadowbee viseme_schedule.py and the mouth-video-fixes
// prototype — test/schedule.test.js asserts this JS matches the Python bit-for-bit.
export const LEAD_S = 0.194;

// ── Lead jitter ──────────────────────────────────────────────────────────────────────
// A single fixed lead starts every sound exactly the same distance ahead of the audio,
// which is mechanically perfect and slightly inhuman. These add a ONE-SIDED offset on top
// of LEAD_S, so the effective lead per sound lands in [0.194, 0.195] at the defaults.
//   VISEME  fixed per viseme IDENTITY (ordering INVERTED from the raw hash, see leadJitter)
//   RANDOM  wobble per SEGMENT INSTANCE
// Ported from meadowbee viseme_schedule.py and must stay bit-identical to it: the u01
// mixer below is splitmix64, so it needs BigInt — Number would lose the low bits on the
// 64-bit multiplies and the two implementations would silently diverge.
// Tuning history: 0.002+0.002 was too much, the per-viseme ordering was then inverted, and
// 0.0005+0.0005 is the accepted value (ear-checked 2026-08-24).
// Set both to 0 for the old deterministic single-lead behaviour.
export const LEAD_JITTER_VISEME_S = 0.0005;
export const LEAD_JITTER_RANDOM_S = 0.0005;

const M64 = (1n << 64n) - 1n;

/** Deterministic [0,1) from a BigInt (splitmix64 finalizer). Matches Python `_u01`. */
function u01(n) {
  let x = n & M64;
  x = ((x ^ (x >> 30n)) * 0xBF58476D1CE4E5B9n) & M64;
  x = ((x ^ (x >> 27n)) * 0x94D049BB133111EBn) & M64;
  x ^= x >> 31n;
  return Number(x & 0xFFFFFFFFn) / 4294967296;
}

// Fixed per-viseme seed, resolved once. Stable VISEMES ordering gives each shape a
// repeatable seed without depending on string hashing.
const VISEME_SEED = new Map(
  VISEMES.map((v, i) => [v, BigInt(i) * 0x9E3779B1n + 0x165667B1n]),
);

const JITTER_CACHE = new Map();

/** One-sided lead offset in seconds: viseme-identity term + per-segment wobble. */
function leadJitter(viseme, segIndex) {
  const key = viseme + '|' + segIndex;
  const hit = JITTER_CACHE.get(key);
  if (hit !== undefined) return hit;
  const seed = VISEME_SEED.get(viseme) ?? 0n;
  const v = (1.0 - u01(seed)) * LEAD_JITTER_VISEME_S;
  const r = u01(seed ^ (BigInt(segIndex + 1) * 0x2545F4914F6CDD1Dn)) * LEAD_JITTER_RANDOM_S;
  const out = v + r;
  JITTER_CACHE.set(key, out);
  return out;
}
export const MIN_SEG_S = 0.040; // v32: near-full visemes (user pick; 0.02 fallback stop)
export const CHIN_SEG_S = 0.080; // v33: jaw warp runs on this calmer cull
export const RAMP_S = 0.060;

export const CAP_FULL_S = 0.07;
export const CAP_MID_S = 0.04;
export const CONSONANT_CAP = 0.75;
// Asymmetric EMA, per OUTPUT FRAME — so doubling the frame rate would halve both time
// constants and make the mouth twitchier. sqrt() keeps the 25 fps feel exactly: applying
// w=sqrt(w25) twice equals applying w25 once. Values shown are the 25 fps originals.
export const ATTACK_PREV = Math.sqrt(0.15) ** (BACKING_FPS / FPS * 2);   // 25fps: 0.15
export const RELEASE_PREV = Math.sqrt(0.65) ** (BACKING_FPS / FPS * 2);  // 25fps: 0.65
export const OPEN_SCALE = 0.40;
// A non-vowel past this decays to rest. Raised 0.18 -> 0.30 so LONGER sounds linger on
// the lips instead of being cut back to rest mid-phone. This is a deliberate feel change,
// independent of the frame-rate work above.
export const MAX_CONS_HOLD = 0.30;

/**
 * @typedef {{ph: string, start: number, end: number}} Phone
 * @typedef {{viseme: string, start: number, end: number}} Segment
 * @typedef {{viseme: string, openness: number}} FrameLip
 */

/**
 * @param {Phone[]} phones
 * @param {number|null} [minSegS]
 * @returns {Segment[]}
 */
export function phonesToSegments(phones, minSegS = null) {
  /** @type {Segment[]} */
  const segs = [];
  let carry = 0.0;

  const push = (v, s, e) => {
    if (segs.length && segs[segs.length - 1].viseme === v) {
      segs[segs.length - 1].end = e;
    } else {
      segs.push({ viseme: v, start: s, end: e });
    }
  };

  for (const p of phones) {
    if (SKIP.has(p.ph)) {
      carry += p.end - p.start;
      continue;
    }
    const start = p.start - carry;
    carry = 0.0;
    const v = MISAKI_TO_VISEME[p.ph];
    if (v === undefined) {
      push('sil', start, p.end);
    } else if (Array.isArray(v)) {
      const mid = (start + p.end) / 2;
      push(v[0], start, mid);
      push(v[1], mid, p.end);
    } else {
      push(v, start, p.end);
    }
  }

  // Cull sub-frame segments (thresh = MIN_SEG_S or the chin schedule's CHIN_SEG_S).
  const thresh = minSegS === null ? MIN_SEG_S : minSegS;
  /** @type {Segment[]} */
  const out = [];
  for (const s of segs) {
    const d = s.end - s.start;
    const keep = CRITICAL.has(s.viseme)
      || (VOWELS.has(s.viseme) && d >= 0.03)
      || d >= thresh;
    if (!keep && out.length) {
      out[out.length - 1].end = s.end;
    } else {
      out.push(s);
    }
  }
  /** @type {Segment[]} */
  const merged = [];
  for (const s of out) {
    if (merged.length && merged[merged.length - 1].viseme === s.viseme) {
      merged[merged.length - 1].end = s.end;
    } else {
      merged.push(s);
    }
  }
  return merged;
}

/** Raw articulation envelope 0..1: ramp in → hold → ramp out. */
function envelopeAt(seg, t) {
  const d = seg.end - seg.start;
  const ramp = Math.min(RAMP_S, d / 2);
  if (ramp <= 0) return 1.0;
  const into = t - seg.start;
  const left = seg.end - t;
  return Math.max(0.0, Math.min(1.0, into / ramp, left / ramp));
}

/** Max openness this segment may reach — duration undershoot + consonant cap. */
function segCap(seg) {
  const d = seg.end - seg.start;
  let cap = d >= CAP_FULL_S ? 1.0 : (d >= CAP_MID_S ? 0.85 : 0.65);
  if (!VOWELS.has(seg.viseme) && !CLOSURES.has(seg.viseme)) {
    cap = Math.min(cap, CONSONANT_CAP);
  }
  return cap;
}

/**
 * One FrameLip per output video frame (see the Python original for semantics:
 * closures snap 1.0, over-long consonants decay, asymmetric EMA, OPEN_SCALE).
 * @param {Segment[]} segs @param {number} nFrames
 * @returns {FrameLip[]}
 */
export function sampleFrames(segs, nFrames, fps = FPS, leadS = LEAD_S) {
  /** @type {Array<[string, number]>} */
  const raw = [];
  let si = 0;
  for (let j = 0; j < nFrames; j += 1) {
    const t = (j + 0.5) / fps + leadS;
    while (si < segs.length && segs[si].end <= t) si += 1;
    if (si >= segs.length || t < segs[si].start || segs[si].viseme === 'sil') {
      raw.push(['sil', 0.0]);
    } else if (CLOSURES.has(segs[si].viseme)) {
      raw.push([segs[si].viseme, 1.0]);
    } else if (!VOWELS.has(segs[si].viseme) && t > segs[si].start + MAX_CONS_HOLD) {
      raw.push(['sil', 0.0]);
    } else {
      const seg = segs[si];
      // Jitter shifts only where the ENVELOPE is sampled, not which segment was selected
      // above — so `si` stays monotonic and viseme identity is untouched.
      const tj = t + leadJitter(seg.viseme, si);
      raw.push([seg.viseme, envelopeAt(seg, tj) * segCap(seg)]);
    }
  }

  /** @type {FrameLip[]} */
  const out = [];
  let prevX = 0.0;
  for (const [viseme, x0] of raw) {
    let x = x0;
    if (CLOSURES.has(viseme)) {
      prevX = x;
      out.push({ viseme, openness: 1.0 });
      continue;
    }
    const w = x >= prevX ? ATTACK_PREV : RELEASE_PREV;
    x = (1 - w) * x + w * prevX;
    prevX = x;
    if (viseme === 'sil' || x < 0.10) {
      out.push({ viseme: 'sil', openness: 0.0 });
      continue;
    }
    out.push({ viseme, openness: x * OPEN_SCALE });
  }
  return out;
}

/**
 * @param {Phone[]} phones @param {number} audioSeconds
 * @returns {{schedule: FrameLip[], chinSchedule: FrameLip[], nFrames: number}}
 */
export function buildSchedules(phones, audioSeconds, fps = FPS, leadS = LEAD_S) {
  const n = Math.max(1, Math.ceil(audioSeconds * fps));
  const schedule = sampleFrames(phonesToSegments(phones), n, fps, leadS);
  const chinSchedule = sampleFrames(phonesToSegments(phones, CHIN_SEG_S), n, fps, leadS);
  return { schedule, chinSchedule, nFrames: n };
}

/**
 * Alternative front door: a pre-mapped viseme track (non-misaki audio services).
 * @param {Array<{v: string, start: number, end: number}>} visemes
 */
export function visemesToSegments(visemes, minSegS = null) {
  // Normalize to Phone-shaped input where ph already IS a viseme: reuse the cull/merge
  // by building segments directly (no mapping, no diphthong split).
  const phones = visemes.map((x) => ({ ph: null, start: x.start, end: x.end, v: x.v }));
  /** @type {Segment[]} */
  const segs = [];
  for (const p of phones) {
    const v = p.v;
    if (segs.length && segs[segs.length - 1].viseme === v) {
      segs[segs.length - 1].end = p.end;
    } else {
      segs.push({ viseme: v, start: p.start, end: p.end });
    }
  }
  const thresh = minSegS === null ? MIN_SEG_S : minSegS;
  const out = [];
  for (const s of segs) {
    const d = s.end - s.start;
    const keep = CRITICAL.has(s.viseme)
      || (VOWELS.has(s.viseme) && d >= 0.03)
      || d >= thresh;
    if (!keep && out.length) out[out.length - 1].end = s.end;
    else out.push(s);
  }
  const merged = [];
  for (const s of out) {
    if (merged.length && merged[merged.length - 1].viseme === s.viseme) merged[merged.length - 1].end = s.end;
    else merged.push(s);
  }
  return merged;
}
