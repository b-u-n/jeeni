/**
 * @fileoverview Phoneme timeline → per-video-frame (viseme, openness) schedule.
 * Line-for-line port of mouth-video-fixes/prototype/viseme_schedule.py at the locked
 * v36 stack. GOLDEN-TESTED against the Python original (test/golden) — any change
 * here must regenerate the vectors from the Python reference and pass equality.
 *
 * All math is plain IEEE-754 double ops in the same order as Python ⇒ bit-identical.
 */
import { MISAKI_TO_VISEME, SKIP, VOWELS, CLOSURES, CRITICAL } from './visemeMap.js';

export const FPS = 25;
export const LEAD_S = 0.180;   // v31: sweep pick L10 + 0.08 measured vs wav2lip (residual 0)
export const MIN_SEG_S = 0.040; // v32: near-full visemes (user pick; 0.02 fallback stop)
export const CHIN_SEG_S = 0.080; // v33: jaw warp runs on this calmer cull
export const RAMP_S = 0.060;

export const CAP_FULL_S = 0.07;
export const CAP_MID_S = 0.04;
export const CONSONANT_CAP = 0.75;
export const ATTACK_PREV = 0.15;
export const RELEASE_PREV = 0.65;
export const OPEN_SCALE = 0.40;
export const MAX_CONS_HOLD = 0.18;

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
      raw.push([seg.viseme, envelopeAt(seg, t) * segCap(seg)]);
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
export function buildSchedules(phones, audioSeconds, fps = FPS) {
  const n = Math.max(1, Math.ceil(audioSeconds * fps));
  const schedule = sampleFrames(phonesToSegments(phones), n, fps);
  const chinSchedule = sampleFrames(phonesToSegments(phones, CHIN_SEG_S), n, fps);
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
