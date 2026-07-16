/**
 * @fileoverview misaki phoneme → Oculus-15 viseme mapping. Port of
 * mouth-video-fixes/prototype/viseme_schedule.py (the mapping tables only).
 * Golden-tested against the Python original — do not tweak without regenerating
 * shared/schema/golden vectors.
 */

export const VISEMES = ['sil', 'PP', 'FF', 'TH', 'DD', 'kk', 'CH', 'SS', 'nn', 'RR',
  'aa', 'E', 'I', 'O', 'U'];

export const VOWELS = new Set(['aa', 'E', 'I', 'O', 'U']);
// Closure visemes: library openness means closure progress (1.0 = lips sealed).
export const CLOSURES = new Set(['PP']);
// Lip-critical shapes never culled: closures/labiodentals + rounded vowels + CH.
export const CRITICAL = new Set(['PP', 'FF', 'U', 'O', 'CH']);
export const TONGUE_ONLY = new Set(['DD', 'nn', 'SS', 'TH', 'kk']);

/**
 * misaki phoneme char → viseme, or a two-element array for split diphthongs.
 * NOTE the namespace collision: misaki 'I' is the aI diphthong; viseme 'I' is the
 * i/I mouth shape. Keys are misaki, values are visemes.
 */
export const MISAKI_TO_VISEME = {
  // consonants
  p: 'PP', b: 'PP', m: 'PP',
  f: 'FF', v: 'FF',
  'θ': 'TH', 'ð': 'TH',
  t: 'DD', d: 'DD', 'ɾ': 'DD', T: 'DD', // T = misaki's flapped t ("distribuTed")
  k: 'kk', 'ɡ': 'kk', 'ŋ': 'kk', h: 'kk',
  'ʧ': 'CH', 'ʤ': 'CH', 'ʃ': 'CH', 'ʒ': 'CH',
  s: 'SS', z: 'SS',
  n: 'nn', l: 'nn',
  'ɹ': 'RR',
  // vowels
  'ɑ': 'aa', 'ʌ': 'aa', 'æ': 'aa', a: 'aa', 'ɒ': 'aa',
  'ɛ': 'E', 'ɜ': 'E', 'ə': 'E', 'ᵊ': 'E',
  'ɪ': 'I', i: 'I', 'ᵻ': 'I', j: 'I',
  'ɔ': 'O',
  u: 'U', 'ʊ': 'U', w: 'U',
  // diphthongs (single misaki chars) → split 50/50
  A: ['E', 'I'],    // eɪ
  I: ['aa', 'I'],   // aɪ
  W: ['aa', 'U'],   // aʊ
  Y: ['O', 'I'],    // ɔɪ
  O: ['O', 'U'],    // oʊ (US)
  Q: ['E', 'U'],    // əʊ (GB)
};

/** Stress/length marks: fold duration into the next phone. */
export const SKIP = new Set(['ˈ', 'ˌ', 'ː']);
