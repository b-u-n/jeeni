/**
 * @fileoverview Backing-path planner — port of meadowbee-interviews
 * backend/app/services/backing.py `build_path` onto the in-memory registry
 * (libraries.js), with a SEEDED PRNG (mulberry32) so the same request always walks
 * the same path (determinism ⇒ content-addressed render caching).
 *
 * The walk is deliberately dumb (offline generation validated the graph): from the
 * current node pick a random clip at the requested intensity, advance to its end
 * node, repeat until the summed duration covers the audio + slosh.
 *
 * NOTE: djeeni's walk is NOT required to reproduce the Python prototype's
 * random.choice sequence — only to be internally deterministic and graph-valid.
 */
import path from 'path';

const SLOSH = 0.8;

/** Deterministic 32-bit PRNG (mulberry32). */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function effD(dLevels, d) {
  if (!dLevels.length) return d;
  return dLevels.reduce((best, x) => (Math.abs(x - d) < Math.abs(best - d) ? x : best));
}

/**
 * Stochastic stitch. @param {object} avatar registry entry (libraries.js)
 * @returns {{clips: Array<object>, files: string[], endNode: number}}
 */
export function buildPath(avatar, startNode, d, targetSeconds, seed) {
  const rand = mulberry32(seed);
  let node = startNode == null ? avatar.homeNode : Number(startNode);
  const de = effD(avatar.dLevels, d);
  const clips = [];
  let total = 0.0;
  let lastEnd = null;
  let guard = 0;
  while (total < targetSeconds + SLOSH && guard < 200) {
    guard += 1;
    let opts = avatar.index.get(`${node}:${de}`);
    if (!opts || !opts.length) {
      opts = [];
      for (const [key, lst] of avatar.index) {
        if (Number(key.split(':')[0]) === node) opts.push(...lst);
      }
    }
    if (!opts.length) {
      console.error(`[planner] no clip from node a${node} — stopping path`);
      break;
    }
    const pool = opts.filter((c) => Number(c.end_id) !== lastEnd);
    const usable = pool.length ? pool : opts;
    const clip = usable[Math.floor(rand() * usable.length)];
    clips.push(clip);
    total += avatar.clipSecs;
    lastEnd = node;
    node = Number(clip.end_id);
  }
  if (!clips.length) {
    for (const lst of avatar.index.values()) {
      if (lst.length) { clips.push(lst[0]); node = Number(lst[0].end_id); break; }
    }
  }
  const files = clips.map((c) => path.join(avatar.backingDir, c.file));
  return { clips, files, endNode: node };
}
