/**
 * @fileoverview Content-addressed render cache. Deterministic renders (content-hash
 * default seeds) make identical requests byte-reproducible, so finished MP4s are
 * cached at renders/<sha256>.mp4 in the cache bucket and served from GCS/CDN on
 * repeat. Graceful no-op when GCS isn't configured.
 */
import crypto from 'crypto';
import { uploadRender, renderCacheUrl } from '../utils/gcs.js';

export const PIPELINE_VERSION = 'v36-1';

/**
 * @param {object} body render request body
 * @param {string} audioSha hex sha256 of the raw audio bytes
 * @param {number} seed resolved seed
 */
export function renderKey(body, audioSha, seed) {
  const h = crypto.createHash('sha256').update(JSON.stringify([
    PIPELINE_VERSION,
    body.avatar || 'businesswoman55',
    audioSha,
    body.phonemes ?? body.visemes,
    body.intensity ?? 5,
    seed,
    body.startNode ?? null,
    body.mouthGain ?? 1.0,
    Boolean(body.degrade),
  ])).digest('hex');
  return `renders/${h}.mp4`;
}

/** Cached render's public URL, or null. */
export async function lookup(key) {
  return renderCacheUrl(key);
}

/** Fire-and-forget upload of a finished render. */
export function store(localPath, key) {
  uploadRender(localPath, key).then((url) => {
    if (url) console.info(`[cache] stored ${key}`);
  }).catch(() => {});
}
