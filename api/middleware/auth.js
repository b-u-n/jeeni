/**
 * @fileoverview X-API-Key auth + per-key token-bucket rate limiting, all in memory.
 * Keys come from DJEENI_API_KEYS (JSON: [{key, name, rps}]). No keys configured =
 * auth disabled (dev convenience; /health* is always open either way).
 *
 * Async middleware — never calls next(); returns to continue, responds to stop.
 */
import crypto from 'crypto';
import config from '../utils/config.js';

/** name -> {tokens, last, rps} */
const buckets = new Map();

function timingSafeEqual(a, b) {
  const ab = Buffer.from(String(a));
  const bb = Buffer.from(String(b));
  // Length must match for timingSafeEqual; compare against self on mismatch to
  // keep timing flat, then fail.
  if (ab.length !== bb.length) {
    crypto.timingSafeEqual(ab, ab);
    return false;
  }
  return crypto.timingSafeEqual(ab, bb);
}

function takeToken(entry) {
  const rps = Number(entry.rps) > 0 ? Number(entry.rps) : Infinity;
  if (rps === Infinity) return true;
  let b = buckets.get(entry.name);
  const now = Date.now();
  if (!b) {
    b = { tokens: rps, last: now };
    buckets.set(entry.name, b);
  }
  b.tokens = Math.min(rps, b.tokens + ((now - b.last) / 1000) * rps);
  b.last = now;
  if (b.tokens < 1) return false;
  b.tokens -= 1;
  return true;
}

export function apiKeyAuth() {
  return async function auth(req, res) {
    if (req.path === '/health' || req.path.startsWith('/health/')) return;
    const keys = config.apiKeys;
    if (!keys.length) return; // dev: unauthenticated

    const presented = req.headers['x-api-key'] || '';
    // Compare against every configured key (constant work regardless of match position).
    let matched = null;
    for (const entry of keys) {
      if (timingSafeEqual(presented, entry.key)) matched = entry;
    }
    if (!matched) {
      return res.status(401).json({ error: 'invalid or missing X-API-Key' });
    }
    if (!takeToken(matched)) {
      return res.status(429).json({ error: 'rate limit exceeded' });
    }
    req.apiKeyName = matched.name || 'default';
  };
}
