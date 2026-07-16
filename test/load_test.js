/**
 * Quick load probe: N concurrent mode=stream renders of the fixture, distinct seeds
 * (defeats any cache). Reports renders/sec and latency percentiles.
 *
 *   node test/load_test.js [total] [concurrency]
 */
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const doc = JSON.parse(fs.readFileSync(path.join(root, 'test/fixtures/sample.phones.json'), 'utf8'));
const wavB64 = fs.readFileSync(path.join(root, 'test/fixtures/sample.wav')).toString('base64');
const base = process.env.DJEENI_URL || 'http://localhost:5656';

const TOTAL = Number(process.argv[2] || 24);
const CONC = Number(process.argv[3] || 8);

let seed = 1000;
async function one() {
  const t0 = Date.now();
  const r = await fetch(`${base}/v1/renders?mode=stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      avatar: 'businesswoman55', audio: { b64: wavB64 },
      phonemes: doc.phonemes, durationS: doc.durationS, seed: (seed += 1), cache: false,
    }),
  });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  let ttfb = null;
  const reader = r.body.getReader();
  for (;;) {
    const { done } = await reader.read();
    if (ttfb === null) ttfb = Date.now() - t0;
    if (done) break;
  }
  return { total: Date.now() - t0, ttfb };
}

const t0 = Date.now();
const results = [];
let launched = 0;
async function pump() {
  while (launched < TOTAL) {
    launched += 1;
    results.push(await one());
  }
}
await Promise.all(Array.from({ length: CONC }, pump));
const wall = (Date.now() - t0) / 1000;
const lat = results.map((r) => r.total).sort((a, b) => a - b);
const ttfbs = results.map((r) => r.ttfb).sort((a, b) => a - b);
const pct = (arr, p) => arr[Math.min(arr.length - 1, Math.floor(arr.length * p))];
console.log(`${TOTAL} renders (${doc.durationS}s video each) in ${wall.toFixed(1)}s @ conc ${CONC}`);
console.log(`throughput: ${(TOTAL / wall).toFixed(2)} renders/s = ${(TOTAL * doc.durationS / wall).toFixed(1)}x realtime`);
console.log(`latency ms  p50=${pct(lat, 0.5)} p90=${pct(lat, 0.9)} max=${lat[lat.length - 1]}`);
console.log(`ttfb ms     p50=${pct(ttfbs, 0.5)} p90=${pct(ttfbs, 0.9)}`);
