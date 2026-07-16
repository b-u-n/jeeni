/**
 * Dev helper: POST the checked-in fixture to a running djeeni and write the MP4.
 *
 *   node test/post_fixture.js [out.mp4] [mode]
 */
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const doc = JSON.parse(fs.readFileSync(path.join(root, 'test/fixtures/sample.phones.json'), 'utf8'));
const wav = fs.readFileSync(path.join(root, 'test/fixtures/sample.wav'));
const out = process.argv[2] || 'out.mp4';
const mode = process.argv[3] || 'full';

const base = process.env.DJEENI_URL || 'http://localhost:5656';
const r = await fetch(`${base}/v1/renders?mode=${mode}`, {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    avatar: 'businesswoman55',
    audio: { b64: wav.toString('base64') },
    phonemes: doc.phonemes,
    durationS: doc.durationS,
    intensity: 5,
    seed: 7,
  }),
});
if (!r.ok) {
  console.error(`HTTP ${r.status}:`, await r.text());
  process.exit(1);
}
fs.writeFileSync(out, Buffer.from(await r.arrayBuffer()));
console.error(`wrote ${out} (${fs.statSync(out).size} bytes) ` +
  `endNode=${r.headers.get('x-djeeni-end-node')} fallbacks=${r.headers.get('x-djeeni-node-fallbacks')}`);
