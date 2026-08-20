/**
 * @fileoverview Make an example interviewer video from a line of text — the whole
 * meadowbee interview render leg, reproduced offline against a local djeeni.
 *
 *   node demo/say.mjs --text "I see on your resume that you were a forager. ..."
 *   node demo/say.mjs --file line.txt --out demo/out/forager --avatar businesswoman55
 *
 * What it reproduces (see docs/DEMO_VIDEOS.md):
 *   1. sentence split  — byte-identical to meadowbee/node `splitForRender()` (paid tier)
 *   2. TTS + phonemes  — Kokoro af_heart via demo/tts_phonemes.py (the audio seam)
 *   3. render          — POST /v1/renders?mode=full per sentence
 *   4. head continuity — X-Djeeni-End-Node → next sentence's `startNode`
 *   5. concat          — ffmpeg -c copy into one reply.mp4
 *
 * Everything upstream of the text (LLM turn, persona prompt stack) is deliberately
 * skipped: the demo supplies the interviewer's line verbatim.
 */
import fs from 'fs';
import path from 'path';
import { spawn } from 'child_process';
import { fileURLToPath } from 'url';

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');

// --- args -----------------------------------------------------------------

function parseArgs(argv) {
  const a = { avatar: 'businesswoman55', voice: 'af_heart', intensity: 1, single: false };
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i];
    const next = () => argv[++i];
    if (k === '--text') a.text = next();
    else if (k === '--file') a.text = fs.readFileSync(next(), 'utf8');
    else if (k === '--out') a.out = next();
    else if (k === '--avatar') a.avatar = next();
    else if (k === '--voice') a.voice = next();
    else if (k === '--intensity') a.intensity = Number(next());
    else if (k === '--seed') a.seed = Number(next());
    else if (k === '--scale') a.renderScale = Number(next());   // composite resolution, 0.25–1.0
    else if (k === '--single') a.single = true;      // free-tier shape: whole reply, one render
    else if (k === '--keep-wav') a.keepWav = true;
    else throw new Error(`unknown arg: ${k}`);
  }
  if (!a.text) throw new Error('need --text "..." or --file <path>');
  a.text = a.text.trim();
  // Absolute: ffmpeg's concat demuxer resolves list entries relative to the LIST file.
  a.out = path.resolve(a.out || path.join(ROOT, 'demo/out', slug(a.text)));
  return a;
}

const slug = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 40);

/**
 * Sentence split — a verbatim port of meadowbee/node `websockets/interview.js ::
 * splitForRender()` (paid tier). Keep it byte-identical: a demo that chunks differently
 * from prod produces different node paths and different seams.
 */
function splitForRender(text, single) {
  const clean = text.trim();
  if (!clean) return [];
  if (single) return [clean];
  const parts = clean.match(/[^.!?]+[.!?]+(\s|$)|[^.!?]+$/g);
  return (parts || [clean]).map((s) => s.trim()).filter(Boolean);
}

// --- steps ----------------------------------------------------------------

function run(cmd, args, opts = {}) {
  return new Promise((resolve, reject) => {
    const p = spawn(cmd, args, { stdio: ['ignore', 'pipe', 'inherit'], ...opts });
    let out = '';
    p.stdout.on('data', (d) => { out += d; });
    p.on('error', reject);
    p.on('close', (code) => (code === 0 ? resolve(out) : reject(new Error(`${cmd} exited ${code}`))));
  });
}

/** Kokoro TTS for every sentence in one python start-up (model load is the slow part). */
async function synth(sentences, { voice, out }) {
  const python = process.env.DJEENI_PYTHON || 'python3';
  const specPath = path.join(out, 'sentences.json');
  fs.writeFileSync(specPath, JSON.stringify({ sentences, voice }));
  console.error(`[tts] ${sentences.length} sentence(s), voice=${voice} …`);
  const stdout = await run(python, [path.join(ROOT, 'demo/tts_phonemes.py'),
    '--in', specPath, '--outdir', out]);
  const clips = stdout.split('\n')
    .filter((l) => l.startsWith('@@CLIP@@ '))
    .map((l) => JSON.parse(l.slice('@@CLIP@@ '.length)));
  if (clips.length !== sentences.length) {
    throw new Error(`tts produced ${clips.length} clip(s) for ${sentences.length} sentence(s)`);
  }
  return clips;
}

/** POST one sentence to djeeni; returns {mp4Path, endNode}. */
async function render(clip, { avatar, intensity, seed, base, out, startNode, text, renderScale }) {
  const doc = JSON.parse(fs.readFileSync(clip.phones, 'utf8'));
  const body = {
    avatar,
    audio: { b64: fs.readFileSync(clip.wav).toString('base64') },
    phonemes: doc.phonemes,
    durationS: doc.durationS,
    intensity,
    startNode,
    text,                                  // metadata only — djeeni never reads it
  };
  if (seed != null && Number.isFinite(seed)) body.seed = seed;
  // renderScale does NOT enter the seed, so a scaled run walks the same clips as the
  // full-res one — the two are directly comparable frame for frame.
  if (renderScale != null && Number.isFinite(renderScale)) body.renderScale = renderScale;
  const t0 = Date.now();
  const r = await fetch(`${base}/v1/renders?mode=full`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...(process.env.DJEENI_API_KEY ? { 'X-API-Key': process.env.DJEENI_API_KEY } : {}) },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`render HTTP ${r.status}: ${await r.text()}`);
  const mp4Path = path.join(out, `${String(clip.index).padStart(2, '0')}.mp4`);
  fs.writeFileSync(mp4Path, Buffer.from(await r.arrayBuffer()));
  const endNode = Number(r.headers.get('x-djeeni-end-node'));
  console.error(`[render] ${path.basename(mp4Path)} ${(fs.statSync(mp4Path).size / 1024).toFixed(0)}KB ` +
    `${doc.durationS.toFixed(2)}s startNode=${startNode} endNode=${endNode} ` +
    `fallbacks=${r.headers.get('x-djeeni-node-fallbacks')} in ${Date.now() - t0}ms`);
  return { mp4Path, endNode: Number.isFinite(endNode) ? endNode : startNode + 1 };
}

/** Stitch the per-sentence clips the way the browser plays them: back to back, no re-encode. */
async function concat(mp4s, out) {
  const listPath = path.join(out, 'concat.txt');
  fs.writeFileSync(listPath, mp4s.map((p) => `file '${p.replace(/\\/g, '/')}'`).join('\n'));
  const reply = path.join(out, 'reply.mp4');
  await run('ffmpeg', ['-y', '-hide_banner', '-loglevel', 'error',
    '-f', 'concat', '-safe', '0', '-i', listPath, '-c', 'copy', '-movflags', '+faststart', reply],
  { stdio: ['ignore', 'pipe', 'inherit'] });
  return reply;
}

// --- main -----------------------------------------------------------------

const args = parseArgs(process.argv.slice(2));
const base = process.env.DJEENI_URL || 'http://localhost:5656';

const health = await fetch(`${base}/health/ready`).catch(() => null);
if (!health?.ok) {
  console.error(`djeeni not ready at ${base} — start it with \`npm run dev\` in ${ROOT}`);
  process.exit(1);
}

fs.mkdirSync(args.out, { recursive: true });
const sentences = splitForRender(args.text, args.single);
console.error(`[split] ${sentences.length} chunk(s)`);
sentences.forEach((s, i) => console.error(`  ${i}. ${s}`));

const clips = await synth(sentences, args);

const results = [];
let startNode = 0;                          // a fresh turn starts from node 0 (no idle sync here)
for (const clip of clips) {
  const res = await render(clip, { ...args, base, startNode, text: sentences[clip.index] });
  results.push({ ...clip, ...res, startNode, text: sentences[clip.index] });
  startNode = res.endNode;
}

const reply = results.length > 1 ? await concat(results.map((r) => r.mp4Path), args.out) : results[0].mp4Path;

if (!args.keepWav) {
  for (const r of results) fs.rmSync(r.wav, { force: true });
}
fs.writeFileSync(path.join(args.out, 'manifest.json'), JSON.stringify({
  text: args.text,
  avatar: args.avatar,
  voice: args.voice,
  intensity: args.intensity,
  seed: args.seed ?? null,
  renderScale: args.renderScale ?? 1.0,
  reply: path.relative(ROOT, reply).replace(/\\/g, '/'),
  chunks: results.map((r) => ({
    index: r.index, text: r.text, durationS: r.durationS,
    startNode: r.startNode, endNode: r.endNode,
    mp4: path.relative(ROOT, r.mp4Path).replace(/\\/g, '/'),
  })),
}, null, 2));

const total = results.reduce((s, r) => s + r.durationS, 0);
console.error(`\n✔ ${reply}  (${total.toFixed(2)}s, ${results.length} chunk(s))`);
