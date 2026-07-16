/**
 * @fileoverview POST /v1/renders — the render endpoint. Phase 1: mode=full only
 * (whole faststart MP4). Streaming (mode=stream) and plan (mode=plan) follow.
 *
 * The audio seam is the front door: the request carries the audio (b64 or url) and
 * the phoneme timeline; djeeni never runs TTS and never inspects text.
 */
import HyperExpress from 'hyper-express';
import crypto from 'crypto';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { getAvatar } from '../services/libraries.js';
import { buildSchedules, visemesToSegments, sampleFrames, CHIN_SEG_S } from '../services/schedule.js';
import { buildPath } from '../services/planner.js';
import { posesFor, nodeTrack } from '../services/poseBins.js';
import { runJob } from '../services/renderPool.js';

const router = new HyperExpress.Router();
const TMP = path.join(os.tmpdir(), 'djeeni');
fs.mkdirSync(TMP, { recursive: true });

function contentSeed(body) {
  // Deterministic default: same request content → same walk → cacheable render.
  const h = crypto.createHash('sha256')
    .update(JSON.stringify([body.avatar, body.phonemes ?? body.visemes, body.intensity ?? 5]))
    .digest();
  return h.readUInt32LE(0);
}

async function materializeAudio(audio, id) {
  const p = path.join(TMP, `${id}.wav`);
  if (audio?.b64) {
    await fs.promises.writeFile(p, Buffer.from(audio.b64, 'base64'));
    return p;
  }
  if (audio?.url) {
    const r = await fetch(audio.url);
    if (!r.ok) throw new Error(`audio fetch failed: ${r.status}`);
    await fs.promises.writeFile(p, Buffer.from(await r.arrayBuffer()));
    return p;
  }
  throw new Error('audio.b64 or audio.url required');
}

router.post('/', async (req, res) => {
  const body = req.body || {};
  const mode = req.query.mode || 'stream';
  const avatar = getAvatar(body.avatar || 'businesswoman55');
  if (!avatar) return res.status(400).json({ error: 'unknown avatar' });
  if (!body.phonemes && !body.visemes) {
    return res.status(400).json({ error: 'phonemes[] or visemes[] required' });
  }
  if (!(Number(body.durationS) > 0)) {
    return res.status(400).json({ error: 'durationS required' });
  }
  if (mode !== 'full') {
    return res.status(501).json({ error: `mode=${mode} not implemented yet; use mode=full` });
  }

  const id = crypto.randomUUID();
  try {
    const durationS = Number(body.durationS);
    const audioPath = await materializeAudio(body.audio, id);

    // Schedules (misaki phonemes or pre-mapped visemes).
    let schedule;
    let chinSchedule;
    let nFrames;
    if (body.phonemes) {
      ({ schedule, chinSchedule, nFrames } = buildSchedules(body.phonemes, durationS));
    } else {
      nFrames = Math.max(1, Math.ceil(durationS * 25));
      schedule = sampleFrames(visemesToSegments(body.visemes), nFrames);
      chinSchedule = sampleFrames(visemesToSegments(body.visemes, CHIN_SEG_S), nFrames);
    }

    // Backing walk + per-frame node picks.
    const seed = Number.isFinite(Number(body.seed)) ? Number(body.seed) : contentSeed(body);
    const intensity = Math.max(0, Math.min(11, Number(body.intensity ?? 5)));
    const { clips, files, endNode } = buildPath(avatar, body.startNode ?? null, intensity, durationS, seed);
    const poses = posesFor(avatar, clips);
    const nBacking = clips.length * Number(avatar.manifest.nframes ?? 75);
    const nodes = avatar.lipNodes || [];
    const track = nodeTrack(nodes.length ? nodes : [[0, 0, 0]], poses, nFrames, nBacking);

    const outPath = path.join(TMP, `${id}.mp4`);
    const stats = await runJob({
      id,
      clips: files,
      schedule: schedule.map((f) => ({ v: f.viseme, o: f.openness })),
      chinSchedule: chinSchedule.map((f) => ({ v: f.viseme, o: f.openness })),
      nodeTrack: track,
      audioPath,
      outPath,
      mouthGain: Number(body.mouthGain ?? 1.0),
      degrade: Boolean(body.degrade),
    });

    res.header('X-Djeeni-End-Node', String(endNode));
    res.header('X-Djeeni-Duration-Ms', String(Math.round(durationS * 1000)));
    res.header('X-Djeeni-Node-Fallbacks', String(stats.node_fallbacks ?? 0));
    res.header('Content-Type', 'video/mp4');
    const buf = await fs.promises.readFile(outPath);
    res.send(buf);
    fs.promises.unlink(outPath).catch(() => {});
    fs.promises.unlink(audioPath).catch(() => {});
  } catch (e) {
    console.error('[renders] failed:', e);
    if (!res.completed) res.status(500).json({ error: e.message });
  }
});

export default router;
