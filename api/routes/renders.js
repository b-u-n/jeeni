/**
 * @fileoverview POST /v1/renders — mode=stream (chunked fMP4, default) | mode=full
 * (whole faststart MP4). The audio seam is the front door: the request carries the
 * audio (b64|url) + phoneme timeline; djeeni never runs TTS and never inspects text.
 */
import HyperExpress from 'hyper-express';
import crypto from 'crypto';
import fs from 'fs';
import os from 'os';
import path from 'path';
import config from '../utils/config.js';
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

/** Validate + plan: everything up to the worker job, shared by all modes. */
export async function prepareJob(body, id) {
  const avatar = getAvatar(body.avatar || 'businesswoman55');
  if (!avatar) throw Object.assign(new Error('unknown avatar'), { status: 400 });
  if (!body.phonemes && !body.visemes) {
    throw Object.assign(new Error('phonemes[] or visemes[] required'), { status: 400 });
  }
  const durationS = Number(body.durationS);
  if (!(durationS > 0)) throw Object.assign(new Error('durationS required'), { status: 400 });

  const audioPath = await materializeAudio(body.audio, id);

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

  const seed = Number.isFinite(Number(body.seed)) ? Number(body.seed) : contentSeed(body);
  const intensity = Math.max(0, Math.min(11, Number(body.intensity ?? 5)));
  const { clips, files, endNode } = buildPath(avatar, body.startNode ?? null, intensity, durationS, seed);
  const poses = posesFor(avatar, clips);
  const nBacking = clips.length * Number(avatar.manifest.nframes ?? 75);
  const nodes = avatar.lipNodes || [];
  const track = nodeTrack(nodes.length ? nodes : [[0, 0, 0]], poses, nFrames, nBacking);

  return {
    endNode,
    durationS,
    audioPath,
    job: {
      id,
      clips: files,
      schedule: schedule.map((f) => ({ v: f.viseme, o: f.openness })),
      chinSchedule: chinSchedule.map((f) => ({ v: f.viseme, o: f.openness })),
      nodeTrack: track,
      audioPath,
      outPath: null, // set per mode
      mouthGain: Number(body.mouthGain ?? 1.0),
      degrade: Boolean(body.degrade),
    },
  };
}

function setMetaHeaders(res, prep, fallbacks = null) {
  res.header('X-Djeeni-End-Node', String(prep.endNode));
  res.header('X-Djeeni-Duration-Ms', String(Math.round(prep.durationS * 1000)));
  if (fallbacks !== null) res.header('X-Djeeni-Node-Fallbacks', String(fallbacks));
}

router.post('/', async (req, res) => {
  const body = req.body || {};
  const mode = req.query.mode || 'stream';
  const id = crypto.randomUUID();
  let prep;
  try {
    prep = await prepareJob(body, id);
  } catch (e) {
    return res.status(e.status || 500).json({ error: e.message });
  }

  const cleanup = () => {
    fs.promises.unlink(prep.audioPath).catch(() => {});
  };

  if (mode === 'full') {
    try {
      prep.job.outPath = path.join(TMP, `${id}.mp4`);
      const stats = await runJob(prep.job).promise;
      setMetaHeaders(res, prep, stats.node_fallbacks ?? 0);
      res.header('Content-Type', 'video/mp4');
      res.send(await fs.promises.readFile(prep.job.outPath));
      fs.promises.unlink(prep.job.outPath).catch(() => {});
    } catch (e) {
      console.error('[renders] full failed:', e);
      if (!res.completed) res.status(500).json({ error: e.message });
    } finally {
      cleanup();
    }
    return;
  }

  if (mode !== 'stream') {
    cleanup();
    return res.status(501).json({ error: `mode=${mode} not implemented yet` });
  }

  // --- mode=stream: chunked fMP4, fragments relayed as they encode ---
  setMetaHeaders(res, prep);
  res.header('Content-Type', 'video/mp4');
  res.header('Cache-Control', 'no-store');

  let stallTimer = null;
  const handle = runJob(prep.job, (buf) => {
    if (res.completed) return false; // client gone — pause; abort below kills the job
    const ok = res.write(buf);
    if (!ok) {
      // Backpressure: worker stdout stays paused until the socket drains. A client
      // that never drains trips the stall watchdog and the job dies.
      stallTimer = setTimeout(() => handle.abort(), config.streamStallTimeoutMs);
      res.once('drain', () => {
        clearTimeout(stallTimer);
        stallTimer = null;
        handle.resume();
      });
      return false;
    }
    return true;
  });

  res.once('close', () => {
    // Client disconnected mid-stream: kill the in-flight render, free the worker.
    if (!res.completed) handle.abort();
  });

  try {
    const stats = await handle.promise;
    console.info(`[renders] stream done: ${stats.frames} frames, `
      + `${stats.node_fallbacks} fallbacks, ${stats.composite_s}s`);
    res.end();
  } catch (e) {
    console.error('[renders] stream failed:', e.message);
    if (!res.completed) {
      try { res.close(); } catch { /* socket already gone */ }
    }
  } finally {
    if (stallTimer) clearTimeout(stallTimer);
    cleanup();
  }
});

export default router;
