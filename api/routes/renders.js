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
import { spawn } from 'child_process';
import config from '../utils/config.js';
import { gcsEnabled } from '../utils/gcs.js';
import { renderKey, lookup, store } from '../services/cache.js';
import { getAvatar } from '../services/libraries.js';
import { buildSchedules, visemesToSegments, sampleFrames, CHIN_SEG_S, FPS } from '../services/schedule.js';
import { buildPath } from '../services/planner.js';
import { posesFor, nodeTrack } from '../services/poseBins.js';
import { pickEntry, restSpreads, lipAffine } from '../services/warp.js';
import { runJob } from '../services/renderPool.js';

const router = new HyperExpress.Router();
const TMP = path.join(os.tmpdir(), 'djeeni');
fs.mkdirSync(TMP, { recursive: true });

/**
 * Composite resolution as a fraction of native. 1.0 = the frozen v36 path, bit-exact.
 * Below 1.0 the backing is downscaled BEFORE compositing, so every pixel stage gets
 * cheaper (~1/s^2) — unlike `degrade`, which scales in ffmpeg after the composite has
 * already been paid for at full size. Validated here because the worker has no field
 * allowlist: renderPool forwards the job verbatim and a typo would pass silently.
 */
function renderScaleOf(body) {
  if (body.renderScale === undefined || body.renderScale === null) return config.renderScale;
  const s = Number(body.renderScale);
  if (!Number.isFinite(s) || s < 0.25 || s > 1.0) {
    throw Object.assign(
      new Error('renderScale must be a number in [0.25, 1.0]'), { status: 400 });
  }
  return s;
}

function contentSeed(body) {
  // Deterministic default: same request content → same walk → cacheable render.
  const h = crypto.createHash('sha256')
    .update(JSON.stringify([body.avatar, body.phonemes ?? body.visemes, body.intensity ?? 5]))
    .digest();
  return h.readUInt32LE(0);
}

async function materializeAudio(audio, id) {
  const p = path.join(TMP, `${id}.wav`);
  let buf;
  if (audio?.b64) {
    buf = Buffer.from(audio.b64, 'base64');
  } else if (audio?.url) {
    const r = await fetch(audio.url);
    if (!r.ok) throw new Error(`audio fetch failed: ${r.status}`);
    buf = Buffer.from(await r.arrayBuffer());
  } else {
    throw new Error('audio.b64 or audio.url required');
  }
  await fs.promises.writeFile(p, buf);
  return { path: p, sha: crypto.createHash('sha256').update(buf).digest('hex') };
}

/** Remux a fragmented capture to a seekable faststart MP4 (stream-copy, ~ms). */
function remuxFaststart(src, dst) {
  return new Promise((resolve, reject) => {
    const p = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-i', src,
      '-c', 'copy', '-movflags', '+faststart', dst]);
    p.on('exit', (code) => (code === 0 ? resolve() : reject(new Error(`remux exit ${code}`))));
    p.on('error', reject);
  });
}

/** Validate + plan: everything up to the worker job, shared by all modes.
 * needAudio=false (mode=plan) skips audio materialization — the client already
 * holds the audio; the server never needs the bytes. */
export async function prepareJob(body, id, { needAudio = true } = {}) {
  const avatar = getAvatar(body.avatar || 'businesswoman55');
  if (!avatar) throw Object.assign(new Error('unknown avatar'), { status: 400 });
  if (!body.phonemes && !body.visemes) {
    throw Object.assign(new Error('phonemes[] or visemes[] required'), { status: 400 });
  }
  const durationS = Number(body.durationS);
  if (!(durationS > 0)) throw Object.assign(new Error('durationS required'), { status: 400 });

  const { path: audioPath, sha: audioSha } = needAudio
    ? await materializeAudio(body.audio, id)
    : { path: null, sha: 'none' };

  let schedule;
  let chinSchedule;
  let nFrames;
  if (body.phonemes) {
    ({ schedule, chinSchedule, nFrames } = buildSchedules(body.phonemes, durationS, FPS, avatar.leadS));
  } else {
    nFrames = Math.max(1, Math.ceil(durationS * FPS));
    schedule = sampleFrames(visemesToSegments(body.visemes), nFrames, FPS, avatar.leadS);
    chinSchedule = sampleFrames(visemesToSegments(body.visemes, CHIN_SEG_S), nFrames, FPS, avatar.leadS);
  }

  const seed = Number.isFinite(Number(body.seed)) ? Number(body.seed) : contentSeed(body);
  const intensity = Math.max(0, Math.min(11, Number(body.intensity ?? 5)));
  const { clips, files, endNode } = buildPath(avatar, body.startNode ?? null, intensity, durationS, seed);
  const poses = posesFor(avatar, clips);
  const nBacking = clips.length * Number(avatar.manifest.nframes ?? 75);
  const nodes = avatar.lipNodes || [];
  const track = nodeTrack(nodes.length ? nodes : [[0, 0, 0]], poses, nFrames, nBacking, avatar.frameRepeat);
  const renderScale = renderScaleOf(body);   // resolve ONCE — job and cache key must agree

  return {
    avatar,
    clips,
    nFrames,
    nBacking,
    track,
    schedules: { schedule, chinSchedule },
    endNode,
    durationS,
    audioPath,
    cacheKey: renderKey(body, audioSha, seed, renderScale, avatar.leadS, avatar.frameRepeat, avatar.qp),
    cacheable: body.cache !== false,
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
      renderScale,
      frameRepeat: avatar.frameRepeat,
      ...(avatar.qp != null ? { qp: avatar.qp } : {}),
    },
  };
}

/** Assemble the mode=plan response: per-frame backing index + atlas tile + affine. */
function buildPlan(prep) {
  const { avatar, clips, nFrames, nBacking, track, schedules } = prep;
  if (!avatar.lipIndex || !avatar.atlases || !avatar.tracks) {
    throw Object.assign(
      new Error('plan mode unavailable: avatar is missing pack index / atlases / tracks'),
      { status: 501 });
  }
  // Per-clip cumulative frame offsets + track lookup.
  const nPer = Number(avatar.manifest.nframes ?? 75);
  const clipTracks = clips.map((c) => {
    const t = avatar.tracks[c.file];
    if (!t) {
      throw Object.assign(new Error(`no tracks for clip ${c.file}`), { status: 422 });
    }
    return t;
  });
  const atlasIndex = new Map(avatar.atlases.groups.map((g, gi) => [`${g.node}:${g.viseme}`, gi]));
  const spreads = restSpreads(avatar.lipIndex);
  const pingpong = (i, n) => {
    if (n <= 1) return 0;
    const per = 2 * n - 2;
    const k = i % per;
    return k < n ? k : per - k;
  };

  // CDN objects live under the VERSIONED prefix publish.py writes
  // (avatars/<name>/<version>/...) — an unversioned URL 404s against the bucket.
  // The dev path is served from disk by /v1/avatars/:name/assets and has no version.
  if (config.cdnBase && !avatar.version) {
    throw Object.assign(
      new Error('plan mode unavailable: CDN configured but avatar version is unknown '
                + '(env-dir libraries have no version — publish the avatar or unset DJEENI_CDN_BASE_URL)'),
      { status: 501 });
  }
  const assetBase = config.cdnBase
    ? `${config.cdnBase.replace(/\/+$/, '')}/avatars/${avatar.name}/${avatar.version}`
    : `/v1/avatars/${avatar.name}/assets`;

  let fallbacks = 0;
  const usedGroups = new Set();
  const frames = [];
  for (let j = 0; j < nFrames; j += 1) {
    // Same hold as the compositor: backing advances at BACKING_FPS while the plan's
    // per-frame lip picks run at FPS.
    const i = pingpong(Math.floor(j / avatar.frameRepeat), nBacking);
    const ci = Math.min(Math.floor(i / nPer), clips.length - 1);
    const fi = Math.min(i - ci * nPer, nPer - 1);
    const t = clipTracks[ci];
    const box = t.boxes[Math.min(fi, t.boxes.length - 1)];
    const center = t.centers[Math.min(fi, t.centers.length - 1)];
    const roll = t.rolls[Math.min(fi, t.rolls.length - 1)];

    const lip = schedules.schedule[j];
    const { entry, fellBack } = pickEntry(avatar.lipIndex, prep.track[j], lip.viseme, lip.openness);
    if (fellBack) fallbacks += 1;
    const gkey = `${entry.node}:${entry.viseme}`;
    const gi = atlasIndex.get(gkey);
    const tile = avatar.lipIndex.get(gkey).indexOf(entry);
    usedGroups.add(gi);
    frames.push({
      b: [ci, fi],
      g: gi,
      t: tile,
      m: lipAffine(entry, box, center, roll, spreads.get(entry.node)),
    });
  }

  return {
    fallbacks,
    body: {
      fps: FPS,
      size: [256, 256],
      durationS: prep.durationS,
      endNode: prep.endNode,
      planQuality: 'affine', // chin warp + lighting weld not reproduced client-side (yet)
      backing: clips.map((c) => ({ url: `${assetBase}/backing/${c.file}`, frames: nPer })),
      atlases: avatar.atlases.groups.map((g, gi) => (usedGroups.has(gi) ? {
        url: `${assetBase}/atlas/${g.file}`, tileW: g.tileW, tileH: g.tileH, cols: g.cols,
      } : null)),
      frames,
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
    prep = await prepareJob(body, id, { needAudio: mode !== 'plan' });
  } catch (e) {
    return res.status(e.status || 500).json({ error: e.message });
  }

  const cleanup = () => {
    if (prep.audioPath) fs.promises.unlink(prep.audioPath).catch(() => {});
  };

  // --- mode=plan: JSON plan + CDN asset refs; the BROWSER composites. Near-zero
  // server work — this is the delivery mode that carries the scale target. ---
  if (mode === 'plan') {
    try {
      const plan = buildPlan(prep);
      setMetaHeaders(res, prep, plan.fallbacks);
      return res.json(plan.body);
    } catch (e) {
      return res.status(e.status || 500).json({ error: e.message });
    }
  }

  // Cache hit → redirect to the CDN object; no worker touched.
  if (prep.cacheable && gcsEnabled() && (mode === 'full' || mode === 'stream')) {
    const url = await lookup(prep.cacheKey);
    if (url) {
      cleanup();
      setMetaHeaders(res, prep);
      res.header('X-Djeeni-Cache', 'hit');
      return res.status(302).header('Location', url).send('');
    }
  }
  res.header('X-Djeeni-Cache', 'miss');

  // api-role pods have no workers: they serve plan mode + cache hits only.
  if (config.role === 'api') {
    cleanup();
    return res.status(503).json({ error: 'render tier unavailable on this pod (role=api)' });
  }

  if (mode === 'full') {
    try {
      prep.job.outPath = path.join(TMP, `${id}.mp4`);
      const stats = await runJob(prep.job).promise;
      setMetaHeaders(res, prep, stats.node_fallbacks ?? 0);
      res.header('Content-Type', 'video/mp4');
      res.send(await fs.promises.readFile(prep.job.outPath));
      if (prep.cacheable && gcsEnabled()) {
        store(prep.job.outPath, prep.cacheKey); // fire-and-forget; TMP cleaner reaps
      } else {
        fs.promises.unlink(prep.job.outPath).catch(() => {});
      }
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

  // Tee the fragments so the first streamer also populates the render cache.
  const teePath = prep.cacheable && gcsEnabled() ? path.join(TMP, `${id}.frag.mp4`) : null;
  const tee = teePath ? fs.createWriteStream(teePath) : null;

  let stallTimer = null;
  const handle = runJob(prep.job, (buf) => {
    if (res.completed) return false; // client gone — pause; abort below kills the job
    tee?.write(buf);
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
    if (tee) {
      tee.end();
      const finalPath = path.join(TMP, `${id}.mp4`);
      remuxFaststart(teePath, finalPath)
        .then(() => store(finalPath, prep.cacheKey))
        .catch((e) => console.error('[renders] cache remux failed:', e.message))
        .finally(() => fs.promises.unlink(teePath).catch(() => {}));
    }
  } catch (e) {
    console.error('[renders] stream failed:', e.message);
    if (tee) {
      tee.destroy();
      fs.promises.unlink(teePath).catch(() => {});
    }
    if (!res.completed) {
      try { res.close(); } catch { /* socket already gone */ }
    }
  } finally {
    if (stallTimer) clearTimeout(stallTimer);
    cleanup();
  }
});

// Reap stale temp renders (cached uploads keep their file briefly).
setInterval(() => {
  fs.promises.readdir(TMP).then((names) => {
    const cutoff = Date.now() - 30 * 60 * 1000;
    for (const n of names) {
      const p = path.join(TMP, n);
      fs.promises.stat(p).then((st) => {
        if (st.mtimeMs < cutoff) fs.promises.unlink(p).catch(() => {});
      }).catch(() => {});
    }
  }).catch(() => {});
}, 10 * 60 * 1000).unref();

export default router;
