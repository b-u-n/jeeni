/**
 * @fileoverview Async render jobs: POST /v1/jobs → 202 {jobId}; GET /v1/jobs/:id;
 * GET /v1/jobs/:id/video. In-memory table — renders are deterministic (content-hash
 * seeds), so a lost job is simply re-submitted; no queue persistence by design.
 */
import HyperExpress from 'hyper-express';
import crypto from 'crypto';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { prepareJob } from './renders.js';
import { runJob } from '../services/renderPool.js';

const router = new HyperExpress.Router();
const TMP = path.join(os.tmpdir(), 'djeeni');
const TTL_MS = 15 * 60 * 1000;

/** id -> {status: 'rendering'|'done'|'error', outPath?, stats?, error?, endNode, created} */
const jobs = new Map();

setInterval(() => {
  const cutoff = Date.now() - TTL_MS;
  for (const [id, j] of jobs) {
    if (j.created < cutoff) {
      if (j.outPath) fs.promises.unlink(j.outPath).catch(() => {});
      jobs.delete(id);
    }
  }
}, 60000).unref();

router.post('/', async (req, res) => {
  const id = crypto.randomUUID();
  let prep;
  try {
    prep = await prepareJob(req.body || {}, id);
  } catch (e) {
    return res.status(e.status || 500).json({ error: e.message });
  }
  prep.job.outPath = path.join(TMP, `${id}.mp4`);
  const entry = { status: 'rendering', endNode: prep.endNode, created: Date.now() };
  jobs.set(id, entry);
  runJob(prep.job).promise
    .then((stats) => {
      entry.status = 'done';
      entry.stats = stats;
      entry.outPath = prep.job.outPath;
    })
    .catch((e) => {
      entry.status = 'error';
      entry.error = e.message;
    })
    .finally(() => fs.promises.unlink(prep.audioPath).catch(() => {}));
  res.status(202).json({ jobId: id });
});

router.get('/:id', (req, res) => {
  const j = jobs.get(req.params.id);
  if (!j) return res.status(404).json({ error: 'unknown job' });
  res.json({ status: j.status, endNode: j.endNode, stats: j.stats, error: j.error });
});

router.get('/:id/video', async (req, res) => {
  const j = jobs.get(req.params.id);
  if (!j) return res.status(404).json({ error: 'unknown job' });
  if (j.status !== 'done') return res.status(409).json({ error: `job is ${j.status}` });
  res.header('Content-Type', 'video/mp4');
  res.send(await fs.promises.readFile(j.outPath));
});

export default router;
