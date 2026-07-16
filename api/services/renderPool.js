/**
 * @fileoverview Python compositor worker pool. Spawns config.workers persistent
 * processes (render/worker.py), speaks newline-delimited JSON over stdin/stdout
 * (Phase 2 upgrades the result channel to framed binary fMP4 fragments), dispatches
 * jobs FIFO to idle workers, respawns on crash. Timeout/abort pattern follows
 * meadowbee's interviewRunpod.js runsync client.
 */
import { spawn } from 'child_process';
import path from 'path';
import { fileURLToPath } from 'url';
import config from '../utils/config.js';
import { getAvatar } from './libraries.js';

const REPO_ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const JOB_TIMEOUT_MS = 120000;

/** @type {Array<{proc, ready, busy, buf, current}>} */
const workers = [];
/** FIFO of {job, resolve, reject, timer} */
const queue = [];

function lipsDirFor() {
  // Phase 1: one avatar per pod; the worker loads a single library at boot.
  const avatar = getAvatar(config.avatars[0]);
  return avatar ? avatar.lipsDir : null;
}

function dispatch() {
  if (!queue.length) return;
  const w = workers.find((x) => x.ready && !x.busy);
  if (!w) return;
  const item = queue.shift();
  w.busy = true;
  w.current = item;
  item.timer = setTimeout(() => {
    // Hung job: kill the worker (respawn handles recovery), fail the request.
    try { w.proc.kill(); } catch { /* already dead */ }
  }, JOB_TIMEOUT_MS);
  w.proc.stdin.write(`${JSON.stringify(item.job)}\n`);
}

function handleLine(w, line) {
  let msg;
  try { msg = JSON.parse(line); } catch { return; }
  if (msg.ready) {
    w.ready = true;
    console.info(`[pool] worker ready (${msg.libFrames} lip frames)`);
    dispatch();
    return;
  }
  const item = w.current;
  if (!item) return;
  clearTimeout(item.timer);
  w.busy = false;
  w.current = null;
  if (msg.ok) item.resolve(msg.stats);
  else item.reject(new Error(msg.error || 'render failed'));
  dispatch();
}

function spawnWorker() {
  const lipsDir = lipsDirFor();
  if (!lipsDir) {
    console.error('[pool] no avatar library available — worker not spawned');
    return null;
  }
  const proc = spawn(config.python, ['-m', 'render.worker'], {
    cwd: REPO_ROOT,
    env: { ...process.env, DJEENI_LIPS_DIR: lipsDir },
    stdio: ['pipe', 'pipe', 'inherit'],
  });
  const w = { proc, ready: false, busy: false, buf: '', current: null };
  proc.stdout.on('data', (chunk) => {
    w.buf += chunk.toString('utf8');
    let nl;
    while ((nl = w.buf.indexOf('\n')) >= 0) {
      const line = w.buf.slice(0, nl).trim();
      w.buf = w.buf.slice(nl + 1);
      if (line) handleLine(w, line);
    }
  });
  proc.on('exit', (code) => {
    console.error(`[pool] worker exited (${code})`);
    const idx = workers.indexOf(w);
    if (idx >= 0) workers.splice(idx, 1);
    if (w.current) {
      clearTimeout(w.current.timer);
      w.current.reject(new Error('render worker died'));
    }
    // Respawn unless shutting down.
    if (!shuttingDown) {
      const nw = spawnWorker();
      if (nw) workers.push(nw);
    }
  });
  return w;
}

let shuttingDown = false;

export async function startPool() {
  const n = config.workers;
  for (let i = 0; i < n; i += 1) {
    const w = spawnWorker();
    if (w) workers.push(w);
  }
  if (!workers.length) {
    console.error('[pool] started with ZERO workers — renders will fail');
    return;
  }
  // Wait for at least one ready worker (library load).
  await new Promise((resolve) => {
    const check = setInterval(() => {
      if (workers.some((w) => w.ready)) { clearInterval(check); resolve(); }
    }, 200);
  });
  console.info(`[pool] ${workers.length} workers spawned`);
}

export function poolReady() {
  return workers.some((w) => w.ready);
}

/** Run one render job. Resolves with the worker's stats. */
export function runJob(job) {
  return new Promise((resolve, reject) => {
    queue.push({ job, resolve, reject, timer: null });
    dispatch();
  });
}

process.on('exit', () => {
  shuttingDown = true;
  for (const w of workers) {
    try { w.proc.kill(); } catch { /* fine */ }
  }
});
