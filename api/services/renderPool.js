/**
 * @fileoverview Python compositor worker pool. Spawns config.workers persistent
 * processes (render/worker.py). Jobs go in as newline-delimited JSON on stdin; ALL
 * worker output is framed binary on stdout:
 *
 *     frame = 4-byte BE length | 1-byte type | body
 *     'J' = JSON control (ready / result / error), 'F' = fMP4 fragment bytes
 *
 * Backpressure: pausing the child's stdout stream lets the OS pipe fill, which
 * blocks the worker's relay thread → ffmpeg → compositor. dispatch() is FIFO;
 * crashed workers respawn; hung jobs die by timeout (stream stalls are the route's
 * watchdog via handle.abort()).
 */
import { spawn } from 'child_process';
import path from 'path';
import { fileURLToPath } from 'url';
import config from '../utils/config.js';
import { getAvatar } from './libraries.js';

const REPO_ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const JOB_TIMEOUT_MS = 300000;

/** @type {Array<{proc, ready, busy, buf, current}>} */
const workers = [];
/** FIFO of job items */
const queue = [];
let shuttingDown = false;

function lipsDirFor() {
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
  item.worker = w;
  item.timer = setTimeout(() => {
    try { w.proc.kill(); } catch { /* already dead */ }
  }, JOB_TIMEOUT_MS);
  w.proc.stdin.write(`${JSON.stringify(item.job)}\n`);
}

function finish(w, err, stats) {
  const item = w.current;
  if (!item) return;
  clearTimeout(item.timer);
  w.busy = false;
  w.current = null;
  if (err) item.reject(err);
  else item.resolve(stats);
  dispatch();
}

function handleFrame(w, kind, body) {
  if (kind === 0x46 /* 'F' */) {
    if (w.current?.onFragment) {
      const keepGoing = w.current.onFragment(body);
      if (keepGoing === false) w.proc.stdout.pause();
    }
    return;
  }
  // 'J' control
  let msg;
  try { msg = JSON.parse(body.toString('utf8')); } catch { return; }
  if (msg.ready) {
    w.ready = true;
    console.info(`[pool] worker ready (${msg.libFrames} lip frames)`);
    dispatch();
    return;
  }
  if (msg.ok) finish(w, null, msg.stats);
  else finish(w, new Error(msg.error || 'render failed'), null);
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
  const w = { proc, ready: false, busy: false, buf: Buffer.alloc(0), current: null };
  proc.stdout.on('data', (chunk) => {
    w.buf = w.buf.length ? Buffer.concat([w.buf, chunk]) : chunk;
    while (w.buf.length >= 4) {
      const len = w.buf.readUInt32BE(0);
      if (w.buf.length < 4 + len) break;
      const kind = w.buf[4];
      const body = w.buf.subarray(5, 4 + len);
      w.buf = w.buf.subarray(4 + len);
      handleFrame(w, kind, body);
    }
  });
  proc.on('exit', (code) => {
    console.error(`[pool] worker exited (${code})`);
    const idx = workers.indexOf(w);
    if (idx >= 0) workers.splice(idx, 1);
    finish(w, new Error('render worker died'), null);
    if (!shuttingDown) {
      const nw = spawnWorker();
      if (nw) workers.push(nw);
    }
  });
  return w;
}

export async function startPool() {
  for (let i = 0; i < config.workers; i += 1) {
    const w = spawnWorker();
    if (w) workers.push(w);
  }
  if (!workers.length) {
    console.error('[pool] started with ZERO workers — renders will fail');
    return;
  }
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

/**
 * Run one render job.
 * @param {object} job worker job JSON (outPath null = stream)
 * @param {(buf: Buffer) => boolean|void} [onFragment] stream mode: receives each
 *        fragment chunk; return false to pause the worker until handle.resume()
 * @returns {{promise: Promise<object>, resume: () => void, abort: () => void}}
 */
export function runJob(job, onFragment = null) {
  let item;
  const promise = new Promise((resolve, reject) => {
    item = { job, resolve, reject, timer: null, worker: null, onFragment };
    queue.push(item);
    dispatch();
  });
  return {
    promise,
    resume() { item.worker?.proc.stdout.resume(); },
    abort() {
      try { item.worker?.proc.kill(); } catch { /* fine */ }
    },
  };
}

process.on('exit', () => {
  shuttingDown = true;
  for (const w of workers) {
    try { w.proc.kill(); } catch { /* fine */ }
  }
});
