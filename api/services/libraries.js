/**
 * @fileoverview Avatar library registry. Loads each avatar's backing manifest
 * (clips.json graph + angles.json home pose) into memory at boot and knows where the
 * on-disk assets live (backing mp4s + sidecars, lips pack/PNG library).
 *
 * Sources, in precedence order:
 *   1. Dev overrides: DJEENI_BACKING_DIR / DJEENI_LIPS_DIR point straight at existing
 *      local libraries (meadowbee-interviews backing lib, prototype lip library) —
 *      Phase-1 development without GCS or packing.
 *   2. The local data dir (config.dataDir/avatars/<name>/<version>/...), synced from
 *      GCS at boot (Phase 3).
 */
import fs from 'fs';
import path from 'path';
import config from '../utils/config.js';
import { LEAD_S, FPS, FRAME_REPEAT } from './schedule.js';
import { gcsEnabled, readObject, downloadTo } from '../utils/gcs.js';

/** name -> {name, backingDir, lipsDir, manifest, angles, homeNode, clipSecs, dLevels, index} */
const registry = new Map();

function loadBackingManifest(backingDir) {
  const man = JSON.parse(fs.readFileSync(path.join(backingDir, 'clips.json'), 'utf8'));
  // Index: `${startId}:${d}` -> [clips] (same shape as meadowbee's Planner.load).
  const index = new Map();
  const ds = new Set();
  for (const c of man.clips) {
    const key = `${Number(c.start_id)}:${Number(c.d)}`;
    if (!index.has(key)) index.set(key, []);
    index.get(key).push(c);
    ds.add(Number(c.d));
  }
  let home = [-0.56, 6.44];
  try {
    const am = JSON.parse(fs.readFileSync(path.join(backingDir, '..', 'angles.json'), 'utf8'));
    const hp = am.home_pose_deg || {};
    home = [hp.yaw ?? home[0], hp.pitch ?? home[1]];
  } catch { /* keep default */ }
  let homeNode = 0;
  let best = Infinity;
  man.angles.forEach((a, i) => {
    const c = (a[0] - home[0]) ** 2 + (a[1] - home[1]) ** 2;
    if (c < best) { best = c; homeNode = i; }
  });
  return {
    manifest: man,
    angles: man.angles,
    clipSecs: Number(man.clip_secs ?? 3.0),
    frameRepeat: frameRepeatOf(man),
    qp: man.qp == null ? null : Number(man.qp),
    dLevels: [...ds].sort((a, b) => a - b),
    index,
    homeNode,
  };
}

export function frameRepeatOf(man) {
  if (man.fps == null) return FRAME_REPEAT;
  const r = FPS / Number(man.fps);
  if (!Number.isInteger(r) || r < 1) throw new Error(`backing fps ${man.fps} does not divide output fps ${FPS}`);
  return r;
}

function resolveDirs(name) {
  // version is carried out of here because mode=plan hands asset URLs to a client:
  // publish.py uploads under avatars/<name>/<version>/..., so the plan must name the
  // same prefix or every URL in it 404s against the CDN. null = env-dir dev mode,
  // which has no version and is served from disk by /v1/avatars/:name/assets.
  if (process.env.DJEENI_BACKING_DIR && process.env.DJEENI_LIPS_DIR) {
    return {
      backingDir: process.env.DJEENI_BACKING_DIR,
      lipsDir: process.env.DJEENI_LIPS_DIR,
      version: null,
    };
  }
  const base = path.join(config.dataDir, 'avatars', name);
  // pick highest version dir present
  let version = null;
  try {
    version = fs.readdirSync(base).filter((d) => !d.startsWith('.')).sort().pop() || null;
  } catch { /* absent */ }
  if (!version) return null;
  return {
    backingDir: path.join(base, version, 'backing'),
    lipsDir: path.join(base, version, 'lips'),
    version,
  };
}

/**
 * Sync one avatar's library from GCS into the local data dir (checksum-gated by
 * size — generation/publish.py writes sizes into manifest.json). No-op when GCS
 * is unconfigured or the avatar isn't in the bucket index.
 */
async function syncAvatar(name) {
  if (!gcsEnabled()) return false;
  const idxBuf = await readObject('avatars/index.json');
  if (!idxBuf) return false;
  const entry = JSON.parse(idxBuf.toString('utf8')).avatars?.find((a) => a.name === name);
  if (!entry) return false;
  const version = entry.currentVersion;
  const prefix = `avatars/${name}/${version}`;
  const manBuf = await readObject(`${prefix}/manifest.json`);
  if (!manBuf) return false;
  const man = JSON.parse(manBuf.toString('utf8'));
  const base = path.join(config.dataDir, 'avatars', name, version);
  let downloaded = 0;
  for (const [rel, size] of Object.entries(man.files || {})) {
    const dest = path.join(base, rel);
    try {
      if (fs.statSync(dest).size === size) continue; // already current
    } catch { /* absent */ }
    fs.mkdirSync(path.dirname(dest), { recursive: true });
    const ok = await downloadTo(`${prefix}/${rel}`, dest);
    if (!ok) throw new Error(`download failed: ${prefix}/${rel}`);
    downloaded += 1;
  }
  fs.writeFileSync(path.join(base, 'manifest.json'), manBuf);
  console.info(`[libraries] synced '${name}' ${version} (${downloaded} objects fetched)`);
  return true;
}

export async function bootLibraries() {
  for (const name of config.avatars) {
    let dirs = resolveDirs(name);
    if (!dirs || !fs.existsSync(path.join(dirs.backingDir, 'clips.json'))) {
      // Not local — try the bucket.
      const synced = await syncAvatar(name).catch((e) => {
        console.error(`[libraries] GCS sync failed for '${name}':`, e.message);
        return false;
      });
      dirs = synced ? resolveDirs(name) : null;
    }
    if (!dirs || !fs.existsSync(path.join(dirs.backingDir, 'clips.json'))) {
      console.error(`[libraries] avatar '${name}' not found locally (backing clips.json missing) — skipping`);
      continue;
    }
    const backing = loadBackingManifest(dirs.backingDir);
    // Lip-library pose bins (lips.json "nodes") — the node track selects among THESE,
    // not the backing angles (same 12 head nodes for businesswoman55, but the lip
    // manifest is authoritative). Only the key is kept; the frames stay in Python.
    let lipNodes = [];
    let leadS = LEAD_S;
    try {
      const lm = JSON.parse(fs.readFileSync(path.join(dirs.lipsDir, 'lips.json'), 'utf8'));
      lipNodes = lm.nodes || [];
      if (Number.isFinite(Number(lm.lead_s))) leadS = Number(lm.lead_s);
    } catch {
      console.error(`[libraries] '${name}': lips.json unreadable — node track will be single-bin`);
    }

    // Plan-mode assets (all optional — mode=plan 501s without them):
    // lip entry METADATA (from the pack index, already monotone re-ranked),
    // atlas manifest, and the merged per-clip tracks (boxes/centers/rolls).
    let lipIndex = null;
    let atlases = null;
    let tracks = null;
    try {
      const idx = JSON.parse(fs.readFileSync(path.join(dirs.lipsDir, 'lips.pack.idx.json'), 'utf8'));
      lipIndex = new Map();
      if (!lipNodes.length) lipNodes = idx.nodes || [];
      for (const e of idx.entries) {
        const key = `${e.node}:${e.viseme}`;
        if (!lipIndex.has(key)) lipIndex.set(key, []);
        lipIndex.get(key).push(e);
      }
      for (const lst of lipIndex.values()) lst.sort((a, b) => a.openness - b.openness);
    } catch { /* pack not built */ }
    try {
      atlases = JSON.parse(fs.readFileSync(path.join(dirs.lipsDir, 'atlas', 'atlases.json'), 'utf8'));
    } catch { /* atlases not built */ }
    try {
      tracks = JSON.parse(fs.readFileSync(path.join(dirs.lipsDir, 'tracks.json'), 'utf8'));
    } catch { /* tracks not merged */ }

    registry.set(name, { name, ...dirs, ...backing, lipNodes, leadS, lipIndex, atlases, tracks });
    console.info(`[libraries] loaded '${name}': ${backing.manifest.clips.length} clips, `
      + `${backing.angles.length} nodes, d-levels [${backing.dLevels.join(',')}], lead ${leadS}s`);
  }
}

export function getAvatar(name) {
  return registry.get(name) || null;
}

export function listAvatars() {
  return [...registry.values()].map((a) => ({
    name: a.name,
    nodes: a.angles.length,
    dLevels: a.dLevels,
    clipSecs: a.clipSecs,
    clips: a.manifest.clips.length,
  }));
}

export function ready() {
  return registry.size > 0;
}
