/**
 * @fileoverview GCS helpers — ported from meadowbee/node/utils/gcs.js. Two buckets:
 *
 *  - AVATAR bucket (`STORAGE_GCS_BUCKET`, uniform public read behind the CDN) —
 *    versioned avatar libraries (backing clips, lips.pack, atlases, manifests).
 *  - RENDER-CACHE bucket (`STORAGE_GCS_RENDER_CACHE_BUCKET`) — content-addressed
 *    finished renders (`renders/<sha256>.mp4`), public read via CDN.
 *
 * PROD authenticates with the VM's attached service account (ADC via the metadata
 * server) — no key material in env. Off the VM, `STORAGE_GCS_CREDENTIALS_JSON`
 * (inline SA key) or `GOOGLE_APPLICATION_CREDENTIALS` (key-file path) are honored.
 * Every helper is a graceful no-op (null/false) when its bucket isn't configured.
 * NB: env is read at call time (lazily) — ESM hoists imports above dotenv.config().
 */
import { Storage } from '@google-cloud/storage';
import config from './config.js';

let _storage = null; // null = uninitialized; false = disabled; else Storage
let _avatarBucket = null;
let _cacheBucket = null;

function storage() {
  if (_storage === null) {
    try {
      const opts = {};
      const raw = process.env.STORAGE_GCS_CREDENTIALS_JSON;
      const isProd = config.isProd;
      if (!isProd && raw && raw.trim().startsWith('{')) {
        opts.credentials = JSON.parse(raw);
      } else if (!isProd && !process.env.GOOGLE_APPLICATION_CREDENTIALS) {
        _storage = false;
        return null;
      }
      if (process.env.STORAGE_GCS_PROJECT_ID) opts.projectId = process.env.STORAGE_GCS_PROJECT_ID;
      _storage = new Storage(opts); // opts empty in PROD → ADC (the attached SA)
    } catch (e) {
      console.error('[gcs] init failed (storage disabled):', e.message);
      _storage = false;
    }
  }
  return _storage || null;
}

function avatarBucket() {
  if (_avatarBucket === null) {
    const s = storage();
    _avatarBucket = s && config.gcsBucket ? s.bucket(config.gcsBucket) : false;
  }
  return _avatarBucket || null;
}

function cacheBucket() {
  if (_cacheBucket === null) {
    const s = storage();
    const name = config.gcsRenderCacheBucket || config.gcsBucket;
    _cacheBucket = s && name ? s.bucket(name) : false;
  }
  return _cacheBucket || null;
}

export function gcsEnabled() {
  return Boolean(avatarBucket());
}

/** Public URL for an avatar-bucket object (CDN base wins when configured). */
export function publicUrl(key) {
  if (config.cdnBase) return `${config.cdnBase.replace(/\/+$/, '')}/${key}`;
  const b = avatarBucket();
  return b ? `https://storage.googleapis.com/${b.name}/${key}` : '';
}

/** Download an avatar-bucket object to a local file. True on success. */
export async function downloadTo(key, destination) {
  const b = avatarBucket();
  if (!b) return false;
  try {
    await b.file(key).download({ destination });
    return true;
  } catch (e) {
    console.error('[gcs] download failed for', key, ':', e.message);
    return false;
  }
}

/** Read a small avatar-bucket object into memory (JSON manifests). Null when disabled/missing. */
export async function readObject(key) {
  const b = avatarBucket();
  if (!b) return null;
  try {
    const [buf] = await b.file(key).download();
    return buf;
  } catch (e) {
    console.error('[gcs] read failed for', key, ':', e.message);
    return null;
  }
}

/** Upload bytes/file to the render-cache bucket. Returns the public URL or null. */
export async function uploadRender(localPath, key, contentType = 'video/mp4') {
  const b = cacheBucket();
  if (!b) return null;
  try {
    await b.upload(localPath, { destination: key, contentType, resumable: false, validation: false });
    return publicUrl(key);
  } catch (e) {
    console.error('[gcs] render upload failed:', e.message);
    return null;
  }
}

/** Does a cached render exist? Returns the public URL or null. */
export async function renderCacheUrl(key) {
  const b = cacheBucket();
  if (!b) return null;
  try {
    const [exists] = await b.file(key).exists();
    return exists ? publicUrl(key) : null;
  } catch {
    return null;
  }
}

export default { gcsEnabled, publicUrl, downloadTo, readObject, uploadRender, renderCacheUrl };
