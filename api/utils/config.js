/**
 * @fileoverview Every env var djeeni reads, in one place, read lazily (ESM hoists
 * imports above dotenv.config(), so never capture process.env at module top level).
 *
 * Convention ported from meadowbee/node: MODE=PROD gates prod behavior; $PORT is set
 * by the platform (8080 behind the TLS-terminating LB); LISTEN_HOST=0.0.0.0 on
 * IPv4-only hosts (binding '::' hangs there).
 */
import path from 'path';
import os from 'os';

const num = (v, d) => (Number.isFinite(Number(v)) ? Number(v) : d);

export default {
  get isProd() { return process.env.MODE === 'PROD'; },
  get port() { return num(process.env.PORT, this.isProd ? 8080 : 5656); },
  get listenHost() { return process.env.LISTEN_HOST || '::'; },

  /** [{key, name, rps}] — parsed from DJEENI_API_KEYS (JSON). Empty = auth disabled (dev). */
  get apiKeys() {
    try { return JSON.parse(process.env.DJEENI_API_KEYS || '[]'); } catch { return []; }
  },

  /** Local mirror of the GCS avatar prefix (synced at boot; also the dev library source). */
  get dataDir() {
    return process.env.DJEENI_DATA_DIR
      || path.join(os.homedir(), '.djeeni', 'data');
  },
  /** Comma-separated avatar names this pod serves. */
  get avatars() {
    return (process.env.DJEENI_AVATARS || 'businesswoman55').split(',').map((s) => s.trim()).filter(Boolean);
  },

  /** api = HTTP only (plan mode / cache hits); render = adds the Python worker pool. */
  get role() { return process.env.DJEENI_ROLE || 'all'; },
  get workers() { return num(process.env.DJEENI_WORKERS, Math.max(1, os.cpus().length - 1)); },

  get gcsBucket() { return process.env.STORAGE_GCS_BUCKET || ''; },
  get gcsRenderCacheBucket() { return process.env.STORAGE_GCS_RENDER_CACHE_BUCKET || ''; },
  get cdnBase() { return process.env.DJEENI_CDN_BASE_URL || ''; },

  get streamStallTimeoutMs() { return num(process.env.STREAM_STALL_TIMEOUT_MS, 30000); },
  get python() { return process.env.DJEENI_PYTHON || 'python3'; },

  /**
   * Composite resolution as a fraction of the backing's NATIVE size, when the request
   * doesn't specify one.
   *
   * Default is 1.0 because the shrink now lives in the library: businesswoman55's
   * backing clips are 128x128 (the 256 original is archived as businesswoman55_256).
   * These two mechanisms COMPOUND — 128 backing at renderScale 0.5 renders 64x64 —
   * so with a pre-shrunk library this must stay 1.0. Set it below 1.0 only for a
   * library still at its full native resolution.
   *
   * Per-request `renderScale` overrides this. mode=plan ignores it entirely — the
   * client composites at native res from the full-size atlases.
   */
  get renderScale() { return num(process.env.DJEENI_RENDER_SCALE, 1.0); },

  get corsOrigins() {
    return (process.env.CORS_ORIGINS || '').split(',').map((s) => s.trim()).filter(Boolean);
  },
};
