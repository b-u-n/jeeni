/**
 * @fileoverview Entrypoint — ported shape from meadowbee/node/bootstrap.js, minus
 * Sentry/Mongo/socket.io. Order: dotenv (from THIS directory) → libraries boot →
 * render pool (unless DJEENI_ROLE=api) → listen.
 */
import dotenv from 'dotenv';
import { fileURLToPath } from 'url';
import { dirname, join } from 'path';
// Load .env from the repo root regardless of cwd.
dotenv.config({ path: join(dirname(fileURLToPath(import.meta.url)), '..', '.env') });

// Silence console.log unless MB_DEBUG=1 (same debug gate as meadowbee).
if (process.env.MB_DEBUG !== '1' && process.env.MB_DEBUG !== 'true') {
  console.log = () => {};
}

import config from './utils/config.js';
import { createApp } from './app.js';
import { bootLibraries } from './services/libraries.js';
import { startPool } from './services/renderPool.js';

await bootLibraries();

if (config.role !== 'api') {
  await startPool();
}

const app = createApp();

// LISTEN_HOST=0.0.0.0 on IPv4-only hosts — binding '::' hangs there (meadowbee lesson).
await app.listen(config.port, config.listenHost);

console.info(`djeeni listening on :${config.port} (role=${config.role})`);

export default app;
