/**
 * @fileoverview Route aggregator (pattern from meadowbee/node/routes/index.js).
 */
import HyperExpress from 'hyper-express';
import avatarsRoutes from './avatars.js';
import rendersRoutes from './renders.js';
import jobsRoutes from './jobs.js';
import * as libraries from '../services/libraries.js';
import { poolReady } from '../services/renderPool.js';
import config from '../utils/config.js';

const router = new HyperExpress.Router();

router.get('/health', (req, res) => {
  res.json({ ok: true });
});

router.get('/health/ready', (req, res) => {
  const libsOk = libraries.ready();
  const poolOk = config.role === 'api' || poolReady();
  if (libsOk && poolOk) return res.json({ ready: true });
  return res.status(503).json({ ready: false, libraries: libsOk, pool: poolOk });
});

router.use('/v1/avatars', avatarsRoutes);
router.use('/v1/renders', rendersRoutes);
router.use('/v1/jobs', jobsRoutes);

export default router;
