/**
 * @fileoverview GET /v1/avatars — the avatars this pod serves, with library shape.
 */
import HyperExpress from 'hyper-express';
import { listAvatars, getAvatar } from '../services/libraries.js';
import { VISEMES } from '../services/visemeMap.js';

const router = new HyperExpress.Router();

router.get('/', (req, res) => {
  res.json({ avatars: listAvatars(), visemes: VISEMES });
});

router.get('/:name/manifest', (req, res) => {
  const a = getAvatar(req.params.name);
  if (!a) return res.status(404).json({ error: 'unknown avatar' });
  res.header('Cache-Control', 'public, max-age=3600');
  res.json({
    name: a.name,
    fps: 25,
    nodes: a.angles,
    homeNode: a.homeNode,
    dLevels: a.dLevels,
    clipSecs: a.clipSecs,
  });
});

export default router;
