/**
 * @fileoverview GET /v1/avatars — the avatars this pod serves, with library shape.
 */
import HyperExpress from 'hyper-express';
import path from 'path';
import { listAvatars, getAvatar } from '../services/libraries.js';
import { VISEMES } from '../services/visemeMap.js';

const router = new HyperExpress.Router();

/** Dev asset serving (no CDN configured): backing clips + plan-mode atlases.
 * Traversal-guarded: basename only, fixed roots. In prod these come from the CDN. */
function serveAsset(res, dir, file, type) {
  const safe = path.basename(file);
  res.header('Content-Type', type);
  res.header('Cache-Control', 'public, max-age=86400');
  return res.file(path.join(dir, safe));
}

router.get('/:name/assets/backing/:file', (req, res) => {
  const a = getAvatar(req.params.name);
  if (!a) return res.status(404).json({ error: 'unknown avatar' });
  return serveAsset(res, a.backingDir, req.params.file, 'video/mp4');
});

router.get('/:name/assets/atlas/:file', (req, res) => {
  const a = getAvatar(req.params.name);
  if (!a) return res.status(404).json({ error: 'unknown avatar' });
  return serveAsset(res, path.join(a.lipsDir, 'atlas'), req.params.file, 'image/webp');
});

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
