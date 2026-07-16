/**
 * @fileoverview Cross-cutting hyper-express middleware: CORS + body parsing.
 * Ported from meadowbee/node/middleware/http.js (same uWS gotchas apply).
 *
 * ASYNC MIDDLEWARE CONTRACT (repo-wide rule, inherited from meadowbee): async
 * middlewares must NOT call next() — hyper-express advances on promise resolution.
 * To continue, `return`; to stop, send a response.
 */
import config from '../utils/config.js';

/**
 * CORS. djeeni is an API-key service (no cookies), so credentials are NOT enabled
 * and a wildcard is fine when no origin allowlist is configured. With CORS_ORIGINS
 * set, only listed origins are reflected.
 * @returns {(req, res, next) => void}
 */
export function corsMiddleware() {
  return function cors(req, res, next) {
    const origins = config.corsOrigins;
    const origin = req.headers.origin;
    if (!origins.length) {
      res.header('Access-Control-Allow-Origin', '*');
    } else if (origin && origins.includes(origin)) {
      res.header('Access-Control-Allow-Origin', origin);
      res.header('Vary', 'Origin');
    }
    res.header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
    res.header(
      'Access-Control-Allow-Headers',
      req.headers['access-control-request-headers'] || 'Content-Type, X-API-Key'
    );
    res.header('Access-Control-Expose-Headers',
      'X-Djeeni-End-Node, X-Djeeni-Duration-Ms, X-Djeeni-Cache, X-Djeeni-Node-Fallbacks');
    if (req.method === 'OPTIONS') {
      return res.status(204).send('');
    }
    next();
  };
}

/**
 * Body parsing — uWS/hyper-express does not auto-parse bodies. JSON only (djeeni's
 * API is JSON-in, video-out). GET/HEAD/OPTIONS get an empty body. Raw bytes kept on
 * req.rawBody (cache keys hash the exact payload).
 * @returns {(req, res) => Promise<void>}
 */
export function bodyParser() {
  // async middleware: hyper-express advances on promise resolution — do NOT call next().
  return async function body(req, res) {
    req.body = {};
    const method = req.method;
    if (method === 'GET' || method === 'HEAD' || method === 'OPTIONS') {
      return;
    }
    const contentType = (req.headers['content-type'] || '').toLowerCase();
    try {
      if (contentType.includes('application/json')) {
        const buf = await req.buffer();
        req.rawBody = buf;
        req.body = buf && buf.length ? JSON.parse(buf.toString('utf8')) : {};
      }
    } catch {
      req.body = {};
    }
  };
}
