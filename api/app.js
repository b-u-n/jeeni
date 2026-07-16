/**
 * @fileoverview hyper-express application factory — skeleton ported from
 * meadowbee/node/app.js, stripped to the lean API-key service djeeni is:
 * no Mongo, no sessions/passport, no socket.io, no MCP/admin.
 *
 * Middleware order: CORS → body → API-key auth → routes → 404 → error.
 * Construction is side-effect-free (no listen, no worker spawn) so the HTTP layer
 * boot-tests independently; bootstrap.js wires the render pool and listens.
 */
import HyperExpress from 'hyper-express';
import { corsMiddleware, bodyParser } from './middleware/http.js';
import { apiKeyAuth } from './middleware/auth.js';
import apiRoutes from './routes/index.js';

/**
 * @returns {HyperExpress.Server}
 */
export function createApp() {
  // djeeni always sits behind a TLS-terminating LB (or is plain-HTTP dev) — it never
  // self-terminates TLS, unlike meadowbee's single-VM legacy path.
  // max_body_length: request bodies carry base64 audio (a 45s 24kHz wav ≈ 2.9MB b64);
  // 32MB leaves headroom without inviting abuse.
  const app = new HyperExpress.Server({ max_body_length: 32 * 1024 * 1024 });

  app.use(corsMiddleware());
  app.use(bodyParser());
  app.use(apiKeyAuth());

  app.use('/', apiRoutes);

  app.set_not_found_handler((req, res) => {
    res.status(404).json({ error: 'not found' });
  });

  app.set_error_handler((req, res, error) => {
    console.error('Error:', error);
    if (!res.completed) {
      res.status(500).json({ error: 'internal server error' });
    }
  });

  return app;
}

export default createApp;
