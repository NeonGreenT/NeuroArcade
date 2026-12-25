import { defineConfig, Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

/**
 * Localhost-only Live Mentor Bridge (dev server only):
 * - Browser posts live training telemetry to POST /__lab/state
 * - External mentor/CLI reads GET /__lab/state and queues commands via POST /__lab/command
 * - Browser polls GET /__lab/command and applies live updates cleanly!
 */
function neuroLabBridgePlugin(): Plugin {
  let latestState: Record<string, unknown> = { connected: false };
  const commandQueue: Record<string, unknown>[] = [];

  return {
    name: 'neuro-lab-bridge',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        if (!req.url?.startsWith('/__lab/')) return next();

        res.setHeader('Content-Type', 'application/json');

        if (req.url === '/__lab/state' && req.method === 'GET') {
          res.end(JSON.stringify(latestState, null, 2));
          return;
        }

        if (req.url === '/__lab/state' && req.method === 'POST') {
          let body = '';
          req.on('data', (chunk) => (body += chunk));
          req.on('end', () => {
            try {
              latestState = { ...JSON.parse(body), updatedAt: new Date().toISOString() };
              res.end(JSON.stringify({ ok: true }));
            } catch {
              res.statusCode = 400;
              res.end(JSON.stringify({ error: 'Invalid JSON' }));
            }
          });
          return;
        }

        if (req.url === '/__lab/command' && req.method === 'GET') {
          const batch = commandQueue.splice(0, commandQueue.length);
          res.end(JSON.stringify({ commands: batch }));
          return;
        }

        if (req.url === '/__lab/command' && req.method === 'POST') {
          let body = '';
          req.on('data', (chunk) => (body += chunk));
          req.on('end', () => {
            try {
              commandQueue.push(JSON.parse(body));
              res.end(JSON.stringify({ ok: true, queued: commandQueue.length }));
            } catch {
              res.statusCode = 400;
              res.end(JSON.stringify({ error: 'Invalid JSON' }));
            }
          });
          return;
        }

        next();
      });
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss(), neuroLabBridgePlugin()],
  server: {
    port: 5173,
    open: false,
  },
});
