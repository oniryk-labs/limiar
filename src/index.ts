import { loadConfig } from './config.ts';
import { Embedder } from './embedder.ts';
import { createServer } from './server.ts';

async function main(): Promise<void> {
  const config = loadConfig();
  const embedder = new Embedder(config);

  console.log(
    `Loading model "${config.modelId}" (dtype=${config.dtype}, cache=${config.cacheDir})...`
  );
  await embedder.load();

  console.log(
    `Model ready: ${embedder.modelId} (dimensions=${embedder.dimensions}, ` +
      `max_length=${embedder.maxLength}, pooling=${config.pooling}, normalize=${config.normalize})`
  );

  const server = createServer({ embedder, config });

  server.listen(config.port, config.host, () => {
    console.log(`Embeddings server listening on http://${config.host}:${config.port}`);
    console.log(`OpenAI-compatible endpoint: POST http://${config.host}:${config.port}/v1/embeddings`);
  });

  let shuttingDown = false;

  const shutdown = (signal: string): void => {
    if (shuttingDown) {
      return;
    }

    shuttingDown = true;

    console.log(`Received ${signal}, shutting down...`);
    server.close(() => process.exit(0));

    if (typeof server.closeIdleConnections === 'function') {
      server.closeIdleConnections();
    }

    setTimeout(() => process.exit(1), 10000).unref();
  };

  process.on('SIGINT', () => shutdown('SIGINT'));
  process.on('SIGTERM', () => shutdown('SIGTERM'));
}

main().catch((error: unknown) => {
  console.error('Failed to start embeddings server:', error);
  process.exit(1);
});
