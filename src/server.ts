import http from 'node:http';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { z } from 'zod';

import type { AppConfig } from './config.ts';
import type { EmbedResult } from './embedder.ts';

export class HttpError extends Error {
  readonly status: number;
  readonly type: string;
  readonly param: string | null;
  readonly code: string | null;

  constructor(
    status: number,
    message: string,
    type = 'invalid_request_error',
    param: string | null = null,
    code: string | null = null
  ) {
    super(message);
    this.name = 'HttpError';
    this.status = status;
    this.type = type;
    this.param = param;
    this.code = code;
  }
}

export interface EmbedderLike {
  modelId: string;
  dimensions: number | null;
  embed(texts: string[], options?: { dimensions?: number }): Promise<EmbedResult>;
}

export interface Logger {
  info?: (message: string) => void;
  error?: (...args: unknown[]) => void;
}

export type ServerConfig = Pick<AppConfig, 'maxInputs' | 'maxBodyBytes'>;

export interface CreateServerOptions {
  embedder: EmbedderLike;
  config: ServerConfig;
  logger?: Logger;
}

export function sendJson(res: ServerResponse, status: number, payload: unknown): void {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
  });
  res.end(body);
}

export function sendError(
  res: ServerResponse,
  status: number,
  message: string,
  { type = 'invalid_request_error', param = null, code = null }: {
    type?: string;
    param?: string | null;
    code?: string | null;
  } = {}
): void {
  sendJson(res, status, {
    error: {
      message,
      type,
      param,
      code,
    },
  });
}

export function readJsonBody(req: IncomingMessage, maxBytes: number): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let size = 0;
    let tooLarge = false;

    req.on('data', (chunk: Buffer) => {
      if (tooLarge) {
        return;
      }

      size += chunk.length;

      if (size > maxBytes) {
        tooLarge = true;
        reject(
          new HttpError(
            413,
            `Request body is too large (max ${maxBytes} bytes).`,
            'invalid_request_error',
            null,
            'request_too_large'
          )
        );
        return;
      }

      chunks.push(chunk);
    });

    req.on('end', () => {
      if (tooLarge) {
        return;
      }

      const raw = Buffer.concat(chunks).toString('utf8');

      if (!raw.trim()) {
        reject(new HttpError(400, 'Request body is required.'));
        return;
      }

      try {
        resolve(JSON.parse(raw));
      } catch {
        reject(new HttpError(400, 'Invalid JSON in request body.'));
      }
    });

    req.on('error', reject);
  });
}

export function createEmbeddingRequestSchema(maxInputs: number) {
  return z.object(
    {
      input: z
        .union([z.string(), z.array(z.string())], {
          error: (issue) => {
            if (issue.input === undefined || issue.input === null) {
              return "Missing required parameter: 'input'.";
            }

            return "'input' must be a string or an array of strings.";
          },
        })
        .refine((value) => typeof value === 'string' || value.length > 0, {
          error: "'input' must not be an empty array.",
        })
        .refine((value) => typeof value === 'string' || value.length <= maxInputs, {
          error: `'input' contains too many items (max ${maxInputs}).`,
        }),
      model: z.string().optional(),
      encoding_format: z
        .enum(['float', 'base64'], {
          error: "Invalid 'encoding_format': expected 'float' or 'base64'.",
        })
        .optional(),
      dimensions: z
        .number({ error: "Invalid 'dimensions': expected a positive integer." })
        .int({ error: "Invalid 'dimensions': expected a positive integer." })
        .positive({ error: "Invalid 'dimensions': expected a positive integer." })
        .optional(),
      user: z.string().optional(),
    },
    { error: 'Request body must be a JSON object.' }
  );
}

export interface ParsedEmbeddingRequest {
  inputs: string[];
  encodingFormat: 'float' | 'base64';
  dimensions: number | null;
}

export function parseEmbeddingRequest(
  body: unknown,
  { maxInputs }: { maxInputs: number }
): ParsedEmbeddingRequest {
  const result = createEmbeddingRequestSchema(maxInputs).safeParse(body);

  if (!result.success) {
    const issue = result.error.issues[0];
    const param = issue.path.length > 0 ? String(issue.path[0]) : null;
    throw new HttpError(400, issue.message, 'invalid_request_error', param);
  }

  const { input, encoding_format: encodingFormat, dimensions } = result.data;

  return {
    inputs: typeof input === 'string' ? [input] : input,
    encodingFormat: encodingFormat ?? 'float',
    dimensions: dimensions ?? null,
  };
}

export function encodeFloat32Base64(vector: Float32Array): string {
  return Buffer.from(vector.buffer, vector.byteOffset, vector.byteLength).toString('base64');
}

async function handleEmbeddings(
  req: IncomingMessage,
  res: ServerResponse,
  embedder: EmbedderLike,
  config: ServerConfig
): Promise<void> {
  const body = await readJsonBody(req, config.maxBodyBytes);
  const { inputs, encodingFormat, dimensions } = parseEmbeddingRequest(body, {
    maxInputs: config.maxInputs,
  });

  if (embedder.dimensions === null) {
    throw new HttpError(503, 'Model is not ready.', 'server_error');
  }

  if (dimensions !== null && dimensions > embedder.dimensions) {
    throw new HttpError(
      400,
      `'dimensions' (${dimensions}) must be less than or equal to the model dimensions (${embedder.dimensions}).`,
      'invalid_request_error',
      'dimensions'
    );
  }

  const result = await embedder.embed(inputs, { dimensions: dimensions ?? undefined });

  const data = result.vectors.map((vector, index) => ({
    object: 'embedding',
    index,
    embedding: encodingFormat === 'base64' ? encodeFloat32Base64(vector) : Array.from(vector),
  }));

  sendJson(res, 200, {
    object: 'list',
    data,
    model: embedder.modelId,
    usage: {
      prompt_tokens: result.promptTokens,
      total_tokens: result.totalTokens,
    },
  });
}

export function createServer({ embedder, config, logger = console }: CreateServerOptions) {
  const createdAt = Math.floor(Date.now() / 1000);

  return http.createServer(async (req, res) => {
    const startedAt = process.hrtime.bigint();
    const method = req.method || 'GET';
    const url = new URL(req.url || '/', 'http://localhost');
    const pathname = url.pathname;

    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');

    let status = 200;

    try {
      if (method === 'OPTIONS') {
        status = 204;
        res.writeHead(204);
        res.end();
        return;
      }

      if (method === 'POST' && pathname === '/v1/embeddings') {
        await handleEmbeddings(req, res, embedder, config);
        return;
      }

      if (method === 'GET' && pathname === '/v1/models') {
        sendJson(res, 200, {
          object: 'list',
          data: [
            {
              id: embedder.modelId,
              object: 'model',
              created: createdAt,
              owned_by: 'local',
            },
          ],
        });
        return;
      }

      if (method === 'GET' && pathname === '/health') {
        sendJson(res, 200, {
          status: 'ok',
          model: embedder.modelId,
          dimensions: embedder.dimensions,
        });
        return;
      }

      if (method === 'GET' && pathname === '/') {
        sendJson(res, 200, {
          name: 'embeddings-server',
          model: embedder.modelId,
          dimensions: embedder.dimensions,
          endpoints: ['POST /v1/embeddings', 'GET /v1/models', 'GET /health'],
        });
        return;
      }

      const knownPaths = new Set(['/v1/embeddings', '/v1/models', '/health', '/']);

      if (knownPaths.has(pathname)) {
        status = 405;
        sendError(res, 405, `Method ${method} not allowed for ${pathname}.`);
        return;
      }

      status = 404;
      sendError(res, 404, `Unknown endpoint: ${method} ${pathname}.`);
    } catch (error) {
      if (res.headersSent) {
        return;
      }

      if (error instanceof HttpError) {
        status = error.status;
        sendError(res, error.status, error.message, {
          type: error.type,
          param: error.param,
          code: error.code,
        });
      } else {
        status = 500;

        if (logger && typeof logger.error === 'function') {
          logger.error('Unhandled error while processing request:', error);
        }

        sendError(res, 500, 'Internal server error.', { type: 'server_error' });
      }
    } finally {
      const durationMs = Number(process.hrtime.bigint() - startedAt) / 1e6;

      if (logger && typeof logger.info === 'function') {
        logger.info(`${method} ${pathname} ${status} ${durationMs.toFixed(1)}ms`);
      }
    }
  });
}
