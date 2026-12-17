import assert from 'node:assert/strict';
import type { Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { after, before, describe, it } from 'node:test';

import { loadConfig } from '../src/config.ts';
import { normalizeVector } from '../src/embedder.ts';
import { createServer, encodeFloat32Base64, parseEmbeddingRequest } from '../src/server.ts';
import type { EmbedderLike, Logger } from '../src/server.ts';

interface EmbeddingResponse {
  object: string;
  model: string;
  data: Array<{ object: string; index: number; embedding: number[] | string }>;
  usage: { prompt_tokens: number; total_tokens: number };
}

interface ErrorResponse {
  error: { message: string; type: string; param: string | null; code: string | null };
}

interface HealthResponse {
  status: string;
  model: string;
  dimensions: number;
}

interface ModelsResponse {
  object: string;
  data: Array<{ id: string; object: string; created: number; owned_by: string }>;
}

async function parseJson<T>(response: Response): Promise<T> {
  return (await response.json()) as T;
}

function createFakeEmbedder({
  dimensions = 4,
  modelId = 'fake/model',
}: { dimensions?: number; modelId?: string } = {}): EmbedderLike {
  return {
    modelId,
    dimensions,
    async embed(texts, { dimensions: target } = {}) {
      const outDimensions = target ?? dimensions;
      const vectors = texts.map((text, index) => {
        const vector = new Float32Array(dimensions);
        vector[0] = text.length + index;
        vector[1] = 1;
        return normalizeVector(vector.subarray(0, outDimensions));
      });
      const promptTokens = texts.length * 3;
      return {
        vectors,
        dimensions: outDimensions,
        promptTokens,
        totalTokens: promptTokens,
      };
    },
  };
}

async function startTestServer(
  embedder: EmbedderLike
): Promise<{ server: Server; baseUrl: string }> {
  const config = {
    maxInputs: 4,
    maxBodyBytes: 1024,
  };
  const quietLogger: Logger = { info() {}, error() {} };
  const server = createServer({ embedder, config, logger: quietLogger });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address() as AddressInfo;
  return { server, baseUrl: `http://127.0.0.1:${address.port}` };
}

describe('parseEmbeddingRequest', () => {
  it('accepts a string and returns a single-item input list', () => {
    assert.deepEqual(parseEmbeddingRequest({ input: 'hello' }, { maxInputs: 4 }), {
      inputs: ['hello'],
      encodingFormat: 'float',
      dimensions: null,
    });
  });

  it('accepts an array of strings with base64 and dimensions', () => {
    assert.deepEqual(
      parseEmbeddingRequest(
        { input: ['a', 'b'], encoding_format: 'base64', dimensions: 2 },
        { maxInputs: 4 }
      ),
      { inputs: ['a', 'b'], encodingFormat: 'base64', dimensions: 2 }
    );
  });

  it('rejects invalid input', () => {
    assert.throws(() => parseEmbeddingRequest({}, { maxInputs: 4 }), /Missing required parameter/);
    assert.throws(() => parseEmbeddingRequest({ input: [] }, { maxInputs: 4 }), /empty array/);
    assert.throws(
      () => parseEmbeddingRequest({ input: [1, 2] }, { maxInputs: 4 }),
      /array of strings/
    );
    assert.throws(
      () => parseEmbeddingRequest({ input: ['a', 'b', 'c'] }, { maxInputs: 2 }),
      /too many items/
    );
  });

  it('rejects invalid encoding_format and dimensions', () => {
    assert.throws(
      () => parseEmbeddingRequest({ input: 'a', encoding_format: 'hex' }, { maxInputs: 4 }),
      /encoding_format/
    );
    assert.throws(
      () => parseEmbeddingRequest({ input: 'a', dimensions: 0 }, { maxInputs: 4 }),
      /dimensions/
    );
    assert.throws(
      () => parseEmbeddingRequest({ input: 'a', dimensions: 1.5 }, { maxInputs: 4 }),
      /dimensions/
    );
    assert.throws(
      () => parseEmbeddingRequest({ input: 'a', dimensions: '2' }, { maxInputs: 4 }),
      /dimensions/
    );
  });

  it('rejects invalid body and optional field types', () => {
    assert.throws(() => parseEmbeddingRequest(null, { maxInputs: 4 }), /JSON object/);
    assert.throws(() => parseEmbeddingRequest([], { maxInputs: 4 }), /JSON object/);
    assert.throws(
      () => parseEmbeddingRequest({ input: 'a', model: 123 }, { maxInputs: 4 }),
      { name: 'HttpError', param: 'model' }
    );
    assert.throws(
      () => parseEmbeddingRequest({ input: 'a', user: 123 }, { maxInputs: 4 }),
      { name: 'HttpError', param: 'user' }
    );
  });
});

describe('encodeFloat32Base64', () => {
  it('encodes little-endian float32 values', () => {
    const encoded = encodeFloat32Base64(new Float32Array([1, -2.5]));
    const decoded = Buffer.from(encoded, 'base64');
    const view = new DataView(decoded.buffer, decoded.byteOffset, decoded.byteLength);
    assert.equal(view.getFloat32(0, true), 1);
    assert.equal(view.getFloat32(4, true), -2.5);
  });
});

describe('loadConfig', () => {
  it('uses sensible defaults', () => {
    const config = loadConfig({});
    assert.equal(config.port, 8471);
    assert.equal(config.modelId, 'Xenova/all-mpnet-base-v2');
    assert.equal(config.dtype, 'q8');
    assert.equal(config.pooling, 'mean');
    assert.equal(config.normalize, true);
  });

  it('reads model configuration from env', () => {
    const config = loadConfig({
      MODEL_ID: 'Xenova/bge-small-en-v1.5',
      DTYPE: 'fp32',
      POOLING: 'cls',
      NORMALIZE: 'false',
      MAX_LENGTH: '256',
      BATCH_SIZE: '8',
    });
    assert.equal(config.modelId, 'Xenova/bge-small-en-v1.5');
    assert.equal(config.dtype, 'fp32');
    assert.equal(config.pooling, 'cls');
    assert.equal(config.normalize, false);
    assert.equal(config.maxLength, 256);
    assert.equal(config.batchSize, 8);
  });

  it('rejects invalid values', () => {
    assert.throws(() => loadConfig({ DTYPE: 'nope' }), /Invalid DTYPE/);
    assert.throws(() => loadConfig({ POOLING: 'last' }), /Invalid POOLING/);
    assert.throws(() => loadConfig({ PORT: 'abc' }), /Invalid PORT/);
  });
});

describe('HTTP server', () => {
  let server!: Server;
  let baseUrl!: string;

  before(async () => {
    ({ server, baseUrl } = await startTestServer(createFakeEmbedder()));
  });

  after(async () => {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  });

  it('POST /v1/embeddings returns OpenAI-compatible response', async () => {
    const response = await fetch(`${baseUrl}/v1/embeddings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ input: ['hello', 'world'], model: 'anything' }),
    });

    assert.equal(response.status, 200);
    const body = await parseJson<EmbeddingResponse>(response);
    assert.equal(body.object, 'list');
    assert.equal(body.model, 'fake/model');
    assert.equal(body.data.length, 2);
    assert.equal(body.data[0].object, 'embedding');
    assert.equal(body.data[0].index, 0);
    assert.equal(body.data[0].embedding.length, 4);
    assert.equal(body.usage.prompt_tokens, 6);
    assert.equal(body.usage.total_tokens, 6);
  });

  it('supports base64 encoding and dimensions', async () => {
    const response = await fetch(`${baseUrl}/v1/embeddings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ input: 'hello', encoding_format: 'base64', dimensions: 2 }),
    });

    assert.equal(response.status, 200);
    const body = await parseJson<EmbeddingResponse>(response);
    assert.equal(typeof body.data[0].embedding, 'string');
    const decoded = Buffer.from(body.data[0].embedding as string, 'base64');
    assert.equal(decoded.byteLength, 2 * 4);
  });

  it('returns OpenAI-style errors', async () => {
    const missingInput = await fetch(`${baseUrl}/v1/embeddings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
    assert.equal(missingInput.status, 400);
    const missingBody = await parseJson<ErrorResponse>(missingInput);
    assert.equal(missingBody.error.type, 'invalid_request_error');

    const invalidJson = await fetch(`${baseUrl}/v1/embeddings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{',
    });
    assert.equal(invalidJson.status, 400);

    const tooManyDimensions = await fetch(`${baseUrl}/v1/embeddings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ input: 'hello', dimensions: 99 }),
    });
    assert.equal(tooManyDimensions.status, 400);
  });

  it('GET /health and GET /v1/models work', async () => {
    const health = await fetch(`${baseUrl}/health`);
    assert.equal(health.status, 200);
    assert.deepEqual(await parseJson<HealthResponse>(health), {
      status: 'ok',
      model: 'fake/model',
      dimensions: 4,
    });

    const models = await fetch(`${baseUrl}/v1/models`);
    assert.equal(models.status, 200);
    const modelsBody = await parseJson<ModelsResponse>(models);
    assert.equal(modelsBody.object, 'list');
    assert.equal(modelsBody.data[0].id, 'fake/model');
  });

  it('returns 404 for unknown endpoints', async () => {
    const response = await fetch(`${baseUrl}/v1/unknown`);
    assert.equal(response.status, 404);
    const body = await parseJson<ErrorResponse>(response);
    assert.equal(body.error.type, 'invalid_request_error');
  });
});
