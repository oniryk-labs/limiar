# @oniryk/limiar — Embeddings Server

Local embeddings server written in Node.js + TypeScript using Hugging Face Transformers (`@huggingface/transformers`, a.k.a. transformers.js) with ONNX models from the Hugging Face Hub (for example, `Xenova/*` models). It runs 100% locally, without external inference API calls, and exposes an OpenAI-compatible `POST /v1/embeddings` API.

The recommended default model is **`Xenova/all-mpnet-base-v2`** (768 dimensions, mean pooling, English). Smaller 384-dimension models are listed in [Choosing a model](#choosing-a-model).

> ⚠️ **Disclaimer:** This project is intended for local prototyping only. It has no authentication, rate limiting, or other hardening, so it is not safe to expose publicly or use in production.

## Quick start with Docker

```bash
# using docker compose (reads variables from .env, if present)
cp .env.example .env
docker compose up --build
```

Or with `docker build` / `docker run`:

```bash
docker build -t limiar-embeddings .

docker run --rm -p 8471:8471 \
  -e MODEL_ID=Xenova/all-mpnet-base-v2 \
  -e DTYPE=q8 \
  -v limiar-model-cache:/app/.cache \
  limiar-embeddings
```

On first startup, the ONNX model is downloaded from the Hugging Face Hub into the cache (`/app/.cache` inside the container). The `model-cache` volume avoids downloading it again on every run. The server only starts accepting requests after the model has been loaded.

## API

### `POST /v1/embeddings`

Same request/response format as OpenAI.

```bash
curl http://localhost:8471/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "input": ["hello world", "second text"],
    "model": "Xenova/all-mpnet-base-v2"
  }'
```

Response:

```json
{
  "object": "list",
  "data": [
    {
      "object": "embedding",
      "index": 0,
      "embedding": [-0.0439, 0.1437, "..."]
    }
  ],
  "model": "Xenova/all-mpnet-base-v2",
  "usage": {
    "prompt_tokens": 12,
    "total_tokens": 12
  }
}
```

Request fields:

- `input` (required): string or array of strings (up to `MAX_INPUTS` items).
- `encoding_format`: `"float"` (default) or `"base64"` (little-endian Float32 in base64, same as OpenAI).
- `dimensions`: positive integer less than or equal to the model dimensions; truncates the vector and renormalizes it (if `NORMALIZE=true`).
- `model`: accepted for compatibility and ignored; the model actually used is always the one configured via `MODEL_ID`.

### Other endpoints

- `GET /health` → `{ "status": "ok", "model": "...", "dimensions": 768 }`
- `GET /v1/models` → OpenAI-style list containing the configured model
- `GET /` → basic service information

Errors follow the OpenAI format:

```json
{
  "error": {
    "message": "Missing required parameter: 'input'.",
    "type": "invalid_request_error",
    "param": "input",
    "code": null
  }
}
```

### OpenAI SDK

```js
import OpenAI from 'openai';

const client = new OpenAI({
  baseURL: 'http://localhost:8471/v1',
  apiKey: 'not-needed', // the server does not validate authentication
});

const result = await client.embeddings.create({
  model: 'Xenova/all-mpnet-base-v2',
  input: ['hello world', 'second text'],
});

console.log(result.data[0].embedding);
```

## Environment variables

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_ID` | `Xenova/all-mpnet-base-v2` | Model on the Hugging Face Hub (768-dimension recommended default; see the alternatives below). |
| `DTYPE` | `q8` | ONNX weights precision: `auto`, `fp32`, `fp16`, `q8`, `int8`, `uint8`, `q4`, `bnb4`, `q4f16`, `q2`, `q1`... Use `fp32` if the model does not ship a quantized version. |
| `POOLING` | `mean` | Token pooling method: `mean` or `cls`. BGE models usually use `cls`. |
| `NORMALIZE` | `true` | Normalize the final vector to L2 norm = 1. |
| `MAX_LENGTH` | tokenizer's `model_max_length` | Maximum tokens per text (truncation). |
| `BATCH_SIZE` | `32` | Number of texts processed per inference batch. |
| `CACHE_DIR` | `./.cache` (`/app/.cache` in Docker) | Local model cache directory. |
| `ALLOW_REMOTE_MODELS` | `true` | If `false`, never download from the internet and use only the local cache. |
| `MAX_INPUTS` | `2048` | Maximum number of texts per request. |
| `MAX_BODY_BYTES` | `10485760` (10 MB) | Maximum request body size. |
| `HOST` | `0.0.0.0` | Server bind address. |
| `PORT` | `8471` | Internal container port. With compose, use `HOST_PORT` for the host port. |

> With `docker compose`, an empty `MAX_LENGTH` is treated as "use the tokenizer default".

## Choosing a model

The embedding dimension is detected automatically when the model loads.

### Recommended default (768 dimensions)

- **`Xenova/all-mpnet-base-v2`** (default): 768 dimensions, English, mean pooling. Strong general-purpose sentence embeddings and a solid 768-dimension default.

Other 768-dimension options:

- `Xenova/paraphrase-multilingual-mpnet-base-v2`: 768 dimensions, multilingual (50+ languages, including Portuguese), mean pooling.
- `Xenova/multilingual-e5-base`: 768 dimensions, multilingual; E5 models expect prefixes like `"query: ..."` and `"passage: ..."` on the input text.
- `Xenova/bge-base-en-v1.5`: 768 dimensions, English; usually works better with `POOLING=cls`.

### Smaller models

- `Xenova/all-MiniLM-L6-v2`: 384 dimensions, English, very fast and low memory usage.
- `Xenova/multilingual-e5-small`: 384 dimensions, multilingual (includes Portuguese); E5 models expect `"query: ..."` / `"passage: ..."` prefixes.
- `Xenova/bge-small-en-v1.5`: 384 dimensions, English; `POOLING=cls` is recommended.

### Running offline

Once the model cache is populated (in the volume), set `ALLOW_REMOTE_MODELS=false` to make sure the container does not access the network.

## Local development

Requires Node.js 24+.

```bash
npm install
npm start
# or with auto-reload:
npm run dev
```

Tests, lint and type checking:

```bash
npm test
npm run lint
npm run typecheck
```

## Project structure

```
src/
  config.ts     # environment variable parsing and validation
  embedder.ts   # model loading, inference and pooling
  server.ts     # HTTP server, Zod validation and OpenAI-compatible API
  index.ts      # bootstrap, logs and graceful shutdown
test/
  server.test.ts
tsconfig.json
eslint.config.js
Dockerfile
docker-compose.yml
```
