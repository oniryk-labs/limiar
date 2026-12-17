import type { DataType } from '@huggingface/transformers';

export type Pooling = 'mean' | 'cls';

export interface AppConfig {
  host: string;
  port: number;
  modelId: string;
  dtype: DataType;
  pooling: Pooling;
  normalize: boolean;
  maxLength: number | null;
  batchSize: number;
  cacheDir: string;
  allowRemoteModels: boolean;
  maxInputs: number;
  maxBodyBytes: number;
}

export const ALLOWED_DTYPES: ReadonlySet<string> = new Set([
  'auto',
  'fp32',
  'fp16',
  'q8',
  'int8',
  'uint8',
  'q4',
  'bnb4',
  'q4f16',
  'q2',
  'q2f16',
  'q1',
  'q1f16',
]);

export const ALLOWED_POOLING: ReadonlySet<Pooling> = new Set(['mean', 'cls']);

function parseBoolean(value: string | undefined, fallback: boolean, name: string): boolean {
  if (value === undefined || value === null || value === '') {
    return fallback;
  }

  const normalized = String(value).trim().toLowerCase();

  if (['1', 'true', 'yes', 'on'].includes(normalized)) {
    return true;
  }

  if (['0', 'false', 'no', 'off'].includes(normalized)) {
    return false;
  }

  throw new Error(`Invalid ${name}: "${value}" (expected true or false)`);
}

function parsePositiveInt(value: string | undefined, fallback: number, name: string): number;
function parsePositiveInt(value: string | undefined, fallback: null, name: string): number | null;
function parsePositiveInt(
  value: string | undefined,
  fallback: number | null,
  name: string
): number | null {
  if (value === undefined || value === null || value === '') {
    return fallback;
  }

  const parsed = Number(value);

  if (!Number.isInteger(parsed) || parsed <= 0) {
    throw new Error(`Invalid ${name}: "${value}" (expected a positive integer)`);
  }

  return parsed;
}

export function loadConfig(env: Record<string, string | undefined> = process.env): AppConfig {
  const dtypeInput = String(env.DTYPE || 'q8').trim().toLowerCase();

  if (!ALLOWED_DTYPES.has(dtypeInput)) {
    throw new Error(
      `Invalid DTYPE: "${env.DTYPE}" (expected one of: ${[...ALLOWED_DTYPES].join(', ')})`
    );
  }

  const dtype = dtypeInput as DataType;

  const poolingInput = String(env.POOLING || 'mean').trim().toLowerCase();

  if (poolingInput !== 'mean' && poolingInput !== 'cls') {
    throw new Error(`Invalid POOLING: "${env.POOLING}" (expected one of: mean, cls)`);
  }

  const pooling: Pooling = poolingInput;

  return {
    host: env.HOST || '0.0.0.0',
    port: parsePositiveInt(env.PORT, 8471, 'PORT'),
    modelId: env.MODEL_ID || 'Xenova/all-mpnet-base-v2',
    dtype,
    pooling,
    normalize: parseBoolean(env.NORMALIZE, true, 'NORMALIZE'),
    maxLength: parsePositiveInt(env.MAX_LENGTH, null, 'MAX_LENGTH'),
    batchSize: parsePositiveInt(env.BATCH_SIZE, 32, 'BATCH_SIZE'),
    cacheDir: env.CACHE_DIR || './.cache',
    allowRemoteModels: parseBoolean(env.ALLOW_REMOTE_MODELS, true, 'ALLOW_REMOTE_MODELS'),
    maxInputs: parsePositiveInt(env.MAX_INPUTS, 2048, 'MAX_INPUTS'),
    maxBodyBytes: parsePositiveInt(env.MAX_BODY_BYTES, 10 * 1024 * 1024, 'MAX_BODY_BYTES'),
  };
}
