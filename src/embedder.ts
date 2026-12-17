import { pipeline, env as transformersEnv } from '@huggingface/transformers';
import type { FeatureExtractionPipeline, Tensor } from '@huggingface/transformers';

import type { AppConfig } from './config.ts';

export interface EmbedResult {
  vectors: Float32Array[];
  dimensions: number;
  promptTokens: number;
  totalTokens: number;
}

interface ModelOutputs {
  last_hidden_state?: Tensor;
  logits?: Tensor;
  token_embeddings?: Tensor;
}

export function normalizeVector(vector: Float32Array): Float32Array {
  let sum = 0;

  for (let i = 0; i < vector.length; i++) {
    sum += vector[i] * vector[i];
  }

  const norm = Math.sqrt(sum);

  if (norm === 0 || !Number.isFinite(norm)) {
    return vector;
  }

  const normalized = new Float32Array(vector.length);

  for (let i = 0; i < vector.length; i++) {
    normalized[i] = vector[i] / norm;
  }

  return normalized;
}

export class Embedder {
  readonly modelId: string;
  dimensions: number | null = null;
  maxLength: number | null = null;

  private readonly config: AppConfig;
  private extractor: FeatureExtractionPipeline | null = null;

  constructor(config: AppConfig) {
    this.config = config;
    this.modelId = config.modelId;
  }

  async load(): Promise<this> {
    transformersEnv.cacheDir = this.config.cacheDir;
    transformersEnv.allowRemoteModels = this.config.allowRemoteModels;

    const extractor = await pipeline('feature-extraction', this.config.modelId, {
      dtype: this.config.dtype,
    });
    this.extractor = extractor;

    const tokenizer = extractor.tokenizer;
    const modelMaxLength = Number(tokenizer.model_max_length);
    const defaultMaxLength =
      Number.isFinite(modelMaxLength) && modelMaxLength > 0 && modelMaxLength < 100000
        ? modelMaxLength
        : 512;

    this.maxLength = this.config.maxLength ?? defaultMaxLength;

    // Warm up the model and discover the embedding dimension.
    const [probe] = await this.embedBatch(['warmup']);
    this.dimensions = probe.vector.length;

    return this;
  }

  private getExtractor(): FeatureExtractionPipeline {
    if (this.extractor === null) {
      throw new Error('Model is not loaded yet.');
    }

    return this.extractor;
  }

  private async embedBatch(
    texts: string[]
  ): Promise<{ vector: Float32Array; tokenCount: number }[]> {
    const extractor = this.getExtractor();
    const modelInputs = extractor.tokenizer(texts, {
      truncation: true,
      max_length: this.maxLength ?? undefined,
      padding: true,
    });

    const mask = modelInputs.attention_mask;
    const [batch, seqLength] = mask.dims;
    const maskData = mask.data;
    const tokenCounts: number[] = [];

    for (let i = 0; i < batch; i++) {
      let count = 0;

      for (let j = 0; j < seqLength; j++) {
        count += Number(maskData[i * seqLength + j]);
      }

      tokenCounts.push(count);
    }

    const outputs = (await extractor.model(modelInputs)) as ModelOutputs;
    const hidden = outputs.last_hidden_state ?? outputs.logits ?? outputs.token_embeddings;

    if (!hidden) {
      throw new Error('Model output does not contain hidden states.');
    }

    const hiddenData = hidden.data as Float32Array;
    const hiddenSize = hidden.dims[2];
    const results: { vector: Float32Array; tokenCount: number }[] = [];

    for (let i = 0; i < batch; i++) {
      const vector = new Float32Array(hiddenSize);
      const tokenCount = tokenCounts[i];

      if (this.config.pooling === 'cls') {
        const offset = i * seqLength * hiddenSize;

        for (let k = 0; k < hiddenSize; k++) {
          vector[k] = hiddenData[offset + k];
        }
      } else {
        for (let j = 0; j < seqLength; j++) {
          if (Number(maskData[i * seqLength + j]) === 0) {
            continue;
          }

          const offset = (i * seqLength + j) * hiddenSize;

          for (let k = 0; k < hiddenSize; k++) {
            vector[k] += hiddenData[offset + k];
          }
        }

        if (tokenCount > 0) {
          for (let k = 0; k < hiddenSize; k++) {
            vector[k] /= tokenCount;
          }
        }
      }

      results.push({ vector, tokenCount });
    }

    return results;
  }

  async embed(texts: string[], { dimensions }: { dimensions?: number } = {}): Promise<EmbedResult> {
    const modelDimensions = this.dimensions;

    if (modelDimensions === null) {
      throw new Error('Model is not loaded yet.');
    }

    const targetDimensions = dimensions ?? modelDimensions;
    const vectors: Float32Array[] = [];
    let promptTokens = 0;

    for (let start = 0; start < texts.length; start += this.config.batchSize) {
      const batch = texts.slice(start, start + this.config.batchSize);
      const batchResults = await this.embedBatch(batch);

      for (const { vector, tokenCount } of batchResults) {
        promptTokens += tokenCount;

        let result = vector;

        if (targetDimensions !== modelDimensions) {
          result = vector.subarray(0, targetDimensions);
        }

        if (this.config.normalize) {
          result = normalizeVector(result);
        }

        vectors.push(result);
      }
    }

    return {
      vectors,
      dimensions: targetDimensions,
      promptTokens,
      totalTokens: promptTokens,
    };
  }
}
