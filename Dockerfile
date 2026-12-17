FROM node:24-bookworm-slim

WORKDIR /app

ENV NODE_ENV=production \
    HOST=0.0.0.0 \
    PORT=8471 \
    MODEL_ID=Xenova/all-mpnet-base-v2 \
    DTYPE=q8 \
    POOLING=mean \
    NORMALIZE=true \
    BATCH_SIZE=32 \
    CACHE_DIR=/app/.cache

COPY package.json package-lock.json ./
RUN npm ci --omit=dev

COPY src ./src

RUN mkdir -p /app/.cache && chown -R node:node /app
USER node

EXPOSE 8471
VOLUME ["/app/.cache"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:' + (process.env.PORT || 8471) + '/health').then((r) => process.exit(r.ok ? 0 : 1)).catch(() => process.exit(1))"

CMD ["node", "src/index.ts"]
