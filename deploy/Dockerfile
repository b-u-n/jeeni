# djeeni — Node (HyperExpress) API + Python compositor workers, CPU-only.
# Shape follows meadowbee's multi-stage Dockerfile: node:22-trixie-slim (uWebSockets.js
# prebuilts need glibc 2.38), config injected at runtime, :8080 behind a TLS-terminating LB.
# Build from the repo root:  docker build -f deploy/Dockerfile .

FROM node:22-trixie-slim AS builder
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --omit=dev

FROM node:22-trixie-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv ffmpeg \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /app/node_modules ./node_modules
COPY package.json ./
COPY api ./api
COPY render ./render
COPY shared ./shared
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir -r render/requirements.txt
ENV DJEENI_PYTHON=/opt/venv/bin/python3 \
    PORT=8080 \
    LISTEN_HOST=0.0.0.0
# Optional: bake an avatar library for instant cold start
# COPY data /var/lib/djeeni
EXPOSE 8080
CMD ["node", "api/bootstrap.js"]
