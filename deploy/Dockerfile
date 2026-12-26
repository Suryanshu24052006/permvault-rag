# One small container for a free host: Qdrant, the API and the static web app within 512 MB.
FROM node:22-slim@sha256:c88745c2d38bc82ba20d2bdfdb18423b1d2b8968dbcfc6dbae140044ed14b31e AS web
RUN npm install --global pnpm@12.31.0
WORKDIR /app
ENV NEXT_TELEMETRY_DISABLED=1 WEB_EXPORT=1 NEXT_PUBLIC_API_URL="" NEXT_PUBLIC_HOSTED_DEMO=1
COPY package.json pnpm-lock.yaml pnpm-workspace.yaml ./
COPY apps/web/package.json apps/web/
RUN pnpm install --frozen-lockfile
COPY apps/web apps/web
RUN pnpm --filter web build

FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f
ADD --checksum=sha256:3d31e85e54cf6e461680dafdbe7d45ac6e16635ba6e7fa721e1b65c707d03e69 \
  https://github.com/qdrant/qdrant/releases/download/v1.21.0/qdrant-x86_64-unknown-linux-musl.tar.gz /tmp/qdrant.tar.gz
RUN tar -xzf /tmp/qdrant.tar.gz -C /usr/local/bin qdrant && rm /tmp/qdrant.tar.gz \
  && pip install --no-cache-dir uv==0.14.0 && useradd --create-home app
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PATH="/app/.venv/bin:$PATH" \
  PYTHONPATH="/app:/app/packages/core:/app/apps/api" \
  PERMVAULT_ENV=demo PERMVAULT_WEB_DIR=/app/web PERMVAULT_THREADS=1 MALLOC_ARENA_MAX=2 \
  QDRANT__SERVICE__HOST=127.0.0.1 QDRANT__SERVICE__MAX_WORKERS=1 QDRANT__TELEMETRY_DISABLED=true \
  QDRANT__STORAGE__PERFORMANCE__MAX_SEARCH_THREADS=1 \
  QDRANT__STORAGE__OPTIMIZERS__DEFAULT_SEGMENT_NUMBER=1 QDRANT__LOG_LEVEL=WARN
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra api --no-install-project
COPY packages packages
COPY pipelines pipelines
COPY agents agents
COPY apps/api apps/api
COPY deploy deploy
COPY demo/__init__.py demo/__init__.py
COPY demo/parsed demo/parsed
COPY models.lock.json ./
COPY --from=web /app/apps/web/out web
# The demo never changes, so it is indexed here rather than on each cold start.
RUN python -c "from pipelines.models import ensure_model as e; e('bge-small-en-v1.5'); e('ms-marco-MiniLM-L-6-v2')" \
  && mkdir qdrant && bash deploy/start.sh index && chown -R app data qdrant
USER app
CMD ["bash", "deploy/start.sh"]
