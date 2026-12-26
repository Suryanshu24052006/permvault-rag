FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f
RUN pip install --no-cache-dir uv==0.14.0 && useradd --create-home app
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra api --no-install-project
COPY packages packages
COPY pipelines pipelines
COPY agents agents
COPY apps/api apps/api
COPY demo/__init__.py demo/__init__.py
COPY demo/parsed demo/parsed
COPY models.lock.json ./
ENV PYTHONPATH="/app:/app/packages/core:/app/apps/api"
# Fetches the two small models at their pinned revisions and checks every file.
RUN python -c "from pipelines.models import ensure_model as e; e('bge-small-en-v1.5'); e('ms-marco-MiniLM-L-6-v2')" \
  && chown -R app data
USER app
EXPOSE 8000
CMD ["sh", "-c", "python -m pipelines.ingest.index demo/parsed && exec uvicorn permvault_api.main:create_app --factory --host 0.0.0.0 --port 8000"]
