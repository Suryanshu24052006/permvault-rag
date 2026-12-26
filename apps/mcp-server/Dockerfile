FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f
RUN pip install --no-cache-dir uv==0.14.0 && useradd --create-home app
WORKDIR /app
ENV UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH" PYTHONPATH="/app/apps/mcp-server"
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra mcp --no-install-project
COPY apps/mcp-server apps/mcp-server
USER app
EXPOSE 8765
CMD ["python", "-m", "permvault_mcp.server", "--http", "--host", "0.0.0.0"]
