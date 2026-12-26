# API

FastAPI. The only process that touches Qdrant, BM25 and SQLite.

- `middleware.py` verifies the token and sets `request.state.acl`. A route not on its short public list
  cannot run without an `AclContext`.
- Routes pass the `AclContext` on. They never build filters or call Qdrant.
- Request models use `extra="forbid"`.
- Errors carry a code and a short message, never internal detail.
- Metrics carry no tenant, user or document labels.
- `/v1/demo/token` is mounted only when `PERMVAULT_ENV=demo`.

Run: `uv run uvicorn permvault_api.main:create_app --factory --port 8000`
