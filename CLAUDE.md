# PermVault-RAG

Multi-tenant, multimodal RAG where a user can never retrieve, cite, view or infer content they may not see.
The design and its reasons are in `docs/plans/bootstrap.md`.

## Rules that must hold
- Every read of Qdrant or BM25 goes through `SecuredStore` in `packages/core/permvault_core/store.py`.
  `security/acl_ast_check.py` fails the build otherwise.
- Access filters are applied before scoring and fail closed. `admin` is an ordinary role inside one tenant.
- Tenant and role come only from the verified token, never from a request body, tool input or model output.
- A hidden document and a missing one give the same response. Never log or count hidden results.
- Do not edit `tests/unit/test_{acl,rrf,mcp_schema,agent_limits}.py` to make them pass. They are the specification.
- Never write benchmark numbers by hand. `evals/results.json` comes only from `evals/run_ablation.py`.
- No AI attribution in commits, pull requests or docs.

## Layout
`packages/core` shared ACL, schemas, store · `apps/api` FastAPI · `apps/mcp-server` read-only MCP ·
`apps/web` Next.js · `pipelines` ingest and retrieve · `agents/graph` LangGraph · `evals` · `security`

## Commands
```
uv sync --extra api --extra mcp --extra ingest
uv run pytest                       # tests marked qdrant need QDRANT_TEST_URL
uv run ruff check && uv run ruff format --check
uv run mypy
uv run python -m security.acl_ast_check
pnpm --filter web typecheck && pnpm --filter web build
```
