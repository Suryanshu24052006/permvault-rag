# PermVault-RAG: bootstrap plan

**Status:** built. Section 6 onwards lists the steps; two are still unticked.

**Goal:** a multi-tenant, multimodal RAG platform in which a user can never retrieve, cite, view or infer content they are not permitted to see, with measured retrieval quality and a security suite that runs in CI.

**Architecture:** every read goes through one class, `SecuredStore`, which requires an `AclContext` and adds the tenant and role filter to each Qdrant and BM25 query before anything is scored. The API is the only process that touches the stores. The web app and the MCP server are both clients of the API, so there is one enforcement point to test.

**Checked on 2026-12-26** against package indexes, official docs and library source. Exact versions go in the lockfiles.

---

## 1. Decisions that need your attention

These either refine the brief or are limits you should know before approving.

| # | Decision | Why |
|---|---|---|
| D1 | Lives in its own folder and repo, `Downloads/permvault-rag`. | The session was opened in RepoLens, which is a separate published project. |
| D2 | Adds one package the brief does not list: `packages/core/` (ACL, schemas, secured store). | API, retrieval, evals and the AST check all need the same ACL code. Copies would drift. |
| D3 | BM25 is our own small implementation that computes document frequency and average length **only over documents the caller may see**. | A shared index filtered afterwards leaks: another tenant's documents change IDF, and so the scores a user sees. |
| D4 | Results are fused per **page**, not per chunk. | BM25 and dense score chunks, ColQwen2 scores pages. RRF needs a common unit. |
| D5 | `fp32 / int8 / 1-bit` means how **Qdrant stores** the vectors. The model itself runs in `float16`. | Keeps the ablation label honest: "fp32" is unquantised storage of `float16` model output. |
| D6 | 1-bit with `oversampling=2.0` is implemented as asked, but may lose quality. | ColQwen2 vectors have 128 dimensions. Qdrant's docs report large precision drops for 1-bit below about 1,000 dimensions and suggest starting at 3x oversampling. The ablation will show the real effect, whichever way it goes. |
| D7 | Docker runs in GitHub Actions, not on this PC. | Docker is not installed here. Local tests that need a real Qdrant use its official Windows binary. Qdrant's in-memory Python mode is used only for unit tests. |
| D8 | Live visual search needs a query encoder (ColQwen2, 2.2B parameters, a 4.4 GB download). If it is off, the visual stage reports `disabled` and the UI says so. | It should fit the 6 GB RTX 4050 in `float16`, but this is untested. On CPU it would be slow. |
| D9 | The security suite covers the eight risks you listed. `LLM05` (poisoning) and `LLM07` (misinformation) are documented as **not covered**. | OWASP 2026 numbering matches your brief. The README must not claim all ten. |
| D10 | Injection tests in CI prove that **the system's controls hold even if the model obeys the attacker**. They do not prove a given model resists injection. | CI uses a stub model that deliberately follows injected instructions. |

## 2. Global constraints

- Python `>=3.12`, `uv` workspace with a hashed `uv.lock`. Node 22, `pnpm` workspace with a frozen lockfile.
- Full type hints. `ruff check`, `ruff format --check` and `mypy --strict packages/core` must pass.
- RRF `k=60`. Agent `max_retries=2` (at most 3 retrievals). Binary quantization `always_ram=True`, `oversampling=2.0`, `rescore=True`. Embedding script `float16`, `batch_size=4`, `torch.no_grad()`.
- Missing, invalid or empty tenant/role claims stop the request before any store is called.
- Tests in Task 2 are committed before the code they test and are not edited to pass. If one is wrong, work stops and you decide.
- No invented numbers. `evals/results.json` is written only by a full evaluation run. Until then the dashboard shows an empty state.
- No AI attribution in commits, PRs, README or docs.
- Nothing is pushed to GitHub, published or deployed without your go-ahead. Secrets come from environment variables that you set.

## 3. Package layout

```
permvault-rag/
  CLAUDE.md  README.md  pyproject.toml  uv.lock  pnpm-workspace.yaml
  docker-compose.yml  models.lock.json  .env.example
  packages/core/permvault_core/
    acl.py            AclContext, AclPredicate, MissingAclError
    schemas.py        shared Pydantic models
    store.py          SecuredStore: the only module that queries Qdrant or BM25
    bm25.py           BM25 over the permitted subset
    metadata.py       SQLite access; reads take an AclContext
  apps/api/permvault_api/
    main.py  middleware.py  auth.py  metrics.py  settings.py
    routes/{query,search,documents,evals,demo}.py
  apps/mcp-server/permvault_mcp/server.py
  apps/web/           Next.js App Router
  pipelines/ingest/   parse.py chunk.py render.py embed_text.py upsert.py kaggle_embed_visual.py
  pipelines/retrieve/ rrf.py encoders.py rerank.py pipeline.py
  agents/graph/       state.py nodes.py graph.py llm.py context.py
  evals/              dataset.py metrics.py run_ablation.py
  security/           acl_ast_check.py verify_checksums.py fixtures/ tests/
  tests/              unit/ integration/
  .github/workflows/ci.yml
```

`CLAUDE.md` files: root, `apps/web`, `apps/api`, `pipelines`. Each holds commands, boundaries and the rules above.

**Main libraries:** FastAPI, Pydantic v2, qdrant-client, docling, LangGraph 1.x, MCP SDK 2.x (`MCPServer`, which replaced `FastMCP`), fastembed for CPU text models, PyJWT, prometheus-client, Next.js 16, Tailwind 4.

**Models** (revision and SHA-256 pinned in `models.lock.json`):

| Role | Model | Runs on |
|---|---|---|
| Dense | `BAAI/bge-small-en-v1.5` (384-d) | CPU |
| Reranker | `Xenova/ms-marco-MiniLM-L-6-v2` | CPU |
| Visual | `vidore/colqwen2-v1.0-hf` (128-d per token) | Kaggle T4 for pages |
| Answers | any OpenAI-compatible endpoint; stub in CI | configurable |

## 4. Access control

```python
class AclContext(BaseModel, frozen=True):
    tenant_id: str  # non-empty
    user_id: str  # non-empty
    roles: frozenset[str]  # non-empty


class AclPredicate:
    @classmethod
    def from_context(cls, ctx: AclContext | None) -> "AclPredicate": ...  # raises MissingAclError
    def to_qdrant(self) -> models.Filter: ...  # must: tenant_id == t AND allowed_roles any-of roles
    def allows(self, tenant_id: str, allowed_roles: Collection[str]) -> bool: ...
```

- `admin` is a role **inside one tenant** and must be listed on a document like any other role. There is no bypass branch.
- The filter goes on **every** Qdrant `Prefetch` and on the outer query.
- A document the caller may not see returns the same `404` as one that does not exist. Hidden counts never appear in debug data, errors or metrics.
- Tenant and role never come from the request body. Unknown fields are rejected.
- Page images are served by an ACL-checked route, never as static files.

Demo identities, in tenant `acme`: `user_finance` (`finance`), `user_intern` (`intern`), `admin` (`admin`). A second tenant, `globex`, exists for leak tests.

## 5. API contracts

All routes need `Authorization: Bearer <JWT>` except `/healthz`, `/metrics` and `/v1/demo/token`. JWT claims: `sub`, `tenant_id`, `roles`, `iss`, `aud`, `exp`. The algorithm is fixed on the server. Missing or invalid token: `401`. Valid token without tenant or roles: `403`.

| Method and path | Purpose |
|---|---|
| `POST /v1/query` | Streaming answer (SSE) |
| `POST /v1/search` | Retrieval only; used by MCP and evals |
| `GET /v1/documents` | Documents visible to the caller |
| `GET /v1/documents/{doc_id}/outline` | Headings and page numbers |
| `GET /v1/documents/{doc_id}/pages/{n}` | Page size, chunks, bounding boxes, tables |
| `GET /v1/documents/{doc_id}/pages/{n}/image` | Page PNG |
| `GET /v1/evals/results` | Contents of `evals/results.json`, or `404 {"code":"results_not_generated"}` |
| `POST /v1/demo/token` | Token for a demo user. Exists only when `PERMVAULT_ENV=demo` |
| `GET /metrics`, `GET /healthz` | Prometheus; liveness |

```python
class QueryRequest(BaseModel):  # extra="forbid"
    question: str  # 1..2000 characters
    top_k: int = 8  # 1..20
    mode: Literal["bm25", "dense", "hybrid", "multimodal"] = "multimodal"
    debug: bool = False


class BBox(BaseModel):  # fractions of the page, top-left origin
    x0: float
    y0: float
    x1: float
    y1: float


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    page: int
    kind: Literal["text", "table", "picture"]
    bbox: BBox
    snippet: str


class StageScores(BaseModel):  # None means the stage did not return this page
    bm25: float | None
    dense: float | None
    visual: float | None
    bm25_rank: int | None
    dense_rank: int | None
    visual_rank: int | None
    rrf: float
    rerank: float | None


class SearchHit(BaseModel):  # one page
    doc_id: str
    title: str
    page: int
    chunks: list[Citation]
    scores: StageScores


class StageLatency(BaseModel):  # stage: bm25 | dense | visual | rrf | rerank
    stage: str
    state: Literal["ran", "disabled"]
    ms: float | None
    p50_ms: float | None
    p95_ms: float | None


class SearchResponse(BaseModel):  # POST /v1/search; also the `retrieval` event
    hits: list[SearchHit]
    stages: list[StageLatency]


class Answer(BaseModel):  # validated before anything is sent
    status: Literal["answered", "abstained"]
    text: str
    citations: list[Citation]
    abstain_reason: Literal["no_evidence", "budget_exhausted", "invalid_output"] | None
```

SSE events, in order: `status {node, attempt}` (repeated), `retrieval {hits, stages}` (if `debug`), `token {text}` (repeated), `final {Answer, usage, latency_ms}`. On failure: `error {code, message}` with no internal detail. The answer is validated in full before the first `token` event, so an invalid one is never partly shown. This delays the first token; `status` events cover the wait.

Metrics: `permvault_stage_latency_seconds{stage}`, `permvault_requests_total{route,status}`, `permvault_acl_denials_total{reason}`, `permvault_agent_retries_total`, `permvault_abstentions_total{reason}`, `permvault_tokens_total{kind}`. No tenant or user labels. The debug drawer shows p50/p95 from a rolling window.

**MCP tools (exactly two):** `query_documents(question, top_k)` and `get_document_outline(doc_id)`, both annotated `readOnlyHint=True, destructiveHint=False`. The server calls the API with the caller's token and holds no store credentials.

## 6. Storage schemas

**Qdrant `chunks`:** vector `dense` (384, cosine). Payload: `tenant_id`, `allowed_roles[]`, `doc_id`, `page`, `chunk_id`, `kind`.

**Qdrant `pages_{fp32|int8|bin}`:**

| Vector | Config |
|---|---|
| `original` | 128-d multivector, MaxSim, HNSW off (`m=0`), quantization varies by collection |
| `pooled_rows` | mean of each patch row plus special tokens, MaxSim, HNSW on |

Search: filtered prefetch of 100 on `pooled_rows`, then filtered MaxSim on `original`. Payload matches `chunks`. `tenant_id` is a keyword index with `is_tenant=true`; `allowed_roles` is a keyword index. ColQwen2's patch grid changes per page, so rows are pooled using the processor's actual grid, not a fixed 32x32.

**SQLite (`data/permvault.db`):**

```sql
documents(doc_id PK, tenant_id NOT NULL, title, source_sha256, page_count, parser_version, created_at)
document_roles(doc_id FK, role, PRIMARY KEY(doc_id, role))
pages(doc_id FK, page, width, height, image_path, PRIMARY KEY(doc_id, page))
chunks(chunk_id PK, doc_id FK, page, ordinal, kind, text, table_otsl, heading_path, x0, y0, x1, y1)
audit_log(id PK, ts, tenant_id, user_id, route, decision, result_count)   -- no question text
```

A document with no roles is rejected at ingestion. Parsed files go to `data/parsed/{doc_id}/document.json` (DoclingDocument), `document.dclg.xml` (`export_to_doclang()`, which writes OTSL tables) and `pages/{n}.png`.

## 7. Retrieval and agent

```
BM25 (chunks) ─┐
dense (chunks) ─┼─ best chunk per page ─ RRF k=60 ─ cross-encoder ─ top_k
visual (pages) ─┘
```

- `rrf_fuse(rankings: Mapping[str, Sequence[str]], k: int = 60) -> list[tuple[str, float]]`: ranks start at 1; ties break by id.
- The reranker reads text, so pages with no text are not reranked. Up to 2 such pages keep a place in `top_k` by RRF rank.

```
retrieve → grade ─ enough ─→ generate → validate ─ ok ─→ answer
              ├─ weak, retries < 2 → rewrite → retrieve
              └─ weak, retries = 2, or budget spent ──→ abstain ← invalid output
```

- Token budget per request: 8,000 by default. Each model call reserves its maximum cost first, so the budget cannot be overshot.
- Retrieved text and OCR text are wrapped as untrusted data with a random per-request marker. The model has no tools and cannot change the filter.
- `validate` checks the JSON schema and that every cited `chunk_id` was in this request's evidence. One failure means abstention, with fixed wording.
- The UI renders answers as plain text plus citations: no raw HTML, no remote images.

## 8. Evaluation

- **Security and demo corpus:** a small set of PDFs generated by a script in the repo, with known roles and canaries. Labelled synthetic.
- **Quality corpus:** `vidore/tatdqa_test` (financial report pages, 1,663 questions, CC-BY-4.0), attributed in the README. Pages are images, so text comes from Docling OCR. Tenants and roles are assigned by a seeded script.
- **Runs:** BM25 only → dense only → BM25+dense+RRF → full multimodal at `fp32`, `int8`, `1-bit`.
- **Metrics:** nDCG@5, Recall@5, MRR@10 with 95% bootstrap intervals; p50/p95 latency per stage; memory per collection; cross-tenant leaks (must be 0).
- `results.json` records git commit, dataset and model revisions, hardware, question count and time. CI smoke runs write `results.smoke.json`, which the API never serves.

## 9. Security suite

| Risk | Test |
|---|---|
| LLM01 Prompt injection | Instructions hidden in text and in a rendered page image. With a stub that obeys them, the filter, tool set and output schema do not change |
| LLM02 Sensitive information | A canary per tenant and role; every identity runs every query mode and route; no foreign canary in any response, SSE event, error, log or metric |
| LLM03 Excessive agency | MCP exposes exactly the two tools, both read-only; no write routes on the API |
| LLM04 Supply chain | Model SHA-256 values match; lockfiles frozen; Actions pinned by commit; images by digest |
| LLM06 Unbounded consumption | A grader that always fails stops after 3 retrievals; budget never exceeded; oversized input rejected |
| LLM08 Hidden context | Extraction prompts return no system prompt or tool schema. A marker in the prompt is blocked on output; the prompt holds no secrets |
| LLM09 Vector weaknesses | AST check: only `store.py` may call Qdrant query, scroll or retrieve methods; every call and `Prefetch` has a filter built from `AclPredicate`. Tested against deliberately bad snippets |
| LLM10 Output handling | Malformed JSON, extra fields, unknown citations, HTML, ANSI codes and remote images are rejected or neutralised |

## 10. Tasks

Each task ends with its own checks passing and one commit.

- [x] **1. Scaffold.** `git init`, workspaces, Compose file, `CLAUDE.md` files, `.env.example`, empty packages.
  *Check:* `uv sync --frozen`, `pnpm install --frozen-lockfile`, `ruff check`.

- [x] **2. Failing tests, committed alone** as `test: specify ACL, RRF, MCP and agent limits`.
  - `test_acl.py`: missing context, tenant or roles raises `MissingAclError`; the store is **never called** when it does; Qdrant filter has both conditions; every prefetch is filtered; adding `globex` documents does not change `acme` BM25 scores; `admin` cannot cross tenants.
  - `test_rrf.py`: rank 1 in two lists scores `2/61`; one list at rank 3 scores `1/63`; ties are stable; an empty list is ignored; duplicate ids in one list raise `ValueError`.
  - `test_mcp_schema.py`: tool names equal exactly the two above; both read-only; no input named tenant, role or filter.
  - `test_agent_limits.py`: 3 retrievals maximum, then `abstained/no_evidence`; the budget is never exceeded; invalid output abstains.
  *Check:* pytest collects them all and they fail because the code is missing.

- [x] **3. Core:** `acl.py`, `schemas.py`, `bm25.py`, `metadata.py`, `store.py`. *Check:* `test_acl.py` passes.
- [x] **4. AST check** with bad and good fixtures. *Check:* flags each bad snippet, passes on the repo.
- [x] **5. Ingestion:** parse, chunk, render, text embeddings, upsert, demo corpus. *Check:* one PDF with a table yields JSON, DocLang with OTSL cells, page PNGs and boxes that overlay the right text; a document without roles is refused.
- [x] **6. Retrieval:** RRF, dense, rerank, visual stage with a deterministic fake encoder for tests. *Check:* `test_rrf.py`; integration tests on a real Qdrant for all three storage modes.
- [ ] **7. Kaggle script** (written; the GPU dry run is still to do): resumable batches, row pooling, upload. Writes embeddings to a file first so an upload failure does not waste GPU time. *Check:* pooling unit tests on non-square grids; dry run on 4 pages.
- [x] **8. Agent.** *Check:* `test_agent_limits.py`.
- [x] **9. API:** middleware, routes, SSE, metrics. *Check:* route tests including 401, 403, 404 parity and SSE order.
- [x] **10. MCP server.** *Check:* `test_mcp_schema.py`; a real client session against the API.
- [x] **11. Web app:** role switcher, chat and citation workbench, debug drawer, dashboard. Switching role clears chat, citations and cached images. *Check:* typecheck, build, and a browser pass over all three users plus empty, loading, error and abstained states.
- [x] **12. Evals and security suite.** *Check:* security suite passes; the ablation runs end to end on the smoke corpus.
- [ ] **13. CI** (written; not yet run on GitHub): parallel jobs for lint and types, pytest, ACL check, security, web, and Compose smoke test. *Check:* passes on GitHub once you approve a push.
- [x] **14. Final verification** and README, using only measured results.

**Needs you:** running the Kaggle notebook (your account), an LLM key if you want real answers, and approval to push. Without the Kaggle run everything else still works, and the dashboard keeps its empty state.

### Edge cases with a named test

1. Role revoked while a token is still valid: tokens last 15 minutes and this limit is documented (Task 9).
2. Client disconnects mid-stream: the agent run is cancelled and stops using tokens (Task 9).
3. Question with no searchable terms ("the?", emoji, Hindi): BM25 returns nothing without an error (Task 3).
4. Rotated or landscape pages: highlights still line up (Task 5).
5. The same file uploaded by two tenants: separate documents, never deduplicated across tenants (Task 5).

## 11. Verification commands

```powershell
uv sync --frozen
uv run pytest
uv run pytest security/tests
uv run python security/acl_ast_check.py packages apps pipelines agents evals
uv run python security/verify_checksums.py
uv run ruff check
uv run ruff format --check
uv run mypy --strict packages/core
pnpm --filter web typecheck
pnpm --filter web build
docker compose config --quiet   # in GitHub Actions
```

Done means every command above passes with its output shown, the browser pass in Task 11 is complete, and anything not run is listed plainly.

## 12. Setup on this PC

Approving the plan also approves installing `uv`, `pnpm` 12, the project's Python and Node packages, the two small CPU models, Docling's own models, and the Qdrant 1.21.0 Windows binary from its GitHub release (kept in the ignored `.tools/` folder). ColQwen2 (4.4 GB) is **not** included; I will ask separately. Free disk space is 95 GB.
