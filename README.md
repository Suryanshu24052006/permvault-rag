# PermVault-RAG

[![CI](https://github.com/Suryanshu24052006/permvault-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Suryanshu24052006/permvault-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Ask questions across company documents and get cited answers, using only the pages your role may see.

**[Try the live demo](https://permvault-rag.onrender.com)** or the [3D view](https://permvault-rag.onrender.com/pipeline/). No sign-up. It runs on a free host that sleeps when idle, so the first visit takes about a minute.

Many RAG systems search everything and hide the forbidden results afterwards, so restricted text can still leak through answers, counts or scores. PermVault applies access rules **before** search. A page you may not see is never searched, scored, cited or counted.

**Same question, two roles:** "What is the chief executive's base salary?"

| Admin | Intern |
|---|---|
| ![Admin gets the salary, with the table marked on the page](docs/images/admin.png) | ![Intern is told nothing was found](docs/images/intern.png) |

**3D view of the pipeline.** Ask a question and follow it from the documents to the language model, with the timings of that run.

![3D model of the pipeline: documents, access gate, three searches, rank fusion, reranker, language model, answer](docs/images/pipeline.png)

## What is inside

[![Animated 3D diagram of how PermVault-RAG works](docs/how-it-works-3d.webp)](https://suryanshu24052006.github.io/Suryanshu24052006/#permvault)

<sub>Click the diagram to rotate it in 3D.</sub>

- **Hybrid search.** BM25 and dense vectors, fused per page with reciprocal rank fusion and reranked by a cross-encoder. ColQwen2 page-image search is built in and optional, because it needs a GPU.
- **Citations on the page.** Each one opens the page image with the passage or table marked.
- **A bounded agent** (LangGraph). At most three searches and 8,000 tokens per question. If the evidence is weak or a check on the model's reply fails, it declines to answer.
- **A read-only MCP server**, so AI assistants can search with the caller's own permissions.
- **Security tests in CI** for eight of the ten OWASP LLM risks (2026), and a static check that fails the build if any query skips the access filter.

**Stack:** Python, FastAPI, LangGraph, Qdrant, ONNX Runtime, Docling, MCP, Next.js, TypeScript, Three.js, Docker, GitHub Actions.

![Scores and timings of every retrieval stage](docs/images/retrieval.png)

## How access is enforced

| Layer | Control |
|---|---|
| API | Middleware verifies the token. No tenant or role, no route |
| Search | One class, `SecuredStore`, can query Qdrant or BM25. The filter is on every query and every prefetch |
| BM25 | Word statistics are computed only over documents the caller may see. A shared index filtered afterwards would leak through its scores |
| Results | Every hit is checked again. A foreign one fails the request |
| Documents | A hidden document gives the same reply as a missing one |
| CI | A syntax-tree check fails the build if any other code queries Qdrant, or a filter is missing |

## Run it

With Docker, on a CPU and without an API key:

```bash
echo "PERMVAULT_JWT_SECRET=$(openssl rand -hex 32)" > .env
docker compose up --build
```

Open http://localhost:3000. The default answer model is an offline stub that quotes the best matching sentence. For written answers, set `PERMVAULT_LLM=openai` with any OpenAI-compatible endpoint; see `.env.example`.

Without Docker, start Qdrant 1.21 and copy `.env.example` to `.env` and set a secret, then:

```bash
uv sync --extra api --extra mcp --extra ingest
uv run --env-file .env python -m pipelines.ingest.index demo/parsed
uv run --env-file .env uvicorn permvault_api.main:create_app --factory --port 8000
pnpm install && pnpm --filter web dev
```

Add your own file with `uv run python -m pipelines.ingest.parse report.pdf --tenant acme --role finance`, index `data/parsed`, and restart the API.

## Tests

```bash
uv run pytest tests                          # QDRANT_TEST_URL must be a disposable server
uv run pytest security/tests                 # OWASP LLM Top 10 (2026) suite
uv run python -m security.acl_ast_check
uv run python -m evals.run_ablation --smoke
```

The security suite covers eight of the ten OWASP risks. LLM05 (poisoning) and LLM07 (misinformation) are not covered.

## Status

Everything above works with the text models. The retrieval benchmark on 1,663 public financial-report questions is written but not yet run, because embedding the pages with ColQwen2 needs a GPU. This README has no quality numbers until then. [evals/README.md](evals/README.md) has the steps.

## Limits

- The hosted demo answers with an offline stub that quotes the best matching sentence, not a language model, and has page-image search off.
- The injection tests use a model that obeys the attacker, and show the rest of the system still holds. They do not measure how well a real model resists injection.
- Tokens last 15 minutes, so removing a role takes up to that long to apply.
- The text models are English-only.
- `/metrics` needs no token. It holds counts and timings, no document names, but keep it off the public internet.
- There is no per-user rate limit. Put one in front of a public deployment.
- BM25 lives in memory and loads at start-up, so newly indexed documents need an API restart.
- Demo sign-in hands out tokens to anyone. It exists only when `PERMVAULT_ENV=demo`.
- 1-bit storage may cost accuracy, because ColQwen2 vectors have only 128 dimensions. The full run will measure it.

All companies, people and figures in `demo/` are invented.

MIT licence. The pinned models keep their own licences, listed in `models.lock.json`.
