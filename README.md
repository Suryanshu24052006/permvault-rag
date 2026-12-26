# PermVault-RAG

Ask questions across company documents and get cited answers, using only the pages your role may see. Text, tables and page images are all searchable.

The main idea: **access rules are applied before search, not after.** A document you may not see cannot be retrieved, cited, opened, counted, or noticed through its effect on scores.

## What it does

- **Same question, different role, different answer.** Ask for the chief executive's salary as Admin and you get the figure with the table marked on the page. Ask as Finance or Intern and you are told nothing was found.
- **Hybrid search.** BM25, dense vectors and ColQwen2 page images are fused per page with reciprocal rank fusion, then reranked by a cross-encoder.
- **A bounded agent.** At most three searches and 8,000 tokens per question. If the evidence is weak or the model's reply fails a check, it declines to answer.
- **A read-only MCP server** with two tools, using the caller's own token.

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

## Results

None yet. The full comparison needs a GPU run on Kaggle; [evals/README.md](evals/README.md) has the steps. The Evaluation page stays empty until then.

## Limits

- The injection tests use a model that obeys the attacker, and show the rest of the system still holds. They do not measure how well a real model resists injection.
- Tokens last 15 minutes, so removing a role takes up to that long to apply.
- The text models are English-only.
- `/metrics` needs no token. It holds counts and timings, no document names, but keep it off the public internet.
- There is no per-user rate limit. Put one in front of a public deployment.
- BM25 lives in memory and loads at start-up, so newly indexed documents need an API restart.
- Demo sign-in hands out tokens to anyone. It exists only when `PERMVAULT_ENV=demo`.
- 1-bit storage may cost accuracy, because ColQwen2 vectors have only 128 dimensions. The full run will measure it.

All companies, people and figures in `demo/` are invented.
