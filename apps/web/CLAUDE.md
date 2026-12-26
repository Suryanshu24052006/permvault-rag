# Web app

Next.js App Router, TypeScript, Tailwind 4. A client of the API only; it holds no secrets and enforces no access rules.

- Types in `lib/types.ts` mirror `packages/core/permvault_core/schemas.py`. Change both together.
- Page images need the bearer token, so fetch them as blobs. Never put a token in a URL.
- Switching identity must clear chat, citations, page data and image blobs.
- Render model output as plain text. No raw HTML and no Markdown images.
- Never hardcode a metric. If `/v1/evals/results` returns 404, show the empty state.

Commands: `pnpm --filter web dev | test | typecheck | build`
