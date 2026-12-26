# Evaluation

| Run | Corpus | Models | Writes |
|---|---|---|---|
| `--smoke` | 7 synthetic demo pages | deterministic stand-ins | `results.smoke.json`, ignored by git and never served |
| `--full` | TAT-DQA test pages | BGE, MiniLM, ColQwen2 | `results.json`, shown on the Evaluation page |

Both rebuild collections, so `QDRANT_TEST_URL` must point at a disposable server.

## Full run

1. `uv run python -m evals.dataset` downloads the pages and reads them with OCR. Add `--limit-pages 4` for a quick trial.
2. Upload `data/evals/tatdqa/parsed` to Kaggle as a dataset. In a notebook with a T4, run
   `pipelines/ingest/kaggle_embed_visual.py` with `--questions`; its docstring has the commands. Start with `--dry-run`.
3. Download the shards into `data/evals/tatdqa/shards`.
4. Commit your changes, then `uv run python -m evals.run_ablation --full`.

TAT-DQA is by Zhu et al. (2022), used here as repackaged by ViDoRe under CC-BY-4.0.
