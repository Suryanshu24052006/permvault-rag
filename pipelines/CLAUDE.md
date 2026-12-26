# Pipelines

`ingest/` has two stages. `parse.py` (needs Docling) turns a PDF into a bundle: DoclingDocument JSON, DocLang XML,
page PNGs and `bundle.json`. `index.py` (no Docling) loads bundles into SQLite, BM25 and Qdrant.
`kaggle_embed_visual.py` is standalone so it can be pasted into a Kaggle T4 notebook.

`retrieve/` fuses rankings per page, because BM25 and dense rank chunks while ColQwen2 ranks pages.

- A document without roles is refused.
- Boxes are fractions of the page with a top-left origin.
- ColQwen2's patch grid differs per page. Pool rows with the real grid, never a fixed 32x32.
- Queries go through `SecuredStore`. Only `index.py` and the Kaggle script may write to Qdrant.
- Models load from the revisions and checksums in `models.lock.json`.
