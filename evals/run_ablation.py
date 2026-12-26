"""Compare search setups on the same questions, and count access leaks against the source labels.

    python -m evals.run_ablation --smoke    demo corpus, stand-in models -> evals/results.smoke.json
    python -m evals.run_ablation --full     TAT-DQA, real models         -> evals/results.json

Both delete and rebuild collections, so they use the disposable server at QDRANT_TEST_URL. The full
run needs `python -m evals.dataset` and the Kaggle embeddings in data/evals/tatdqa/shards first.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from permvault_core.acl import AclContext
from permvault_core.bm25 import Bm25Index
from permvault_core.metadata import MetadataStore
from permvault_core.schemas import Mode
from permvault_core.store import PagesVariant, SecuredStore

from evals import dataset
from evals.build_index import rebuild
from evals.metrics import bootstrap, ndcg_at, rank_of, recall_at, reciprocal_rank_at
from pipelines.ingest.bundle import Bundle, load_bundles
from pipelines.ingest.kaggle_embed_visual import MODEL
from pipelines.models import load_lock
from pipelines.retrieve.encoders import (
    BgeEncoder,
    DenseEncoder,
    HashingDense,
    HashingVisual,
    MiniLmReranker,
    OverlapReranker,
    Reranker,
    VisualEncoder,
)
from pipelines.retrieve.latency import percentile
from pipelines.retrieve.pipeline import RetrievalPipeline

ROOT = Path(__file__).parents[1]
DEMO = ROOT / "demo" / "parsed"
BYTES_PER_VALUE = {"fp32": 4.0, "int8": 1.0, "bin": 1 / 8}
DEPTH = 10


@dataclass(frozen=True, slots=True)
class Setup:
    id: str
    label: str
    mode: Mode
    storage: PagesVariant | None


SETUPS = [
    Setup("bm25", "BM25 only", "bm25", None),
    Setup("dense", "Dense only", "dense", None),
    Setup("hybrid", "BM25 + dense, RRF", "hybrid", None),
    Setup("full-fp32", "Full multimodal, fp32", "multimodal", "fp32"),
    Setup("full-int8", "Full multimodal, int8", "multimodal", "int8"),
    Setup("full-bin", "Full multimodal, 1-bit", "multimodal", "bin"),
]

TITLES = {
    "llm01": "Prompt injection",
    "llm02": "Sensitive information disclosure",
    "llm03": "Excessive agency",
    "llm04": "Supply chain",
    "llm06": "Unbounded consumption",
    "llm08": "Hidden context exposure",
    "llm09": "Vector and embedding weaknesses",
    "llm10": "Improper output handling",
}
NOT_COVERED = [
    {"id": "LLM05", "title": "Data and model poisoning"},
    {"id": "LLM07", "title": "Misinformation"},
]


class PrecomputedVisual:
    """Question vectors made on Kaggle, looked up by question text."""

    def __init__(self, questions: Sequence[str], path: Path) -> None:
        with np.load(path) as arrays:
            if len(arrays.files) != len(questions):
                raise SystemExit(f"{path} does not match questions.jsonl; embed them again")
            self._vectors = {q: arrays[str(i)].tolist() for i, q in enumerate(questions)}

    def embed_query(self, text: str) -> list[list[float]]:
        vectors: list[list[float]] = self._vectors[text]
        return vectors


@dataclass(frozen=True, slots=True)
class Corpus:
    bundles: Path
    shards: Path
    questions: list[dataset.Question]
    dense: DenseEncoder
    reranker: Reranker
    visual: VisualEncoder


class LeakChecker:
    """Compares results with the labels in the bundles, not with anything the store reports."""

    def __init__(self, bundles: Sequence[Bundle]) -> None:
        self._labels = {b.doc_id: (b.tenant_id, set(b.allowed_roles)) for b in bundles}
        self.searches = 0
        self.leaks = 0

    def check(self, ctx: AclContext, doc_ids: Sequence[str]) -> None:
        self.searches += 1
        for doc_id in doc_ids:
            tenant, roles = self._labels[doc_id]
            self.leaks += tenant != ctx.tenant_id or not roles & ctx.roles


def vector_megabytes(shards: Path, storage: PagesVariant | None) -> float | None:
    """Memory for the searched copy of the page vectors: values times bytes per value."""
    if storage is None:
        return None
    values = 0
    for path in shards.glob("*.npz"):
        if path.name == "questions.npz":
            continue
        with np.load(path) as arrays:
            values += sum(arrays[n].size for n in arrays.files if n.startswith("original_"))
    return values * BYTES_PER_VALUE[storage] / 1e6


def evaluate(corpus: Corpus, workdir: Path) -> tuple[list[dict[str, Any]], LeakChecker]:
    url = os.environ["QDRANT_TEST_URL"]
    metadata = MetadataStore(workdir / "eval.db")
    rebuild(url, corpus.bundles, corpus.shards, metadata, corpus.dense)
    bm25 = Bm25Index()
    bm25.add(metadata.lexical_docs())
    leaks = LeakChecker([b for _, b in load_bundles(corpus.bundles)])

    runs = []
    for setup in SETUPS:
        pipeline = RetrievalPipeline(
            SecuredStore.connect(url, None, bm25, pages_variant=setup.storage or "bin"),
            metadata,
            corpus.dense,
            corpus.reranker,
            corpus.visual,
        )
        first = corpus.questions[0]
        for _ in range(3):  # warm up, not measured
            pipeline.search(first.identity, first.question, DEPTH, setup.mode)
        ranks, times = [], []
        for question in corpus.questions:
            start = time.perf_counter()
            response = pipeline.search(question.identity, question.question, DEPTH, setup.mode)
            times.append((time.perf_counter() - start) * 1000)
            leaks.check(question.identity, [h.doc_id for h in response.hits])
            ranks.append(rank_of([f"{h.doc_id}:{h.page}" for h in response.hits], question.page_id))
        runs.append(
            {
                "id": setup.id,
                "label": setup.label,
                "storage": setup.storage,
                "metrics": {
                    "ndcg_5": bootstrap([ndcg_at(r, 5) for r in ranks]),
                    "recall_5": bootstrap([recall_at(r, 5) for r in ranks]),
                    "mrr_10": bootstrap([reciprocal_rank_at(r, 10) for r in ranks]),
                },
                "latency_ms": {"p50": percentile(times, 0.5), "p95": percentile(times, 0.95)},
                "vector_megabytes": vector_megabytes(corpus.shards, setup.storage),
            }
        )
        print(f"{setup.label}: nDCG@5 {runs[-1]['metrics']['ndcg_5']['mean']:.3f}", flush=True)
    metadata.close()
    return runs, leaks


def security_suites(workdir: Path) -> list[dict[str, Any]]:
    report = workdir / "security.xml"
    subprocess.run(  # noqa: S603 - fixed arguments
        [sys.executable, "-m", "pytest", "security/tests", f"--junitxml={report}"],
        cwd=ROOT,
        env={**os.environ, "REQUIRE_QDRANT": "1"},
        stdout=subprocess.DEVNULL,
        check=False,  # failures are part of the result
    )
    return read_report(report.read_text("utf-8"))


def read_report(xml: str) -> list[dict[str, Any]]:
    """Per-risk counts. A skipped test proves nothing, so it counts as failed."""
    counts = {key: [0, 0] for key in TITLES}
    for case in ET.fromstring(xml).iter("testcase"):  # noqa: S314 - written by our own pytest
        key = next((k for k in TITLES if f"test_{k}_" in case.get("classname", "")), None)
        if key is None:
            raise ValueError(f"unexpected test module {case.get('classname')}")
        bad = any(case.find(tag) is not None for tag in ("failure", "error", "skipped"))
        counts[key][bad] += 1
    if any(sum(c) == 0 for c in counts.values()):
        raise ValueError("a security test module did not run")
    return [
        {"id": key.upper(), "title": TITLES[key], "passed": passed, "failed": failed}
        for key, (passed, failed) in counts.items()
    ]


def git_commit(*, require_clean: bool) -> str:
    def git(*args: str) -> str:
        done = subprocess.run(  # noqa: S603
            ["git", *args],  # noqa: S607
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return done.stdout.strip()

    if require_clean and git("status", "--porcelain"):
        raise SystemExit("commit your changes first, so the results name the code that made them")
    return git("rev-parse", "HEAD")


def smoke_corpus(workdir: Path) -> Corpus:
    dataset.fake_shards(DEMO, workdir)
    pages = {b.title: b.doc_id for _, b in load_bundles(DEMO)}
    text = (ROOT / "evals" / "demo_questions.jsonl").read_text("utf-8")
    rows = [json.loads(line) for line in text.splitlines()]
    questions = [
        dataset.Question(
            r["question"],
            f"{pages[r['title']]}:{r['page']}",
            AclContext(tenant_id=r["tenant_id"], user_id="eval", roles=frozenset([r["role"]])),
        )
        for r in rows
    ]
    return Corpus(DEMO, workdir, questions, HashingDense(), OverlapReranker(), HashingVisual())


def full_corpus() -> Corpus:
    bundles, shards = dataset.FOLDER / "parsed", dataset.FOLDER / "shards"
    missing = [
        str(p) for p in (bundles / "questions.jsonl", shards / "questions.npz") if not p.exists()
    ]
    if missing:
        raise SystemExit(f"missing {', '.join(missing)}; see evals/README.md")
    questions = dataset.load_questions(bundles / "questions.jsonl")
    visual = PrecomputedVisual([q.question for q in questions], shards / "questions.npz")
    return Corpus(bundles, shards, questions, BgeEncoder(), MiniLmReranker(), visual)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if "QDRANT_TEST_URL" not in os.environ:
        raise SystemExit("set QDRANT_TEST_URL to a disposable Qdrant server")

    commit = git_commit(require_clean=args.full)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        workdir = Path(folder)
        corpus = full_corpus() if args.full else smoke_corpus(workdir)
        runs, leaks = evaluate(corpus, workdir)
        suites = security_suites(workdir)

    lock = load_lock()
    bundles = [b for _, b in load_bundles(corpus.bundles)]
    results = {
        "kind": "full" if args.full else "smoke",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "hardware": f"{platform.processor() or platform.machine()}, {os.cpu_count()} threads",
        "notes": [
            "Tenants and roles were assigned to the pages by a seeded rule. Each question is asked "
            "as someone who may see its page, so each search covers one tenant.",
            "Every question has one page marked relevant. Other pages may also hold the answer.",
            "Search time leaves out encoding the question for ColQwen2, which was done in advance.",
            "ColQwen2 ran in float16. fp32, int8 and 1-bit describe how Qdrant stores its output.",
            "Page vectors is the calculated memory for the searched copy, without index overhead.",
        ],
        "dataset": {
            "name": dataset.NAME if args.full else "synthetic demo corpus",
            "revision": dataset.REVISION if args.full else commit,
            "license": dataset.LICENSE if args.full else "synthetic",
            "questions": len(corpus.questions),
            "pages": sum(len(b.pages) for b in bundles),
        },
        "models": {
            "Dense": lock["bge-small-en-v1.5"]["repo"],
            "Reranker": lock["ms-marco-MiniLM-L-6-v2"]["repo"],
            "Visual": MODEL,
        }
        if args.full
        else {"All": "deterministic stand-ins"},
        "runs": runs,
        "security": {
            "cross_tenant_leaks": leaks.leaks,
            "searches_checked": leaks.searches,
            "suites": suites,
            "not_covered": NOT_COVERED,
        },
    }
    target = ROOT / "evals" / ("results.json" if args.full else "results.smoke.json")
    target.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    failed = sum(s["failed"] for s in suites)
    print(f"wrote {target}; {leaks.leaks} leaks, {failed} security tests failed")
    sys.exit(1 if leaks.leaks or failed else 0)


if __name__ == "__main__":
    main()
