"""Text, page and reranking models, with small deterministic stand-ins for tests and offline use."""

import hashlib
import math
import os
from collections.abc import Sequence
from typing import Any, Protocol

from permvault_core.bm25 import tokenize

from pipelines.models import ensure_model


class DenseEncoder(Protocol):
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class VisualEncoder(Protocol):
    def embed_query(self, text: str) -> list[list[float]]: ...


class Reranker(Protocol):
    def score(self, question: str, texts: Sequence[str]) -> list[float]: ...


def _threads() -> int | None:
    """Small hosts report every core of the machine, so the count can be set."""
    value = os.environ.get("PERMVAULT_THREADS")
    return int(value) if value else None


class BgeEncoder:
    dim = 384

    def __init__(self) -> None:
        from fastembed import TextEmbedding

        path = ensure_model("bge-small-en-v1.5")
        self._model = TextEmbedding(
            "BAAI/bge-small-en-v1.5", specific_model_path=str(path), threads=_threads()
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(list(texts), batch_size=32)]

    def embed_query(self, text: str) -> list[float]:
        vector: list[float] = next(iter(self._model.query_embed(text))).tolist()
        return vector


class MiniLmReranker:
    """The 8-bit build: a quarter of the memory of the full one."""

    _NAME = "permvault/ms-marco-MiniLM-L-6-v2-int8"

    def __init__(self) -> None:
        from fastembed.common.model_description import ModelSource
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        if all(m["model"] != self._NAME for m in TextCrossEncoder.list_supported_models()):
            TextCrossEncoder.add_custom_model(
                self._NAME,
                ModelSource(hf="Xenova/ms-marco-MiniLM-L-6-v2"),
                model_file="onnx/model_int8.onnx",
            )
        path = ensure_model("ms-marco-MiniLM-L-6-v2")
        self._model = TextCrossEncoder(
            self._NAME, specific_model_path=str(path), threads=_threads()
        )

    def score(self, question: str, texts: Sequence[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(question, list(texts), batch_size=16)]


class ColQwen2QueryEncoder:
    """The query half of ColQwen2. A 4.4 GB model; a GPU is strongly recommended."""

    def __init__(self) -> None:
        import torch
        from transformers import ColQwen2ForRetrieval, ColQwen2Processor

        path = ensure_model("colqwen2-v1.0")
        self._torch = torch
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device != "cpu" else torch.float32
        self._model: Any = ColQwen2ForRetrieval.from_pretrained(
            path, dtype=dtype, device_map=device
        ).eval()
        self._processor: Any = ColQwen2Processor.from_pretrained(path)

    def embed_query(self, text: str) -> list[list[float]]:
        inputs = self._processor.process_queries(text=[text], return_tensors="pt")
        inputs = inputs.to(self._model.device)
        with self._torch.no_grad():
            output = self._model(**inputs).embeddings[0]
        rows: list[list[float]] = output[inputs["attention_mask"][0].bool()].float().cpu().tolist()
        return rows


def _word_vector(word: str, dim: int) -> list[float]:
    digest = hashlib.shake_256(word.encode()).digest(dim)
    raw = [byte - 127.5 for byte in digest]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


class HashingDense:
    """Bag of hashed words. Offline and deterministic; not a semantic model."""

    dim = 384

    def embed_query(self, text: str) -> list[float]:
        vectors = [_word_vector(w, self.dim) for w in tokenize(text)] or [[1.0] * self.dim]
        return [math.fsum(column) / len(vectors) for column in zip(*vectors, strict=True)]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]


class HashingVisual:
    """One vector per word, so MaxSim counts shared words. Stands in for ColQwen2 in tests."""

    dim = 128

    def embed_query(self, text: str) -> list[list[float]]:
        return [_word_vector(w, self.dim) for w in tokenize(text)] or [[1.0] * self.dim]


class OverlapReranker:
    """Share of question words found in the text."""

    def score(self, question: str, texts: Sequence[str]) -> list[float]:
        words = set(tokenize(question))
        return [len(words & set(tokenize(t))) / max(1, len(words)) for t in texts]


def _offline() -> bool:
    return os.environ.get("PERMVAULT_ENCODERS", "models") == "hashing"


def make_dense() -> DenseEncoder:
    return HashingDense() if _offline() else BgeEncoder()


def make_reranker() -> Reranker:
    return OverlapReranker() if _offline() else MiniLmReranker()


def make_visual() -> VisualEncoder | None:
    choice = os.environ.get("PERMVAULT_VISUAL", "off")
    if choice == "off":
        return None
    if choice == "colqwen2":
        return ColQwen2QueryEncoder()
    raise ValueError(f"PERMVAULT_VISUAL must be 'off' or 'colqwen2', not '{choice}'")
