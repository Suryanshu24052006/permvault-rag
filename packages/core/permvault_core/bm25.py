"""BM25 whose statistics come only from chunks the caller may see.

Filtering a shared index after scoring would leak: another tenant's documents change term
frequencies, and through them the scores this tenant sees. So the permitted subset is chosen first
and document frequency and average length are computed over that subset alone.
"""

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from permvault_core.acl import AclPredicate

_WORD = re.compile(r"[^\W_]+(?:[.,]\d+)*")
_STOPWORDS = frozenset(
    """a an and are as at be by did do does for from has have how in is it its of on or that the
    this to was were what when where which who will with""".split()  # noqa: SIM905
)


def tokenize(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKC", text).casefold()
    return [w for w in _WORD.findall(folded) if w not in _STOPWORDS]


@dataclass(frozen=True, slots=True)
class LexicalDoc:
    chunk_id: str
    doc_id: str
    page: int
    tenant_id: str
    allowed_roles: frozenset[str]
    text: str


@dataclass(frozen=True, slots=True)
class LexicalQuery:
    """A query cannot be built without a predicate."""

    text: str
    acl: AclPredicate
    limit: int


@dataclass(slots=True)
class _Entry:
    doc: LexicalDoc
    counts: Counter[str]
    length: int


@dataclass(slots=True)
class Bm25Index:
    k1: float = 1.2
    b: float = 0.75
    _by_tenant: dict[str, dict[str, _Entry]] = field(default_factory=dict)

    def add(self, docs: Iterable[LexicalDoc]) -> None:
        for doc in docs:
            tokens = tokenize(doc.text)
            entry = _Entry(doc, Counter(tokens), len(tokens))
            self._by_tenant.setdefault(doc.tenant_id, {})[doc.chunk_id] = entry

    def search(self, query: LexicalQuery) -> list[tuple[LexicalDoc, float]]:
        permitted = [
            entry
            for entry in self._by_tenant.get(query.acl.tenant_id, {}).values()
            if query.acl.allows(entry.doc.tenant_id, entry.doc.allowed_roles)
        ]
        terms = set(tokenize(query.text))
        if not permitted or not terms:
            return []

        total = len(permitted)
        average_length = sum(e.length for e in permitted) / total or 1.0
        idf = {}
        for term in terms:
            containing = sum(1 for e in permitted if term in e.counts)
            idf[term] = math.log(1 + (total - containing + 0.5) / (containing + 0.5))

        scored = []
        for entry in permitted:
            norm = self.k1 * (1 - self.b + self.b * entry.length / average_length)
            score = math.fsum(
                idf[t] * entry.counts[t] * (self.k1 + 1) / (entry.counts[t] + norm)
                for t in sorted(terms)
                if t in entry.counts
            )
            if score > 0:
                scored.append((entry.doc, score))
        scored.sort(key=lambda pair: (-pair[1], pair[0].chunk_id))
        return scored[: query.limit]
