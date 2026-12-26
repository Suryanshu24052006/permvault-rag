"""Static proof that access filters are applied before retrieval (OWASP LLM09).

Two rules, checked on the syntax tree of every Python file:
1. Only permvault_core/store.py may query Qdrant or build a BM25 query.
2. Inside store.py, every query and every prefetch carries `<acl>.to_qdrant()`, where `<acl>` was
   assigned from `AclPredicate.from_context(...)` earlier in the same function.

Usage: python -m security.acl_ast_check [path ...]
"""

import ast
import sys
from collections.abc import Iterator
from pathlib import Path

DEFAULT_ROOTS = ("packages", "apps", "pipelines", "agents", "evals")
STORE = "permvault_core/store.py"

# Names no other library here uses, so a call is a violation wherever it appears.
QDRANT_READS = frozenset(
    {
        "query_points",
        "query_batch_points",
        "query_points_groups",
        "search_batch",
        "search_groups",
        "search_points",
        "search_matrix_pairs",
        "search_matrix_offsets",
        "recommend",
        "recommend_batch",
        "recommend_groups",
        "discover",
        "discover_batch",
        "scroll",
        "facet",
    }
)
# Common words, so only flagged in files that import qdrant_client.
AMBIGUOUS_READS = frozenset({"search", "retrieve", "count", "query", "query_batch"})
RAW_HTTP_MARKERS = ("/points/query", "/points/search", "/points/scroll", "/points/recommend")

Problem = tuple[int, str]


def _imports_qdrant(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("qdrant_client"):
            return True
        if isinstance(node, ast.Import) and any(
            a.name.startswith("qdrant_client") for a in node.names
        ):
            return True
    return False


def _called_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return call.func.id if isinstance(call.func, ast.Name) else ""


def _check_other_module(tree: ast.AST) -> Iterator[Problem]:
    forbidden = QDRANT_READS | (AMBIGUOUS_READS if _imports_qdrant(tree) else frozenset())
    for node in ast.walk(tree):
        # Any mention counts, not only calls, so aliasing a method does not evade the check.
        if isinstance(node, ast.Attribute) and node.attr in forbidden:
            yield node.lineno, f"'{node.attr}' queries Qdrant outside SecuredStore"
        elif isinstance(node, ast.Call) and _called_name(node) == "LexicalQuery":
            yield node.lineno, "BM25 query built outside SecuredStore"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in QDRANT_READS:
                yield node.lineno, f"'{node.value}' named as a string, possibly for getattr"
            elif any(marker in node.value for marker in RAW_HTTP_MARKERS):
                yield node.lineno, "raw HTTP call to a Qdrant query endpoint"


def _is_from_context(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "from_context"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "AclPredicate"
    )


def _check_store_function(func: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[Problem]:
    predicates: dict[str, int] = {}
    reassigned: set[str] = set()
    for node in ast.walk(func):
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign | ast.AugAssign | ast.NamedExpr):
            targets = [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                value = getattr(node, "value", None)
                if value is not None and _is_from_context(value):
                    predicates[target.id] = node.lineno  # type: ignore[attr-defined]
                else:
                    reassigned.add(target.id)

    def is_filter(value: ast.expr | None, line: int) -> bool:
        return (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr == "to_qdrant"
            and isinstance(value.func.value, ast.Name)
            and value.func.value.id not in reassigned
            and predicates.get(value.func.value.id, line) < line
        )

    for node in ast.walk(func):
        if not isinstance(node, ast.Call):
            continue
        name = _called_name(node)
        keywords = {k.arg: k.value for k in node.keywords}
        if name == "query_points":
            if None in keywords:
                yield node.lineno, "query_points uses ** arguments, which hide the filter"
            if not is_filter(keywords.get("query_filter"), node.lineno):
                yield node.lineno, "query_points without an AclPredicate filter"
        elif name == "Prefetch":
            if not is_filter(keywords.get("filter"), node.lineno):
                yield node.lineno, "Prefetch without an AclPredicate filter"
        elif name == "LexicalQuery":
            acl = keywords.get("acl")
            if not (
                isinstance(acl, ast.Name) and acl.id in predicates and acl.id not in reassigned
            ):
                yield node.lineno, "BM25 query without an AclPredicate"
        elif name in QDRANT_READS:
            yield node.lineno, f"'{name}' is not an approved query method"


def _check_store(tree: ast.Module) -> Iterator[Problem]:
    functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]
    covered: set[ast.AST] = set()
    for func in functions:
        covered.update(ast.walk(func))
        yield from _check_store_function(func)
    for node in ast.walk(tree):
        if (
            node not in covered
            and isinstance(node, ast.Call)
            and _called_name(node) in (QDRANT_READS | {"Prefetch", "LexicalQuery"})
        ):
            yield node.lineno, "query outside a function"


def check_source(source: str, *, is_store: bool) -> list[Problem]:
    tree = ast.parse(source)
    problems = _check_store(tree) if is_store else _check_other_module(tree)
    return sorted(set(problems))


def check_paths(roots: list[Path]) -> list[str]:
    report = []
    for root in roots:
        files = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for path in files:
            if "node_modules" in path.parts:
                continue
            is_store = path.as_posix().endswith(STORE)
            for line, message in check_source(path.read_text("utf-8"), is_store=is_store):
                report.append(f"{path.as_posix()}:{line}: {message}")
    return report


def main(argv: list[str]) -> int:
    roots = [Path(a) for a in argv or DEFAULT_ROOTS]
    missing = [str(r) for r in roots if not r.exists()]
    if missing:
        print(f"no such path: {', '.join(missing)}")
        return 2
    stores = [p for r in roots for p in r.rglob("store.py") if p.as_posix().endswith(STORE)]
    if not argv and len(stores) != 1:
        print(f"expected exactly one {STORE}, found {len(stores)}")
        return 2
    report = check_paths(roots)
    print("\n".join(report) or "ACL check passed: every query is filtered before scoring.")
    return 1 if report else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
