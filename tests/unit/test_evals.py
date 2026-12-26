import math

import pytest
from permvault_core.acl import AclContext

from evals.dataset import assign_access
from evals.metrics import bootstrap, ndcg_at, rank_of, recall_at, reciprocal_rank_at
from evals.run_ablation import TITLES, LeakChecker, read_report
from pipelines.ingest.bundle import Bundle


def test_metrics_with_one_relevant_page():
    assert rank_of(["a", "b"], "b") == 2
    assert rank_of(["a"], "z") is None
    assert ndcg_at(1, 5) == 1
    assert ndcg_at(3, 5) == pytest.approx(1 / math.log2(4))
    assert ndcg_at(6, 5) == ndcg_at(None, 5) == 0
    assert (recall_at(5, 5), recall_at(6, 5)) == (1, 0)
    assert (reciprocal_rank_at(4, 10), reciprocal_rank_at(11, 10)) == (0.25, 0)


def test_bootstrap_is_repeatable_and_contains_the_mean():
    values = [0.0, 1.0] * 50
    result = bootstrap(values)
    assert result == bootstrap(values)
    assert result["low"] < result["mean"] == 0.5 < result["high"]
    with pytest.raises(ValueError):
        bootstrap([])


def test_access_labels_are_stable_and_balanced():
    names = [f"page-{i}" for i in range(2000)]
    labels = [assign_access(n) for n in names]
    assert labels == [assign_access(n) for n in names]
    assert 0.45 < sum(t == "northwind" for t, _ in labels) / 2000 < 0.55
    assert all("analyst" in roles for _, roles in labels)


def test_leak_checker_would_notice_a_leak():
    fields = {
        "title": "t",
        "source_sha256": "",
        "parser_version": "",
        "pages": [],
        "chunks": [],
        "allowed_roles": ["analyst"],
    }
    checker = LeakChecker(
        [Bundle(doc_id=t, tenant_id=t, **fields) for t in ("northwind", "contoso")]
    )
    ctx = AclContext(tenant_id="northwind", user_id="u", roles=frozenset({"analyst"}))
    trainee = AclContext(tenant_id="northwind", user_id="u", roles=frozenset({"trainee"}))
    checker.check(ctx, ["northwind"])
    assert checker.leaks == 0
    checker.check(ctx, ["northwind", "contoso"])
    checker.check(trainee, ["northwind"])
    assert (checker.leaks, checker.searches) == (2, 3)


def report(cases):
    return f"<testsuites><testsuite>{cases}</testsuite></testsuites>"


def test_skipped_security_tests_count_as_failed():
    cases = "".join(f'<testcase classname="security.tests.test_{k}_x"/>' for k in TITLES)
    skipped = '<testcase classname="security.tests.test_llm02_x"><skipped/></testcase>'
    suites = {s["id"]: s for s in read_report(report(cases + skipped))}
    assert suites["LLM02"]["failed"] == 1
    assert suites["LLM01"] == {
        "id": "LLM01",
        "title": "Prompt injection",
        "passed": 1,
        "failed": 0,
    }


def test_a_security_module_that_did_not_run_is_an_error():
    with pytest.raises(ValueError, match="did not run"):
        read_report(report('<testcase classname="security.tests.test_llm01_x"/>'))
