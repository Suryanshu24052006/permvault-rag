import json
import time

import jwt
import pytest
from permvault_api.main import create_app
from permvault_api.settings import Settings

from conftest import IDENTITIES, SETTINGS, bearer, sse_events

pytestmark = pytest.mark.qdrant
FINANCE, INTERN = IDENTITIES["finance"], IDENTITIES["intern"]
PRIVATE = [
    ("POST", "/v1/query"),
    ("POST", "/v1/search"),
    ("GET", "/v1/documents"),
    ("GET", "/v1/documents/x/outline"),
    ("GET", "/v1/documents/x/pages/1"),
    ("GET", "/v1/documents/x/pages/1/image"),
    ("GET", "/v1/evals/results"),
]


def signed(**changes):
    claims = {
        "sub": "u",
        "tenant_id": "acme",
        "roles": ["finance"],
        "iss": SETTINGS.jwt_issuer,
        "aud": SETTINGS.jwt_audience,
        "exp": int(time.time()) + 60,
    }
    claims = {k: v for k, v in {**claims, **changes}.items() if v is not None}
    return {"Authorization": f"Bearer {jwt.encode(claims, SETTINGS.jwt_secret, 'HS256')}"}


def call(client, method, path, headers=None):
    body = {"question": "revenue"} if method == "POST" else None
    return client.request(method, path, json=body, headers=headers)


@pytest.mark.parametrize(("method", "path"), PRIVATE)
def test_no_token_is_401(client, method, path):
    assert call(client, method, path).status_code == 401


@pytest.mark.parametrize(
    "headers",
    [
        {"Authorization": "Bearer nonsense"},
        {"Authorization": "Basic dXNlcjpwYXNz"},
        signed(exp=int(time.time()) - 1),
        signed(exp=None),
        signed(aud="another-api"),
        signed(iss="another-issuer"),
        {"Authorization": f"Bearer {jwt.encode({'tenant_id': 'acme'}, None, 'none')}"},
        {"Authorization": f"Bearer {jwt.encode({'tenant_id': 'acme'}, 'y' * 40, 'HS256')}"},
    ],
)
def test_bad_tokens_are_401(client, headers):
    assert call(client, "POST", "/v1/search", headers).status_code == 401


@pytest.mark.parametrize(
    "changes", [{"tenant_id": None}, {"roles": None}, {"roles": []}, {"sub": None}]
)
@pytest.mark.parametrize(("method", "path"), PRIVATE)
def test_tokens_without_tenant_or_roles_are_403(client, method, path, changes):
    assert call(client, method, path, signed(**changes)).status_code == 403


def test_unknown_routes_need_a_token_too(client):
    assert client.get("/v1/anything").status_code == 401


@pytest.mark.parametrize("field", ["tenant_id", "roles", "filter"])
def test_a_body_cannot_name_a_tenant_or_role(client, field):
    body = {"question": "revenue", field: "globex"}
    assert client.post("/v1/search", json=body, headers=bearer(FINANCE)).status_code == 422


def test_hidden_and_missing_documents_answer_alike(client, indexed):
    secret = next(
        d.doc_id
        for d in indexed.metadata.list_documents(IDENTITIES["admin"])
        if d.title == "Acme board compensation memo"
    )
    for suffix in ("/outline", "/pages/1", "/pages/1/image"):
        hidden = client.get(f"/v1/documents/{secret}{suffix}", headers=bearer(FINANCE))
        missing = client.get(f"/v1/documents/{'0' * 16}{suffix}", headers=bearer(FINANCE))
        assert hidden.status_code == missing.status_code == 404
        assert hidden.content == missing.content
        allowed = client.get(f"/v1/documents/{secret}{suffix}", headers=bearer(IDENTITIES["admin"]))
        assert allowed.status_code == 200


def test_page_view_and_image(client):
    headers = bearer(FINANCE)
    documents = client.get("/v1/documents", headers=headers).json()
    doc = next(d for d in documents if "Q3" in d["title"])
    page = client.get(f"/v1/documents/{doc['doc_id']}/pages/1", headers=headers).json()
    assert "table" in {c["kind"] for c in page["chunks"]}
    image = client.get(f"/v1/documents/{doc['doc_id']}/pages/1/image", headers=headers)
    assert image.headers["content-type"] == "image/png"
    assert image.headers["cache-control"] == "no-store"
    assert client.get(f"/v1/documents/{doc['doc_id']}/pages/99", headers=headers).status_code == 404


def ask(client, ctx, question, **extra):
    response = client.post("/v1/query", json={"question": question, **extra}, headers=bearer(ctx))
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return sse_events(response.text)


def test_stream_order_and_answer(client):
    events = ask(client, FINANCE, "What was the operating margin?", debug=True)
    names = [name for name, _ in events]
    assert names[0] == "status"
    assert names[-1] == "final"
    assert names.index("retrieval") < names.index("token")
    final = events[-1][1]
    assert final["answer"]["status"] == "answered"
    assert "11.6%" in final["answer"]["text"]
    streamed = "".join(data["text"] for name, data in events if name == "token")
    assert streamed.strip() == final["answer"]["text"]
    assert final["answer"]["citations"][0]["title"] == "Acme Q3 FY26 financial results"


def test_debug_data_is_only_sent_on_request(client):
    assert "retrieval" not in {name for name, _ in ask(client, FINANCE, "revenue")}


def test_same_question_differs_by_role(client):
    question = "What is the chief executive base salary?"
    admin = ask(client, IDENTITIES["admin"], question)[-1][1]["answer"]
    intern = ask(client, INTERN, question)[-1][1]["answer"]
    assert "640,000" in admin["text"]
    assert "640,000" not in json.dumps(intern)


def test_unanswerable_question_abstains_after_three_searches(client):
    final = ask(client, FINANCE, "zebra migration kilimanjaro altitude")[-1][1]
    assert final["answer"]["abstain_reason"] == "no_evidence"
    assert final["usage"]["retrievals"] == 3


def test_model_failure_becomes_a_plain_error_event(make_client):
    class Broken:
        async def complete(self, purpose, messages, max_tokens):
            raise RuntimeError("secret-internal-detail")

    events = ask(make_client(Broken()), FINANCE, "revenue")
    assert events[-1][0] == "error"
    assert "secret-internal-detail" not in json.dumps(events)


@pytest.mark.parametrize("content", [None, "not json", '{"kind": "smoke"}', "[]"])
def test_results_are_absent_until_a_full_run(make_client, tmp_path, content):
    path = tmp_path / "results.json"
    if content is not None:
        path.write_text(content)
    settings = Settings(jwt_secret=SETTINGS.jwt_secret, results_path=path)
    response = make_client(settings=settings).get("/v1/evals/results", headers=bearer(FINANCE))
    assert response.status_code == 404
    assert response.json()["code"] == "results_not_generated"


def test_demo_tokens_work_in_demo_mode_only(client, make_client):
    issued = client.post("/v1/demo/token", json={"user": "user_intern"}).json()
    headers = {"Authorization": f"Bearer {issued['token']}"}
    assert client.get("/v1/documents", headers=headers).status_code == 200
    assert client.post("/v1/demo/token", json={"user": "root"}).status_code == 422
    production = make_client(settings=Settings(jwt_secret=SETTINGS.jwt_secret))
    assert production.post("/v1/demo/token", json={"user": "admin"}).status_code == 401
    assert (
        production.post(
            "/v1/demo/token", json={"user": "admin"}, headers=bearer(FINANCE)
        ).status_code
        == 404
    )


def test_a_weak_secret_stops_start_up():
    with pytest.raises(ValueError, match="at least 32"):
        create_app(Settings(jwt_secret="short"))


def test_metrics_have_stages_and_no_identities(client):
    ask(client, FINANCE, "What was the operating margin?")
    text = client.get("/metrics").text
    assert 'permvault_stage_latency_seconds_bucket{le="0.001",stage="bm25"}' in text
    assert 'permvault_requests_total{route="/v1/query",status="200"}' in text
    for word in ("acme", "globex", "user_finance", "Acme Q3"):
        assert word not in text


def test_audit_log_has_no_question_text(client, indexed):
    ask(client, FINANCE, "a very recognisable question about revenue")
    rows = indexed.metadata._db.execute("SELECT * FROM audit_log").fetchall()
    assert rows
    assert all("recognisable" not in str(tuple(row)) for row in rows)


def test_cors_allows_only_the_web_origin(client):
    def allowed(origin):
        headers = {"Origin": origin, "Access-Control-Request-Method": "POST"}
        response = client.options("/v1/query", headers=headers)
        return response.headers.get("access-control-allow-origin")

    assert allowed(SETTINGS.web_origin) == SETTINGS.web_origin
    assert allowed("https://evil.example") is None
