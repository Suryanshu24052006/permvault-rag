from fastapi import FastAPI
from fastapi.testclient import TestClient

from deploy.hosted import Hosted, web_app


def test_only_the_api_paths_reach_the_api(tmp_path):
    (tmp_path / "index.html").write_text("web app")
    api = FastAPI()

    @api.get("/{path:path}")
    def anything(path: str) -> str:
        return "api"

    client = TestClient(Hosted(api, web_app(str(tmp_path))))
    assert client.get("/v1/documents").json() == client.get("/healthz").json() == "api"
    page = client.get("/")
    assert page.text == "web app"
    assert "frame-ancestors 'none'" in page.headers["Content-Security-Policy"]
    assert client.get("/metrics").status_code == 404
    assert client.get("/v1").status_code == 404
    assert client.get("/..%2f..%2fpyproject.toml").status_code == 404
