import json
from collections.abc import Iterator
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from openmfp_copilot import main
from openmfp_copilot.github.client import GitHubClient

LOCALHOST = "http://localhost:8000"
MCP_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
    "MCP-Protocol-Version": "2025-11-25",
}


@pytest.fixture
def localhost_client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app, base_url=LOCALHOST) as client:
        yield client


def rpc(method: str, params: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}


def sse_result(response: httpx2.Response) -> dict[str, Any]:
    [data] = [
        line.removeprefix("data: ")
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    message = json.loads(data)
    result: dict[str, Any] = message["result"]
    return result


def test_mcp_endpoint_lists_the_tools_without_a_session(localhost_client: TestClient) -> None:
    response = localhost_client.post("/mcp", json=rpc("tools/list", {}), headers=MCP_HEADERS)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "mcp-session-id" not in response.headers
    tools = sse_result(response)["tools"]
    assert [tool["name"] for tool in tools] == [
        "list_libraries",
        "search_docs",
        "get_readme",
        "get_document",
    ]
    assert tools[3]["annotations"] == {
        "readOnlyHint": True,
        "idempotentHint": True,
        "openWorldHint": True,
    }


def test_mcp_tools_use_the_clients_created_at_app_startup(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    readme = httpx2.Response(200, text="# Platform Mesh Portal\n")
    github_requests: list[httpx2.Request] = []

    def fake_github(http: httpx2.AsyncClient, token: SecretStr | None) -> GitHubClient:
        def handler(request: httpx2.Request) -> httpx2.Response:
            github_requests.append(request)
            return readme

        return GitHubClient(httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))

    monkeypatch.setattr(main, "GitHubClient", fake_github)
    arguments = {"organization": "platform-mesh", "name": "portal"}

    with TestClient(app, base_url=LOCALHOST) as client:
        response = client.post(
            "/mcp",
            json=rpc("tools/call", {"name": "get_readme", "arguments": arguments}),
            headers=MCP_HEADERS,
        )

    result = sse_result(response)
    assert result["isError"] is False
    assert result["content"][0]["text"] == "# Platform Mesh Portal\n"
    [request] = github_requests
    assert request.url.path == "/repos/platform-mesh/ui/readme/apps/portal"


@pytest.mark.parametrize(
    ("base_url", "origin", "status", "detail"),
    [
        ("http://evil.example", None, 421, "Invalid Host header"),
        (LOCALHOST, "http://evil.example", 403, "Invalid Origin header"),
    ],
)
def test_mcp_endpoint_rejects_requests_from_outside_localhost(
    app: FastAPI, base_url: str, origin: str | None, status: int, detail: str
) -> None:
    headers = MCP_HEADERS | ({"Origin": origin} if origin else {})

    with TestClient(app, base_url=base_url) as client:
        response = client.post("/mcp", json=rpc("tools/list", {}), headers=headers)

    assert response.status_code == status
    assert response.text == detail
