import json
from dataclasses import dataclass, field

import httpx2
import pytest
from pydantic import SecretStr

from pm_copilot.account.gateway import (
    AccountAccess,
    AccountGateway,
    Condition,
    ContentConfigurationSummary,
    GatewayAccessDeniedError,
    GatewayQueryError,
    InvalidKcpPathError,
    format_content_configurations,
)

pytestmark = pytest.mark.anyio

URL_TEMPLATE = "https://pm.example:31000/gateway/api/clusters/{kcp_path}/graphql"
ACCESS = AccountAccess(SecretStr("id-token"), "root:orgs:sub:a1")


def listed(*items: dict[str, object]) -> dict[str, object]:
    return {
        "data": {"ui_platform_mesh_io": {"v1alpha1": {"ContentConfigurations": {"items": items}}}}
    }


@dataclass
class FakeGateway:
    response: httpx2.Response
    requests: list[httpx2.Request] = field(default_factory=list)

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.response

    async def list(self) -> list[ContentConfigurationSummary]:
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(self)) as http:
            return await AccountGateway(http, URL_TEMPLATE).list_content_configurations(ACCESS)


async def test_lists_the_content_configurations_with_their_conditions() -> None:
    gateway = FakeGateway(
        httpx2.Response(
            200,
            json=listed(
                {
                    "metadata": {"name": "httpbin"},
                    "status": {
                        "conditions": [
                            {"type": "Ready", "status": "True", "reason": None, "message": None}
                        ]
                    },
                },
                {"metadata": {"name": "fresh"}, "status": None},
            ),
        )
    )

    assert await gateway.list() == [
        ContentConfigurationSummary("httpbin", [Condition("Ready", "True")]),
        ContentConfigurationSummary("fresh", []),
    ]


async def test_queries_the_gateway_of_the_workspace_with_the_user_token() -> None:
    gateway = FakeGateway(httpx2.Response(200, json=listed()))

    await gateway.list()

    [request] = gateway.requests
    assert request.method == "POST"
    assert (
        str(request.url) == "https://pm.example:31000/gateway/api/clusters/root:orgs:sub:a1/graphql"
    )
    assert request.headers["Authorization"] == "Bearer id-token"
    assert "ContentConfigurations" in json.loads(request.content)["query"]


@pytest.mark.parametrize("status_code", [401, 403])
async def test_reports_a_refused_token(status_code: int) -> None:
    with pytest.raises(GatewayAccessDeniedError):
        await FakeGateway(httpx2.Response(status_code)).list()


async def test_reports_graphql_errors() -> None:
    gateway = FakeGateway(
        httpx2.Response(200, json={"data": None, "errors": [{"message": "forbidden"}]})
    )

    with pytest.raises(GatewayQueryError, match="forbidden"):
        await gateway.list()


@pytest.mark.parametrize(
    "kcp_path",
    ["root", "root:platform-mesh-system", "root:orgs", "root:orgs:Sub", "root:orgs:sub/../x", ""],
)
def test_accepts_only_organization_and_account_workspaces(kcp_path: str) -> None:
    with pytest.raises(InvalidKcpPathError):
        AccountAccess(SecretStr("id-token"), kcp_path)


def test_keeps_the_token_out_of_its_representation() -> None:
    assert "id-token" not in repr(ACCESS)


def test_needs_the_workspace_placeholder_in_the_url() -> None:
    with pytest.raises(ValueError, match="kcp_path"):
        AccountGateway(httpx2.AsyncClient(), "https://pm.example/gateway/graphql")


def test_formats_the_content_configurations_for_the_model() -> None:
    items = [
        ContentConfigurationSummary("httpbin", [Condition("Ready", "False", "Invalid")]),
        ContentConfigurationSummary("fresh", []),
    ]

    assert format_content_configurations("root:orgs:sub:a1", items) == (
        "ContentConfigurations in the workspace root:orgs:sub:a1:\n"
        "- httpbin: Ready=False (Invalid)\n"
        "- fresh: no conditions yet"
    )
    assert format_content_configurations("root:orgs:sub:a1", []) == (
        "The workspace root:orgs:sub:a1 has no ContentConfigurations of its own."
    )
