import re
from dataclasses import dataclass
from typing import Any

import httpx2
from pydantic import SecretStr

KCP_PATH_PATTERN = re.compile(r"^root:orgs(:[a-z0-9]([a-z0-9-]*[a-z0-9])?)+$")
KCP_PATH_PLACEHOLDER = "{kcp_path}"

LIST_CONTENT_CONFIGURATIONS = """
query {
  ui_platform_mesh_io {
    v1alpha1 {
      ContentConfigurations {
        items {
          metadata { name }
          status { conditions { type status reason message } }
        }
      }
    }
  }
}
"""


class InvalidKcpPathError(ValueError):
    def __init__(self, kcp_path: str) -> None:
        super().__init__(f"'{kcp_path}' is not the workspace path of an organization or account")
        self.kcp_path = kcp_path


class GatewayAccessDeniedError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"The gateway refused the request with status {status_code}")
        self.status_code = status_code


class GatewayQueryError(Exception):
    def __init__(self, messages: list[str]) -> None:
        super().__init__("; ".join(messages) or "The gateway returned no data")
        self.messages = messages


@dataclass(frozen=True)
class AccountAccess:
    token: SecretStr
    kcp_path: str

    def __post_init__(self) -> None:
        if not KCP_PATH_PATTERN.fullmatch(self.kcp_path):
            raise InvalidKcpPathError(self.kcp_path)


@dataclass(frozen=True)
class Condition:
    type: str
    status: str
    reason: str | None = None
    message: str | None = None


@dataclass(frozen=True)
class ContentConfigurationSummary:
    name: str
    conditions: list[Condition]


class AccountGateway:
    def __init__(self, http: httpx2.AsyncClient, url_template: str) -> None:
        if KCP_PATH_PLACEHOLDER not in url_template:
            raise ValueError(f"The gateway URL must contain {KCP_PATH_PLACEHOLDER}")
        self._http = http
        self._url_template = url_template

    def url(self, kcp_path: str) -> str:
        return self._url_template.replace(KCP_PATH_PLACEHOLDER, kcp_path)

    async def list_content_configurations(
        self, access: AccountAccess
    ) -> list[ContentConfigurationSummary]:
        data = await self._query(access, LIST_CONTENT_CONFIGURATIONS)
        items = data["ui_platform_mesh_io"]["v1alpha1"]["ContentConfigurations"]["items"]
        return [content_configuration_summary(item) for item in items]

    async def _query(self, access: AccountAccess, query: str) -> dict[str, Any]:
        response = await self._http.post(
            self.url(access.kcp_path),
            json={"query": query},
            headers={"Authorization": f"Bearer {access.token.get_secret_value()}"},
        )
        if response.status_code in (httpx2.codes.UNAUTHORIZED, httpx2.codes.FORBIDDEN):
            raise GatewayAccessDeniedError(response.status_code)
        response.raise_for_status()
        body = response.json()
        errors = [str(error.get("message", error)) for error in body.get("errors") or []]
        if errors or not body.get("data"):
            raise GatewayQueryError(errors)
        return dict(body["data"])


def content_configuration_summary(item: dict[str, Any]) -> ContentConfigurationSummary:
    conditions = (item.get("status") or {}).get("conditions") or []
    return ContentConfigurationSummary(
        name=item["metadata"]["name"],
        conditions=[
            Condition(
                type=condition["type"],
                status=condition["status"],
                reason=condition.get("reason"),
                message=condition.get("message"),
            )
            for condition in conditions
        ],
    )


def format_content_configurations(kcp_path: str, items: list[ContentConfigurationSummary]) -> str:
    if not items:
        return f"The workspace {kcp_path} has no ContentConfigurations of its own."
    lines = [f"ContentConfigurations in the workspace {kcp_path}:"]
    for item in items:
        conditions = ", ".join(
            f"{condition.type}={condition.status}"
            + (f" ({condition.reason})" if condition.reason else "")
            for condition in item.conditions
        )
        lines.append(f"- {item.name}: {conditions or 'no conditions yet'}")
    return "\n".join(lines)
