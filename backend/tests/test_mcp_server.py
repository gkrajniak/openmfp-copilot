import pytest
from mcp import Client

from openmfp_copilot.mcp_server.server import create_server

pytestmark = pytest.mark.anyio


async def test_server_describes_itself_and_lists_its_tools() -> None:
    async with Client(create_server()) as client:
        tools = (await client.list_tools()).tools

        assert client.server_info is not None
        assert client.server_info.name == "openmfp-copilot"
        assert "organization and name" in (client.instructions or "")
    assert [tool.name for tool in tools] == ["list_libraries"]
    assert "kind (ui, server, cli or app)" in (tools[0].description or "")


async def test_list_libraries_returns_every_covered_repository() -> None:
    async with Client(create_server()) as client:
        result = await client.call_tool("list_libraries", {})

    assert result.is_error is False
    assert result.structured_content is not None
    libraries = result.structured_content["result"]
    assert len(libraries) == 8
    assert libraries[5] == {
        "organization": "platform-mesh",
        "name": "portal-ui-lib",
        "kind": "ui",
        "repository_url": "https://github.com/platform-mesh/portal-ui-lib",
    }
