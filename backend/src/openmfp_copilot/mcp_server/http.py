from starlette.applications import Starlette

from openmfp_copilot.mcp_server.server import ResourcesFactory, create_server

MCP_PATH = "/mcp"


def create_http_app(resources: ResourcesFactory) -> Starlette:
    return create_server(resources).streamable_http_app(
        streamable_http_path=MCP_PATH, stateless_http=True
    )
