from mcp.server import MCPServer

from openmfp_copilot.libraries.models import Library
from openmfp_copilot.libraries.repository import KNOWN_LIBRARIES

SERVER_NAME = "openmfp-copilot"
INSTRUCTIONS = (
    "Answers questions about the OpenMFP and Platform Mesh libraries and portal apps. "
    "Libraries are identified by organization and name, because both organizations have "
    "repositories called portal-ui-lib, portal-server-lib and portal."
)


def create_server() -> MCPServer:
    server = MCPServer(SERVER_NAME, title="OpenMFP Copilot", instructions=INSTRUCTIONS)

    @server.tool(
        description=(
            "List the OpenMFP and Platform Mesh repositories this server covers, "
            "with organization, name, kind (ui, server, cli or app) and GitHub URL."
        )
    )
    def list_libraries() -> list[Library]:
        return list(KNOWN_LIBRARIES)

    return server
