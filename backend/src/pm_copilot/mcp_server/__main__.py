from pm_copilot.config import get_settings
from pm_copilot.mcp_server.server import connect_resources, create_server

if __name__ == "__main__":
    create_server(lambda: connect_resources(get_settings())).run(transport="stdio")
