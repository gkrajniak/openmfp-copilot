# OpenMFP Copilot

An AI copilot for the [OpenMFP](https://github.com/openmfp) and [Platform Mesh](https://github.com/platform-mesh) libraries and portal apps.

## Roadmap

| Stage | Topic | Status |
|---|---|---|
| 1 | FastAPI backend skeleton | done |
| 2 | LLM API: structured outputs, tool calling, streaming | done |
| 3 | RAG with PostgreSQL + pgvector | done |
| 4 | MCP server for OpenMFP and Platform Mesh libraries | done |
| 5 | React frontend | done |
| 6 | LangChain / LangGraph on the existing stack (e.g. a LangGraph agent or a LangChain retriever over pgvector) | planned |
| 7 | UI improvements: follow-up questions (conversation), library browser with an organization/repository filter, stop and copy buttons, clearer tool-call status, example questions | planned |

## Repository layout

```
backend/      Python package (FastAPI), managed with uv
frontend/     React app (stage 5)
compose.yaml  Local PostgreSQL with pgvector (stage 3)
```

## Database

Requirements: Docker with Compose. Stage 3 stores documentation embeddings in PostgreSQL with the [pgvector](https://github.com/pgvector/pgvector) extension.

```bash
docker compose up -d --wait   # postgres://copilot:copilot@localhost:5432/openmfp_copilot
docker compose down           # stop; add -v to delete the data volume
```

Migrations use [Alembic](https://alembic.sqlalchemy.org/) and read `OPENMFP_COPILOT_DATABASE_URL` (defaults to the database above):

```bash
cd backend
uv run alembic upgrade head                 # apply all migrations
uv run alembic revision -m "add chunks"     # create a new migration in backend/migrations/versions
uv run alembic downgrade -1                 # undo the last migration
```

Fill the database with the README chunks of all libraries (needs `OPENMFP_COPILOT_VOYAGE_API_KEY`). A README whose content (SHA-256) and embedding model are unchanged since the last run is skipped; a changed one replaces its chunks:

```bash
cd backend
uv run python -m openmfp_copilot.ingest           # only new or changed READMEs
uv run python -m openmfp_copilot.ingest --force   # re-ingest everything, e.g. after changing the chunker
```

### Retrieval eval

`backend/evals/retrieval_questions.toml` lists test questions, each with the chunks that answer it, identified by heading path (the first line of a chunk, e.g. `openmfp/portal-ui-lib > Portal UI Library > Requirements`). The eval embeds every question, ranks all stored chunks, and reports for each `k` how many questions get all their expected chunks within the top `k`. Run it after ingesting, and after changing the docs, the chunker or the embedding model:

```bash
cd backend
uv run python -m openmfp_copilot.evals.retrieval
```

It exits with 1 when a label no longer matches any stored chunk (for example after a README heading was renamed).

Tests use a separate `openmfp_copilot_test` database, which they create and migrate on their own; each test is rolled back. In CI the database tests are required.

## Backend

Requirements: [uv](https://docs.astral.sh/uv/). uv installs the Python version from `backend/.python-version` if it is missing.

```bash
cd backend
uv sync                      # create .venv and install dependencies
cp .env.example .env         # then set OPENMFP_COPILOT_ANTHROPIC_API_KEY
uv run fastapi dev           # http://localhost:8000, API docs at /docs
```

`POST /ask` calls the Claude API and needs an API key from [platform.claude.com](https://platform.claude.com). Without `OPENMFP_COPILOT_ANTHROPIC_API_KEY`, the SDK falls back to `ANTHROPIC_API_KEY`.

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What is portal-ui-lib for?"}'
```

`POST /ask` and `POST /ask/stream` use retrieval-augmented generation. Before calling Claude, the backend embeds the question and puts the `OPENMFP_COPILOT_RAG_TOP_K` (default 8) closest documentation chunks into the prompt; run the ingest command first, see [Database](#database). Claude can also search the chunks again with the `search_docs` tool, or read a whole README from GitHub with the `get_readme` tool (without a token, GitHub allows 60 requests per hour). If the retrieval fails, the question is answered without chunks.

`POST /ask/stream` streams the answer as Server-Sent Events: first a `sources` event with the retrieved chunks (`[{"organization", "repository", "source_path", "chunk_index", "heading", "distance"}]`), then `delta` events with `{"text": "..."}` and a `tool_call` event with `{"name": "...", "input": {...}}` before each tool runs, then `done`, or `error` with `{"detail": "..."}`.

`POST /agent/ask` answers the same question with a LangGraph agent instead of the hand-written loop: langchain's `create_agent` with `ChatAnthropic`, the `search_docs` tool backed by a LangChain retriever over the same chunks, and `get_readme`. It returns `{"answer", "sources", "tool_calls"}` as plain JSON (no structured `organization`/`confidence`, no streaming), so both implementations can be compared:

```bash
curl -s localhost:8000/agent/ask -H 'content-type: application/json' \
  -d '{"question": "How do I build both server libraries?"}'
```

```bash
curl -sN localhost:8000/ask/stream -H 'content-type: application/json' \
  -d '{"question": "What is portal-ui-lib for?"}'
```

### MCP server

`openmfp_copilot.mcp_server` is an [MCP](https://modelcontextprotocol.io) server with three tools, available over stdio and over Streamable HTTP:

| Tool | Returns |
|---|---|
| `list_libraries` | The covered repositories (organization, name, kind, GitHub URL) |
| `search_docs(query)` | The `OPENMFP_COPILOT_RAG_TOP_K` closest documentation excerpts with repository, heading path and cosine distance (needs the database with ingested chunks and the Voyage API key) |
| `get_readme(organization, name)` | The whole README of one covered repository from GitHub |

The server has no language model of its own: the client (for example Claude Code) decides when to call the tools and writes the answer. It reads `backend/.env` like the backend.

- **stdio**: the client starts the server as a subprocess. From the repository root:

  ```bash
  claude mcp add openmfp-copilot -- uv --directory "$PWD/backend" run python -m openmfp_copilot.mcp_server
  ```

- **Streamable HTTP**: there is no separate MCP process; the backend serves it at `http://localhost:8000/mcp` (stateless, no sessions), using the clients it created at startup. Start the backend, check the endpoint, then add it to Claude Code:

  ```bash
  cd backend
  docker compose -f ../compose.yaml up -d --wait   # PostgreSQL, used by search_docs
  uv run fastapi dev                               # http://localhost:8000, MCP at /mcp

  # in another terminal: list the tools (the answer is a Server-Sent Event)
  curl -s http://localhost:8000/mcp \
    -H 'Content-Type: application/json' \
    -H 'Accept: application/json, text/event-stream' \
    -H 'MCP-Protocol-Version: 2025-11-25' \
    -d '{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}'

  claude mcp add --transport http openmfp-copilot-http http://localhost:8000/mcp
  ```

  There is no authentication, so it is for local use only: requests whose `Host` or `Origin` header is not `localhost`, `127.0.0.1` or `[::1]` are rejected (421 / 403).

Checks:

```bash
uv run pytest                # tests; database tests are skipped unless PostgreSQL is running
uv run ruff check .          # lint
uv run ruff format .         # format
uv run mypy src tests        # type check (strict)
```

## Frontend

React 19 + TypeScript single-page app built with [Vite](https://vite.dev) and styled with [Tailwind CSS](https://tailwindcss.com). Requirements: Node.js (Vite needs 20.19+ or 22.12+; developed with 24) and [pnpm](https://pnpm.io).

```bash
cd frontend
pnpm install
pnpm dev                     # http://localhost:5173
```

The page sends the question to the backend's `POST /ask/stream` (start the backend first) and shows the answer as it streams in (rendered as GitHub-flavoured markdown with react-markdown), the tool calls Claude makes, and the retrieved sources in a collapsible list. The backend address defaults to `http://localhost:8000` and can be changed with `VITE_API_BASE_URL`. The backend must allow the page's origin in `OPENMFP_COPILOT_CORS_ORIGINS` (default `["http://localhost:5173"]`).

Checks:

```bash
pnpm test                    # Vitest
pnpm lint                    # oxlint
pnpm build                   # type check (tsc -b) and production build into dist/
```

## License

[Apache-2.0](LICENSE)
