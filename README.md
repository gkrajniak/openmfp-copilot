# Platform Mesh Copilot

An AI copilot (formerly OpenMFP Copilot) that answers developer questions about the [Platform Mesh](https://github.com/platform-mesh) and [OpenMFP](https://github.com/openmfp) libraries and portal apps, grounded in their documentation.

- **Question answering with RAG**: the READMEs and `docs/` files of the covered repositories are split into chunks, embedded with [Voyage AI](https://www.voyageai.com) and stored in PostgreSQL with [pgvector](https://github.com/pgvector/pgvector). Each question gets the closest chunks as context, and Claude can search again or read a whole README with tools.
- **Web UI**: a React chat that streams each answer from the LangGraph agent as markdown, shows the tool calls and lists the sources. The agent keeps the conversation on the server, so follow-up questions are answered in its context; "New conversation" starts a new thread. A dropdown next to Ask picks the Claude model for the next question (with its price; the browser remembers the choice), and each answer names the model that wrote it.
- **MCP server**: the same documentation tools for MCP clients such as Claude Code, over stdio or HTTP.
- **Two implementations**: a hand-written tool loop on the Anthropic SDK (`/ask`) and a LangGraph agent built with LangChain (`/agent/ask`), for comparison.

Covered repositories (organization/name, because both organizations have `portal-ui-lib`, `portal-server-lib` and `portal`): `openmfp/portal-ui-lib`, `openmfp/portal-server-lib`, `openmfp/webcomponents`, `openmfp/create-micro-frontend`, `openmfp/portal`, and from the [`platform-mesh/ui`](https://github.com/platform-mesh/ui) monorepo `platform-mesh/portal-ui-lib`, `platform-mesh/portal-server-lib`, `platform-mesh/portal`, `platform-mesh/generic-resource-ui`, `platform-mesh/iam-ui`, `platform-mesh/marketplace-ui` and the workspace itself as `platform-mesh/ui`.

A library in a monorepo keeps its own name; `github_repository` and `directory` say where its README is (for example `ui` and `libs/portal-ui-lib`), and it is read from GitHub's `/repos/{owner}/{repo}/readme/{directory}` endpoint.

## How it works

```
ingest (CLI)   GitHub README + docs/*.md → split by headings → Voyage embeddings → PostgreSQL + pgvector

question       embed question → 14 closest chunks → Claude (Haiku 5.5)
                                                    ├─ search_docs   (search the chunks again)
                                                    ├─ get_readme    (read a whole README from GitHub)
                                                    └─ get_document  (read a whole docs/ file from GitHub)
                                                 → answer + sources
```

## Repository layout

```
backend/                     Python 3.14 package (FastAPI), managed with uv
  src/pm_copilot/
    api/                     HTTP endpoints
    ask/                     /ask: Anthropic SDK tool loop, streaming
    agent/                   /agent/ask: LangChain retriever + LangGraph agent
    documents/               chunking, embeddings, search, ingestion
    mcp_server/              MCP server (stdio and Streamable HTTP)
    evals/                   retrieval eval, answer eval with an LLM judge
    docs_keeper/             reviews and rewrites docs so the copilot finds and answers from them
  migrations/                Alembic migrations
  evals/                     labeled eval questions with key facts
frontend/                    React + TypeScript app (Vite, Tailwind CSS), managed with pnpm
compose.yaml                 local PostgreSQL with pgvector
compose.langfuse.yaml        local Langfuse for traces of the LLM calls
scripts/                     langfuse-secrets.sh generates the Langfuse secrets
.github/workflows/           CI for backend, frontend and the retrieval eval
```

## Requirements

- [uv](https://docs.astral.sh/uv/) (installs Python 3.14 from `backend/.python-version` if needed)
- Docker with Compose, for PostgreSQL and Langfuse (Langfuse alone uses about 2.1 GiB of memory when idle)
- Node.js (Vite needs 20.19+ or 22.12+; developed with 24) and [pnpm](https://pnpm.io) 12, for the frontend
- An Anthropic API key from [platform.claude.com](https://platform.claude.com)
- A Voyage AI API key from [dashboard.voyageai.com](https://dashboard.voyageai.com). Without a payment method on the account, Voyage allows only 3 requests per minute.

## Quick start

```bash
# 1. Database and Langfuse
docker compose up -d --wait
scripts/langfuse-secrets.sh                       # once: random secrets in .env.langfuse
docker compose --env-file .env.langfuse -f compose.langfuse.yaml up -d --wait
# open http://localhost:3000, sign up, create an organization, a project and an API key pair

# 2. Backend
cd backend
uv sync
cp .env.example .env                              # set the two API keys and the Langfuse key pair
uv run alembic upgrade head                       # create the tables
uv run python -m pm_copilot.ingest                # embed and store the READMEs and docs/ files
uv run fastapi dev                                # http://localhost:8000, API docs at /docs

# 3. Frontend, in a second terminal
cd frontend
pnpm install
pnpm dev                                          # http://localhost:5173
```

Open http://localhost:5173 and ask, for example, "How do I build both server libraries?", then a follow-up such as "Which Node.js version do they need?". The conversation appears in Langfuse under Sessions, one trace per answer.

The backend does not start without the Langfuse key pair, so every answer is traced (see [Langfuse](#langfuse)).

## Configuration

The backend reads environment variables with the prefix `PM_COPILOT_`, or the same names from `backend/.env` (see `backend/.env.example`). Settings are read at startup, so restart the backend after changing them.

| Variable | Default | Purpose |
|---|---|---|
| `PM_COPILOT_ANTHROPIC_API_KEY` | none | Claude API key; falls back to `ANTHROPIC_API_KEY` |
| `PM_COPILOT_ANTHROPIC_MODEL` | `claude-haiku-5-5` | Default Claude model; one of `claude-haiku-5-5`, `claude-sonnet-5-5`, `claude-opus-5-5`, `claude-fable-5-2` |
| `PM_COPILOT_ANTHROPIC_EFFORT` | `low` | Effort: `low`, `medium`, `high`, `xhigh` or `max` |
| `PM_COPILOT_PROMPT_CACHE_TTL` | `5m` | How long the agent's prompt cache lives after its last use: `5m` or `1h` |
| `PM_COPILOT_VOYAGE_API_KEY` | none | Voyage AI API key; falls back to `VOYAGE_API_KEY` |
| `PM_COPILOT_VOYAGE_MODEL` | `voyage-4` | Embedding model (1024 dimensions) |
| `PM_COPILOT_RAG_TOP_K` | `14` | Chunks retrieved per question and per `search_docs` call |
| `PM_COPILOT_CONVERSATION_TOKEN_BUDGET` | `20000` | Input tokens for system prompt, tools, history and question in `/ask`, above which the oldest exchanges are dropped; in `/agent/ask`, the size of a thread above which its older messages are summarized |
| `PM_COPILOT_GITHUB_TOKEN` | none | GitHub token for ingest, `get_readme` and `get_document`; without it GitHub allows 60 requests per hour, with it 5,000. A fine-grained token with read-only access to public repositories is enough |
| `PM_COPILOT_GATEWAY_URL` | `https://pm.127-0-0-1.sslip.io:31000/gateway/api/clusters/{kcp_path}/graphql` | The Kubernetes GraphQL gateway of Platform Mesh; `{kcp_path}` becomes the workspace of the account open in the portal. The backend calls it with the user's own token, never with an admin kubeconfig |
| `PM_COPILOT_GATEWAY_CA_FILE` | none | CA certificate for the gateway's TLS, for example `../../platform-mesh/contrib/tilt/.secret/ca.crt` for the local Tilt cluster |
| `PM_COPILOT_LANGFUSE_PUBLIC_KEY` | none | Langfuse public key (`pk-lf-...`) from the project's API keys; required |
| `PM_COPILOT_LANGFUSE_SECRET_KEY` | none | Langfuse secret key (`sk-lf-...`) of the same key pair; required |
| `PM_COPILOT_LANGFUSE_BASE_URL` | `http://localhost:3000` | Langfuse instance the traces are sent to |
| `PM_COPILOT_DATABASE_URL` | `postgresql+asyncpg://copilot:copilot@localhost:5432/pm_copilot` | PostgreSQL connection |
| `PM_COPILOT_CORS_ORIGINS` | `["http://localhost:5173"]` | Browser origins allowed to call the API |
| `PM_COPILOT_ENVIRONMENT` | `local` | `local`, `test` or `production` |
| `PM_COPILOT_APP_NAME` | `Platform Mesh Copilot` | Name shown in the API docs and `/health` |

The frontend calls the backend at `http://localhost:8000`; set `VITE_API_BASE_URL` to change it at build time. An `apiBaseUrl` parameter in the page URL, such as `http://localhost:5173/?apiBaseUrl=http://localhost:9000`, overrides both; values that are not `http` or `https` URLs are ignored. Add `embedded=1` for the compact layout used in the Platform Mesh portal dialog.

In the portal dialog the copilot UI accepts the portal's `pm-copilot.context` message (the user's token and the open account) only from the origins in `VITE_PORTAL_ORIGINS`, a comma-separated list. An entry may use `*` for exactly one subdomain label, such as `https://*.portal.example.com`. Without the variable the local portal origins are allowed: `http://portal.localhost:4300`, `http://*.portal.localhost:4300`, `https://pm.127-0-0-1.sslip.io:31000` and `https://*.pm.127-0-0-1.sslip.io:31000`. The token stays in memory and goes to the backend as `Authorization: Bearer` with the workspace path in `X-PM-Kcp-Path`.

The default `RAG_TOP_K` of 14 comes from the retrieval eval: with 14 chunks every labeled question gets all the chunks that answer it. Since the `platform-mesh/ui` READMEs were added, 8 chunks leave out one of them. In the answer eval (one run each), 14 chunks raised `facts_covered` from 0.95 ± 0.06 to 0.99 ± 0.03, for about a third more input tokens.

## API

Interactive docs: http://localhost:8000/docs

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status, app name, version and environment |
| `GET /libraries` | Covered repositories; filter with `?organization=` and `?kind=` |
| `GET /libraries/{organization}/{name}` | One repository |
| `POST /libraries` | Add a repository to the list (kept in memory until restart) |
| `POST /ask` | Answer as JSON: `{"answer", "organization", "confidence"}` (structured output) |
| `POST /ask/stream` | The same answer as Server-Sent Events |
| `POST /agent/ask` | Answer from the LangGraph agent, which remembers the conversation: `{"thread_id", "answer", "sources", "tool_calls"}` |
| `POST /agent/ask/stream` | The agent's answer as Server-Sent Events; used by the frontend |
| `GET /agent/models` | The models a question may choose, with name and price per million input/output tokens, and the default: `{"default", "models": [{"id", "name", "input_usd_per_mtok", "output_usd_per_mtok"}]}` |
| `POST /mcp` | MCP server over Streamable HTTP, see [MCP server](#mcp-server) |

All question endpoints take `{"question": "..."}` (1–2000 characters) and return 502 when Claude gives no answer or the Claude API fails. `/ask` and `/ask/stream` also take the earlier exchanges of a conversation, oldest first, to answer follow-up questions: `"history": [{"question": "...", "answer": "..."}]`. `/agent/ask` and `/agent/ask/stream` keep the conversation on the server instead: send the `thread_id` of an earlier answer to continue it, or leave it out to start a new one (404, or an `error` event when streaming, for an unknown `thread_id`). They also take an optional `"model"` for that one answer, one of `claude-haiku-5-5`, `claude-sonnet-5-5`, `claude-opus-5-5` or `claude-fable-5-2` (422 for any other); without it the agent uses `PM_COPILOT_ANTHROPIC_MODEL`. Each model has its own prompt cache, so the first answer after a switch writes the conversation to the cache again.

In the portal dialog the frontend also sends the user's token as `Authorization: Bearer …` and the workspace of the open account as `X-PM-Kcp-Path` (an organization or account path below `root:orgs`; 400 for any other, 401 for a non-bearer `Authorization`). With both, the agent's `list_account_content` tool lists that workspace's ContentConfigurations and their conditions through `PM_COPILOT_GATEWAY_URL`, with the user's permissions. The token lives only for the request: it is not stored in the conversation and not traced.

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What is portal-ui-lib for?"}'

curl -sN localhost:8000/ask/stream -H 'content-type: application/json' \
  -d '{"question": "What is portal-ui-lib for?"}'

curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How do I set it up for local development?",
       "history": [{"question": "What is portal-ui-lib for?", "answer": "It sets up an Angular portal."}]}'

curl -s localhost:8000/agent/ask -H 'content-type: application/json' \
  -d '{"question": "How do I build both server libraries?"}'

curl -s localhost:8000/agent/ask -H 'content-type: application/json' \
  -d '{"question": "Which Node.js version do they need?", "thread_id": "<thread_id of the answer above>"}'

curl -sN localhost:8000/agent/ask/stream -H 'content-type: application/json' \
  -d '{"question": "How do I build both server libraries?"}'
```

### How a question is answered

Before calling Claude, the backend embeds the question and puts the closest chunks into the prompt. Claude can then search the chunks again with the `search_docs` tool, read a whole README from GitHub with `get_readme`, or read the whole `docs/` file an excerpt comes from with `get_document` (GitHub allows 60 unauthenticated requests per hour). `get_document` only reads Markdown files below the library's `docs/` folder; any other path is refused before GitHub is called. After 5 tool rounds the request fails with "too many tool calls". If the retrieval fails (Voyage or database down), the question is answered without chunks.

With a history, the backend first counts the tokens of the system prompt, tools, question and each earlier exchange with the Claude token counting endpoint, and drops the oldest exchanges until they fit `CONVERSATION_TOKEN_BUDGET` (the retrieved chunks are not counted). A follow-up such as "How do I configure it?" finds nothing on its own, so a short extra Claude call rewrites it into a standalone question ("How do I configure portal-ui-lib?") using the kept exchanges, and that question is used for retrieval. Claude itself gets the exchanges as earlier messages and the question as asked. If the rewrite is refused or cut off, retrieval uses the question as asked.

`/ask` and `/ask/stream` use [prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching): Claude can reuse its work on the start of a prompt when the next request begins with exactly the same text. Saving costs 1.25× the normal input price, reusing it 0.1×, and a saved prompt start lives 5 minutes after its last use. Each request marks three places to save up to:

1. the end of the system prompt, so tools and system prompt (about 1,170 tokens) are shared by every request;
2. the last answer in the history, so the next follow-up reuses the conversation up to there (the questions in the history differ from what was sent when they were asked, because those requests also carried the retrieved chunks);
3. the end of the request (automatic caching), so a second tool round reuses the first round's prompt, retrieved chunks included.

In a 3-turn conversation (`claude-haiku-5-5`), the second tool round of turn 1 read 2,736 of its 5,692 tokens from the cache, every later answer read the tools and system prompt, and turn 3 also read the first exchange. The answer calls cost 85% of the uncached input price: the retrieved chunks are new in every turn and are saved without being reused when no tool round follows. The follow-up rewrite is not cached, because its prompt changes from the start every time.

`/agent/ask` and `/agent/ask/stream` cache the same way with LangChain's `AnthropicPromptCachingMiddleware`: it marks the end of the system prompt and the last tool definition, and turns on automatic caching for the whole request, so every model call reuses the conversation up to its previous call. Measured in Langfuse (`claude-haiku-5-5`, two conversations): after two `get_readme` results, the second model call read 4,009 of its 8,330 tokens from the cache; the follow-up question read the earlier 8,328 of its 12,168 tokens; a new conversation read 1,527 tokens of system prompt and tools. The first call of a conversation pays the 1.25× write and costs 25% more than without caching; over the four calls the input cost 30% less. The cache lives 5 minutes after its last use, and every read restarts that time. Set `PM_COPILOT_PROMPT_CACHE_TTL=1h` when users usually ask their follow-up later than that: a 1-hour cache write costs 2× the input price instead of 1.25×, and reads cost 0.1× either way, so it pays off only when most follow-ups come between 5 and 60 minutes after the previous answer. Langfuse shows the time between the traces of a session.

`/ask/stream` and `/agent/ask/stream` send these events:

| Event | Data |
|---|---|
| `thread` | `{"thread_id"}`, first; `/agent/ask/stream` only |
| `sources` | Retrieved chunks: `[{"organization", "repository", "source_path", "chunk_index", "heading", "distance"}]` |
| `tool_call` | `{"name", "input"}`, before each tool runs |
| `delta` | `{"text"}`, a piece of the answer |
| `done` | `{}` |
| `error` | `{"detail"}` |

`/ask` and `/agent/ask` use the same model, retrieval, tools, prompt and limits. `/ask` is a hand-written loop on the Anthropic SDK with structured output and streaming; `/agent/ask` uses langchain's `create_agent` (a LangGraph graph) with `ChatAnthropic` and a LangChain retriever over the same chunks.

`/agent/ask` remembers conversations with a LangGraph [checkpointer](https://docs.langchain.com/oss/python/langgraph/persistence): after every step of the graph it saves the agent's state, the list of messages, in Postgres under the `thread_id`, and the next question in that thread starts from the saved messages. Everything is kept: each question with the chunks retrieved for it, the tool calls and their results, and the answers. A turn that fails (no answer, too many tool calls, Claude API error) is removed from the thread, so the next question continues from the last answer. The checkpointer creates its four `checkpoint*` tables when the backend starts, outside Alembic, and Alembic ignores tables that are not in its models.

`/agent/ask/stream` uses two of LangGraph's stream modes at once: `messages` gives the answer token by token (only from the agent's model step; the summary call is tagged `nostream`), and `updates` gives each finished model step, with complete tool calls and the stop reason. When the client disconnects (Stop in the UI), the text streamed so far is saved as the answer, replacing the turn's tool calls and results, so the agent remembers what the developer saw. A stopped turn without text is removed. The save runs in a shielded cancel scope, because after a disconnect every other `await` in the request is cancelled. A tool that was running keeps going in the background, and LangGraph discards its result.

Each turn adds about 2,400–4,300 tokens to the thread, mostly the retrieved chunks and the answer, and the whole thread is sent to Claude on every model call. LangChain's `SummarizationMiddleware` keeps it small: before each model call it estimates the thread's tokens (characters ÷ 3.3 for Claude), and above `CONVERSATION_TOKEN_BUDGET` an extra Claude call summarizes everything except the newest ~6,000 tokens. The summary then replaces those messages in the stored thread. Tool calls are never separated from their results. The summary prompt asks for the developer's goal, the facts given, actions taken (always "None" for now, kept for when the agent can make changes) and open questions, and the whole older part is summarized, earlier summaries included. Because the check runs before every model call, a large tool result can summarize the current question too. The turn then continues after the summary. In a 7-turn conversation (`claude-haiku-5-5`), turn 6 read 18,690 tokens. Turn 7 pushed the thread past the budget, turns 1–6 were summarized, and Claude read 8,054 tokens.

Summarizing edits the thread, and that matters for Claude's thinking blocks. The thread stores each answer's (hidden) reasoning, and every later call sends it back. Each block is only valid while everything before it is unchanged, and after a summary the newest kept messages carry blocks written before the summary existed. On `claude-fable-5-2` a request that sends such a block back fails with a 400; on the 5.5 models it may or may not. So every agent call sends the `thinking-binding-controls-2026-08-01` beta with `thinking.block_binding.prefix_mismatch_behavior: "drop_block"`, and Claude drops the outdated blocks and answers without that reasoning. The same applies when a conversation switches models: a model can't read another model's blocks, and they are dropped without charge.

## Documentation ingestion

`ingest` fetches the README of every covered library and every `.md` file under the `docs/` folder of the library's directory (so `libs/portal-ui-lib/docs/` belongs to `platform-mesh/portal-ui-lib` and the root `docs/` of `platform-mesh/ui` to the `ui` workspace). Each file is one source: it is split by headings, embedded with Voyage and stored. The chunks of a `docs/` file start with the file in their heading path, for example `openmfp/portal-ui-lib > docs/readme-luigi-context.md > Luigi Context`; README chunks keep `openmfp/portal-ui-lib > …`. A file whose content (SHA-256) and embedding model did not change since the last run is skipped, and a file that is gone from GitHub is removed. All files of a library are downloaded before anything is stored, so a failed download changes nothing.

An ingest makes one request per README, one file list per library and one request per `docs/` file, about 50 in all: without `PM_COPILOT_GITHUB_TOKEN`, GitHub's limit of 60 requests per hour allows about one run per hour.

```bash
cd backend
uv run python -m pm_copilot.ingest                # only new or changed files
uv run python -m pm_copilot.ingest --force        # re-ingest everything, e.g. after changing the chunker
```

It exits with 1 if a library failed; the others are still ingested.

### Retrieval eval

`backend/evals/retrieval_questions.toml` lists test questions, each with the chunks that answer it, identified by heading path (the first line of a chunk, e.g. `openmfp/portal-ui-lib > Portal UI Library > Requirements`). The eval ranks all stored chunks for every question and reports how many questions get all their expected chunks within the top `k`. Run it after ingesting, and after changing the docs, the chunker or the embedding model:

```bash
cd backend
uv run python -m pm_copilot.evals.retrieval
```

It exits with 1 when a question's expected chunks are not all within the top `PM_COPILOT_RAG_TOP_K` (the number of chunks the agent gets), including when a label no longer matches any stored chunk, for example after a README heading was renamed. Ranks can move by one between runs: the embeddings of the same text differ slightly from call to call, and some chunks are within 0.001 of each other.

### Answer eval

The retrieval eval checks that the right chunks are found; the answer eval checks the answers. Each question in `retrieval_questions.toml` also lists the key facts a correct answer must contain (`facts`), written from its labeled chunks, and a `kind`: `docs` (the README answers it), `partial` (the README only points elsewhere, so a correct answer says so instead of guessing a version or license) or `paraphrase` (the same need in a user's words).

The eval answers every question with the LangGraph agent, in a new in-memory thread, and a second model, `claude-sonnet-5-5`, grades the answer by calling a strict `submit_verdict` tool. It reads the question, the key facts, the labeled chunks plus everything the agent retrieved or read with tools, and the answer, and returns a verdict per fact (present, missing or contradicted, with a reason) and a list of invented details: configuration keys, commands, flags, versions or paths stated as facts that are not in the documentation. Three scores per question: `facts_covered` (share of facts present, the headline), `no_invented` and `no_contradiction` (1 or 0).

```bash
cd backend
uv run python -m pm_copilot.evals.answers                       # all questions
uv run python -m pm_copilot.evals.answers --cases q01,q04       # a subset
uv run python -m pm_copilot.evals.answers --variant v1          # after a change, next to baseline
uv run python -m pm_copilot.evals.answers --max-cost-usd 1      # stop starting questions after $1
uv run python -m pm_copilot.evals.answers --proxy               # through the Claude proxy
```

With `--proxy` both the agent and the judge use the proxy given by `ANTHROPIC_BASE_URL` and `ANTHROPIC_AUTH_TOKEN`, such as the one a Claude Code session sets, instead of `PM_COPILOT_ANTHROPIC_API_KEY`. The printed cost is the list price either way.

It prints a line per question, the means with a 95% confidence interval and the cost (agent, judge and failed attempts, from the token usage and the prices in `agent/catalog.py`), and writes each run to `.claude/hillclimb/agent-answers/<variant>/`: `results.jsonl` (scores, judge reasons, token usage, latency), `traces/` (the full conversation per question) and `errors.jsonl` (attempts that failed, such as API errors or timeouts; they are retried on the next run, and finished questions are skipped). The first run (`claude-haiku-5-5`, 26 questions, 1 repetition) scored `facts_covered` 0.97 ± 0.05, with no invented details and no contradictions, in 43 s for about $0.23, 93% of it for the judge.

#### Comparing models

To compare models, run the eval once per model with `PM_COPILOT_ANTHROPIC_MODEL` set, into its own folder:

```bash
PM_COPILOT_ANTHROPIC_MODEL=claude-sonnet-5-5 uv run python -m pm_copilot.evals.answers \
  --flow-dir ../.claude/hillclimb/agent-models --variant v1
```

First comparison (2026-12-20, 26 questions, 1 repetition, effort `low`, judged by `claude-sonnet-5-5`), in `.claude/hillclimb/agent-models/`:

| Variant | Model | `facts_covered` | `no_invented` | `no_contradiction` | Latency p50 | Agent cost per answer |
|---|---|---|---|---|---|---|
| `baseline` | `claude-haiku-5-5` | 0.96 ± 0.05 | 0.92 ± 0.10 | 1.00 | 3.7 s | $0.0008 |
| `v1` | `claude-sonnet-5-5` | 0.99 ± 0.02 | 0.96 ± 0.08 | 1.00 | 5.2 s | $0.017 |
| `v2` | `claude-opus-5-5` | 0.99 ± 0.02 | 0.85 ± 0.14 | 1.00 | 7.3 s | $0.036 |
| `v3` | `claude-fable-5-2` | 0.99 ± 0.02 | 0.88 ± 0.13 | 1.00 | 6.3 s | $0.069 |

Haiku missed a fact in three answers (q04, q11, q13), the others only in q13, whose answer sat in a docs fragment that ranked low. That doc was rewritten as one step-by-step guide ([openmfp/portal-ui-lib#837](https://github.com/openmfp/portal-ui-lib/pull/837)): q13's chunks now rank 7, 1, 13 and 5 instead of 3, 14, 18 and 7, and in a q13 rerun all four models covered all its facts. No model contradicted the docs. Most "invented" details were correct but not in the retrieved docs, such as "restart `ng serve` after changing the proxy config" or the library's `libs/portal-ui-lib` path; the larger models add more of them. The four runs cost $4.55: $3.20 for the agents, $1.35 for the judge. With one repetition the differences are within the confidence intervals, and the judge is the same model as `v1`, so it may favor Sonnet's answers.

## Docs keeper

The copilot is only as good as the docs it reads. `pm_copilot.docs_keeper` checks the docs of a covered library against rules that make them easy to retrieve section by section, and rewrites them. The rules come from measured rewrites ([openmfp/portal-ui-lib#837](https://github.com/openmfp/portal-ui-lib/pull/837)): one numbered procedure per task, with a subheading per step that is a topic of its own; headings that name their topic; screenshot contents as text; sections that read on their own; clear wording; and, for rewrites, every fact kept.

```bash
cd backend
uv run python -m pm_copilot.docs_keeper review openmfp/portal-ui-lib
uv run python -m pm_copilot.docs_keeper rewrite openmfp/portal-ui-lib README --out ../rewrite/README.md --model claude-opus-5-5
```

`review` reads the README and the `docs/` files, splits each one into the sections the copilot stores, and prints the rule violations per document with a fix and the cost. It changes nothing. `rewrite` reviews one document and always checks it against the source code: it makes a shallow clone of the repository into a temporary folder and runs a LangGraph graph. First a verify step lists every claim the code can confirm or contradict (commands, environment variables, defaults, ports, endpoints, imports, versions, paths, whether a setting is required) and looks each one up with three tools, `list_files`, `read_file` and `search_code`, which can't read outside the clone. Each claim gets a verdict (confirmed, contradicted with what the code says, or not found) and `path:line` evidence; evidence that doesn't exist in the clone is sent back to be fixed. Then Claude rewrites the document from the original, the findings and the corrections, a second call checks the rewrite against the original for missing facts and invented details (a fact changed to what the code says counts as correct), and when the check finds any, the rewrite runs again with them, up to `--max-rounds` (3). The verify step stops after `--max-verify-turns` (40) model calls. It writes the last rewrite to `--out` and prints the corrections with their evidence, the claims not found in the code, the fact check, the findings on the rewrite and the cost. Set `PM_COPILOT_GITHUB_TOKEN` when reviewing several libraries: without a token GitHub allows 60 requests per hour.

Every structured answer (the findings, the code verdicts, the fact check) comes back as a call to a strict submit tool (`submit_review`, `submit_code_check`, `submit_fact_check`) rather than as a structured output, so the docs keeper also works through a Claude proxy that passes tool calls on but drops structured outputs. By default it calls the Anthropic API with `PM_COPILOT_ANTHROPIC_API_KEY`. With `--proxy` it uses the proxy given by `ANTHROPIC_BASE_URL` and `ANTHROPIC_AUTH_TOKEN` instead, such as the one a Claude Code session sets. The printed cost is always the list price.

First rewrite (2026-12-21, `claude-opus-5-5`, $0.51): the openmfp/portal-ui-lib README, 2 rounds, fact check passed, findings 20 → 0. Stored locally in place of the upstream README and with the 10 questions about it relabeled, every question stayed within `rag_top_k`, and the answer eval went from 0.97 to 1.00 facts covered (one repetition). An earlier version of the rules merged all setup steps into one long section, which pushed q18 from rank 1 to 61; that led to the subheading per step. Upstream: [openmfp/portal-ui-lib#840](https://github.com/openmfp/portal-ui-lib/pull/840).

First check against the code (2026-12-21, `claude-opus-5-5`, $0.76): the openmfp/portal-server-lib README, 21 claims, 22 code lookups, 3 contradicted, each confirmed by hand in the code: `PortalModule` imported from `@portal/server-lib` instead of `@openmfp/portal-server-lib` (`package.json:2`), `CONTENT_CONFIGURATION_VALIDATOR_API_URL` called mandatory although the validation runs only when it is set (`src/local-nodes/local-nodes.controller.ts:49-51`), and a `/rest/config` example that dropped a feature toggle set to `false` (`src/env/env.service.ts:32-44`). Upstream: [openmfp/portal-server-lib#405](https://github.com/openmfp/portal-server-lib/pull/405).

## MCP server

`pm_copilot.mcp_server` offers the documentation tools to MCP clients. It has no language model of its own: the client (for example Claude Code) decides when to call the tools and writes the answer.

| Tool | Returns |
|---|---|
| `list_libraries` | The covered repositories (organization, name, kind, GitHub URL) |
| `search_docs(query)` | The closest documentation excerpts with repository, heading path and cosine distance |
| `get_readme(organization, name)` | The whole README of one covered repository |
| `get_document(organization, name, path)` | One whole Markdown file from the `docs/` folder of a covered repository; `path` is the `source_path` of a search result, e.g. `docs/readme-local-setup.md` |

Each tool has a title and MCP tool annotations, hints that clients can use to decide when to ask before a call: all four are read-only and idempotent (calling them again changes nothing), and only `get_readme` and `get_document` are open-world, because they fetch from GitHub; the other two read the server's own data.

It needs the database with ingested chunks and the API keys from `backend/.env`, like the backend.

- **stdio**: the client starts the server as a subprocess. From the repository root:

  ```bash
  claude mcp add platform-mesh-copilot -- uv --directory "$PWD/backend" run python -m pm_copilot.mcp_server
  ```

- **Streamable HTTP**: the running backend serves it at `http://localhost:8000/mcp` (stateless, no separate process):

  ```bash
  claude mcp add --transport http platform-mesh-copilot-http http://localhost:8000/mcp

  # check it: list the tools (the answer is a Server-Sent Event)
  curl -s http://localhost:8000/mcp \
    -H 'Content-Type: application/json' \
    -H 'Accept: application/json, text/event-stream' \
    -H 'MCP-Protocol-Version: 2025-11-25' \
    -d '{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}'
  ```

  There is no authentication, so it is for local use only: requests whose `Host` or `Origin` header is not `localhost`, `127.0.0.1` or `[::1]` are rejected (421 / 403).

## Development

### Backend

```bash
cd backend
uv run pytest                      # tests
uv run ruff check .                # lint
uv run ruff format .               # format
uv run mypy src tests migrations   # type check (strict)
```

Database tests use a separate `pm_copilot_test` database on the Compose PostgreSQL, which they create and migrate on their own; each test is rolled back. When PostgreSQL is not running they are skipped locally; in CI they are required.

Migrations use [Alembic](https://alembic.sqlalchemy.org/) and read `PM_COPILOT_DATABASE_URL`:

```bash
uv run alembic upgrade head                 # apply all migrations
uv run alembic revision --autogenerate -m "describe the change"
uv run alembic downgrade -1                 # undo the last migration
```

### Frontend

```bash
cd frontend
pnpm test                          # Vitest
pnpm lint                          # oxlint
pnpm build                         # type check (tsc -b) and production build into dist/
```

### Database

```bash
docker compose up -d --wait   # postgres://copilot:copilot@localhost:5432/pm_copilot
docker compose down           # stop; add -v to delete the data volume
```

### Langfuse

[Langfuse](https://langfuse.com) records traces: each step of a request (retrieval, every Claude call, every tool call) with its input, output, token usage, cost and latency. It runs locally from `compose.langfuse.yaml`, a reduced copy of the [official Docker Compose setup](https://langfuse.com/self-hosting/deployment/docker-compose), so no question or documentation excerpt leaves the machine:

```bash
scripts/langfuse-secrets.sh                                          # once: random secrets in .env.langfuse (gitignored)
docker compose --env-file .env.langfuse -f compose.langfuse.yaml up -d --wait
docker compose --env-file .env.langfuse -f compose.langfuse.yaml down   # stop; add -v to delete its data
```

Open http://localhost:3000, sign up (the first account is local to this instance), and create an organization, a project and an API key pair in the project settings. The backend needs the key pair to start (see [Configuration](#configuration)); the tests and the evals do not.

What is traced:

- **`/agent/ask` and `/agent/ask/stream`** (the web UI): each answer is an `answer-question` trace with the question as input and the answer text as output. All answers of a conversation are in one session, whose id is the agent's `thread_id`. Below the root, Langfuse's LangChain callback handler records the retrieval, each LangGraph step, the tool calls and every Claude call with model, tokens, cost and latency.
- **`/ask` and `/ask/stream`**: the same `answer-question` root, the `retrieve-docs` step and each tool call; the Claude calls come from the Anthropic SDK's own OpenTelemetry spans, with the messages recorded. The token counting before an answer is not traced.

Answer eval runs are not traced yet. Compared to the official file, it pins Langfuse 4.101.0, publishes only the web UI (3000) and MinIO (9090, for media uploads from the browser) on localhost, keeps Langfuse's own PostgreSQL off port 5432, turns off Langfuse's usage telemetry, leaves out the optional AI gateway, and starts the worker only after the web container has applied the database migrations. Idle, the six containers use about 2.1 GiB of memory, about 1 GiB of it ClickHouse.

### CI

GitHub Actions runs `.github/workflows/backend.yml` (ruff, mypy, pytest with a pgvector PostgreSQL service) on changes under `backend/`, and `.github/workflows/frontend.yml` (Vitest, oxlint, build) on changes under `frontend/`.

`.github/workflows/retrieval-eval.yml` runs the retrieval eval on pull requests that change search, chunking, ingestion, the library list, the database schema, the settings or the labeled questions, and on demand ("Run workflow"). It ingests every library from GitHub into an empty database and then runs the eval, so it also tests chunker and ingestion changes; the run summary shows the report. It needs the repository secret `VOYAGE_API_KEY`; GitHub's built-in token covers the GitHub API. One run embeds about 117k tokens (about $0.007 with voyage-4) and took about 75 seconds locally. Because it reads the docs as they are on GitHub, a renamed heading upstream can fail a pull request that did not cause it: update the label in `backend/evals/retrieval_questions.toml`.

`.github/workflows/answer-eval.yml` runs the answer eval when a pull request gets the `answer-eval` label, and on demand. To run it again on a later commit, remove the label and add it again. It ingests the docs like the retrieval eval and answers all 26 questions once with the default agent model. The job fails when an answer contradicts the documentation or when a question has no answer (a failed attempt, or skipped because the run passed its $1 cost cap). `facts_covered` and invented details are reported but don't fail the job: one run is too noisy for a threshold (in the baseline, 2 of 26 answers had an invented detail). The report goes to the run summary and to a pull request comment that each run updates; the results and traces are uploaded as the `answer-eval` artifact. It needs the repository secrets `ANTHROPIC_API_KEY` and `VOYAGE_API_KEY`. The stored Haiku runs cost $0.23 to $0.35 each, more than 90% of it for the judge.

## License

[Apache-2.0](LICENSE)
