# FINKI Hub / Chat Bot

RAG chat bot and web front-end for the [`FINKI Hub`](https://discord.gg/finki-studenti-810997107376914444) Discord server, powered by [FastAPI](https://github.com/fastapi/fastapi), [LangChain](https://github.com/langchain-ai/langchain), and [Next.js](https://github.com/vercel/next.js). It uses [PostgreSQL](https://github.com/postgres/postgres) with [pgvector](https://github.com/pgvector/pgvector) for storage and vector search, supports hosted and Ollama LLM providers, and uses the GPU service for embeddings and reranking.

It answers questions using a retrieval pipeline over an FAQ dataset (the `question` table) and over chunked source-of-truth documents (the `document` / `chunk` tables — laws, rulebooks, procedures), retrieved together in a single reranked pass. It also manages links, chat feedback, diplomas, professor publications/groups, and thesis committee recommendations.

## Services

This project comes as a monorepo of microservices:

- API ([`/api`](/api)) for managing questions, documents, links, diplomas, recommendations, feedback, and chat (default port: 8880)
- GPU API ([`/gpu-api`](/gpu-api)) for locally executing GPU-accelerated embeddings and reranking (default port: 8888)
- Web ([`/web`](/web)) for the chat front-end — Next.js with a thin BFF (default port: 3000)
- Database (PostgreSQL + pgvector) for keeping questions, links, documents/chunks, diplomas, professor data, feedback, and embeddings

The Docker images are available as [`ghcr.io/finki-hub/chat-bot-api`](https://github.com/finki-hub/chat-bot/pkgs/container/chat-bot-api), [`ghcr.io/finki-hub/chat-bot-gpu-api`](https://github.com/finki-hub/chat-bot/pkgs/container/chat-bot-gpu-api) and [`ghcr.io/finki-hub/chat-bot-web`](https://github.com/finki-hub/chat-bot/pkgs/container/chat-bot-web).

## Quick Setup (Production)

It's highly recommended to do this in Docker.

To run the chat bot:

1. Download [`compose.prod.yaml`](./compose.prod.yaml)
2. Download [`.env.sample`](.env.sample) and [`production-release-pins.sample`](production-release-pins.sample), then copy the general settings and append the release settings to `.env`:
   ```bash
   cp .env.sample .env
   cat production-release-pins.sample >> .env
   ```
   Replace all placeholders in `.env` with the approved values before running Compose. At minimum, set a non-default `API_KEY` and replace `PGADMIN_EMAIL` / `PGADMIN_PASSWORD` before exposing the service. The sponsored model remains disabled unless its separate rollout settings are deliberately configured; never use `API_KEY` as its provider credential. If you configure MCP servers, set non-default per-server `api_key` values in `MCP_SERVERS`.
3. Run `docker compose -f compose.prod.yaml up -d`

The API runs on port `8880`, the GPU API on `8888`, and the web front-end on `3000`. This also brings up a `pgAdmin` instance on port `5555` by default.

## Quick Setup (Development)

Requires Python 3.14 (`>=3.14,<3.15`) and [`uv`](https://github.com/astral-sh/uv) for local API/GPU API tooling. The web app requires Node 26 (`^26`).

1. Clone the repository: `git clone https://github.com/finki-hub/chat-bot.git`
2. Install dependencies: in each directory (`api` and `gpu-api`), run `uv sync`
3. Prepare env. variables by copying `.env.sample` to `.env`. The sample database values work for local Docker, but set `API_KEY` to use authenticated write/feedback endpoints. OpenAI, Google, Anthropic, Ollama, and OpenRouter models can use per-user credentials saved from the web settings dialog; Discord requests use only the sponsored pool and never read BYOK credentials. The sponsored model is a separate, disabled-by-default server feature.
4. Run it: `docker compose up -d`. Unlike production, the dev compose builds the `api`, `gpu-api` and `web` images locally from source (it does not pull from ghcr), so the first run builds the containers. The per-directory `uv sync` from step 2 is for local/IDE tooling only — the containers build their own environment.

This also brings up the API Swagger UI (OpenAPI docs) at `localhost:8880/docs`, the GPU API docs at `localhost:8888/docs`, and pgAdmin at `localhost:5550`.

The web front-end ([`/web`](/web)) runs as the `web` service (Next.js + BFF) on port `3000`; `docker compose up -d` builds and starts it with the rest of the stack. In the container it reaches the API at `http://api:8880` and reuses `API_KEY` as its `CHAT_API_KEY`.

To run the web app standalone for local development:

```bash
cd web
npm install
npm run dev   # serves http://localhost:3000
```

Standalone, it needs `web/.env.local` with `API_BASE_URL` (the chat API base, e.g. `http://localhost:8880`), `CHAT_API_KEY` (the master `x-api-key`, used server-side by the BFF), `RESUMABLE_STREAM_REDIS_URL`, `AUTH_URL`, `AUTH_SECRET`, and at least one Auth.js OAuth provider: Google (`AUTH_GOOGLE_ID`, `AUTH_GOOGLE_SECRET`) or Microsoft Entra ID (`AUTH_MICROSOFT_ENTRA_ID_ID`, `AUTH_MICROSOFT_ENTRA_ID_SECRET`, `AUTH_MICROSOFT_ENTRA_ID_ISSUER`).

## Configuration

The root [`.env.sample`](.env.sample) contains the main variables used by the Docker stacks:

The production-only non-secret Compose settings are kept separately in
[`production-release-pins.sample`](production-release-pins.sample). Append or
copy its four assignments into `.env` after copying [`.env.sample`](.env.sample),
then replace all placeholders before using `compose.prod.yaml`:
`RAG_SYNC_EXPECTED_BUNDLE_SHA256`, `RAG_SYNC_EXPECTED_SOURCE_COMMIT`,
`RAG_SYNC_DEPLOYMENT_IDENTITY`, and `RAG_SYNC_RELEASES_DIR`.

- `API_KEY` - required for authenticated API writes, embedding fill jobs, diploma sync, and feedback submission; change the sample value before deployment. This is the chat API/BFF authentication secret, not a sponsored provider key.
- `AUTH_URL`, `AUTH_SECRET`, `AUTH_GOOGLE_ID`, `AUTH_GOOGLE_SECRET`, `AUTH_MICROSOFT_ENTRA_ID_ID`, `AUTH_MICROSOFT_ENTRA_ID_SECRET`, `AUTH_MICROSOFT_ENTRA_ID_ISSUER` - used by the web BFF for Auth.js login; configure Google, Microsoft Entra ID, or both. For Microsoft, use `https://login.microsoftonline.com/common/v2.0` to allow personal, work, and school accounts, or `https://login.microsoftonline.com/<tenant-id>/v2.0` to restrict logins to one tenant.
- `MCP_SERVERS` - optional JSON array of named MCP tool servers. Each entry supports `name`, `url`, `transport` (`streamable_http` or `sse`), optional per-server `api_key`, and optional `allowed_tools` / `blocked_tools` lists for tool exposure control. Existing `MCP_HTTP_URLS`, `MCP_SSE_URLS`, and `MCP_API_KEY` values are still forwarded by the compose files for compatibility, but new deployments should use `MCP_SERVERS`
- `CREDENTIAL_ENCRYPTION_KEY` - required secret used to encrypt per-user BYOK provider keys at rest; rotate only with a re-encryption plan for stored credentials

- `BYOK_ALLOWED_BASE_URLS` - optional comma-separated allowlist of HTTPS provider endpoints users may select with their own credentials
- `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` - database credentials. `POSTGRES_PORT` controls the host port mapped to the database container's `5432`; the API and worker connect to `db:5432` internally.
- `PGADMIN_EMAIL`, `PGADMIN_PASSWORD` - required by the production Compose pgAdmin service.
- `DATABASE_POOL_MIN_SIZE`, `DATABASE_POOL_MAX_SIZE` - asyncpg pool sizing per API worker
- `GPU_API_URL` - API-to-GPU-API base URL; Docker defaults to `http://gpu-api:8888`
- OpenAI, Google, Anthropic, Ollama, and OpenRouter models are BYOK-only for web requests and do not use deployment credentials, except for the explicitly isolated sponsored model path below. Discord requests ignore saved BYOK credentials and use only the sponsored pool. Ollama defaults to `https://ollama.com`; custom Ollama endpoints must be HTTPS and allowed by `BYOK_ALLOWED_BASE_URLS`.
- `RESUMABLE_STREAM_REDIS_URL` - server-only Redis/Valkey URL used by the web BFF for resumable chat streams
- `RERANKER_MIN_SCORE`, `SOURCE_RERANKER_MIN_SCORE`, `DIPLOMA_RERANKER_MIN_SCORE`, `CHAT_HISTORY_MAX_TURNS` - retrieval and chat tuning
- `DIRECTUS_STAFF_URL` - staff directory endpoint used by `GET /professors/` and the committee planner.
- `DIRECTUS_THESIS_STAFF_URL` - thesis-to-staff links used to resolve names written on theses and papers to current staff names.
- `AGENT_STREAM_TOOL_OUTPUT` - default `false`; adds each tool's output to its `tool_result` chat event, for benchmark containers only

## Trusted RAG corpus synchronization

Corpus synchronization is a trusted, in-container one-off command. It is not
part of API startup and never invokes `/documents/fill`. A dry run is the
default and reports additions, updates, unchanged names, legacy deletions, and
preserved unrecognized documents without requiring a deletion cap:

```bash
docker compose -f compose.prod.yaml exec api python -m app.sync_rag_corpus \
  --bundle /releases/corpus.json --dry-run
```

The managed corpus is exactly the `legal/` and `website/` name namespaces in the
bundle. Existing rows in those namespaces are replaced or deleted to match the
bundle; a bare legacy legal row is deleted only when its content and provenance
prove that it is the corresponding managed document. All other document names
are preserved as unrelated data and are reported by the command.

The one-time full replacement mode is intentionally separate from ordinary sync.
It deletes every `document` row and relies on the database foreign-key cascade to
delete every `chunk` row, including unrelated data, before importing the bundle.
It has no automatic rollback: if import, embedding, or verification fails, the
expected recovery is to restore a database backup or rerun the same approved
bundle after fixing the failure. Take a recovery backup before using this mode.

Apply requires the exact approved source commit and raw bundle SHA-256 pins, a configured
`RAG_SYNC_DEPLOYMENT_IDENTITY` matching the explicit expected identity, and an
explicit deletion cap. The identity is injected by immutable production
service configuration; `RAG_SYNC_EXPECTED_SOURCE_COMMIT` and
`RAG_SYNC_EXPECTED_BUNDLE_SHA256` are required compose settings and must match the
two explicit command-line pins. Do not pass or override the configured values with
`docker compose exec`.
Do not place database credentials in command arguments or logs:

```bash
docker compose -f compose.prod.yaml exec api python -m app.sync_rag_corpus \
  --bundle /releases/corpus.json --apply \
  --expected-source-commit <40-hex-commit> \
  --expected-bundle-sha256 <64-hex-sha256> \
  --expected-deployment-identity <configured-identity> \
  --max-deletions <approved-cap>
```

For the explicitly approved one-time full replacement, use `--replace-all` with
`--apply` and omit `--max-deletions`:

```bash
docker compose -f compose.prod.yaml exec api python -m app.sync_rag_corpus \
  --bundle /releases/corpus.json --apply --replace-all \
  --expected-source-commit <40-hex-commit> \
  --expected-bundle-sha256 <64-hex-sha256> \
  --expected-deployment-identity <configured-identity>
```

The production compose configuration requires
`RAG_SYNC_EXPECTED_SOURCE_COMMIT` and `RAG_SYNC_EXPECTED_BUNDLE_SHA256`; recreate
the API service after changing either release pin so the one-off command receives
the new values:

```bash
docker compose -f compose.prod.yaml up -d --force-recreate api
```

## Committee data sync

`deploy/finki-hub-committee-sync.timer` runs the `committee-sync` job from
`compose.prod.yaml` daily. It validates the upstream defended theses, writes new
or changed rows in one transaction, and refreshes the defense groups. The embedding
worker fills new embeddings, and a failed run posts through the host's
`directus-alert@` unit.

The job refuses an empty or malformed list, or one more than 5% shorter than the
stored defenses. To run it by hand, or to accept an intentional shrink:

```bash
systemctl start finki-hub-committee-sync
docker compose --profile jobs run --rm --no-deps committee-sync \
  python -m app.sync_committee_data --accept-fewer
```

## Professor paper refresh

`python -m app.sync_professor_papers` reads the reviewed author profiles from the
Directus `staff_openalex_profiles` collection and the profiles' works from OpenAlex.
`deploy/finki-hub-paper-refresh.timer` runs it monthly as the `paper-refresh` job from
`compose.prod.yaml`; a failed run posts through `directus-alert@`. A staff member is credited only through an authorship
with a FINKI affiliation, and a profile with a written name counts only papers written
that way. The refresh adds papers and credits and never removes them.

A run needs no key: it takes a few percent of OpenAlex's free daily budget. Set
`OPENALEX_API_KEY` to use a key's own budget instead.

The monthly run writes on its own (`--apply-up-to 150`), but refuses a plan that would
change more papers than that, which usually means a wrong profile. Review such a plan by
hand. Any other run is a dry run unless it is given the fingerprint of a reviewed one.
`--report` writes the full plan as JSON. Apply refuses a plan that has changed:

```bash
python -m app.sync_professor_papers --report /tmp/paper-plan.json
python -m app.sync_professor_papers --apply <plan-fingerprint>
```

The API owns the executable chat catalog. Supported providers are OpenAI, Anthropic,
Google, OpenRouter, and Ollama. The hosted picker and `GET /chat/models` are the
authoritative sources for currently available models.

When the model catalog changes, deploy the API and web app together and reload clients
to apply any saved preference updates. Before deployment, check that an existing
`SPONSORED_MODEL_ID` in `.env` is available in the current catalog and uses its matching
provider; the default is documented in the sponsored model configuration below. Saved
model preferences may be updated once by the web app. Historical chats and their model
metadata remain readable and unchanged; no database rewrite is needed.

Authenticated chat requests support the configured embedding providers. Corpus fill jobs
remain limited to local BGE-M3 because they do not have a user credential boundary.
Legacy embedding columns and historical model values remain readable for existing data.

The compose files also support optional variables that are not listed in `.env.sample` because they have built-in defaults: `POSTHOG_KEY`, `POSTHOG_HOST`, `POSTHOG_FEEDBACK_SURVEY_ID`, `POSTHOG_FEEDBACK_QUESTION_ID`, `RERANKER_MODEL`, and `WEB_API_BASE_URL`. Set both `POSTHOG_FEEDBACK_*` variables to the IDs of a PostHog thumbs survey and its question to show answer feedback on its LLM trace.

The standalone web app reads `API_BASE_URL`, `CHAT_API_KEY`, `RESUMABLE_STREAM_REDIS_URL`, `AUTH_URL`, `AUTH_SECRET`, and any configured OAuth provider credentials from `web/.env.local`. Optional web-facing variables include `SITE_URL`, `NEXT_PUBLIC_POSTHOG_KEY`, and `NEXT_PUBLIC_POSTHOG_HOST`.

### Web search

The web app's composer has a "Веб" chip, off by default. When a user turns it on and
`EXA_API_KEY` is set, the agent gets a `search_web` tool that searches FINKI and UKIM
web pages through [Exa](https://exa.ai/). The agent uses it only when the knowledge
base and announcements don't answer a question, at most twice per answer, and the
pages appear as numbered sources. Discord has no chip, so it never searches the web.
Leave the key blank to turn the feature off. Only the API service needs the key.
Every search counts against a daily budget, `WEB_SEARCH_DAILY_LIMIT` (200 per UTC day by
default, set in `.env`); once it is used up, the agent answers without the web until the
next day.

The pages web answers return are counted in `web_search_page` (how many answers found and
cited each one, with nothing about the question), so the pages to add to the documents
corpus are the most cited ones:

```sql
SELECT url, title, cited_count, found_count, last_seen
FROM web_search_page ORDER BY cited_count DESC, found_count DESC LIMIT 20;
```

The allowed sites are `WEB_SEARCH_DOMAINS` in `api/app/utils/settings.py`: an `*.`
entry allows every subdomain, and a plain entry only that site and its `www.` form.
They cover all of FINKI and only the main UKIM site, since other faculties' rules would
mislead FINKI students. `WEB_SEARCH_EXCLUDED_DOMAINS` removes a site and its
subdomains; by default, the outdated copies `oldsite.finki.ukim.mk`,
`old.finki.ukim.mk` and `skopje2web.finki.ukim.mk`. The compose files don't
pass the two site lists through, so changing them means changing the defaults.

### Sponsored model rollout

The sponsored model is an API-only, server-side fallback for users who do not
have a personal BYOK credential. For web requests, a user's BYOK credential
always wins and does not consume sponsored quota. Discord requests ignore saved
BYOK credentials entirely and use only the sponsored pool. The feature is
disabled by default; when disabled, no sponsored provider request or quota
admission is attempted and web BYOK behavior is unchanged.

| Setting | Default | Meaning and security requirement |
| --- | --- | --- |
| `SPONSORED_MODEL_ENABLED` | `false` | Kill switch. Keep `false` until the release gate below passes. |
| `SPONSORED_MODEL_ID` | `gpt-6-luna` | Current public catalog model ID for the sponsored profile; retired IDs are rejected. |
| `SPONSORED_MODEL_PROVIDER` | `openai` | Provider name for the sponsored profile. |
| `SPONSORED_MODEL_API_KEY` | empty | Dedicated provider secret for sponsored inference. It must not be copied from or substituted with `API_KEY`, a user BYOK key, or a Discord secret. |
| `SPONSORED_MODEL_BASE_URL` | empty | Optional dedicated HTTPS OpenAI-compatible endpoint for sponsored inference only. It is canonicalized and validated separately from `BYOK_ALLOWED_BASE_URLS`; it must not be used as a user endpoint allowlist. |
| `SPONSORED_MODEL_UPSTREAM_MODEL` | empty | Upstream model name sent to the provider; it may differ from the public catalog ID. |
| `SPONSORED_DAILY_USER_LIMIT` | `5` | Sponsored requests per user per UTC calendar day. Values from 1 through 50 are accepted; BYOK requests are not counted. |
| `SPONSORED_DAILY_GLOBAL_LIMIT` | empty | Required positive global sponsored-request cap when enabled. Leaving it empty is fail-closed and is valid only while the feature is disabled. Requests from the loopback address (test scripts inside the container) are refused once a third of it is used. |
| `SPONSORED_MAX_OUTPUT_TOKENS` | `1024` | Deployment-level cap applied to sponsored output-token requests, hard-limited to 8192. |
| `SPONSORED_REQUEST_LEASE_SECONDS` | `600` | Active-request lease duration. A second concurrent sponsored request for the same user is rejected until the lease expires or is released. |

The user and global counters use UTC dates and reset at the next UTC midnight.
The sponsored model client is streaming-enabled and requests usage metadata;
provider keys, URLs, prompts, and raw provider errors must never be logged or
forwarded to clients. Only the API service receives the `SPONSORED_*` variables;
the web container and Discord bot do not need them.

#### Live enablement preflight (release gate)

Run this on the deployment host with real values loaded in `.env`. It validates
the separate key, HTTPS Base URL, upstream model, positive global cap, compose
rendering, and one uncached streaming request. It is intentionally fail-closed:

```bash
set -eu
set -a
. ./.env
set +a
test "${SPONSORED_MODEL_ENABLED:-false}" = "true"
test -n "${SPONSORED_MODEL_ID:-}"
test -n "${SPONSORED_MODEL_PROVIDER:-}"
test -n "${SPONSORED_MODEL_API_KEY:-}"
test -n "${SPONSORED_MODEL_BASE_URL:-}"
test -n "${SPONSORED_MODEL_UPSTREAM_MODEL:-}"
test "${SPONSORED_DAILY_GLOBAL_LIMIT:-0}" -gt 0
case "${SPONSORED_MODEL_BASE_URL}" in https://*) ;; *) exit 1 ;; esac
docker compose --env-file .env -f compose.prod.yaml config --quiet
curl --fail-with-body --no-buffer --silent --show-error \
  -H "x-api-key: ${API_KEY}" \
  -H 'content-type: application/json' \
  --data '{"user_id":"00000000-0000-4000-8000-000000000016","interface":"web","inference_model":"gpt-6-luna","query_transform_mode":"raw","messages":[{"role":"user","content":"deployment preflight"}],"max_tokens":1024}' \
  "${CHATBOT_URL:-http://127.0.0.1:8880}/chat/" | tee /tmp/sponsored-model-preflight.sse
/bin/sh scripts/verify-sponsored-model-preflight.sh /tmp/sponsored-model-preflight.sse
```

Do not run that command with placeholder credentials and do not report live
enablement as successful without the real provider response. If real provider
credentials are unavailable, keep `SPONSORED_MODEL_ENABLED=false`; the command
above remains a release gate, not a claimed live test.

## Local Checks

API:

```bash
cd api
uv sync
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy .
```

GPU API:

```bash
cd gpu-api
uv sync
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy .
```

Web:

```bash
cd web
npm install
npm run check
npm run lint
npm run test
npm run e2e:install
npm run e2e
```

The API container entrypoint is [`api/start.sh`](api/start.sh), which runs migrations and then starts `gunicorn -c gunicorn.conf.py app.main:app`. The GPU API container starts the same FastAPI/Gunicorn entrypoint directly from [`gpu-api/gunicorn.conf.py`](gpu-api/gunicorn.conf.py). The web container runs the Next.js standalone server built by [`web/Dockerfile`](web/Dockerfile).

Database migrations live in [`api/resources/migrations`](api/resources/migrations) as ordered `.sql` files. Add new schema changes as the next numbered migration instead of editing an already-applied migration.

## Endpoints

This is an incomplete list. You may view all available endpoints on the OpenAPI documentation (`/docs`).

API service (`/api` directory, default port `8880`):

- `/questions/list`, `/questions/names`, `/questions/name/{name}`, `/questions/closest`, `/questions/nth/{n}`, `/questions/unfilled` - read and search stored FAQ questions
- `/questions/` (POST), `/questions/{name}` (PUT/DELETE), `/questions/fill` - manage questions and fill question embeddings (write/fill endpoints require `x-api-key`)
- `/documents/list`, `/documents/name/{name}` - list or fetch source-of-truth documents with chunk counts
- `/documents/` (POST), `/documents/{name}` (DELETE), `/documents/fill` - ingest/replace/delete Markdown documents and fill chunk embeddings (requires `x-api-key`)
- `/links/list`, `/links/names`, `/links/name/{name}`, `/links/nth/{n}` - read stored links
- `/links/` (POST), `/links/{name}` (PUT/DELETE) - manage links (requires `x-api-key`)
- `/diplomas/sync`, `/diplomas/fill-embeddings` - sync defended thesis records from the upstream Diplomas API and fill their embeddings (requires `x-api-key`)
- `/recommendations/` - recommend thesis committee alternatives from historical defenses and professor-paper expertise (requires `x-api-key`)
- `/groups/` - list precomputed professor groups by source, year, or professor
- `/chat/` - stream chat responses; `/chat/models` lists available chat models; `/chat/feedback` records web/Discord feedback (feedback requires `x-api-key`)
- `/health/` - liveness check; `/health/health` - detailed database health check

GPU API service (`/gpu-api` directory, default port `8888`):

- `/embeddings/embed` - generate embedding vectors for input text(s)
- `/rerank/` - re-rank documents by relevance to a query
- `/health/` - liveness check; `/health/health` - detailed GPU API health check
- `/metrics` - temperature, memory and load of the GPU and its server, for Prometheus

Web BFF (`/web`, default port `3000`):

- `/api/chat` - browser-facing chat stream proxy
- `/api/models` - browser-facing model list proxy
- `/api/health` - browser-facing API health probe
- `/api/feedback` - browser-facing feedback proxy

## License

This project is licensed under the terms of the MIT license.
