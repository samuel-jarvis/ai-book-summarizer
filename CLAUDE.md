# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

FastAPI service ("Lumen AI" backend) that lets users chat with uploaded PDF books.
`POST /project` stores a `Document` linked to a `Project` and enqueues a document summary and an
embedding/indexing job; a conversation pipeline then answers questions over the indexed chunks.
(The older standalone `/summary` pipeline was removed; its `summaries` table is dropped by
migration `d7e3b91a5c20`.)

The worker (`uv run taskiq worker app.taskiq_broker:broker app.tasks`) is required for
projects to make progress.

## Commands

This project uses **uv** (see `uv.lock`, `.python-version` = 3.13). Requires Python >= 3.13.

```powershell
uv sync                                   # install/lock dependencies (incl. the dev group: pytest)
uv run fastapi dev app/main.py            # dev server with reload on :8000
uv run taskiq worker app.taskiq_broker:broker app.tasks
uv run pytest                             # whole suite
uv run pytest tests/test_history_service.py -k budget   # one file / matching tests
uv run ruff check app tests               # ruff is a dependency but has no config; the tree is not clean yet
```

Docs at `/docs`, root index at `/`, health at `/api/v1/health`.

Alembic **owns the schema**; nothing is created at startup. Run migrations from this directory
(`prepend_sys_path = .` in `alembic.ini` is what makes `import app.models` resolve):

```powershell
uv run alembic upgrade head                        # apply migrations
uv run alembic revision --autogenerate -m "msg"    # generate after model changes
uv run alembic check                               # fail if models drifted from migrations
uv run alembic current                             # show applied revision
```

`alembic/env.py` reads the URL from `settings.DATABASE_URL` and swaps `+asyncpg` for `+psycopg`,
since the sync `engine_from_config` path can't drive asyncpg. `sqlalchemy.url` stays commented out
in `alembic.ini` so credentials live only in `.env`. New ORM models must be imported in
`app/models/__init__.py` or autogenerate won't see them. Always read the generated revision before
applying it. The database needs the **pgvector** extension (a migration enables it).

Docker Compose (`compose.yaml`) runs API, worker, Postgres 17 + pgvector, Redis, and a one-shot
`migrate` service: `docker compose up --build -d`. Add `-f compose.yaml -f compose.dev.yaml` for
bind-mounted source with auto-reload (and to run `alembic revision` inside the container so the
file lands in the checkout). Compose overrides `DATABASE_URL`/`REDIS_URL` with the `db`/`redis`
service hosts; the localhost URLs in `.env` are for running Python directly. The README covers
the rest.

## Tests

`tests/test_<feature>.py`, written as `unittest.TestCase` / `IsolatedAsyncioTestCase` classes and
run through pytest (no asyncio plugin; `pythonpath = ["."]` in `pyproject.toml` makes `app`
importable). Unit tests inject fakes — e.g. `LLMService(chat_model=...)`, `AsyncMock` embedders —
so nothing calls a provider.

The PostgreSQL tests (`test_conversation_service.py`, `test_retrieval_service.py`,
`test_conversation_migration.py`) **skip unless `CHAT_TEST_DATABASE_URL` is set** to an asyncpg
URL for a database with pgvector. They create and drop disposable schemas, so they don't touch
existing tables; the migration test runs the real Alembic revision upgrade/downgrade.

## Configuration

`app/core/config.py` (pydantic-settings, loads `.env`, `case_sensitive=True`, `extra="ignore"`).
Required with no default: `PROJECT_NAME`, `DEEPSEEK_API_KEY`, `DATABASE_URL`, `REDIS_URL`,
`SECRET_KEY`, `OPENAI_API_KEY` (embeddings; may be empty if you never index). Auth defaults:
`ALGORITHM` (HS256), `ACCESS_TOKEN_EXPIRE_MINUTES` (15), `REFRESH_TOKEN_EXPIRE_DAYS` (30).
`ENVIRONMENT` drives the refresh cookie's `Secure` flag (`cookie_secure` is false only in
`development`). `BACKEND_CORS_ORIGINS` is parsed as JSON.

`SECRET_KEY` signs the JWTs and **must be at least 32 bytes** for HS256 — PyJWT warns below
that. Generate one with `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
Rotating it invalidates every issued access token (sessions survive; clients recover on their
next `/auth/refresh`).

`DATABASE_URL` **must use the asyncpg driver**; a validator rewrites `postgres://` and
`postgresql://` to `postgresql+asyncpg://`. On Windows the psycopg async driver cannot run on
`ProactorEventLoop`, and the taskiq worker creates its loop before importing app modules — asyncpg
works on either loop. `main.py` and `taskiq_broker.py` still set `WindowsSelectorEventLoopPolicy`
on win32. psycopg is installed only as Alembic's sync driver.

## Architecture

Request flow is layered: **routes → services → models/schema**.

- `app/main.py` — app, CORS + GZip middleware, and the `AppError` handler that renders
  `{message, data: None, success: False}`. The `lifespan` starts the taskiq broker as a producer
  (skipped in the worker process) and **tolerates Redis being down**: the API boots, and uploads
  return 503 until Redis is reachable. It does not create tables.
- `app/api/router.py` — aggregates v1 routers: `health`, `auth`, `project`, `conversations`.
  `app/api/v1/documents.py` is an **empty placeholder** and not routed.
- `app/api/deps.py` — `DbSession = Annotated[AsyncSession, Depends(get_db)]`,
  `CurrentAuth` (user + session), `CurrentUser`. Every `/project` and conversation route requires
  `CurrentUser`.
- `app/api/v1/health.py` — runs `SELECT 1` and pings Redis; returns `healthy`, `degraded`
  (DB up, queue down) or `unhealthy`, with **503 only when the DB is unreachable**. It does not
  check whether a worker is running.
- `app/core/exception.py` — `AppError` subclasses (`NotFoundError`, `ValidationError`,
  `ConflictError`, `RateLimitError`, …). Services raise these; routes don't translate them.

Data & persistence:
- `app/core/database.py` — SQLAlchemy 2.0 **async** engine + `AsyncSessionLocal`. Declarative
  `Base` (with `NAMING_CONVENTION` so Alembic emits stable constraint names), the `utcnow()`
  column-default helper, and `TimestampMixin` (`created_at`/`updated_at`, both `timestamptz`).
  `init_db()` exists for ad-hoc use only and is never called at startup.
- `app/models/{user,auth_session,refresh_token}.py` — auth schema. `User` (email unique,
  `hashed_password`, `status: UserStatus`) ← `AuthSession` (device/IP, `expires_at`, `revoked`)
  ← `RefreshToken` (`token_hash` = SHA-256 hex, unique). All FKs are `ON DELETE CASCADE` with
  matching ORM `cascade="all, delete-orphan"`. Cross-model imports are `TYPE_CHECKING`-only;
  relationships resolve through SQLAlchemy's registry.
- RAG models: `Project` ↔ `Document` through `ProjectDocument` (`project_documents`);
  `DocumentSummary`; `EmbeddingGeneration` → `DocumentEmbedding` (pgvector
  `Vector(EMBEDDING_DIMENSION)`); `Conversation` → `ConversationMessage` / `ConversationRun`.
  Status enums are stored as strings (`native_enum=False`). `ConversationRun.snapshot` and
  `.metrics` are Pydantic models (`RunSnapshot`, `RunMetrics`) persisted as JSON.
- `app/schema/` — Pydantic layer. All endpoints return the generic envelope
  `ApiResponse[T]` from `response.py` (`{message, data, success}`), aliased per resource
  (`SummarizeApiResponse`, `CreateProjectResponse`, …).
- **Everything user-facing is owner-scoped.** `SummaryService`, `ProjectService`,
  `ConversationService`, `HistoryService`, `RetrievalService` and `VectorStoreService` all take a
  `user_id` and filter on it; another user's id yields **404, not 403**, so ids aren't confirmed
  to non-owners.

Authentication (`/api/v1/auth/{register,login,refresh,logout,me,sessions}`):
- **Access token** — short-lived JWT (`ACCESS_TOKEN_EXPIRE_MINUTES`, default 15) carrying
  `sub` (user id) and `sid` (session id). Sent as `Authorization: Bearer <token>`.
- **Refresh token** — opaque `secrets.token_urlsafe(48)`; only its SHA-256 digest is stored
  in `refresh_tokens.token_hash`. **Single-use**: `/auth/refresh` revokes the presented token
  and issues a new pair, so a replayed token always 401s.
- **Two delivery modes.** Browsers get the refresh token as an httpOnly cookie (`app/core/
  cookies.py`, `SameSite=Lax`, scoped to `/api/v1/auth`) and it is **omitted from the response
  body**. Native clients send `X-Auth-Mode: bearer` and get it in the body instead, with no
  cookie set. Both `/auth/refresh` and `/auth/logout` read the cookie first, then the body.
  `SameSite=Lax` keeps the cookie off cross-site POSTs, which is what covers CSRF on those two
  POST-only routes — there is no separate CSRF token.
- **Sessions** — `GET /auth/sessions` lists live sessions (the caller's own is flagged
  `current: true`); `DELETE /auth/sessions/{id}` revokes one. Ownership is enforced, and
  someone else's session id returns 404.
- **Cleanup is opportunistic**: `AuthService.prune_expired` runs on login and deletes that
  user's expired/revoked sessions and tokens. No scheduler process — dormant accounts just
  keep harmless dead rows until they return.
- A **new login always creates a new session**, deliberately. `user_agent`/`ip_address` are
  spoofable and non-unique, so matching on them to reuse a session would let anyone with the
  password merge into the victim's session and corrupt both revocation and the audit trail.
  Same-device continuity is `/auth/refresh`'s job — it keeps the session and rotates the token.
- `get_current_user` re-reads the `AuthSession` on **every** request. That's a deliberate
  extra query — it's what makes `/auth/logout` kill an unexpired access token immediately.
- `app/utils/auth.py` — hashing (`pwdlib` Argon2id) and token encode/decode. `verify_password`
  runs against a dummy hash when the user or hash is missing, so login timing can't be used to
  enumerate accounts. `AuthService.authenticate` returns the same message for unknown email and
  wrong password for the same reason.
- `app/services/auth_service.py` — registration (relies on the unique index, not a prior
  SELECT, to settle signup races), session lifecycle, rotation, revocation.

LLM provider notes:
- **Every call is tagged with `user_id`.** DeepSeek uses it for content-safety, KVCache and
  scheduling isolation between end users sharing one API key. It is a DeepSeek extension, *not*
  an OpenAI parameter, so `LLMService.generate_response` sends it through
  `extra_body={"user_id": ...}`; passing it as `user=` would silently tag nothing.
- **Provider errors never leave the worker log.** Provider error text describes *our* account
  (402 insufficient balance, 401 bad key, quota), so none of it is persisted or returned; a failed
  job reaches the client only as a safe `*_error_code` (`JobErrorCode`). If a user-facing reason
  is ever wanted, it needs a separate hand-written message, never provider text.
- **Retries are the SDK's, not hand-rolled**: `DEEPSEEK_MAX_RETRIES` (3) with explicit timeouts
  (`DEEPSEEK_TIMEOUT_SECONDS`, `DEEPSEEK_REDUCE_TIMEOUT_SECONDS`), since the 600s default would
  pin a semaphore slot for ten minutes.

Projects, indexing and RAG:
- `POST /api/v1/project` (multipart `title` + `file`) → `ProjectService.create_project`:
  `DocumentService.create_document` SHA-256-hashes and size-checks the upload in chunks, then
  hands it to the storage backend (flush only — **the caller owns the transaction**); the
  project and `ProjectDocument` link are then added and committed once, and the stored file is
  deleted on failure (`DocumentService.delete_file`, best effort). The route then
  enqueues `summarize_document_task` and `embed_document_task`. `GET /project` lists the
  caller's projects; `GET /project/{id}` adds the first document's latest summary.
- **File storage** (`app/services/storage/`). `StorageBackend` has `put`, `local_path` (an async
  context manager yielding a readable `Path`) and `delete`; `LocalStorage` (`temp_uploads/`) and
  `R2Storage` (boto3 against R2's S3 API, calls run in threads) implement it. New uploads go to
  `STORAGE_PROVIDER` (`local` default, `r2` needs the four `R2_*` settings and fails at startup
  without them); **every read goes by the row's own `storage_provider`/`storage_key`** via
  `get_storage`, so old local documents keep working after a switch. `R2Storage.local_path`
  downloads to a temp dir and removes it on exit, `LocalStorage.local_path` lends the stored
  file in place (never deleted). Keep boto3's `request_checksum_calculation="when_required"` in
  `build_client` or R2 rejects uploads.
- `app/workers/` — `DocumentSummaryWorker` and `DocumentEmbeddingWorker`. Both read the PDF
  through `DocumentService.load_pages` (a storage `local_path` copy, then the LangChain/pypdf
  loaders in `app/services/indexing/loaders.py`); a missing object is `JobFailure(FILE_MISSING)`,
  any other storage error is retryable. With `local` storage API and worker must share the
  upload volume.
  Each locks the `Document` row `FOR UPDATE` and claims the job only when it is `PENDING`, or
  `STARTED` **with an expired lease** (a dead worker's); a live lease or `COMPLETED` means a
  harmless redelivery. Both fence on a job id (`summary_job_id` / `embedding_job_id`) at claim
  and at the final commit, commit the `STARTED` flip before provider work, and on error mark
  `FAILED` with a safe `*_error_code` (`JobErrorCode`), then re-raise.
- **Job leases and the sweeper** (`app/services/jobs/`). Every background job (document summary,
  embedding, chat run) writes `lease_expires_at = now + JOB_LEASE_SECONDS` when
  claimed and renews it every `JOB_HEARTBEAT_SECONDS` from a side session (`job_lease` in
  `lease.py`); a renewal that matches no row means the job changed hands and raises `LeaseLost`,
  which workers treat as "stop quietly". `JobSweeper` (`sweeper.py`) runs inside every worker
  from a `WORKER_STARTUP` event behind a Redis lock: expired document jobs go back to
  `PENDING` with a new job id and are re-queued up to `JOB_MAX_ATTEMPTS`, then fail as
  `worker_lost`; expired chat runs fail as `worker_lost` at once (never re-run automatically);
  rows `PENDING` longer than `JOB_STALE_PENDING_SECONDS` are re-queued (or, for chat, failed as
  `queue_unavailable`). Taskiq's shutdown cancellation is **not** a user cancel: document jobs
  hand themselves back to `PENDING` and chat runs fail as `worker_lost`; `hand_back_active_jobs`
  runs on `WORKER_SHUTDOWN` so that happens even when the wait timeout runs out. Users retry
  through `POST /project/{id}/retry` and the existing run retry.
- `app/tasks.py` is the worker's import target; it re-exports the `app/workers` tasks and
  registers the sweeper's startup/shutdown hooks. **A new task module must be imported there**
  or the worker never registers it.
- `app/services/indexing/` — `splitters.py` (token-based via `tiktoken`/`CHUNK_ENCODING`;
  `SUMMARY_CHUNK_TOKENS` for summaries (`SUMMARY_MAX_CONCURRENCY` bounds the map step), `RAG_CHUNK_TOKENS`/`RAG_CHUNK_OVERLAP_TOKENS` for
  embeddings), `embedder.py` (LangChain `OpenAIEmbeddings`, `EMBEDDING_MODEL`), and
  `vector_store.py`. `VectorStoreService.add_document_chunks` replaces the document's **entire
  active `EmbeddingGeneration`** in one transaction (savepoint on failure keeps the old one);
  never index part of a document. `similarity_search` filters on ownership, project membership,
  active completed generation, model and dimension. `settings.rag_chunking_version` is stamped
  on each generation — bump its `-v1` suffix when the splitting strategy changes. Changing
  `EMBEDDING_DIMENSION` needs a migration and re-indexing.
- `app/services/llm/llm_service.py` — `LLMService`, the LangChain `ChatOpenAI` client pointed at
  DeepSeek (lazy model creation; pass `chat_model=` in tests). Provides `generate`,
  `generate_response` (optional `max_tokens`/`user_id` via `extra_body`; with `on_delta` it streams
  and still returns one assembled message) and `stream`. Prompts are
  `ChatPromptTemplate`s in `app/services/llm/prompts.py`. It is the only LLM
  client; the old raw-SDK `DeepSeekAIService` went with `/summary`.

Conversations (services only; the design notes in `docs/` are authoritative — read the matching
one before changing a stage):
- A turn is a user + assistant `ConversationMessage` pair and a `ConversationRun` (retries add
  attempts). `RunStatus`: `pending` / `running` / `completed` / `failed` / `cancelled`; `run.stage`
  advances `reserved` → `starting` → `rewritten` → `retrieved` → `context_ready` → `generating` →
  terminal. Each stage's output is saved with `ConversationService.checkpoint` into
  `run.snapshot`.
- `ConversationService` **never calls a provider and never holds a transaction across
  inference**: the caller commits each reservation/checkpoint before external work, and every
  turn mutation locks the conversation row first (one active run per conversation).
- Stages: `HistoryService` (completed exchanges within a token budget, default 2000) →
  `QueryRewriteService` (standalone search query; the original question is never replaced in
  the answer prompt or the stored message) → `RetrievalService` (top-k chunks via
  `VectorStoreService`) → `AnswerContextService` (builds and saves the exact prompt; may drop
  whole passages to fit) → `AnswerGenerationService` (`claim_generation`, one model call from the
  saved prompt, publish only on a clean `stop`). Generation failures surface as
  `AnswerGenerationError` (502) with an internal code; provider text is never exposed.
- **Live answer text** (`app/services/run_events.py`, `GET /conversation-runs/{id}/stream`,
  design in `docs/conversation-api.md`). The pipeline gives `AnswerGenerationService` a
  `RunEventPublisher`; generation streams through `generate_response(on_delta=...)` and the publisher
  batches text onto a per-run Redis **stream** (not pub/sub, so late or reconnecting readers replay)
  that expires after `RUN_EVENTS_TTL_SECONDS`. The API relays it as SSE (`delta` with a resumable id,
  then `end`). It is **provisional and best effort**: the DB row stays the only record, only a clean
  `stop` is saved, the publisher swallows Redis errors (never fails an answer) and writes its end
  marker last, after the final status commits. The reader, not the worker, decides when a run is
  over: it re-checks the DB about once per `RUN_STREAM_BLOCK_MS` (so a swept or cancelled run ends
  the stream). The stream route hands its DB connection back (`rollback`) before streaming; don't
  hold a session open across the stream. Browsers read it with `fetch` (EventSource can't send the
  Bearer header); clients keep polling as the source of truth. Pass `events=None` to
  `ConversationPipeline` to answer without streaming.

## Conventions

- Everything DB-touching is `async`; use `AsyncSession` and `await`. Never use the sync
  SQLAlchemy API here.
- Services that build up rows (`DocumentService`, `ConversationService`, `VectorStoreService`)
  flush but leave commit/rollback to the caller; workers open their own `AsyncSessionLocal`.
- Endpoints return `ApiResponse[...]` envelopes; validate ORM objects into response schemas with
  `Model.model_validate(obj)` (schemas use `from_attributes=True`).
- Task arguments are strings (UUIDs via `str(...)`) so they serialize across the broker.
- Newer modules give every function a docstring stating its purpose; match that there.
