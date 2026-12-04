# syntax=docker/dockerfile:1

# Build dependencies separately so uv and its download cache stay out of the runtime image.
FROM python:3.13-slim-bookworm AS builder
COPY --from=ghcr.io/astral-sh/uv:0.12.11 /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=0 UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
WORKDIR /app

# Install locked dependencies first; application edits can reuse this cached layer.
# No BuildKit cache mount: Railway's builder rejects one without a service-specific
# id, and this one Dockerfile builds both the API and worker services.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project --no-cache

# Runtime: reuse the same Python base and run commands from the copied virtual environment.
FROM python:3.13-slim-bookworm
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

# curl lets the hosting platform (Coolify) run its HTTP health check inside the container.
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Run as an unprivileged user, with write access to the upload directory.
RUN groupadd --gid 10001 app && useradd --uid 10001 --gid app --no-create-home app \
    && mkdir /app/temp_uploads && chown app:app /app/temp_uploads
COPY --from=builder /app/.venv /app/.venv
COPY app ./app
COPY alembic ./alembic
COPY alembic.ini ./
USER app
# Document the API port; Compose publishes it and overrides CMD for worker/migrations.
EXPOSE 8000
# APP_PROCESS=worker runs the Taskiq worker from this same image (platforms such as
# Coolify cannot override CMD for a Dockerfile app); anything else runs the API.
# exec replaces the shell, so SIGTERM reaches uvicorn/taskiq directly.
# Worker shutdown budget: on SIGTERM taskiq stops fetching and gives running jobs
# up to 240s, then cancels them; interrupted jobs hand themselves back within the
# 30s --shutdown-timeout. A platform that stops containers sooner just means the
# job sweeper re-queues them.
CMD ["sh", "-c", "if [ \"$APP_PROCESS\" = worker ]; then exec taskiq worker app.taskiq_broker:broker app.tasks --wait-tasks-timeout 240 --shutdown-timeout 30; else exec uvicorn app.main:app --host 0.0.0.0 --port 8000; fi"]
