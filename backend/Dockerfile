# The backend image: the API and every worker, one image (SRS §18.1).
#
#   API:        the default command
#   migrations: alembic upgrade head      (needs DB_MIGRATION_USER/PASSWORD)
#   workers:    python -m app.workers.events | timers | archive
#
# Settings come from the environment only; no .env is copied in.
# Images are pinned by digest, like compose.dev.yaml.

FROM ghcr.io/astral-sh/uv:0.9.26@sha256:9a23023be68b2ed09750ae636228e903a54a05ea56ed03a934d00fe9fbeded4b AS uv

FROM python:3.13-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS build
COPY --from=uv /uv /usr/local/bin/uv
# Compiled once here, not in every container start; copied, not linked,
# since the venv moves to the next stage; the image's own Python only.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
# Dependencies first: this layer is rebuilt only when the lock changes.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
# Installed as a package, not a link to src: the final stage has no src.
RUN uv sync --locked --no-dev --no-editable

FROM python:3.13-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
# No root at run time; no home, no shell login.
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --no-create-home \
       --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
# For the migration job.
COPY alembic.ini ./
COPY migrations ./migrations
# The commit it was built from (compose passes it), for the acceptance
# record; last, so a new commit rebuilds nothing above.
ARG BE_BUILD=unknown
ENV BE_BUILD=$BE_BUILD \
    PATH=/app/.venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
USER app
EXPOSE 8000
# The API is alive (not "ready": that needs the database and the workers,
# and a restart would not fix those). Workers override this in compose.
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health/live', timeout=2)"]
# --proxy-headers: the client address comes from X-Forwarded-For, but only
# from the addresses in FORWARDED_ALLOW_IPS (uvicorn reads it; set it to
# the reverse proxy's). Rate limits count by that address (§14.8).
# --no-access-log: it prints query strings, and a clip link's token is one
# (§14.7); the app logs every request itself, without them.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--proxy-headers", "--no-access-log"]
