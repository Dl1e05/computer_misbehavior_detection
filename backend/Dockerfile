# One image for every backend process; the command picks which one:
#   (default)                          the API (uvicorn, port 8000)
#   python -m app.workers.events       ML events from MQTT (one instance only)
#   python -m app.workers.timers       timers and lost ML nodes
#   alembic upgrade head               migrations (needs DB_MIGRATION_*)
#   python -m app.dev.create_user ...  a user (docker compose run -it)
#
# Settings come from the environment, never from a .env file in the image.
# Written for the classic builder too (no BuildKit-only syntax).

FROM python:3.13-slim-bookworm AS build

COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /usr/local/bin/uv

# Compiled bytecode: faster start. Copy mode: the venv must not link into
# uv's cache, which the next stage does not have. The base image's Python
# is used, never a downloaded one.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /src

# Dependencies first: this layer is rebuilt only when the lock changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# Then the app itself, as a normal (not editable) package in the venv.
COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable


FROM python:3.13-slim-bookworm AS runtime

# A user without a login shell or home: the app needs no root.
RUN groupadd --system app \
    && useradd --system --gid app --no-create-home --shell /usr/sbin/nologin app

WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY alembic.ini ./
COPY migrations ./migrations

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Proxies whose X-Forwarded-For uvicorn trusts (the gateway). The
    # default trusts none but localhost; compose sets the gateway's network.
    FORWARDED_ALLOW_IPS=127.0.0.1

USER app
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health/live', timeout=2)"]

# --proxy-headers: the visitor's address (rate limits, audit) comes from the
# gateway's X-Forwarded-For, when FORWARDED_ALLOW_IPS trusts the gateway.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
