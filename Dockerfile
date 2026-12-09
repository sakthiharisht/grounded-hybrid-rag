FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.5.2 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-install-project --no-dev --all-extras
COPY src ./src
COPY data ./data
RUN uv sync --frozen --no-dev --all-extras

RUN useradd --create-home --uid 10001 app && mkdir -p /home/app/.cache/fastembed \
    && chown -R app /app /home/app/.cache
USER app
ENV PATH="/app/.venv/bin:${PATH}" \
    FASTEMBED_CACHE_PATH=/home/app/.cache/fastembed

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=120s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["sh", "-c", "ghr ingest && ghr serve --host 0.0.0.0 --port 8000"]
