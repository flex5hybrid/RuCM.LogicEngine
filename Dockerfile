FROM ghcr.io/astral-sh/uv:0.9.18 AS uv
FROM python:3.12.12-slim-trixie
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock LICENSE ./
COPY rle rle
RUN uv sync --locked --no-dev --no-editable --no-cache
ENV RLE_BIND=0.0.0.0 RLE_DATA=/data OPENBLAS_NUM_THREADS=1
USER 10001
ENTRYPOINT ["/app/.venv/bin/rle","serve"]
