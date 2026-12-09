FROM python:3.11-slim AS builder
WORKDIR /build
COPY requirements-api.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements-api.txt

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    UVICORN_LIMIT_CONCURRENCY=64 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    SIM_ARTIFACTS_DIR=/app/artifacts
RUN groupadd --system --gid 10001 app && useradd --system --uid 10001 --gid app --no-create-home app
COPY --from=builder /install /usr/local
WORKDIR /app
COPY --chown=app:app src ./src
COPY --chown=app:app artifacts/products.parquet artifacts/text_embeddings.npy artifacts/text_embeddings.json artifacts/text_hnsw.index artifacts/text_hnsw.json artifacts/image_manifest.csv artifacts/image_embeddings.npy ./artifacts/
COPY --chown=app:app models ./models
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=2)"
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "20", "--no-access-log"]
