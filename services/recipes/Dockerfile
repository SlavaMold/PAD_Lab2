# syntax=docker/dockerfile:1
FROM python:3.12-slim AS dependencies
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements-runtime.txt ./
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked pip install -r requirements-runtime.txt
COPY requirements-import.txt ./
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked pip install -r requirements-import.txt
RUN apt-get update && apt-get install -y --no-install-recommends libreoffice-writer-nogui && rm -rf /var/lib/apt/lists/*
RUN groupadd --gid 10001 app && useradd --uid 10001 --gid app --create-home app     && mkdir -p /app/data/input_docs /app/logs /app/models /home/app     && chown -R 10001:10001 /app /home/app
ENV HOME=/home/app LOG_DIR=/app/logs
COPY --chown=10001:10001 shared /app/shared
COPY --chown=10001:10001 src/common /app/src/common
COPY --chown=10001:10001 tools /app/tools
COPY --chown=10001:10001 config /app/config
COPY --chown=10001:10001 src/grabber /app/src/grabber
COPY --chown=10001:10001 src/preprocessing /app/src/preprocessing
COPY --chown=10001:10001 infrastructure/seed /app/infrastructure/seed
COPY --chown=10001:10001 services/recipes /app/services/recipes
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
CMD ["python", "-m", "uvicorn", "services.recipes.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
