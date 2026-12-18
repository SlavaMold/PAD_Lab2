# Compatibility targets. Canonical images use services/*/Dockerfile and gateway/Dockerfile.
# syntax=docker/dockerfile:1
FROM python:3.12-slim AS dependencies
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.txt requirements-runtime.txt requirements-import.txt ./
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked pip install -r requirements.txt
RUN groupadd --gid 10001 app && useradd --uid 10001 --gid app --create-home app \
    && mkdir -p /app/data/input_docs /app/logs /app/models && chown -R 10001:10001 /app
FROM dependencies AS core
COPY --chown=10001:10001 shared shared
COPY --chown=10001:10001 services services
COPY --chown=10001:10001 gateway gateway
COPY --chown=10001:10001 src src
COPY --chown=10001:10001 config config
COPY --chown=10001:10001 infrastructure infrastructure
COPY --chown=10001:10001 tools tools
ENV HOME=/home/app LOG_DIR=/app/logs
USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "gateway.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

FROM core AS rag
USER root
COPY requirements-ml.txt ./
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements-ml.txt
USER 10001:10001

FROM core AS recipes
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends libreoffice-writer-nogui \
    && rm -rf /var/lib/apt/lists/*
USER 10001:10001
