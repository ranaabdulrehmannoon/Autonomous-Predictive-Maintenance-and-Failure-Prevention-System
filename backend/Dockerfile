# syntax=docker/dockerfile:1.7
# PredMaint API (FastAPI) with the ML package (inference, MLOps, retraining).
# Build context: the repository root (see the root .dockerignore).
#
# Stage 1 installs exactly the versions in uv.lock. The export lists every
# transitive dependency, so it is installed with --no-deps (nothing is
# re-resolved). One deliberate difference: uv.lock pins the CUDA build of
# PyTorch for training on a workstation GPU; the image installs the CPU build
# of the same version and leaves out the CUDA/NVIDIA runtime packages
# (inference and container retraining run on the CPU). `uv pip check` then
# fails the build if any other dependency is missing.
# Stage 2 copies only that environment and the sources into a slim runtime
# that runs as an unprivileged user. Models, datasets and secrets are never
# baked in: they are mounted or passed through the environment at runtime.

ARG PYTHON_VERSION=3.11.15
ARG UV_VERSION=0.12.15

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

FROM python:${PYTHON_VERSION}-slim-bookworm AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    VIRTUAL_ENV=/opt/venv
WORKDIR /app
RUN uv venv /opt/venv

# Dependencies first (cached unless the lockfile changes).
COPY pyproject.toml uv.lock ./
COPY ml/pyproject.toml ml/pyproject.toml
COPY backend/pyproject.toml backend/pyproject.toml
RUN mkdir -p ml/src/predmaint backend/src/predmaint_api
RUN --mount=type=cache,target=/root/.cache/uv \
    uv export --frozen --no-dev --no-emit-workspace --no-hashes --no-header \
        --no-emit-package torch -o /tmp/locked.txt \
    && grep -viE '^(nvidia-|cuda-|triton==)' /tmp/locked.txt > /tmp/requirements.txt \
    && uv pip install --python /opt/venv/bin/python --no-deps -r /tmp/requirements.txt \
    && torch_version="$(uv export --frozen --no-dev --no-hashes --no-header \
        | grep -E '^torch==' | head -n1 | sed -E 's/^torch==([0-9.]+).*/\1/')" \
    && echo "torch ${torch_version} (CPU build)" \
    && uv pip install --python /opt/venv/bin/python --no-deps "torch==${torch_version}" \
        --index-url https://download.pytorch.org/whl/cpu \
    && (uv pip check --python /opt/venv/bin/python > /tmp/check.txt 2>&1 || true) \
    && cat /tmp/check.txt \
    && ! grep -viE 'nvidia|cuda|triton|^Checked|^All installed' /tmp/check.txt | grep -qiE 'missing|requires|incompatible'

# Workspace packages, editable so the backend finds its Alembic files and the
# ML package its project root at their source paths.
COPY ml ml
COPY backend backend
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /opt/venv/bin/python --no-deps -e ./ml -e ./backend


FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime
LABEL org.opencontainers.image.title="predmaint-backend" \
      org.opencontainers.image.description="PredMaint API and ML engine"
# libgomp: OpenMP runtime used by XGBoost and scikit-learn.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin predmaint
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app /app
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PDM_PROJECT_ROOT=/app \
    MPLCONFIGDIR=/tmp/matplotlib \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT=true
WORKDIR /app
# Mount points for the model registry, datasets and reports (written by
# retraining and drift references); owned by the runtime user.
RUN mkdir -p /app/ml/artifacts /app/datasets /app/reports \
    && chown predmaint:predmaint /app/ml/artifacts /app/datasets /app/reports
USER predmaint
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=90s --retries=5 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health/ready', timeout=4).status == 200 else 1)"]
CMD ["predmaint-api", "serve", "--host", "0.0.0.0", "--port", "8000"]
