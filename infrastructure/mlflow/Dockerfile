# Self-hosted MLflow tracking server and model registry for PredMaint.
#
# Based on the official MLflow image (Apache-2.0). The official image has no
# PostgreSQL driver, so this adds psycopg2-binary (pinned) from PyPI.
ARG MLFLOW_VERSION=3.17.2
FROM ghcr.io/mlflow/mlflow:v${MLFLOW_VERSION}

RUN pip install --no-cache-dir "psycopg2-binary==2.9.13" \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin mlflow \
    && mkdir -p /mlflow/artifacts \
    && chown -R mlflow:mlflow /mlflow

COPY --chmod=0555 entrypoint.py /usr/local/bin/predmaint-mlflow-entrypoint.py

USER mlflow
WORKDIR /mlflow
EXPOSE 5000

HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=6 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=4).status == 200 else 1)"]

ENTRYPOINT ["python", "/usr/local/bin/predmaint-mlflow-entrypoint.py"]
