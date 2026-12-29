# Official Python image index for 3.12.16-slim-bookworm.
FROM python:3.12.16-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS wheel

WORKDIR /build
RUN python -m pip install --no-cache-dir --only-binary=:all: setuptools==82.0.1
COPY pyproject.toml LICENSE README.md ./
COPY src ./src
RUN python -m pip wheel --no-deps --no-build-isolation --wheel-dir /wheels .

FROM python:3.12.16-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODELFORGE_RUNTIME_ROOT=/app/runtime \
    MPLCONFIGDIR=/tmp/modelforge-matplotlib

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.lock ./
RUN --mount=type=bind,from=wheel,source=/wheels,target=/wheels \
    python -m pip install --require-hashes --only-binary=:all: -r requirements.lock \
    && python -m pip install --no-deps /wheels/modelforge-*.whl \
    && python -m pip check

COPY LICENSE alembic.ini app.py ./
COPY api ./api
COPY ui ./ui
COPY configs ./configs
COPY migrations ./migrations
COPY .streamlit/config.toml ./.streamlit/config.toml
RUN groupadd --gid 10001 modelforge \
    && useradd --uid 10001 --gid 10001 --create-home modelforge \
    && mkdir -p /app/runtime /app/runtime/mlflow-artifacts \
    && chown -R 10001:10001 /app/runtime

USER 10001:10001
EXPOSE 8000 8501 5000
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
