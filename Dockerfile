FROM python:3.12.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    MODELFORGE_RUNTIME_ROOT=/app/runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.lock ./
RUN python -m pip install -r requirements.lock \
    && python -m pip install setuptools==75.8.0 wheel==0.45.1 \
    && python -m pip check

COPY pyproject.toml LICENSE README.md alembic.ini app.py ./
COPY src ./src
COPY api ./api
COPY ui ./ui
COPY configs ./configs
COPY migrations ./migrations
RUN python -m pip install --no-deps --no-build-isolation . \
    && python -m pip check \
    && groupadd --gid 10001 modelforge \
    && useradd --uid 10001 --gid 10001 --create-home modelforge \
    && mkdir -p /app/runtime /app/runtime/mlflow-artifacts \
    && chown -R 10001:10001 /app/runtime

USER 10001:10001
EXPOSE 8000 8501 5000
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
