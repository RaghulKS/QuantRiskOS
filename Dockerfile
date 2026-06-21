FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
COPY examples ./examples

RUN pip install --upgrade pip && pip install -e .

CMD ["finance-ai", "train", "--config", "config/default.toml"]

