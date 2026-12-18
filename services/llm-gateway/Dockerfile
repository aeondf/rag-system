# syntax=docker/dockerfile:1

# ---------- Стадия 1: сборка окружения ----------
FROM python:3.13-slim AS builder

# Берём бинарник uv из официального образа той же версии, что у нас локально.
COPY --from=ghcr.io/astral-sh/uv:0.10.10 /uv /bin/uv

# UV_COMPILE_BYTECODE: скомпилировать .pyc заранее, чтобы контейнер стартовал быстрее.
# UV_LINK_MODE=copy: копировать файлы из кэша (кэш смонтирован, жёсткие ссылки на него не работают).
# UV_PYTHON_DOWNLOADS=0: не скачивать Python, использовать тот, что в образе.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Сначала ставим только зависимости, без нашего кода. Этот слой пересобирается
# лишь при изменении pyproject.toml или uv.lock, а не при каждой правке кода.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project

# Теперь код. --no-editable ставит пакет внутрь .venv, и исходники в итоговом образе не нужны.
COPY . /app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

# ---------- Стадия 2: итоговый образ ----------
# Только Python и готовый .venv: без uv, исходников и dev-зависимостей.
FROM python:3.13-slim

RUN useradd --system --create-home app

COPY --from=builder --chown=app:app /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"

USER app
EXPOSE 8000

# Exec-форма (JSON-массив): uvicorn становится PID 1 и сам получает SIGTERM от docker stop.
# 0.0.0.0, а не 127.0.0.1: иначе сервис доступен только изнутри контейнера.
CMD ["uvicorn", "llm_gateway.main:app", "--host", "0.0.0.0", "--port", "8000"]
