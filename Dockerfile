# 部署时只构建独立的评分系统，不包含原始参考工程或数据。
ARG UV_TOOLS_IMAGE=ghcr.io/astral-sh/uv:0.14.0
FROM ${UV_TOOLS_IMAGE} AS uv-tools
FROM node:26.15.1-bookworm-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/pnpm-lock.yaml frontend/pnpm-workspace.yaml ./
RUN npm install --global pnpm@12.30.1 && pnpm install --frozen-lockfile
COPY frontend/ ./
RUN pnpm run build

FROM python:3.15.3-slim-bookworm
WORKDIR /app/backend
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 UV_COMPILE_BYTECODE=1
COPY --from=uv-tools /uv /uvx /usr/local/bin/
COPY backend/pyproject.toml backend/uv.lock ./
RUN --mount=type=bind,from=uv-tools,source=/,target=/tooling \
    if [ -d /tooling/cache ]; then \
        cp -a /tooling/cache /tmp/uv-cache && UV_CACHE_DIR=/tmp/uv-cache uv sync --locked --offline --no-dev --no-install-project && rm -rf /tmp/uv-cache; \
    else uv sync --locked --no-dev --no-install-project; fi
COPY backend/app ./app
COPY backend/reference-manifest.json ./reference-manifest.json
COPY --from=frontend /build/dist /app/frontend/dist
ENV PATH="/app/backend/.venv/bin:$PATH" DATA_DIR=/data CACHE_DIR=/cache REFERENCE_DIR=/references
EXPOSE 8000
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000"]
