# Build from the repo root:  docker build -f production/Dockerfile -t decline-recovery .
# Requires uv.lock to be committed (run `uv lock` once). NOT built or run in the environment this was written in.
FROM python:3.13-slim
RUN pip install --no-cache-dir uv
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --extra api
COPY production/ production/
COPY docs/model.json docs/model.json
ENV MODEL_PATH=/app/docs/model.json PATH="/app/.venv/bin:$PATH"
EXPOSE 8080
USER nobody
CMD ["uvicorn", "app:app", "--app-dir", "production/serving", "--host", "0.0.0.0", "--port", "8080"]
