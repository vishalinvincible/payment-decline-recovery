# Build from the repo root:  docker build -f production/Dockerfile -t decline-recovery .
FROM python:3.12-slim
WORKDIR /app
COPY production/requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt
COPY production/ production/
COPY docs/model.json docs/model.json
ENV MODEL_PATH=/app/docs/model.json
EXPOSE 8080
USER nobody
CMD ["uvicorn", "app:app", "--app-dir", "production/serving", "--host", "0.0.0.0", "--port", "8080"]
