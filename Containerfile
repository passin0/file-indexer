FROM docker.io/library/python:3.12-slim

WORKDIR /app

# 先裝套件再複製程式碼：只改 code 時這一層走 cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY tests/ ./tests/

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    FILE_INDEXER_WORKSPACE=/workspace \
    OLLAMA_BASE_URL=http://localhost:11434

ENTRYPOINT ["python", "-m", "file_indexer"]
