FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml .
RUN pip install --no-cache-dir --upgrade pip==25.0.1 && \
    pip install --no-cache-dir numpy==2.4.1 pytest==8.3.5

COPY src/ ./src/
COPY tests/ ./tests/
COPY README.md SUBMISSION.md ./

CMD ["python", "-m", "src.main"]
