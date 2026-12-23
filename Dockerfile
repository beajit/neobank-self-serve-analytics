FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[anthropic,openai]"

COPY eval ./eval
RUN nbagent generate-data --db /app/data/neobank.db

ENV NBAGENT_DB_PATH=/app/data/neobank.db
EXPOSE 8000
CMD ["uvicorn", "nbagent.api:app", "--host", "0.0.0.0", "--port", "8000"]
