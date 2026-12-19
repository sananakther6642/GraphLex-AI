FROM python:3.12-slim

RUN pip install --no-cache-dir poetry==1.8.3 \
    && poetry config virtualenvs.create false

RUN useradd --create-home --uid 1000 graphlex
WORKDIR /app

COPY pyproject.toml poetry.lock ./
RUN poetry install --no-root --without dev --no-interaction --no-ansi

COPY src/ ./src/
RUN chown -R graphlex:graphlex /app

USER graphlex
ENV PYTHONPATH=/app

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:8000/health', timeout=3).raise_for_status()"

EXPOSE 8000
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
