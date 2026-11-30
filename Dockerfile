# One image for every TokenOS service; the compose file picks the command.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.lock .
RUN pip install -r requirements.lock

COPY pyproject.toml README.md ./
COPY tokenos ./tokenos
COPY apps ./apps
COPY .streamlit ./.streamlit
RUN pip install --no-deps . && useradd --create-home --uid 10001 app && chown -R app /app

ARG GIT_COMMIT=unknown
ENV TOKENOS_GIT_COMMIT=${GIT_COMMIT}

USER app
EXPOSE 8000
CMD ["uvicorn", "apps.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
