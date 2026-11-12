FROM python:3.13-slim

ARG APP_NAME
ENV APP_NAME=${APP_NAME}
ENV APP_PATH=/usr/local/${APP_NAME}
ENV LOG_PATH=/var/log/${APP_NAME}

# Le venv vit dans le dossier de l'app, mais hors de app/ (seul app/ est monté en volume en dev)
ENV UV_PROJECT_ENVIRONMENT=${APP_PATH}/.venv
ENV VIRTUAL_ENV=${APP_PATH}/.venv
ENV PATH="${VIRTUAL_ENV}/bin:$PATH"

WORKDIR $APP_PATH

# Dépendances d'abord (meilleur cache de build)
COPY pyproject.toml uv.lock .python-version ./
RUN pip install uv && \
    uv sync --locked --no-dev --no-install-project

COPY app ./app

ENTRYPOINT ["uvicorn", "app.main:app", "--reload", "--host", "0.0.0.0", "--port", "8000"]
