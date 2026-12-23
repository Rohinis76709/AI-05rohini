FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
COPY data ./data
COPY .streamlit/config.toml ./.streamlit/config.toml
RUN pip install --upgrade pip && pip install .

EXPOSE 8000 8501
