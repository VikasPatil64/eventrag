# syntax=docker/dockerfile:1
FROM python:3.11-slim

# Set INSTALL_LOCAL_EMBED=true when running locally or on instances with >=2 GB RAM.
# Keep false (default) on 512 MB free cloud tiers (e.g. Render Free) to avoid OOM from PyTorch.
ARG INSTALL_LOCAL_EMBED=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

WORKDIR /app

# Runtime system deps for PDF parsing & health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install core Python deps without PyTorch unless requested
RUN pip install --upgrade pip && \
    pip install \
        "fastapi>=0.115.0" \
        "uvicorn>=0.30.0" \
        "inngest>=0.5.18" \
        "llama-index-core>=0.14.22" \
        "llama-index-readers-file>=0.6.0" \
        "openai>=2.41.1" \
        "google-genai>=1.0.0" \
        "qdrant-client>=1.14.0" \
        "streamlit>=1.40.0" \
        "pydantic-settings>=2.4.0" \
        "python-dotenv>=1.0.0" \
        "requests>=2.32.0" \
        "redis>=5.0.0" && \
    if [ "$INSTALL_LOCAL_EMBED" = "true" ]; then \
        pip install "sentence-transformers>=3.0.0"; \
    fi

# Copy application source
COPY app ./app
COPY main.py streamlit_app.py README.md ./

# Run as non-root user
RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /app/uploads && \
    chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
