FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8080

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libxml2-dev \
    libxslt1-dev \
    && rm -rf /var/lib/apt/lists/*

# Run as non-root UID 1000 (standard for Hugging Face Spaces)
RUN useradd -m -u 1000 user
WORKDIR /app

COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user app ./app
COPY --chown=user:user frontend ./frontend
COPY --chown=user:user scripts ./scripts
COPY --chown=user:user models/.gitkeep ./models/.gitkeep
COPY --chown=user:user data/README.md ./data/README.md

RUN mkdir -p /app/models /app/data/uploads && \
    chown -R user:user /app

USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

EXPOSE 8080

CMD ["sh", "-c", "python scripts/hf_models.py download && exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
