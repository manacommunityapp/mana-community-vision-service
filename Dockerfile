FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Face models, checked against pinned SHA-256 (the build fails on a mismatch).
COPY app/__init__.py app/config.py app/
COPY app/core/__init__.py app/core/face_models.py app/core/
COPY scripts/fetch_models.py scripts/
RUN python scripts/fetch_models.py /app/models

COPY . .

RUN useradd -r -u 10001 -m appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8089

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8089"]
