FROM python:3.11-slim

WORKDIR /app

# build tools some wheels need (cleaned up to keep the image small)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

ENV HF_HOME=/app/.hf_cache \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .

# CPU-only torch first (small, no CUDA bloat), then the rest.
RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

COPY . .

# gunicorn.conf.py reads PORT from the env IN PYTHON, so there is no "$PORT" on
# the command line for any shell to mis-expand (that was the crash loop).
CMD ["gunicorn", "app:app", "-c", "gunicorn.conf.py"]
