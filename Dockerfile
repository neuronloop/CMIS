FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

WORKDIR /app

# ── Layer 1: System dependencies (rarely changes, cached well)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    libsndfile1-dev \
    libavcodec-extra \
    libavformat-dev \
    libavutil-dev \
    libasound2 \
    && rm -rf /var/lib/apt/lists/*

# ── Layer 2: Python dependencies (only rebuilds if requirements.txt changes)
# Copy requirements first to leverage Docker layer caching
COPY requirements.txt /app/requirements.txt

# Configure pip to use cache and upgrade pip, setuptools, wheel
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --upgrade pip setuptools wheel

# Install Python dependencies with caching for faster rebuilds
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r /app/requirements.txt

# ── Layer 3: Application code (changes frequently, separate from dependencies)
COPY . /app

EXPOSE 7860

CMD ["python", "web_ui.py"]
