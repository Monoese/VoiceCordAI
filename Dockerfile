# VoiceCordAI Docker Image
# Packages Python runtime and FFmpeg in container userspace

FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1

# Install system dependencies
# - FFmpeg: Required for audio processing and playback
# - Clean up apt cache to reduce image size
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Install reproducible hashed Linux Python 3.13 runtime dependencies first (better layer caching)
# This layer is cached unless requirements-linux-py313.lock changes
COPY requirements-linux-py313.lock .
RUN pip install --no-cache-dir --no-deps --require-hashes -r requirements-linux-py313.lock

# Copy application code
COPY . .

# Keep application code root-owned and run all smoke checks as the runtime user.
RUN useradd --create-home --uid 10001 voicecord \
    && mkdir -p /app/logs \
    && chown voicecord:voicecord /app/logs
USER voicecord
RUN test -w /app/logs && test ! -w /app && test ! -w /app/main.py

# Offline build-time smoke check: verify pinned DAVE adapter versions and bundled ONNX wake-word model
RUN DISCORD_TOKEN=build_smoke_check python -c "\
import numpy as np; \
from openwakeword.model import Model; \
from src.audio.dave_adapter import verify_dave_receive_environment; \
from src.audio.sinks import _build_wake_word_model_kwargs; \
from src.config.config import Config; \
verify_dave_receive_environment(); \
m = Model(**_build_wake_word_model_kwargs(str(Config.WAKE_WORD_MODEL_PATH))); \
p = m.predict(np.zeros(Config.WAKE_WORD_CHUNK_SIZE // 2, dtype=np.int16)); \
assert Config.WAKE_WORD_MODEL_PATH.stem in p"

# Environment variables must be provided at runtime via:
#   docker run --env-file .env <image>
# Required: DISCORD_TOKEN, and at least one AI provider API key

# Run the bot
CMD ["python", "main.py"]
