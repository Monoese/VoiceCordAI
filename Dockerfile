# VoiceCordAI Docker Image
# Packages Python 3.13 runtime (managed by uv) and FFmpeg in container userspace

FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:$PATH"

# Install uv binary from official image
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /bin/uv

# Install system dependencies
# - FFmpeg: Required for audio decoding/playback and pulls libopus0 for Discord voice
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install locked Python 3.13 runtime dependencies first for optimal layer caching
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy only runtime application files, assets, and license notices (never COPY . .)
COPY main.py LICENSE.md THIRD_PARTY_NOTICES.md ./
COPY src/ ./src/
COPY assets/ ./assets/

# Keep application code and venv root-owned; run smoke checks and bot as UID 10001.
RUN useradd --create-home --uid 10001 voicecord \
    && mkdir -p /app/logs \
    && chown voicecord:voicecord /app/logs
USER voicecord
RUN test -w /app/logs \
    && test ! -w /app \
    && test ! -w /app/main.py \
    && test -f /app/LICENSE.md \
    && test -f /app/THIRD_PARTY_NOTICES.md

# Offline build-time smoke check: verify DAVE adapter pins, libopus encoder/decoder,
# and bundled ONNX wake-word model (1,280-sample / 2,560-byte 80 ms frame) as UID 10001.
RUN DISCORD_TOKEN=build_smoke_check python -c "\
import numpy as np; \
from openwakeword.model import Model; \
from src.audio.dave_adapter import verify_dave_receive_environment; \
from src.audio.wakeword_model import build_wake_word_model_kwargs; \
from src.bot.session.voice_connection_manager import verify_opus_available; \
from src.config.config import Config; \
verify_dave_receive_environment(); \
verify_opus_available(); \
m = Model(**build_wake_word_model_kwargs(str(Config.WAKE_WORD_MODEL_PATH))); \
p = m.predict(np.zeros(Config.WAKE_WORD_CHUNK_SIZE // 2, dtype=np.int16)); \
assert Config.WAKE_WORD_MODEL_PATH.stem in p"

# Environment variables must be provided at runtime via:
#   docker run --env-file .env <image>
# Required: DISCORD_TOKEN, and at least one AI provider API key

CMD ["python", "main.py"]
