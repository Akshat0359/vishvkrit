FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN mkdir -p /app/output && chmod -R 777 /app/output
COPY resources/audio_a.wav /app/data/audio_a.wav
COPY resources/audio_b.wav /app/data/audio_b.wav
COPY resources/audio_c.wav /app/data/audio_c.wav
