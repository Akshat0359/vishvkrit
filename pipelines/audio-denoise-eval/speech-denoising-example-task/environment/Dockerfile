FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN mkdir -p /app/output && chmod -R 777 /app/output
COPY resources/noisy_speech.wav /app/data/noisy_speech.wav
