FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    sox \
    libsndfile1 \
    rubberband-cli \
    libchromaprint-tools \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    numpy==2.2.6 \
    scipy==1.15.3 \
    soundfile==0.13.1 \
    librosa==0.11.0 \
    pyloudnorm==0.1.1 \
    pydub==0.25.1 \
    pedalboard==0.9.17 \
    pyrubberband==0.4.0 \
    httpx==0.28.1

WORKDIR /app
RUN mkdir -p /app/data/source_pack /app/output && chmod -R 777 /app/output
COPY schema.json /app/schema.json
COPY resources/source_pack/ /app/data/source_pack/
