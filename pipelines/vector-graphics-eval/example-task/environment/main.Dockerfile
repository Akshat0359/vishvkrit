# The agent solves GUI-only via the computer-mcp Inkscape desktop. After the
# agent phase, Harbor uploads tests/ into this container and the verifier stages
# its private reference long enough to score the candidate with deterministic
# visual metrics and grouped binary VLM rubrics.
# The LPIPS metric + librsvg rasterizer are baked here. numpy/pillow come from
# pip (NOT apt) to avoid ABI conflicts with the pip torch stack.
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive

ARG MAIN_APT_PACKAGES=""
ARG MAIN_PIP_PACKAGES=""

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    coreutils \
    file \
    ca-certificates \
    librsvg2-bin \
    fonts-dejavu-core \
    python3 \
    python3-pip \
    $MAIN_APT_PACKAGES \
    && rm -rf /var/lib/apt/lists/*

# LPIPS perceptual metric: CPU torch + lpips, then initialize once during build
# so any model assets land in the baked torch cache. Runtime offline env vars
# are set below.
ENV HF_HOME=/opt/metrics/hf
ENV TORCH_HOME=/opt/metrics/torch
RUN pip install --no-cache-dir --break-system-packages numpy==2.2.6 pillow==11.1.0 scipy==1.15.1 scikit-image==0.25.0
RUN pip install --no-cache-dir --break-system-packages \
        --index-url https://download.pytorch.org/whl/cpu torch torchvision
RUN pip install --no-cache-dir --break-system-packages lpips==0.1.4
RUN mkdir -p "$HF_HOME" "$TORCH_HOME" \
    && python3 -c "import lpips; lpips.LPIPS(net='alex', verbose=False)"

# Lock the runtime fully offline + deterministic (CPU, single-threaded).
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1
ENV OMP_NUM_THREADS=1
ENV MKL_NUM_THREADS=1

RUN if [ -n "$MAIN_PIP_PACKAGES" ]; then \
      pip install --no-cache-dir --break-system-packages $MAIN_PIP_PACKAGES; \
    fi

RUN mkdir -p /workspace /downloads /logs
WORKDIR /workspace

CMD ["tail", "-f", "/dev/null"]
