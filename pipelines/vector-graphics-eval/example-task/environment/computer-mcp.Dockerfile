FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-lc"]

ARG TASK_APT_PACKAGES="inkscape librsvg2-bin fonts-dejavu"
ARG TASK_PIP_PACKAGES=""

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    dbus-x11 \
    desktop-file-utils \
    feh \
    fonts-dejavu-core \
    imagemagick \
    iptables \
    net-tools \
    obconf \
    openbox \
    procps \
    python3 \
    python3-pip \
    scrot \
    shared-mime-info \
    tint2 \
    x11-utils \
    x11vnc \
    xdg-utils \
    xdotool \
    xvfb \
    $TASK_APT_PACKAGES \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --break-system-packages --no-cache-dir fastmcp $TASK_PIP_PACKAGES

WORKDIR /mcp
COPY computer-mcp/ /mcp/
RUN if [[ -f /mcp/image-setup.sh ]]; then bash /mcp/image-setup.sh; fi
COPY resources/data/ /mcp/resources/data/
RUN chown -R root:referenceviewer /mcp/resources/data \
    && find /mcp/resources/data -type d -exec chmod 750 {} + \
    && find /mcp/resources/data -type f -exec chmod 640 {} +

ENV WIDTH=1280 HEIGHT=800 DISPLAY_NUM=1 WORKSPACE_DIR=/workspace DOWNLOAD_DIR=/downloads

CMD ["python3", "server.py"]
