#!/usr/bin/env bash
set -euo pipefail

useradd -m -s /bin/bash inkscapeuser
useradd \
    --system \
    --user-group \
    --home-dir /var/lib/reference-viewer \
    --shell /usr/sbin/nologin \
    referenceviewer
install -d -o root -g referenceviewer -m 0550 /var/lib/reference-viewer
