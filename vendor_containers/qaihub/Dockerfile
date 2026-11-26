# ==============================================================================
# ToEdge Qualcomm AI Hub (qai-hub) Worker Dockerfile
# ==============================================================================
FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip setuptools wheel && \
    python -m pip install \
    qai-hub \
    PyYAML \
    numpy \
    onnx \
    Pillow

RUN mkdir -p /root/.qai_hub /workspace/cmon

WORKDIR /workspace/cmon

CMD ["sleep", "infinity"]
