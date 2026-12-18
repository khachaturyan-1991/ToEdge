# ==============================================================================
# ToEdge Axelera Metis (Voyager SDK / .axm) Worker Dockerfile
# ==============================================================================
FROM --platform=linux/amd64 ubuntu:22.04

ARG AXELERA_SDK_VERSION="1.9.0"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    python3 \
    python3-pip \
    python3-venv \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv && \
    /opt/venv/bin/python -m pip install --no-cache-dir --upgrade "pip>=26.2" && \
    /opt/venv/bin/python -m pip install --no-cache-dir \
        --extra-index-url https://software.axelera.ai/artifactory/api/pypi/axelera-pypi/simple \
        "axelera-devkit==${AXELERA_SDK_VERSION}" \
        PyYAML \
        Pillow \
        numpy \
        onnx && \
    /opt/venv/bin/python -m pip check && \
    /opt/venv/bin/python -c "from axelera import compiler; import yaml"

ENV PATH="/opt/venv/bin:$PATH"
LABEL toedge.sdk="axelera" toedge.sdk_version="${AXELERA_SDK_VERSION}"

RUN mkdir -p /workspace/cmon

WORKDIR /workspace/cmon

CMD ["sleep", "infinity"]
